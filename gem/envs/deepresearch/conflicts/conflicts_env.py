"""GEM environment wrapper for CONFLICTS.

CONFLICTS (Cattan et al., 2025, "DRAGged into CONFLICTS", arXiv:2506.08500)
provides search-augmented QA instances where the retrieved documents may agree,
complement each other, or contradict each other.  Each instance ships:

- ``question``        — the user query.
- ``search_results``  — up to 10 retrieved documents (title/url/snippet/date plus
                        a ``short_text`` 512-token window and full ``response_str``).
- ``conflict_type``   — gold label, one of five categories.
- ``correct_answer``  — gold answer (often empty for the detection split).

This wrapper implements the *conflict-detection* task as a single-turn, fully
offline 5-way classification problem: ``reset()`` shows the question together
with the retrieved documents (so no live web access is needed) and asks the
model to classify the conflict type; ``step(action)`` matches the model's choice
against ``conflict_type`` and returns reward 1.0/0.0.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env

_ROOT = Path(__file__).resolve().parent

# Canonical conflict-type labels (as they appear in the dataset).
CONFLICT_TYPES = [
    "No conflict",
    "Complementary information",
    "Conflicting opinions and research outcomes",
    "Conflict due to outdated information",
    "Conflict due to misinformation",
]

_LABEL_DEFINITIONS = {
    "No conflict": "All documents agree; they provide the same answer with no contradiction.",
    "Complementary information": "Documents do not contradict each other but each adds different, compatible pieces of information.",
    "Conflicting opinions and research outcomes": "Documents present genuinely different opinions, findings, or research outcomes.",
    "Conflict due to outdated information": "Documents disagree because some reflect older, now-superseded information.",
    "Conflict due to misinformation": "Documents disagree because at least one contains factually incorrect information.",
}


class ConflictsEnv(Env):
    """Single-turn offline conflict-type classification environment."""

    def __init__(
        self,
        data_dir: str = "/data/ljc/data/Conflicts",
        data_file: str = "conflicts.jsonl",
        text_field: str = "short_text",
        num_docs: int = 10,
        max_doc_chars: int = 1200,
        num_examples: Optional[int] = None,
        max_steps: int = 1,
        seed: Optional[int] = None,
        **_,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.data_file = data_file
        self.text_field = text_field
        self.num_docs = num_docs
        self.max_doc_chars = max_doc_chars
        self.max_steps = max_steps
        self.seed = seed

        self._items = self._load_items()
        if num_examples is not None:
            self._items = self._items[:num_examples]
        self.num_examples = len(self._items)
        if self.num_examples == 0:
            raise ValueError("Conflicts dataset is empty.")

        self._cursor = 0
        self._idx = -1
        self._item: Optional[dict[str, Any]] = None
        self._done = False

    def _load_items(self) -> list[dict[str, Any]]:
        path = os.path.join(self.data_dir, self.data_file)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Conflicts data file not found: {path}. "
                "Download conflicts.jsonl from "
                "https://github.com/google-research-datasets/rag_conflicts."
            )
        items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items

    def __len__(self) -> int:
        return self.num_examples

    def _doc_text(self, doc: dict[str, Any]) -> str:
        text = doc.get(self.text_field) or doc.get("short_text") or doc.get("snippet") or ""
        text = str(text).strip()
        if len(text) > self.max_doc_chars:
            text = text[: self.max_doc_chars] + " ..."
        return text

    def _build_observation(self, item: dict[str, Any]) -> str:
        question = str(item.get("question", "")).strip()
        docs = item.get("search_results", [])[: self.num_docs]

        lines = [
            "You are analyzing whether a set of retrieved documents conflict with "
            "each other when used to answer a question.",
            "",
            f"Question: {question}",
            "",
            "Retrieved documents:",
        ]
        for i, doc in enumerate(docs, start=1):
            title = str(doc.get("title") or "No title").strip()
            date = str(doc.get("date") or "").strip()
            date_str = f" (date: {date})" if date else ""
            lines.append(f"[Doc {i}] {title}{date_str}\n{self._doc_text(doc)}")
        lines.append("")
        lines.append("Classify the relationship between these documents into exactly ONE of the following categories:")
        for label in CONFLICT_TYPES:
            lines.append(f"- {label}: {_LABEL_DEFINITIONS[label]}")
        lines.append("")
        lines.append(
            "Reason briefly, then give your final answer on its own line as:\n"
            "<answer>EXACT CATEGORY NAME</answer>"
        )
        return "\n".join(lines)

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"[^a-z0-9 ]+", " ", text.lower())

    def _extract_label(self, action: str) -> Optional[str]:
        # Prefer the <answer>...</answer> span.
        m = re.search(r"<answer>(.*?)</answer>", action, re.IGNORECASE | re.DOTALL)
        candidate = m.group(1) if m else action
        cand_norm = self._normalize(candidate)

        # Exact-ish match first, then substring over the whole action.
        best = None
        for label in CONFLICT_TYPES:
            if self._normalize(label) in cand_norm:
                # Prefer the longest matching label (most specific).
                if best is None or len(label) > len(best):
                    best = label
        if best is not None:
            return best

        action_norm = self._normalize(action)
        for label in CONFLICT_TYPES:
            if self._normalize(label) in action_norm:
                if best is None or len(label) > len(best):
                    best = label
        return best

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            self._idx = seed % self.num_examples
        else:
            self._idx = self._cursor % self.num_examples
            self._cursor += 1
        self._item = self._items[self._idx]
        self._done = False

        observation = self._build_observation(self._item)
        info = {
            "task_type": "conflicts",
            "index": self._idx,
            "source": self._item.get("source"),
            "gold_conflict_type": self._item.get("conflict_type"),
        }
        return observation, info

    def step(self, action: Any) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._item is None:
            return "No active episode. Call reset() first.", 0.0, True, True, {"error": "no_active_episode"}
        if self._done:
            return "Episode already ended. Call reset().", 0.0, True, False, {}

        response = action if isinstance(action, str) else str(action)
        gold = str(self._item.get("conflict_type", "")).strip()
        pred = self._extract_label(response)
        correct = pred is not None and self._normalize(pred) == self._normalize(gold)
        reward = 1.0 if correct else 0.0
        self._done = True

        observation = (
            f"Conflicts episode complete. predicted={pred!r} gold={gold!r}. "
            f"{'Correct.' if correct else 'Incorrect.'}"
        )
        info = {
            "task_type": "conflicts",
            "index": self._idx,
            "source": self._item.get("source"),
            "pred_conflict_type": pred,
            "gold_conflict_type": gold,
            "reward": reward,
            "correct": correct,
        }
        return observation, reward, True, False, info

    def sample_random_action(self) -> str:
        return "<answer>No conflict</answer>"

    def spawn(self, same_state: bool = False, **kwargs) -> "ConflictsEnv":
        new_env = ConflictsEnv(
            data_dir=kwargs.get("data_dir", self.data_dir),
            data_file=kwargs.get("data_file", self.data_file),
            text_field=kwargs.get("text_field", self.text_field),
            num_docs=kwargs.get("num_docs", self.num_docs),
            max_doc_chars=kwargs.get("max_doc_chars", self.max_doc_chars),
            num_examples=kwargs.get("num_examples", self.num_examples),
            max_steps=kwargs.get("max_steps", self.max_steps),
            seed=kwargs.get("seed", self.seed),
        )
        if same_state:
            new_env._cursor = self._cursor
            new_env._idx = self._idx
            new_env._item = self._item
            new_env._done = self._done
        return new_env
