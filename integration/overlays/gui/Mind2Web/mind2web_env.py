"""GEM-style environment wrapper for Mind2Web."""

from __future__ import annotations

import glob
import json
import os
import pathlib
import pickle
import re
import sys
from typing import Any, Optional, SupportsFloat, Tuple

sys.path.insert(
    0,
    str(pathlib.Path(__file__).parent / "src" / "action_prediction"),
)
from dataloader import format_input_multichoice

from gem.core import Env


class Mind2WebEnv(Env):
    """Step-by-step action prediction environment for Mind2Web."""

    def __init__(
        self,
        data_path: str = "/data/ljc/code/Gympedia/gem/envs/gui/Mind2Web/data",
        split: str = "test_task",
        max_steps: int = 5,
        reward_mode: str = "step",
        exact_op_match: bool = True,
        score_file: Optional[str] = "/data/ljc/code/Gympedia/gem/envs/gui/Mind2Web/scores_all_data.pkl",
        top_k: int = 50,
        **_,
    ):
        super().__init__()
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if reward_mode not in {"step", "episode"}:
            raise ValueError("reward_mode must be one of: {'step', 'episode'}")

        self.data_path = data_path
        self.split = split
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.exact_op_match = exact_op_match
        self.top_k = top_k

        candidate_results = None
        if score_file is not None:
            with open(score_file, "rb") as f:
                candidate_results = pickle.load(f)

        self.dataset = self._load_split(self.data_path, self.split, candidate_results)
        if not self.dataset:
            raise ValueError(
                f"No Mind2Web data found for split='{self.split}' under '{self.data_path}'"
            )

        self.current_idx = 0
        self.current_task: Optional[dict[str, Any]] = None
        self.current_step_idx = 0
        self.total_steps = 0
        self.correct_steps = 0
        self.action_history: list[str] = []

    def __len__(self) -> int:
        return len(self.dataset)

    def _load_split(
        self,
        data_path: str,
        split: str,
        candidate_results: Optional[dict] = None,
    ) -> list[dict[str, Any]]:
        split_dir = os.path.join(data_path, split)
        patterns = [
            os.path.join(split_dir, "*.json"),
            os.path.join(split_dir, f"{split}_*.json"),
        ]

        files: list[str] = []
        for pattern in patterns:
            files.extend(glob.glob(pattern))
        files = sorted(set(files))

        data: list[dict[str, Any]] = []
        for file_path in files:
            with open(file_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                data.extend(item for item in loaded if isinstance(item, dict))
            elif isinstance(loaded, dict):
                if "data" in loaded and isinstance(loaded["data"], list):
                    data.extend(item for item in loaded["data"] if isinstance(item, dict))
                else:
                    data.append(loaded)

        if candidate_results is not None:
            candidate_scores = candidate_results["scores"]
            candidate_ranks = candidate_results["ranks"]
            for task in data:
                annotation_id = task.get("annotation_id", "")
                for action in task.get("actions", []):
                    action_uid = action.get("action_uid", "")
                    sample_id = f"{annotation_id}_{action_uid}"
                    if sample_id not in candidate_scores:
                        continue
                    for candidates in [
                        action.get("pos_candidates", []),
                        action.get("neg_candidates", []),
                    ]:
                        for c in candidates:
                            node_id = c.get("backend_node_id")
                            c["score"] = candidate_scores[sample_id].get(node_id, 0)
                            c["rank"] = candidate_ranks[sample_id].get(node_id, 9999)

        return data

    def _build_observation(self) -> str:
        """Build full observation for the first step of a task."""
        if self.current_task is None:
            return "No active Mind2Web task. Call reset() first."

        actions = self.current_task.get("actions", [])
        if self.current_step_idx >= len(actions):
            return "Task already finished. Call reset() for next sample."

        step = actions[self.current_step_idx]
        pos_candidates = step.get("pos_candidates", []) or []
        neg_candidates = step.get("neg_candidates", []) or []
        pos_candidates = [c for c in pos_candidates if c.get("rank", 0) < self.top_k]
        neg_candidates = [c for c in neg_candidates if c.get("rank", 0) < self.top_k]
        candidate_ids = [
            c["backend_node_id"]
            for c in pos_candidates + neg_candidates
            if isinstance(c, dict)
        ]

        action_reprs = self.current_task.get("action_reprs", []) or []
        sample = {
            "cleaned_html": step.get("cleaned_html", "") or "",
            "confirmed_task": self.current_task.get("confirmed_task", ""),
            "previous_actions": action_reprs[: self.current_step_idx],
            "operation": step.get("operation", {}),
        }

        seq_context, seq_in, _, _ = format_input_multichoice(
            sample, candidate_ids, gt=-1, keep_html_brackets=True
        )
        return f"'''\n{seq_context}\n'''\n\n{seq_in}"

    def _build_history_observation(self) -> str:
        """Return only action history for steps after the first."""
        if self.current_task is None:
            return "No active Mind2Web task. Call reset() first."

        actions = self.current_task.get("actions", [])
        if self.current_step_idx >= len(actions):
            return "Task already finished. Call reset() for next sample."

        step = actions[self.current_step_idx]
        pos_candidates = step.get("pos_candidates", []) or []
        neg_candidates = step.get("neg_candidates", []) or []
        pos_candidates = [c for c in pos_candidates if c.get("rank", 0) < self.top_k]
        neg_candidates = [c for c in neg_candidates if c.get("rank", 0) < self.top_k]
        candidate_ids = [
            c["backend_node_id"]
            for c in pos_candidates + neg_candidates
            if isinstance(c, dict)
        ]

        sample = {
            "cleaned_html": step.get("cleaned_html", "") or "",
            "confirmed_task": self.current_task.get("confirmed_task", ""),
            "previous_actions": self.action_history,
            "operation": step.get("operation", {}),
        }

        _, seq_in, _, _ = format_input_multichoice(
            sample, candidate_ids, gt=-1, keep_html_brackets=True
        )
        return seq_in

    def _parse_llm_action(self, text: str) -> dict[str, Any]:
        """Parse Answer/Action/Value format from LLM output."""
        text = text.strip()
        answer = re.search(r"Answer:\s*([A-Z])", text)
        action = re.search(r"Action:\s*(CLICK|SELECT|TYPE)", text)
        value = re.search(r"Value:\s*(.*)$", text, re.MULTILINE)
        return {
            "choice": answer.group(1) if answer else "A",
            "op": action.group(1) if action else "",
            "value": value.group(1).strip() if value else "",
        }

    def _is_action_correct(
        self,
        pred: dict[str, Any],
        operation: dict[str, Any],
        pos_candidates: list[dict[str, Any]],
    ) -> bool:
        pred_op = str(pred.get("op", "")).upper().strip()
        gold_op = str(operation.get("op", "")).upper().strip()

        if self.exact_op_match and pred_op != gold_op:
            return False

        pred_choice = str(pred.get("choice", "")).strip().upper()
        pred_node_id = str(pred.get("backend_node_id", "")).strip()

        pos_ids = {
            str(c.get("backend_node_id", "")).strip()
            for c in pos_candidates
            if isinstance(c, dict)
        }
        pos_ids.discard("")

        if pred_node_id and pred_node_id in pos_ids:
            return True

        if pred_choice and pred_choice != "A":
            idx = ord(pred_choice) - ord("B")
            if 0 <= idx < len(pos_candidates):
                return True

        # Allow "A" only when positive candidates are empty.
        if pred_choice == "A" and not pos_ids:
            return True

        return False

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)

        if seed is not None:
            task_idx = seed % len(self.dataset)
        else:
            task_idx = self.current_idx
            self.current_idx = (self.current_idx + 1) % len(self.dataset)

        self.current_task = self.dataset[task_idx]
        self.current_step_idx = 0
        self.total_steps = 0
        self.correct_steps = 0
        self.action_history = []

        info = {
            "task_index": task_idx,
            "annotation_id": self.current_task.get("annotation_id", ""),
            "website": self.current_task.get("website", ""),
            "domain": self.current_task.get("domain", ""),
            "subdomain": self.current_task.get("subdomain", ""),
            "num_steps": len(self.current_task.get("actions", []) or []),
            "split": self.split,
            "reward_mode": self.reward_mode,
        }
        return self._build_observation(), info

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self.current_task is None:
            return (
                "No active Mind2Web sample. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_active_sample"},
            )

        actions = self.current_task.get("actions", []) or []
        if self.current_step_idx >= len(actions):
            return (
                "Task already finished. Call reset() for next sample.",
                0.0,
                True,
                False,
                {"error": "task_finished"},
            )

        step_data = actions[self.current_step_idx]
        operation = step_data.get("operation", {}) or {}
        pos_candidates = step_data.get("pos_candidates", []) or []

        parsed = self._parse_llm_action(action)
        is_correct = self._is_action_correct(parsed, operation, pos_candidates)

        self.total_steps += 1
        if is_correct:
            self.correct_steps += 1

        pred_op = parsed.get("op", "")
        pred_val = parsed.get("value", "")
        pred_choice = parsed.get("choice", "A")
        self.action_history.append(
            f"step={self.current_step_idx + 1}, op={pred_op}, choice={pred_choice}, value={pred_val}"
        )

        self.current_step_idx += 1
        terminated = self.current_step_idx >= len(actions)
        truncated = False
        if not terminated and self.total_steps >= self.max_steps:
            truncated = True
            terminated = True

        reward = 0.0
        if self.reward_mode == "step":
            reward = 1.0 if is_correct else 0.0
        elif terminated:
            reward = (
                float(self.correct_steps) / float(self.total_steps)
                if self.total_steps > 0
                else 0.0
            )

        info = {
            "step_index": self.current_step_idx - 1,
            "is_correct": is_correct,
            "gold_op": str(operation.get("op", "")).upper().strip(),
            "gold_value": str(operation.get("value", "") or ""),
            "num_pos_candidates": len(pos_candidates),
            "correct_steps": self.correct_steps,
            "total_steps": self.total_steps,
            "annotation_id": self.current_task.get("annotation_id", ""),
            "website": self.current_task.get("website", ""),
            "split": self.split,
        }

        if terminated:
            info["episode_accuracy"] = (
                float(self.correct_steps) / float(self.total_steps)
                if self.total_steps > 0
                else 0.0
            )
            info["final_reward_mode"] = self.reward_mode
            self.current_task = None

            observation = (
                "Mind2Web task completed.\n"
                f"Correct steps: {self.correct_steps}/{self.total_steps}\n"
                f"Episode accuracy: {info['episode_accuracy']:.4f}"
            )
            return observation, reward, terminated, truncated, info

        return self._build_history_observation(), reward, terminated, truncated, info
