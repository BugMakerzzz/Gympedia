"""
GEM-style environment wrapper for SWE-smith evaluation.
One instance corresponds to one episode.
"""

import json
from pathlib import Path
from typing import Optional, Tuple

from datasets import load_dataset
from swebench.harness.constants import (
    KEY_INSTANCE_ID,
    KEY_MODEL,
    KEY_PREDICTION,
    LOG_REPORT,
    RUN_EVALUATION_LOG_DIR,
)
from swebench.inference.make_datasets.utils import extract_diff
from swesmith.constants import HF_DATASET
from swesmith.harness.eval import run_evaluation


PATCH_EXAMPLE = """--- a/file.py
+++ b/file.py
@@ -1,3 +1,4 @@
-def add(a, b):
-    return a - b
+def add(a, b):
+    # Fix incorrect operation
+    return a + b
"""


def make_swesmith_prompt(problem_statement: str, instance: dict) -> str:
    """Build a simple SWE-style prompt when no preprocessed prompt exists."""
    repo = instance.get("repo", "unknown")
    instance_id = instance.get(KEY_INSTANCE_ID, "unknown")
    return "\n".join(
        [
            "You are given a code repository and an issue statement.",
            "Generate a single unified diff patch that fixes the issue.",
            "",
            "<issue>",
            f"Repository: {repo}",
            f"Instance ID: {instance_id}",
            "",
            problem_statement,
            "</issue>",
            "",
            "Respond with patch only in unified diff format.",
            "<patch>",
            PATCH_EXAMPLE,
            "</patch>",
        ]
    )


class SWESmithEnv:
    """
    GEM-style environment for SWE-smith.
    One instance = one step/episode.
    """

    def __init__(
        self,
        dataset_path: str = HF_DATASET,
        split: str = "train",
        predictions_path: Optional[str] = None,
        run_id: str = "gem-swesmith-eval",
        workers: int = 1,
        f2p_only: bool = False,
    ):
        self.dataset_path = dataset_path
        self.split = split
        self.dataset = self._load_dataset(dataset_path, split)
        self.predictions = self._load_predictions(predictions_path)

        self.run_id = run_id
        self.workers = workers
        self.f2p_only = f2p_only

        self.current_idx = 0
        self.current_instance = None
        self.current_pred = None

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict]:
        """
        Load the next unevaluated instance.
        Returns (observation, info).
        """
        while self.current_idx < len(self.dataset):
            instance = self.dataset[self.current_idx]
            instance_id = instance[KEY_INSTANCE_ID]

            pred = self.predictions.get(instance_id)
            if pred is None:
                pred = {
                    KEY_INSTANCE_ID: instance_id,
                    KEY_MODEL: "gem-model",
                    KEY_PREDICTION: "",
                }

            report_file = RUN_EVALUATION_LOG_DIR / self.run_id / instance_id / LOG_REPORT
            if report_file.exists():
                self.current_idx += 1
                continue

            self.current_instance = instance
            self.current_pred = pred
            self.current_idx += 1

            observation = self._build_observation(instance)
            info = {
                "instance_id": instance_id,
                "prediction": pred,
                "raw_instance": instance,
            }
            return observation, info

        return "ALL_DONE", {"completed": True}

    def _build_observation(self, instance: dict) -> str:
        """
        Build prompt by priority:
        1) text
        2) text_inputs
        3) problem_statement -> generated simple prompt
        """
        prompt_text = instance.get("text")
        if isinstance(prompt_text, str) and prompt_text.strip():
            return prompt_text

        prompt_text_inputs = instance.get("text_inputs")
        if isinstance(prompt_text_inputs, str) and prompt_text_inputs.strip():
            return prompt_text_inputs

        problem_statement = instance.get("problem_statement", "")
        return make_swesmith_prompt(problem_statement, instance)

    def step(self, action: str) -> Tuple[str, float, bool, bool, dict]:
        """
        Evaluate one prediction patch.
        Returns (observation, reward, terminated, truncated, info).
        """
        if self.current_instance is None:
            return "No instance to evaluate", 0.0, True, True, {"error": "Call reset() first"}

        model_patch = extract_diff(action)
        if model_patch is not None:
            model_patch = model_patch.strip()
        if not model_patch:
            instance_id = self.current_instance[KEY_INSTANCE_ID]
            self._clear_current()
            return (
                "No valid patch found in model output. Please provide a unified diff patch.",
                0.0,
                True,
                True,
                {"error": "empty_or_invalid_patch", "instance_id": instance_id},
            )

        model_name = self.current_pred.get(KEY_MODEL, "gem-model") if self.current_pred else "gem-model"
        pred = {
            KEY_INSTANCE_ID: self.current_instance[KEY_INSTANCE_ID],
            KEY_MODEL: model_name,
            KEY_PREDICTION: model_patch,
        }

        try:
            result = run_evaluation(
                pred=pred,
                instance=self.current_instance,
                run_id=self.run_id,
                f2p_only=self.f2p_only,
                is_gold=False,
            )

            resolved = bool(result.get("resolved", False))
            reward = 1.0 if resolved else 0.0
            terminated = True
            truncated = result.get("status") in {"timeout", "error"}

            instance_id = self.current_instance[KEY_INSTANCE_ID]
            report_file = RUN_EVALUATION_LOG_DIR / self.run_id / instance_id / LOG_REPORT
            info = {
                "instance_id": instance_id,
                "status": result.get("status", "unknown"),
                "resolved": resolved,
                "model_patch": model_patch,
            }
            if report_file.exists():
                info["report"] = json.loads(report_file.read_text())

            observation = f"Evaluation completed for {instance_id}. Resolved: {resolved}"

        except Exception as exc:
            observation = f"Error: {str(exc)}"
            reward = 0.0
            terminated = True
            truncated = True
            info = {
                "error": str(exc),
                "instance_id": self.current_instance[KEY_INSTANCE_ID],
            }

        self._clear_current()
        return observation, reward, terminated, truncated, info

    def close(self):
        """No persistent client to close in SWE-smith wrapper."""
        return None

    def _clear_current(self):
        self.current_instance = None
        self.current_pred = None

    def _load_dataset(self, dataset_path: str, split: str):
        """Load dataset from json/jsonl/HF dataset."""
        if dataset_path.endswith(".json"):
            with open(dataset_path) as f:
                dataset = json.load(f)
            return dataset

        if dataset_path.endswith(".jsonl"):
            with open(dataset_path) as f:
                return [json.loads(line) for line in f]

        if dataset_path == HF_DATASET:
            return list(load_dataset(dataset_path, split=split))

        raise ValueError(
            "dataset_path must be one of: SWE-bench/SWE-smith, *.json, *.jsonl"
        )

    def _load_predictions(self, predictions_path: Optional[str]) -> dict:
        """Load optional predictions (json/jsonl) keyed by instance_id."""
        if not predictions_path:
            return {}

        path = Path(predictions_path)
        if not path.exists():
            return {}

        if path.suffix == ".json":
            raw = json.loads(path.read_text())
        elif path.suffix == ".jsonl":
            raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        else:
            raise ValueError("predictions_path must be *.json or *.jsonl")

        if isinstance(raw, dict):
            return raw
        if isinstance(raw, list):
            return {item[KEY_INSTANCE_ID]: item for item in raw}

        raise ValueError("Unsupported predictions format")
