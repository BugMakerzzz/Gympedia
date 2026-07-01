"""Env for MBPP code generation dataset."""

import json
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

from datasets import Dataset, DatasetDict, load_dataset

from gem.core import Env
from gem.utils.parsing import extract_code_from_model
from gem.utils.sandbox import run_python

logger = logging.getLogger(__name__)


class MBPPEnv(Env):
    """Multi-turn MBPP coding environment in GEM interface."""

    def __init__(
        self,
        dataset_name: Optional[str] = "mbpp",
        split: Optional[str] = "test",
        question_key: str = "text",
        test_key: str = "test_list",
        seed: int = 0,
        max_workers: int = 5,
        max_tests: int = 12,
        max_steps: int = 10,
        sandbox_type: str = "none",
        **_,
    ):
        super().__init__()
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.seed = seed
        self.question_key = question_key
        self.test_key = test_key
        self.max_tests = max_tests
        self.max_steps = max_steps
        self.sandbox_type = sandbox_type
        self.max_workers = max_workers
        self.thread_pool_executer = ThreadPoolExecutor(max_workers=max_workers)

        if dataset_name == "mbpp":
            bundled_jsonl = Path(__file__).with_name("mbpp.jsonl")
            if bundled_jsonl.exists():
                logger.info("Loading MBPP from bundled file: %s", bundled_jsonl)
                dataset = self._load_local_dataset(bundled_jsonl, split=split)
            else:
                dataset = load_dataset(dataset_name)
        else:
            dataset = load_dataset(dataset_name)

        if isinstance(dataset, DatasetDict):
            if split is not None and split in dataset:
                dataset = dataset[split]
            elif len(list(dataset.keys())) == 1:
                dataset = dataset[list(dataset.keys())[0]]
            else:
                raise ValueError(
                    f"Dataset {dataset_name} has multiple splits. "
                    f"Please specify one of: {list(dataset.keys())}"
                )
        assert isinstance(dataset, Dataset), f"Expected a Dataset, got {type(dataset)}"

        self.dataset_name = dataset_name or str(dataset_path)
        self.dataset = dataset.shuffle(seed=self.seed)
        self.dataset_iter = iter(self.dataset)
        self.epoch = 0
        self.current_sample: dict[str, Any] = {}
        self.first_obs = ""
        self.tests: list[str] = []
        self.test_setup_code = ""
        self._steps = 0
        self._done = False

    def step(
        self, action: str
    ) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._done:
            return "Episode already done. Call reset().", 0.0, True, False, {
                "error": "episode_done"
            }

        self._steps += 1
        model_code = extract_code_from_model(action)
        if model_code is None:
            truncated = self._steps >= self.max_steps
            self._done = truncated
            return (
                "No Python code block detected. Please return your solution in a markdown Python code block.",
                -0.1,
                False,
                truncated,
                {
                    "error": "missing_code_block",
                    "step_count": self._steps,
                    "max_steps": self.max_steps,
                },
            )

        failed_tests = self._collect_failed_tests(model_code)
        if not failed_tests:
            self._done = True
            return (
                "You have passed all test cases.",
                1.0,
                True,
                False,
                {
                    "passed": True,
                    "step_count": self._steps,
                    "max_steps": self.max_steps,
                },
            )

        truncated = self._steps >= self.max_steps
        self._done = truncated
        failed_text = "\n".join(failed_tests)
        obs = f"The following test cases failed:\n{failed_text}"
        return (
            obs,
            0.0,
            False,
            truncated,
            {
                "passed": False,
                "failed_tests": failed_tests,
                "step_count": self._steps,
                "max_steps": self.max_steps,
            },
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        """Sample one MBPP problem and return the prompt as first observation."""
        super().reset(seed)
        self._steps = 0
        self._done = False
        if seed is not None:
            data = random.choice(self.dataset)
        else:
            try:
                data = next(self.dataset_iter)
            except StopIteration:
                self.epoch += 1
                self.dataset = self.dataset.shuffle(seed=self.seed + self.epoch)
                self.dataset_iter = iter(self.dataset)
                data = next(self.dataset_iter)

        self.current_sample = dict(data)
        self.tests = self._normalize_tests(data.get(self.test_key))
        self.test_setup_code = self._build_test_setup(data)

        prompt = self._resolve_prompt(data)
        tests_text = "\n".join(self.tests)
        self.first_obs = (
            "You are an expert Python programmer, and here is your task:\n"
            f"{prompt}\n\n"
            "Your code should pass these tests:\n"
            f"{tests_text}\n\n"
            "Return only Python code wrapped in a markdown code block."
        )
        return self.first_obs, {}

    def _resolve_prompt(self, data: dict[str, Any]) -> str:
        for key in [self.question_key, "prompt", "problem", "text"]:
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        raise ValueError(
            f"Cannot find a prompt field in MBPP sample. Available keys: {list(data.keys())}"
        )

    def _normalize_tests(self, tests_raw: Any) -> list[str]:
        if tests_raw is None:
            return []
        if isinstance(tests_raw, str):
            stripped = tests_raw.strip()
            if not stripped:
                return []
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return [stripped]
            return self._normalize_tests(parsed)
        if isinstance(tests_raw, list):
            return [str(t).strip() for t in tests_raw if str(t).strip()][: self.max_tests]
        return [str(tests_raw).strip()] if str(tests_raw).strip() else []

    def _build_test_setup(self, data: dict[str, Any]) -> str:
        chunks: list[str] = []
        for key in ["test_setup_code", "test_imports", "setup_code"]:
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                chunks.append(value.strip())
            elif isinstance(value, list):
                items = [str(item).strip() for item in value if str(item).strip()]
                if items:
                    chunks.append("\n".join(items))
        return "\n".join(chunks).strip()

    def _run_one_assert(self, model_code: str, test_case: str):
        full_code = "\n\n".join(
            part for part in [self.test_setup_code, model_code, test_case] if part
        )
        return run_python(full_code, self.sandbox_type, "")

    def _collect_failed_tests(self, model_code: str) -> list[str]:
        if not self.tests:
            return ["<no_test_cases_available>"]
        jobs = [(model_code, test_case) for test_case in self.tests]
        results = list(
            self.thread_pool_executer.map(
                lambda args: self._run_one_assert(*args),
                jobs,
            )
        )
        failed_tests = [
            test_case
            for test_case, (success, _, _) in zip(self.tests, results)
            if not success
        ]
        return failed_tests

    def _load_local_dataset(self, dataset_path: Path, split: Optional[str]) -> Dataset:
        if dataset_path.is_dir():
            json_path = dataset_path / "sanitized-mbpp.json"
            jsonl_path = dataset_path / "mbpp.jsonl"
            if json_path.exists():
                dataset_path = json_path
            elif jsonl_path.exists():
                dataset_path = jsonl_path
            else:
                raise FileNotFoundError(
                    f"No MBPP data file found under directory: {dataset_path}"
                )

        if not dataset_path.exists():
            raise FileNotFoundError(f"MBPP data file not found: {dataset_path}")

        if dataset_path.suffix == ".jsonl":
            items: list[dict[str, Any]] = []
            with dataset_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    items.append(json.loads(line))
            return Dataset.from_list(items)

        if dataset_path.suffix == ".json":
            with dataset_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                if split and split in data and isinstance(data[split], list):
                    return Dataset.from_list(data[split])
                for key in ["test", "train", "validation"]:
                    if key in data and isinstance(data[key], list):
                        return Dataset.from_list(data[key])
                raise ValueError(
                    f"Unsupported JSON structure in {dataset_path}; expected list or split dict."
                )
            if isinstance(data, list):
                return Dataset.from_list(data)
            raise ValueError(f"Unsupported JSON data type in {dataset_path}: {type(data)}")

        raise ValueError(
            f"Unsupported MBPP dataset file type: {dataset_path.suffix}. "
            f"Use .json or .jsonl."
        )

    def get_state(self) -> dict[str, Any]:
        return {
            "first_obs": self.first_obs,
            "tests": self.tests,
            "test_setup_code": self.test_setup_code,
            "current_sample": self.current_sample,
            "_steps": self._steps,
            "_done": self._done,
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self.first_obs = state["first_obs"]
        self.tests = state["tests"]
        self.test_setup_code = state.get("test_setup_code", "")
        self.current_sample = state.get("current_sample", {})
        self._steps = state.get("_steps", 0)
        self._done = state.get("_done", False)
