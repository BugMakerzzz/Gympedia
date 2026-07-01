"""GEM environment wrapper for ScienceAgentBench."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

from datasets import load_dataset

from gem.core import Env
from .run_eval import compute_scores as official_compute_scores


OPENAI_BASE_URL = None
OPENAI_API_KEY = None

# Mirrors agent.py prompts from the original ScienceAgentBench repo
SYSTEM_PROMPT = (
    "You are an expert Python programming assistant that helps scientist users to write "
    "high-quality code to solve their tasks.\n"
    "Given a user request, you are expected to write a complete program that accomplishes "
    "the requested task and save any outputs in the correct format.\n"
    "Please wrap your program in a code block that specifies the script type, python. For example:\n"
    "```python\n"
    "print(\"Hello World!\")\n"
    "```"
)

SELF_DEBUG_PROMPT = (
    "The user may execute your code and report any exceptions and error messages.\n"
    "Please address the reported issues and respond with a fixed, complete program."
)

FORMAT_PROMPT = (
    "Please keep your response concise and do not use a code block if it's not intended to be executed.\n"
    "Please do not suggest a few line changes, incomplete program outline, or partial code that requires "
    "the user to modify.\n"
    "Please do not use any interactive Python commands in your program, such as `!pip install numpy`, "
    "which will cause execution errors."
)

REQUEST_PROMPT = "Here's the user request you need to work on:"

DATA_INFO_PROMPT = (
    "You can access the dataset at `{dataset_path}`. Here is the directory structure of the dataset:\n"
    "```\n"
    "{dataset_folder_tree}\n"
    "```\n"
    "Here are some helpful previews for the dataset file(s):\n"
    "{dataset_preview}"
)


@dataclass
class _ScienceTask:
    instance_id: str
    domain: str
    task_inst: str
    dataset_folder_tree: str
    dataset_preview: str
    output_fname: str
    eval_script_name: str
    gold_program_name: str
    domain_knowledge: str
    # runtime state for self-debug
    last_program: str = field(default="", compare=False)
    debug_turns: int = field(default=0, compare=False)


class ScienceAgentBenchEnv(Env):
    """ScienceAgentBench environment in GEM interface.

    Aligns with the original run_infer.py evaluation flow:
    - System prompt instructs model to return ```python``` code blocks
    - use_knowledge adds domain knowledge to the prompt
    - use_self_debug keeps the task alive across steps, feeding execution
      errors back as observations so the model can iterate on fixes
    - conda_env optionally runs programs inside a conda environment,
      matching the original sci-agent-eval conda setup
    """

    def __init__(
        self,
        benchmark_path: Optional[str] = None,
        local_dataset_path: Optional[str] = None,
        instance_ids: Optional[list[str]] = None,
        max_instances: Optional[int] = None,
        include_domain_knowledge: bool = False,
        use_self_debug: bool = False,
        prediction_dir: str = "pred_programs",
        execution_timeout: int = 900,
        conda_env: Optional[str] = None,
        dataset_split: str = "verified",
        max_debug_turns: int = 10,
        openai_api_key: Optional[str] = OPENAI_API_KEY,
        openai_base_url: Optional[str] = OPENAI_BASE_URL,
        seed: int = 0,
        **_,
    ):
        super().__init__()
        self.seed = seed
        self._idx = 0
        self._root = Path(__file__).resolve().parent

        if benchmark_path is None:
            self.benchmark_path = self._root / "benchmark"
        else:
            bench = Path(benchmark_path)
            self.benchmark_path = bench if bench.is_absolute() else self._root / bench

        self.local_dataset_path = self._resolve_local_dataset_path(local_dataset_path)
        self.include_domain_knowledge = include_domain_knowledge
        self.use_self_debug = use_self_debug
        self.prediction_dir = self._resolve_prediction_dir(prediction_dir)
        self.execution_timeout = execution_timeout
        self.conda_env = conda_env
        self.dataset_split = dataset_split
        self.max_debug_turns = max_debug_turns
        self._current: Optional[_ScienceTask] = None

        self._set_runtime_env(openai_api_key=openai_api_key, openai_base_url=openai_base_url)
        self._tasks = self._load_tasks(instance_ids=instance_ids, max_instances=max_instances)
        if not self._tasks:
            raise ValueError("No ScienceAgentBench tasks loaded.")

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _resolve_prediction_dir(self, prediction_dir: str) -> Path:
        path = Path(prediction_dir)
        if not path.is_absolute():
            path = self._root / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _set_runtime_env(self, openai_api_key: Optional[str], openai_base_url: Optional[str]) -> None:
        resolved_key = openai_api_key or OPENAI_API_KEY
        resolved_base = openai_base_url or OPENAI_BASE_URL
        if resolved_key:
            os.environ["OPENAI_API_KEY"] = resolved_key
        if resolved_base:
            os.environ["OPENAI_BASE_URL"] = resolved_base

    def _resolve_local_dataset_path(self, local_dataset_path: Optional[str]) -> Optional[Path]:
        candidate_paths: list[Path] = []
        if local_dataset_path:
            candidate_paths.append(Path(local_dataset_path).expanduser())
        else:
            candidate_paths.append(Path("/data/ljc/data/ScienceAgentBench"))
            for parent in [self._root, *self._root.parents]:
                candidate_paths.append(parent / "data" / "ScienceAgentBench")

        for candidate in candidate_paths:
            resolved = candidate if candidate.is_absolute() else (self._root / candidate).resolve()
            if resolved.exists() and (resolved / "ScienceAgentBench.csv").exists():
                return resolved

        if local_dataset_path:
            raise FileNotFoundError(
                "Local ScienceAgentBench dataset path not found or incomplete: "
                f"{candidate_paths[0]} (missing ScienceAgentBench.csv)"
            )
        return None

    def _load_tasks(self, instance_ids: Optional[list[str]], max_instances: Optional[int]) -> list[_ScienceTask]:
        if self.local_dataset_path is not None:
            try:
                dataset = load_dataset(str(self.local_dataset_path), split=self.dataset_split)
            except Exception as e:
                raise RuntimeError(
                    "Failed to load local ScienceAgentBench dataset. "
                    f"path={self.local_dataset_path}, split='{self.dataset_split}', error={e}"
                ) from e
        else:
            dataset = load_dataset("osunlp/ScienceAgentBench", split=self.dataset_split)

        selected = set(str(x) for x in instance_ids) if instance_ids else None

        tasks: list[_ScienceTask] = []
        for example in dataset:
            inst_id = str(example.get("instance_id", ""))
            if selected is not None and inst_id not in selected:
                continue
            task = _ScienceTask(
                instance_id=inst_id,
                domain=str(example.get("domain", "")),
                task_inst=str(example.get("task_inst", "")),
                dataset_folder_tree=str(example.get("dataset_folder_tree", "")),
                dataset_preview=str(example.get("dataset_preview", "")),
                output_fname=str(example.get("output_fname", "")),
                eval_script_name=str(example.get("eval_script_name", "")),
                gold_program_name=str(example.get("gold_program_name", "")),
                domain_knowledge=str(example.get("domain_knowledge", "")),
            )
            tasks.append(task)
            if max_instances is not None and len(tasks) >= max_instances:
                break
        return tasks

    def __len__(self) -> int:
        return len(self._tasks)

    # ------------------------------------------------------------------
    # Observation building — mirrors agent.py get_sys_msg()
    # ------------------------------------------------------------------

    def _infer_dataset_path(self, task: _ScienceTask) -> str:
        first_line = task.dataset_folder_tree.strip().splitlines()[0] if task.dataset_folder_tree.strip() else ""
        match = re.match(r"^\|--\s*(.+?)\/?\s*$", first_line)
        if not match:
            return str(self.benchmark_path / "datasets")
        dataset_folder = match.group(1)
        return str(self.benchmark_path / "datasets" / dataset_folder)

    def _build_observation(self, task: _ScienceTask) -> str:
        parts = [SYSTEM_PROMPT]
        if self.use_self_debug:
            parts += ["", SELF_DEBUG_PROMPT]
        parts += ["", FORMAT_PROMPT, "", REQUEST_PROMPT]

        parts.append("\n" + task.task_inst)
        if self.include_domain_knowledge and task.domain_knowledge:
            parts.append(str(task.domain_knowledge))

        parts.append(
            "\n" + DATA_INFO_PROMPT.format(
                dataset_path=self._infer_dataset_path(task),
                dataset_folder_tree=task.dataset_folder_tree,
                dataset_preview=task.dataset_preview,
            )
        )
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # reset
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        total = len(self)
        if seed is not None:
            idx = seed % total
        else:
            idx = self._idx
            self._idx = (self._idx + 1) % total

        task = self._tasks[idx]
        task.last_program = ""
        task.debug_turns = 0
        self._current = task
        observation = self._build_observation(task)
        info = {
            "task_type": "scienceagentbench",
            "instance_id": task.instance_id,
            "domain": task.domain,
            "output_fname": task.output_fname,
            "eval_script_name": task.eval_script_name,
            "gold_program_name": task.gold_program_name,
            "benchmark_path": str(self.benchmark_path),
        }
        return observation, info

    # ------------------------------------------------------------------
    # Action parsing — prioritise ```python``` blocks, JSON as fallback
    # ------------------------------------------------------------------

    def _extract_python_block(self, text: str) -> Optional[str]:
        """Extract the first ```python ... ``` block from model output."""
        match = re.search(r"```python(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        # bare code fence without language tag
        match = re.search(r"```(.*?)```", text, re.DOTALL)
        if match:
            candidate = match.group(1).strip()
            if candidate:
                return candidate
        return None

    def _extract_json_blob(self, text: str) -> Optional[dict[str, Any]]:
        value = text.strip()
        if value.startswith("```"):
            value = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", value)
            value = re.sub(r"\n?```$", "", value).strip()
        candidate_match = re.search(r"\{[\s\S]*\}", value)
        candidates = [value]
        if candidate_match:
            candidates.append(candidate_match.group(0))
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    def _resolve_program_path(self, action: Any, task: _ScienceTask) -> tuple[Path, bool]:
        """
        Resolution order (mirrors original ScienceAgent.write_program logic):
        1. JSON {"program_path": "..."} — path to an existing file
        2. JSON {"code": "..."}         — inline code to write
        3. ```python ... ```            — code block (original default format)
        4. Plain path string
        5. Raw text treated as code
        """
        if isinstance(action, dict):
            payload = action
        else:
            payload = self._extract_json_blob(str(action)) if not self._extract_python_block(str(action)) else None

        if isinstance(payload, dict):
            path_value = str(payload.get("program_path", "")).strip()
            code_value = payload.get("code")
            if path_value:
                path = Path(path_value).expanduser()
                if not path.is_absolute():
                    path = self._root / path
                return path, False
            if isinstance(code_value, str) and code_value.strip():
                out_path = self.prediction_dir / f"pred_{task.gold_program_name}"
                out_path.write_text(code_value.strip() + "\n", encoding="utf-8")
                return out_path, True

        raw_text = str(action)

        # Prefer ```python``` block (original agent format)
        code_from_block = self._extract_python_block(raw_text)
        if code_from_block:
            out_path = self.prediction_dir / f"pred_{task.gold_program_name}"
            out_path.write_text(code_from_block + "\n", encoding="utf-8")
            return out_path, True

        # Plain path string
        stripped = raw_text.strip()
        if "\n" not in stripped and len(stripped) < 1024:
            maybe_path = Path(stripped).expanduser()
            if not maybe_path.is_absolute():
                maybe_path = self._root / maybe_path
            try:
                if maybe_path.exists():
                    return maybe_path.resolve(), False
            except OSError:
                pass

        # Fallback: treat entire response as raw code
        out_path = self.prediction_dir / f"pred_{task.gold_program_name}"
        out_path.write_text(stripped + "\n", encoding="utf-8")
        return out_path, True

    # ------------------------------------------------------------------
    # Execution helpers
    # ------------------------------------------------------------------

    def _build_run_cmd(self, program_path: Path) -> list[str]:
        if self.conda_env:
            return ["conda", "run", "-n", self.conda_env, "python", str(program_path)]
        return [sys.executable, str(program_path)]

    def _run_program(self, program_path: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self._build_run_cmd(program_path),
            cwd=str(self._root),
            capture_output=True,
            text=True,
            timeout=self.execution_timeout,
            check=False,
        )

    def _task_to_example(self, task: _ScienceTask) -> dict[str, str]:
        return {
            "instance_id": task.instance_id,
            "task_inst": task.task_inst,
            "output_fname": task.output_fname,
            "eval_script_name": task.eval_script_name,
            "gold_program_name": task.gold_program_name,
        }

    def _evaluate_official(self, task: _ScienceTask) -> tuple[int, float, int, Any]:
        example = self._task_to_example(task)
        valid_program, codebert_score, success_rate, log_info = official_compute_scores(
            example,
            eval_program_path=str(self.benchmark_path / "eval_programs"),
            pred_program_path=str(self.prediction_dir),
            gold_program_path=str(self.benchmark_path / "gold_programs"),
        )
        return int(valid_program), float(codebert_score), int(success_rate), log_info

    # ------------------------------------------------------------------
    # step — with optional self-debug multi-turn
    # ------------------------------------------------------------------

    def step(self, action: Any) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._current is None:
            return (
                "No active ScienceAgentBench task. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_active_task"},
            )

        task = self._current

        try:
            program_path, generated_from_code = self._resolve_program_path(action, task)

            if not program_path.exists():
                obs = f"Program file not found: {program_path}"
                if self.use_self_debug:
                    return obs, 0.0, False, False, {
                        "task_type": "scienceagentbench",
                        "instance_id": task.instance_id,
                        "error": "program_not_found",
                        "program_path": str(program_path),
                    }
                self._current = None
                return obs, 0.0, True, True, {
                    "task_type": "scienceagentbench",
                    "instance_id": task.instance_id,
                    "error": "program_not_found",
                    "program_path": str(program_path),
                }

            # Align with official run_eval.py: always evaluate pred_programs/pred_<gold_program_name>.
            canonical_pred_path = self.prediction_dir / f"pred_{task.gold_program_name}"
            if program_path.resolve() != canonical_pred_path.resolve():
                canonical_pred_path.write_text(program_path.read_text(encoding="utf-8"), encoding="utf-8")
                program_path = canonical_pred_path

            # Early stopping: program unchanged after a debug attempt
            current_code = program_path.read_text(encoding="utf-8")
            if self.use_self_debug and task.last_program and current_code == task.last_program:
                self._current = None
                return (
                    "Program unchanged after debug attempt. Stopping.",
                    0.0,
                    True,
                    False,
                    {
                        "task_type": "scienceagentbench",
                        "instance_id": task.instance_id,
                        "error": "early_stop_unchanged",
                        "debug_turns": task.debug_turns,
                        "program_path": str(program_path),
                    },
                )
            task.last_program = current_code

            valid_program, codebert_score, success_rate, log_info = self._evaluate_official(task)
            reward = float(1.0 if success_rate == 1 else 0.0)

            if self.use_self_debug and success_rate != 1:
                task.debug_turns += 1
                if task.debug_turns >= self.max_debug_turns:
                    self._current = None
                    return (
                        f"Reached max self-debug turns ({self.max_debug_turns}). Last feedback:\n{log_info}",
                        0.0,
                        True,
                        False,
                        {
                            "task_type": "scienceagentbench",
                            "instance_id": task.instance_id,
                            "domain": task.domain,
                            "program_path": str(program_path),
                            "generated_from_code": generated_from_code,
                            "valid_program": valid_program,
                            "codebert_score": codebert_score,
                            "success_rate": success_rate,
                            "reward": reward,
                            "log_info": log_info,
                            "error": "max_debug_turns_reached",
                            "debug_turns": task.debug_turns,
                        },
                    )
                return str(log_info), 0.0, False, False, {
                    "task_type": "scienceagentbench",
                    "instance_id": task.instance_id,
                    "domain": task.domain,
                    "program_path": str(program_path),
                    "generated_from_code": generated_from_code,
                    "valid_program": valid_program,
                    "codebert_score": codebert_score,
                    "success_rate": success_rate,
                    "reward": 0.0,
                    "log_info": log_info,
                    "debug_turns": task.debug_turns,
                }

            self._current = None
            observation = (
                "ScienceAgentBench evaluation complete.\n"
                f"instance_id: {task.instance_id}\n"
                f"valid_program: {valid_program}\n"
                f"codebert_score: {codebert_score}\n"
                f"success_rate: {success_rate}\n"
                f"reward: {reward}"
            )
            return observation, reward, True, False, {
                "task_type": "scienceagentbench",
                "instance_id": task.instance_id,
                "domain": task.domain,
                "program_path": str(program_path),
                "generated_from_code": generated_from_code,
                "valid_program": valid_program,
                "codebert_score": codebert_score,
                "success_rate": success_rate,
                "reward": reward,
                "log_info": log_info,
                "debug_turns": task.debug_turns,
            }

        except subprocess.TimeoutExpired as e:
            self._current = None
            return (
                f"The program fails to finish execution within {self.execution_timeout} seconds. "
                "Please try to reduce the execution time of your implementation.",
                0.0,
                True,
                True,
                {
                    "task_type": "scienceagentbench",
                    "instance_id": task.instance_id,
                    "error": "timeout",
                    "timeout_seconds": self.execution_timeout,
                    "exception": str(e),
                },
            )
        except Exception as e:
            self._current = None
            return (
                f"ScienceAgentBench step failed: {e}",
                0.0,
                True,
                True,
                {
                    "task_type": "scienceagentbench",
                    "instance_id": task.instance_id,
                    "error": "step_exception",
                    "exception": str(e),
                },
            )
