"""GEM environment wrapper for DSBench data analysis/modeling tasks."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from ast import literal_eval
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env

# Timeout in seconds for model-submitted code execution
_CODE_EXEC_TIMEOUT = 300


def _read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                obj = literal_eval(line)
            if isinstance(obj, dict):
                records.append(obj)
    return records


def _extract_json_blob(text: str) -> Optional[dict[str, Any]]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    candidates = [text]
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _extract_code_block(text: str) -> Optional[str]:
    """Extract the first Python (or generic) fenced code block from text."""
    match = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", text)
    if match:
        return match.group(1)
    return None


def _extract_csv_path(text: str, workdir: Optional[Path] = None) -> Optional[Path]:
    """Extract a CSV file path from plain text or JSON.

    Tries JSON submission_path key first, then a bare CSV path pattern.
    Resolves relative paths against workdir if given.
    """
    blob = _extract_json_blob(text)
    if blob:
        for key in ("submission_path", "path", "output_path", "file_path"):
            if key in blob:
                candidate = str(blob[key]).strip()
                if candidate:
                    return _resolve_path(candidate, workdir)

    # Bare path: a line that ends with .csv (possibly surrounded by quotes)
    match = re.search(r'["\']?(/[\w\-./]+\.csv)["\']?', text)
    if match:
        return _resolve_path(match.group(1), workdir)

    # Relative path ending in .csv
    match = re.search(r'["\']?([\w\-./]+\.csv)["\']?', text)
    if match:
        return _resolve_path(match.group(1), workdir)

    return None


def _resolve_path(candidate: str, workdir: Optional[Path]) -> Path:
    p = Path(candidate).expanduser()
    if not p.is_absolute() and workdir is not None:
        p = workdir / p
    return p


@dataclass
class _AnalysisSample:
    challenge_id: str
    challenge_name: str
    year: int
    question_name: str
    introduction: str
    question_text: str
    answer: Any


@dataclass
class _ModelingSample:
    competition_name: str
    competition_url: str
    year: int
    task_text: str
    data_dir: Path
    answer_file: Path
    eval_script: Path
    sample_submission: Optional[Path]


class DSBenchEnv(Env):
    """DSBench environment in GEM interface."""

    def __init__(
        self,
        task_type: str = "analysis",
        data_root: Optional[str] = None,
        analysis_judge_model: str = "gpt-4o",
        seed: int = 0,
        **_,
    ):
        super().__init__()
        self._root = Path(__file__).resolve().parent
        self.seed = seed
        self.task_type = task_type
        self.data_root = self._resolve_data_root(data_root)
        self.analysis_judge_model = analysis_judge_model
        self._idx = 0

        self._analysis_samples: list[_AnalysisSample] = []
        self._modeling_samples: list[_ModelingSample] = []
        self._current: Optional[_AnalysisSample | _ModelingSample] = None
        self._analysis_judge = None

        # Per-episode working directory for code execution (modeling only)
        self._workdir: Optional[Path] = None

        if self.task_type not in {"analysis", "modeling"}:
            raise ValueError("task_type must be either 'analysis' or 'modeling'.")

        if self.task_type == "analysis":
            self._analysis_judge = self._build_analysis_judge()
            self._analysis_samples = self._load_analysis_samples()
            if not self._analysis_samples:
                raise ValueError("No DSBench analysis samples found.")
        else:
            self._modeling_samples = self._load_modeling_samples()
            if not self._modeling_samples:
                raise ValueError("No DSBench modeling samples found.")

    def _build_analysis_judge(self) -> Any:
        if not self.analysis_judge_model:
            raise ValueError("analysis_judge_model must be non-empty for analysis task.")
        from gem.utils.model import Model

        cfg = SimpleNamespace(
            model_name=self.analysis_judge_model,
            max_tokens=256,
            temperature=0.0,
            seed=42,
        )
        return Model(cfg)

    def _resolve_data_root(self, data_root: Optional[str]) -> Path:
        if data_root is None:
            return self._root
        path = Path(data_root)
        return path if path.is_absolute() else self._root / path

    def _load_analysis_samples(self) -> list[_AnalysisSample]:
        base = self.data_root / "data_analysis"
        spec_path = base / "data.json"
        data_dir = base / "data"
        if not spec_path.exists():
            raise FileNotFoundError(f"DSBench analysis spec not found: {spec_path}")
        if not data_dir.exists():
            raise FileNotFoundError(f"DSBench analysis data dir not found: {data_dir}")

        records = _read_jsonl_objects(spec_path)
        samples: list[_AnalysisSample] = []
        for record in records:
            challenge_id = str(record.get("id", ""))
            challenge_name = str(record.get("name", ""))
            year = int(record.get("year", -1))
            question_names = record.get("questions", [])
            answers = record.get("answers", [])
            if not isinstance(question_names, list) or not isinstance(answers, list):
                continue
            if not challenge_id:
                continue

            challenge_dir = data_dir / challenge_id
            intro_path = challenge_dir / "introduction.txt"
            introduction = ""
            if intro_path.exists():
                introduction = intro_path.read_text(encoding="utf-8")

            for idx, question_name in enumerate(question_names):
                if idx >= len(answers):
                    break
                q_name = str(question_name)
                question_path = challenge_dir / f"{q_name}.txt"
                if not question_path.exists():
                    continue
                question_text = question_path.read_text(encoding="utf-8")
                samples.append(
                    _AnalysisSample(
                        challenge_id=challenge_id,
                        challenge_name=challenge_name,
                        year=year,
                        question_name=q_name,
                        introduction=introduction,
                        question_text=question_text,
                        answer=answers[idx],
                    )
                )
        return samples

    def _find_sample_submission(self, data_dir: Path) -> Optional[Path]:
        candidates = sorted(data_dir.glob("*submission*.csv"))
        return candidates[0] if candidates else None

    def _load_modeling_samples(self) -> list[_ModelingSample]:
        base = self.data_root / "data_modeling"
        spec_path = base / "data.json"
        task_dir = base / "data" / "task"
        data_resplit_dir = base / "data" / "data_resplit"
        answers_dir = base / "data" / "answers"
        evaluation_dir = base / "evaluation"

        for p in [spec_path, task_dir, data_resplit_dir, answers_dir, evaluation_dir]:
            if not p.exists():
                raise FileNotFoundError(f"DSBench modeling path not found: {p}")

        records = _read_jsonl_objects(spec_path)
        samples: list[_ModelingSample] = []
        for record in records:
            name = str(record.get("name", ""))
            if not name:
                continue
            task_path = task_dir / f"{name}.txt"
            data_dir = data_resplit_dir / name
            answer_file = answers_dir / name / "test_answer.csv"
            eval_script = evaluation_dir / f"{name}_eval.py"
            if not (task_path.exists() and data_dir.exists() and answer_file.exists() and eval_script.exists()):
                continue
            task_text = task_path.read_text(encoding="utf-8")
            samples.append(
                _ModelingSample(
                    competition_name=name,
                    competition_url=str(record.get("url", "")),
                    year=int(record.get("year", -1)),
                    task_text=task_text,
                    data_dir=data_dir,
                    answer_file=answer_file,
                    eval_script=eval_script,
                    sample_submission=self._find_sample_submission(data_dir),
                )
            )
        return samples

    def __len__(self) -> int:
        if self.task_type == "analysis":
            return len(self._analysis_samples)
        return len(self._modeling_samples)

    def _cleanup_workdir(self) -> None:
        if self._workdir is not None and self._workdir.exists():
            shutil.rmtree(self._workdir, ignore_errors=True)
        self._workdir = None

    def _build_analysis_observation(self, sample: _AnalysisSample) -> str:
        return (
            "You are a data analyst. I will give you a background introduction and a data analysis question. "
            "You must answer the question. "
            "If the question is a multi-choice question and you are unsure which one is correct, you must guess an option. "
            "Please don't ask me any questions and give me the answer in the response.\n\n"
            f"Challenge: {sample.challenge_name} ({sample.year})\n\n"
            f"Introduction:\n{sample.introduction}\n\n"
            f"Question:\n{sample.question_text}"
        )

    def _build_modeling_observation(self, sample: _ModelingSample, workdir: Path) -> str:
        train_path = sample.data_dir / "train.csv"
        test_path = sample.data_dir / "test.csv"
        sample_submission = str(sample.sample_submission) if sample.sample_submission else "(not found)"
        return (
            "You are solving a DSBench data modeling task.\n"
            "Write Python code to train a model and save predictions to a CSV file.\n"
            "Submit code in a ```python ... ``` block — it will be executed automatically.\n"
            "You may run multiple code blocks across turns (the working directory persists).\n"
            "When your submission CSV is ready, return ONLY its absolute path, "
            "or JSON like {\"submission_path\": \"...\"}.\n\n"
            f"Competition: {sample.competition_name} ({sample.year})\n"
            f"URL: {sample.competition_url}\n\n"
            f"Task description:\n{sample.task_text}\n\n"
            f"Data directory: {sample.data_dir}\n"
            f"Train CSV: {train_path}\n"
            f"Test CSV: {test_path}\n"
            f"Sample submission: {sample_submission}\n"
            f"Working directory: {workdir}\n"
            "Your submission will be scored by the official DSBench evaluation script."
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        self._cleanup_workdir()

        total = len(self)
        if seed is not None:
            idx = seed % total
        else:
            idx = self._idx
            self._idx = (self._idx + 1) % total

        if self.task_type == "analysis":
            sample = self._analysis_samples[idx]
            self._current = sample
            observation = self._build_analysis_observation(sample)
            info = {
                "task_type": "analysis",
                "challenge_id": sample.challenge_id,
                "challenge_name": sample.challenge_name,
                "question_name": sample.question_name,
            }
            return observation, info

        sample = self._modeling_samples[idx]
        self._current = sample
        self._workdir = Path(tempfile.mkdtemp(prefix="dsbench_work_"))
        observation = self._build_modeling_observation(sample, self._workdir)
        info = {
            "task_type": "modeling",
            "competition_name": sample.competition_name,
            "data_dir": str(sample.data_dir),
            "eval_script": str(sample.eval_script),
            "workdir": str(self._workdir),
        }
        return observation, info

    def _extract_analysis_answer(self, action: str) -> Any:
        blob = _extract_json_blob(action)
        if blob:
            for key in ["answer", "final_answer", "response", "prediction"]:
                if key in blob:
                    return blob[key]
        return action.strip()

    def _analysis_correct(self, question: str, expected: Any, predicted: Any) -> tuple[bool, dict[str, Any]]:
        if self._analysis_judge is None:
            return False, {"judge_error": "analysis_judge_not_initialized"}

        prompt = (
            "Please judge whether the generated answer is right or wrong. "
            "We require that the correct answer to the prediction gives a clear answer, "
            "not just a calculation process or a disassembly of ideas. "
            f"The question is {question}. "
            f"The true answer is \n {expected}. \n "
            f"The predicted answer is \n {predicted}.\n "
            "If the predicted answer is right, please output True. "
            "Otherwise output False. "
            "Don't output any other text content. You only can output True or False."
        )
        judge_response = (
            self._analysis_judge.generate([{"role": "user", "content": prompt}]) or ""
        ).strip()
        if not judge_response:
            return False, {"judge_response": judge_response, "judge_error": "empty_judge_response"}
        return "true" in judge_response.lower(), {"judge_response": judge_response}

    def _execute_code(self, code: str) -> Tuple[str, bool]:
        """Execute Python code in the episode workdir. Returns (output, timed_out)."""
        assert self._workdir is not None
        script = self._workdir / "_run.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=_CODE_EXEC_TIMEOUT,
                cwd=str(self._workdir),
            )
        except subprocess.TimeoutExpired:
            return f"Code execution timed out after {_CODE_EXEC_TIMEOUT}s.", True
        except Exception as e:
            return f"Code execution failed: {e}", False

        parts = []
        if proc.stdout:
            parts.append(proc.stdout[-3000:])
        if proc.stderr:
            parts.append("STDERR:\n" + proc.stderr[-2000:])
        if proc.returncode != 0:
            parts.append(f"Exit code: {proc.returncode}")
        return "\n".join(parts) if parts else "(no output)", False

    def _score_submission(self, submission_path: Path, sample: _ModelingSample) -> Tuple[str, SupportsFloat, dict[str, Any]]:
        """Run the eval script and return (observation, reward, info)."""
        with tempfile.TemporaryDirectory(prefix="dsbench_eval_") as temp_dir:
            output_base = Path(temp_dir)
            (output_base / sample.competition_name).mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                str(sample.eval_script),
                "--path", str(output_base),
                "--name", sample.competition_name,
                "--answer_file", str(sample.answer_file),
                "--predict_file", str(submission_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
            except Exception as e:
                return (
                    f"Evaluation failed: {e}",
                    0.0,
                    {"task_type": "modeling", "error": "eval_exception",
                     "competition_name": sample.competition_name, "exception": str(e)},
                )

            result_path = output_base / sample.competition_name / "result.txt"
            if proc.returncode != 0 or not result_path.exists():
                return (
                    "Evaluation script failed.\n"
                    + (proc.stderr[-2000:] if proc.stderr else ""),
                    0.0,
                    {"task_type": "modeling", "error": "eval_script_failed",
                     "competition_name": sample.competition_name,
                     "return_code": proc.returncode,
                     "stdout": proc.stdout[-2000:],
                     "stderr": proc.stderr[-2000:]},
                )

            raw_score_text = result_path.read_text(encoding="utf-8").strip()
            try:
                raw_score = float(raw_score_text)
            except Exception:
                return (
                    f"Invalid evaluation score: {raw_score_text}",
                    0.0,
                    {"task_type": "modeling", "error": "invalid_score",
                     "competition_name": sample.competition_name,
                     "raw_score_text": raw_score_text},
                )

        reward, normalize_info = self._normalize_modeling_reward(sample, raw_score)
        observation = (
            f"Evaluation complete.\n"
            f"Competition: {sample.competition_name}\n"
            f"Raw score: {raw_score}\n"
            f"Reward: {reward}"
        )
        info = {
            "task_type": "modeling",
            "competition_name": sample.competition_name,
            "submission_path": str(submission_path),
            "raw_score": raw_score,
            "reward": reward,
            "eval_script": str(sample.eval_script),
            **normalize_info,
        }
        return observation, reward, info

    def _read_modeling_reference_score(self, path: Path) -> float:
        text = path.read_text(encoding="utf-8").strip()
        return float(text)

    def _normalize_modeling_reward(self, sample: _ModelingSample, raw_score: float) -> tuple[float, dict[str, Any]]:
        # Strictly align with data_modeling/show_result.py:
        # sc = max(0, (pre - bl) / (gt - bl))
        if math.isnan(raw_score):
            return 0.0, {"normalize_mode": "dsbench_show_result", "normalize_reason": "nan_prediction_score"}

        perf_root = self.data_root / "data_modeling" / "save_performance"
        baseline_path = perf_root / "baseline" / sample.competition_name / "result.txt"
        gt_path = perf_root / "GT" / sample.competition_name / "result.txt"
        if not baseline_path.exists() or not gt_path.exists():
            return (
                0.0,
                {
                    "normalize_mode": "dsbench_show_result",
                    "normalize_error": "missing_baseline_or_gt",
                    "baseline_path": str(baseline_path),
                    "gt_path": str(gt_path),
                },
            )

        try:
            baseline_score = self._read_modeling_reference_score(baseline_path)
            gt_score = self._read_modeling_reference_score(gt_path)
        except Exception as e:
            return (
                0.0,
                {
                    "normalize_mode": "dsbench_show_result",
                    "normalize_error": "failed_to_read_reference_score",
                    "exception": str(e),
                },
            )

        denominator = gt_score - baseline_score
        if denominator == 0:
            return (
                0.0,
                {
                    "normalize_mode": "dsbench_show_result",
                    "normalize_error": "zero_denominator",
                    "baseline_score": baseline_score,
                    "gt_score": gt_score,
                },
            )

        normalized = max(0.0, (raw_score - baseline_score) / denominator)
        if math.isnan(normalized) or math.isinf(normalized):
            normalized = 0.0
        return (
            normalized,
            {
                "normalize_mode": "dsbench_show_result",
                "baseline_score": baseline_score,
                "gt_score": gt_score,
            },
        )

    def _step_analysis(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if not isinstance(self._current, _AnalysisSample):
            return (
                "No active DSBench analysis sample. Call reset() first.",
                0.0, True, True, {"error": "no_active_sample"},
            )
        sample = self._current
        self._current = None

        predicted = self._extract_analysis_answer(action)
        correct, cmp_info = self._analysis_correct(sample.question_text, sample.answer, predicted)

        info = {
            "task_type": "analysis",
            "challenge_id": sample.challenge_id,
            "question_name": sample.question_name,
            "expected_answer": sample.answer,
            "predicted_answer": predicted,
            "correct": correct,
            **cmp_info,
        }
        return "Evaluation complete.", 1.0 if correct else 0.0, True, False, info

    def _step_modeling(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if not isinstance(self._current, _ModelingSample):
            return (
                "No active DSBench modeling sample. Call reset() first.",
                0.0, True, True, {"error": "no_active_sample"},
            )
        sample = self._current

        # Priority 1: action contains a code block → execute it
        code = _extract_code_block(action)
        if code:
            output, timed_out = self._execute_code(code)
            terminated = timed_out  # only terminate on timeout
            truncated = False
            obs = f"Code executed.\n\n{output}"
            info = {
                "task_type": "modeling",
                "competition_name": sample.competition_name,
                "action_type": "code_execution",
                "timed_out": timed_out,
            }
            if terminated:
                self._current = None
                self._cleanup_workdir()
            return obs, 0.0, terminated, truncated, info

        # Priority 2: action looks like a submission path → score it
        submission_path = _extract_csv_path(action, self._workdir)
        if submission_path is not None and submission_path.exists():
            obs, reward, info = self._score_submission(submission_path, sample)
            self._current = None
            self._cleanup_workdir()
            return obs, reward, True, False, info

        # Priority 3: path given but file not found → let model retry
        if submission_path is not None:
            obs = (
                f"Submission file not found: {submission_path}\n"
                "Please write Python code to generate the file, or provide the correct path."
            )
            info = {
                "task_type": "modeling",
                "error": "submission_not_found",
                "competition_name": sample.competition_name,
                "submission_path": str(submission_path),
            }
            return obs, 0.0, False, False, info

        # Priority 4: unrecognised action → nudge the model
        obs = (
            "Could not parse your response as Python code or a submission path.\n"
            "Submit a ```python ... ``` code block to execute code, "
            "or return the path to your submission CSV."
        )
        return obs, 0.0, False, False, {"task_type": "modeling", "error": "unrecognised_action"}

    def step(self, action: Any) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self.task_type == "analysis":
            return self._step_analysis(str(action))
        return self._step_modeling(str(action))

    def close(self) -> None:
        self._cleanup_workdir()
