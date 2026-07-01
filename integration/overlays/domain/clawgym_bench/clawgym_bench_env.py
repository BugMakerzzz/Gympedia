"""GEM environment wrapper for ClawGym-Bench."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env

# Add internalbench to path so we can import its modules directly without
# installing the localclawbench package.
_INTERNALBENCH_DIR = Path(__file__).resolve().parent / "evaluation" / "localclawbench"
if str(_INTERNALBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_INTERNALBENCH_DIR))

from internalbench.common import short_hash  # noqa: E402
from internalbench.dataset import PayloadRecord, read_payload_jsonl  # noqa: E402
from internalbench.openclaw_local import run_agent_once  # noqa: E402
from internalbench.reward_with_grade import run_reward_script  # noqa: E402
from internalbench.runner import (  # noqa: E402
    JudgeConfig,
    payload_hash,
    score_with_optional_judge,
)
from internalbench.workspace import (  # noqa: E402
    reset_dir,
    snapshot_files,
    stage_payload_files,
    stage_reward_file,
)

# Canonical scoring defaults from eval.sh
_DEFAULT_SCORE_MODE = "hybrid"
_DEFAULT_CODE_WEIGHT = 0.7
_DEFAULT_RUBRIC_WEIGHT = 0.3
_DEFAULT_TIMEOUT_SEC = 3000
_DEFAULT_REWARD_TIMEOUT_SEC = 120
_DEFAULT_MAX_CHARS_PER_FILE = 200_000
_DEFAULT_AGENT_PREFIX = "gem"


@dataclass
class _ActiveTask:
    record: PayloadRecord
    workspace: Path
    initial_snapshot: dict[str, Any]
    staged_files: list[str]


class ClawGymBenchEnv(Env):
    """ClawGym-Bench environment in GEM interface.

    Aligns with the original eval.sh / run_local_attempt evaluation flow:

    - reset() stages workspace input files (reward/test.py excluded), returns
      the task prompt as the observation and the workspace path in info.
    - The agent operates freely in the workspace directory.
    - step(action) stages the reward script, runs reward/test.py as a
      subprocess to get the code score, optionally calls an LLM judge for
      rubric scoring (hybrid tasks only), then combines with the same
      weighting used in eval.sh (code=0.7, rubric=0.3).
    - The reward/test.py script is intentionally hidden during task execution
      and only staged after the agent finishes, preventing reward hacking.

    Score modes (mirrors --score-mode in eval.sh):
      - "hybrid": code reward (0.7) + rubric reward (0.3) when both available.
        Falls back to whichever component has a score if only one runs.
      - "code": code reward only, ignores rubric rules.
      - "rubric": rubric reward only, ignores hook_code.
    """

    def __init__(
        self,
        dataset_path: Optional[str] = None,
        instance_ids: Optional[list[int]] = None,
        max_instances: Optional[int] = None,
        score_mode: str = _DEFAULT_SCORE_MODE,
        code_weight: float = _DEFAULT_CODE_WEIGHT,
        rubric_weight: float = _DEFAULT_RUBRIC_WEIGHT,
        reward_timeout_sec: int = _DEFAULT_REWARD_TIMEOUT_SEC,
        max_chars_per_file: int = _DEFAULT_MAX_CHARS_PER_FILE,
        output_dir: Optional[str] = None,
        judge_model: Optional[str] = None,
        judge_base_url: Optional[str] = None,
        judge_api_key: Optional[str] = None,
        judge_timeout_sec: int = 120,
        openclaw_model: Optional[str] = None,
        openclaw_timeout_sec: int = _DEFAULT_TIMEOUT_SEC,
        agent_prefix: str = _DEFAULT_AGENT_PREFIX,
        seed: int = 0,
        **_,
    ):
        super().__init__()
        self.seed = seed
        self._idx = 0
        self._root = Path(__file__).resolve().parent

        self._dataset_path = self._resolve_dataset_path(dataset_path)
        self._score_mode = score_mode
        self._code_weight = code_weight
        self._rubric_weight = rubric_weight
        self._reward_timeout_sec = reward_timeout_sec
        self._max_chars_per_file = max_chars_per_file
        self._output_dir = Path(output_dir) if output_dir else self._root / "gem_runs"
        self._openclaw_model = openclaw_model or os.environ.get("OPENCLAW_MODEL")
        if not self._openclaw_model:
            raise ValueError(
                "openclaw_model must be set via constructor or OPENCLAW_MODEL env var. "
                "Example: OPENCLAW_MODEL=openai/gpt-4o-mini"
            )
        self._openclaw_timeout_sec = openclaw_timeout_sec
        self._agent_prefix = agent_prefix

        self._judge: Optional[JudgeConfig] = None
        if judge_model and judge_base_url and judge_api_key:
            self._judge = JudgeConfig(
                base_url=judge_base_url,
                api_key=judge_api_key,
                model=judge_model,
                timeout_sec=judge_timeout_sec,
            )

        self._tasks = self._load_tasks(
            instance_ids=instance_ids,
            max_instances=max_instances,
        )
        if not self._tasks:
            raise ValueError("No ClawGym-Bench tasks loaded.")

        self._current: Optional[_ActiveTask] = None

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _resolve_dataset_path(self, dataset_path: Optional[str]) -> Path:
        if dataset_path:
            return Path(dataset_path).expanduser()
        default = self._root / "data" / "benchmark_data.jsonl"
        if default.exists():
            return default
        raise FileNotFoundError(
            f"ClawGym-Bench dataset not found at default path {default}. "
            "Pass dataset_path= explicitly."
        )

    def _load_tasks(
        self,
        instance_ids: Optional[list[int]],
        max_instances: Optional[int],
    ) -> list[PayloadRecord]:
        all_records = read_payload_jsonl(self._dataset_path)
        if instance_ids is not None:
            selected = set(instance_ids)
            all_records = [r for r in all_records if r.ordinal in selected]
        if max_instances is not None:
            all_records = all_records[:max_instances]
        return all_records

    def __len__(self) -> int:
        return len(self._tasks)

    # ------------------------------------------------------------------
    # Workspace helpers
    # ------------------------------------------------------------------

    def _make_workspace(self, record: PayloadRecord) -> Path:
        folder = (
            self._output_dir
            / f"payload_{record.ordinal:06d}_{payload_hash(record)}"
            / f"rollout_{int(time.time() * 1000)}"
            / "workspace"
        )
        reset_dir(folder)
        return folder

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

        record = self._tasks[idx]
        workspace = self._make_workspace(record)

        # Stage input files excluding reward/test.py — mirrors
        # stage_payload_files(..., include_reward=False) in run_local_attempt.
        staged_files = stage_payload_files(record, workspace, include_reward=False)
        initial_snapshot = snapshot_files(workspace, staged_files)

        self._current = _ActiveTask(
            record=record,
            workspace=workspace,
            initial_snapshot=initial_snapshot,
            staged_files=staged_files,
        )

        info: dict[str, Any] = {
            "task_type": "clawgym_bench",
            "ordinal": record.ordinal,
            "line_number": record.line_number,
            "payload_hash": payload_hash(record),
            "macro_category": record.raw.get("macro_category", ""),
            "has_reward_code": record.has_reward_code,
            "has_rules": record.has_rules,
            "workspace": str(workspace),
            "staged_files": staged_files,
        }
        return record.prompt, info

    # ------------------------------------------------------------------
    # openclaw agent runner
    # ------------------------------------------------------------------

    def run_openclaw(self) -> dict[str, Any]:
        """Run OpenClaw agent and return rollout result with parsed messages.

        Must be called after reset() and before step().
        The returned dict includes trajectory_path and messages (multi-turn conversation).
        """
        if self._current is None:
            raise RuntimeError("No active task. Call reset() first.")
        rollout = run_agent_once(
            model=self._openclaw_model,
            agent_prefix=self._agent_prefix,
            workspace=self._current.workspace,
            prompt=self._current.record.prompt,
            timeout_sec=self._openclaw_timeout_sec,
        )
        rollout["messages"] = self._parse_transcript(rollout.get("trajectory_path"))
        return rollout

    @staticmethod
    def _parse_transcript(trajectory_path: Optional[str]) -> list[dict[str, Any]]:
        if not trajectory_path:
            return []
        path = Path(trajectory_path)
        if not path.exists():
            return []
        messages: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict) or event.get("type") != "message":
                continue
            msg = event.get("message", {})
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "assistant":
                parts = []
                if isinstance(content, list):
                    for block in content:
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") == "text":
                            text = block.get("text", "").strip()
                            if text:
                                parts.append(text)
                        elif block.get("type") == "toolCall":
                            name = block.get("name", "tool")
                            args = block.get("arguments", {})
                            parts.append(f"[tool_call:{name}] {json.dumps(args, ensure_ascii=False)}")
                else:
                    parts = [str(content)]
                text = "\n".join(parts).strip()
                if text:
                    messages.append({"role": "assistant", "content": text})
            elif role in {"user", "toolResult"}:
                if isinstance(content, list):
                    parts = []
                    for block in content:
                        if isinstance(block, dict):
                            if block.get("type") == "text":
                                parts.append(block.get("text", ""))
                            elif block.get("type") == "toolResult":
                                parts.append(str(block.get("content", "")))
                        else:
                            parts.append(str(block))
                    text = "\n".join(p for p in parts if p).strip()
                else:
                    text = str(content).strip()
                if text:
                    messages.append({"role": "user", "content": text})
        return messages

    # ------------------------------------------------------------------
    # step
    # ------------------------------------------------------------------

    def step(self, action: Any) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._current is None:
            return (
                "No active ClawGym-Bench task. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_active_task"},
            )

        task = self._current
        self._current = None  # single-step MDP — always terminal
        record = task.record
        workspace = task.workspace

        try:
            # Stage reward/test.py only after agent has finished — this is the
            # anti-reward-hacking gate described in the README and runner.py.
            reward_file: Optional[str] = None
            if self._score_mode in {"code", "hybrid"} and record.has_reward_code:
                reward_file = stage_reward_file(record, workspace)
                code_reward = run_reward_script(
                    workspace,
                    self._reward_timeout_sec,
                )
                code_reward["hook_code"] = record.raw.get("hook_code")
                code_reward["reward_file"] = reward_file
            else:
                code_reward = {
                    "available": False,
                    "method": None,
                    "score": None,
                    "metrics": None,
                    "reason": (
                        "not requested"
                        if self._score_mode == "rubric"
                        else "record has no hook_code"
                    ),
                }

            # Combine code + rubric scores using the same logic as runner.py
            # score_with_optional_judge — includes hybrid weighting, fallback,
            # unchanged-file exclusion, and per-task weight normalisation.
            score = score_with_optional_judge(
                record=record,
                workspace=workspace,
                code_reward=code_reward,
                judge=self._judge,
                score_mode=self._score_mode,
                max_chars_per_file=self._max_chars_per_file,
                initial_snapshot=task.initial_snapshot,
                code_weight=self._code_weight,
                rubric_weight=self._rubric_weight,
            )

            final_score = score.get("final_score")
            reward = float(final_score) if isinstance(final_score, (int, float)) else 0.0

            observation = (
                "ClawGym-Bench evaluation complete.\n"
                f"ordinal: {record.ordinal}\n"
                f"effective_score_mode: {score.get('effective_score_mode')}\n"
                f"code_score: {score.get('code_reward', {}).get('score')}\n"
                f"rubric_score: {score.get('rubric_reward', {}).get('score')}\n"
                f"final_score: {final_score}"
            )

            return observation, reward, True, False, {
                "task_type": "clawgym_bench",
                "ordinal": record.ordinal,
                "line_number": record.line_number,
                "payload_hash": payload_hash(record),
                "macro_category": record.raw.get("macro_category", ""),
                "workspace": str(workspace),
                "reward_file": reward_file,
                "score": score,
                "final_score": final_score,
                "reward": reward,
            }

        except Exception as exc:
            return (
                f"ClawGym-Bench step failed: {exc}",
                0.0,
                True,
                True,
                {
                    "task_type": "clawgym_bench",
                    "ordinal": record.ordinal,
                    "line_number": record.line_number,
                    "payload_hash": payload_hash(record),
                    "workspace": str(workspace),
                    "error": "step_exception",
                    "exception": str(exc),
                },
            )
