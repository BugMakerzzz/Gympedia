"""GEM environment wrapper for SciAgentGym.

The original SciAgentGym (``gym/`` package in this folder) is a benchmark for
multi-step scientific tool-use: each case ships a question, a set of typed
scientific tools (``usage_tool_protocol``) and a reference answer. The native
runner (``gym/test_executor.py``) drives its own OpenAI function-calling loop
and grades the model with an LLM judge.

This wrapper re-roles the SciAgentGym agent as the external GEM policy, mirroring
``gem.envs.tool.ToolBench.toolbench_env`` and
``gem.envs.domain.agentclinic.agentclinic_env``:

- ``reset()`` loads one case, builds an isolated tool environment for it, and
  returns the question plus the available tools and the action protocol.
- each ``step(action)`` either executes a tool call (a JSON object) and returns
  the tool result, or, when the action carries a ``\\boxed{...}`` final answer,
  grades it with an LLM judge (reward 1.0/0.0) and terminates the episode.

The heavy tool loading / execution machinery is reused from the vendored
``gym`` package; only LLM judging is routed through ``gem.utils.model.Model`` so
the wrapper does not depend on SciAgentGym's separate API configuration.

Scope: ``normal`` grading mode (boxed answer + LLM judge) over the ``single``
(text-only) dataset. ``refine`` structured scoring and ``multi`` (multimodal)
datasets are left for future extension.
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env
from gem.utils.model import Model


_ROOT = Path(__file__).resolve().parent  # .../gem/envs/domain/SciAgentGYM

_DATASET_FILES = {
    "single": _ROOT / "dataset" / "refine_merged_single_questions.json",
    "multi": _ROOT / "dataset" / "refine_merged_multi_questions.json",
}

# Mirrors ``gym.core.evaluator.is_answer_correct`` so grading stays consistent
# with the original benchmark, but runs through ``gem.utils.model.Model``.
_JUDGE_PROMPT = """这是一个问题、一个标准答案，以及一个由AI模型生成的答案。请你判断AI模型的答案是否正确。
评判要求：
1. 忽略答案中的格式差异。
2. 忽略无关的前缀或文字修饰。
3. 如果标准答案是一个表达式或数值，只要模型答案在逻辑、计算或数值上等价，也视为正确。
4. 若模型答案与标准答案**核心内容一致**，则判断为"正确"。

请只输出：`正确` 或 `错误`。

---
问题：
{question}
---
标准答案：
{standard_answer}
---
AI模型的答案：
{model_answer}
---
"""


def _ensure_sci_gym_on_path() -> None:
    """Make the vendored ``gym`` package importable.

    SciAgentGym uses absolute imports (``from gym.x import y``) throughout, so we
    prepend this folder to ``sys.path`` lazily (only when an episode actually
    runs) to avoid shadowing any other ``gym`` package at ``gem`` import time.
    """
    root = str(_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


class SciAgentGymEnv(Env):
    """SciAgentGym multi-step scientific tool-use in the GEM interface.

    The GEM policy plays the scientist agent: it issues JSON tool calls and,
    once confident, emits a ``\\boxed{...}`` final answer that the environment
    grades against the reference answer with an LLM judge.
    """

    def __init__(
        self,
        dataset: str = "single",
        num_examples: Optional[int] = None,
        max_steps: int = 30,
        judge_model: str = "gpt-4o-mini",
        max_tokens: int = 16,
        temperature: float = 0.0,
        seed: int = 0,
        **_,
    ):
        super().__init__()
        if dataset not in _DATASET_FILES:
            raise ValueError(
                f"Unsupported SciAgentGym dataset '{dataset}'. "
                f"Choose from {sorted(_DATASET_FILES)}."
            )

        dataset_path = _DATASET_FILES[dataset]
        if not dataset_path.exists():
            raise FileNotFoundError(f"SciAgentGym dataset not found: {dataset_path}")

        self.dataset = dataset
        self.max_steps = max_steps
        self.judge_model = judge_model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed

        with dataset_path.open("r", encoding="utf-8") as f:
            cases = json.load(f)
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"SciAgentGym dataset is empty or malformed: {dataset_path}")
        if num_examples is not None:
            cases = cases[: max(0, int(num_examples))]
        if not cases:
            raise ValueError("No SciAgentGym cases loaded after applying num_examples.")
        self._cases = cases

        self._idx = 0
        self._judge: Optional[Model] = None

        # runtime episode state
        self._case: Optional[dict[str, Any]] = None
        self._case_id: Any = None
        self._sci_env: Any = None
        self._tools_schema: list[dict[str, Any]] = []
        self._tool_registry: dict[str, Any] = {}
        self._steps = 0

    def __len__(self) -> int:
        return len(self._cases)

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _get_judge(self) -> Model:
        if self._judge is None:
            cfg = SimpleNamespace(
                model_name=self.judge_model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                seed=self.seed,
            )
            self._judge = Model(cfg)
        return self._judge

    def _build_env_for_case(self, case: dict[str, Any]):
        """Load the case's own tools and register them into an isolated env."""
        _ensure_sci_gym_on_path()
        from gym.core.tool_loader import load_tools_for_case, register_tools_to_env

        tool_protocols, function_map = load_tools_for_case(case)
        sci_env, _instances, tools_schema, tool_registry = register_tools_to_env(
            tool_protocols,
            function_map,
            query_data=case,
            auto_infer_from_metadata=False,
        )
        return sci_env, tools_schema or [], tool_registry or {}

    @staticmethod
    def _render_tools(tools_schema: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for tool in tools_schema:
            fn = tool.get("function") or {}
            name = fn.get("name", "")
            if not name:
                continue
            desc = (fn.get("description") or "").strip().replace("\n", " ")
            if len(desc) > 200:
                desc = desc[:200] + "..."
            params = (fn.get("parameters") or {}).get("properties") or {}
            param_names = ", ".join(params.keys())
            lines.append(f"- {name}({param_names}): {desc}")
        return "\n".join(lines) if lines else "(no tools available for this case)"

    def _build_observation(self, case: dict[str, Any], tools_schema: list[dict[str, Any]]) -> str:
        question = case.get("question", "")
        tool_text = self._render_tools(tools_schema)
        return (
            "You are solving a multi-step scientific problem. Use the available "
            "tools to compute intermediate results, then give the final answer.\n\n"
            f"Question:\n{question}\n\n"
            f"Available tools:\n{tool_text}\n\n"
            "To call a tool, output a single JSON object on its own, e.g. "
            '{"name": "tool_name", "arguments": {"x": 1}}.\n'
            "After each tool call you will receive its result and may call more "
            "tools. When you are confident, output your final answer wrapped in "
            "\\boxed{...} (and do not emit a tool call in that turn)."
        )

    # ------------------------------------------------------------------
    # reset
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            idx = seed % len(self._cases)
        else:
            idx = self._idx
            self._idx = (self._idx + 1) % len(self._cases)

        case = self._cases[idx]
        self._case = case
        self._case_id = case.get("id", idx)
        self._steps = 0
        self._sci_env, self._tools_schema, self._tool_registry = self._build_env_for_case(case)

        metadata = case.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}

        observation = self._build_observation(case, self._tools_schema)
        info = {
            "task_type": "sciagentgym",
            "dataset": self.dataset,
            "case_id": self._case_id,
            "subject": metadata.get("subject"),
            "topic": metadata.get("topic"),
            "num_tools": len(self._tools_schema),
            "standard_answer": self._standard_answer(case),
            "max_steps": self.max_steps,
        }
        return observation, info

    # ------------------------------------------------------------------
    # step
    # ------------------------------------------------------------------

    def step(self, action: Any) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._case is None:
            return (
                "No active SciAgentGym episode. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_active_episode"},
            )

        action_str = action if isinstance(action, str) else str(action)
        self._steps += 1
        base_info = {
            "task_type": "sciagentgym",
            "dataset": self.dataset,
            "case_id": self._case_id,
            "steps": self._steps,
        }

        _ensure_sci_gym_on_path()
        from gym.core.evaluator import extract_boxed_answer

        # 1) Final answer -> grade and terminate.
        boxed = extract_boxed_answer(action_str)
        if boxed:
            standard = self._standard_answer(self._case)
            try:
                correct = self._judge_answer(boxed)
            except Exception as exc:  # noqa: BLE001 - never crash a rollout on judging
                correct = False
                base_info["judge_error"] = str(exc)
            reward = 1.0 if correct else 0.0
            self._case = None
            observation = (
                "SciAgentGym episode complete.\n"
                f"correct: {correct}\n"
                f"standard_answer: {standard}"
            )
            return observation, reward, True, False, {
                **base_info,
                "final_answer": boxed,
                "correct": correct,
                "standard_answer": standard,
                "reward": reward,
            }

        # 2) Otherwise interpret the action as a tool call.
        truncated = self._steps >= self.max_steps
        payload = self._extract_json_obj(action_str)
        if payload is None:
            observation = json.dumps(
                {
                    "error": (
                        "Invalid action. Output a JSON tool call "
                        '{"name": ..., "arguments": {...}} or a final answer '
                        "wrapped in \\boxed{}."
                    )
                },
                ensure_ascii=False,
            )
            return observation, 0.0, truncated, truncated, {**base_info, "parse": "invalid"}

        name = str(payload.get("name", ""))
        arguments = payload.get("arguments", payload.get("kwargs", {}))
        if not isinstance(arguments, dict):
            arguments = {}

        if not name or name not in self._tool_registry:
            observation = json.dumps(
                {
                    "error": f"Unknown tool: {name or '(missing name)'}",
                    "available_tools": list(self._tool_registry.keys()),
                },
                ensure_ascii=False,
            )
            return observation, 0.0, truncated, truncated, {
                **base_info,
                "action_name": name,
                "status": "unknown_tool",
            }

        from gym.core.tool_loader import run_tool_call

        call_id = f"call_{uuid.uuid4().hex[:8]}"
        tool_result = run_tool_call(self._sci_env, name, arguments, call_id)
        result = tool_result.get("result", tool_result)
        observation = json.dumps(result, ensure_ascii=False, default=str)
        return observation, 0.0, truncated, truncated, {
            **base_info,
            "action_name": name,
            "action_arguments": arguments,
            "status": tool_result.get("status"),
        }

    # ------------------------------------------------------------------
    # Parsing / grading helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_json_obj(text: str) -> Optional[dict[str, Any]]:
        """Extract a single JSON object from an action string (ToolBench-style)."""
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", stripped)
            stripped = re.sub(r"\n?```$", "", stripped).strip()
        if "Action:" in stripped:
            stripped = stripped.split("Action:", 1)[-1].strip()

        candidates = [stripped]
        match = re.search(r"\{[\s\S]*\}", stripped)
        if match:
            candidates.append(match.group(0))

        for candidate in candidates:
            try:
                loaded = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(loaded, dict):
                return loaded
        return None

    @staticmethod
    def _standard_answer(case: dict[str, Any]) -> Optional[str]:
        standard = case.get("answer")
        if not standard:
            metadata = case.get("metadata") or {}
            if isinstance(metadata, dict):
                standard = metadata.get("golden_answer") or metadata.get("answer")
        if standard is None:
            return None
        if isinstance(standard, (dict, list)):
            return json.dumps(standard, ensure_ascii=False)
        return str(standard)

    def _judge_answer(self, model_answer: str) -> bool:
        standard_answer = self._standard_answer(self._case)
        if not standard_answer:
            return False
        prompt = _JUDGE_PROMPT.format(
            question=self._case.get("question", ""),
            standard_answer=standard_answer,
            model_answer=model_answer,
        )
        verdict = self._get_judge().generate([{"role": "user", "content": prompt}]) or ""
        verdict = verdict.strip()
        return "正确" in verdict and "错误" not in verdict
