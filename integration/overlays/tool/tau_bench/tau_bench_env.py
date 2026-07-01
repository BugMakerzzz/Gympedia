"""GEM-style environment wrapper for tau-bench."""

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env


def _load_tau_runtime():
    """Load tau-bench modules from local source tree."""
    tau_root = Path(__file__).resolve().parent
    tau_root_str = str(tau_root)
    if tau_root_str not in sys.path:
        sys.path.insert(0, tau_root_str)

    try:
        from tau_bench.envs import get_env
        from tau_bench.types import Action, RESPOND_ACTION_FIELD_NAME, RESPOND_ACTION_NAME
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Failed to import tau-bench runtime from local source. "
            f"Expected under: {tau_root}"
        ) from e

    return {
        "get_env": get_env,
        "Action": Action,
        "RESPOND_ACTION_NAME": RESPOND_ACTION_NAME,
        "RESPOND_ACTION_FIELD_NAME": RESPOND_ACTION_FIELD_NAME,
    }


class TauBenchEnv(Env):
    """Multi-turn tau-bench environment in GEM interface."""

    def __init__(
        self,
        env_name: str = "retail",
        task_split: str = "test",
        user_strategy: str = "llm",
        user_model: str = "gpt-4o",
        user_provider: str = "openai",
        user_api_key: Optional[str] = "",
        user_api_base: Optional[str] = "https://api.openai.com/v1/",
        max_steps: int = 30,
        seed: int = 0,
        **_,
    ):
        super().__init__()
        if env_name not in {"retail", "airline"}:
            raise ValueError(f"Unknown tau-bench environment: {env_name}")
        if task_split not in {"train", "test", "dev"}:
            raise ValueError(f"Unknown tau-bench task split: {task_split}")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        rt = _load_tau_runtime()
        self._get_env = rt["get_env"]
        self._Action = rt["Action"]
        self._respond_name = rt["RESPOND_ACTION_NAME"]
        self._respond_field = rt["RESPOND_ACTION_FIELD_NAME"]

        self.env_name = env_name
        self.task_split = task_split
        self.user_strategy = user_strategy
        self.user_model = user_model
        self.user_provider = user_provider
        self.user_api_key = user_api_key
        self.user_api_base = user_api_base
        self.max_steps = max_steps
        self.seed = seed

        self._apply_user_llm_credentials()
        self._env = self._get_env(
            env_name=self.env_name,
            user_strategy=self.user_strategy,
            user_model=self.user_model,
            user_provider=self.user_provider,
            task_split=self.task_split,
        )
        self.current_idx = 0
        self.current_task_idx: Optional[int] = None
        self._steps = 0

    def _apply_user_llm_credentials(self) -> None:
        """
        Apply credentials for the tau-bench user simulator.

        This is primarily for openai-compatible endpoints used by litellm.
        """
        if self.user_api_key:
            os.environ["OPENAI_API_KEY"] = self.user_api_key
        if self.user_api_base:
            os.environ["OPENAI_API_BASE"] = self.user_api_base
            os.environ["OPENAI_BASE_URL"] = self.user_api_base

    def __len__(self) -> int:
        return len(self._env.tasks)

    def _extract_json_obj(self, text: str) -> Optional[dict[str, Any]]:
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

    def _parse_action(self, action: str):
        payload = self._extract_json_obj(action)
        if payload is None:
            return self._Action(
                name=self._respond_name,
                kwargs={self._respond_field: action.strip()},
            ), {"parse_mode": "fallback_plain_respond"}

        name = payload.get("name", self._respond_name)
        kwargs = payload.get("arguments", payload.get("kwargs"))

        if kwargs is None and name == self._respond_name and self._respond_field in payload:
            kwargs = {self._respond_field: payload[self._respond_field]}
        if kwargs is None and name == self._respond_name and "content" in payload:
            kwargs = {self._respond_field: payload["content"]}
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, dict):
            kwargs = {}

        if name == self._respond_name and self._respond_field not in kwargs:
            kwargs[self._respond_field] = ""

        return self._Action(name=name, kwargs=kwargs), {"parse_mode": "json"}

    def _build_observation(self, user_observation: str) -> str:
        tools_text = json.dumps(self._env.tools_info, ensure_ascii=False, indent=2)
        return (
            "You are solving a tau-bench task.\n"
            "Each turn think step by step to output exactly ONE action JSON.\n"
            'Format: {"name": "<tool_or_respond>", "arguments": {...}}\n\n'
            f"Wiki:\n{self._env.wiki}\n\n"
            f"Tools:\n{tools_text}\n\n"
            f"User:\n{user_observation}"
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            task_idx = seed % len(self._env.tasks)
        else:
            task_idx = self.current_idx
            self.current_idx = (self.current_idx + 1) % len(self._env.tasks)

        self._env = self._get_env(
            env_name=self.env_name,
            user_strategy=self.user_strategy,
            user_model=self.user_model,
            user_provider=self.user_provider,
            task_split=self.task_split,
            task_index=task_idx,
        )
        self._apply_user_llm_credentials()
        env_reset = self._env.reset(task_index=task_idx)
        self.current_task_idx = task_idx
        self._steps = 0

        observation = self._build_observation(env_reset.observation)
        info = env_reset.info.model_dump()
        info.update(
            {
                "task_index": task_idx,
                "env_name": self.env_name,
                "task_split": self.task_split,
                "max_steps": self.max_steps,
                "user_provider": self.user_provider,
            }
        )
        return observation, info

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self.current_task_idx is None:
            return (
                "No active tau-bench sample. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_active_sample"},
            )

        parsed_action, parse_info = self._parse_action(action)
        env_response = self._env.step(parsed_action)
        self._steps += 1

        terminated = bool(env_response.done)
        truncated = False
        if not terminated and self._steps >= self.max_steps:
            truncated = True
            terminated = True

        source = env_response.info.source or "env"
        if source == "user":
            observation = env_response.observation
        else:
            observation = f"Tool `{source}` output:\n{env_response.observation}"

        info = env_response.info.model_dump()
        info.update(parse_info)
        info["steps"] = self._steps
        info["task_index"] = self.current_task_idx

        if terminated:
            self.current_task_idx = None

        return observation, float(env_response.reward), terminated, truncated, info
