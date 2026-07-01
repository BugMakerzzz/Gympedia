"""
GEM-style environment wrapper for ALFWorld.

This wrapper adapts ALFWorld's batched API to a single-instance GEM API:
- reset() -> (observation: str, info: dict)
- step(action: str) -> (observation, reward, terminated, truncated, info)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import yaml

from gem.core import Env

ACTION_FORMAT_INSTRUCTION = (
    "\n\n[Action format]\n"
    "Respond with exactly one executable action command on a single line. "
    "Do not output multiple commands, explanations, or code blocks."
)


def _build_action_space_instruction(admissible_commands: list[str], max_show: int = 50) -> str:
    """Render admissible action space for the model."""
    if not admissible_commands:
        return (
            "\n\n[Allowed actions]\n"
            "No admissible action list is available. Output exactly one simple action, e.g., `look`."
        )
    shown = admissible_commands[:max_show]
    lines = "\n".join(f"- {cmd}" for cmd in shown)
    suffix = ""
    if len(admissible_commands) > max_show:
        suffix = f"\n- ... ({len(admissible_commands) - max_show} more)"
    return (
        "\n\n[Allowed actions]\n"
        "Choose exactly one command from the list below:\n"
        f"{lines}{suffix}"
    )


def _set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cur = config
    for key in keys[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    cur[keys[-1]] = value


def _flatten_batch_info(infos: dict[str, Any], index: int) -> dict[str, Any]:
    single_info: dict[str, Any] = {}
    for key, value in infos.items():
        if isinstance(value, list):
            single_info[key] = value[index] if index < len(value) else None
        else:
            single_info[key] = value
    return single_info


class ALFWorldEnv(Env):
    """
    GEM-compatible wrapper for ALFWorld (TextWorld/THOR/Hybrid).
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        train_eval: str = "eval_out_of_distribution",
        env_type: Optional[str] = "AlfredTWEnv",
        batch_size: int = 1,
        max_steps: Optional[int] = 10,
        config_overrides: Optional[dict[str, Any]] = None,
        append_action_instruction: bool = True,
    ):
        super().__init__()
        if batch_size != 1:
            raise ValueError("ALFWorldEnv currently supports batch_size=1 only.")

        if config_path is None:
            config_path = str(
                Path(__file__).resolve().parent / "alfworld" / "configs" / "base_config.yaml"
            )

        self.config = self._load_config(config_path, config_overrides or {})
        if env_type is not None:
            self.config["env"]["type"] = env_type

        self.batch_size = batch_size
        self.train_eval = train_eval
        self.max_steps = max_steps
        self.append_action_instruction = append_action_instruction

        self._env = None
        self._step_count = 0
        self._done = False
        self._last_score = 0.0
        self._last_won = False
        self._last_admissible_commands: list[str] = []

        self._init_env()

    def _load_config(self, config_path: str, overrides: dict[str, Any]) -> dict[str, Any]:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"ALFWorld config not found: {config_path}")
        with path.open() as f:
            config = yaml.safe_load(f)
        for key, value in overrides.items():
            _set_nested(config, key, value)
        return config

    def _init_env(self) -> None:
        from alfworld.agents.environment import get_environment

        env_cls = get_environment(self.config["env"]["type"])
        self._env = env_cls(self.config, train_eval=self.train_eval).init_env(
            batch_size=self.batch_size
        )

    def _normalize_action(self, action: Any) -> str:
        """Convert model output to a single executable ALFWorld command."""
        if not isinstance(action, str):
            return "look"
        cmd = action.strip()
        if not cmd:
            return "look"
        cmd = cmd.splitlines()[0].strip()
        for sep in ["&&", ";", " and then ", " then "]:
            if sep in cmd:
                cmd = cmd.split(sep)[0].strip()
        return cmd or "look"

    def _augment_observation(self, observation: str) -> str:
        augmented = observation
        if self.append_action_instruction:
            augmented = f"{augmented}{ACTION_FORMAT_INSTRUCTION}"
        augmented = f"{augmented}{_build_action_space_instruction(self._last_admissible_commands)}"
        return augmented

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict]:
        super().reset(seed=seed)
        if self._env is None:
            self._init_env()

        if seed is not None and hasattr(self._env, "seed"):
            self._env.seed(seed)

        obs, infos = self._env.reset()
        observation = obs[0]
        info = _flatten_batch_info(infos, 0)
        admissible = info.get("admissible_commands")
        self._last_admissible_commands = admissible if isinstance(admissible, list) else []
        observation = self._augment_observation(observation)

        self._step_count = 0
        self._done = False
        self._last_score = float(info.get("score", 0.0) or 0.0)
        self._last_won = bool(info.get("won", False))

        return observation, info

    def step(self, action: str) -> Tuple[str, float, bool, bool, dict]:
        if self._env is None:
            return "Environment not initialized", 0.0, True, True, {"error": "env_not_initialized"}
        if self._done:
            return "Episode already done. Call reset().", 0.0, True, False, {"error": "episode_done"}

        raw_action = action
        action = self._normalize_action(raw_action)
        used_fallback = False
        if self._last_admissible_commands and action not in self._last_admissible_commands:
            action = self._last_admissible_commands[0]
            used_fallback = True

        
        obs, scores, dones, infos = self._env.step([action])
        observation = obs[0]
        info = _flatten_batch_info(infos, 0)
        admissible = info.get("admissible_commands")
        self._last_admissible_commands = admissible if isinstance(admissible, list) else []
        observation = self._augment_observation(observation)

        info["raw_action"] = raw_action
        info["executed_action"] = action
        info["action_fallback"] = used_fallback
        done = bool(dones[0]) if isinstance(dones, list) or isinstance(dones, tuple) else bool(dones)

        current_won = bool(info.get("won", False))
        current_score: Optional[float] = None
        if isinstance(scores, list) and len(scores) > 0 and scores[0] is not None:
            current_score = float(scores[0])
        elif "goal_condition_success_rate" in info and info["goal_condition_success_rate"] is not None:
            current_score = float(info["goal_condition_success_rate"])

        if current_score is not None:
            reward = current_score - self._last_score
            self._last_score = current_score
        else:
            reward = 1.0 if (current_won and not self._last_won) else 0.0

        self._last_won = current_won
        self._step_count += 1

        truncated = False
        if self.max_steps is not None and self._step_count >= self.max_steps and not done:
            truncated = True

        self._done = done or truncated
        return observation, float(reward), done, truncated, info

    def close(self) -> None:
        if self._env is not None and hasattr(self._env, "close"):
            self._env.close()
        self._env = None
