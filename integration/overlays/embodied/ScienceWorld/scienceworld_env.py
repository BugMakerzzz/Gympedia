"""
GEM-style environment wrapper for ScienceWorld.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from gem.core import Env


ACTION_FORMAT_INSTRUCTION = (
    "\n\n[Action format]\n"
    "Respond with exactly one executable action command on a single line. "
    "Do not output explanations, analysis, or code blocks."
)

SYSTEM_PROMPT_TEMPLATE = (
    "You are an agent playing ScienceWorld, a text-based science experiment simulator.\n\n"
    "Task Description: {task_desc}\n"
)


class ScienceWorldEnv(Env):
    """
    GEM-compatible wrapper for ScienceWorld.
    """

    def __init__(
        self,
        task_name: str = "boil",
        variation_idx: int = 0,
        simplification_str: str = "easy",
        generate_gold_path: bool = False,
        max_steps: int = 10,
        append_prompt_context: bool = True,
        max_show_valid_actions: int = 50,
        enforce_valid_action: bool = False,
        include_look_info: bool = True,
        include_inv_info: bool = True,
        include_goal_progress: bool = False,
    ):
        super().__init__()
        from scienceworld import ScienceWorldEnv as _ScienceWorldEnv

        self.task_name = task_name
        self.variation_idx = variation_idx
        self.simplification_str = simplification_str
        self.generate_gold_path = generate_gold_path
        self.env_step_limit = max_steps
        self.append_prompt_context = append_prompt_context
        self.max_show_valid_actions = max_show_valid_actions
        self.enforce_valid_action = enforce_valid_action
        self.include_look_info = include_look_info
        self.include_inv_info = include_inv_info
        self.include_goal_progress = include_goal_progress
        

        # scienceworld.ScienceWorldEnv signature is:
        #   (taskName=None, serverPath=None, envStepLimit=100)
        # Use keyword args to avoid passing simplification as serverPath by mistake.
        self._env = _ScienceWorldEnv(taskName=None, serverPath=None, envStepLimit=self.env_step_limit)
        self._loaded = False
        self._done = False
        self._step_count = 0
        self._last_valid_actions: list[str] = []

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._env.load(
            self.task_name,
            self.variation_idx,
            self.simplification_str,
            self.generate_gold_path,
        )
        self._loaded = True

    def _normalize_action(self, action: Any) -> str:
        if not isinstance(action, str):
            return "look around"
        action = action.strip()
        if not action:
            return "look around"
        return action.splitlines()[0].strip() or "look around"

    def _get_valid_actions_from_info(self, info: dict[str, Any]) -> list[str]:
        valid = info.get("valid")
        if isinstance(valid, list):
            return [str(x) for x in valid]
        return []

    def get_system_prompt(self) -> str:
        """Return the static system prompt to be set once at the start of an episode."""
        self._ensure_loaded()
        return SYSTEM_PROMPT_TEMPLATE.format(
            task_desc=self._env.taskdescription(),
        )

    def _build_prompt_context(self, obs: str, info: dict[str, Any]) -> str:
        if not self.append_prompt_context:
            return obs

        valid_actions = self._get_valid_actions_from_info(info)
        self._last_valid_actions = valid_actions

        shown_actions = valid_actions[: self.max_show_valid_actions]
        action_lines = "\n".join(f"- {a}" for a in shown_actions) if shown_actions else "- (not available)"
        if len(valid_actions) > self.max_show_valid_actions:
            action_lines += f"\n- ... ({len(valid_actions) - self.max_show_valid_actions} more)"

        parts = [
            f"Observation: {obs}",
        ]
        
        if self.include_look_info and hasattr(info, "look"):
            try:
                parts.append(f"Look: {info.get('look', '')}")
            except Exception:
                pass
        
        if self.include_inv_info and hasattr(info, "inv"):
            try:
                parts.append(f"Inventory: {info.get('inv', '')}")
            except Exception:
                pass

        if self.include_goal_progress and hasattr(self._env, "get_goal_progress"):
            try:
                goal_progress = str(self._env.get_goal_progress())
                parts.append(f"Goal Progress: {goal_progress}")
            except Exception:
                pass

        parts.append(f"\n[Valid actions]\n{action_lines}")
        parts.append(ACTION_FORMAT_INSTRUCTION)

        return "\n".join(parts)

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        # ScienceWorld controls task variation by `variation_idx`; `seed` only
        # drives GEM's global RNG for reproducibility.
        super().reset(seed=seed)
        self._ensure_loaded()
        obs, info = self._env.reset()
        self._done = False
        self._step_count = 0
        system_prompt = self.get_system_prompt()
        obs = system_prompt + '\n' + self._build_prompt_context(obs, info)
        return obs, info

    def step(self, action: str) -> Tuple[str, float, bool, bool, dict[str, Any]]:
        if self._done:
            return "Episode already done. Call reset().", 0.0, True, False, {
                "error": "episode_done"
            }

        raw_action = action
        action = self._normalize_action(action)
        used_fallback = False
        if (
            self.enforce_valid_action
            and self._last_valid_actions
            and action not in self._last_valid_actions
        ):
            action = self._last_valid_actions[0]
            used_fallback = True

        self._step_count += 1
        obs, reward, done, info = self._env.step(action)
        info["raw_action"] = raw_action
        info["executed_action"] = action
        info["action_fallback"] = used_fallback
        obs = self._build_prompt_context(obs, info)
        # Distinguish a genuine task-end (terminated) from hitting the step
        # limit (truncated). ScienceWorld folds both into its `done` flag.
        truncated = self._step_count >= self.env_step_limit
        terminated = bool(done) and not truncated
        self._done = terminated or truncated
        return obs, float(reward), terminated, truncated, info

    def sample_random_action(self) -> str:
        valid_actions = self._env.getValidActionObjectCombinations()
        if valid_actions:
            return valid_actions[0]
        return "look around"

    def close(self) -> None:
        if hasattr(self._env, "close"):
            self._env.close()
