"""GEM-style environment wrapper for MiniWoB++."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

import gymnasium as gym
from gymnasium.envs.registration import registry

from gem.core import Env


MINIWOB_PLUSPLUS_DIR = Path(__file__).resolve().parent
if str(MINIWOB_PLUSPLUS_DIR) not in sys.path:
    sys.path.insert(0, str(MINIWOB_PLUSPLUS_DIR))

import miniwob  # noqa: E402,F401


class MiniWoBEnv(Env):
    """Text-in / text-out wrapper for MiniWoB++ gymnasium tasks."""

    def __init__(
        self,
        task_name: str = "all",
        max_steps: int = 50,
        render_mode: Optional[str] = None,
        data_mode: str = "train",
        action_space_config: str = "all_supported",
        chromedriver_path: Optional[str] = "~/chromedriver-linux64",
        max_dom_elements: int = 120,
        **_,
    ):
        super().__init__()
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if max_dom_elements <= 0:
            raise ValueError("max_dom_elements must be positive")

        self.task_name = task_name
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.data_mode = data_mode
        self.action_space_config = action_space_config
        self.chromedriver_path = chromedriver_path
        self.max_dom_elements = max_dom_elements

        self._inject_chromedriver_to_path(self.chromedriver_path)

        self._task_names = self._resolve_task_names(self.task_name)
        self._task_cursor = 0
        self._current_task_name = self._task_names[0]
        self._gym_env_id = self._to_gym_env_id(self._current_task_name)
        self._env = self._make_gym_env(self._current_task_name)
        self._step_count = 0
        self._last_obs: Optional[dict[str, Any]] = None
        self._last_info: dict[str, Any] = {}

    def _resolve_task_names(self, task_name: str) -> list[str]:
        if "," in task_name:
            return [t.strip() for t in task_name.split(",")]
        
        if task_name.lower() != "all":
            return [task_name]

        task_names: list[str] = []
        for env_id in registry.keys():
            if not env_id.startswith("miniwob/"):
                continue
            if not env_id.endswith("-v1"):
                continue
            core = env_id[len("miniwob/") : -len("-v1")]
            task_names.append(core)

        task_names = sorted(set(task_names))
        if not task_names:
            raise ValueError("No MiniWoB environments found in gymnasium registry.")
        return task_names

    def _to_gym_env_id(self, task_name: str) -> str:
        return f"miniwob/{task_name}-v1"

    def _make_gym_env(self, task_name: str):
        return gym.make(
            self._to_gym_env_id(task_name),
            render_mode=self.render_mode,
            action_space_config=self.action_space_config,
            data_mode=self.data_mode,
        )

    def _select_task_name(self, seed: Optional[int]) -> str:
        if len(self._task_names) == 1:
            self._task_cursor = 0
            return self._task_names[0]
        if seed is not None:
            self._task_cursor = seed % len(self._task_names)
            return self._task_names[self._task_cursor]
        task_name = self._task_names[self._task_cursor]
        self._task_cursor = (self._task_cursor + 1) % len(self._task_names)
        return task_name

    def _switch_task_if_needed(self, task_name: str) -> None:
        if task_name == self._current_task_name and self._env is not None:
            return
        if self._env is not None:
            self._env.close()
        self._env = self._make_gym_env(task_name)
        self._current_task_name = task_name
        self._gym_env_id = self._to_gym_env_id(task_name)

    def _inject_chromedriver_to_path(self, chromedriver_path: Optional[str]) -> None:
        if not chromedriver_path:
            return
        expanded = Path(chromedriver_path).expanduser().resolve()
        if expanded.is_dir():
            driver_dir = expanded
        else:
            driver_dir = expanded.parent
        current_path = os.environ.get("PATH", "")
        path_parts = current_path.split(os.pathsep) if current_path else []
        driver_dir_str = str(driver_dir)
        if driver_dir_str not in path_parts:
            os.environ["PATH"] = (
                driver_dir_str
                if not current_path
                else f"{driver_dir_str}{os.pathsep}{current_path}"
            )

    def _parse_action(self, action: str) -> Tuple[Optional[dict[str, Any]], Optional[str]]:
        text = action.strip()
        if text.startswith("```"):
            text = text.strip("`")
            lines = text.splitlines()
            if lines and lines[0].strip().lower() in {"json", "python"}:
                text = "\n".join(lines[1:])
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None, "Action must be valid JSON."
        if not isinstance(parsed, dict):
            return None, "Action JSON must be an object."
        if "action_type" not in parsed:
            return None, "Action JSON must include `action_type`."
        return parsed, None

    def _build_action(self, parsed_action: dict[str, Any]) -> dict[str, Any]:
        action_payload = dict(parsed_action)
        action_type = action_payload.pop("action_type")
        return self._env.unwrapped.create_action(action_type=action_type, **action_payload)

    def _format_dom_elements(self, obs: dict[str, Any]) -> str:
        """Format DOM elements as text."""
        dom_elements = list(obs.get("dom_elements", ()) or [])

        dom_lines: list[str] = []
        for elem in dom_elements[: self.max_dom_elements]:
            ref = elem.get("ref", "")
            tag = elem.get("tag", "")
            text = str(elem.get("text", "") or "").strip()
            value = str(elem.get("value", "") or "").strip()
            elem_id = str(elem.get("id", "") or "").strip()
            classes = str(elem.get("classes", "") or "").strip()
            if text:
                content = text
            elif value:
                content = value
            else:
                content = ""
            dom_lines.append(
                f"- ref={ref}, tag={tag}, id={elem_id}, classes={classes}, content={content}"
            )
        if len(dom_elements) > self.max_dom_elements:
            dom_lines.append(
                f"- ... truncated {len(dom_elements) - self.max_dom_elements} elements ..."
            )
        return "\n".join(dom_lines) if dom_lines else "- (none)"

    def _format_full_observation(self, obs: dict[str, Any]) -> str:
        """Format full observation with system prompt for initial reset."""
        utterance = str(obs.get("utterance", "") or "")
        fields = list(obs.get("fields", ()) or ())

        field_text = (
            "\n".join(f"- {k}: {v}" for k, v in fields[:20]) if fields else "- (none)"
        )
        dom_text = self._format_dom_elements(obs)

        return (
            "You are in a MiniWoB++ web task.\n"
            "Return one JSON action at each step.\n"
            "Action format examples:\n"
            '{"action_type":"CLICK_ELEMENT","ref":12}\n'
            '{"action_type":"FOCUS_ELEMENT_AND_TYPE_TEXT","ref":12,"text":"hello"}\n'
            '{"action_type":"NONE"}\n\n'
            "Supported action_type values depend on `action_space_config` "
            f"(current: {self.action_space_config}).\n\n"
            f"Current task: {self._current_task_name}\n\n"
            f"Task instruction:\n{utterance}\n\n"
            f"Fields:\n{field_text}\n\n"
            f"DOM elements (top {self.max_dom_elements}):\n{dom_text}"
        )

    def _format_state_update(self, obs: dict[str, Any]) -> str:
        """Format state update for subsequent steps (without system prompt)."""
        dom_text = self._format_dom_elements(obs)

        return (
            f"Updated DOM elements (top {self.max_dom_elements}):\n{dom_text}"
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        self._step_count = 0
        selected_task = self._select_task_name(seed)
        self._switch_task_if_needed(selected_task)
        obs, info = self._env.reset(seed=seed, options={"data_mode": self.data_mode})
        self._last_obs = obs
        self._last_info = dict(info)
        wrapped_info = dict(info)
        wrapped_info.update(
            {
                "task_name": self._current_task_name,
                "gym_env_id": self._gym_env_id,
                "action_space_config": self.action_space_config,
                "max_steps": self.max_steps,
                "data_mode": self.data_mode,
                "task_mode": self.task_name,
                "num_tasks": len(self._task_names),
            }
        )
        return self._format_full_observation(obs), wrapped_info

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        parsed_action, error = self._parse_action(action)
        if error is not None:
            observation = (
                self._format_full_observation(self._last_obs)
                if self._last_obs is not None
                else "No active MiniWoB++ episode. Call reset() first."
            )
            return observation, 0.0, False, False, {"error": error}

        try:
            gym_action = self._build_action(parsed_action)
        except Exception as exc:
            observation = (
                self._format_full_observation(self._last_obs)
                if self._last_obs is not None
                else "No active MiniWoB++ episode. Call reset() first."
            )
            return (
                observation,
                0.0,
                False,
                False,
                {
                    "error": f"Invalid action payload for MiniWoB++: {exc}",
                    "parsed_action": parsed_action,
                },
            )

        obs, reward, terminated, truncated, info = self._env.step(gym_action)
        self._last_obs = obs
        self._last_info = dict(info)
        self._step_count += 1

        if self._step_count >= self.max_steps and not terminated:
            truncated = True

        wrapped_info = dict(info)
        wrapped_info["step_count"] = self._step_count
        wrapped_info["max_steps"] = self.max_steps
        wrapped_info["parsed_action"] = parsed_action

        if terminated or truncated:
            final_observation = (
                "MiniWoB++ episode finished.\n"
                f"reward={float(reward):.4f}, terminated={terminated}, truncated={truncated}"
            )
            return final_observation, reward, terminated, truncated, wrapped_info

        return self._format_state_update(obs), reward, terminated, truncated, wrapped_info

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
