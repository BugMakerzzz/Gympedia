"""GEM environment wrapper for NATURAL PLAN.

NATURAL PLAN (Zheng et al., 2024, https://arxiv.org/abs/2406.04520) is a
realistic natural-language planning benchmark with three tasks:

- ``trip_planning``       — arrange a multi-city European trip under flight /
                            duration constraints (exact-match scoring).
- ``calendar_scheduling`` — pick a meeting slot satisfying everyone's calendar
                            (exact-match on day + start/end time).
- ``meeting_planning``    — schedule a day of friend meetings around San
                            Francisco (the plan's #valid-meetings must equal the
                            golden plan's).

The benchmark is single-turn and fully offline: each problem ships a
self-contained natural-language ``prompt`` plus a deterministic verifier.  This
wrapper re-roles the GEM policy as the planner: ``reset()`` hands out one
problem prompt and ``step(action)`` runs the original deterministic verifier on
the model's answer and returns reward 1.0 (correct) or 0.0.

The scoring functions are faithful re-implementations of the official
``evaluate_{trip,calendar,meeting}_planning.py`` scripts (vendored alongside
this file), specialised to score a single example in-process so no extra
dependencies (``absl``) are needed at runtime.
"""

from __future__ import annotations

import collections
import datetime
import json
import os
import re
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env

_ROOT = Path(__file__).resolve().parent

_TASKS = {
    "trip_planning": "trip_planning.json",
    "calendar_scheduling": "calendar_scheduling.json",
    "meeting_planning": "meeting_planning.json",
}


# ----------------------------------------------------------------------------
# Trip planning scorer (port of evaluate_trip_planning.py)
# ----------------------------------------------------------------------------
def _trip_parse_response(response: str):
    pattern_visit = r"\d+-\d+"
    pattern_flight = r".*Day (\d+).*from (\w+) to (\w+)"
    pattern_days = r"European cities for (\d+) days"

    days, flights, flight_days = [], [], []
    total_days = None
    for piece in response.split("\n"):
        days_match = re.findall(pattern_days, piece)
        if days_match:
            total_days = int(days_match[0])

        visit_match = re.findall(pattern_visit, piece)
        if visit_match:
            days.append(visit_match[0])
            end_day = int(visit_match[0].split("-")[1])
            if end_day == total_days:
                break
        flight_match = re.findall(pattern_flight, piece)
        if flight_match:
            flights.append(flight_match[0])

    visit_cities, parsed_plan = [], []
    for _flight_day, begin_city, end_city in flights:
        flight_days.append(int(_flight_day))
        if not visit_cities:
            visit_cities.append(begin_city)
            visit_cities.append(end_city)
        else:
            visit_cities.append(end_city)

    if not days or not flights or not visit_cities:
        return []
    last_day = int(days[-1].split("-")[1])
    flight_days = [1] + flight_days + [last_day]
    for i, visit_city in enumerate(visit_cities):
        city_stay = flight_days[i + 1] - flight_days[i] + 1
        parsed_plan.append((visit_city, city_stay))
    return parsed_plan


def _trip_score(cities: str, durations: str, response: str) -> float:
    parsed_plan = _trip_parse_response(response)
    stays = [x for x in cities.split("**") if x]
    days = [int(x) for x in durations.split("**") if x]
    if not stays:
        return 0.0
    num_stays = min(len(stays), len(parsed_plan))
    num_match = 0
    for i in range(num_stays):
        if stays[i] == parsed_plan[i][0] and days[i] == parsed_plan[i][1]:
            num_match += 1
        else:
            break
    return 0.0 if num_match / len(stays) < 1.0 else 1.0


# ----------------------------------------------------------------------------
# Calendar scheduling scorer (port of evaluate_calendar_scheduling.py)
# ----------------------------------------------------------------------------
def _hour_to_num(hr_str: str) -> float:
    return float(hr_str.split(":")[0]) + (0.5 if hr_str.split(":")[1] == "30" else 0.0)


def _calendar_parse(response: str):
    time_strs = re.findall(r"[A-Za-z]+, [0-9]+:[0-9]+ - [0-9]+:[0-9]+", response)
    if not time_strs:
        return "", -1, -1
    time_str = time_strs[0]
    day = time_str.split(",")[0].strip()
    hour_str = time_str.split(",")[1].strip()
    start_hour = hour_str.split("-")[0].strip()
    end_hour = hour_str.split("-")[1].strip()
    return day, _hour_to_num(start_hour), _hour_to_num(end_hour)


def _calendar_score(golden_plan: str, response: str) -> float:
    r_day, r_start, r_end = _calendar_parse(response)
    s_day, s_start, s_end = _calendar_parse(golden_plan)
    return 1.0 if (r_day == s_day and r_start == s_start and r_end == s_end) else 0.0


# ----------------------------------------------------------------------------
# Meeting planning scorer (port of evaluate_meeting_planning.py)
# ----------------------------------------------------------------------------
def _convert_to_time_obj(time_str: str):
    return datetime.datetime.strptime(time_str, "%I:%M%p")


def _meeting_process_constraints(data):
    constraints = collections.defaultdict(dict)
    for name, location, times, meeting_time in data:
        constraints[name]["location"] = location
        constraints[name]["start_time"] = _convert_to_time_obj(times.split("to")[0].strip())
        constraints[name]["end_time"] = _convert_to_time_obj(times.split("to")[1].strip())
        constraints[name]["meeting_time"] = meeting_time
    return constraints


def _meeting_validator_from_text(plan, processed_constraints, start_location, initial_time, dist_matrix):
    met_with = {}
    score = 0
    cur_location = start_location
    cur_time = _convert_to_time_obj(initial_time)
    for step in plan:
        try:
            if step.startswith("You start"):
                continue
            elif step.startswith("You travel"):
                destination = step.split("travel to ")[1].split(" in")[0].strip()
                cur_time = cur_time + datetime.timedelta(minutes=dist_matrix[cur_location][destination])
                cur_location = destination
            elif step.startswith("You wait"):
                raw_end_time = step.split("wait until ")[1].split(".")[0].strip()
                end_time = _convert_to_time_obj(raw_end_time)
                if end_time <= cur_time:
                    raise ValueError("Cannot go backwards in time")
                cur_time = end_time
            elif step.startswith("You meet"):
                person = step.split("meet ")[1].split(" for")[0].strip()
                if person in met_with:
                    raise ValueError("Person already met")
                met_with[person] = 1
                new_time = cur_time + datetime.timedelta(
                    minutes=processed_constraints[person]["meeting_time"]
                )
                if (
                    cur_location == processed_constraints[person]["location"]
                    and cur_time >= processed_constraints[person]["start_time"]
                    and new_time <= processed_constraints[person]["end_time"]
                ):
                    score += 1
                    cur_time = new_time
                else:
                    raise ValueError("Invalid meeting time or location")
            else:
                raise ValueError("Unknown plan format")
        except (ValueError, KeyError):
            break
    return score


def _meeting_parse_text_plan(plan: str):
    prefix = "SOLUTION:"
    if prefix in plan:
        plan = plan[plan.find(prefix) + len(prefix):].strip()
    plan = plan.split(".")
    return [step.strip() for step in plan if step.strip()]


def _meeting_score(item: dict, response: str) -> float:
    start_location, initial_time = item["constraints"][0]
    constraints = _meeting_process_constraints(item["constraints"][1:])
    dist_matrix = item["dist_matrix"]
    pred_plan = _meeting_parse_text_plan(response)
    score = _meeting_validator_from_text(pred_plan, constraints, start_location, initial_time, dist_matrix)
    golden_plan = item["golden_plan"]
    if isinstance(golden_plan, str):
        golden_plan = _meeting_parse_text_plan(golden_plan)
    golden_score = _meeting_validator_from_text(
        golden_plan, constraints, start_location, initial_time, dist_matrix
    )
    return 1.0 if score == golden_score else 0.0


class NaturalPlanEnv(Env):
    """Single-turn NATURAL PLAN environment with deterministic verifiers."""

    def __init__(
        self,
        task: str = "trip_planning",
        data_dir: str = "/data/ljc/data/NaturalPlan",
        prompt_key: str = "prompt_5shot",
        num_examples: Optional[int] = None,
        max_steps: int = 1,
        seed: Optional[int] = None,
        **_,
    ):
        super().__init__()
        if task not in _TASKS:
            raise ValueError(f"Unsupported NaturalPlan task '{task}'. Choose from {sorted(_TASKS)}.")
        self.task = task
        self.data_dir = data_dir
        self.prompt_key = prompt_key
        self.max_steps = max_steps
        self.seed = seed

        self._items = self._load_items()
        if num_examples is not None:
            self._items = self._items[:num_examples]
        self.num_examples = len(self._items)
        if self.num_examples == 0:
            raise ValueError("NaturalPlan dataset is empty.")

        self._cursor = 0
        self._idx = -1
        self._item: Optional[dict[str, Any]] = None
        self._done = False
        self._steps = 0

    def _load_items(self) -> list[dict[str, Any]]:
        path = os.path.join(self.data_dir, _TASKS[self.task])
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"NaturalPlan data file not found: {path}. "
                "Download from https://github.com/google-deepmind/natural-plan (data/)."
            )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = []
        for key, item in data.items():
            item = dict(item)
            item["_id"] = key
            items.append(item)
        return items

    def __len__(self) -> int:
        return self.num_examples

    def _prompt(self, item: dict[str, Any]) -> str:
        if self.prompt_key in item:
            return str(item[self.prompt_key])
        # fall back to whichever prompt is available
        for k in ("prompt_5shot", "prompt_0shot"):
            if k in item:
                return str(item[k])
        raise KeyError(f"No prompt field found in item {item.get('_id')}")

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            self._idx = seed % self.num_examples
        else:
            self._idx = self._cursor % self.num_examples
            self._cursor += 1
        self._item = self._items[self._idx]
        self._done = False
        self._steps = 0

        observation = self._prompt(self._item)
        info = {
            "task_type": "natural_plan",
            "task": self.task,
            "index": self._idx,
            "id": self._item.get("_id"),
        }
        return observation, info

    def _score(self, action: str) -> float:
        item = self._item
        if self.task == "trip_planning":
            return _trip_score(item["cities"], item["durations"], action)
        if self.task == "calendar_scheduling":
            return _calendar_score(item["golden_plan"], action)
        if self.task == "meeting_planning":
            return _meeting_score(item, action)
        return 0.0

    def step(self, action: Any) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._item is None:
            return "No active episode. Call reset() first.", 0.0, True, True, {"error": "no_active_episode"}
        if self._done:
            return "Episode already ended. Call reset().", 0.0, True, False, {}

        self._steps += 1
        response = action if isinstance(action, str) else str(action)
        try:
            reward = self._score(response)
        except Exception as e:  # robustness: malformed answer -> 0 reward
            reward = 0.0
            err = str(e)
        else:
            err = None
        self._done = True

        observation = (
            f"NATURAL PLAN ({self.task}) episode complete. "
            f"{'Correct.' if reward >= 1.0 else 'Incorrect.'}"
        )
        info = {
            "task_type": "natural_plan",
            "task": self.task,
            "index": self._idx,
            "id": self._item.get("_id"),
            "reward": reward,
            "correct": reward >= 1.0,
            "parse_error": err,
        }
        return observation, reward, True, False, info

    def sample_random_action(self) -> str:
        return "SOLUTION: (no plan)"

    def spawn(self, same_state: bool = False, **kwargs) -> "NaturalPlanEnv":
        new_env = NaturalPlanEnv(
            task=kwargs.get("task", self.task),
            data_dir=kwargs.get("data_dir", self.data_dir),
            prompt_key=kwargs.get("prompt_key", self.prompt_key),
            num_examples=kwargs.get("num_examples", self.num_examples),
            max_steps=kwargs.get("max_steps", self.max_steps),
            seed=kwargs.get("seed", self.seed),
        )
        if same_state:
            new_env._cursor = self._cursor
            new_env._idx = self._idx
            new_env._item = self._item
            new_env._done = self._done
            new_env._steps = self._steps
        return new_env
