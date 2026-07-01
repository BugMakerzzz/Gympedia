"""GEM environment wrapper for TravelPlanner (sole-planning mode).

TravelPlanner (Xie et al., 2024) evaluates language agents on multi-constraint
trip planning.  This wrapper implements the *sole-planning* setting, where the
agent is given all reference information up front and only needs to produce a
day-by-day plan (no tool-use search stage).

- ``reset()`` builds the official sole-planning prompt (reference information +
  query + the day-by-day output format) and returns it as the observation.
- ``step(action)`` runs the official two-part evaluation for that single
  instance: an LLM converts the NL plan to the structured JSON plan, then the
  commonsense and hard constraint checkers score it against the sandbox
  database.  Reward is 1.0 only when the plan passes *all* commonsense and hard
  constraints (the benchmark's "Final Pass Rate" criterion), else 0.0.

Because the evaluators depend on an old langchain/openai/pandas stack and the
sandbox database (and they ``chdir`` at import time), evaluation is delegated to
``tp_eval_runner.py`` running inside the dedicated ``travelplanner`` conda env
via ``conda run``; this keeps the main GEM env clean.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env

_ROOT = Path(__file__).resolve().parent

_PLANNER_INSTRUCTION = """You are a proficient planner. Based on the provided information and query, please give me a detailed plan, including specifics such as flight numbers (e.g., F0123456), restaurant names, and accommodation names. Note that all the information in your plan should be derived from the provided data. You must adhere to the format given in the example. Additionally, all details should align with commonsense. The symbol '-' indicates that information is unnecessary. For example, in the provided sample, you do not need to plan after returning to the departure city. When you travel to two cities in one day, you should note it in the 'Current City' section as in the example (i.e., from A to B).

***** Example *****
Query: Could you create a travel plan for 7 people from Ithaca to Charlotte spanning 3 days, from March 8th to March 14th, 2022, with a budget of $30,200?
Travel Plan:
Day 1:
Current City: from Ithaca to Charlotte
Transportation: Flight Number: F3633413, from Ithaca to Charlotte, Departure Time: 05:38, Arrival Time: 07:46
Breakfast: Nagaland's Kitchen, Charlotte
Attraction: The Charlotte Museum of History, Charlotte
Lunch: Cafe Maple Street, Charlotte
Dinner: Bombay Vada Pav, Charlotte
Accommodation: Affordable Spacious Refurbished Room in Bushwick!, Charlotte

Day 2:
Current City: Charlotte
Transportation: -
Breakfast: Olive Tree Cafe, Charlotte
Attraction: The Mint Museum, Charlotte;Romare Bearden Park, Charlotte.
Lunch: Birbal Ji Dhaba, Charlotte
Dinner: Pind Balluchi, Charlotte
Accommodation: Affordable Spacious Refurbished Room in Bushwick!, Charlotte

Day 3:
Current City: from Charlotte to Ithaca
Transportation: Flight Number: F3786167, from Charlotte to Ithaca, Departure Time: 21:42, Arrival Time: 23:26
Breakfast: Subway, Charlotte
Attraction: Books Monument, Charlotte.
Lunch: Olive Tree Cafe, Charlotte
Dinner: Kylin Skybar, Charlotte
Accommodation: -

***** Example Ends *****

Given information: {text}
Query: {query}
Travel Plan:"""


class TravelPlannerEnv(Env):
    """TravelPlanner sole-planning environment with subprocess-based eval."""

    def __init__(
        self,
        split: str = "validation",
        data_dir: str = "/data/ljc/data/TravelPlanner",
        conda_env: str = "travelplanner",
        conda_bin: str = "/data/ljc/anaconda3/bin/conda",
        parser_model: str = "gpt-4o-2024-11-20",
        num_examples: Optional[int] = None,
        eval_timeout: int = 300,
        max_steps: int = 1,
        seed: Optional[int] = None,
        **_,
    ):
        super().__init__()
        self.split = split
        self.data_dir = data_dir
        self.conda_env = conda_env
        self.conda_bin = conda_bin
        self.parser_model = parser_model
        self.eval_timeout = eval_timeout
        self.max_steps = max_steps
        self.seed = seed

        self._items = self._load_items()
        if num_examples is not None:
            self._items = self._items[:num_examples]
        self.num_examples = len(self._items)
        if self.num_examples == 0:
            raise ValueError("TravelPlanner dataset is empty.")

        self._cursor = 0
        self._idx = -1
        self._item: Optional[dict[str, Any]] = None
        self._done = False

    def _load_items(self) -> list[dict[str, Any]]:
        path = os.path.join(self.data_dir, f"{self.split}.jsonl")
        if os.path.exists(path):
            items = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
            return items
        # Fallback: load from HuggingFace and cache locally.
        try:
            from datasets import load_dataset

            ds = load_dataset("osunlp/TravelPlanner", self.split)[self.split]
            items = [dict(x) for x in ds]
            try:
                os.makedirs(self.data_dir, exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    for x in items:
                        f.write(json.dumps(x, ensure_ascii=False) + "\n")
            except OSError:
                pass
            return items
        except Exception as e:
            raise FileNotFoundError(
                f"TravelPlanner data not found at {path} and HF load failed: {e}. "
                "Prepare it in the travelplanner conda env, e.g.:\n"
                "  conda run -n travelplanner python -c \"from datasets import load_dataset; import json; "
                "ds=load_dataset('osunlp/TravelPlanner','validation')['validation']; "
                f"open('{path}','w').writelines(json.dumps(dict(x))+chr(10) for x in ds)\""
            )

    def __len__(self) -> int:
        return self.num_examples

    @staticmethod
    def _reference_text(item: dict[str, Any]) -> str:
        ref = item.get("reference_information", "")
        if isinstance(ref, (list, dict)):
            return json.dumps(ref, ensure_ascii=False)
        return str(ref)

    def _build_observation(self, item: dict[str, Any]) -> str:
        return _PLANNER_INSTRUCTION.format(
            text=self._reference_text(item),
            query=str(item.get("query", "")),
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            self._idx = seed % self.num_examples
        else:
            self._idx = self._cursor % self.num_examples
            self._cursor += 1
        self._item = self._items[self._idx]
        self._done = False

        observation = self._build_observation(self._item)
        info = {
            "task_type": "travelplanner",
            "split": self.split,
            "index": self._idx,
            "level": self._item.get("level"),
            "days": self._item.get("days"),
            "query": self._item.get("query"),
        }
        return observation, info

    def _run_eval(self, plan_text: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "input.json")
            out_path = os.path.join(tmp, "output.json")
            with open(in_path, "w", encoding="utf-8") as f:
                json.dump({"query_data": self._item, "plan_text": plan_text}, f, ensure_ascii=False)

            cmd = [
                self.conda_bin, "run", "-n", self.conda_env,
                "python", str(_ROOT / "tp_eval_runner.py"),
                "--input", in_path,
                "--output", out_path,
                "--parser_model", self.parser_model,
            ]
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=self.eval_timeout
                )
            except subprocess.TimeoutExpired:
                return {"error": "eval_timeout", "final_pass": False}

            if not os.path.exists(out_path):
                detail = (proc.stderr or proc.stdout or "").strip()[-800:]
                return {"error": f"runner_failed: {detail}", "final_pass": False}
            with open(out_path, "r", encoding="utf-8") as f:
                return json.load(f)

    def step(self, action: Any) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._item is None:
            return "No active episode. Call reset() first.", 0.0, True, True, {"error": "no_active_episode"}
        if self._done:
            return "Episode already ended. Call reset().", 0.0, True, False, {}

        plan_text = action if isinstance(action, str) else str(action)
        result = self._run_eval(plan_text)
        reward = 1.0 if result.get("final_pass") else 0.0
        self._done = True

        observation = (
            f"TravelPlanner episode complete. "
            f"delivery={result.get('delivery')} "
            f"commonsense_pass={result.get('commonsense_pass')} "
            f"hard_pass={result.get('hard_pass')} "
            f"final_pass={result.get('final_pass')}."
        )
        info = {
            "task_type": "travelplanner",
            "split": self.split,
            "index": self._idx,
            "level": self._item.get("level"),
            "days": self._item.get("days"),
            "reward": reward,
            **{k: result.get(k) for k in ("delivery", "parsed_ok", "commonsense_pass", "hard_pass", "final_pass", "error")},
        }
        return observation, reward, True, False, info

    def sample_random_action(self) -> str:
        return "Day 1:\nCurrent City: -\nTransportation: -\n"

    def spawn(self, same_state: bool = False, **kwargs) -> "TravelPlannerEnv":
        new_env = TravelPlannerEnv(
            split=kwargs.get("split", self.split),
            data_dir=kwargs.get("data_dir", self.data_dir),
            conda_env=kwargs.get("conda_env", self.conda_env),
            conda_bin=kwargs.get("conda_bin", self.conda_bin),
            parser_model=kwargs.get("parser_model", self.parser_model),
            num_examples=kwargs.get("num_examples", self.num_examples),
            eval_timeout=kwargs.get("eval_timeout", self.eval_timeout),
            max_steps=kwargs.get("max_steps", self.max_steps),
            seed=kwargs.get("seed", self.seed),
        )
        if same_state:
            new_env._cursor = self._cursor
            new_env._idx = self._idx
            new_env._item = self._item
            new_env._done = self._done
        return new_env
