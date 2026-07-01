"""GEM-style environment wrapper for API-Bank (level-1/2 API-call tasks)."""

from __future__ import annotations

import json
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env
from gem.utils.constants import TERMINAL_STATE


@contextmanager
def _pushd(path: Path):
    """Temporarily switch working directory for API-Bank relative paths."""
    old_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


def _load_apibank_runtime(apibank_root: Path):
    """Load API-Bank runtime modules from local source tree."""
    root_str = str(apibank_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    try:
        from api_call_extraction import get_api_call, parse_api_call
        from tool_manager import ToolManager
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Failed to import API-Bank runtime from local source. "
            f"Expected under: {apibank_root}"
        ) from e

    return {
        "ToolManager": ToolManager,
        "get_api_call": get_api_call,
        "parse_api_call": parse_api_call,
    }


@dataclass
class _Sample:
    """One API-call prediction sample constructed from dialog history."""

    file_name: str
    sample_id: int
    chat_history: list[dict[str, Any]]
    apis: list[str]
    ground_truth: dict[str, Any]


@dataclass
class _Episode:
    """One multi-step episode from a single jsonl file."""

    file_name: str
    apis: list[str]
    full_history: list[dict[str, Any]]
    api_positions: list[int]


def _build_samples(file_name: str, chat_history: list[dict[str, Any]]) -> list[_Sample]:
    apis: set[str] = set()
    api_positions: list[int] = []
    for idx, item in enumerate(chat_history):
        if item.get("role") == "API":
            api_name = item.get("api_name")
            if isinstance(api_name, str):
                apis.add(api_name)
            api_positions.append(idx)

    samples: list[_Sample] = []
    for pos in api_positions:
        samples.append(
            _Sample(
                file_name=file_name,
                sample_id=len(samples),
                chat_history=chat_history[:pos],
                apis=sorted(apis),
                ground_truth=chat_history[pos],
            )
        )
    return samples


def _build_episode(file_name: str, chat_history: list[dict[str, Any]]) -> Optional[_Episode]:
    apis: set[str] = set()
    api_positions: list[int] = []
    for idx, item in enumerate(chat_history):
        if item.get("role") == "API":
            api_name = item.get("api_name")
            if isinstance(api_name, str):
                apis.add(api_name)
            api_positions.append(idx)
    if not api_positions:
        return None
    return _Episode(
        file_name=file_name,
        apis=sorted(apis),
        full_history=chat_history,
        api_positions=api_positions,
    )


class APIBankEnv(Env):
    """Multi-step API-call environment based on API-Bank level-1/2 data.

    Each episode corresponds to one jsonl file. reset() returns the conversation
    up to the first API call. step() evaluates the predicted API call and returns
    the conversation segment between the current and next API call as observation,
    allowing context to accumulate across steps.
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        task_names: Optional[list] = None,
        seed: int = 0,
        max_api_desc: int = 20,
        **_,
    ):
        super().__init__()
        self._apibank_root = Path(__file__).resolve().parent
        self._runtime = _load_apibank_runtime(self._apibank_root)
        self._ToolManager = self._runtime["ToolManager"]
        self._get_api_call = self._runtime["get_api_call"]
        self._parse_api_call = self._runtime["parse_api_call"]

        if data_dir is None:
            data_path = self._apibank_root / "lv1-lv2-samples" / "level-1-given-desc"
        else:
            custom_path = Path(data_dir)
            data_path = custom_path if custom_path.is_absolute() else self._apibank_root / custom_path
        if not data_path.exists():
            raise FileNotFoundError(f"API-Bank data directory not found: {data_path}")

        self.data_dir = data_path
        self.task_names = set(task_names) if task_names is not None else None
        self.seed = seed
        self.max_api_desc = max_api_desc

        self._episodes = self._load_episodes(self.data_dir, self.task_names)
        if not self._episodes:
            raise ValueError(f"No API-Bank episodes loaded from: {self.data_dir}")

        self._tool_manager = self._init_tool_manager()
        self._index = 0
        self._current_episode: Optional[_Episode] = None
        self._step_idx: int = 0

    def _init_tool_manager(self):
        with _pushd(self._apibank_root):
            return self._ToolManager(apis_dir="./apis")

    def _load_episodes(self, data_dir: Path, task_names=None) -> list[_Episode]:
        episodes: list[_Episode] = []
        for jsonl_path in sorted(data_dir.glob("*.jsonl")):
            if task_names is not None:
                stem = jsonl_path.stem
                matched = any(
                    stem == name or stem.startswith(name + "-level-")
                    for name in task_names
                )
                if not matched:
                    continue
            history: list[dict[str, Any]] = []
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    history.append(json.loads(line))
            ep = _build_episode(jsonl_path.name, history)
            if ep is not None:
                episodes.append(ep)
        return episodes

    def __len__(self) -> int:
        return len(self._episodes)

    @staticmethod
    def _render_chat_item(item: dict[str, Any]) -> str:
        role = item.get("role", "Unknown")
        if role == "User":
            return f"User: {item.get('text', '')}"
        if role == "AI":
            return f"AI: {item.get('text', '')}"
        if role == "API":
            api_name = item.get("api_name", "")
            param_dict = item.get("param_dict", {})
            result = item.get("result", {}).get("output")
            if isinstance(param_dict, dict):
                params_text = ", ".join(f"{k}='{v}'" for k, v in param_dict.items())
            else:
                params_text = str(param_dict)
            return f"[{api_name}({params_text})] Response: {result}"
        return f"{role}: {json.dumps(item, ensure_ascii=False)}"

    def _render_segment(self, items: list[dict[str, Any]]) -> str:
        return "\n".join(
            line for line in (self._render_chat_item(t) for t in items) if line
        )

    def _build_initial_observation(self, episode: _Episode) -> str:
        """Build observation for reset(): instruction + API descs + conversation before first API call."""
        toolsearcher_mode = "toolsearcher" in str(self.data_dir).lower()
        api_descs: list[str] = []
        if toolsearcher_mode:
            try:
                api_descs.append(self._tool_manager.get_api_description("ToolSearcher"))
            except Exception:
                pass
        else:
            for api_name in episode.apis[: self.max_api_desc]:
                try:
                    api_descs.append(self._tool_manager.get_api_description(api_name))
                except Exception:
                    continue
        descriptions_text = "\n".join(api_descs) if api_descs else "(No API descriptions available)"
        first_pos = episode.api_positions[0]
        chat_text = self._render_segment(episode.full_history[:first_pos])
        return (
            "Based on the given API description and the existing conversation history "
            "1..t, please generate the API request that the AI should call in step t+1 "
            "and output it in the format of [ApiName(key1='value1', key2='value2', ...)], "
            "replace the ApiName with the actual API name, and replace the key and value "
            "with the actual parameters.\n"
            "Your output should start with a square bracket \"[\" and end with a square "
            "bracket \"]\". Do not output any other explanation or prompt or the result of "
            "the API call in your output.\n"
            "API descriptions:\n"
            f"{descriptions_text}\n\n"
            f"{chat_text}"
        )

    def _next_observation(self, episode: _Episode, completed_step: int) -> str:
        """Return conversation segment between completed_step API call and the next one."""
        cur_pos = episode.api_positions[completed_step]
        nxt_pos = episode.api_positions[completed_step + 1]
        segment = episode.full_history[cur_pos + 1: nxt_pos]
        return self._render_segment(segment)

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            idx = seed % len(self._episodes)
        else:
            idx = self._index
            self._index = (self._index + 1) % len(self._episodes)

        episode = self._episodes[idx]
        self._current_episode = episode
        self._step_idx = 0

        obs = self._build_initial_observation(episode)
        gt = episode.full_history[episode.api_positions[0]]
        info = {
            "file": episode.file_name,
            "step": 0,
            "total_steps": len(episode.api_positions),
            "api_candidates": episode.apis,
            "expected_api_name": gt.get("api_name"),
        }
        return obs, info

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._current_episode is None:
            return (
                "No active API-Bank episode. Call reset() first.",
                0.0, True, True, {"error": "no_active_episode"},
            )

        episode = self._current_episode
        step_idx = self._step_idx
        ground_truth = episode.full_history[episode.api_positions[step_idx]]
        expected_api_name = ground_truth.get("api_name")
        is_last = step_idx == len(episode.api_positions) - 1

        def _fail(reward, truncated, extra):
            self._current_episode = None
            return (
                TERMINAL_STATE, reward, True, truncated,
                {"file": episode.file_name, "step": step_idx,
                 "expected_api_name": expected_api_name, **extra},
            )

        parsed_api_call = self._get_api_call(action)
        if not parsed_api_call:
            return _fail(0.0, True, {"error": "no_api_call_found"})

        try:
            pred_api_name, pred_param_dict = self._parse_api_call(parsed_api_call)
        except Exception as e:
            return _fail(0.0, True, {"error": "parse_api_call_error", "exception": str(e)})

        if pred_api_name != expected_api_name:
            return _fail(0.0, False, {"error": "api_name_mismatch",
                                       "pred_api_name": pred_api_name})

        try:
            pred_result = self._tool_manager.api_call(pred_api_name, **pred_param_dict)
            api = self._tool_manager.init_tool(pred_api_name)
            is_correct = bool(api.check_api_call_correctness(pred_result, ground_truth["result"]))
        except Exception as e:
            return _fail(0.0, True, {"error": "api_execution_error",
                                      "pred_api_name": pred_api_name,
                                      "pred_param_dict": pred_param_dict,
                                      "exception": str(e)})

        base_info = {
            "file": episode.file_name,
            "step": step_idx,
            "total_steps": len(episode.api_positions),
            "pred_api_name": pred_api_name,
            "pred_param_dict": pred_param_dict,
            "expected_api_name": expected_api_name,
            "correct": is_correct,
            "pred_result": pred_result,
        }

        if not is_correct or is_last:
            self._current_episode = None
            return (TERMINAL_STATE, 1.0 if is_correct else 0.0, True, False, base_info)

        # Advance to next step — return conversation segment as next observation
        self._step_idx += 1
        next_gt = episode.full_history[episode.api_positions[self._step_idx]]
        next_obs = self._next_observation(episode, step_idx)
        base_info["next_expected_api_name"] = next_gt.get("api_name")
        return (next_obs, 1.0, False, False, base_info)



@dataclass
class _Lv3Sample:
    """One API-call evaluation sample for API-Bank level-3."""

    sample_id: int
    api_id: int
    user_input: str
    prior_calls: list[dict[str, Any]]
    all_api_names: list[str]
    ground_truth: dict[str, Any]


def _split_by_uppercase(s: str) -> str:
    return "".join([" " + c if c.isupper() else c for c in s]).strip()


class APIBankLv3Env(Env):
    """
    GEM environment wrapper for API-Bank level-3 API-call evaluation.

    Loads from level-3.json if available; otherwise parses lv3-samples/*.txt files
    and executes GT API calls at load time to obtain ground-truth outputs.
    """

    def __init__(
        self,
        gt_path: Optional[str] = None,
        lv3_samples_dir: Optional[str] = None,
        scene_names: Optional[list] = None,
        seed: int = 0,
        max_api_desc: int = 20,
        **_,
    ):
        super().__init__()
        self._apibank_root = Path(__file__).resolve().parent
        self._runtime = _load_apibank_runtime(self._apibank_root)
        self._ToolManager = self._runtime["ToolManager"]
        self._get_api_call = self._runtime["get_api_call"]
        self._parse_api_call = self._runtime["parse_api_call"]

        self.seed = seed
        self.max_api_desc = max_api_desc
        self.scene_names = set(scene_names) if scene_names is not None else None

        self._tool_manager = self._init_tool_manager()

        if gt_path is not None:
            custom_path = Path(gt_path)
            path = custom_path if custom_path.is_absolute() else self._apibank_root / custom_path
            if not path.exists():
                raise FileNotFoundError(f"API-Bank level-3 GT file not found: {path}")
            self.gt_path: Optional[Path] = path
            self._samples = self._load_samples(path)
        else:
            candidate_json = [
                self._apibank_root / "lv3-samples" / "level-3.json",
                self._apibank_root / "lv3_samples" / "level-3.json",
            ]
            gt_file = next((p for p in candidate_json if p.exists()), None)
            if gt_file is not None:
                self.gt_path = gt_file
                self._samples = self._load_samples(gt_file)
            else:
                txt_dir = (
                    Path(lv3_samples_dir)
                    if lv3_samples_dir
                    else self._apibank_root / "lv3-samples"
                )
                if not txt_dir.exists():
                    raise FileNotFoundError(
                        f"API-Bank level-3 data not found. "
                        f"No level-3.json and no txt dir at: {txt_dir}"
                    )
                self.gt_path = None
                self._samples = self._load_from_txt_dir(txt_dir)

        if not self._samples:
            raise ValueError("No level-3 API-Bank samples loaded.")

        self._index = 0
        self._current: Optional[_Lv3Sample] = None

    def _init_tool_manager(self):
        with _pushd(self._apibank_root):
            return self._ToolManager(apis_dir="./lv3_apis")

    @staticmethod
    def _extract_call_str(raw: str) -> Optional[str]:
        """Extract balanced 'ApiName(...)' from a raw line, stripping comments."""
        stripped = raw.strip().lstrip("- ").strip()
        paren = stripped.find("(")
        if paren == -1 or not re.match(r"^[A-Za-z][A-Za-z0-9]*\(", stripped):
            return None
        depth = 0
        for i in range(paren, len(stripped)):
            if stripped[i] == "(":
                depth += 1
            elif stripped[i] == ")":
                depth -= 1
                if depth == 0:
                    return stripped[: i + 1]
        return None

    def _load_from_txt_dir(self, txt_dir: Path) -> list[_Lv3Sample]:
        samples: list[_Lv3Sample] = []
        sample_id = 0

        for txt_path in sorted(txt_dir.glob("*.txt")):
            scene_stem = txt_path.stem
            if self.scene_names is not None and scene_stem not in self.scene_names:
                continue

            lines = txt_path.read_text(encoding="utf-8").splitlines()

            # Extract first utterance
            user_input = ""
            for i, line in enumerate(lines):
                low = line.lower()
                if "first utterance" in low or "first utterence" in low:
                    colon = line.find(":")
                    if colon != -1:
                        val = line[colon + 1:].strip()
                        if val:
                            user_input = val
                            break
                    for j in range(i + 1, min(i + 5, len(lines))):
                        candidate = lines[j].strip()
                        if candidate:
                            user_input = candidate
                            break
                    break

            # Extract API call strings
            api_call_strs: list[str] = []
            for line in lines:
                call_str = self._extract_call_str(line)
                if call_str:
                    api_call_strs.append(call_str)

            if not user_input or not api_call_strs:
                continue

            # Parse each GT call and execute to obtain output
            parsed_calls: list[tuple] = []
            for call_str in api_call_strs:
                try:
                    api_name, params = self._parse_api_call(call_str)
                    parsed_calls.append((api_name, params))
                except Exception:
                    continue

            if not parsed_calls:
                continue

            all_api_names = sorted({name for name, _ in parsed_calls})
            prior_calls: list[dict[str, Any]] = []

            for api_id, (api_name, params) in enumerate(parsed_calls):
                try:
                    output = self._tool_manager.api_call(api_name, **params)
                except Exception:
                    output = None

                gt = {"api_name": api_name, "output": output}
                samples.append(
                    _Lv3Sample(
                        sample_id=sample_id,
                        api_id=api_id,
                        user_input=user_input,
                        prior_calls=list(prior_calls),
                        all_api_names=all_api_names,
                        ground_truth=gt,
                    )
                )
                prior_calls.append({"api_name": api_name, "input": params, "output": output})

            sample_id += 1

        return samples

    def _load_samples(self, gt_path: Path) -> list[_Lv3Sample]:
        with open(gt_path, "r", encoding="utf-8") as f:
            records = json.load(f)
        if not isinstance(records, list):
            raise ValueError("level-3 ground-truth JSON must be a list")

        samples: list[_Lv3Sample] = []
        for sample_id, record in enumerate(records):
            if not isinstance(record, dict):
                continue
            apis = record.get("apis", [])
            if not isinstance(apis, list):
                continue

            all_api_names = sorted(
                {
                    api_item.get("api_name")
                    for api_item in apis
                    if isinstance(api_item, dict) and isinstance(api_item.get("api_name"), str)
                }
            )

            user_input = str(
                record.get("input")
                or record.get("instruction")
                or record.get("query")
                or record.get("task")
                or ""
            )
            for api_id, gt_api in enumerate(apis):
                if not isinstance(gt_api, dict):
                    continue
                if "api_name" not in gt_api or "output" not in gt_api:
                    continue
                prior_calls = [x for x in apis[:api_id] if isinstance(x, dict)]
                samples.append(
                    _Lv3Sample(
                        sample_id=sample_id,
                        api_id=api_id,
                        user_input=user_input,
                        prior_calls=prior_calls,
                        all_api_names=all_api_names,
                        ground_truth=gt_api,
                    )
                )
        return samples

    def __len__(self) -> int:
        return len(self._samples)

    @staticmethod
    def _render_prior_api_call(call_item: dict[str, Any]) -> str:
        api_name = call_item.get("api_name", "")
        params = call_item.get("input", {})
        output = call_item.get("output")
        if isinstance(params, dict):
            params_text = ", ".join(f"{k}='{v}'" for k, v in params.items())
        else:
            params_text = str(params)
        return f"(API call) [{api_name}({params_text})]\n(API return) {output}"

    def _build_observation(self, sample: _Lv3Sample) -> str:
        try:
            tool_searcher_desc = self._tool_manager.get_api_description("ToolSearcher")
        except Exception:
            tool_searcher_desc = "(ToolSearcher description unavailable)"
        prior_text = "\n".join(self._render_prior_api_call(x) for x in sample.prior_calls)
        return (
            "You will be given a API box, including a set of APIs. "
            "When you want to use a API, you must search it by keywords in a API search engine. "
            "Try to describe it by these keywords. Then the tool search engine will return you "
            "the most related tool information (api name, description, input/output parameters). "
            "You should understand this information and use it in a natural way.\n\n"
            "When calling an API, output it in the format of [ApiName(key1='value1', key2='value2', ...)]. "
            "Your output should start with a square bracket \"[\" and end with a square bracket \"]\".\n"
            f"ToolSearcher API:\n{tool_searcher_desc}\n\n"
            f"(User) {sample.user_input}\n"
            + (f"\n{prior_text}\n" if prior_text else "")
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            idx = seed % len(self._samples)
        else:
            idx = self._index
            self._index = (self._index + 1) % len(self._samples)

        sample = self._samples[idx]
        self._current = sample
        observation = self._build_observation(sample)
        info = {
            "sample_id": sample.sample_id,
            "api_id": sample.api_id,
            "expected_api_name": sample.ground_truth.get("api_name"),
            "gt_path": str(self.gt_path) if self.gt_path else None,
        }
        return observation, info

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._current is None:
            return (
                "No active API-Bank level-3 sample. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_active_sample"},
            )

        sample = self._current
        self._current = None
        ground_truth = sample.ground_truth
        expected_api_name = ground_truth.get("api_name")

        parsed_api_call = self._get_api_call(action)
        if not parsed_api_call:
            return (
                TERMINAL_STATE,
                0.0,
                True,
                True,
                {
                    "sample_id": sample.sample_id,
                    "api_id": sample.api_id,
                    "error": "no_api_call_found",
                    "expected_api_name": expected_api_name,
                },
            )

        try:
            pred_api_name, pred_param_dict = self._parse_api_call(parsed_api_call)
        except Exception as e:
            return (
                TERMINAL_STATE,
                0.0,
                True,
                True,
                {
                    "sample_id": sample.sample_id,
                    "api_id": sample.api_id,
                    "error": "parse_api_call_error",
                    "exception": str(e),
                    "model_api_call": parsed_api_call,
                    "expected_api_name": expected_api_name,
                },
            )

        if pred_api_name != expected_api_name:
            return (
                TERMINAL_STATE,
                0.0,
                True,
                False,
                {
                    "sample_id": sample.sample_id,
                    "api_id": sample.api_id,
                    "error": "api_name_mismatch",
                    "pred_api_name": pred_api_name,
                    "expected_api_name": expected_api_name,
                },
            )

        try:
            if pred_api_name == "ToolSearcher" and "keywords" in pred_param_dict:
                keywords = pred_param_dict["keywords"]
                if isinstance(keywords, str):
                    pred_param_dict["keywords"] = _split_by_uppercase(keywords)

            pred_result = self._tool_manager.api_call(pred_api_name, **pred_param_dict)
            gt_api = self._tool_manager.init_tool(expected_api_name)
            is_correct = bool(gt_api.check_api_call_correctness(pred_result, ground_truth["output"]))
        except Exception as e:
            return (
                TERMINAL_STATE,
                0.0,
                True,
                True,
                {
                    "sample_id": sample.sample_id,
                    "api_id": sample.api_id,
                    "error": "api_execution_error",
                    "pred_api_name": pred_api_name,
                    "pred_param_dict": pred_param_dict,
                    "exception": str(e),
                },
            )

        return (
            TERMINAL_STATE,
            1.0 if is_correct else 0.0,
            True,
            False,
            {
                "sample_id": sample.sample_id,
                "api_id": sample.api_id,
                "pred_api_name": pred_api_name,
                "pred_param_dict": pred_param_dict,
                "expected_api_name": expected_api_name,
                "correct": is_correct,
                "pred_result": pred_result,
            },
        )
