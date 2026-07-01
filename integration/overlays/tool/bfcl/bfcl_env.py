"""GEM-style environment wrapper for BFCL (Berkeley Function Calling Leaderboard)."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env
from gem.utils.constants import TERMINAL_STATE


def _load_bfcl_runtime():
    """Load BFCL modules from local source tree."""
    bfcl_root = Path(__file__).resolve().parent
    bfcl_root_str = str(bfcl_root)
    if bfcl_root_str not in sys.path:
        sys.path.insert(0, bfcl_root_str)

    try:
        from bfcl_eval.constants.enums import Language, ReturnFormat
        from bfcl_eval.eval_checker.eval_runner import (
            _evaluate_single_ast_entry,
            _evaluate_single_agentic_entry,
            _evaluate_single_multi_turn_entry,
            _evaluate_single_relevance_entry,
        )
        from bfcl_eval.constants.default_prompts import (
            DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
        )
        from bfcl_eval.model_handler.utils import (
            default_decode_ast_prompting,
            default_decode_execute_prompting,
        )
        from bfcl_eval.utils import (
            extract_test_category_from_id,
            is_agentic,
            is_multi_turn,
            is_java,
            is_js,
            is_relevance_or_irrelevance,
            load_dataset_entry,
            load_ground_truth_entry,
            parse_test_category_argument,
            sort_key,
        )
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Failed to import BFCL runtime from local source. "
            f"Expected under: {bfcl_root}"
        ) from e

    return {
        "Language": Language,
        "ReturnFormat": ReturnFormat,
        "_evaluate_single_ast_entry": _evaluate_single_ast_entry,
        "_evaluate_single_agentic_entry": _evaluate_single_agentic_entry,
        "_evaluate_single_multi_turn_entry": _evaluate_single_multi_turn_entry,
        "_evaluate_single_relevance_entry": _evaluate_single_relevance_entry,
        "DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC": DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
        "default_decode_ast_prompting": default_decode_ast_prompting,
        "default_decode_execute_prompting": default_decode_execute_prompting,
        "extract_test_category_from_id": extract_test_category_from_id,
        "is_agentic": is_agentic,
        "is_multi_turn": is_multi_turn,
        "is_java": is_java,
        "is_js": is_js,
        "is_relevance_or_irrelevance": is_relevance_or_irrelevance,
        "load_dataset_entry": load_dataset_entry,
        "load_ground_truth_entry": load_ground_truth_entry,
        "parse_test_category_argument": parse_test_category_argument,
        "sort_key": sort_key,
    }


class _PromptOnlyHandler:
    """Minimal decoder used by BFCL checkers."""

    def __init__(self, decode_fn, execute_fn, python_return_format):
        self._decode_fn = decode_fn
        self._execute_fn = execute_fn
        self._python_return_format = python_return_format

    def decode_ast(self, result, language, has_tool_call_tag=False):
        return self._decode_fn(result, language=language, has_tool_call_tag=has_tool_call_tag)

    def decode_execute(self, result, has_tool_call_tag=False):
        return self._execute_fn(result, has_tool_call_tag=has_tool_call_tag)


class BFCLenv(Env):
    """BFCL environment in GEM interface with multi-turn support."""

    def __init__(
        self,
        test_categories: Optional[list[str]] = None,
        model_name_for_checker: str = "gorilla-openfunctions-v2",
        include_non_python: bool = False,
        seed: int = 0,
        **_,
    ):
        super().__init__()
        rt = _load_bfcl_runtime()
        self._rt = rt
        self._lang_enum = rt["Language"]
        self._return_fmt_enum = rt["ReturnFormat"]
        self._eval_ast = rt["_evaluate_single_ast_entry"]
        self._eval_agentic = rt["_evaluate_single_agentic_entry"]
        self._eval_multi = rt["_evaluate_single_multi_turn_entry"]
        self._eval_rel = rt["_evaluate_single_relevance_entry"]
        self._extract_cat = rt["extract_test_category_from_id"]
        self._is_agentic = rt["is_agentic"]
        self._is_multi = rt["is_multi_turn"]
        self._is_rel = rt["is_relevance_or_irrelevance"]
        self._is_java = rt["is_java"]
        self._is_js = rt["is_js"]
        self._additional_function_prompt = rt["DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC"]

        self.model_name_for_checker = model_name_for_checker
        self.seed = seed

        if test_categories is None:
            test_categories = [
                "simple_python",
                "multiple",
                "parallel",
                "parallel_multiple",
                "irrelevance",
                "live_simple",
                "live_multiple",
                "live_parallel",
                "live_parallel_multiple",
                "live_irrelevance",
                "live_relevance",
                "multi_turn",
            ]

        categories = rt["parse_test_category_argument"](test_categories)
        if not include_non_python:
            categories = [c for c in categories if ("java" not in c and "javascript" not in c)]
        self.test_categories = categories

        self.entries: list[dict[str, Any]] = []
        self._gt_by_id: dict[str, dict[str, Any]] = {}

        for category in self.test_categories:
            self.entries.extend(
                rt["load_dataset_entry"](
                    category,
                    include_prereq=False,
                    include_language_specific_hint=False,
                )
            )
            if not self._is_rel(category):
                for gt in rt["load_ground_truth_entry"](category):
                    self._gt_by_id[gt["id"]] = gt

        self.entries = sorted(self.entries, key=rt["sort_key"])
        if not self.entries:
            raise ValueError("No BFCL entries loaded. Please check selected test_categories.")

        self._handler = _PromptOnlyHandler(
            rt["default_decode_ast_prompting"],
            rt["default_decode_execute_prompting"],
            self._return_fmt_enum.PYTHON,
        )
        self.current_idx = 0
        self.current_entry: Optional[dict[str, Any]] = None
        self.current_turn_idx: int = 0
        self._turn_actions: list[list[str]] = []
        self._agentic_actions: list[str] = []
        self._active_functions: list[dict[str, Any]] = []
        self._holdout_functions: dict[str, list[dict[str, Any]]] = {}
        self._holdout_applied_turns: set[str] = set()

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            idx = seed % len(self.entries)
        else:
            idx = self.current_idx
            self.current_idx = (self.current_idx + 1) % len(self.entries)

        self.current_entry = self.entries[idx]
        self.current_turn_idx = 0
        self._turn_actions = []
        self._agentic_actions = []
        self._active_functions = deepcopy(self.current_entry.get("function", []))
        self._holdout_functions = deepcopy(self.current_entry.get("missed_function", {}))
        self._holdout_applied_turns = set()

        observation = self._build_observation(self.current_entry, turn_idx=0)
        info = {
            "id": self.current_entry["id"],
            "category": self._extract_cat(self.current_entry["id"]),
            "num_functions": len(self.current_entry.get("function", [])),
            "turn_idx": 0,
            "total_turns": len(self.current_entry.get("question", [])),
        }
        return observation, info

    def _apply_holdout_for_turn(self, turn_idx: int) -> None:
        turn_key = str(turn_idx)
        if turn_key in self._holdout_applied_turns:
            return
        holdout_funcs = self._holdout_functions.get(turn_key, [])
        if holdout_funcs:
            self._active_functions.extend(deepcopy(holdout_funcs))
        self._holdout_applied_turns.add(turn_key)

    def _get_turn_messages(self, entry: dict[str, Any], turn_idx: int) -> list[dict[str, Any]]:
        turns = entry.get("question", [])
        if turn_idx < 0 or turn_idx >= len(turns):
            return []

        self._apply_holdout_for_turn(turn_idx)
        current_turn = turns[turn_idx] or []
        if current_turn:
            return current_turn

        if str(turn_idx) in self._holdout_functions:
            return [{"role": "user", "content": self._additional_function_prompt}]
        return []

    _SYSTEM_PROMPT = (
        "You are an expert in composing functions. "
        "You are given a question and a set of possible functions. "
        "Based on the question, you will need to make one or more function/tool calls to achieve the purpose. "
        "If none of the functions can be used, point it out. "
        "If the given question lacks the parameters required by the function, also point it out.\n"
        "You should only return the function calls in your response.\n\n"
        "If you decide to invoke any of the function(s), you MUST put it in the format of "
        "[func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params)]\n"
        "You SHOULD NOT include any other text in the response.\n\n"
        "At each turn, you should try your best to complete the tasks requested by the user within the current turn. "
        "Continue to output functions to call until you have fulfilled the user's request to the best of your ability. "
        "Once you have no more functions to call, the system will consider the current turn complete and proceed to the next turn or task.\n\n"
        "Here is a list of functions in JSON format that you can invoke.\n{functions}\n"
    )

    def _build_observation(self, entry: dict[str, Any], turn_idx: int = 0) -> str:
        category = self._extract_cat(entry["id"])
        # _get_turn_messages also applies holdout functions for this turn
        current_turn = self._get_turn_messages(entry, turn_idx)
        user_content = "\n".join(
            msg.get("content", "") for msg in current_turn if msg.get("role") == "user"
        )
        functions_text = json.dumps(self._active_functions, ensure_ascii=False, indent=2)

        # Turn 0 or single-turn: full system prompt + functions + user message
        if not self._is_multi(category) or turn_idx == 0:
            return self._SYSTEM_PROMPT.format(functions=functions_text) + "\n" + user_content

        # Subsequent multi-turn turns: infer.py already carries conversation history.
        # If new holdout functions were added this turn, prepend the updated function list.
        if self._holdout_functions.get(str(turn_idx)):
            return f"{functions_text}\n{user_content}"

        return user_content

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self.current_entry is None:
            return (
                "No active BFCL sample. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_active_sample"},
            )

        entry = self.current_entry
        entry_id = entry["id"]
        category = self._extract_cat(entry_id)

        if self._is_agentic(category):
            self._agentic_actions.append(action)

            gt = self._gt_by_id.get(entry_id)
            if gt is None:
                self.current_entry = None
                return (
                    TERMINAL_STATE,
                    0.0,
                    True,
                    True,
                    {"error": "missing_ground_truth", "id": entry_id, "category": category},
                )

            result = self._eval_agentic(
                self._handler,
                entry_id,
                [self._agentic_actions],
                gt["ground_truth"],
                deepcopy(entry),
                self.model_name_for_checker,
                category,
            )
            reward = 1.0 if result.get("valid", False) else 0.0
            info = {
                "id": entry_id,
                "category": category,
                "valid": bool(result.get("valid", False)),
                "result": result,
            }
            self.current_entry = None
            return TERMINAL_STATE, reward, True, False, info

        if self._is_multi(category):
            self._turn_actions.append([action])
            total_turns = len(entry.get("question", []))
            is_last_turn = self.current_turn_idx >= total_turns - 1

            if not is_last_turn:
                self.current_turn_idx += 1
                next_observation = self._build_observation(entry, turn_idx=self.current_turn_idx)
                return (
                    next_observation,
                    0.0,
                    False,
                    False,
                    {
                        "id": entry_id,
                        "category": category,
                        "turn_idx": self.current_turn_idx,
                        "total_turns": total_turns,
                        "waiting_for_more_turns": True,
                    },
                )

            gt = self._gt_by_id.get(entry_id)
            if gt is None:
                self.current_entry = None
                return (
                    TERMINAL_STATE,
                    0.0,
                    True,
                    True,
                    {"error": "missing_ground_truth", "id": entry_id, "category": category},
                )

            result = self._eval_multi(
                self._handler,
                entry_id,
                self._turn_actions,
                gt["ground_truth"],
                deepcopy(entry),
                self.model_name_for_checker,
                category,
            )
            reward = 1.0 if result.get("valid", False) else 0.0
            info = {
                "id": entry_id,
                "category": category,
                "valid": bool(result.get("valid", False)),
                "result": result,
                "turns_collected": len(self._turn_actions),
            }
            self.current_entry = None
            return TERMINAL_STATE, reward, True, False, info

        if self._is_rel(category):
            result = self._eval_rel(
                self._handler,
                entry_id,
                action,
                entry,
                self.model_name_for_checker,
                category,
            )
        else:
            if self._is_java(category):
                language = self._lang_enum.JAVA
                return_format = self._return_fmt_enum.JAVA
            elif self._is_js(category):
                language = self._lang_enum.JAVASCRIPT
                return_format = self._return_fmt_enum.JAVASCRIPT
            else:
                language = self._lang_enum.PYTHON
                return_format = self._return_fmt_enum.PYTHON

            gt = self._gt_by_id.get(entry_id)
            if gt is None:
                self.current_entry = None
                return (
                    TERMINAL_STATE,
                    0.0,
                    True,
                    True,
                    {"error": "missing_ground_truth", "id": entry_id, "category": category},
                )

            result = self._eval_ast(
                self._handler,
                entry_id,
                action,
                gt["ground_truth"],
                entry,
                self.model_name_for_checker,
                category,
                language=language,
                return_format=return_format,
                has_tool_call_tag=False,
            )

        reward = 1.0 if result.get("valid", False) else 0.0
        info = {
            "id": entry_id,
            "category": category,
            "valid": bool(result.get("valid", False)),
            "result": result,
        }
        self.current_entry = None
        return TERMINAL_STATE, reward, True, True, info
