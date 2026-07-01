"""GEM-style environment wrapper for ToolBench tool-use tasks."""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import sys
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Optional, SupportsFloat, Tuple

try:
    import requests as _requests
    _REQUESTS_AVAILABLE = True
except ImportError:
    _REQUESTS_AVAILABLE = False

from gem.core import Env

# ---------- LLM judge prompts (aligned with original ToolBench template.txt) ----------

_JUDGE_ANSWER_PROMPT = """\
Giving the query and answer, give the `answer_status` following these rules:
1. If the answer is a sorry message or not a positive/straight response, return "Unsolved".
2. If it is a positive response, check further:
   2.1 If insufficient to determine, return "Unsure".
   2.2 If sufficient, return "Solved" or "Unsolved".

Query: {query}
Answer: {answer}

Reply with a JSON object only: {{"answer_status": "<Solved|Unsolved|Unsure>", "reason": "<brief reason>"}}"""

_JUDGE_TASK_PROMPT = """\
Check whether this task is solvable with the available tools, following these rules:
1. If the query provides invalid information, return "Unsolvable".
2. If the query needs more information to solve, return "Unsolvable".
3. If unable to draw a conclusion, return "Unsure".
4. If the available tools are enough to solve the query, return "Solvable".

Task: {task}

Reply with a JSON object only: {{"task_status": "<Solvable|Unsolvable|Unsure>", "reason": "<brief reason>"}}"""


def _standardize(text: str) -> str:
    cleaned = re.sub(r"[^一-龥a-zA-Z0-9_]", "_", text or "")
    cleaned = re.sub(r"(_)\1+", "_", cleaned).strip("_").lower()
    if cleaned and cleaned[0].isdigit():
        cleaned = f"get_{cleaned}"
    return cleaned


def _change_name(name: str) -> str:
    if name in {"from", "class", "return", "false", "true", "id", "and"}:
        return f"is_{name}"
    return name


def _standardize_category(category: str) -> str:
    standardized = (category or "").replace(" ", "_").replace(",", "_").replace("/", "_")
    standardized = re.sub(r"_+", "_", standardized)
    return standardized.strip("_")


class ToolBenchEnv(Env):
    """Multi-turn ToolBench environment in GEM interface.

    Supports two query file formats:
    - Inline format (G1_instruction.json): each api_list item already contains
      api_description, required_parameters, optional_parameters. No disk lookup needed.
    - Reference format (G1_query.json): api_list items only have category/tool/api names;
      full schemas are loaded from tool_root_dir JSON files.

    Tool execution priority:
    1. Local api.py if present under tool_root_dir
    2. ToolBench HTTP server if rapidapi_key is provided
    """

    _TOOLBENCH_SERVER = "http://8.130.32.149:8080/rapidapi"

    def __init__(
        self,
        query_file: Optional[str] = None,
        tool_root_dir: Optional[str] = None,
        max_steps: int = 12,
        max_observation_length: int = 2048,
        rapidapi_key: Optional[str] = None,
        judge_model: Optional[str] = None,
        seed: int = 0,
        **_,
    ):
        super().__init__()
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self._root = Path(__file__).resolve().parent
        self.query_file = self._resolve_path(
            query_file,
            default=self._root / "data" / "test_instruction" / "G1_instruction.json",
        )
        self.tool_root_dir = self._resolve_path(
            tool_root_dir,
            default=self._root / "data" / "toolenv" / "tools",
        )
        self.max_steps = max_steps
        self.max_observation_length = max_observation_length
        self.rapidapi_key = rapidapi_key or ""
        self.seed = seed

        if not self.query_file.exists():
            raise FileNotFoundError(f"ToolBench query file not found: {self.query_file}")

        self._queries = self._load_queries(self.query_file)
        if not self._queries:
            raise ValueError(f"No ToolBench queries loaded from {self.query_file}")

        # LLM judge (optional) — uses gem.utils.model.Model
        self._judge = None
        if judge_model is not None:
            sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
            from gem.utils.model import Model
            cfg = SimpleNamespace(
                model_name=judge_model,
                max_tokens=512,
                temperature=0.0,
                seed=42,
            )
            self._judge = Model(cfg)

        self._module_cache: dict[Path, ModuleType] = {}
        self._current_idx = 0
        self._current_sample: Optional[dict[str, Any]] = None
        self._steps = 0
        self._successful_tool_calls = 0
        self._function_map: dict[str, dict[str, Any]] = {}

    def _resolve_path(self, path_value: Optional[str], default: Path) -> Path:
        if path_value is None:
            return default
        p = Path(path_value)
        return p if p.is_absolute() else self._root / p

    @staticmethod
    def _load_queries(path: Path) -> list[dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, list):
            raise ValueError("ToolBench query file must be a JSON list.")
        return [item for item in loaded if isinstance(item, dict) and "query" in item]

    @staticmethod
    def _extract_json_obj(text: str) -> Optional[dict[str, Any]]:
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

    def _parse_action(self, action: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
        payload = self._extract_json_obj(action)
        if payload is None:
            return "__invalid__", {}, {"parse_mode": "invalid_json"}

        name = str(payload.get("name", "Finish"))
        arguments = payload.get("arguments", payload.get("kwargs", {}))
        if not isinstance(arguments, dict):
            arguments = {}

        if name == "Finish" and "return_type" not in arguments:
            if "return_type" in payload:
                arguments["return_type"] = payload["return_type"]
            elif "final_answer" in payload:
                arguments["return_type"] = "give_answer"
                arguments["final_answer"] = payload["final_answer"]

        return name, arguments, {"parse_mode": "json"}

    # ------------------------------------------------------------------
    # Function schema building
    # ------------------------------------------------------------------

    @staticmethod
    def _params_from_list(
        raw_params: list[dict[str, Any]],
        map_type: dict[str, str],
    ) -> tuple[dict[str, Any], list[str]]:
        """Convert a required/optional parameter list to (properties, field_names)."""
        properties: dict[str, Any] = {}
        fields: list[str] = []
        for raw_param in raw_params or []:
            if not isinstance(raw_param, dict):
                continue
            param_name = _change_name(_standardize(str(raw_param.get("name", ""))))
            if not param_name:
                continue
            param_type = map_type.get(str(raw_param.get("type", "STRING")), "string")
            prop: dict[str, Any] = {
                "type": param_type,
                "description": str(raw_param.get("description", ""))[:256],
            }
            default = raw_param.get("default", "")
            if str(default) != "":
                prop["example_value"] = default
            properties[param_name] = prop
            fields.append(param_name)
        return properties, fields

    def _build_fn_from_inline(
        self,
        item: dict[str, Any],
        map_type: dict[str, str],
    ) -> Optional[dict[str, Any]]:
        """Build function schema from an inline api_list item (G1_instruction format)."""
        category_name = item.get("category_name", "")
        tool_name = item.get("tool_name", "")
        api_name = item.get("api_name", "")
        if not (category_name and tool_name and api_name):
            return None

        standardized_tool_name = _standardize(tool_name)
        pure_api_name = _change_name(_standardize(api_name))

        fn_name = f"{pure_api_name}_for_{standardized_tool_name}"[-64:]
        api_desc = str(item.get("api_description", "")).strip()[:256]
        fn_desc = (
            f"This is the subfunction for tool '{standardized_tool_name}'. "
            f"{api_desc}"
        ).strip()

        req_props, req_fields = self._params_from_list(
            item.get("required_parameters", []), map_type
        )
        opt_props, opt_fields = self._params_from_list(
            item.get("optional_parameters", []), map_type
        )

        fn_schema: dict[str, Any] = {
            "name": fn_name,
            "description": fn_desc,
            "parameters": {
                "type": "object",
                "properties": {**req_props, **opt_props},
                "required": req_fields,
                "optional": opt_fields,
            },
        }
        self._function_map[fn_name] = {
            "category_name": category_name,
            "tool_name": standardized_tool_name,
            "tool_name_original": tool_name,
            "api_name": pure_api_name,
            "api_name_original": api_name,
        }
        return fn_schema

    def _build_fn_from_disk(
        self,
        item: dict[str, Any],
        map_type: dict[str, str],
    ) -> Optional[dict[str, Any]]:
        """Build function schema by loading tool JSON from disk (G1_query format)."""
        category_name = item.get("category_name", "")
        tool_name = item.get("tool_name", "")
        api_name = item.get("api_name", "")
        if not (category_name and tool_name and api_name):
            return None

        try:
            standardized_tool_name, tool_json, _ = self._load_tool_json(
                category_name, tool_name
            )
        except Exception as e:
            warnings.warn(f"ToolBench: skipping tool '{tool_name}' ({category_name}): {e}")
            return None

        pure_api_name = _change_name(_standardize(api_name))
        matched_api = None
        for api_dict in tool_json.get("api_list", []):
            if not isinstance(api_dict, dict):
                continue
            if _change_name(_standardize(str(api_dict.get("name", "")))) == pure_api_name:
                matched_api = api_dict
                break
        if matched_api is None:
            warnings.warn(
                f"ToolBench: api '{api_name}' not found in tool '{tool_name}'"
            )
            return None

        fn_name = f"{pure_api_name}_for_{standardized_tool_name}"[-64:]
        fn_desc = (
            f"This is the subfunction for tool '{standardized_tool_name}'. "
            f"{str(matched_api.get('description', '')).strip()[:256]}"
        ).strip()

        req_props, req_fields = self._params_from_list(
            matched_api.get("required_parameters", []), map_type
        )
        opt_props, opt_fields = self._params_from_list(
            matched_api.get("optional_parameters", []), map_type
        )

        fn_schema: dict[str, Any] = {
            "name": fn_name,
            "description": fn_desc,
            "parameters": {
                "type": "object",
                "properties": {**req_props, **opt_props},
                "required": req_fields,
                "optional": opt_fields,
            },
        }
        self._function_map[fn_name] = {
            "category_name": category_name,
            "tool_name": standardized_tool_name,
            "tool_name_original": tool_name,
            "api_name": pure_api_name,
            "api_name_original": api_name,
        }
        return fn_schema

    def _build_functions(self, sample: dict[str, Any]) -> list[dict[str, Any]]:
        functions: list[dict[str, Any]] = []
        self._function_map = {}
        api_list = sample.get("api_list", [])
        if not isinstance(api_list, list):
            api_list = []

        map_type = {"NUMBER": "integer", "STRING": "string", "BOOLEAN": "boolean"}
        for item in api_list:
            if not isinstance(item, dict):
                continue
            # Inline format: item already carries full parameter specs.
            # Reference format: only category/tool/api names, need disk lookup.
            is_inline = "required_parameters" in item or "api_description" in item
            if is_inline:
                fn = self._build_fn_from_inline(item, map_type)
            else:
                fn = self._build_fn_from_disk(item, map_type)
            if fn is not None:
                functions.append(fn)

        if not functions:
            warnings.warn(
                f"ToolBench: no tool functions loaded for query "
                f"'{sample.get('query_id', '?')}'. "
                "Check that query_file and tool_root_dir are correct."
            )

        finish = {
            "name": "Finish",
            "description": (
                "Call this function at task end. return_type must be "
                "'give_answer' or 'give_up_and_restart'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "return_type": {
                        "type": "string",
                        "enum": ["give_answer", "give_up_and_restart"],
                    },
                    "final_answer": {
                        "type": "string",
                        "description": "Final user-facing answer when return_type is give_answer.",
                    },
                },
                "required": ["return_type"],
            },
        }
        functions.append(finish)
        return functions

    def _build_observation(self, sample: dict[str, Any], functions: list[dict[str, Any]]) -> str:
        query = str(sample.get("query", ""))
        tools_json = json.dumps(functions, ensure_ascii=False, indent=2)
        return (
            "You are solving a ToolBench task.\n"
            "Output one action JSON each turn.\n"
            'Format: {"name": "<function_name>", "arguments": {...}}\n'
            'You must eventually call {"name":"Finish","arguments":{"return_type":"give_answer","final_answer":"..."}}.\n\n'
            f"User query:\n{query}\n\n"
            f"Available functions:\n{tools_json}"
        )

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    def _load_api_module(self, category_name: str, tool_name: str) -> ModuleType:
        category_dir = _standardize_category(category_name)
        module_path = self.tool_root_dir / category_dir / tool_name / "api.py"
        if not module_path.exists():
            raise FileNotFoundError(f"Tool implementation not found: {module_path}")
        if module_path in self._module_cache:
            return self._module_cache[module_path]

        module_name = f"toolbench_local_{hash(str(module_path)) & 0xFFFFFFFF:x}"
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load module spec from {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._module_cache[module_path] = module
        return module

    def _execute_via_server(
        self, mapping: dict[str, Any], arguments: dict[str, Any]
    ) -> tuple[str, int, dict[str, Any]]:
        """Call the ToolBench RapidAPI server."""
        if not _REQUESTS_AVAILABLE:
            return (
                json.dumps({"error": "requests package not installed", "response": ""}),
                12,
                {},
            )
        if not self.rapidapi_key:
            return (
                json.dumps({"error": "No rapidapi_key provided for server execution", "response": ""}),
                12,
                {},
            )
        payload = {
            "category": mapping["category_name"],
            "tool_name": mapping["tool_name"],
            "api_name": mapping["api_name_original"],
            "tool_input": json.dumps(arguments or {}),
            "strip": "truncate",
            "toolbench_key": self.rapidapi_key,
        }
        try:
            resp = _requests.post(self._TOOLBENCH_SERVER, json=payload, timeout=15)
            if resp.status_code != 200:
                return (
                    json.dumps({"error": f"Server error status {resp.status_code}", "response": ""}),
                    12,
                    {},
                )
            response = resp.json()
        except Exception as e:
            return json.dumps({"error": f"Request error: {e}", "response": ""}), 12, {}

        err = response.get("error", "")
        if err == "API not working error...":
            status_code = 6
        elif err in ("Unauthorized error...", "Unsubscribed error..."):
            status_code = 7
        elif err == "Too many requests error...":
            status_code = 9
        elif err == "Rate limit per minute error...":
            status_code = 10
        elif err == "Message error...":
            status_code = 11
        else:
            status_code = 0

        obs = json.dumps(response, ensure_ascii=False)
        if len(obs) > self.max_observation_length:
            obs = obs[: self.max_observation_length] + "..."
        return obs, status_code, {}

    def _execute_function(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[str, int, dict[str, Any]]:
        mapping = self._function_map.get(name)
        if mapping is None:
            return json.dumps({"error": f"No such function name: {name}", "response": ""}), 1, {}

        # Try local api.py first.
        category_dir = _standardize_category(mapping["category_name"])
        module_path = self.tool_root_dir / category_dir / mapping["tool_name"] / "api.py"
        if module_path.exists():
            try:
                module = self._load_api_module(mapping["category_name"], mapping["tool_name"])
                func = getattr(module, mapping["api_name"])
            except Exception as e:
                return (
                    json.dumps({"error": f"Function load error: {e}", "response": ""}),
                    12,
                    {"exception": str(e)},
                )
            call_kwargs = dict(arguments or {})
            try:
                signature = inspect.signature(func)
                if "toolbench_rapidapi_key" in signature.parameters:
                    call_kwargs.setdefault("toolbench_rapidapi_key", self.rapidapi_key)
                result = func(**call_kwargs)
                obs = str(result)[: self.max_observation_length]
                response = {"error": "", "response": obs}
                return json.dumps(response, ensure_ascii=False), 0, {"tool_result": result}
            except Exception as e:
                response = {"error": f"Function executing error: {e}", "response": ""}
                return json.dumps(response, ensure_ascii=False), 12, {"exception": str(e)}

        # Fall back to ToolBench HTTP server.
        return self._execute_via_server(mapping, arguments)

    def _load_tool_json(
        self, category_name: str, tool_name: str
    ) -> tuple[str, dict[str, Any], str]:
        std_tool_name = _standardize(tool_name)
        category_dir = _standardize_category(category_name)
        tool_json_path = self.tool_root_dir / category_dir / f"{std_tool_name}.json"
        if not tool_json_path.exists():
            raise FileNotFoundError(f"Tool schema not found: {tool_json_path}")
        with open(tool_json_path, "r", encoding="utf-8") as f:
            return std_tool_name, json.load(f), str(tool_json_path)

    # ------------------------------------------------------------------
    # LLM judge (aligned with original ToolBench eval_pass_rate logic)
    # ------------------------------------------------------------------

    def _call_judge(self, prompt: str) -> dict[str, Any]:
        """Call the judge model and parse its JSON response."""
        messages = [{"role": "user", "content": prompt}]
        raw = self._judge.generate(messages)
        try:
            # strip markdown fences if present
            text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", raw.strip())
            text = re.sub(r"\n?```$", "", text).strip()
            match = re.search(r"\{[\s\S]*\}", text)
            return json.loads(match.group(0)) if match else {}
        except Exception:
            return {}

    def _check_answer_status(self, query: str, final_answer: str) -> str:
        """Returns 'Solved', 'Unsolved', or 'Unsure'."""
        prompt = _JUDGE_ANSWER_PROMPT.format(query=query, answer=final_answer)
        result = self._call_judge(prompt)
        return result.get("answer_status", "Unsure")

    def _check_task_solvable(self, query: str, available_tools: list) -> str:
        """Returns 'Solvable', 'Unsolvable', or 'Unsure'."""
        task = json.dumps({"query": query, "available_tools": available_tools}, ensure_ascii=False)
        prompt = _JUDGE_TASK_PROMPT.format(task=task)
        result = self._call_judge(prompt)
        return result.get("task_status", "Unsure")

    def _compute_reward(self, query: str, final_answer: str, available_tools: list) -> tuple[float, dict]:
        """Compute reward following original ToolBench is_passed logic.

        is_passed matrix (from rtl.py):
            Solved   + any         -> Passed  (1.0)
            Unsolved + Solvable    -> Failed   (0.0)
            Unsolved + Unsolvable  -> Passed   (1.0)  task was impossible, giving up is correct
            Unsolved + Unsure      -> Unsure   (0.5)
            Unsure   + Unsolvable  -> Passed   (1.0)
            Unsure   + other       -> Unsure   (0.5)

        Falls back to successful_tool_calls heuristic when no judge is configured.
        """
        if self._judge is None:
            reward = 1.0 if self._successful_tool_calls > 0 else 0.0
            return reward, {"judge": "heuristic", "answer_status": None, "task_status": None}

        answer_status = self._check_answer_status(query, final_answer)
        task_status = None
        reward = 0.0

        if answer_status == "Solved":
            reward = 1.0
        else:
            task_status = self._check_task_solvable(query, available_tools)
            if task_status == "Unsolvable":
                reward = 1.0
            elif answer_status == "Unsolved" and task_status == "Solvable":
                reward = 0.0
            else:
                reward = 0.5  # Unsure cases

        return reward, {
            "judge": "llm",
            "answer_status": answer_status,
            "task_status": task_status,
        }

    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            idx = seed % len(self._queries)
        else:
            idx = self._current_idx
            self._current_idx = (self._current_idx + 1) % len(self._queries)

        self._current_sample = self._queries[idx]
        self._steps = 0
        self._successful_tool_calls = 0
        functions = self._build_functions(self._current_sample)
        observation = self._build_observation(self._current_sample, functions)
        info = {
            "query_id": self._current_sample.get("query_id", idx),
            "query_file": str(self.query_file),
            "tool_root_dir": str(self.tool_root_dir),
            "num_functions": len(functions),
            "max_steps": self.max_steps,
        }
        return observation, info

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._current_sample is None:
            return (
                "No active ToolBench sample. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_active_sample"},
            )

        name, arguments, parse_info = self._parse_action(action)
        self._steps += 1

        terminated = False
        truncated = False
        reward = 0.0
        function_info: dict[str, Any] = {}
        judge_info: dict[str, Any] = {}

        if name == "__invalid__":
            observation = '{"error": "Invalid action format. Output a single JSON object with \\"name\\" and \\"arguments\\" fields."}'
            status_code = 2

        elif name == "Finish":
            if "return_type" not in arguments:
                observation = '{error:"must have \\"return_type\\""}'
                status_code = 2
            else:
                return_type = str(arguments.get("return_type"))
                if return_type == "give_up_and_restart":
                    observation = '{"response":"chose to give up and restart"}'
                    status_code = 4
                    terminated = True
                elif return_type == "give_answer":
                    if "final_answer" not in arguments:
                        observation = '{error:"must have \\"final_answer\\""}'
                        status_code = 2
                    else:
                        available_tools = (
                            self._current_sample.get("api_list", [])
                            if self._current_sample else []
                        )
                        reward, judge_info = self._compute_reward(
                            query=str(self._current_sample.get("query", "")),
                            final_answer=str(arguments["final_answer"]),
                            available_tools=available_tools,
                        )
                        observation = '{"response":"successfully giving the final answer."}'
                        status_code = 3
                        terminated = True
                else:
                    observation = '{error:"\\"return_type\\" is not a valid choice"}'
                    status_code = 2
        else:
            observation, status_code, function_info = self._execute_function(name, arguments)
            if status_code == 0:
                self._successful_tool_calls += 1

        if not terminated and self._steps >= self.max_steps:
            truncated = True
            terminated = True

        info = {
            "query_id": self._current_sample.get("query_id"),
            "steps": self._steps,
            "action_name": name,
            "action_arguments": arguments,
            "status_code": status_code,
            "terminated_by_finish": name == "Finish",
            "successful_tool_calls": self._successful_tool_calls,
            **parse_info,
            **function_info,
            **judge_info,
        }

        if terminated:
            self._current_sample = None

        return observation, reward, terminated, truncated, info
