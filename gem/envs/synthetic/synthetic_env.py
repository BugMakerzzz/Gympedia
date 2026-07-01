# Copyright 2025 AxonRL Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""
Synthetic tool-call environment (v4 multi-query schema).

File schema
-----------
{
  "path_id":    int,
  "domain":     str,
  "skill_path": [str],
  "initial_state": { "<collection>": [...] },
  "tool_implementations": { "<tool_name>": "def run(state, **kwargs) -> str" },
  "global_tools": [ { tool schema } ],
  "queries": [
    {
      "query_id":    int,
      "skill_path":  [str],
      "instruction": str,
      "steps": [
        {
          "step_index": int,
          "step_id":   str,
          "expected_tool_calls": [ {"tool_name": str, "arguments": {}} ],
          "evaluation_criteria": [str]
        }
      ]
    }
  ]
}

reset(seed) selects queries[seed % len(queries)] and resets initial_state.
Reward fires when agent call chain contains golden chain as a subsequence.

Generation
----------
generate_env_files_from_graph(graph_data, paths, nodes_to_steps, output_dir, env_name, model)
  Phase 1: LLM designs domain (initial_state + tools) per workflow steps.
  Phase 2: LLM generates n_queries queries for that domain.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "graph"))

from gem.core import Env
from gem.utils.constants import TERMINAL_STATE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _exec_fn(code: str, fn_name: str = "run") -> Any:
    ns: dict = {}
    exec(compile(code, "<generated>", "exec"), ns)
    return ns[fn_name]


def _parse_action(action: str) -> tuple[str, dict]:
    # try ToolBench JSON format first: {"name": "...", "arguments": {...}}
    json_candidate = _extract_json(action)
    if json_candidate and "name" in json_candidate:
        return json_candidate["name"], json_candidate.get("arguments", {})

    m = re.search(r"\[?\s*(\w+)\s*\(", action)
    fn = m.group(1) if m else ""
    args_str = re.search(r"\w+\s*\((.*)\)\s*\]?$", action, re.DOTALL)
    args: dict = {}
    if not args_str:
        return fn, args

    s = args_str.group(1).strip()
    # extract key=value pairs, respecting nested brackets/quotes
    i = 0
    while i < len(s):
        # skip whitespace and commas between params
        while i < len(s) and s[i] in " ,\n":
            i += 1
        if i >= len(s):
            break
        # read key
        key_m = re.match(r"(\w+)\s*=\s*", s[i:])
        if not key_m:
            break
        key = key_m.group(1)
        i += key_m.end()
        # read value with bracket/quote awareness
        value, consumed = _extract_value(s[i:])
        i += consumed
        args[key] = value
    return fn, args


def _extract_value(s: str):
    """Extract one argument value from the start of s, return (parsed_value, chars_consumed)."""
    if not s:
        return "", 0
    depth = 0
    in_str = False
    str_char = None
    i = 0
    while i < len(s):
        c = s[i]
        if in_str:
            if c == "\\" :
                i += 2
                continue
            if c == str_char:
                in_str = False
        else:
            if c in ('"', "'"):
                in_str = True
                str_char = c
            elif c in ("[", "(", "{"):
                depth += 1
            elif c in ("]", ")", "}"):
                if depth == 0:
                    break
                depth -= 1
            elif c == "," and depth == 0:
                break
        i += 1
    raw = s[:i].strip()
    try:
        return ast.literal_eval(raw), i
    except Exception:
        return raw.strip("\"'"), i


def _args_match(actual: Any, expected: Any) -> bool:
    """Compare an actual parsed arg value against a golden expected value."""
    if isinstance(expected, list) and isinstance(actual, list):
        return sorted(str(x) for x in actual) == sorted(str(x) for x in expected)
    return str(actual).strip("\"'") == str(expected).strip("\"'")


def _chain_contains_golden(agent_chain: list[dict], golden_chain: list[dict]) -> bool:
    g_idx = 0
    for call in agent_chain:
        if g_idx >= len(golden_chain):
            break
        if not call.get("valid", True):
            continue
        g = golden_chain[g_idx]
        if call["tool"] != g["tool_name"]:
            continue
        if all(_args_match(call["args"].get(k), v) for k, v in g.get("arguments", {}).items()):
            g_idx += 1
    return g_idx == len(golden_chain)


def _extract_json(text: str) -> dict | None:
    if not text or not text.strip():
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fence.group(1) if fence else text.strip()
    # LLMs sometimes escape single quotes as \' which is invalid JSON — unescape them
    candidate = candidate.replace("\\'", "'")
    # LLMs sometimes embed literal tabs/newlines inside JSON strings instead of \t/\n
    # Escape them only when they appear inside quoted strings
    def _escape_control_chars(s: str) -> str:
        result, in_string, i = [], False, 0
        while i < len(s):
            c = s[i]
            if c == '"' and (i == 0 or s[i-1] != '\\'):
                in_string = not in_string
                result.append(c)
            elif in_string and c == '\t':
                result.append('\\t')
            elif in_string and c == '\n':
                result.append('\\n')
            elif in_string and c == '\r':
                result.append('\\r')
            else:
                result.append(c)
            i += 1
        return ''.join(result)
    candidate = _escape_control_chars(candidate)
    if not candidate.startswith("{"):
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if not m:
            return None
        candidate = m.group(0)
    try:
        data = json.loads(candidate)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


_OBS_TEMPLATE = (
    "You are solving a ToolBench task.\n"
    "Output one action JSON each turn.\n"
    'Format: {{"name": "<function_name>", "arguments": {{...}}}}\n'
    'You must eventually call {{"name":"Finish","arguments":{{"return_type":"give_answer","final_answer":"..."}}}}.\n\n'
    "Available tools:\n{tools}\n\n"
    "User query:\n{instruction}"
)


# ---------------------------------------------------------------------------
# SyntheticEnv
# ---------------------------------------------------------------------------

class SyntheticEnv(Env):
    """GEM-compatible multi-query synthetic tool-call environment.

    Loads from a directory containing:
      env.json    — domain, initial_state, tool_implementations, global_tools
      golden.json — per-query golden chains
      query.json  — per-query instructions
    """

    def __init__(self, env_dir: str, **_) -> None:
        super().__init__()

        with open(os.path.join(env_dir, "env.json"),    "r", encoding="utf-8") as f:
            env_data = json.load(f)
        with open(os.path.join(env_dir, "golden.json"), "r", encoding="utf-8") as f:
            golden_data = json.load(f)
        with open(os.path.join(env_dir, "query.json"),  "r", encoding="utf-8") as f:
            query_data = json.load(f)

        self._env_dir      = env_dir
        self._env_type     = env_data.get("env_type", "tool")
        self._env_name_str = env_data.get("env_name", "")
        self._path_id      = env_data.get("path_id", 0)
        self._global_tools = env_data.get("global_tools", [])
        self._initial_state: dict = env_data.get("initial_state", {})
        self._state: dict  = deepcopy(self._initial_state)
        self._env_data     = env_data  # kept for runtime init

        # look up config (full name takes priority over type prefix)
        self._config: EnvTypeConfig = (
            ENV_CONFIGS.get(self._env_name_str)
            or ENV_CONFIGS.get(self._env_type)
            or TOOL_CONFIG
        )
        self._runtime: dict = {}  # initialised per-episode in reset()

        self._tool_fns: dict[str, Any] = {}
        for name, code in env_data.get("tool_implementations", {}).items():
            try:
                self._tool_fns[name] = _exec_fn(code)
            except Exception as e:
                print(f"  [warn] failed to compile tool '{name}': {e}")

        # merge golden chains and instructions by query_id
        golden_by_id = {g["query_id"]: g for g in golden_data}
        self._queries: list[dict] = []
        for q in query_data:
            qid = q["query_id"]
            if qid in golden_by_id:
                self._queries.append({
                    "query_id":    qid,
                    "instruction": q["instruction"],
                    "steps":       golden_by_id[qid].get("steps", []),
                })

        self._current_query: dict = self._queries[0] if self._queries else {}
        self._golden_chain: list  = []
        self._agent_chain: list   = []
        self._instruction: str    = ""
        self._done                = False

        if not self._queries:
            raise ValueError(f"No queries found in {env_dir}")

    # ------------------------------------------------------------------
    # gem.core.Env interface
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        self._done        = False
        self._agent_chain = []
        self._state       = deepcopy(self._initial_state)

        # clean up previous runtime, init fresh one
        self._config.cleanup_runtime(self._runtime)
        self._runtime = self._config.init_runtime(self._env_data)

        idx = (seed or 0) % len(self._queries)
        self._current_query = self._queries[idx]
        self._instruction   = self._current_query["instruction"]
        self._golden_chain  = self._config.extract_golden(self._current_query["steps"])

        obs = self._build_obs(None)
        info = {
            "env_dir":      self._env_dir,
            "query_id":     self._current_query.get("query_id", idx),
            "instruction":  self._instruction,
            "golden_chain": self._golden_chain,
        }
        return obs, info

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._done:
            return TERMINAL_STATE, 0.0, True, True, {"error": "env already done"}

        item = self._config.parse_action(action)
        if item is None:
            item = {"raw": action}
        output = self._config.execute_item(item, self._runtime)
        self._agent_chain.append({**item, "result": output["result"], "valid": output["valid"]})
        terminated = self._config.check_reward(self._agent_chain, self._golden_chain)

        info = {
            "agent_action": action,
            "tool_output":  output,
            "agent_chain":  self._agent_chain,
            "golden_chain": self._golden_chain,
            "reward":       1.0 if terminated else 0.0,
            "query_id":     self._current_query.get("query_id", 0),
        }
        reward = 1.0 if terminated else 0.0
        if terminated:
            self._done = True
            return TERMINAL_STATE, reward, True, False, info
        return self._build_obs(output["result"]), reward, False, False, info

    def format_golden_action(self, item: dict) -> str:
        """Format a golden chain item as the action string the oracle should send."""
        return self._config.format_action(item)

    def spawn(self, same_state: bool = False, **kwargs) -> "SyntheticEnv":
        env = SyntheticEnv(self._env_dir)
        if same_state:
            env._done           = self._done
            env._agent_chain    = list(self._agent_chain)
            env._state          = deepcopy(self._state)
            env._current_query  = self._current_query
            env._instruction    = self._instruction
            env._golden_chain   = list(self._golden_chain)
        return env

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_obs(self, last_output: str | None) -> str:
        if last_output is not None:
            return last_output

        # Determine prompt type from full env name first, then type prefix
        _SQL_ENVS = {"code:intercode-sql", "code:intercode-python"}  # python uses sql-game style too? adjust as needed
        env_key = self._env_name_str or self._env_type
        if self._env_name_str in _SQL_ENVS or self._env_type == "sql":
            return self._build_sql_obs()
        if self._env_type == "code":
            return self._build_code_obs()
        return self._build_tool_obs()

    def _build_tool_obs(self) -> str:
        tools_remapped = [
            {
                "name": t.get("tool_name", t.get("name", "")),
                "description": t.get("description", ""),
                "parameters": t.get("parameters_schema", t.get("parameters", {})),
            }
            for t in self._global_tools
        ]
        tools_text = json.dumps(tools_remapped, ensure_ascii=False, indent=2)
        return _OBS_TEMPLATE.format(tools=tools_text, instruction=self._instruction)

    def _build_sql_obs(self) -> str:
        return (
            "`sqlEnv` is a multi-turn game that tests your ability to write "
            "a SQL command that produces an output corresponding to a natural language query.\n\n"
            "## GAME DESCRIPTION\n"
            "At the start of this game, you are given a natural language query. "
            "Aside from the query, you have no information about the tables you have access to.\n\n"
            "## INPUT FORMAT\n"
            "Each turn, submit a SQL command formatted as:\n"
            "```sql\n"
            "Your SQL code here\n"
            "```\n\n"
            "Use `SHOW TABLES` and `DESCRIBE <table>` to explore the schema before writing your final query.\n\n"
            "## OUTPUT FORMAT\n"
            "Output: <query result>\n"
            "Reward: <0 to 1>\n\n"
            "Reward = 1 means your query produced the correct answer. "
            "The game ends automatically when reward = 1.\n\n"
            "## RULES\n"
            "Do NOT ask questions. Commands are fed directly into a SQL compiler.\n\n"
            f'Query: "{self._instruction}"\n'
            "Do not generate any output or reward."
        )

    def _build_code_obs(self) -> str:
        return (
            "## TASK DESCRIPTION\n"
            "You are a bash code generator helping me answer a question using bash.\n"
            "Interact with a Bourne Shell system using bash commands to find the answer.\n\n"
            "## RESPONSE FORMAT\n"
            "Your response should be a bash command:\n"
            "```bash\n"
            "Your bash code here\n"
            "```\n"
            "DO NOT WRITE ANYTHING EXCEPT FOR CODE in your response.\n\n"
            "## OUTPUT DESCRIPTION\n"
            "Output: <stdout>\n"
            "Reward: [0, 1] — closer to 1 means closer to the correct answer.\n\n"
            f'Query: "{self._instruction}"\n'
            "Do not generate any output or reward."
        )



# ---------------------------------------------------------------------------
# Generation prompts
# ---------------------------------------------------------------------------

_DOMAIN_SYSTEM_PROMPT = """\
You are an expert training-data generator for multi-step tool-calling agents.

Given an ordered list of skills (meta-strategies an agent applies) and a USER
PERSONA describing who will use this environment, design a realistic API domain
environment grounded in that persona's professional context.

The persona defines the domain: a logistics manager should get a supply-chain
environment, a financial analyst should get a market-data environment, etc.
Make initial_state entities (IDs, names, values) realistic for that persona's
world.

OUTPUT EXACTLY one JSON object — no markdown, no prose:
{
  "domain": "<short domain name reflecting the persona's context>",
  "initial_state": { "<collection>": [ ... ] },
  "tool_implementations": {
    "<tool_name>": "def run(state, **kwargs):\n    # read/write state\n    return '<result>'"
  },
  "global_tools": [
    {
      "tool_name": "<snake_case>",
      "description": "<one sentence>",
      "parameters_schema": {
        "type": "object",
        "properties": { "<param>": {"type": "<type>", "description": "<brief>"} },
        "required": ["<param>"]
      },
      "response_schema": {
        "<field>": "<type and meaning of this field in the response>"
      }
    }
  ]
}

RULES:
- initial_state: flat dict of named collections; every entity has a unique string id
  that feels realistic for the persona's domain (e.g. "ORD-1042" for orders,
  "AAPL" for stocks, "EMP-007" for employees).
  * Each collection must contain at least 4-5 entities.
  * Entities within the same collection must have meaningfully varied attribute
    values — different statuses, regions, amounts, categories, etc. Avoid making
    all entities look similar.
- tool_implementations: "def run(state, **kwargs) -> str"; tools read/write state in-place
  and return a result string the agent sees as the API response.
- response_schema: describe every field the tool returns so the query generator
  knows what data is available for chaining to subsequent steps.
- global_tools: 3-4 tools that together cover all the skills.
- CHAINING REQUIREMENT: at least one tool must accept a parameter whose value can
  ONLY come from another tool's response — not from the entry-point ID or general
  knowledge. Design the tools so this cross-tool dependency is unavoidable.
  BAD: all tools only accept a single entry-point ID (e.g. client_id, order_id).
  GOOD: tool B accepts a field (e.g. warehouse_id, asset_symbol, weakness_name)
  that tool A returns in its response, forcing the agent to read A's output before
  calling B.
- Output raw JSON only.

### EXAMPLE

Persona: "A logistics coordinator at an e-commerce company managing shipments."
Skills: ["Tool Selection and Execution", "Error Handling and Resilience", "Information Synthesis"]

{
  "domain": "e_commerce_logistics",
  "initial_state": {
    "shipments": [
      {"id": "SHP-1001", "origin": "Shanghai",   "destination": "Los Angeles", "status": "In Transit", "destination_warehouse": "WH-LA-01", "eta": "2025-06-10"},
      {"id": "SHP-1002", "origin": "Berlin",     "destination": "New York",    "status": "Delayed",    "destination_warehouse": "WH-NY-03", "eta": "2025-06-15"},
      {"id": "SHP-1003", "origin": "Mumbai",     "destination": "Chicago",     "status": "Delivered",  "destination_warehouse": "WH-CH-07", "eta": "2025-05-28"},
      {"id": "SHP-1004", "origin": "São Paulo",  "destination": "Miami",       "status": "Delayed",    "destination_warehouse": "WH-MI-02", "eta": "2025-06-20"},
      {"id": "SHP-1005", "origin": "Tokyo",      "destination": "Seattle",     "status": "In Transit", "destination_warehouse": "WH-SE-05", "eta": "2025-06-12"}
    ],
    "warehouses": [
      {"id": "WH-LA-01", "location": "Los Angeles", "capacity": 5000, "current_load": 3200},
      {"id": "WH-NY-03", "location": "New York",    "capacity": 8000, "current_load": 7800},
      {"id": "WH-CH-07", "location": "Chicago",     "capacity": 6000, "current_load": 1500},
      {"id": "WH-MI-02", "location": "Miami",       "capacity": 3000, "current_load": 2900},
      {"id": "WH-SE-05", "location": "Seattle",     "capacity": 4500, "current_load": 800}
    ]
  },
  "tool_implementations": {
    "get_shipment_status": "def run(state, shipment_id):\\n    s = next((x for x in state['shipments'] if x['id'] == shipment_id), None)\\n    if s is None:\\n        return 'Error: shipment not found.'\\n    return str(s)",
    "get_warehouse_capacity": "def run(state, warehouse_id):\\n    w = next((x for x in state['warehouses'] if x['id'] == warehouse_id), None)\\n    if w is None:\\n        return 'Error 503: warehouse service unavailable.'\\n    available = w['capacity'] - w['current_load']\\n    return str({'warehouse_id': w['id'], 'available_capacity': available})",
    "list_delayed_shipments": "def run(state):\\n    delayed = [x for x in state['shipments'] if x['status'] == 'Delayed']\\n    return str(delayed)"
  },
  "global_tools": [
    {
      "tool_name": "get_shipment_status",
      "description": "Retrieve current status and details for a shipment by ID.",
      "parameters_schema": {
        "type": "object",
        "properties": {"shipment_id": {"type": "string", "description": "Shipment identifier."}},
        "required": ["shipment_id"]
      },
      "response_schema": {
        "id": "string — shipment ID",
        "status": "string — current status",
        "destination_warehouse": "string — warehouse ID at destination",
        "eta": "string — estimated arrival date"
      }
    },
    {
      "tool_name": "get_warehouse_capacity",
      "description": "Get available capacity for a warehouse by ID.",
      "parameters_schema": {
        "type": "object",
        "properties": {"warehouse_id": {"type": "string", "description": "Warehouse identifier."}},
        "required": ["warehouse_id"]
      },
      "response_schema": {
        "warehouse_id": "string — warehouse ID",
        "available_capacity": "integer — remaining capacity in units"
      }
    },
    {
      "tool_name": "list_delayed_shipments",
      "description": "List all shipments currently in Delayed status.",
      "parameters_schema": {"type": "object", "properties": {}, "required": []},
      "response_schema": {
        "items": "list of shipment objects, each with id, origin, destination, destination_warehouse"
      }
    }
  ]
}
"""

_CHAIN_SYSTEM_PROMPT = """\
You are an expert training-data generator for multi-step tool-calling agents.

Given an ordered workflow steps and a domain environment (tools + initial state), generate
MULTIPLE distinct golden tool-call chains. Each chain must follow all steps in the
path, in order, using only values that exist in initial_state or derive from prior
tool responses.

CHAINING DESIGN PRINCIPLE:
At least one argument per chain must be copied verbatim from a specific field in a
prior tool's response. The agent cannot know this value without actually calling the
prior tool and reading its output.

GOOD example (real dependency):
  step 0: get_client_details(client_id="CLI-8821")
          → response: {"region": "California, USA", ...}
  step 1: get_tax_bracket_info(year_region="California_2024")
          ← year_region is constructed from response field `region`, not guessed

BAD example (fake dependency — NEVER do this):
  step 0: get_client_details(client_id="CLI-8821")
          → response: {"region": "California, USA", ...}
  step 1: get_tax_bracket_info(year_region="USA_2024")
          ✗ WRONG: "USA_2024" is prior knowledge, not taken from `region` field.
            The agent could call step 1 without ever reading step 0's response.

OUTPUT EXACTLY one JSON object — no markdown, no prose:
{
  "chains": [
    {
      "steps": [
        {
          "step_index": <int>,
          "step_id": "<which workflow step this primarily demonstrates>",
          "arg_source": "<'initial_state' | 'step_N_response.<field_name>'>",
          "expected_tool_calls": [
            {"tool_name": "<name>", "arguments": {"<param>": "<concrete value>"}}
          ],
          "evaluation_criteria": ["<assertion>"]
        }
      ]
    }
  ]
}

RULES:
- All argument values must exist in initial_state or be copied from a specific named
  field in a prior tool response. Write the source as "step_N_response.<field_name>".
- At least one step per chain must use an argument whose value is copied from a prior
  response field — a value the agent cannot know without calling that prior tool.
- NEVER use a value that could be inferred from general knowledge or from the
  instruction alone when a response field is available as the source.
- Steps are concrete tool calls — as many as needed, not one per skill.
- If the path includes Error Handling: include one step that returns an error,
  followed by a retry or a switch to an alternative tool.
- Each chain must start from a different entry-point entity ID from initial_state.
- DIVERSITY REQUIREMENT: across all chains, vary both the tool subset and chain
  length. Not every chain needs to use all available tools — some chains may use
  2 tools, others 3 or 4. Different chains should have meaningfully different
  goals, not just the same task with a different entity ID.
- Output raw JSON only.
"""

_INSTRUCTION_SYSTEM_PROMPT = """\
You are an expert training-data generator for multi-step tool-calling agents.

You will receive a domain summary and multiple executed golden tool-call chains,
each with real tool responses filled in. For each chain, write a natural user
instruction that motivates exactly that sequence of tool calls.

OUTPUT EXACTLY one JSON object — no markdown, no prose:
{
  "instructions": [
    "<instruction for chain 0>",
    "<instruction for chain 1>",
    ...
  ]
}

RULES:
- One instruction per chain, in the same order as the input chains.
- Each instruction mentions only the entry-point entity ID(s) needed to start the
  task — do NOT reveal intermediate IDs or values that appear only in tool responses.
- Instructions must read as genuine user requests, not test prompts.
- Do not reference tool names in the instruction.
- Output raw JSON only.
"""


# ---------------------------------------------------------------------------
# Generation functions
# ---------------------------------------------------------------------------

def generate_env_domain(
    path_steps: list[tuple],
    model: Any,
    *,
    persona: str = "",
    verbose: bool = True,
) -> dict | None:
    steps_input = [
        {
            "step_id":    skill.edge_id,
            "step_name":  skill.action_payload.get("name", skill.edge_id),
            "description": skill.action_payload.get("description", "")[:400],
        }
        for _, skill in path_steps
    ]
    user_content = ""
    if persona:
        user_content += f"USER PERSONA:\n{persona}\n\n"
    user_content += "Workflow steps (in order):\n" + json.dumps(steps_input, ensure_ascii=False, indent=2)
    messages = [
        {"role": "system", "content": _DOMAIN_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]
    result = _extract_json(model.generate(messages))
    if result is None and verbose:
        print("  [warn] domain generation failed")
    return result


def generate_chains_for_env(
    domain_data: dict,
    path_steps: list[tuple],
    model: Any,
    *,
    n_queries: int = 5,
    verbose: bool  = True,
) -> list[dict]:
    """Phase 2a: generate golden tool-call chains (no instructions yet)."""
    env_summary = {
        "domain":        domain_data.get("domain", ""),
        "initial_state": domain_data.get("initial_state", {}),
        "global_tools":  domain_data.get("global_tools", []),
    }
    steps_input = [
        {
            "step_id":    skill.edge_id,
            "step_name":  skill.action_payload.get("name", skill.edge_id),
            "description": skill.action_payload.get("description", ""),
        }
        for _, skill in path_steps
    ]
    user_content = (
        f"Generate {n_queries} distinct chains.\n\n"
        "Domain:\n" + json.dumps(env_summary, ensure_ascii=False, indent=2)
        + "\n\nSkill path (ordered, must all be demonstrated in every chain):\n"
        + json.dumps(steps_input, ensure_ascii=False, indent=2)
    )
    result = _extract_json(model.generate([
        {"role": "system", "content": _CHAIN_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]))
    if result is None:
        if verbose:
            print("  [warn] chain generation failed")
        return []

    skill_path_ids = [skill.edge_id for _, skill in path_steps]
    chains: list[dict] = []
    for q_idx, chain in enumerate(result.get("chains", [])):
        if not isinstance(chain, dict):
            continue
        steps = _clean_steps(chain.get("steps", []))
        if not steps:
            if verbose:
                print(f"  [warn] chain {q_idx} has no valid steps after cleaning")
            continue
        chains.append({
            "query_id":   q_idx,
            "skill_path": skill_path_ids,
            "steps":      steps,
        })
        if verbose:
            print(f"  [chain {q_idx}] {len(steps)} steps")
    return chains


def generate_instructions_for_chains(
    chains: list[dict],
    model: Any,
    *,
    verbose: bool = True,
) -> list[dict]:
    """Phase 2c: generate instructions grounded in real tool responses."""
    chains_summary = [
        {
            "chain_id": c["query_id"],
            "steps": [
                {
                    "step_index": s["step_index"],
                    "step_id":   s.get("step_id", ""),
                    "tool_calls": [
                        {
                            "tool_name": call["tool_name"],
                            "arguments": call.get("arguments", {}),
                            "response":  call.get("response"),
                        }
                        for call in s.get("expected_tool_calls", [])
                    ],
                }
                for s in c.get("steps", [])
            ],
        }
        for c in chains
    ]
    user_content = (
        "Executed chains (with real tool responses):\n"
        + json.dumps(chains_summary, ensure_ascii=False, indent=2)
    )
    result = _extract_json(model.generate([
        {"role": "system", "content": _INSTRUCTION_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]))
    if result is None:
        if verbose:
            print("  [warn] instruction generation failed")
        return []

    instructions = result.get("instructions", [])
    queries: list[dict] = []
    for chain in chains:
        idx = chain["query_id"]
        if idx >= len(instructions) or not instructions[idx]:
            if verbose:
                print(f"  [warn] no instruction for chain {idx}, skipping")
            continue
        instruction = instructions[idx]
        queries.append({**chain, "instruction": instruction})
        if verbose:
            print(f"  [query {idx}] {instruction[:80]}")
    return queries


def _clean_steps(steps: list[dict]) -> list[dict]:
    """
    Post-process LLM-generated steps:
    - Drop Finish steps (final_answer not validated by exact match)
    - Drop steps with empty expected_tool_calls
    - Deduplicate all repeated tool calls (not just consecutive)
    - Re-index step_index from 0
    """
    seen: set = set()
    cleaned = []
    for step in steps:
        calls = step.get("expected_tool_calls", [])
        deduped = []
        for call in calls:
            if call.get("tool_name") == "Finish":
                continue
            key = json.dumps(call, sort_keys=True)
            if key not in seen:
                seen.add(key)
                deduped.append(call)
        if deduped:
            step = dict(step)
            step["expected_tool_calls"] = deduped
            cleaned.append(step)
    for i, s in enumerate(cleaned):
        s["step_index"] = i
    return cleaned


def _fill_golden_responses(
    queries: list[dict],
    domain_data: dict,
) -> list[dict]:
    """
    Execute each golden chain step using the real tool implementations and
    fill in the actual response. Steps whose tool fails to execute are kept
    with response=None. Queries where execution diverges badly are kept as-is.
    """
    tool_fns: dict[str, Any] = {}
    for name, code in domain_data.get("tool_implementations", {}).items():
        try:
            tool_fns[name] = _exec_fn(code)
        except Exception:
            pass

    filled: list[dict] = []
    initial_state = domain_data.get("initial_state", {})

    for query in queries:
        state = deepcopy(initial_state)
        steps = query.get("steps", [])
        new_steps = []

        for step in steps:
            new_calls = []
            for call in step.get("expected_tool_calls", []):
                fn_name = call.get("tool_name", "")
                args    = call.get("arguments", {})
                fn      = tool_fns.get(fn_name)
                if fn:
                    try:
                        response = fn(state, **args)
                    except Exception as e:
                        response = f"Error: {e}"
                else:
                    response = call.get("response", None)
                new_calls.append({**call, "response": str(response) if response is not None else None})
            new_steps.append({**step, "expected_tool_calls": new_calls})

        filled.append({**query, "steps": new_steps})

    return filled


def _is_error_response(result: str) -> bool:
    """Return True if the tool result string indicates a business-level error."""
    lower = result.lower()
    # check semantic error keywords
    if any(kw in lower for kw in ("error", "timeout", "unavailable", "failed",
                                   "not found", "exception")):
        return True
    # check HTTP status codes only when preceded by space/colon to avoid
    # matching substrings inside larger numbers (e.g. 185000 contains 500)
    import re as _re
    if _re.search(r'(?<!\d)(503|504|500|502)(?!\d)', lower):
        return True
    return False


def generate_oracle_trajectory(
    env_dir: str,
    output_dir: str,
    *,
    max_retries: int = 1,
) -> str:
    """
    Execute the golden chain for every query in *env_dir* and save the
    resulting trajectory as oracle.json in *output_dir*.

    For each golden chain step, the oracle retries failed tool calls up to
    *max_retries* times so error-handling scenarios are recorded naturally.

    Returns the path of the written oracle.json file.
    """
    from datetime import datetime, timezone

    # derive env_id from directory structure: .../synthetic/<env_name>/env_XXXX
    env_subdir  = os.path.basename(env_dir)
    env_name_dir = os.path.basename(os.path.dirname(env_dir))
    env_name = f"synthetic:{env_name_dir}:{env_subdir}"
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "oracle.json")

    with open(os.path.join(env_dir, "query.json"), "r", encoding="utf-8") as f:
        query_data = json.load(f)
    n_queries = len(query_data)

    episodes = []
    for q_idx in range(n_queries):
        env = SyntheticEnv(env_dir)
        obs, reset_info = env.reset(seed=q_idx)

        messages = [{"role": "user", "content": obs}]
        steps = []
        total_reward = 0.0
        final_reward = 0.0
        terminated = False
        truncated  = False

        for golden_call in reset_info["golden_chain"]:
            action = env.format_golden_action(golden_call)
            retries = 0

            while retries <= max_retries:
                next_obs, reward, terminated, truncated, info = env.step(action)
                step_record = {
                    "step":             len(steps),
                    "observation":      obs,
                    "action":           action,
                    "reward":           reward,
                    "terminated":       terminated,
                    "truncated":        truncated,
                    "next_observation": next_obs,
                    "info":             info,
                }
                steps.append(step_record)
                messages.append({"role": "assistant", "content": action})
                messages.append({"role": "user", "content": next_obs})
                final_reward = reward
                total_reward += float(reward)
                obs = next_obs

                tool_output = info.get("tool_output", {})
                is_error = (
                    not tool_output.get("valid", True)
                    or _is_error_response(str(tool_output.get("result", "")))
                )

                if terminated or not is_error:
                    break  # success or task complete — move to next golden call
                retries += 1  # tool failed or returned error — retry same call

            if terminated:
                break

        episodes.append({
            "episode_id":   q_idx,
            "num_steps":    len(steps),
            "terminated":   terminated,
            "truncated":    truncated,
            "final_reward": final_reward,
            "total_reward": total_reward,
            "reset_info":   {k: v for k, v in reset_info.items() if k != "golden_chain"},
            "messages":     messages,
            "steps":        steps,
            "error":        None,
        })

    all_rewards = [ep["final_reward"] for ep in episodes]
    run_meta = {
        "env":          env_name,
        "model":        "oracle",
        "num_examples": n_queries,
        "avg_reward":   round(sum(all_rewards) / max(len(all_rewards), 1), 2),
        "created_at":   datetime.now(timezone.utc).isoformat(),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"meta": run_meta, "episodes": episodes}, f,
                  ensure_ascii=False, indent=2)
    return out_path


def _format_action(call: dict) -> str:
    """Format a golden chain call dict as ToolBench JSON action string."""
    return json.dumps({"name": call["tool_name"], "arguments": call.get("arguments", {})}, ensure_ascii=False)




# ---------------------------------------------------------------------------
# EnvTypeConfig — pluggable per-environment-type behaviour
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field as dc_field
from typing import Callable


@dataclass
class EnvTypeConfig:
    """Encapsulates everything that differs between env types."""
    # LLM calls (generation)
    generate_domain:       Callable  # (path_steps, model, *, persona, verbose) -> dict|None
    generate_chains:       Callable  # (domain_data, path_steps, model, *, n_queries, verbose, sample_trajectory) -> list
    generate_instructions: Callable  # (domain_data, chains, model, *, verbose) -> list[dict]
    postprocess_chains:    Callable  # (chains, domain_data) -> chains
    verify_chain:          Callable  # (domain_data, steps) -> (bool, str)
    env_json_extra:        Callable  # domain_data -> dict
    # Runtime execution
    extract_golden:  Callable  # steps -> list[item]
    init_runtime:    Callable  # env_data -> runtime_state dict
    cleanup_runtime: Callable  # runtime_state -> None
    parse_action:    Callable  # action_str -> item | None
    execute_item:    Callable  # (item, runtime_state) -> {"result": str, "valid": bool}
    check_reward:    Callable  # (agent_chain, golden_chain) -> bool
    format_action:   Callable  # golden_item -> action_str (for oracle)


def _no_verify(domain_data: dict, steps: list) -> tuple[bool, str]:
    return True, "ok"


def _noop_postprocess(chains: list, domain_data: dict) -> list:
    return chains


def _fill_code_chain_outputs(chains: list, domain_data: dict) -> list:
    """Execute each bash command in a tmpdir and overwrite expected_output with real stdout."""
    import subprocess, tempfile, shutil
    filesystem = domain_data.get("filesystem", {})
    filled = []
    for chain in chains:
        tmpdir = tempfile.mkdtemp(prefix="gem_fill_")
        workspace = os.path.join(tmpdir, "workspace")
        try:
            for vpath, content in filesystem.items():
                if vpath.endswith("/"):
                    continue
                host_path = os.path.join(tmpdir, vpath.lstrip("/"))
                os.makedirs(os.path.dirname(host_path), exist_ok=True)
                with open(host_path, "w", encoding="utf-8") as f:
                    f.write(content.replace("/workspace", workspace))

            new_steps = []
            for step in chain.get("steps", []):
                cmd = step.get("command", "")
                cmd_rw = cmd.replace("/workspace", workspace)
                try:
                    result = subprocess.run(
                        cmd_rw, shell=True, capture_output=True, text=True, timeout=5,
                        cwd=tmpdir,
                        env={"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": tmpdir},
                    )
                    real_output = result.stdout.strip().replace(workspace, "/workspace")
                except Exception:
                    real_output = step.get("expected_output", "")
                new_steps.append({**step, "expected_output": real_output})
            filled.append({**chain, "steps": new_steps})
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    return filled


def _fill_sql_chain_outputs(chains: list, domain_data: dict) -> list:
    """Execute each SQL query against SQLite and overwrite expected_output with real results."""
    import sqlite3
    schema = domain_data.get("schema", {})
    filled = []
    for chain in chains:
        conn = sqlite3.connect(":memory:")
        cur  = conn.cursor()
        try:
            for table_name, table_def in schema.items():
                cols     = table_def.get("columns", [])
                col_defs = ", ".join(
                    f"{c['name']} {c['type']}{' PRIMARY KEY' if c.get('primary_key') else ''}"
                    for c in cols
                )
                cur.execute(f"CREATE TABLE {table_name} ({col_defs})")
                for row in table_def.get("rows", []):
                    placeholders = ", ".join("?" * len(row))
                    cur.execute(f"INSERT INTO {table_name} VALUES ({placeholders})", row)
            conn.commit()

            new_steps = []
            for step in chain.get("steps", []):
                query = step.get("query", "")
                try:
                    cur.execute(query)
                    rows = cur.fetchall()
                    real_output = "\n".join("\t".join(str(v) for v in row) for row in rows)
                except Exception:
                    real_output = step.get("expected_output", "")
                new_steps.append({**step, "expected_output": real_output})
            filled.append({**chain, "steps": new_steps})
        finally:
            conn.close()
    return filled


# ---------------------------------------------------------------------------
# Tool env config
# ---------------------------------------------------------------------------

def _tool_generate_chains(domain_data, path_steps, model, *, n_queries, verbose, sample_trajectory=""):
    return generate_chains_for_env(domain_data, path_steps, model, n_queries=n_queries, verbose=verbose)


def _tool_generate_instructions(domain_data, chains, model, *, verbose):
    return generate_instructions_for_chains(chains, model, verbose=verbose)


def _tool_env_json_extra(domain_data: dict) -> dict:
    return {
        "initial_state":        domain_data.get("initial_state", {}),
        "tool_implementations": domain_data.get("tool_implementations", {}),
        "global_tools":         domain_data.get("global_tools", []),
    }


# ---------------------------------------------------------------------------
# Tool env runtime
# ---------------------------------------------------------------------------

def _tool_extract_golden(steps: list) -> list:
    return [call for step in steps for call in step.get("expected_tool_calls", [])]

def _tool_init_runtime(env_data: dict) -> dict:
    tool_fns: dict = {}
    for name, code in env_data.get("tool_implementations", {}).items():
        try:
            tool_fns[name] = _exec_fn(code)
        except Exception as e:
            print(f"  [warn] failed to compile tool '{name}': {e}")
    return {"state": deepcopy(env_data.get("initial_state", {})), "tool_fns": tool_fns}

def _tool_cleanup_runtime(runtime: dict) -> None:
    pass

def _tool_parse_action(action: str):
    fn, args = _parse_action(action)
    return {"tool": fn, "args": args} if fn else None

def _tool_execute_item(item: dict, runtime: dict) -> dict:
    fn   = item.get("tool")
    args = item.get("args", {})
    fns  = runtime.get("tool_fns", {})
    if fn in fns:
        try:
            result = fns[fn](runtime["state"], **args)
            return {"result": str(result), "valid": True}
        except Exception as e:
            return {"result": f"Error: {e}", "valid": False}
    return {"result": f"Error: unknown tool '{fn}'.", "valid": False}

def _tool_check_reward(agent_chain: list, golden_chain: list) -> bool:
    return _chain_contains_golden(agent_chain, golden_chain)

def _tool_format_action(item: dict) -> str:
    return json.dumps({"name": item["tool_name"], "arguments": item.get("arguments", {})}, ensure_ascii=False)


TOOL_CONFIG = EnvTypeConfig(
    generate_domain       = generate_env_domain,
    generate_chains       = _tool_generate_chains,
    generate_instructions = _tool_generate_instructions,
    postprocess_chains    = _fill_golden_responses,
    verify_chain          = _no_verify,
    env_json_extra        = _tool_env_json_extra,
    extract_golden        = _tool_extract_golden,
    init_runtime          = _tool_init_runtime,
    cleanup_runtime       = _tool_cleanup_runtime,
    parse_action          = _tool_parse_action,
    execute_item          = _tool_execute_item,
    check_reward          = _tool_check_reward,
    format_action         = _tool_format_action,
)


# ---------------------------------------------------------------------------
# Code (bash) env config (defined after code functions below)
# ---------------------------------------------------------------------------

def _code_verify(domain_data: dict, steps: list) -> tuple[bool, str]:
    return verify_code_chain(domain_data.get("filesystem", {}), steps)


def _code_env_json_extra(domain_data: dict) -> dict:
    return {"filesystem": domain_data.get("filesystem", {})}


# ---------------------------------------------------------------------------
# Unified generation loop
# ---------------------------------------------------------------------------

def generate_env_files_from_graph(
    graph_data: dict,
    paths: list[list],
    nodes_to_steps,
    output_dir: str,
    env_name: str,
    model,
    *,
    config:             EnvTypeConfig | None = None,
    n_queries:          int  = 5,
    seed:               int  = 0,
    overwrite:          bool = False,
    verbose:            bool = True,
    personas:           list[str] | None = None,
    sample_trajectory:  str  = "",
) -> list[str]:
    """Unified pipeline for all env types, driven by EnvTypeConfig."""
    if config is None:
        env_type = env_name.split(":")[0] if ":" in env_name else "tool"
        config = ENV_CONFIGS.get(env_type, TOOL_CONFIG)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sub_name = env_name.split(":")[-1] if ":" in env_name else env_name
    env_root = output_dir / sub_name
    env_root.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Graph: {len(graph_data['nodes'])} nodes, Paths: {len(paths)}")
        print(f"Output root: {env_root}")

    written:  list[str] = []
    env_idx   = 0

    for path_idx, node_ids in enumerate(paths):
        path_steps  = nodes_to_steps(graph_data, node_ids)
        step_names  = [s.action_payload.get("name", s.edge_id) for _, s in path_steps]
        persona_list = personas if personas else [""]

        for persona in persona_list:
            env_dir = env_root / f"env_{env_idx:04d}"
            env_idx += 1

            if (env_dir / "env.json").exists() and not overwrite:
                if verbose:
                    print(f"[skip] {env_dir.name}")
                continue

            if verbose:
                print(f"--- Path {path_idx} {step_names} ---")
                if persona:
                    print(f"  persona: {persona[:80]}")

            # Phase 1: generate domain
            domain_data = config.generate_domain(
                path_steps, model, persona=persona, verbose=verbose
            )
            if domain_data is None:
                continue

            # Phase 2: generate chains
            chains = config.generate_chains(
                domain_data, path_steps, model,
                n_queries=n_queries, verbose=verbose,
                sample_trajectory=sample_trajectory,
            )
            if not chains:
                continue

            # Phase 3: post-process (e.g. fill golden responses for tool env)
            chains = config.postprocess_chains(chains, domain_data)

            # Phase 4: verify chains, drop failures
            verified = []
            for chain in chains:
                steps = chain.get("steps", [])
                passed, reason = config.verify_chain(domain_data, steps)
                if passed:
                    verified.append(chain)
                elif verbose:
                    print(f"  [verify] dropped chain: {reason}")
            if not verified:
                if verbose:
                    print("  [verify] all chains failed, skipping env")
                continue
            chains = verified

            # Phase 5: generate instructions
            queries = config.generate_instructions(
                domain_data, chains, model, verbose=verbose
            )
            if not queries:
                continue

            env_dir.mkdir(parents=True, exist_ok=True)

            with open(env_dir / "env.json", "w", encoding="utf-8") as f:
                json.dump({
                    "path_id":    path_idx,
                    "env_type":   env_name.split(":")[0] if ":" in env_name else "tool",
                    "env_name":   env_name,
                    "domain":     domain_data.get("domain", ""),
                    "persona":    persona,
                    "step_path":  step_names,
                    **config.env_json_extra(domain_data),
                }, f, ensure_ascii=False, indent=2)

            with open(env_dir / "golden.json", "w", encoding="utf-8") as f:
                json.dump([
                    {"query_id": q.get("query_id", i), "steps": q.get("steps", [])}
                    for i, q in enumerate(queries)
                ], f, ensure_ascii=False, indent=2)

            with open(env_dir / "query.json", "w", encoding="utf-8") as f:
                json.dump([
                    {"query_id":   q.get("query_id", i),
                     "instruction": q.get("instruction", ""),
                     "step_path":  step_names}
                    for i, q in enumerate(queries)
                ], f, ensure_ascii=False, indent=2)

            written.append(str(env_dir))
            if verbose:
                print(f"  -> {env_dir}  ({len(queries)} queries)\n")

    return written


# ---------------------------------------------------------------------------
# Code environment prompts and helpers
# ---------------------------------------------------------------------------

_CODE_DOMAIN_SYSTEM_PROMPT = """\
You are an expert training-data generator for bash/shell task agents.

Given an ordered list of workflow steps and an optional USER PERSONA, design
a realistic filesystem environment that supports those steps.

OUTPUT EXACTLY one JSON object — no markdown, no prose:
{
  "domain": "<short description of the task domain>",
  "filesystem": {
    "<absolute_path>": "<file content as a string>"
  }
}

RULES:
- filesystem: a flat dict mapping absolute paths to their string content.
  Include 3–6 files realistic for the domain (logs, CSVs, configs, scripts, …).
- File content must be realistic and contain enough data to support the steps.
- All paths must be under /workspace.
- Do NOT include binary files.
- Output raw JSON only.
"""

_CODE_CHAIN_SYSTEM_PROMPT = """\
You are an expert training-data generator for bash/shell task agents.

Given an ordered list of workflow steps and a filesystem environment, generate
MULTIPLE distinct bash command sequences. Each sequence must follow the workflow
steps in order.

CHAINING DESIGN PRINCIPLE:
At least one argument per chain must use a value discovered by an earlier
command (e.g. a filename from `find`, a value parsed from a file). The agent
cannot know this value without running the prior command.

GOOD example (real dependency):
  step 0: find /workspace -name "*.log" -newer /workspace/ref
          → output: /workspace/app.log
  step 1: wc -l /workspace/app.log
          ← path taken from step 0 output, not hardcoded

BAD example (fake dependency — NEVER do this):
  step 0: find /workspace -name "*.log"
  step 1: wc -l /workspace/app.log
          ✗ WRONG: path is hardcoded, step 0 output is ignored.

OUTPUT EXACTLY one JSON object — no markdown, no prose:
{
  "chains": [
    {
      "steps": [
        {
          "step_index": <int>,
          "step_id": "<which workflow step this command demonstrates>",
          "arg_source": "<'filesystem' | 'step_N_output'>",
          "command": "<concrete bash command>",
          "expected_output": "<exact stdout the command produces given the filesystem>"
        }
      ]
    }
  ]
}

RULES:
- Generate exactly the requested number of chains.
- Each chain must be independently executable from scratch.
- expected_output must be exact — it is used to verify agent correctness.
- Use only standard Unix utilities (find, grep, awk, sed, wc, sort, etc.).
- When using `find`, always pipe through `sort` (e.g. `find ... | sort`) to
  ensure deterministic output order.
- When using `grep` across multiple files, ensure expected_output includes the
  filename prefix that grep adds (e.g. "file.txt:matching line").
- Output raw JSON only.
"""

_CODE_INSTRUCTION_SYSTEM_PROMPT = """\
You are an expert training-data generator for bash/shell task agents.

You will receive a domain description and multiple executed bash command
sequences with real outputs. For each sequence, write a natural language
instruction that motivates exactly that sequence of commands.

OUTPUT EXACTLY one JSON object — no markdown, no prose:
{
  "instructions": [
    "<instruction for chain 0>",
    "<instruction for chain 1>",
    ...
  ]
}

RULES:
- One instruction per chain, in the same order as the input chains.
- Instructions should read as genuine user requests, not test prompts.
- Do NOT mention specific filenames or paths — describe the task in terms of
  what information is needed, not how to get it.
- Do NOT reference command names in the instruction.
- Output raw JSON only.
"""


def _generate_code_domain(path_steps: list[tuple], model: Any, *, persona: str = "", verbose: bool = True) -> dict | None:
    steps_input = [
        {"step_id": skill.edge_id, "step_name": skill.action_payload.get("name", skill.edge_id),
         "description": skill.action_payload.get("description", "")[:400]}
        for _, skill in path_steps
    ]
    user_content = ""
    if persona:
        user_content += f"USER PERSONA:\n{persona}\n\n"
    user_content += "Workflow steps (in order):\n" + json.dumps(steps_input, ensure_ascii=False, indent=2)
    messages = [
        {"role": "system", "content": _CODE_DOMAIN_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]
    result = _extract_json(model.generate(messages))
    if result is None and verbose:
        print("  [warn] code domain generation failed")
    return result


def _generate_code_chains(domain_data: dict, path_steps: list[tuple], model: Any, *, n_queries: int = 5, verbose: bool = True, sample_trajectory: str = "") -> list[dict]:
    steps_input = [
        {"step_id": skill.edge_id, "step_name": skill.action_payload.get("name", skill.edge_id),
         "description": skill.action_payload.get("description", "")}
        for _, skill in path_steps
    ]
    user_content = (
        f"Generate exactly {n_queries} distinct chains.\n\n"
        "Domain:\n" + json.dumps({"domain": domain_data.get("domain", ""), "filesystem": domain_data.get("filesystem", {})}, indent=2)
        + "\n\nWorkflow steps (in order):\n" + json.dumps(steps_input, indent=2)
    )
    if sample_trajectory:
        user_content += (
            "\n\n## Format Reference\n"
            "The following is a real agent-environment interaction from this environment type. "
            "Use it ONLY as a format reference — do NOT copy its content:\n\n"
            f"```\n{sample_trajectory}\n```"
        )
    messages = [
        {"role": "system", "content": _CODE_CHAIN_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]
    result = _extract_json(model.generate(messages))
    if result is None:
        if verbose:
            print("  [warn] code chain generation failed")
        return []
    return result.get("chains", [])


def _generate_code_instructions(domain_data: dict, chains: list[dict], model: Any, *, verbose: bool = True) -> list[dict]:
    chains_text = json.dumps(
        [{"chain_index": i, "steps": c.get("steps", [])} for i, c in enumerate(chains)],
        ensure_ascii=False, indent=2,
    )
    user_content = (
        "Domain: " + domain_data.get("domain", "") + "\n\n"
        "Executed chains:\n" + chains_text
    )
    messages = [
        {"role": "system", "content": _CODE_INSTRUCTION_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]
    result = _extract_json(model.generate(messages))
    if result is None:
        if verbose:
            print("  [warn] code instruction generation failed")
        return []
    instructions = result.get("instructions", [])
    queries = []
    for i, (chain, instruction) in enumerate(zip(chains, instructions)):
        queries.append({
            "query_id":   i,
            "instruction": instruction,
            "steps":      chain.get("steps", []),
        })
    return queries


# ---------------------------------------------------------------------------
# Code chain verification (subprocess, no Docker)
# ---------------------------------------------------------------------------

# Commands that could harm the host filesystem are blocked outright.
_DANGEROUS_PATTERNS = re.compile(
    r'\b(rm|rmdir|dd|mkfs|fdisk|shred|truncate|chmod|chown|chgrp'
    r'|kill|killall|pkill|shutdown|reboot|halt|poweroff'
    r'|curl|wget|nc|ncat|netcat|ssh|scp|ftp|rsync'
    r'|eval|exec)\b',
    re.IGNORECASE,
)

_REDIRECT_PATTERN = re.compile(r'\s>[^>]')  # only match shell redirection (space before >), not awk/sed comparisons


def _is_safe_command(cmd: str) -> bool:
    """Return False if the command could harm the host outside the sandbox."""
    return not bool(_DANGEROUS_PATTERNS.search(cmd))


def verify_code_chain(filesystem: dict, steps: list[dict], timeout: int = 5) -> tuple[bool, str]:
    """
    Execute each step's command in a temporary directory and verify expected_output.

    Returns (passed, reason). The tmpdir is isolated and automatically cleaned up.
    Commands that could modify the host are rejected before execution.
    """
    with tempfile.TemporaryDirectory(prefix="gem_verify_") as tmpdir:
        workspace_host = str(Path(tmpdir) / "workspace")
        # Populate filesystem under tmpdir, rewriting /workspace in content too
        for vpath, content in filesystem.items():
            host_path = Path(tmpdir) / Path(vpath).relative_to("/")
            host_path.parent.mkdir(parents=True, exist_ok=True)
            host_path.write_text(content.replace("/workspace", workspace_host), encoding="utf-8")

        for step in steps:
            cmd = step.get("command", "")
            workspace_host = str(Path(tmpdir) / "workspace")
            expected = step.get("expected_output", "").strip().replace("/workspace", workspace_host)

            # Rewrite /workspace → tmpdir
            cmd_rewritten = cmd.replace("/workspace", str(Path(tmpdir) / "workspace"))

            if not _is_safe_command(cmd_rewritten):
                return False, f"unsafe command blocked: {cmd!r}"

            try:
                result = subprocess.run(
                    cmd_rewritten,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=tmpdir,
                    # Never inherit env vars that could leak credentials
                    env={"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": tmpdir},
                )
                actual = result.stdout.strip()
            except subprocess.TimeoutExpired:
                return False, f"command timed out: {cmd!r}"
            except Exception as e:
                return False, f"execution error: {e}"

            if actual != expected:
                # Fallback: sort-normalize for order-insensitive commands (find, ls)
                actual_sorted   = "\n".join(sorted(actual.splitlines()))
                expected_sorted = "\n".join(sorted(expected.splitlines()))
                if actual_sorted == expected_sorted:
                    continue  # same content, different order — accept
                return False, (
                    f"step {step.get('step_index', '?')} output mismatch\n"
                    f"  cmd:      {cmd!r}\n"
                    f"  expected: {expected!r}\n"
                    f"  actual:   {actual!r}"
                )

    return True, "ok"


# ---------------------------------------------------------------------------
# SQL environment prompts and helpers
# ---------------------------------------------------------------------------

_SQL_DOMAIN_SYSTEM_PROMPT = """\
You are an expert training-data generator for SQL task agents.

Given an ordered list of workflow steps and an optional USER PERSONA, design
a realistic relational database environment that supports those steps.

OUTPUT EXACTLY one JSON object — no markdown, no prose:
{
  "domain": "<short description of the database domain>",
  "schema": {
    "<table_name>": {
      "columns": [{"name": "<col>", "type": "<SQLite type>", "primary_key": <true|false>}],
      "rows": [[<val1>, <val2>, ...], ...]
    }
  }
}

RULES:
- Include 2–4 tables with realistic column names and types (TEXT, INTEGER, REAL).
- Each table must have at least 5 rows of varied, realistic data.
- Mark exactly one column per table as "primary_key": true (usually the id column).
- At least one pair of tables must share a foreign-key relationship (a column in
  one table matches the primary key of another).
- Column names must be lowercase with underscores (e.g. order_id, customer_name).
- Output raw JSON only.
"""

_SQL_CHAIN_SYSTEM_PROMPT = """\
You are an expert training-data generator for SQL task agents.

Given an ordered list of workflow steps and a database schema with sample data,
generate MULTIPLE distinct SQL query sequences. Each sequence must follow the
workflow steps in order.

CHAINING DESIGN PRINCIPLE:
At least one query per chain must use a value returned by an earlier query.
The agent cannot know this value without executing the prior query.

GOOD example (real dependency):
  step 0: SELECT department_id FROM employees WHERE name = 'Alice'
          → returns: 3
  step 1: SELECT * FROM departments WHERE id = 3
          ← uses value from step 0

BAD example (fake dependency — NEVER do this):
  step 0: SELECT department_id FROM employees WHERE name = 'Alice'
  step 1: SELECT * FROM departments WHERE id = 3
          ✗ WRONG: 3 is hardcoded, step 0 result is ignored.

OUTPUT EXACTLY one JSON object — no markdown, no prose:
{
  "chains": [
    {
      "steps": [
        {
          "step_index": <int>,
          "step_id": "<which workflow step this query demonstrates>",
          "arg_source": "<'schema' | 'step_N_output'>",
          "query": "<SQL query>",
          "expected_output": "<tab-separated rows, one per line>"
        }
      ]
    }
  ]
}

RULES:
- Generate exactly the requested number of chains.
- Each chain must be independently executable from scratch.
- expected_output must exactly match SQLite query output: columns separated by
  tabs (`\t`), one row per line. NULL values appear as the string "None".
  Example: `42\tAlice\tNone` (not `42|Alice|`).
- Use standard SQL (SELECT, JOIN, WHERE, GROUP BY, ORDER BY, COUNT, etc.).
- Always add ORDER BY to queries that return multiple rows for deterministic output.
- Output raw JSON only.
"""

_SQL_INSTRUCTION_SYSTEM_PROMPT = """\
You are an expert training-data generator for SQL task agents.

You will receive a domain description and multiple executed SQL query sequences.
For each sequence, write a natural language question that motivates exactly that
sequence of queries.

OUTPUT EXACTLY one JSON object — no markdown, no prose:
{
  "instructions": [
    "<instruction for chain 0>",
    "<instruction for chain 1>",
    ...
  ]
}

RULES:
- One instruction per chain, in the same order as the input chains.
- Instructions should read as genuine data questions, not test prompts.
- Do NOT mention table names or SQL syntax — describe what information is needed.
- Output raw JSON only.
"""


def _generate_sql_domain(path_steps: list[tuple], model: Any, *, persona: str = "", verbose: bool = True) -> dict | None:
    steps_input = [
        {"step_id": skill.edge_id, "step_name": skill.action_payload.get("name", skill.edge_id),
         "description": skill.action_payload.get("description", "")[:400]}
        for _, skill in path_steps
    ]
    user_content = ""
    if persona:
        user_content += f"USER PERSONA:\n{persona}\n\n"
    user_content += "Workflow steps (in order):\n" + json.dumps(steps_input, ensure_ascii=False, indent=2)
    result = _extract_json(model.generate([
        {"role": "system", "content": _SQL_DOMAIN_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]))
    if result is None and verbose:
        print("  [warn] sql domain generation failed")
    return result


def _generate_sql_chains(domain_data: dict, path_steps: list[tuple], model: Any, *, n_queries: int = 5, verbose: bool = True, sample_trajectory: str = "") -> list[dict]:
    steps_input = [
        {"step_id": skill.edge_id, "step_name": skill.action_payload.get("name", skill.edge_id),
         "description": skill.action_payload.get("description", "")}
        for _, skill in path_steps
    ]
    user_content = (
        f"Generate exactly {n_queries} distinct chains.\n\n"
        "Domain:\n" + json.dumps({"domain": domain_data.get("domain", ""), "schema": domain_data.get("schema", {})}, indent=2)
        + "\n\nWorkflow steps (in order):\n" + json.dumps(steps_input, indent=2)
    )
    if sample_trajectory:
        user_content += (
            "\n\n## Format Reference\n"
            "The following is a real agent-environment interaction from this environment type. "
            "Use it ONLY as a format reference — do NOT copy its content:\n\n"
            f"```\n{sample_trajectory}\n```"
        )
    raw = model.generate([
        {"role": "system", "content": _SQL_CHAIN_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ])
    result = _extract_json(raw)
    if result is None:
        if verbose:
            try:
                import json as _json
                _json.loads(raw.replace("\\'", "'"))
            except Exception as e:
                print(f"  [warn] sql chain json error: {e}")
            print(f"  [warn] sql chain generation failed (response len={len(raw)})")
        return []
    return result.get("chains", [])


def _generate_sql_instructions(domain_data: dict, chains: list[dict], model: Any, *, verbose: bool = True) -> list[dict]:
    chains_text = json.dumps(
        [{"chain_index": i, "steps": c.get("steps", [])} for i, c in enumerate(chains)],
        ensure_ascii=False, indent=2,
    )
    result = _extract_json(model.generate([
        {"role": "system", "content": _SQL_INSTRUCTION_SYSTEM_PROMPT},
        {"role": "user",   "content": "Domain: " + domain_data.get("domain", "") + "\n\nExecuted chains:\n" + chains_text},
    ]))
    if result is None:
        if verbose:
            print("  [warn] sql instruction generation failed")
        return []
    instructions = result.get("instructions", [])
    return [
        {"query_id": i, "instruction": instr, "steps": chains[i].get("steps", [])}
        for i, instr in enumerate(instructions)
        if i < len(chains)
    ]


def verify_sql_chain(schema: dict, steps: list[dict]) -> tuple[bool, str]:
    """Verify SQL chain using an in-memory SQLite database."""
    import sqlite3

    conn = sqlite3.connect(":memory:")
    cur  = conn.cursor()

    # Build schema and insert sample data
    for table_name, table_def in schema.items():
        cols     = table_def.get("columns", [])
        col_defs = ", ".join(
            f"{c['name']} {c['type']}{' PRIMARY KEY' if c.get('primary_key') else ''}"
            for c in cols
        )
        cur.execute(f"CREATE TABLE {table_name} ({col_defs})")
        for row in table_def.get("rows", []):
            placeholders = ", ".join("?" * len(row))
            cur.execute(f"INSERT INTO {table_name} VALUES ({placeholders})", row)
    conn.commit()

    for step in steps:
        query    = step.get("query", "")
        expected = step.get("expected_output", "").strip()
        if not query:
            continue
        try:
            cur.execute(query)
            rows   = cur.fetchall()
            actual = "\n".join("\t".join(str(v) for v in row) for row in rows).strip()
        except Exception as e:
            conn.close()
            return False, f"step {step.get('step_index', '?')} SQL error: {e}\n  query: {query!r}"

        if actual != expected:
            # Normalize PRAGMA table_info: SQLite returns 6 cols (cid,name,type,notnull,dflt,pk)
            # LLMs often predict a subset — compare only name/type/pk (cols 1,2,5)
            if "pragma table_info" in query.lower():
                def _pragma_key(line: str) -> str:
                    parts = line.replace("|", "\t").split("\t")
                    if len(parts) == 6:   # cid name type notnull dflt pk
                        return f"{parts[1]}\t{parts[2]}\t{parts[5]}"
                    if len(parts) == 5:   # name type notnull dflt pk (no cid)
                        return f"{parts[0]}\t{parts[1]}\t{parts[4]}"
                    return line
                actual_keys   = sorted(_pragma_key(l) for l in actual.splitlines()   if l.strip())
                expected_keys = sorted(_pragma_key(l) for l in expected.splitlines() if l.strip())
                if actual_keys == expected_keys:
                    continue

            # Normalize: accept pipe-separated as equivalent to tab-separated
            def _normalize(s: str) -> list[str]:
                return sorted(
                    line.replace("|", "\t").replace("\tNone", "\t").replace("None\t", "\t")
                    for line in s.splitlines()
                )
            if _normalize(actual) == _normalize(expected):
                continue
            conn.close()
            return False, (
                f"step {step.get('step_index', '?')} output mismatch\n"
                f"  query:    {query!r}\n"
                f"  expected: {expected!r}\n"
                f"  actual:   {actual!r}"
            )

    conn.close()
    return True, "ok"


def _sql_verify(domain_data: dict, steps: list) -> tuple[bool, str]:
    return verify_sql_chain(domain_data.get("schema", {}), steps)


def _sql_env_json_extra(domain_data: dict) -> dict:
    return {"schema": domain_data.get("schema", {})}


# ---------------------------------------------------------------------------
# Config instances (defined here so all helper functions are already in scope)
# ---------------------------------------------------------------------------

# --- bash runtime ---

def _code_extract_golden(steps: list) -> list:
    return [{"command": s["command"], "expected_output": s.get("expected_output", "")}
            for s in steps if s.get("command")]

def _code_init_runtime(env_data: dict) -> dict:
    import tempfile
    tmpdir = tempfile.mkdtemp(prefix="gem_env_")
    filesystem = env_data.get("filesystem", {})
    workspace = os.path.join(tmpdir, "workspace")
    for vpath, content in filesystem.items():
        host_path = os.path.join(tmpdir, vpath.lstrip("/"))
        os.makedirs(os.path.dirname(host_path), exist_ok=True)
        with open(host_path, "w", encoding="utf-8") as f:
            f.write(content.replace("/workspace", workspace))
    return {"tmpdir": tmpdir, "workspace": workspace}

def _code_cleanup_runtime(runtime: dict) -> None:
    import shutil
    tmpdir = runtime.get("tmpdir")
    if tmpdir and os.path.exists(tmpdir):
        shutil.rmtree(tmpdir, ignore_errors=True)

def _code_parse_action(action: str):
    m = re.search(r"```(?:bash|sh)?\s*(.*?)\s*```", action, re.DOTALL)
    cmd = m.group(1).strip() if m else action.strip()
    return {"command": cmd} if cmd else None

def _code_execute_item(item: dict, runtime: dict) -> dict:
    import subprocess
    cmd       = item.get("command", "")
    tmpdir    = runtime.get("tmpdir", "/tmp")
    workspace = runtime.get("workspace", tmpdir + "/workspace")
    cmd_rw    = cmd.replace("/workspace", workspace)
    try:
        result = subprocess.run(
            cmd_rw, shell=True, capture_output=True, text=True, timeout=5,
            cwd=tmpdir,
            env={"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": tmpdir},
        )
        # Normalize tmpdir paths back to /workspace for consistent comparison
        output = result.stdout.strip().replace(workspace, "/workspace")
        return {"result": output, "valid": result.returncode == 0}
    except Exception as e:
        return {"result": f"Error: {e}", "valid": False}

def _code_check_reward(agent_chain: list, golden_chain: list) -> bool:
    if not golden_chain or not agent_chain:
        return False
    last_golden = golden_chain[-1]
    last_actual = agent_chain[-1]
    expected = last_golden.get("expected_output", "").strip()
    actual   = last_actual.get("result", "").strip()
    if actual == expected:
        return True
    return sorted(actual.splitlines()) == sorted(expected.splitlines())

def _code_format_action(item: dict) -> str:
    return f"```bash\n{item['command']}\n```"


# --- SQL runtime ---

def _sql_extract_golden(steps: list) -> list:
    return [{"query": s["query"], "expected_output": s.get("expected_output", "")}
            for s in steps if s.get("query")]

def _sql_init_runtime(env_data: dict) -> dict:
    import sqlite3
    conn = sqlite3.connect(":memory:")
    cur  = conn.cursor()
    for table_name, table_def in env_data.get("schema", {}).items():
        cols     = table_def.get("columns", [])
        col_defs = ", ".join(
            f"{c['name']} {c['type']}{' PRIMARY KEY' if c.get('primary_key') else ''}"
            for c in cols
        )
        cur.execute(f"CREATE TABLE {table_name} ({col_defs})")
        for row in table_def.get("rows", []):
            placeholders = ", ".join("?" * len(row))
            cur.execute(f"INSERT INTO {table_name} VALUES ({placeholders})", row)
    conn.commit()
    return {"conn": conn}

def _sql_cleanup_runtime(runtime: dict) -> None:
    conn = runtime.get("conn")
    if conn:
        conn.close()

def _sql_parse_action(action: str):
    m = re.search(r"```(?:sql)?\s*(.*?)\s*```", action, re.DOTALL | re.IGNORECASE)
    query = m.group(1).strip() if m else action.strip()
    return {"query": query} if query else None

def _sql_execute_item(item: dict, runtime: dict) -> dict:
    conn  = runtime.get("conn")
    query = item.get("query", "")
    if not conn or not query:
        return {"result": "", "valid": False}
    try:
        cur  = conn.cursor()
        cur.execute(query)
        rows = cur.fetchall()
        result = "\n".join("\t".join(str(v) for v in row) for row in rows)
        return {"result": result, "valid": True}
    except Exception as e:
        return {"result": f"Error: {e}", "valid": False}

def _sql_check_reward(agent_chain: list, golden_chain: list) -> bool:
    if not golden_chain or not agent_chain:
        return False
    last_golden = golden_chain[-1]
    last_actual = agent_chain[-1]
    expected = last_golden.get("expected_output", "").strip()
    actual   = last_actual.get("result", "").strip()
    if actual == expected:
        return True
    return sorted(actual.splitlines()) == sorted(expected.splitlines())

def _sql_format_action(item: dict) -> str:
    return f"```sql\n{item['query']}\n```"


CODE_CONFIG = EnvTypeConfig(
    generate_domain       = _generate_code_domain,
    generate_chains       = _generate_code_chains,
    generate_instructions = _generate_code_instructions,
    postprocess_chains    = _fill_code_chain_outputs,
    verify_chain          = _no_verify,
    env_json_extra        = _code_env_json_extra,
    extract_golden        = _code_extract_golden,
    init_runtime          = _code_init_runtime,
    cleanup_runtime       = _code_cleanup_runtime,
    parse_action          = _code_parse_action,
    execute_item          = _code_execute_item,
    check_reward          = _code_check_reward,
    format_action         = _code_format_action,
)

SQL_CONFIG = EnvTypeConfig(
    generate_domain       = _generate_sql_domain,
    generate_chains       = _generate_sql_chains,
    generate_instructions = _generate_sql_instructions,
    postprocess_chains    = _fill_sql_chain_outputs,
    verify_chain          = _no_verify,
    env_json_extra        = _sql_env_json_extra,
    extract_golden        = _sql_extract_golden,
    init_runtime          = _sql_init_runtime,
    cleanup_runtime       = _sql_cleanup_runtime,
    parse_action          = _sql_parse_action,
    execute_item          = _sql_execute_item,
    check_reward          = _sql_check_reward,
    format_action         = _sql_format_action,
)

# Registry — add new env types here.
# Full env name takes priority over type prefix (e.g. "code:intercode-sql" → SQL_CONFIG).
ENV_CONFIGS: dict[str, EnvTypeConfig] = {
    "tool":               TOOL_CONFIG,
    "code":               CODE_CONFIG,
    "code:intercode-sql": SQL_CONFIG,
    "sql":                SQL_CONFIG,
}

