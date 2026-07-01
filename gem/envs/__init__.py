# Copyright 2025 AxonRL Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import reasoning_gym as rg
from pathlib import Path
import csv
import json
import re
import sys

from gem.envs.registration import register

# Register games from our implementation of TextArena and beyond.
# GuessTheNumber

register(
    "code:intercode-bash",
    "gem.envs.code.intercode.intercode_env:InterCodeEnv",
    env_name="bash",
)

register(
    "code:intercode-sql",
    "gem.envs.code.intercode.intercode_env:InterCodeEnv",
    env_name="sql",
)

register(
    "code:intercode-python",
    "gem.envs.code.intercode.intercode_env:InterCodeEnv",
    env_name="python",
)

register(
    "code:intercode-ctf",
    "gem.envs.code.intercode.intercode_env:InterCodeEnv",
    env_name="ctf",
)



register(
    "code:swebench-verified",
    "gem.envs.code.SWE_bench.swebench_env:SWEBenchEnv",
    dataset_name="/data/ljc/data/SWE-bench_Verified/data/test-00000-of-00001.parquet",
    predictions_path=None
)

_terminal_bench_dataset_path = Path(__file__).resolve().parent / "code/terminal_bench/original-tasks"

# Keep an all-tasks entry for backward compatibility.
register(
    "code:terminal-bench",
    "gem.envs.code.terminal_bench.terminalbench_env:TerminalBenchEnv",
    dataset_path=str(_terminal_bench_dataset_path)
)

# Register one env per terminal-bench subtask.
if _terminal_bench_dataset_path.exists():
    for _task_dir in sorted(_terminal_bench_dataset_path.iterdir()):
        _task_id = _task_dir.name
        register(
            f"code:terminal-bench-{_task_id}",
            "gem.envs.code.terminal_bench.terminalbench_env:TerminalBenchEnv",
            dataset_path=str(_terminal_bench_dataset_path),
            task_ids=[_task_id],
        )


register(
    "code:mbpp",
    "gem.envs.code.mbpp.mbpp_env:MBPPEnv",
    dataset_name="mbpp",
    split="test",
    question_key="text",
    test_key="test_list",
)

_kernelbench_entry = "gem.envs.code.KernelBench.kernelbench_env:KernelBenchEnv"
_kernelbench_dataset_path = (
    Path(__file__).resolve().parent / "code/KernelBench/KernelBench"
)
_kernelbench_common_kwargs = {
    "dataset_src": "local",
    "dataset_base_path": str(_kernelbench_dataset_path),
    "backend": "cuda",
    "precision": "fp32",
}

# Register one env per KernelBench level.
for _kernelbench_level in [1, 2, 3, 4]:
    register(
        f"code:kernelbench-level{_kernelbench_level}",
        _kernelbench_entry,
        level=_kernelbench_level,
        **_kernelbench_common_kwargs,
    )

# # Keep a default entry for backward compatibility.
# register(
#     "code:kernelbench",
#     _kernelbench_entry,
#     level=1,
#     **_kernelbench_common_kwargs,
# )

register(
    "embodied:alfworld",
    "gem.envs.embodied.alfworld.alfworld_env:ALFWorldEnv",
    config_path="/data/ljc/code/Gympedia/gem/envs/embodied/alfworld/configs/eval_config.yaml",
    train_eval="eval_out_of_distribution",
    env_type="AlfredTWEnv",
    batch_size=1,
)

register(
    "embodied:scienceworld",
    "gem.envs.embodied.ScienceWorld.scienceworld_env:ScienceWorldEnv",
    task_name="boil",
    variation_idx=0,
    simplification_str="easy",
    generate_gold_path=False,
)

_scienceworld_entry = "gem.envs.embodied.ScienceWorld.scienceworld_env:ScienceWorldEnv"
_scienceworld_tasks_path = (
    Path(__file__).resolve().parent / "embodied/ScienceWorld/scienceworld/tasks.json"
)


# Register one env per ScienceWorld subtask, grouped by topic/task type.
if _scienceworld_tasks_path.exists():
    with _scienceworld_tasks_path.open("r", encoding="utf-8") as _f:
        _scienceworld_tasks = json.load(_f)

    for _task in _scienceworld_tasks:
        _task_name = _task["task_name"]
        register(
            f"embodied:scienceworld-{_task_name}",
            _scienceworld_entry,
            task_name=_task_name,
            variation_idx=0,
            simplification_str="easy",
            generate_gold_path=False,
        )

# register(
#     "game:GuessTheNumber-hard",
#     "gem.envs.game_env.guess_the_number:GuessTheNumberEnv",
#     min_number=1,
#     max_number=50,
#     max_turns=7,
# )
# register(
#     "game:GuessTheNumber-easy",
#     "gem.envs.game_env.guess_the_number:GuessTheNumberEnv",
#     min_number=1,
#     max_number=10,
#     max_turns=4,
# )
register(
    "game:GuessTheNumber",
    "gem.envs.game.guess_the_number:GuessTheNumberEnv",
    min_number=1,
    max_number=10
)
# Mastermind
# register(
#     "game:Mastermind-v0-hard",
#     "gem.envs.game_env.mastermind:MastermindEnv",
#     code_length=4,
#     num_numbers=8,
#     max_turns=30,
#     duplicate_numbers=False,
# )
register(
    "game:Mastermind",
    "gem.envs.game.mastermind:MastermindEnv",
    code_length=None,
    num_numbers=None,
    duplicate_numbers=False,
)
# # register(
# #     "game:Mastermind-v0-easy",
# #     "gem.envs.game_env.mastermind:MastermindEnv",
# #     code_length=2,
# #     num_numbers=6,
# #     max_turns=10,
# #     duplicate_numbers=False,
# # )
# # Minesweeper
# register(
#     "game:Minesweeper-v0-easy",
#     "gem.envs.game_env.minesweeper:MinesweeperEnv",
#     rows=5,
#     cols=5,
#     num_mines=5,
#     max_turns=25,
# )
# register(
#     "game:Minesweeper-v0-hard",
#     "gem.envs.game_env.minesweeper:MinesweeperEnv",
#     rows=8,
#     cols=8,
#     num_mines=12,
#     max_turns=64,
# )
register(
    "game:Minesweeper",
    "gem.envs.game.minesweeper:MinesweeperEnv",
    rows=None,
    cols=None,
    num_mines=None,
)
# Wordle
# register(
#     "game:Wordle-v0-hard",
#     "gem.envs.game_env.wordle:WordleEnv",
#     word_length=5,
#     only_real_words=True,
#     max_turns=25,
# )
# register(
#     "game:Wordle-v0-easy",
#     "gem.envs.game_env.wordle:WordleEnv",
#     word_length=3,
#     only_real_words=True,
#     max_turns=15,
# )
register(
    "game:Wordle",
    "gem.envs.game.wordle:WordleEnv",
    word_length=None,
    only_real_words=True,
)
# FifteenPuzzle
register(
    "game:FifteenPuzzle",
    "gem.envs.game.fifteen_puzzle:FifteenPuzzleEnv",
    num_rows=None,
)
# register(
#     "game:FifteenPuzzle-v0-easy",
#     "gem.envs.game_env.fifteen_puzzle:FifteenPuzzleEnv",
#     num_rows=2,
#     max_turns=10,
# )
# register(
#     "game:FifteenPuzzle-v0-hard",
#     "gem.envs.game_env.fifteen_puzzle:FifteenPuzzleEnv",
#     num_rows=4,
#     max_turns=50,
# )
# Hangman
register(           
    "game:Hangman",
    "gem.envs.game.hangman:HangmanEnv",
    word_length=None,
    hardcore=False,
)
# register(
#     "game:Hangman-v0-easy",
#     "gem.envs.game_env.hangman:HangmanEnv",
#     word_length=3,
#     hardcore=False,
#     max_turns=10,
# )
# register(
#     "game:Hangman-v0-hard",
#     "gem.envs.game_env.hangman:HangmanEnv",
#     word_length=7,
#     hardcore=False,
#     max_turns=20,
# )
# Sudoku
# register(
#     "game:Sudoku-v0-easy",
#     "gem.envs.game_env.sudoku:SudokuEnv",
#     clues=10,
#     max_turns=15,
#     scale=4,
# )
# register(
#     "game:Sudoku-v0-hard",
#     "gem.envs.game_env.sudoku:SudokuEnv",
#     clues=50,
#     max_turns=50,
#     scale=9,
# )
register(
    "game:Sudoku",
    "gem.envs.game.sudoku:SudokuEnv",
    clues=None,
    scale=None,
)
# Tower of Hanoi
# register(
#     "game:TowerofHanoi-v0-easy",
#     "gem.envs.game_env.tower_of_hanoi:TowerofHanoiEnv",
#     num_disks=3,
#     max_turns=10,
# )
# register(
#     "game:TowerofHanoi-v0-hard",
#     "gem.envs.game_env.tower_of_hanoi:TowerofHanoiEnv",
#     num_disks=5,
#     max_turns=35,
# )
register(
    "game:TowerofHanoi",
    "gem.envs.game.tower_of_hanoi:TowerofHanoiEnv",
    num_disks=None,
)
# Game2048
# register(
#     "game:Game2048-v0-easy",
#     "gem.envs.game_env.game_2048:Game2048Env",
#     target_tile=64,
#     max_turns=50,
# )
# register(
#     "game:Game2048-v0-hard",
#     "gem.envs.game_env.game_2048:Game2048Env",
#     target_tile=512,
#     max_turns=50,
# )
# register(
#     "game:Game2048-v0-extreme-hard",
#     "gem.envs.game_env.game_2048:Game2048Env",
#     target_tile=2048,
#     max_turns=100,
# )
register(
    "game:Game2048",
    "gem.envs.game.game_2048:Game2048Env",
    target_tile=None,
)
# Sokoban
# register(
#     "game:Sokoban-v0-easy",
#     "gem.envs.game_env.sokoban:SokobanEnv",
#     dim_room=(6, 6),
#     num_boxes=2,
#     max_turns=20,
# )
# register(
#     "game:Sokoban-v0-hard",
#     "gem.envs.game_env.sokoban:SokobanEnv",
#     dim_room=(8, 8),
#     num_boxes=4,
#     max_turns=50,
# )
register(
    "game:Sokoban",
    "gem.envs.game.sokoban:SokobanEnv",
    room_size=None,
    num_boxes=None,
)
# crosswords
# register(
#     "game:Crosswords-v0-easy",
#     "gem.envs.game_env.crosswords:CrosswordsEnv",
#     hardcore=False,
#     max_turns=30,
#     num_words=3,
# )
# register(
#     "game:Crosswords-v0-hard",
#     "gem.envs.game_env.crosswords:CrosswordsEnv",
#     hardcore=True,
#     max_turns=40,
#     num_words=3,
# )
register(
    "game:Crosswords",
    "gem.envs.game.crosswords:CrosswordsEnv",
    hardcore=None,
    num_words=None,
)
# wordsearch
# register(
#     "game:WordSearch-v0-easy",
#     "gem.envs.game_env.word_search:WordSearchEnv",
#     num_words=5,
#     max_turns=20,
#     hardcore=False,
# )
# register(
#     "game:WordSearch-v0-hard",
#     "gem.envs.game_env.word_search:WordSearchEnv",
#     num_words=5,
#     max_turns=20,
#     hardcore=True,
# )
register(
    "game:WordSearch",
    "gem.envs.game.word_search:WordSearchEnv",
    num_words=None,
    hardcore=None,
)
# wikigame
register(
    "game:WikiGame",
    "gem.envs.game.wikigame:WikiGameEnv"
)
# register(
#     "game:WikiGame-v0-hard",
#     "gem.envs.game_env.wikigame:WikiGameEnv",
#     max_turns=15,
# )

# Tool
_bfcl_entry = "gem.envs.tool.bfcl.bfcl_env:BFCLenv"
_bfcl_categories = [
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
    "format_sensitivity",
    "memory",
    "multi_turn_base",
    "multi_turn_long_context",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "web_search",
]

for _bfcl_category in _bfcl_categories:
    register(
        f"tool:bfcl-{_bfcl_category}",
        _bfcl_entry,
        test_categories=[_bfcl_category],
        model_name_for_checker="gorilla-openfunctions-v2",
        include_non_python=False,
    )

for _bfcl_category in ["simple_java", "simple_javascript"]:
    register(
        f"tool:bfcl-{_bfcl_category}",
        _bfcl_entry,
        test_categories=[_bfcl_category],
        model_name_for_checker="gorilla-openfunctions-v2",
        include_non_python=True,
    )

register(
    "tool:tau-bench-retail",
    "gem.envs.tool.tau_bench.tau_bench_env:TauBenchEnv",
    env_name="retail",
    task_split="test",
    user_strategy="llm",
    user_model="gpt-4o",
    user_provider="openai",
    max_steps=30,
)

register(
    "tool:tau-bench-airline",
    "gem.envs.tool.tau_bench.tau_bench_env:TauBenchEnv",
    env_name="airline",
    task_split="test",
    user_strategy="llm",
    user_model="gpt-4o",
    user_provider="openai",
    max_steps=30,
)


register(
    "tool:apibank-level1",
    "gem.envs.tool.apibank.apibank_env:APIBankEnv",
    data_dir="/data/ljc/code/Gympedia/gem/envs/tool/apibank/lv1-lv2-samples/level-1-given-desc",
)


register(
    "tool:apibank-level-2-toolsearcher",
    "gem.envs.tool.apibank.apibank_env:APIBankEnv",
    data_dir="/data/ljc/code/Gympedia/gem/envs/tool/apibank/lv1-lv2-samples/level-2-toolsearcher",
)

register(
    "tool:apibank-level-3",
    "gem.envs.tool.apibank.apibank_env:APIBankLv3Env",
)


register(
    "tool:toolbench-g1",
    "gem.envs.tool.ToolBench.toolbench_env:ToolBenchEnv",
    query_file="/data/ljc/code/Gympedia/gem/envs/tool/ToolBench/data/test_instruction/G1_instruction.json",
    tool_root_dir="/data/ljc/code/Gympedia/gem/envs/tool/ToolBench/data/toolenv/tools",
    judge_model="gpt-4o-mini",
    max_steps=12,
)

register(
    "tool:toolbench-g2",
    "gem.envs.tool.ToolBench.toolbench_env:ToolBenchEnv",
    query_file="/data/ljc/code/Gympedia/gem/envs/tool/ToolBench/data/test_instruction/G2_instruction.json",
    tool_root_dir="/data/ljc/code/Gympedia/gem/envs/tool/ToolBench/data/toolenv/tools",
    judge_model="gpt-4o-mini",
    max_steps=12,
)

register(
    "tool:toolbench-g3",
    "gem.envs.tool.ToolBench.toolbench_env:ToolBenchEnv",
    query_file="/data/ljc/code/Gympedia/gem/envs/tool/ToolBench/data/test_instruction/G3_instruction.json",
    tool_root_dir="/data/ljc/code/Gympedia/gem/envs/tool/ToolBench/data/toolenv/tools",
    judge_model="gpt-4o-mini",
    max_steps=12,
)


register(
    "domain:dsbench-analysis",
    "gem.envs.domain.DSBench.dsbench_env:DSBenchEnv",
    task_type="analysis",
    data_root=None,
)

register(
    "domain:dsbench-modeling",
    "gem.envs.domain.DSBench.dsbench_env:DSBenchEnv",
    task_type="modeling",
    data_root=None,
)

register(
    "domain:stockbench",
    "gem.envs.domain.stockbench.stockbench_env:StockBenchEnv",
    config_path=None,
    start_date="2025-03-01",
    end_date="2025-03-05",
    symbols=None,
)

register(
    "domain:scienceagentbench",
    "gem.envs.domain.ScienceAgentBench.scienceagentbench_env:ScienceAgentBenchEnv",
    benchmark_path=None,
    local_dataset_path="~/data/ScienceAgentBench",
    instance_ids=None,
    max_instances=None,
    include_domain_knowledge=False,
    use_self_debug=False,
    prediction_dir="pred_programs",
    execution_timeout=900,
    conda_env=None,
)

_scienceagentbench_entry = "gem.envs.domain.ScienceAgentBench.scienceagentbench_env:ScienceAgentBenchEnv"
_scienceagentbench_csv = Path("/data/ljc/data/ScienceAgentBench/ScienceAgentBench.csv")
_scienceagentbench_common_kwargs = dict(
    benchmark_path=None,
    local_dataset_path="~/data/ScienceAgentBench",
    max_instances=None,
    include_domain_knowledge=False,
    use_self_debug=False,
    prediction_dir="pred_programs",
    execution_timeout=900,
    conda_env=None,
)

if _scienceagentbench_csv.exists():
    _sab_domain_ids: dict[str, list[str]] = {}
    with _scienceagentbench_csv.open(newline="", encoding="utf-8") as _f:
        for _row in csv.DictReader(_f):
            _domain = _row["domain"]
            _sab_domain_ids.setdefault(_domain, []).append(str(_row["instance_id"]))

    for _domain, _ids in sorted(_sab_domain_ids.items()):
        _domain_slug = re.sub(r"\s+", "-", _domain.lower())
        register(
            f"domain:scienceagentbench-{_domain_slug}",
            _scienceagentbench_entry,
            instance_ids=sorted(_ids),
            **_scienceagentbench_common_kwargs,
        )


register(
    "domain:clawgym-bench",
    "gem.envs.domain.clawgym_bench.clawgym_bench_env:ClawGymBenchEnv",
    dataset_path=None,
    instance_ids=None,
    max_instances=None,
)

_agentclinic_entry = "gem.envs.domain.agentclinic.agentclinic_env:AgentClinicEnv"
_agentclinic_common_kwargs = dict(
    num_scenarios=None,
    total_inferences=20,
    patient_llm="gpt-4o-mini",
    measurement_llm="gpt-4o-mini",
    moderator_llm="gpt-4o-mini",
    doctor_bias="None",
    patient_bias="None",
)

for _ac_dataset, _ac_slug in [
    ("MedQA", "medqa"),
    ("MedQA_Ext", "medqa-ext"),
    ("NEJM", "nejm"),
    ("NEJM_Ext", "nejm-ext"),
]:
    register(
        f"domain:agentclinic-{_ac_slug}",
        _agentclinic_entry,
        dataset=_ac_dataset,
        doctor_image_request=_ac_dataset.startswith("NEJM"),
        **_agentclinic_common_kwargs,
    )

register(
    "domain:sciagentgym",
    "gem.envs.domain.SciAgentGYM.sciagentgym_env:SciAgentGymEnv",
    dataset="single",
    num_examples=None,
    judge_model="gpt-4o-mini",
    max_steps=30,
)

# NATURAL PLAN — three planning tasks, single-turn deterministic verifiers.
_natural_plan_entry = "gem.envs.domain.natural_plan.natural_plan_env:NaturalPlanEnv"
for _np_task, _np_slug in [
    ("trip_planning", "trip"),
    ("calendar_scheduling", "calendar"),
    ("meeting_planning", "meeting"),
]:
    register(
        f"domain:natural-plan-{_np_slug}",
        _natural_plan_entry,
        task=_np_task,
        data_dir="/data/ljc/data/NaturalPlan",
        prompt_key="prompt_5shot",
        max_steps=1,
    )

# CONFLICTS — offline conflict-type classification (deep research).
register(
    "deepresearch:conflicts",
    "gem.envs.deepresearch.conflicts.conflicts_env:ConflictsEnv",
    data_dir="/data/ljc/data/Conflicts",
    data_file="conflicts.jsonl",
    text_field="short_text",
    num_docs=10,
    max_steps=1,
)

# DeepResearch-9K (SIGIR2026 DeepResearch-R1) — Search-R1 style RL search QA, EM reward.
register(
    "deepresearch:deepresearch-9k",
    "gem.envs.deepresearch.SIGIR2026_DeepResearch-R1.deepresearch9k_env:DeepResearch9KEnv",
    data_dir="/data/ljc/data/DeepResearch9K",
    data_file="train.jsonl",
    reward_mode="em",
    max_steps=8,
)

# TravelPlanner — sole-planning mode, subprocess eval in the travelplanner env.
register(
    "domain:travelplanner",
    "gem.envs.domain.travelplanner.travelplanner_env:TravelPlannerEnv",
    split="validation",
    data_dir="/data/ljc/data/TravelPlanner",
    conda_env="travelplanner",
    conda_bin="/data/ljc/anaconda3/bin/conda",
    parser_model="gpt-4o-2024-11-20",
    max_steps=1,
)

register(
    "gui:mind2web-test-task",
    "gem.envs.gui.Mind2Web.mind2web_env:Mind2WebEnv",
    data_path="/data/ljc/code/Gympedia/gem/envs/gui/Mind2Web/data",
    split="test_task",
    max_steps=50,
    reward_mode="step",
    exact_op_match=True,
)

register(
    "gui:mind2web-test-website",
    "gem.envs.gui.Mind2Web.mind2web_env:Mind2WebEnv",
    data_path="/data/ljc/code/Gympedia/gem/envs/gui/Mind2Web/data",
    split="test_website",
    max_steps=50,
    reward_mode="step",
    exact_op_match=True,
)

register(
    "gui:mind2web-test-domain",
    "gem.envs.gui.Mind2Web.mind2web_env:Mind2WebEnv",
    data_path="/data/ljc/code/Gympedia/gem/envs/gui/Mind2Web/data",
    split="test_domain",
    max_steps=50,
    reward_mode="step",
    exact_op_match=True,
)

# ============================================================
# MiniWoB++ Tasks - Grouped by Category
# ============================================================

# All tasks

# Click-based tasks (element clicking, buttons, links, etc.)
_MINIWOB_CLICK_TASKS = [
    "click-test", "click-test-2", "click-test-transfer",
    "click-button", "click-button-sequence",
    "click-checkboxes", "click-checkboxes-large", "click-checkboxes-soft", "click-checkboxes-transfer",
    "click-collapsible", "click-collapsible-2", "click-collapsible-nodelay", "click-collapsible-2-nodelay",
    "click-color", "click-dialog", "click-dialog-2",
    "click-link", "click-menu", "click-menu-2",
    "click-option", "click-pie", "click-pie-nodelay",
    "click-scroll-list", "click-shades", "click-shape",
    "click-tab", "click-tab-2", "click-tab-2-easy", "click-tab-2-medium", "click-tab-2-hard",
    "click-widget",
    "ascending-numbers", "bisect-angle", "circle-center",
    "find-greatest", "find-midpoint", "focus-text", "focus-text-2",
    "grid-coordinate", "guess-number", "hot-cold", "identify-shape",
]

register(
    "gui:miniwob-click",
    "gem.envs.gui.miniwob_plusplus.miniwob_env:MiniWoBEnv",
    task_name=",".join(_MINIWOB_CLICK_TASKS),
    max_steps=50,
    render_mode=None,
    data_mode="train",
    action_space_config="all_supported",
    chromedriver_path="~/chromedriver-linux64",
    max_dom_elements=120,
)

# Text input tasks (typing, text editing, etc.)
_MINIWOB_TEXT_TASKS = [
    "enter-text", "enter-text-2", "enter-text-dynamic",
    "enter-date", "enter-time", "enter-password",
    "copy-paste", "copy-paste-2",
    "text-transform", "text-editor",
    "find-word", "highlight-text", "highlight-text-2",
    "scroll-text", "scroll-text-2",
    "resize-textarea",
]

register(
    "gui:miniwob-text",
    "gem.envs.gui.miniwob_plusplus.miniwob_env:MiniWoBEnv",
    task_name=",".join(_MINIWOB_TEXT_TASKS),
    max_steps=50,
    render_mode=None,
    data_mode="train",
    action_space_config="all_supported",
    chromedriver_path="~/chromedriver-linux64",
    max_dom_elements=120,
)

# Email and social media tasks
_MINIWOB_EMAIL_TASKS = [
    "email-inbox", "email-inbox-delete", "email-inbox-forward",
    "email-inbox-forward-nl", "email-inbox-forward-nl-turk",
    "email-inbox-important", "email-inbox-nl-turk",
    "email-inbox-noscroll", "email-inbox-reply",
    "email-inbox-star-reply",
    "social-media", "social-media-all", "social-media-some",
]

register(
    "gui:miniwob-email",
    "gem.envs.gui.miniwob_plusplus.miniwob_env:MiniWoBEnv",
    task_name=",".join(_MINIWOB_EMAIL_TASKS),
    max_steps=50,
    render_mode=None,
    data_mode="train",
    action_space_config="all_supported",
    chromedriver_path="~/chromedriver-linux64",
    max_dom_elements=120,
)

# Flight booking tasks
_MINIWOB_FLIGHT_TASKS = [
    "book-flight", "book-flight-nodelay",
    "flight.AA", "flight.Alaska", "flight.Alaska-auto",
]

register(
    "gui:miniwob-flight",
    "gem.envs.gui.miniwob_plusplus.miniwob_env:MiniWoBEnv",
    task_name=",".join(_MINIWOB_FLIGHT_TASKS),
    max_steps=50,
    render_mode=None,
    data_mode="train",
    action_space_config="all_supported",
    chromedriver_path="~/chromedriver-linux64",
    max_dom_elements=120,
)

# Drag and drop tasks
_MINIWOB_DRAG_TASKS = [
    "drag-box", "drag-circle", "drag-cube",
    "drag-items", "drag-items-grid",
    "drag-shapes", "drag-shapes-2", "drag-single-shape",
    "drag-sort-numbers",
]

register(
    "gui:miniwob-drag",
    "gem.envs.gui.miniwob_plusplus.miniwob_env:MiniWoBEnv",
    task_name=",".join(_MINIWOB_DRAG_TASKS),
    max_steps=50,
    render_mode=None,
    data_mode="train",
    action_space_config="all_supported",
    chromedriver_path="~/chromedriver-linux64",
    max_dom_elements=120,
)

# Form and table tasks
_MINIWOB_FORM_TASKS = [
    "choose-date", "choose-date-easy", "choose-date-medium", "choose-date-nodelay",
    "choose-list",
    "form-sequence", "form-sequence-2", "form-sequence-3",
    "multi-layouts", "multi-orderings",
    "read-table", "read-table-2",
    "daily-calendar",
    "login-user", "login-user-popup",
    "buy-ticket", "sign-agreement",
    "search-engine", "navigate-tree", "phone-book",
    "stock-market", "terminal",
    "use-autocomplete", "use-autocomplete-nodelay",
    "use-colorwheel", "use-colorwheel-2",
    "use-slider", "use-slider-2", "use-spinner",
]

register(
    "gui:miniwob-form",
    "gem.envs.gui.miniwob_plusplus.miniwob_env:MiniWoBEnv",
    task_name=",".join(_MINIWOB_FORM_TASKS),
    max_steps=50,
    render_mode=None,
    data_mode="train",
    action_space_config="all_supported",
    chromedriver_path="~/chromedriver-linux64",
    max_dom_elements=120,
)

# Math and logic tasks
_MINIWOB_MATH_TASKS = [
    "simple-algebra", "simple-arithmetic",
    "count-shape", "count-sides",
    "generate-number", "number-checkboxes",
    "odd-or-even", "tic-tac-toe", "visual-addition",
    "draw-circle", "draw-line",
    "right-angle",
]

register(
    "gui:miniwob-math",
    "gem.envs.gui.miniwob_plusplus.miniwob_env:MiniWoBEnv",
    task_name=",".join(_MINIWOB_MATH_TASKS),
    max_steps=50,
    render_mode=None,
    data_mode="train",
    action_space_config="all_supported",
    chromedriver_path="~/chromedriver-linux64",
    max_dom_elements=120,
)

register(
    "deepresearch:gaia",
    "gem.envs.deepresearch.gaia_env:GAIAEnv",
    data_dir="/data/ljc/data/GAIA",
    config_name="2023_level1",
    split="validation",
    question_key="Question",
    answer_key="Final answer",
    max_steps=5,
)

register(
    "deepresearch:simpleqa",
    "gem.envs.deepresearch.simpleqa_env:SimpleQAEnv",
    data_dir="/mnt/userdata/ljc/data/SimpleQA",
    data_file="simple_qa_test_set.csv",
    question_key="problem",
    answer_key="answer",
    max_steps=5,
)

register(
    "deepresearch:BrowseComp",
    "gem.envs.deepresearch.browsecomp:BrowseCompEnv",
    data_dir="/data/ljc/data/browse_comp",
    split="test",
    question_key="problem",
    answer_key="answer",
    canary_key="canary",
    max_steps=5,
)

register(
    "deepresearch:hle",
    "gem.envs.deepresearch.hle_env:HLEEnv",
    data_dir="/mnt/userdata/ljc/data/hle",
    split="test",
    question_key="question",
    answer_key="answer",
    max_steps=5,
)


# # Register math dataset environments

# register(
#     "math:ASDiv2K",
#     "gem.envs.reasoning.math_env:MathEnv",
#     dataset_name="/data/ljc/data/ASDIV-2k",
#     question_key="problem",
#     answer_key="answer",
# )

# register(
#     "math:GSM8K",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="/data/ljc/data/GSM-8k",
#     question_key="problem",
#     answer_key="answer",
# )

# register(
#     "math:Math12K",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="axon-rl/MATH-12k",
#     question_key="problem",
#     answer_key="answer",
# )

# register(
#     "math:Math8K-3to5",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="axon-rl/MATH-lvl3to5-8k",
#     question_key="problem",
#     answer_key="answer",
# )

# register(
#     "math:Orz57K",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="axon-rl/ORZ-57k",
#     question_key="problem",
#     answer_key="answer",
# )

# register(
#     "math:DeepScaleR40K",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="axon-rl/DeepScaleR-40K",
#     question_key="problem",
#     answer_key="answer",
# )

# register(
#     "math:Geometry3K",
#     "gem.envs.math_visual_env:MathVisualEnv",
#     dataset_name="axon-rl/geometry3k",
#     split="train",
#     image_key="images",
#     question_key="problem",
#     answer_key="answer",
# )


# # Register code dataset environments

# register(
#     "code:CodeContest",
#     "gem.envs.code_env:CodeEnv",
#     dataset_name="/netdisk/ljc/data/CodeContest",
#     split="train",
#     question_key="problem",
#     test_key="tests",
# )

# register(
#     "code:Taco8k",
#     "gem.envs.code_env:CodeEnv",
#     dataset_name="axon-rl/TACO-8k",
#     split="train",
#     question_key="problem",
#     test_key="tests",
# )

# register(
#     "code:PrimeIntellect15k",
#     "gem.envs.code_env:CodeEnv",
#     dataset_name="axon-rl/PrimeIntellect-15k",
#     split="train",
#     question_key="problem",
#     test_key="tests",
# )




# # Register qa dataset environments

# for i in [0, 1, 2, 3, 5]:
#     register(
#         f"logic:RuleTaker-d{i}",
#         "gem.envs.qa_env:QaEnv",
#         dataset_name=f"axon-rl/RuleTaker-d{i}-70k",
#         split="train",
#         extract_boxed=True,
#         question_key="question",
#         answer_key="answer",
#     )

# register(
#     "qa:NaturalQuestions",
#     "gem.envs.qa_env:QaEnv",
#     dataset_name="axon-rl/NaturalQuestions",
#     split="train",
#     question_key="problem",
#     answer_key="answer",
# )

# register(
#     "qa:HotpotQA",
#     "gem.envs.qa_env:QaEnv",
#     dataset_name="axon-rl/HotpotQA",
#     split="train",
#     question_key="problem",
#     answer_key="answer",
# )

# # Register datasets from ReasoningGym

# for name in rg.factory.DATASETS.keys():
#     register(
#         f"rg:{name}",
#         "gem.envs.reasoning_gym:ReasoningGymEnv",
#         name=name,
#         size=500,
#         seed=42,
#     )

# # Register evaluation datasets

# ## MATH500
# register(
#     "eval:MATH500",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="axon-rl/math-eval",
#     split="math",
#     question_key="problem",
#     answer_key="answer",
# )

# ## AMC
# register(
#     "eval:AMC",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="axon-rl/math-eval",
#     split="amc",
#     question_key="problem",
#     answer_key="answer",
# )

# ## OlympiadBench
# register(
#     "eval:OlympiadBench",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="axon-rl/math-eval",
#     split="olympiad_bench",
#     question_key="problem",
#     answer_key="answer",
# )

# ## Minerva
# register(
#     "eval:Minerva",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="axon-rl/math-eval",
#     split="minerva",
#     question_key="problem",
#     answer_key="answer",
# )

# ## AIME24
# register(
#     "eval:AIME24",
#     "gem.envs.math_env:MathEnv",
#     dataset_name="axon-rl/math-eval",
#     split="aime24",
#     question_key="problem",
#     answer_key="answer",
# )

# ## The test split of deepmind/code_contests, with merged test cases.
# ## QaOpen
# register(
#     "eval:QaOpen",
#     "gem.envs.qa_env:QaEnv",
#     dataset_name="google-research-datasets/nq_open",
#     split="validation",
#     question_key="question",
#     answer_key="answer",
# )

# ## The test split used in DeepResearcher, 512 questions per data_source
# #   data_source: 2wiki, popqa, tq, hotpotqa, Bamboogle, nq, musique
# data_names = [
#     ("2wiki", "2Wiki"),
#     ("popqa", "PopQA"),
#     ("tq", "TriviaQA"),
#     ("hotpotqa", "HotpotQA"),
#     ("bamboogle", "Bamboogle"),
#     ("nq", "NaturalQuestions"),
#     ("musique", "Musique"),
# ]
# for name, env_name in data_names:
#     register(
#         f"eval:{env_name}",
#         "gem.envs.qa_env:QaEnv",
#         dataset_name="axon-rl/search-eval",
#         split=name,
#         question_key="question",
#         answer_key="answer",
#     )


# Webshop
for obs_mode in ["html", "text", "text_rich"]:
    for split in ["train", "test"]:
        register(
            f"gui:webshop-{split}-{obs_mode}",
            "gem.envs.gui.webshop.webshop:WebshopEnv",
            observation_mode=obs_mode,
            max_turns=15,
            split=split,
            error_tolerance=15,
            format_error_reward=-0.1,
        )
# Webshop

# ============================================================
# WebArena - live-browser tasks, grouped by site (Map skipped)
# ============================================================
_webarena_entry = "gem.envs.gui.webarena.webarena_env:WebArenaEnv"
_webarena_config_dir = str(
    Path(__file__).resolve().parent / "gui/webarena/config_files"
)
_webarena_common_kwargs = dict(
    config_dir=_webarena_config_dir,
    observation_type="accessibility_tree",
    action_set_tag="id_accessibility_tree",
    max_steps=30,
    headless=True,
    current_viewport_only=True,
    sleep_after_execution=2.0,
    auto_login_on_reset=True,
    exclude_sites=("map",),
)

# Single-site envs use subset matching (clean single-site task sets).
for _wa_slug, _wa_sites in [
    ("shopping", ["shopping"]),
    ("shopping-admin", ["shopping_admin"]),
    ("gitlab", ["gitlab"]),
    ("reddit", ["reddit"]),
]:
    register(
        f"gui:webarena-{_wa_slug}",
        _webarena_entry,
        sites=_wa_sites,
        site_match_mode="subset",
        **_webarena_common_kwargs,
    )

# Wikipedia never appears as a standalone site; its non-map tasks are
# multi-site (gitlab+wikipedia). Use "contains" matching to capture them.
register(
    "gui:webarena-wikipedia",
    _webarena_entry,
    sites=["wikipedia"],
    site_match_mode="contains",
    **_webarena_common_kwargs,
)

# All non-map tasks (single- and multi-site).
register(
    "gui:webarena",
    _webarena_entry,
    sites=None,
    **_webarena_common_kwargs,
)

# Auto-register synthetic environments from gem/envs/synthetic/<env_name>/env_XXXX/
import os as _os
_synthetic_dir = _os.path.join(_os.path.dirname(__file__), "synthetic")
for _env_name in sorted(_os.listdir(_synthetic_dir)):
    _env_name_path = _os.path.join(_synthetic_dir, _env_name)
    if not _os.path.isdir(_env_name_path):
        continue
    for _env_subdir in sorted(_os.listdir(_env_name_path)):
        _env_subdir_path = _os.path.join(_env_name_path, _env_subdir)
        if not _os.path.isdir(_env_subdir_path):
            continue
        if not _os.path.isfile(_os.path.join(_env_subdir_path, "env.json")):
            continue
        _env_id = f"synthetic:{_env_name}:{_env_subdir}"
        register(
            _env_id,
            "gem.envs.synthetic.synthetic_env:SyntheticEnv",
            env_dir=_env_subdir_path,
        )

# Register DeepResearchBench environments
# Default models: gpt-4o for scoring, gpt-4o-mini for cleaning
register(
    "deepresearch:drb",
    "gem.envs.deepresearch.drb_env:DeepResearchBenchEnv",
    score_model_name="gpt-4o",
    clean_model_name="gpt-4o-mini",
)

register(
    "deepresearch:drb-zh",
    "gem.envs.deepresearch.drb_env:DeepResearchBenchEnv",
    language="zh",
    score_model_name="gpt-4o",
    clean_model_name="gpt-4o-mini",
)
