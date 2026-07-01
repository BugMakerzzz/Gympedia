#!/usr/bin/env python3
"""
从 infer.py 生成的 JSON 结果中提取成功轨迹，并使用 LLM 分析提取 Success Memory Items。

Usage:
    python extract_success_skills.py \
        --input_json results/game:GuessTheNumber-v0-random/gemini-3-flash_100.json \
        --output_dir analysis/success_skills \
        --model gemini-3-flash

    # 分析所有成功的轨迹
    python extract_success_skills.py \
        --input_json results/game:GuessTheNumber-v0-random/gemini-3-flash_100.json \
        --output_dir analysis/success_skills \
        --model gemini-3-flash --all_success

    # 只分析特定的成功轨迹
    python extract_success_skills.py \
        --input_json results/game:GuessTheNumber-v0-random/gemini-3-flash_100.json \
        --output_dir analysis/success_skills \
        --model gemini-3-flash --indices 0,5,10

Environment variables:
    OPENAI_MODEL     - Model name (required if --model not given)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from types import SimpleNamespace
from tqdm import tqdm

import math

from gem.utils.model import Model

# 默认的 prompts（可以覆盖）
DEFAULT_SYSTEM_PROMPT = """# Role
You are an expert in AI agent trajectory analysis for task-solving agents.

# Mission
Given a successful agent chat log, produce two things:

1. **Lean Solution Path** — distill the minimal, clean sequence of reasoning and actions that actually led to the correct answer. Strip out all failed attempts, wrong turns, dead ends, and self-corrections. Keep only the steps that form the winning path.

2. **Success Memory Items** — extract generalizable lessons from the solution that could help an agent solve similar problems in the future.

Your analysis must be **evidence-driven**. Every step in the Lean Solution Path must be traceable to a concrete action or observation in the log.

# Context You Will Receive
You will be given:
- the agent's full chat log, which includes:
    - the task description (first user message)
    - the agent's reasoning, actions, and observations at each step
    - the final result confirming success

# Required Workflow

1. **Understand the task**
   - Read the task description from the first user message.
   - Identify the transformation or computation the agent was asked to perform.

2. **Identify the winning path**
   - Trace the sequence of steps that directly contributed to the correct solution.
   - Exclude: failed attempts, incorrect intermediate results that were later corrected, exploratory steps that turned out to be unnecessary, and retries of the same failed action.
   - Include: the minimal set of reasoning steps, actions, and observations needed to reproduce the correct result.

3. **Distill the Lean Solution Path**
   - Express the winning path as a compact, numbered sequence of steps.
   - Each step should be concrete and action-oriented.
   - The path should be short enough that a future agent could follow it directly without needing the original log.

4. **Extract Success Memory Items**
   - Identify the key insights, decisions, or strategies that were critical to the success.
   - Frame each insight as a generalizable lesson — not specific to this exact task, but applicable to a class of similar problems.

# Output Requirements

## Section 1: Lean Solution Path

Present the minimal action sequence that produced the correct answer, with all failed attempts removed.

Format:
```
# Lean Solution Path
    
## Overview
<1–2 sentences: what the task asked for and what approach solved it>

## Step 1: <Action title>
<Concrete description of what was done and what it produced>

## Step 2: <Action title>
<...>
```

- Keep step titles short and action-oriented.
- Include only steps that were necessary for the final correct answer.
- Do NOT include steps that were retried after failure unless the retry itself was the decisive action.

## Section 2: Success Memory Items

Generate a set of **Success Memory Items** capturing reusable strategies or insights.

Constraints:
- Generate **no more than 3** Success Memory Items.
- Each item must reflect a **generalizable insight** applicable to a class of similar tasks, not a task-specific detail.
- Ground each item in observable evidence from the log.

Output Format (STRICT):
```markdown
# Success Memory Item <i>

## Title
<Short descriptive title>

## Description
<One-sentence summary of the insight>

## Content
<1–3 sentences describing the strategy or insight and why it was effective>
```

Note: you **MUST** strictly put the success memory items in the above format.

## Important Perspective Constraints (MANDATORY)

- **NEVER mention or imply the existence of ground truth, gold examples, or expected answers.**
  - Write strictly from the perspective of the target agent.
  - The agent only had access to: task description, environment observations, and its own reasoning.

- **Do NOT fabricate steps.** Every step in the Lean Solution Path must correspond to a real action or decision visible in the log.

- **Do NOT include failed attempts in the Lean Solution Path**, even if they were informative. The path should represent only the minimal winning sequence.
"""

DEFAULT_USER_TEMPLATE = """Here is the target agent's task execution log. The task description is included in the first user message:

<agent_log>
{agent_log}
</agent_log>

Please analyze this log and produce:
1. A **Lean Solution Path** — the minimal, clean action sequence that led to the correct answer, with all failed attempts removed.
2. A set of **Success Memory Items** (at most 3) capturing generalizable strategies that could help solve similar problems in the future.

Follow the output format defined in the system prompt exactly.
"""


# ---------------------------------------------------------------------------
# JSON 读取与处理
# ---------------------------------------------------------------------------

def load_results(input_json: str) -> list[dict[str, Any]]:
    """加载轨迹 JSON 文件，支持 {"episodes": [...]} 和裸列表两种格式。"""
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("episodes", "results", "data"):
            if key in data and isinstance(data[key], list):
                return data[key]
        return [data]
    elif isinstance(data, list):
        return data
    else:
        raise ValueError(f"Unexpected JSON structure: {type(data)}")


def is_success(result: dict[str, Any], success_threshold: float = 0.9) -> bool:
    """判断一个 episode 是否成功，兼容 final_reward / total_reward / reward 字段。"""
    for key in ("final_reward", "total_reward", "reward"):
        val = result.get(key)
        if val is not None:
            return float(val) > success_threshold
    return False


def messages_to_text(messages: list[dict[str, Any]]) -> str:
    """
    将 messages 列表转换为可读文本。
    截取到最后一个 assistant 消息（不含其后的环境反馈）。
    """
    # 找到最后一个 assistant 消息的位置
    last_assistant_idx = -1
    for i, msg in enumerate(messages):
        if msg.get("role") == "assistant":
            last_assistant_idx = i

    if last_assistant_idx == -1:
        display_msgs = messages
    else:
        display_msgs = messages[: last_assistant_idx + 1]

    lines = []
    for i, msg in enumerate(display_msgs):
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(part.get("text", ""))
                else:
                    text_parts.append(str(part))
            content = "\n".join(text_parts)
        lines.append(f"[{i}] **{role.capitalize()}**:\n{content}")

    return "\n\n".join(lines)


def format_trajectory_as_log(result: dict[str, Any], index: int) -> str:
    """将一个 episode 的 messages 格式化为纯对话文本，发送给 LLM 分析。

    与 Trace2Skill 保持一致：只保留对话内容，不附加 RESULT 等元信息。
    （只分析成功轨迹，RESULT 标记无额外信息量。）
    """
    return messages_to_text(result.get("messages", []))


# ---------------------------------------------------------------------------
# LLM 分析
# ---------------------------------------------------------------------------

def analyze_trajectory(
    model: Model,
    system_prompt: str,
    user_template: str,
    trajectory_text: str,
) -> tuple[list[dict[str, str]], str]:
    """使用 LLM 分析一个成功轨迹。"""
    user_message = user_template.replace("{agent_log}", trajectory_text)
    input_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    output = model.generate(input_messages)
    return input_messages, output


def write_analysis_output(
    output_path: Path,
    index: int,
    result: dict[str, Any],
    analysis: str,
) -> None:
    """写入分析结果到文件。"""
    sections = [
        f"# Success Analysis - Episode {index}",
        "",
        "## Original Trajectory Info",
        f"- Reward: {result.get('reward', 'N/A')}",
        f"- Terminated: {result.get('terminated', 'N/A')}",
        f"- Truncated: {result.get('truncated', 'N/A')}",
        "",
        "---",
        "",
    ]

    sections.extend([
        "## LLM Analysis",
        "",
        analysis,
        "",
    ])
    
    output_path.write_text("\n".join(sections), encoding="utf-8")


def write_prompt_log(
    log_path: Path,
    input_messages: list[dict[str, str]],
    output_message: str,
) -> None:
    """Write a separate prompt+output markdown log (Trace2Skill compatible)."""
    sections = ["# Input", ""]
    for message in input_messages:
        sections.extend([f"## {message['role'].title()}", message["content"], ""])
    sections.extend(["# Output", "", output_message, ""])
    log_path.write_text("\n".join(sections), encoding="utf-8")

# ---------------------------------------------------------------------------
# Success Memory Items 提取
# ---------------------------------------------------------------------------

def parse_success_memory_items(analysis_text: str) -> list[dict[str, str]]:
    """
    从 LLM 分析结果中解析 Success Memory Items。
    
    返回列表，每个 item 包含:
    - title
    - description
    - content
    """
    items = []
    
    # 按 "# Success Memory Item" 分割
    parts = analysis_text.split("# Success Memory Item")
    
    for part in parts[1:]:  # 跳过第一个（在第一个 item 之前的部分）
        item = {}
        
        # 提取 Title
        title_match = part.split("## Title")
        if len(title_match) > 1:
            title_section = title_match[1].split("##")[0].strip()
            item["title"] = title_section
        
        # 提取 Description
        desc_match = part.split("## Description")
        if len(desc_match) > 1:
            desc_section = desc_match[1].split("##")[0].strip()
            item["description"] = desc_section
        
        # 提取 Content
        content_match = part.split("## Content")
        if len(content_match) > 1:
            content_section = content_match[1].split("#")[0].strip()
            item["content"] = content_section
        
        if item:
            items.append(item)
    
    return items


def collect_all_success_memory_items(output_dir: Path) -> list[dict[str, Any]]:
    """收集所有已分析的成功技能记录。"""
    records = []
    
    for analysis_file in sorted(output_dir.glob("success_analysis_*.md")):
        # Skip prompt logs (they include inputs and can break episode id parsing)
        if analysis_file.stem.endswith("_prompt"):
            continue
        content = analysis_file.read_text(encoding="utf-8")
        
        # 从文件名提取 index
        match = analysis_file.stem.replace("success_analysis_", "")
        try:
            index = int(match)
        except ValueError:
            index = match
        
        items = parse_success_memory_items(content)
        
        if items:
            records.append({
                "episode_index": index,
                "file": str(analysis_file),
                "success_memory_items": items,
            })
    
    return records


# ---------------------------------------------------------------------------
# Phase 2: MapReduce Skill Building
# ---------------------------------------------------------------------------

MAP_SKILL_SYSTEM_PROMPT = """\
You are a skill editor that builds reusable skill documentation for AI agents.

You will be given:
1. The current skill document (may be empty at the start)
2. A batch of Success Memory Items extracted from successful agent trajectories

Your job: propose concrete skill content additions or improvements that capture the
generalizable strategies demonstrated by these successes.

Focus on patterns that apply across similar tasks, not task-specific details.

Output ONLY a JSON object (no extra text):
```json
{
  "reasoning": "2-3 sentences on what patterns you see and what skill additions address them",
  "skill_addition": "Proposed markdown content (use ## headers for sections)"
}
```\
"""

MERGE_SKILL_SYSTEM_PROMPT = """\
You are a skill editor that merges multiple skill document proposals into one coherent skill.

You will be given:
1. The current skill document (may be empty)
2. Multiple skill content proposals

Your job: produce a single, coherent, well-organized skill document.
- Deduplicate overlapping insights, keeping the most specific/actionable version
- Group related strategies into logical sections with ## headers
- Remove contradictions, keeping the most broadly applicable guidance
- Keep the document concise (under 400 lines)

Output ONLY a JSON object (no extra text):
```json
{
  "reasoning": "1-2 sentences on how you merged the proposals",
  "skill_content": "Complete merged skill document in markdown"
}
```\
"""


def _extract_json_field(text: str, field: str, fallback: str = "") -> str:
    """Extract a field from an LLM JSON response, with fallback to raw text."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```\w*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped)
        stripped = stripped.strip()
    try:
        data = json.loads(stripped)
        return data.get(field, fallback)
    except json.JSONDecodeError:
        pass
    match = re.search(r'\{.*\}', stripped, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            return data.get(field, fallback)
        except json.JSONDecodeError:
            pass
    return fallback


def chunk_list(items: list, batch_size: int) -> list[list]:
    """Split a list into balanced batches (from Trace2Skill)."""
    total = len(items)
    if total == 0:
        return []
    if total <= batch_size:
        return [list(items)]
    n_full = total // batch_size
    remainder = total % batch_size
    if remainder == 0:
        return [list(items[i: i + batch_size]) for i in range(0, total, batch_size)]
    batches = [
        list(items[i: i + batch_size])
        for i in range(0, n_full * batch_size, batch_size)
    ]
    if remainder < batch_size / 2:
        for i, item in enumerate(items[n_full * batch_size:]):
            batches[i % len(batches)].append(item)
    else:
        batches.append(list(items[n_full * batch_size:]))
    return batches


def format_records_for_map_prompt(
    records: list[dict], batch_idx: int, total_batches: int
) -> str:
    """Format success records for the MAP phase prompt."""
    parts = [f"## Success Analysis Records (Batch {batch_idx + 1}/{total_batches})", ""]
    for record in records:
        instance_id = record.get("episode_index", record.get("instance_id", "?"))
        parts.append(f"### Episode {instance_id}")
        items = record.get("success_memory_items", record.get("items", []))
        for item in items:
            title = item.get("title", "Untitled")
            description = item.get("description", "")
            content = item.get("content", "")
            parts.append(f"**{title}**")
            if description:
                parts.append(f"*{description}*")
            if content:
                parts.append(content)
            parts.append("")
    return "\n".join(parts)


def run_map_phase(
    model: Any,
    skill_seed: str,
    records: list[dict],
    batch_size: int = 5,
    max_workers: int = 4,
    intermediates_dir: Path | None = None,
) -> list[str]:
    """MAP phase: each batch of records → a skill addition proposal (parallel)."""
    batches = chunk_list(records, batch_size)
    total = len(batches)
    proposals: list[str | None] = [None] * total

    def _run_one(batch_idx: int, batch: list[dict]) -> tuple[int, str]:
        user_parts: list[str] = []
        if skill_seed.strip():
            user_parts.append("## Current Skill Document\n")
            user_parts.append(f"```markdown\n{skill_seed}\n```\n")
        else:
            user_parts.append("## Current Skill Document\n(empty — building from scratch)\n")
        user_parts.append(format_records_for_map_prompt(batch, batch_idx, total))
        user_message = "\n".join(user_parts)

        messages = [
            {"role": "system", "content": MAP_SKILL_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        response = model.generate(messages)
        addition = _extract_json_field(response, "skill_addition", fallback=response)

        if intermediates_dir is not None:
            p = intermediates_dir / f"map_batch_{batch_idx:04d}.md"
            p.write_text(
                f"# MAP Batch {batch_idx + 1}/{total}\n\n"
                f"## Prompt\n{user_message}\n\n## Response\n{response}",
                encoding="utf-8",
            )
        return batch_idx, addition

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_run_one, i, batch): i
            for i, batch in enumerate(batches)
        }
        with tqdm(total=len(futures), unit="batch", desc="Phase 2 MAP") as pbar:
            for future in as_completed(futures):
                batch_idx, addition = future.result()
                proposals[batch_idx] = addition
                tqdm.write(f"  MAP batch {batch_idx + 1}/{total}: done")
                pbar.update(1)

    return [p for p in proposals if p is not None]


def run_merge_phase(
    model: Any,
    skill_seed: str,
    proposals: list[str],
    merge_batch_size: int = 5,
    intermediates_dir: Path | None = None,
) -> str:
    """MERGE phase: hierarchically merge proposals until one remains."""
    current = list(proposals)
    level = 0

    while len(current) > 1:
        level += 1
        batches = chunk_list(current, merge_batch_size)
        next_round: list[str] = []

        for batch_idx, batch in enumerate(batches):
            if len(batch) == 1:
                next_round.append(batch[0])
                continue

            user_parts: list[str] = []
            if skill_seed.strip():
                user_parts.append("## Original Skill Document\n")
                user_parts.append(f"```markdown\n{skill_seed}\n```\n")
            user_parts.append(
                f"## Skill Proposals to Merge"
                f" (Level {level}, Batch {batch_idx + 1}/{len(batches)})\n"
            )
            for i, proposal in enumerate(batch):
                user_parts.append(f"### Proposal {i + 1}")
                user_parts.append(proposal)
                user_parts.append("")

            user_message = "\n".join(user_parts)
            messages = [
                {"role": "system", "content": MERGE_SKILL_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ]
            response = model.generate(messages)
            merged = _extract_json_field(response, "skill_content", fallback=response)

            if intermediates_dir is not None:
                p = intermediates_dir / f"merge_level{level}_batch_{batch_idx:04d}.md"
                p.write_text(
                    f"# MERGE Level {level}, Batch {batch_idx + 1}\n\n"
                    f"## Prompt\n{user_message}\n\n## Response\n{response}",
                    encoding="utf-8",
                )

            next_round.append(merged)
            print(f"  MERGE level {level}, batch {batch_idx + 1}/{len(batches)}: done")

        current = next_round

    return current[0] if current else ""


def build_skill_from_records(
    model: Any,
    records: list[dict],
    skill_seed: str = "",
    batch_size: int = 5,
    merge_batch_size: int = 5,
    max_workers: int = 4,
    intermediates_dir: Path | None = None,
) -> str:
    """Orchestrate the full MapReduce pipeline: success records → SKILL.md content."""
    if not records:
        return skill_seed

    print(f"\nPhase 2: Building skill from {len(records)} success records")
    print(f"  batch_size={batch_size}, merge_batch_size={merge_batch_size}, max_workers={max_workers}")
    print("-" * 60)

    proposals = run_map_phase(
        model, skill_seed, records,
        batch_size=batch_size,
        max_workers=max_workers,
        intermediates_dir=intermediates_dir,
    )
    print(f"MAP phase done: {len(proposals)} proposals produced")

    if not proposals:
        return skill_seed
    if len(proposals) == 1:
        return proposals[0]

    print(f"MERGE phase: merging {len(proposals)} proposals")
    return run_merge_phase(
        model, skill_seed, proposals,
        merge_batch_size=merge_batch_size,
        intermediates_dir=intermediates_dir,
    )


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="从 infer.py 的 JSON 结果中提取成功轨迹并分析技能。"
    )
    parser.add_argument(
        "--input_json",
        required=True,
        help="Path to infer.py 生成的 JSON 结果文件",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to save per-episode analysis reports",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="LLM model name (default: OPENAI_MODEL env var)",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature")
    parser.add_argument("--max_tokens", type=int, default=10000, help="Max tokens for analysis generation")
    parser.add_argument(
        "--system_prompt",
        default=None,
        help="Path to system prompt file (default: use built-in prompt)",
    )
    parser.add_argument(
        "--user_template",
        default=None,
        help="Path to user template file (default: use built-in template)",
    )
    parser.add_argument(
        "--generation_config",
        default=None,
        help="Generation config as a JSON string or path to a JSON file",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed merged into generation config",
    )
    parser.add_argument(
        "--indices",
        default=None,
        help="Comma-separated episode indices to analyze (default: all success)",
    )
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=None,
        help="Only consider the first N episodes (before success filtering, default: all)",
    )
    parser.add_argument(
        "--sample_episodes",
        type=int,
        default=None,
        help="Randomly sample N episodes (before success filtering). "
             "Overrides --max_episodes if both are set.",
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=42,
        help="Random seed for --sample_episodes (default: 42)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-analyze episodes even if output files already exist",
    )
    parser.add_argument(
        "--all_success",
        action="store_true",
        help="Analyze all successful episodes (default: True if no --indices specified)",
    )
    parser.add_argument(
        "--success_threshold",
        type=float,
        default=0.5,
        help="Threshold for considering an episode successful (default: 0.5)",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=None,
        help="Max parallel LLM calls (default: min(32, cpu_count * 4))",
    )
    parser.add_argument(
        "--save_trajectory",
        action="store_true",
        help="Also save the formatted trajectory text for each episode",
    )

    # Phase 2: MapReduce skill building
    parser.add_argument(
        "--skill_output",
        default=None,
        help="Path to write final SKILL.md (default: {output_dir}/SKILL.md)",
    )
    parser.add_argument(
        "--skill_seed",
        default=None,
        help="Path to an existing skill markdown to use as starting point (default: empty)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Success records per MAP phase LLM call. Overrides --target_map_batches if set.",
    )
    parser.add_argument(
        "--target_map_batches",
        type=int,
        default=10,
        help="Target number of MAP batches (default: 10). batch_size is computed as "
             "ceil(n_success / target_map_batches). Ignored if --batch_size is set.",
    )
    parser.add_argument(
        "--merge_batch_size",
        type=int,
        default=5,
        help="Proposals per MERGE phase LLM call (default: 5)",
    )
    parser.add_argument(
        "--skip_evolution",
        action="store_true",
        help="Skip Phase 2 (MapReduce skill building), only run per-trajectory analysis",
    )
    parser.add_argument(
        "--save_intermediates",
        action="store_true",
        help="Save MAP/MERGE intermediate artifacts to {output_dir}/intermediates/",
    )

    args = parser.parse_args()
    
    # 解析 generation config
    generation_config = {}
    if args.generation_config:
        if os.path.isfile(args.generation_config):
            with open(args.generation_config, "r", encoding="utf-8") as f:
                generation_config = json.load(f)
        else:
            generation_config = json.loads(args.generation_config)
    # 按 infer.py 的调用方式：温度/最大 tokens/seed 由 CLI 控制（generation_config 仅用于兼容旧用法）
    if args.temperature is not None:
        generation_config["temperature"] = args.temperature
    if args.max_tokens is not None:
        generation_config["max_tokens"] = args.max_tokens
    if args.seed is not None:
        generation_config["seed"] = args.seed
    
    # 加载 prompts
    if args.system_prompt:
        system_prompt = Path(args.system_prompt).read_text(encoding="utf-8")
    else:
        system_prompt = DEFAULT_SYSTEM_PROMPT
    
    if args.user_template:
        user_template = Path(args.user_template).read_text(encoding="utf-8")
    else:
        user_template = DEFAULT_USER_TEMPLATE
    
    # 初始化 Model（与 infer.py 保持一致）
    model = args.model or os.getenv("OPENAI_MODEL")
    if not model:
        print("Error: model must be specified via --model or OPENAI_MODEL env var", file=sys.stderr)
        sys.exit(1)

    llm = Model(
        config=SimpleNamespace(
            model_name=model,
            temperature=float(generation_config.get("temperature", 0.0)),
            max_tokens=int(generation_config.get("max_tokens", args.max_tokens)),
            seed=int(generation_config.get("seed", args.seed if args.seed is not None else 42)),
        )
    )
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    skill_output = Path(args.skill_output) if args.skill_output else output_dir / "SKILL.md"
    parsed_json_path = output_dir / "parsed_success_records.json"
    max_workers = args.max_workers or min(32, (os.cpu_count() or 1) * 4)

    # ------------------------------------------------------------------
    # 检查是否可以跳过 Phase 1，直接用现有 parsed_success_records.json
    # ------------------------------------------------------------------
    existing_records: list[dict] = []
    if parsed_json_path.exists():
        try:
            existing_records = json.loads(parsed_json_path.read_text(encoding="utf-8"))
        except Exception:
            existing_records = []

    if existing_records:
        print(f"Found existing parsed records ({len(existing_records)}) — skipping Phase 1.")
        all_records = existing_records
    else:
        # ------------------------------------------------------------------
        # Phase 1: 逐条轨迹分析 → Success Memory Items
        # ------------------------------------------------------------------
        # 加载结果
        print(f"Loading results from: {args.input_json}")
        results = load_results(args.input_json)
        print(f"Total episodes: {len(results)}")

        if args.sample_episodes is not None:
            import random
            rng = random.Random(args.sample_seed)
            k = min(args.sample_episodes, len(results))
            results = rng.sample(results, k)
            print(f"Randomly sampled {k} episodes (seed={args.sample_seed})")
        elif args.max_episodes is not None:
            results = results[: args.max_episodes]
            print(f"Capped to first {args.max_episodes} episodes: {len(results)}")

        # 筛选成功轨迹（排除环境名以 "syn" 开头的）
        def _should_include(r: dict) -> bool:
            # 硬编码：排除 syn 开头的环境
            env_id = r.get("env_id") or r.get("env", "")
            if env_id and str(env_id).lower().startswith("syn"):
                return False
            return is_success(r, args.success_threshold)

        if args.indices:
            requested_indices = {int(x.strip()) for x in args.indices.split(",")}
            selected_results = [
                (i, results[i]) for i in requested_indices
                if 0 <= i < len(results) and _should_include(results[i])
            ]
        else:
            selected_results = [
                (i, r) for i, r in enumerate(results)
                if _should_include(r)
            ]

        if not selected_results:
            print("No successful episodes found to analyze.", file=sys.stderr)
            sys.exit(1)

        print(f"Successful episodes to analyze: {len(selected_results)}")

        # 分离已完成的和待处理的任务（强制重跑已存在的空文件）
        # parsed_success_records.json 为空说明上次跑坏了，强制重新分析
        force_rerun = args.force or parsed_json_path.exists()
        tasks = []
        skipped = 0
        for index, result in selected_results:
            out_path = output_dir / f"success_analysis_{index}.md"
            if out_path.exists() and not force_rerun:
                skipped += 1
            else:
                tasks.append((index, result, out_path))

        print(f"Skipped (exists): {skipped}")
        print(f"To analyze: {len(tasks)}")
        print("-" * 60)

        if tasks:
            def run_one(index: int, result: dict, out_path: Path) -> str:
                trajectory_text = format_trajectory_as_log(result, index)
                if args.save_trajectory:
                    traj_path = output_dir / f"trajectory_{index}.txt"
                    traj_path.write_text(trajectory_text, encoding="utf-8")
                input_messages, analysis = analyze_trajectory(
                    llm, system_prompt, user_template, trajectory_text
                )
                write_analysis_output(out_path, index, result, analysis)
                prompt_path = output_dir / f"success_analysis_{index}_prompt.md"
                write_prompt_log(prompt_path, input_messages, analysis)
                return str(out_path)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(run_one, index, result, out_path): index
                    for index, result, out_path in tasks
                }
                with tqdm(total=len(futures), unit="episode", desc="Analyzing") as pbar:
                    for future in as_completed(futures):
                        index = futures[future]
                        try:
                            out_path = future.result()
                            tqdm.write(f"Episode {index}: done -> {out_path}")
                        except Exception as exc:
                            tqdm.write(f"Episode {index}: ERROR: {exc}")
                        finally:
                            pbar.update(1)

        # 收集并保存所有成功技能记录
        print("\nCollecting all success memory items...")
        all_records = collect_all_success_memory_items(output_dir)
        parsed_json_path.write_text(
            json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Success records with memory items: {len(all_records)} -> {parsed_json_path}")

        if not all_records:
            print("\nNo parseable success records — skipping Phase 2.")
            return

    # ------------------------------------------------------------------
    # Phase 2: MapReduce skill building
    # ------------------------------------------------------------------
    if args.skip_evolution:
        print("\nPhase 2 skipped (--skip_evolution).")
        return

    if not all_records:
        print("\nNo success records found — skipping Phase 2.")
        return

    skill_seed = ""
    if args.skill_seed:
        skill_seed = Path(args.skill_seed).read_text(encoding="utf-8")

    # 自动计算 batch_size
    n_success = len(all_records)
    if args.batch_size is not None:
        batch_size = args.batch_size
    else:
        batch_size = max(1, math.ceil(n_success / args.target_map_batches))
    print(f"Success records: {n_success}, batch_size: {batch_size} "
          f"→ ~{math.ceil(n_success / batch_size)} MAP batches")

    intermediates_dir: Path | None = None
    if args.save_intermediates:
        intermediates_dir = output_dir / "intermediates"
        intermediates_dir.mkdir(parents=True, exist_ok=True)
        print(f"Intermediates will be saved to: {intermediates_dir}")

    skill_content = build_skill_from_records(
        llm,
        all_records,
        skill_seed=skill_seed,
        batch_size=batch_size,
        merge_batch_size=args.merge_batch_size,
        max_workers=max_workers,
        intermediates_dir=intermediates_dir,
    )

    skill_output = Path(args.skill_output) if args.skill_output else output_dir / "SKILL.md"
    skill_output.write_text(skill_content, encoding="utf-8")
    print(f"\nPhase 2 done. Skill written to: {skill_output}")


if __name__ == "__main__":
    main()
