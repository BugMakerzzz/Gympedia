#!/usr/bin/env python3
"""
从 extract_success_skills.py 生成的 success_analysis_N.md 文件中解析步骤序列，
通过 MapReduce 合并多个轨迹的步骤图，并在合并时将具体步骤抽象为高层节点。

Usage:
    # 单个环境
    python build_step_graph.py --env embodied:scienceworld-grow-fruit --model gpt-4o-mini

    # 只处理特定 episode
    python build_step_graph.py --env embodied:scienceworld-grow-fruit --model gpt-4o-mini --indices 0,3,4,5

    # 批量处理 skills/ 下所有环境
    python build_step_graph.py --all --model gpt-4o-mini

    # 批量处理，跳过已存在的（默认行为），或强制重跑
    python build_step_graph.py --all --model gpt-4o-mini --force
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tqdm import tqdm

from gem.utils.model import Model

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

MAP_SYSTEM_PROMPT = """\
You are an expert at abstracting task workflows into reusable step graphs.

You will receive several successful trajectories for the **same type of task**,
each expressed as an ordered list of concrete steps.

Your job: produce a single **abstract step graph** that captures the common
workflow pattern across all trajectories.

## Step 1 — Build nodes (ignore order completely)

Scan all trajectories and group steps by **semantic meaning alone**.
Two steps belong to the same node if they describe the same logical action,
regardless of where they appear in their respective trajectories.

- Generalize task-specific details to reusable concepts:
  - BAD:  "Navigate to bathroom and pick up the orange seed jar"
  - GOOD: "Acquire seeds"
- Aim for **5–8 nodes** total. Do not over-split.
- Label each node as a short verb-phrase, ≤5 words.

## Step 2 — Build edges (ignore trajectory order)

Add an edge A → B **only if A must causally complete before B can start**,
based on the nature of the actions themselves — not based on the order they
happened to appear in any trajectory.

- If two nodes are independent (either could run first, or they can run in
  parallel), do NOT add an edge between them.
- It is valid and expected for some nodes to have no edges to each other.

## Output format (strict JSON, no extra text)

```json
{
  "reasoning": "2–3 sentences on how you identified common patterns and abstracted them",
  "graph": {
    "nodes": [
      {"id": 1, "label": "<short verb-phrase>", "description": "<one sentence>"},
      ...
    ],
    "edges": [
      {"from": 1, "to": 2},
      ...
    ]
  }
}
```
"""

MERGE_SYSTEM_PROMPT = """\
You are an expert at merging abstract task-workflow graphs into a single
coherent graph.

You will receive several abstract step graphs (already partially generalized).
Your job: produce one unified graph that is **at least as abstract** as the
inputs — do NOT make nodes more specific during merging.

## Step 1 — Merge nodes (semantic equivalence only)

Group nodes across all input graphs by **semantic meaning alone**, ignoring
their position or ID in the original graphs. Two nodes should be merged if
they describe the same logical action, even if they appeared in different
positions across trajectories.

- Keep the most general label and description when merging.
- Aim for **5–8 nodes** total. Merge closely related nodes if needed.
- Do NOT make nodes more specific during merging.

## Step 2 — Rebuild edges (from trajectory evidence)

After merging nodes, infer edges from the ordering patterns across trajectories:

- Add an edge A → B if A **consistently appears before** B across the
  majority of trajectories — this indicates a likely causal dependency.
- If the relative order of two nodes **varies across trajectories** (A before
  B in some, B before A in others, or one absent), do NOT add an edge —
  they are likely independent.
- Prefer fewer edges over spurious ones.

## Output format (strict JSON, no extra text)

```json
{
  "reasoning": "1–2 sentences on how you merged the graphs",
  "graph": {
    "nodes": [
      {"id": 1, "label": "<short verb-phrase>", "description": "<one sentence>"},
      ...
    ],
    "edges": [
      {"from": 1, "to": 2},
      ...
    ]
  }
}
```
"""

# ---------------------------------------------------------------------------
# Parse success_analysis_N.md → linear graph
# ---------------------------------------------------------------------------

def parse_lean_solution_path(text: str, episode_index: int) -> dict[str, Any] | None:
    """Extract the Lean Solution Path from a success_analysis markdown file."""
    if "# Lean Solution Path" not in text:
        return None

    lean_section = text.split("# Lean Solution Path", 1)[1]
    # Cut off at Success Memory Items or end of file
    for marker in ("# Success Memory Item", "---"):
        if marker in lean_section:
            lean_section = lean_section.split(marker, 1)[0]

    steps = re.findall(
        r"## Step \d+: (.+?)\n(.*?)(?=## Step \d+:|$)",
        lean_section,
        re.DOTALL,
    )
    if not steps:
        return None

    nodes = []
    for i, (title, desc) in enumerate(steps, start=1):
        nodes.append({
            "id": i,
            "label": title.strip(),
            "description": desc.strip().replace("\n", " "),
        })

    edges = [{"from": i, "to": i + 1} for i in range(1, len(nodes))]

    return {
        "episode_index": episode_index,
        "nodes": nodes,
        "edges": edges,
    }


def load_episode_graphs(input_dir: Path, indices: set[int] | None = None) -> list[dict]:
    """Load and parse all success_analysis_N.md files in a directory."""
    graphs = []
    for md_file in sorted(input_dir.glob("success_analysis_*.md")):
        if md_file.stem.endswith("_prompt"):
            continue
        stem = md_file.stem.replace("success_analysis_", "")
        try:
            idx = int(stem)
        except ValueError:
            continue
        if indices is not None and idx not in indices:
            continue
        text = md_file.read_text(encoding="utf-8")
        graph = parse_lean_solution_path(text, idx)
        if graph:
            graphs.append(graph)
    return graphs


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def extract_graph_json(text: str) -> dict | None:
    """Robustly extract the 'graph' field from an LLM JSON response."""
    # Strip <think>...</think> blocks
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    stripped = text.strip()
    # Strip markdown code fences
    if stripped.startswith("```"):
        stripped = re.sub(r"^```\w*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped)
        stripped = stripped.strip()
    # Try direct parse
    for candidate in (stripped, re.search(r'\{.*\}', stripped, re.DOTALL)):
        raw = candidate if isinstance(candidate, str) else (candidate.group() if candidate else None)
        if raw is None:
            continue
        try:
            data = json.loads(raw)
            return data.get("graph")
        except json.JSONDecodeError:
            pass
    return None


def chunk_list(items: list, batch_size: int) -> list[list]:
    """Split a list into balanced batches."""
    total = len(items)
    if total == 0:
        return []
    if total <= batch_size:
        return [list(items)]
    n_full = total // batch_size
    remainder = total % batch_size
    batches = [list(items[i: i + batch_size]) for i in range(0, n_full * batch_size, batch_size)]
    if remainder == 0:
        return batches
    if remainder < batch_size / 2:
        for i, item in enumerate(items[n_full * batch_size:]):
            batches[i % len(batches)].append(item)
    else:
        batches.append(list(items[n_full * batch_size:]))
    return batches


def format_episodes_for_map(batch: list[dict], batch_idx: int, total: int) -> str:
    """Format a batch of episode graphs for the MAP prompt."""
    parts = [f"## Trajectory Batch {batch_idx + 1}/{total}", ""]
    for ep in batch:
        parts.append(f"### Episode {ep['episode_index']}")
        for node in ep["nodes"]:
            parts.append(f"- Step {node['id']}: **{node['label']}** — {node['description']}")
        parts.append("")
    return "\n".join(parts)


def format_subgraphs_for_merge(batch: list[dict], level: int, batch_idx: int, total: int) -> str:
    """Format a batch of sub-graphs for the MERGE prompt."""
    parts = [f"## Sub-graphs to Merge (Level {level}, Batch {batch_idx + 1}/{total})", ""]
    for i, graph in enumerate(batch, start=1):
        parts.append(f"### Sub-graph {i}")
        node_map = {n["id"]: n["label"] for n in graph.get("nodes", [])}
        for node in graph.get("nodes", []):
            parts.append(f"- Node {node['id']}: **{node['label']}** — {node.get('description', '')}")
        parts.append("Edges: " + ", ".join(
            f"{node_map.get(e['from'], e['from'])} → {node_map.get(e['to'], e['to'])}"
            for e in graph.get("edges", [])
        ))
        parts.append("")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# MapReduce
# ---------------------------------------------------------------------------

def run_map_phase(
    model: Any,
    episode_graphs: list[dict],
    batch_size: int,
    max_workers: int,
    intermediates_dir: Path | None,
) -> list[dict]:
    """MAP: each batch of episode graphs → one abstract sub-graph (parallel)."""
    batches = chunk_list(episode_graphs, batch_size)
    total = len(batches)
    results: list[dict | None] = [None] * total

    def _run_one(batch_idx: int, batch: list[dict]) -> tuple[int, dict | None]:
        user_message = format_episodes_for_map(batch, batch_idx, total)
        messages = [
            {"role": "system", "content": MAP_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        response = model.generate(messages)
        graph = extract_graph_json(response)

        if intermediates_dir is not None:
            p = intermediates_dir / f"map_batch_{batch_idx:04d}.md"
            p.write_text(
                f"# MAP Batch {batch_idx + 1}/{total}\n\n"
                f"## Prompt\n{user_message}\n\n## Response\n{response}",
                encoding="utf-8",
            )
        return batch_idx, graph

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_run_one, i, b): i for i, b in enumerate(batches)}
        with tqdm(total=len(futures), unit="batch", desc="MAP phase") as pbar:
            for future in as_completed(futures):
                batch_idx, graph = future.result()
                if graph:
                    results[batch_idx] = graph
                else:
                    tqdm.write(f"  MAP batch {batch_idx + 1}: failed to parse graph, skipping")
                pbar.update(1)

    return [g for g in results if g is not None]


def run_merge_phase(
    model: Any,
    subgraphs: list[dict],
    merge_batch_size: int,
    intermediates_dir: Path | None,
) -> dict:
    """MERGE: hierarchically merge sub-graphs until one remains."""
    current = list(subgraphs)
    level = 0

    while len(current) > 1:
        level += 1
        batches = chunk_list(current, merge_batch_size)
        next_round: list[dict] = []

        for batch_idx, batch in enumerate(batches):
            if len(batch) == 1:
                next_round.append(batch[0])
                continue

            user_message = format_subgraphs_for_merge(batch, level, batch_idx, len(batches))
            messages = [
                {"role": "system", "content": MERGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ]
            response = model.generate(messages)
            merged = extract_graph_json(response)

            if merged is None:
                # Fallback: keep the first sub-graph of this batch
                tqdm.write(f"  MERGE level {level}, batch {batch_idx + 1}: parse failed, using first sub-graph")
                merged = batch[0]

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

    return current[0] if current else {}


def build_graph(
    model: Any,
    episode_graphs: list[dict],
    batch_size: int,
    merge_batch_size: int,
    max_workers: int,
    intermediates_dir: Path | None,
) -> dict:
    """Full MapReduce pipeline: episode graphs → final abstract GRAPH.json."""
    print(f"\nMAP phase: {len(episode_graphs)} episodes, batch_size={batch_size}")
    subgraphs = run_map_phase(model, episode_graphs, batch_size, max_workers, intermediates_dir)
    print(f"MAP done: {len(subgraphs)} sub-graphs produced")

    if not subgraphs:
        return {}
    if len(subgraphs) == 1:
        return subgraphs[0]

    print(f"MERGE phase: merging {len(subgraphs)} sub-graphs")
    return run_merge_phase(model, subgraphs, merge_batch_size, intermediates_dir)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def graph_to_markdown(graph: dict) -> str:
    """Render the final graph as a readable markdown summary."""
    node_map = {n["id"]: n["label"] for n in graph.get("nodes", [])}
    lines = ["# Step Graph", "", "## Nodes", ""]
    for node in graph.get("nodes", []):
        lines.append(f"- **{node['id']}. {node['label']}**: {node.get('description', '')}")
    lines += ["", "## Edges", ""]
    for edge in graph.get("edges", []):
        src = node_map.get(edge["from"], str(edge["from"]))
        dst = node_map.get(edge["to"], str(edge["to"]))
        lines.append(f"- {src} → {dst}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Per-environment processing
# ---------------------------------------------------------------------------

def process_env(env_name: str, llm: Any, args: Any, root: Path) -> bool:
    """Process a single environment. Returns True if successful."""
    input_dir = root / "skills" / env_name
    output_dir = root / "graph" / env_name

    # Skip if GRAPH.json already exists and --force not set
    if not args.force and (output_dir / "GRAPH.json").exists():
        print(f"[{env_name}] skipped (GRAPH.json exists, use --force to rerun)")
        return True

    output_dir.mkdir(parents=True, exist_ok=True)

    indices = {int(x.strip()) for x in args.indices.split(",")} if args.indices else None

    print(f"\n{'='*60}")
    print(f"[{env_name}]")
    print(f"{'='*60}")

    # Phase 1: parse existing .md files (no LLM call needed)
    print(f"Loading episode graphs from: {input_dir}")
    episode_graphs = load_episode_graphs(input_dir, indices)
    print(f"Parsed {len(episode_graphs)} episode graphs")

    if not episode_graphs:
        print(f"[{env_name}] no episode graphs found, skipping")
        return False

    raw_path = output_dir / "parsed_episode_graphs.json"
    raw_path.write_text(json.dumps(episode_graphs, indent=2, ensure_ascii=False), encoding="utf-8")

    # Phase 2: MapReduce → abstract graph
    n = len(episode_graphs)
    batch_size = args.batch_size or max(1, math.ceil(n / args.target_map_batches))
    max_workers = args.max_workers or min(16, (os.cpu_count() or 1) * 4)
    print(f"batch_size={batch_size}, ~{math.ceil(n / batch_size)} MAP batches, max_workers={max_workers}")

    intermediates_dir: Path | None = None
    if args.save_intermediates:
        intermediates_dir = output_dir / "intermediates"
        intermediates_dir.mkdir(parents=True, exist_ok=True)

    final_graph = build_graph(
        llm,
        episode_graphs,
        batch_size=batch_size,
        merge_batch_size=args.merge_batch_size,
        max_workers=max_workers,
        intermediates_dir=intermediates_dir,
    )

    graph_json_path = output_dir / "GRAPH.json"
    graph_md_path = output_dir / "GRAPH.md"
    graph_json_path.write_text(json.dumps(final_graph, indent=2, ensure_ascii=False), encoding="utf-8")
    graph_md_path.write_text(graph_to_markdown(final_graph), encoding="utf-8")
    print(f"Done → {graph_json_path}")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build an abstract step graph from success_analysis_N.md files."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--env", help="Environment name (e.g. embodied:scienceworld-grow-fruit)")
    group.add_argument("--all", dest="all_envs", action="store_true", help="Process all environments under skills/")
    parser.add_argument("--model", default=None, help="LLM model name (default: OPENAI_MODEL env var)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=4000)
    parser.add_argument("--indices", default=None, help="Comma-separated episode indices (only used with --env)")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--target_map_batches", type=int, default=5)
    parser.add_argument("--merge_batch_size", type=int, default=4)
    parser.add_argument("--max_workers", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Rerun even if GRAPH.json already exists")
    parser.add_argument("--save_intermediates", action="store_true")
    args = parser.parse_args()

    model_name = args.model or os.getenv("OPENAI_MODEL")
    if not model_name:
        print("Error: --model or OPENAI_MODEL env var required", file=sys.stderr)
        sys.exit(1)

    llm = Model(
        config=SimpleNamespace(
            model_name=model_name,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=42,
        )
    )

    root = Path(__file__).parent

    if args.all_envs:
        skills_root = root / "skills"
        envs = sorted([p.name for p in skills_root.iterdir() if p.is_dir() and not p.name.lower().startswith("synthetic:")])
        print(f"Found {len(envs)} environments under {skills_root}")
        results = {"ok": [], "skipped": [], "failed": []}
        for env_name in envs:
            ok = process_env(env_name, llm, args, root)
            if ok:
                results["ok"].append(env_name)
            else:
                results["failed"].append(env_name)
        print(f"\n{'='*60}")
        print(f"Batch done: {len(results['ok'])} ok, {len(results['failed'])} failed")
        if results["failed"]:
            print("Failed:", results["failed"])
    else:
        process_env(args.env, llm, args, root)


if __name__ == "__main__":
    main()
