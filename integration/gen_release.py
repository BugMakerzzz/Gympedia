#!/usr/bin/env python3
"""Generate release reconstruction assets for the Gympedia toolkit repo.

For every vendored benchmark clone under gem/envs/<cat>/<name> (a nested git
repo) this produces, WITHOUT modifying the clones:
  - benchmarks.lock.json : { "<cat>/<name>": {"url":..., "commit":...} }
  - integration/patches/<cat>__<name>.patch : `git diff HEAD` (your edits to
    upstream tracked files), only when non-empty
  - integration/overlays/<cat>/<name>/... : your untracked-but-authored files
    inside the clone (code/text only, size-capped, data excluded)

Run from the repo root:  python integration/gen_release.py
"""
import json
import os
import re
import subprocess
from pathlib import Path

# Redact hardcoded credentials from generated patches/overlays. Keep the edit
# format-agnostic (valid in .py/.yaml/.json/.sh): blank the API key value while
# leaving its surrounding quotes, and swap the private gateway host for the
# public OpenAI endpoint. Users supply real values via env vars at runtime.
_SECRET_SUBS = [
    (re.compile(r'sk-[A-Za-z0-9_\-]{16,}'), ''),
    (re.compile(r'api\.gpt\.ge/v1/?'), 'api.openai.com/v1/'),
]


def scrub(text):
    for rx, repl in _SECRET_SUBS:
        text = rx.sub(repl, text)
    return text

REPO = Path(__file__).resolve().parent.parent
ENVS = REPO / "gem" / "envs"
INTEG = REPO / "integration"
PATCHES = INTEG / "patches"
OVERLAYS = INTEG / "overlays"
LOCK = ENVS / "benchmarks.lock.json"

# Nested git-repo clones (from inventory). OWNCODE dirs are published directly.
CLONES = [
    "code/intercode", "code/KernelBench", "code/mbpp", "code/SWE_bench",
    "code/SWE-smith", "code/terminal_bench",
    "deepresearch/deep_research_bench", "deepresearch/hle",
    "deepresearch/ReportBench", "deepresearch/SIGIR2026_DeepResearch-R1",
    "domain/agentclinic", "domain/clawgym_bench", "domain/DSBench",
    "domain/MedAgentBench", "domain/mle_bench", "domain/SciAgentGYM",
    "domain/ScienceAgentBench", "domain/stockbench",
    "embodied/alfred", "embodied/alfworld", "embodied/ScienceWorld",
    "gui/Mind2Web", "gui/miniwob_plusplus", "gui/OSWorld", "gui/webarena",
    "tool/bfcl", "tool/DAMO-ConvAI", "tool/tau2-bench", "tool/tau_bench",
    "tool/ToolBench",
]

# Overlay inclusion rules: authored source code ONLY (the wrappers), no data.
KEEP_EXT = {".py", ".sh"}
MAX_BYTES = 256 * 1024
# Only diff code/config paths (never data) and cap the resulting patch size.
PATCH_PATHSPECS = ["*.py", "*.sh", "*.yaml", "*.yml", "*.cfg", "*.toml",
                   "*.ini", "Dockerfile*", "*.dockerfile", "Makefile"]
PATCH_MAX_BYTES = 300 * 1024
SKIP_DIR_PARTS = {"__pycache__", ".ipynb_checkpoints", "results", "result",
                  "data", "datasets", "dataset", "outputs", "output", "logs",
                  "log", "historical_trajectories", "pred_programs", "cache",
                  "checkpoints", "wandb", "trajs", "trajectories"}


def git(clone, *args):
    return subprocess.run(["git", "-C", str(ENVS / clone), *args],
                          capture_output=True, text=True)


def want(rel_path, size):
    p = Path(rel_path)
    if set(p.parts[:-1]) & SKIP_DIR_PARTS:
        return False
    if p.suffix.lower() not in KEEP_EXT:
        return False
    if size > MAX_BYTES:
        return False
    # Only your adaptation layer: wrapper files (*_env.py) at any depth, or
    # top-level authored scripts. Deep untracked upstream package trees
    # (e.g. bfcl_eval/**) are excluded to avoid redistributing benchmark code.
    return p.name.endswith("_env.py") or len(p.parts) == 1


def main():
    PATCHES.mkdir(parents=True, exist_ok=True)
    OVERLAYS.mkdir(parents=True, exist_ok=True)
    lock = {}
    summary = []
    for clone in CLONES:
        cdir = ENVS / clone
        if not (cdir / ".git").exists():
            summary.append(f"SKIP (not a clone): {clone}")
            continue
        url = git(clone, "config", "--get", "remote.origin.url").stdout.strip()
        commit = git(clone, "rev-parse", "HEAD").stdout.strip()
        if not commit or commit == "HEAD":
            commit = None  # unborn/detached; note in README, reconstruct manually
        lock[clone] = {"url": url or None, "commit": commit}

        # code-only patch of tracked modifications, size-capped
        diff = git(clone, "diff", "HEAD", "--", *PATCH_PATHSPECS).stdout
        n_patch = "skip"
        if diff.strip():
            if len(diff.encode("utf-8")) <= PATCH_MAX_BYTES:
                slug = clone.replace("/", "__")
                (PATCHES / f"{slug}.patch").write_text(scrub(diff),
                                                       encoding="utf-8")
                n_patch = diff.count("\ndiff --git ") + (1 if diff.startswith("diff --git ") else 0)
            else:
                n_patch = "TOO_BIG(skipped)"

        # overlays: untracked authored files
        others = git(clone, "ls-files", "--others",
                     "--exclude-standard").stdout.splitlines()
        n_over = 0
        for rel in others:
            src = cdir / rel
            try:
                size = src.stat().st_size
            except OSError:
                continue
            if not want(rel, size):
                continue
            dst = OVERLAYS / clone / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                dst.write_text(scrub(src.read_text(encoding="utf-8")),
                               encoding="utf-8")
            except UnicodeDecodeError:
                dst.write_bytes(src.read_bytes())
            n_over += 1
        summary.append(f"{clone}: url={'ok' if url else 'MISSING'} "
                       f"commit={(commit[:8] if commit else 'NONE')} "
                       f"patch~{n_patch} overlays={n_over}")

    LOCK.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"Wrote {LOCK.relative_to(REPO)} ({len(lock)} clones)")
    print(f"Patches -> {PATCHES.relative_to(REPO)}")
    print(f"Overlays -> {OVERLAYS.relative_to(REPO)}")
    print("-" * 60)
    print("\n".join(summary))


if __name__ == "__main__":
    main()
