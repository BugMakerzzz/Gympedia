# Gympedia toolkit — setup & reconstruction

This repo publishes the Gympedia gem framework and the per-benchmark **wrapper
layer** (the `*_env.py` adapters registered in
[`gem/envs/__init__.py`](gem/envs/__init__.py)). To keep the repo small, the
~42 GB of upstream benchmark repositories are **not** vendored — they are
reconstructed on demand.

## 1. Install the framework

```bash
pip install -e .
# API access: create the model config from the template and set your key
cp gem/utils/model.py.example gem/utils/model.py
export OPENAI_API_KEY=sk-...            # your key
export OPENAI_BASE_URL=...              # optional gateway
```

`gem/utils/model.py` is gitignored on purpose (it previously held a secret).

## 2. Reconstruct benchmark environments

Each benchmark under `gem/envs/<category>/<name>` is a pinned clone of a public
repo. The recipe lives in [`gem/envs/benchmarks.lock.json`](gem/envs/benchmarks.lock.json)
(`url` + `commit`), your code edits in `integration/patches/`, and your wrapper
files in `integration/overlays/`.

```bash
# clone + checkout pinned commit + apply patches + overlay wrappers (all)
bash setup_envs.sh
# or only some:
bash setup_envs.sh code/intercode tool/tau_bench
# also create the conda envs from integration/envs_requirements/:
WITH_CONDA=1 GYMPEDIA_CONDA_BIN=/path/to/conda bash setup_envs.sh
```

Known gaps (reconstruct manually if you need them):
- `code/mbpp`: no pinned commit was recorded in the source checkout.
- `tool/bfcl`, `tool/DAMO-ConvAI`: local edits were data-dominated and the code
  patch was skipped; re-clone at the pinned commit and re-apply your changes.

## 3. Per-environment conda dependencies

The benchmark envs each need their own conda env. `integration/envs_requirements/<env>.txt`
lists the **benchmark-specific** packages (computed as the env's `pip freeze`
minus the anaconda `base` set, with non-portable `@ file://`/editable lines
removed). env-id → conda-env mapping (user-verified):

| category | env ids | conda env |
|---|---|---|
| code | `intercode-*` | `intercode` |
| code | `swebench-verified` | `swe-bench` |
| code | `terminal-bench*` | `terminal-bench` |
| code | `kernelbench-level{1-4}` | `kernel-bench` |
| code | `mbpp` | `gem` |
| tool | `bfcl-*` | `BFCL` |
| tool | `tau-bench-*` | `tau-bench` |
| tool | `apibank-*` | `apibank` |
| tool | `toolbench-g{1,2,3}` | `toolbench` |
| domain | `dsbench-*` | `dsbench` |
| domain | `stockbench` | `stockbench` |
| domain | `sciagentgym` | `sciagentgym` |
| domain | `natural-plan-*` | `natural-plan` |
| domain | `travelplanner` | `travelplanner` |
| domain | `clawgym-bench` | `clawgym` |
| domain | `scienceagentbench*` | `sci-agent` (internal exec: `testbed`/`sci-agent-eval`) |
| domain | `agentclinic-*` | `gem` |
| deepresearch | `conflicts` | `conflicts` |
| deepresearch | `gaia`,`simpleqa`,`hle`,`BrowseComp` | `gem-research` |
| deepresearch | `drb`,`drb-zh` | `deep_research_bench` |
| deepresearch | `deepresearch-9k` | `dr9k` |
| gui | `mind2web-*` | `mind2web` |
| gui | `miniwob-*` | `miniwob` |
| gui | `webshop-*` | `webshop` |
| gui | `webarena*` | `webarena` |
| game / synthetic | pure-python, in-process | `gem` |

## 4. Machine-specific paths to change (datasets not included)

`gem/envs/__init__.py` and some wrappers hardcode absolute paths from the
original machine. Datasets/weights are NOT shipped; edit these to your layout
before running the corresponding env:

- `code:swebench-verified` → `/data/ljc/data/SWE-bench_Verified/data/test-00000-of-00001.parquet`
- `domain:travelplanner` → `/data/ljc/data/TravelPlanner` and `conda_bin=/data/ljc/anaconda3/bin/conda`
- `domain:natural-plan-*` → `/data/ljc/data/NaturalPlan`
- `domain:scienceagentbench*` → `/data/ljc/data/ScienceAgentBench` (+ `ScienceAgentBench.csv`), `~/data/ScienceAgentBench`
- `deepresearch:conflicts` → `/data/ljc/data/Conflicts`
- `deepresearch:deepresearch-9k` → `/data/ljc/data/DeepResearch9K`
- `deepresearch:gaia` → `/data/ljc/data/GAIA`
- `deepresearch:simpleqa` → `/mnt/userdata/ljc/data/SimpleQA`
- `deepresearch:BrowseComp` → `/data/ljc/data/browse_comp`
- `deepresearch:hle` → `/mnt/userdata/ljc/data/hle`
- `embodied:alfworld` → `config_path=.../gem/envs/embodied/alfworld/configs/eval_config.yaml`
- `gui:mind2web-*` → `data_path=.../gem/envs/gui/Mind2Web/data`
- `gui:miniwob-*` → `chromedriver_path=~/chromedriver-linux64`
- `tool:toolbench-g*` → `.../gem/envs/tool/ToolBench/data/...`
- `tool:apibank-*` → `.../gem/envs/tool/apibank/lv1-lv2-samples/...`

Tip: `grep -rnE "/data/ljc|/mnt/userdata|/netdisk" gem/` to find any remaining
absolute paths.
