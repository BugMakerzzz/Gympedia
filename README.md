<div align="center">

# 🌍 GymPedia

**An encyclopedia of agentic environments — 30+ benchmarks under one unified interface.**

[![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2606.12191)
[![Website](https://img.shields.io/badge/Website-2b6cb0?style=for-the-badge&logo=googlechrome&logoColor=white)](https://gympedia.github.io/)

</div>

## Overview

**GymPedia** is a catalog and integration layer for agentic LLM environments. It
brings together a large collection of existing agent benchmarks — spanning code,
tool use, GUI, embodied, deep research, and domain-specific tasks — and exposes
them through a single, consistent `gem.make(...)` interface so they can be
browsed, compared, and run the same way.

- 🗂️ **Unified catalog** of 30+ benchmarks with descriptions, tags, and attributes.
- 🔌 **One interface** for every environment via `gem.make("<category>:<env>")`.
- 🧩 **Reconstructable integrations**: each external benchmark is pinned by commit
  and layered with small patches + wrappers, so no large upstream clones are vendored.
- 🌐 **Interactive website** with a similarity network and per-environment detail
  pages: <https://gympedia.github.io/>.

## Installation & setup

The base package installs like any Python project; the individual benchmark
environments are reconstructed from pinned upstream commits plus the integration
assets in this repo.

See **[GYMPEDIA_SETUP.md](./GYMPEDIA_SETUP.md)** for the full guide, including:

- installing the core package,
- reconstructing benchmark environments with `setup_envs.sh`
  (`integration/benchmarks.lock.json` + `integration/patches` + `integration/overlays`),
- per-benchmark conda environments (`integration/envs_requirements/`),
- and the hardcoded absolute paths you need to configure for your machine.

Secret-bearing sources are shipped as sanitized `*.example` files
(e.g. `gem/utils/model.py.example`); copy them and provide credentials via
environment variables (`OPENAI_API_KEY`, `OPENAI_BASE_URL`).

## Usage

```python
import gem

# List all available environments
gem.print_envs()

# Make any catalogued environment through the same interface
env = gem.make("code:intercode-bash")

observation, info = env.reset()
while True:
    action = policy(observation)  # your LLM policy here
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

Browse the full environment list and their `gem.make` ids on the
[website](https://gympedia.github.io/).

## Repository layout

| Path | Contents |
| --- | --- |
| `gem/envs/` | Environment wrappers/adapters for every catalogued benchmark |
| `integration/benchmarks.lock.json` | Pinned upstream URL + commit for each external benchmark |
| `integration/patches/`, `integration/overlays/` | Minimal diffs and authored wrappers layered onto fresh clones |
| `integration/envs_requirements/` | Per-conda-env pip requirements |
| `integration/gen_release.py`, `gen_conda_reqs.py` | Regenerate the integration assets |
| `setup_envs.sh` | Reconstruct benchmark environments end to end |
| `GYMPEDIA_SETUP.md` | Setup, reconstruction, and porting guide |

## Citation

If you find GymPedia useful, please cite the paper:

```bibtex
@article{gympedia2026,
  title   = {GymPedia},
  journal = {arXiv preprint arXiv:2606.12191},
  year    = {2026},
  url     = {https://arxiv.org/pdf/2606.12191}
}
```
