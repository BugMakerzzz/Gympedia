#!/usr/bin/env bash
# Reconstruct the vendored benchmark clones and (optionally) their conda envs.
#
# The Gympedia toolkit does NOT vendor the ~42G of benchmark repos. This script
# rebuilds them from gem/envs/benchmarks.lock.json (upstream URL + pinned
# commit), re-applies your code patches (integration/patches/), overlays your
# wrapper files (integration/overlays/), and can create the per-benchmark conda
# environments from integration/envs_requirements/.
#
# Usage:
#   bash setup_envs.sh                # clone + checkout + patch + overlay (all)
#   bash setup_envs.sh <cat/name> ... # only the given clones
#   WITH_CONDA=1 bash setup_envs.sh   # also create conda envs from requirements
#
# Requirements: git, python3 (for JSON), and conda if WITH_CONDA=1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENVS="$ROOT/gem/envs"
LOCK="$ENVS/benchmarks.lock.json"
PATCHES="$ROOT/integration/patches"
OVERLAYS="$ROOT/integration/overlays"
REQS="$ROOT/integration/envs_requirements"
CONDA_BIN="${GYMPEDIA_CONDA_BIN:-conda}"

[ -f "$LOCK" ] || { echo "missing $LOCK"; exit 1; }

# Which clones to process (args, or all keys in the lock file).
if [ "$#" -gt 0 ]; then
  TARGETS=("$@")
else
  mapfile -t TARGETS < <(python3 -c "import json;print('\n'.join(json.load(open('$LOCK')).keys()))")
fi

for rel in "${TARGETS[@]}"; do
  url=$(python3 -c "import json;print(json.load(open('$LOCK'))['$rel']['url'] or '')")
  commit=$(python3 -c "import json;d=json.load(open('$LOCK'))['$rel'];print(d['commit'] or '')")
  dest="$ENVS/$rel"
  slug="${rel//\//__}"

  if [ -z "$url" ]; then
    echo "!! $rel: no upstream URL in lock; reconstruct manually. skipping."
    continue
  fi

  echo "==> $rel  <-  $url"
  if [ ! -e "$dest/.git" ]; then
    mkdir -p "$(dirname "$dest")"
    git clone "$url" "$dest"
  fi
  if [ -n "$commit" ]; then
    git -C "$dest" fetch --all --tags || true
    git -C "$dest" checkout "$commit" || echo "   (could not checkout $commit; leaving default)"
  else
    echo "   (no pinned commit recorded; using default branch)"
  fi

  # Re-apply your tracked-file code patch, if present.
  if [ -f "$PATCHES/$slug.patch" ]; then
    echo "   applying patch $slug.patch"
    git -C "$dest" apply --reject "$PATCHES/$slug.patch" || \
      echo "   (patch did not apply cleanly; see .rej files)"
  fi

  # Overlay your wrapper/helper files.
  if [ -d "$OVERLAYS/$rel" ]; then
    echo "   overlaying wrappers"
    cp -rf "$OVERLAYS/$rel/." "$dest/"
  fi
done

if [ "${WITH_CONDA:-0}" = "1" ]; then
  echo "== Creating conda envs from $REQS =="
  for f in "$REQS"/*.txt; do
    [ -e "$f" ] || continue
    env="$(basename "$f" .txt)"
    echo "==> conda env: $env"
    "$CONDA_BIN" create -y -n "$env" python=3.10 || true
    "$CONDA_BIN" run -n "$env" pip install -r "$f" || \
      echo "   (some packages failed for $env; inspect $f)"
  done
fi

echo "Done. NOTE: datasets/model weights are NOT included; see README for the"
echo "paths each environment expects (search for GYMPEDIA_DATA_DIR / hardcoded paths)."
