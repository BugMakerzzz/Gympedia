#!/bin/bash
# Orchestrator: wait for image downloads, deploy the 5 sites, renew cookies,
# and run the GEM wrapper smoke test. Designed to run unattended in the
# background after downloads were launched.
#
# Usage: nohup bash run_full_deploy.sh [HOST] [IMG_DIR] > deploy.log 2>&1 &
set -uo pipefail

HOST="${1:-210.75.240.139}"
IMG_DIR="${2:-/data/ljc/webarena_images}"
WA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="/data/ljc/anaconda3/envs/webarena/bin/python"

cd "$WA_DIR"

# 1. Deploy (this also waits for downloads to finish).
bash deploy_webarena.sh "$HOST" "$IMG_DIR"

# 2. Export site URLs for cookie renewal + verify.
export SHOPPING="http://${HOST}:7770"
export SHOPPING_ADMIN="http://${HOST}:7780/admin"
export REDDIT="http://${HOST}:9999"
export GITLAB="http://${HOST}:8023"
export MAP="http://${HOST}:3000"
export WIKIPEDIA="http://${HOST}:8888/wikipedia_en_all_maxi_2022-05/A/User:The_other_Kiwix_guy/Landing"
export HOMEPAGE="PASS"
export PYTHONPATH="$WA_DIR"

# 3. Regenerate config files with the final HOST (in case it changed).
"$PY" scripts/generate_test_data.py

# 4. Renew login cookies (gitlab/shopping/shopping_admin/reddit).
echo "[deploy] renewing cookies..."
mkdir -p ./.auth
"$PY" browser_env/auto_login.py || echo "[deploy] WARNING: cookie renewal had errors"

# 5. Smoke test the GEM wrapper end-to-end.
echo "[deploy] running GEM wrapper verify..."
cd /data/ljc/code/Gympedia
"$PY" gem/envs/gui/webarena/verify_gem_webarena.py

echo "[deploy] ALL DONE"
