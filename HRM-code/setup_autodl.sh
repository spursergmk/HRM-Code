#!/usr/bin/env bash
set -euo pipefail

repo="${HRM_REPO:-/root/autodl-tmp/HRM-Text}"
venv="${HRM_VENV:-/root/autodl-tmp/hrm-code-env}"

test -f "$repo/requirements-autodl.txt"
if [[ ! -x "$venv/bin/python" ]]; then
  python -m venv --system-site-packages "$venv"
fi
"$venv/bin/python" -m pip install --upgrade pip
"$venv/bin/python" -m pip install -r "$repo/requirements-autodl.txt"
"$venv/bin/python" "$repo/scripts/starcoder_pipeline/check_gpu.py"

echo "Environment ready. Activate with: source $venv/bin/activate"

