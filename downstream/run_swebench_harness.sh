#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="${HRM_DOWNSTREAM_CONFIG:-$repo_dir/downstream/config.env}"
# shellcheck disable=SC1090
source "$config"
: "${SWE_BENCH_REPO:?}" "${DOWNSTREAM_ROOT:?}" "${SWE_LITE_DATASET:?}"
cd "$SWE_BENCH_REPO"

modal_args=()
[[ "${SWE_MODAL:-false}" == "true" ]] && modal_args+=(--modal true)
mode="${1:?}"
if [[ "$mode" == "gold-smoke" ]]; then
  instance_id="$(head -1 "$DOWNSTREAM_ROOT/swebench_lite_4k/dev_ids.txt")"
  python -m swebench.harness.run_evaluation \
    --dataset_name "$SWE_LITE_DATASET" --predictions_path gold \
    --max_workers 1 --instance_ids "$instance_id" \
    --run_id hrm-gold-smoke "${modal_args[@]}"
  exit 0
fi

split="$mode"
predictions="${2:?pass predictions JSONL}"
run_id="${3:?pass run ID}"
mapfile -t ids < "$DOWNSTREAM_ROOT/swebench_lite_4k/${split}_ids.txt"
python -m swebench.harness.run_evaluation \
  --dataset_name "$SWE_LITE_DATASET" \
  --predictions_path "$predictions" \
  --max_workers "${SWE_MAX_WORKERS:-1}" \
  --instance_ids "${ids[@]}" --run_id "$run_id" "${modal_args[@]}"
