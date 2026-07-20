#!/usr/bin/env bash
set -euo pipefail

snapshot="${1:-}"
initial_step="${2:-}"
if [[ -z "$snapshot" || -z "$initial_step" ]]; then
  echo "usage: $0 WEIGHTS_SNAPSHOT INITIAL_STEP" >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config_file="${HRM_CODE_CONFIG:-$script_dir/config.env}"
if [[ ! -f "$config_file" ]]; then
  echo "missing $config_file" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$config_file"

: "${HRM_REPO:?}"
: "${HRM_TRAIN_DATA:?}"
: "${HRM_CHECKPOINT_ROOT:?}"

metadata="$snapshot/hrm_code_checkpoint.json"
test -f "$metadata"
test -f "$snapshot/.metadata"

python - "$metadata" "$initial_step" <<'PY'
import json
import sys

metadata = json.load(open(sys.argv[1]))
expected_step = int(sys.argv[2])
if metadata.get("kind") != "weights_only":
    raise SystemExit("recovery source is not a weights-only milestone")
if int(metadata.get("optimizer_step", -1)) != expected_step:
    raise SystemExit(
        f"metadata step {metadata.get('optimizer_step')} != requested {expected_step}"
    )
print(json.dumps(metadata, indent=2, sort_keys=True))
PY

output="$HRM_CHECKPOINT_ROOT/full"
if find "$output" -maxdepth 1 -type d -name 'fsdp2_epoch_*' -print -quit | grep -q .; then
  echo "final epoch checkpoint already exists under $output" >&2
  exit 1
fi

if [[ -f "$output/all_config.yaml" && ! -f "$output/all_config_pre_interruption.yaml" ]]; then
  cp "$output/all_config.yaml" "$output/all_config_pre_interruption.yaml"
fi

export WANDB_MODE="${WANDB_MODE:-offline}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

milestones="[${HRM_MILESTONE_TOKENS:-50000000,100000000}]"
cd "$HRM_REPO"
exec python -m torch.distributed.run --standalone --nproc_per_node=1 pretrain.py \
  --config-name cfg_code_cpt \
  "data.path=$HRM_TRAIN_DATA" \
  "hf_weights_from=null" \
  "+weights_from=$snapshot" \
  "+initial_step=$initial_step" \
  "+skip_data_steps=$initial_step" \
  "+optimizer_reset_warmup_steps=50" \
  "global_batch_size=${HRM_GLOBAL_BATCH_SIZE:-32768}" \
  "micro_batch_size=${HRM_MICRO_BATCH_SIZE:-1024}" \
  "+milestone_tokens=$milestones" \
  "+checkpoint_path=$output" \
  "+run_name=hrm-code-recovery-step-$initial_step" \
  "log_interval=${HRM_LOG_INTERVAL:-5}"

