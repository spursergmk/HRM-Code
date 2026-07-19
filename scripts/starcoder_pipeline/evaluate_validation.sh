#!/usr/bin/env bash
set -euo pipefail

kind="${1:-}"
source_path="${2:-}"
output_json="${3:-}"
steps="${4:-10}"

if [[ "$kind" != "hf" && "$kind" != "checkpoint" && "$kind" != "weights" ]]; then
  echo "usage: $0 {hf|checkpoint|weights} SOURCE OUTPUT_JSON [STEPS]" >&2
  exit 2
fi
if [[ -z "$source_path" || -z "$output_json" ]]; then
  echo "usage: $0 {hf|checkpoint|weights} SOURCE OUTPUT_JSON [STEPS]" >&2
  exit 2
fi

: "${HRM_REPO:?Set HRM_REPO to the HRM-Code checkout}"
: "${HRM_DATA_PATH:?Set HRM_DATA_PATH to a prepared held-out V1 dataset}"

common=(
  --config-name cfg_code_cpt
  "data.path=$HRM_DATA_PATH"
  "global_batch_size=1024"
  "micro_batch_size=1024"
  "+eval_only=true"
  "+eval_steps=$steps"
  "+metrics_output=$output_json"
  "+save_checkpoint=false"
  "+run_name=hrm-code-validation"
)

if [[ "$kind" == "hf" ]]; then
  test -f "$source_path/model.safetensors"
  initialization=("hf_weights_from=$source_path")
elif [[ "$kind" == "checkpoint" ]]; then
  test -d "$source_path"
  initialization=("hf_weights_from=null" "+resume_from=$source_path")
else
  test -d "$source_path"
  initialization=("hf_weights_from=null" "+weights_from=$source_path")
fi

cd "$HRM_REPO"
exec python -m torch.distributed.run --standalone --nproc_per_node=1 pretrain.py \
  "${common[@]}" \
  "${initialization[@]}"
