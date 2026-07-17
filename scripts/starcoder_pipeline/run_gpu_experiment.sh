#!/usr/bin/env bash
set -euo pipefail

mode="${1:-}"
if [[ "$mode" != "smoke1" && "$mode" != "smoke10" && "$mode" != "full" ]]; then
  echo "usage: $0 {smoke1|smoke10|full}" >&2
  exit 2
fi
shift
extra_overrides=("$@")

: "${HRM_REPO:?Set HRM_REPO to the HRM-Text checkout}"
: "${HRM_DATA_PATH:?Set HRM_DATA_PATH to the prepared V1 dataset}"
: "${HRM_HF_MODEL:?Set HRM_HF_MODEL to the downloaded HRM-Text-1B directory}"
: "${HRM_CHECKPOINT_ROOT:?Set HRM_CHECKPOINT_ROOT to the output root}"

for required in \
  "$HRM_REPO/pretrain.py" \
  "$HRM_DATA_PATH/metadata.json" \
  "$HRM_DATA_PATH/tokens.npy" \
  "$HRM_HF_MODEL/model.safetensors"; do
  if [[ ! -e "$required" ]]; then
    echo "missing required path: $required" >&2
    exit 1
  fi
done

case "$mode" in
  smoke1) steps=("+max_steps=1" "+save_checkpoint=false") ;;
  smoke10) steps=("+max_steps=10" "+save_checkpoint=false") ;;
  full) steps=() ;;
esac

export WANDB_MODE="${WANDB_MODE:-offline}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

cd "$HRM_REPO"
exec python -m torch.distributed.run --standalone --nproc_per_node=1 pretrain.py \
  --config-name cfg_code_cpt \
  "data.path=$HRM_DATA_PATH" \
  "hf_weights_from=$HRM_HF_MODEL" \
  "+checkpoint_path=$HRM_CHECKPOINT_ROOT/$mode" \
  "+run_name=hrm-code-$mode" \
  "${steps[@]}" \
  "${extra_overrides[@]}"
