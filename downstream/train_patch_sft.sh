#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="${HRM_DOWNSTREAM_CONFIG:-$repo_dir/downstream/config.env}"
if [[ ! -f "$config" ]]; then
  echo "missing $config; copy downstream/config.env.example to downstream/config.env" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$config"
: "${HRM_REPO:?}" "${HRM_ENV:?}" "${PATCH_READY_DATA:?}"
: "${PATCH_CHECKPOINT_ROOT:?}" "${PATCH_START_WEIGHTS:?}"
: "${PATCH_RUN_NAME:?set PATCH_RUN_NAME}"
: "${PATCH_SCOPE:?set PATCH_SCOPE to low or all}"
: "${PATCH_LR:?set PATCH_LR}"
: "${PATCH_MAX_STEPS:?set PATCH_MAX_STEPS}"
train_data="${PATCH_TRAIN_DATA:-$PATCH_READY_DATA}"
train_epochs="${PATCH_EPOCHS:-1}"

case "$PATCH_SCOPE" in low|all) ;; *) echo "PATCH_SCOPE must be low or all" >&2; exit 2 ;; esac
output="$PATCH_CHECKPOINT_ROOT/$PATCH_RUN_NAME"
if [[ -e "$output" ]]; then
  echo "refusing to overwrite $output" >&2
  exit 1
fi
if [[ ! -f "$train_data/metadata.json" ]]; then
  echo "missing prepared dataset: $train_data/metadata.json" >&2
  exit 1
fi
if [[ ! -f "$PATCH_START_WEIGHTS/.metadata" ]]; then
  echo "missing DCP weights metadata: $PATCH_START_WEIGHTS/.metadata" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$HRM_ENV/bin/activate"
cd "$HRM_REPO"
export PYTHONPATH="$HRM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$PATCH_CHECKPOINT_ROOT" "${DOWNSTREAM_RESULTS:?}/patch_train"

python posttraining/check_training_budget.py \
  --data "$train_data" --epochs "$train_epochs" \
  --global-batch "${PATCH_GLOBAL_BATCH:-16384}" \
  --micro-batch "${PATCH_MICRO_BATCH:-4096}" \
  --steps "$PATCH_MAX_STEPS"

python -m torch.distributed.run --standalone --nproc_per_node=1 pretrain.py \
  --config-name cfg_posttrain_sft \
  "data.path=$train_data" \
  "weights_from=$PATCH_START_WEIGHTS" \
  "trainable_scope=$PATCH_SCOPE" \
  "global_batch_size=${PATCH_GLOBAL_BATCH:-16384}" \
  "micro_batch_size=${PATCH_MICRO_BATCH:-4096}" \
  "epochs=$train_epochs" \
  "lr=$PATCH_LR" \
  "lr_warmup_steps=${PATCH_WARMUP_STEPS:-20}" \
  "log_interval=${PATCH_LOG_INTERVAL:-5}" \
  "checkpoint_interval=${PATCH_CHECKPOINT_INTERVAL:-1}" \
  "save_optimizer_state=${PATCH_SAVE_OPTIMIZER_STATE:-true}" \
  "+seed=${SWE_SEED:-42}" \
  "+max_steps=$PATCH_MAX_STEPS" \
  "+milestone_tokens=[]" \
  "+checkpoint_path=$output" \
  "+project_name=HRM-Code-Patch-SFT" \
  "+run_name=$PATCH_RUN_NAME" \
  2>&1 | tee "${DOWNSTREAM_RESULTS}/patch_train/${PATCH_RUN_NAME}.log"
