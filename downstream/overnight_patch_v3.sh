#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="${HRM_DOWNSTREAM_CONFIG:-$repo_dir/downstream/config.env}"
# shellcheck disable=SC1090
source "$config"
# shellcheck disable=SC1091
source "${HRM_ENV:?}/bin/activate"
cd "$HRM_REPO"
export PYTHONPATH="$HRM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false

root="$DOWNSTREAM_RESULTS/overnight_patch_v3"
mkdir -p "$root" "$PATCH_CHECKPOINT_ROOT"
log="$root/overnight.log"
status="$root/status.tsv"
exec > >(tee -a "$log") 2>&1
exec 9>"$root/lock"
flock -n 9 || { echo "another patch-v3 overnight runner is active" >&2; exit 1; }

record() { printf '%s\t%s\t%s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$1" "$2" | tee -a "$status"; }
trap 'code=$?; record pipeline "FAILED exit=$code line=$LINENO"; exit "$code"' ERR
stage() { local name="$1"; shift; record "$name" START; "$@"; record "$name" PASS; }

free_gib() { df -Pk "$PATCH_CHECKPOINT_ROOT" | awk 'NR==2 {printf "%.2f", $4/1024/1024}'; }
require_free() {
  local minimum="$1" current
  current="$(free_gib)"
  python -c 'import sys; raise SystemExit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' "$current" "$minimum" \
    || { echo "only ${current} GiB free; require ${minimum}" >&2; exit 1; }
}
latest_epoch() { find "$1" -maxdepth 1 -type d -name 'fsdp2_epoch_*' | sort -V | tail -1; }
checkpoint_weights() {
  local weights
  weights="$(latest_epoch "$1")"
  [[ -n "$weights" && -f "$weights/.metadata" ]] || {
    echo "no complete fsdp2_epoch_* checkpoint below $1" >&2
    return 1
  }
  printf '%s\n' "$weights"
}

strict_report="$root/data_validation.json"
stage data_validate python downstream/validate_patch_data.py \
  --data "$PATCH_DATA_ROOT" --output "$strict_report"

# Always rebuild the compact ready arrays from the validated JSONL. This avoids
# silently reusing V2 arrays left at the same path before the V3 rebuild.
stage prepare bash downstream/run.sh patch-prepare
stage budget python posttraining/check_training_budget.py \
  --data "$PATCH_READY_DATA" --epochs 1 --global-batch 16384 \
  --micro-batch 4096 --steps 281
stage disk_preflight require_free "${PATCH_OVERNIGHT_MIN_FREE_GIB:-18}"

export PATCH_EVAL_DATA="$PATCH_DATA_ROOT/dev.jsonl"
export EVAL_LABEL=v3_frozen_dev
export PATCH_EVAL_LABEL=v3_frozen_dev
export EVAL_CHECKPOINT="$(dirname "$PATCH_START_WEIGHTS")"
export EVAL_WEIGHTS="$PATCH_START_WEIGHTS"
unset EVAL_EPOCH
if [[ ! -f "$DOWNSTREAM_RESULTS/patch_proxy/v3_frozen_dev/summary.json" ]]; then
  stage frozen_dev bash downstream/run.sh patch-eval
fi

candidate_args=()
for lr in 1e-5 3e-5; do
  label="pilot_full_${lr}_v3"
  checkpoint="$PATCH_CHECKPOINT_ROOT/$label"
  summary="$DOWNSTREAM_RESULTS/patch_proxy/$label/summary.json"
  humaneval_manifest="$DOWNSTREAM_RESULTS/humaneval/$label/manifest.json"
  if [[ ! -f "$summary" ]]; then
    if [[ ! -d "$checkpoint" ]]; then
      require_free 12
      export PATCH_TRAIN_DATA="$PATCH_READY_DATA" PATCH_EPOCHS=1 PATCH_SCOPE=all
      export PATCH_LR="$lr" PATCH_MAX_STEPS=62 PATCH_RUN_NAME="$label"
      export PATCH_CHECKPOINT_INTERVAL=1 PATCH_SAVE_OPTIMIZER_STATE=false
      stage "train_$label" bash downstream/run.sh patch-train
    fi
    export EVAL_LABEL="$label" PATCH_EVAL_LABEL="$label"
    export EVAL_CHECKPOINT="$checkpoint" EVAL_WEIGHTS="$(checkpoint_weights "$checkpoint")"
    unset EVAL_EPOCH
    stage "patch_eval_$label" bash downstream/run.sh patch-eval
  fi
  if [[ ! -f "$humaneval_manifest" ]]; then
    [[ -d "$checkpoint" ]] || {
      echo "$label checkpoint was removed before HumanEval evidence was written" >&2
      exit 1
    }
    export EVAL_LABEL="$label" PATCH_EVAL_LABEL="$label"
    export EVAL_CHECKPOINT="$checkpoint" EVAL_WEIGHTS="$(checkpoint_weights "$checkpoint")"
    unset EVAL_EPOCH
    stage "humaneval_generate_$label" bash downstream/run.sh humaneval
  fi
  candidate_args+=(--candidate "$lr" "$summary")
  if [[ -d "$checkpoint" ]]; then
    stage "remove_$label" python posttraining/remove_ephemeral_checkpoint.py \
      --allowed-root "$PATCH_CHECKPOINT_ROOT" --target "$checkpoint" --evidence "$summary"
  fi
done

selection="$root/pilot_selection.json"
stage select python downstream/select_patch_pilot.py \
  --baseline "$DOWNSTREAM_RESULTS/patch_proxy/v3_frozen_dev/summary.json" \
  "${candidate_args[@]}" --output "$selection"
selected_lr="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_learning_rate"])' "$selection")"

main_label=patch_main_full_v3
main_checkpoint="$PATCH_CHECKPOINT_ROOT/$main_label"
export PATCH_TRAIN_DATA="$PATCH_READY_DATA" PATCH_EPOCHS=1 PATCH_SCOPE=all
export PATCH_LR="$selected_lr" PATCH_MAX_STEPS=281 PATCH_RUN_NAME="$main_label"
export PATCH_CHECKPOINT_INTERVAL=1 PATCH_SAVE_OPTIMIZER_STATE=false
if [[ ! -d "$main_checkpoint" ]]; then
  stage main_train bash downstream/run.sh patch-train
fi
export EVAL_LABEL="$main_label" PATCH_EVAL_LABEL="$main_label"
export EVAL_CHECKPOINT="$main_checkpoint" EVAL_WEIGHTS="$(checkpoint_weights "$main_checkpoint")"
unset EVAL_EPOCH
if [[ ! -f "$DOWNSTREAM_RESULTS/patch_proxy/$main_label/summary.json" ]]; then
  stage main_patch_dev bash downstream/run.sh patch-eval
fi
if [[ ! -f "$DOWNSTREAM_RESULTS/humaneval/$main_label/manifest.json" ]]; then
  stage main_humaneval_generate bash downstream/run.sh humaneval
fi
if [[ ! -f "$DOWNSTREAM_RESULTS/swebench/dev/$main_label/predictions.jsonl" ]]; then
  stage main_swe_dev bash downstream/run.sh swe-dev
fi
if [[ ! -f "$DOWNSTREAM_RESULTS/swebench/dev/$main_label/validation.json" ]]; then
  stage main_swe_validate bash downstream/run.sh validate-dev
fi

stage final_disk require_free 8
record pipeline COMPLETE
