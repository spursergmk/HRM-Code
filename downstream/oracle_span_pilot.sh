#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="${HRM_DOWNSTREAM_CONFIG:-$repo_dir/downstream/config.env}"
# shellcheck disable=SC1090
source "$config"
# shellcheck disable=SC1091
source "$HRM_ENV/bin/activate"
cd "$HRM_REPO"
export PYTHONPATH="$HRM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false

root="$DOWNSTREAM_RESULTS/oracle_span_pilot"
mkdir -p "$root" "$ORACLE_CHECKPOINT_ROOT"
log="$root/pilot.log"
status="$root/status.tsv"
exec > >(tee -a "$log") 2>&1
exec 9>"$root/lock"
flock -n 9 || { echo "another oracle-span pilot is active" >&2; exit 1; }
record() { printf '%s\t%s\t%s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$1" "$2" | tee -a "$status"; }
trap 'code=$?; record pipeline "FAILED exit=$code line=$LINENO"; exit "$code"' ERR
stage() { local name="$1"; shift; record "$name" START; "$@"; record "$name" PASS; }
latest_epoch() { find "$1" -maxdepth 1 -type d -name 'fsdp2_epoch_*' | sort -V | tail -1; }
require_weights() {
  local weights
  weights="$(latest_epoch "$1")"
  [[ -f "$weights/.metadata" ]] || { echo "missing complete checkpoint below $1" >&2; return 1; }
  printf '%s\n' "$weights"
}
require_free() {
  local gib
  gib="$(df -Pk "$ORACLE_CHECKPOINT_ROOT" | awk 'NR==2 {printf "%.2f", $4/1024/1024}')"
  python -c 'import sys; raise SystemExit(0 if float(sys.argv[1]) >= 15 else 1)' "$gib" \
    || { echo "only $gib GiB free; oracle pilots require 15" >&2; return 1; }
}

if [[ ! -f "$ORACLE_DATA_ROOT/manifest.json" ]]; then
  stage build bash downstream/run.sh oracle-build
fi
stage prepare bash downstream/run.sh oracle-prepare
stage budget python posttraining/check_training_budget.py \
  --data "$ORACLE_READY_DATA" --epochs 1 --global-batch 16384 \
  --micro-batch 4096 --steps 50
stage disk require_free

export ORACLE_EVAL_DATA="$ORACLE_DATA_ROOT/dev.jsonl"
export EVAL_LABEL=oracle_frozen ORACLE_EVAL_LABEL=oracle_frozen
export EVAL_CHECKPOINT="$(dirname "$PATCH_START_WEIGHTS")" EVAL_WEIGHTS="$PATCH_START_WEIGHTS"
unset EVAL_EPOCH
if [[ ! -f "$DOWNSTREAM_RESULTS/oracle_span/oracle_frozen/summary.json" ]]; then
  stage eval_frozen bash downstream/run.sh oracle-eval
fi

candidate_args=()
for spec in low:3e-5 all:1e-5; do
  scope="${spec%%:*}"; lr="${spec##*:}"
  label="oracle_${scope}_50"
  checkpoint="$ORACLE_CHECKPOINT_ROOT/$label"
  summary="$DOWNSTREAM_RESULTS/oracle_span/$label/summary.json"
  if [[ ! -f "$summary" ]]; then
    if [[ ! -d "$checkpoint" ]]; then
      export PATCH_TRAIN_DATA="$ORACLE_READY_DATA" PATCH_CHECKPOINT_ROOT="$ORACLE_CHECKPOINT_ROOT"
      export PATCH_EPOCHS=1 PATCH_SCOPE="$scope" PATCH_LR="$lr"
      export PATCH_MAX_STEPS=50 PATCH_RUN_NAME="$label"
      export PATCH_CHECKPOINT_INTERVAL=1 PATCH_SAVE_OPTIMIZER_STATE=false
      stage "train_$label" bash downstream/run.sh patch-train
    fi
    export EVAL_LABEL="$label" ORACLE_EVAL_LABEL="$label"
    export EVAL_CHECKPOINT="$checkpoint" EVAL_WEIGHTS="$(require_weights "$checkpoint")"
    unset EVAL_EPOCH
    stage "eval_$label" bash downstream/run.sh oracle-eval
  fi
  candidate_args+=(--candidate "$label" "$summary")
done

stage compare python downstream/collect_oracle_pilot.py \
  --baseline "$DOWNSTREAM_RESULTS/oracle_span/oracle_frozen/summary.json" \
  "${candidate_args[@]}" --output "$root/comparison.json"
record pipeline COMPLETE
