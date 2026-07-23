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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false

mode="${1:-all}"
case "$mode" in generate|score|all) ;; *) echo "usage: $0 {generate|score|all}" >&2; exit 2 ;; esac

latest_epoch() {
  find "$1" -maxdepth 1 -type d -name 'fsdp2_epoch_*' | sort -V | tail -1
}

generate_one() {
  local label="$1" checkpoint="$2" epoch="$3" weights="$4"
  local output="$DOWNSTREAM_RESULTS/humaneval/$label"
  if [[ -f "$output/manifest.json" && -f "$output/samples.jsonl" ]]; then
    echo "[HumanEval] reuse generation: $label"
    return
  fi
  [[ ! -e "$output" ]] || {
    echo "incomplete HumanEval directory exists: $output" >&2
    return 1
  }
  export EVAL_LABEL="$label" EVAL_CHECKPOINT="$checkpoint"
  if [[ -n "$epoch" ]]; then export EVAL_EPOCH="$epoch"; else unset EVAL_EPOCH; fi
  if [[ -n "$weights" ]]; then export EVAL_WEIGHTS="$weights"; else unset EVAL_WEIGHTS; fi
  bash downstream/run.sh humaneval
}

cpt_root="${HUMANEVAL_CPT_ROOT:-/root/autodl-tmp/checkpoints/hrm-code/full}"
localization_root="${HUMANEVAL_LOCALIZATION_ROOT:-/root/autodl-tmp/checkpoints/hrm-code-posttraining}"
patch_root="${HUMANEVAL_PATCH_ROOT:-$PATCH_CHECKPOINT_ROOT/patch_main_full_v3}"
patch_weights="$(latest_epoch "$patch_root")"

labels=(hrm_code_cpt localization_low localization_full localization_high patch_main_full_v3)
checkpoints=(
  "$cpt_root"
  "$localization_root/main_low"
  "$localization_root/main_full"
  "$localization_root/main_high"
  "$patch_root"
)
epochs=(1 '' '' '' '')
weights=(
  ''
  "$localization_root/main_low/fsdp2_epoch_1"
  "$localization_root/main_full/fsdp2_epoch_1"
  "$localization_root/main_high/fsdp2_epoch_1"
  "$patch_weights"
)

for index in "${!labels[@]}"; do
  label="${labels[$index]}"
  if [[ "$mode" == generate || "$mode" == all ]]; then
    generate_one "$label" "${checkpoints[$index]}" "${epochs[$index]}" "${weights[$index]}"
  fi
done

if [[ "$mode" == score || "$mode" == all ]]; then
  bash downstream/score_humaneval_matrix.sh "$DOWNSTREAM_RESULTS/humaneval"
fi
