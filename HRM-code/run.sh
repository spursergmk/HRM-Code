#!/usr/bin/env bash
set -euo pipefail

stage="${1:-}"
case "$stage" in
  preflight|benchmarks|audit|baseline|smoke|train|evaluate|all) ;;
  *) echo "usage: $0 {preflight|benchmarks|audit|baseline|smoke|train|evaluate|all}" >&2; exit 2 ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config_file="${HRM_CODE_CONFIG:-$script_dir/config.env}"
if [[ ! -f "$config_file" ]]; then
  echo "missing $config_file; copy config.env.example to config.env and edit it" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$config_file"

: "${HRM_REPO:?}"
: "${HRM_TRAIN_DATA:?}"
: "${HRM_VALIDATION_DATA:?}"
: "${HRM_CLEAN_GLOB:?}"
: "${HRM_HF_MODEL:?}"
: "${HRM_CHECKPOINT_ROOT:?}"
: "${HRM_RESULTS:?}"
: "${HRM_BENCHMARK_SIGNATURES:?}"

mkdir -p "$HRM_RESULTS" "$HRM_CHECKPOINT_ROOT"

run_preflight() {
  python "$script_dir/preflight.py" \
    --repo "$HRM_REPO" \
    --train-data "$HRM_TRAIN_DATA" \
    --validation-data "$HRM_VALIDATION_DATA" \
    --base-model "$HRM_HF_MODEL" \
    --checkpoint-root "$HRM_CHECKPOINT_ROOT" \
    --min-free-gib "${HRM_MIN_FREE_GIB:-28}" \
    --global-batch-size "${HRM_GLOBAL_BATCH_SIZE:-32768}" \
    --milestone-tokens "${HRM_MILESTONE_TOKENS:-50000000,100000000}" \
    --require-gpu
}

run_benchmarks() {
  if [[ -s "$HRM_BENCHMARK_SIGNATURES" ]]; then
    echo "Benchmark signatures already exist: $HRM_BENCHMARK_SIGNATURES"
  else
    python "$script_dir/build_benchmark_signatures.py" --output "$HRM_BENCHMARK_SIGNATURES"
  fi
}

run_audit() {
  local waiver=()
  if [[ "${HRM_ALLOW_UNKNOWN_LICENSE:-0}" == "1" ]]; then
    waiver=(--allow-unknown-license)
  fi
  python "$script_dir/audit_dataset.py" \
    --clean-glob "$HRM_CLEAN_GLOB" \
    --train-ready "$HRM_TRAIN_DATA" \
    --validation-ready "$HRM_VALIDATION_DATA" \
    --benchmark-signatures "$HRM_BENCHMARK_SIGNATURES" \
    --output "$HRM_RESULTS/audit/d0_report.json" \
    --max-language-share "${HRM_MAX_LANGUAGE_SHARE:-0.60}" \
    --max-repository-share "${HRM_MAX_REPOSITORY_SHARE:-0.05}" \
    "${waiver[@]}"
}

export HRM_DATA_PATH="$HRM_VALIDATION_DATA"
export WANDB_MODE="${WANDB_MODE:-offline}"

run_baseline() {
  bash "$HRM_REPO/scripts/starcoder_pipeline/evaluate_validation.sh" \
    hf "$HRM_HF_MODEL" "$HRM_RESULTS/base_validation.json" "${HRM_EVAL_STEPS:-1000000000}"
}

run_smoke() {
  export HRM_DATA_PATH="$HRM_TRAIN_DATA"
  bash "$HRM_REPO/scripts/starcoder_pipeline/run_gpu_experiment.sh" \
    smoke1 \
    "global_batch_size=${HRM_GLOBAL_BATCH_SIZE:-32768}" \
    "micro_batch_size=${HRM_MICRO_BATCH_SIZE:-1024}" \
    "log_interval=1"
}

run_train() {
  export HRM_DATA_PATH="$HRM_TRAIN_DATA"
  local full_root="$HRM_CHECKPOINT_ROOT/full"
  if find "$full_root" -maxdepth 1 -type d \( -name 'fsdp2_epoch_*' -o -name 'fsdp2_tokens_*' \) -print -quit 2>/dev/null | grep -q .; then
    echo "checkpoint output already exists under $full_root; move/archive it before a fresh run" >&2
    exit 1
  fi
  local milestone_list="[${HRM_MILESTONE_TOKENS:-50000000,100000000}]"
  bash "$HRM_REPO/scripts/starcoder_pipeline/run_gpu_experiment.sh" \
    full \
    "global_batch_size=${HRM_GLOBAL_BATCH_SIZE:-32768}" \
    "micro_batch_size=${HRM_MICRO_BATCH_SIZE:-1024}" \
    "+milestone_tokens=$milestone_list" \
    "log_interval=${HRM_LOG_INTERVAL:-5}"
}

run_evaluate() {
  export HRM_DATA_PATH="$HRM_VALIDATION_DATA"
  local milestone_jsons=()
  local checkpoint
  while IFS= read -r checkpoint; do
    local requested
    requested="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["requested_milestone_tokens"])' "$checkpoint/hrm_code_checkpoint.json")"
    local output="$HRM_RESULTS/milestone_${requested}_validation.json"
    bash "$HRM_REPO/scripts/starcoder_pipeline/evaluate_validation.sh" \
      weights "$checkpoint" "$output" "${HRM_EVAL_STEPS:-1000000000}"
    milestone_jsons+=(--milestone "$output")
  done < <(find "$HRM_CHECKPOINT_ROOT/full" -maxdepth 1 -type d -name 'fsdp2_tokens_*' | sort)

  bash "$HRM_REPO/scripts/starcoder_pipeline/evaluate_validation.sh" \
    checkpoint "$HRM_CHECKPOINT_ROOT/full" "$HRM_RESULTS/final_validation.json" "${HRM_EVAL_STEPS:-1000000000}"
  python "$script_dir/compare_metrics.py" \
    --base "$HRM_RESULTS/base_validation.json" \
    --final "$HRM_RESULTS/final_validation.json" \
    "${milestone_jsons[@]}" \
    --output "$HRM_RESULTS/comparison.json"
  (
    cd "$HRM_CHECKPOINT_ROOT/full"
    find . -type f -print0 | sort -z | xargs -0 sha256sum
  ) > "$HRM_RESULTS/checkpoint_sha256.txt"
}

case "$stage" in
  preflight) run_preflight ;;
  benchmarks) run_benchmarks ;;
  audit) run_audit ;;
  baseline) run_baseline ;;
  smoke) run_smoke ;;
  train) run_train ;;
  evaluate) run_evaluate ;;
  all)
    run_preflight
    run_benchmarks
    run_audit
    run_baseline
    run_smoke
    run_train
    run_evaluate
    ;;
esac
