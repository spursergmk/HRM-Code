#!/usr/bin/env bash
set -euo pipefail

stage="${1:-}"
case "$stage" in
  preflight|inspect|build|prepare|frozen|unit|smoke|overfit|pilot-low|pilot-full|pilot-high|pilot|main-low|main-full|main-high|main|compare) ;;
  *)
    echo "usage: $0 {preflight|inspect|build|prepare|frozen|unit|smoke|overfit|pilot-low|pilot-full|pilot-high|pilot|main-low|main-full|main-high|main|compare}" >&2
    exit 2
    ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config_file="${HRM_POSTTRAIN_CONFIG:-$script_dir/config.env}"
if [[ ! -f "$config_file" ]]; then
  echo "missing $config_file; copy config.env.example to config.env" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$config_file"

: "${HRM_REPO:?}"
: "${HRM_ENV:?}"
: "${HRM_TOKENIZER:?}"
: "${HRM_BASE_CHECKPOINT:?}"
: "${HRM_BASE_EPOCH:?}"
: "${HRM_BASE_WEIGHTS:?}"
: "${HRM_CODE_VALIDATION:?}"
: "${POST_DATA_ROOT:?}"
: "${POST_READY_DATA:?}"
: "${POST_CHECKPOINT_ROOT:?}"
: "${POST_RESULTS:?}"
: "${POST_DATASET:?}"
: "${POST_REVISION:?}"

# shellcheck disable=SC1091
source "$HRM_ENV/bin/activate"
cd "$HRM_REPO"
export PYTHONPATH="$HRM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_ENDPOINT="${POST_HF_ENDPOINT_OVERRIDE:-${HF_ENDPOINT:-https://hf-mirror.com}}"
mkdir -p "$POST_CHECKPOINT_ROOT" "$POST_RESULTS"

ceil_steps() {
  python -c 'import sys; n=int(sys.argv[1]); b=int(sys.argv[2]); print((n+b-1)//b)' "$1" "$2"
}

scope_label() {
  [[ "$1" == "all" ]] && echo "full" || echo "$1"
}

latest_epoch_dir() {
  find "$1" -maxdepth 1 -type d -name 'fsdp2_epoch_*' | sort -V | tail -1
}

run_preflight() {
  python "$script_dir/preflight.py" \
    --repo "$HRM_REPO" \
    --tokenizer "$HRM_TOKENIZER" \
    --base-checkpoint "$HRM_BASE_CHECKPOINT" \
    --base-epoch "$HRM_BASE_EPOCH" \
    --base-weights "$HRM_BASE_WEIGHTS" \
    --validation-data "$HRM_CODE_VALIDATION" \
    --artifact-root "$POST_CHECKPOINT_ROOT" \
    --min-free-gib "${POST_MIN_FREE_GIB:-18}" \
    --require-gpu
}

build_jsonl() {
  local output="$1"
  shift
  python "$script_dir/build_localization_data.py" \
    --dataset "$POST_DATASET" \
    --revision "$POST_REVISION" \
    --source-split "${POST_SOURCE_SPLIT:-train}" \
    --tokenizer "$HRM_TOKENIZER" \
    --output "$output" \
    --max-total-tokens "${POST_MAX_CONTEXT:-4096}" \
    --generation-reserve "${POST_MAX_GENERATION:-128}" \
    --dev-ratio "${POST_DEV_RATIO:-0.10}" \
    --seed "${POST_SEED:-42}" \
    "$@"
}

run_inspect() {
  # Early termination of a streaming Hugging Face iterator can leave an HTTP
  # prefetch thread alive during Python shutdown. Non-streaming mode is used
  # only for the bounded inspection stage; the full build consumes its stream.
  build_jsonl "${POST_DATA_ROOT}_inspection" --max-accepted 20 --no-streaming
  echo "Inspect: ${POST_DATA_ROOT}_inspection/inspection.jsonl"
}

run_build() {
  build_jsonl "$POST_DATA_ROOT"
  python -m json.tool "$POST_DATA_ROOT/manifest.json"
  python "$script_dir/validate_localization_data.py" \
    --data "$POST_DATA_ROOT" \
    --minimum-train-tokens "${POST_MAIN_TOKENS:-5000000}" \
    --minimum-dev 50 \
    --minimum-control 10
}

run_prepare() {
  if [[ -e "$POST_READY_DATA/metadata.json" ]]; then
    echo "refusing to overwrite prepared data: $POST_READY_DATA" >&2
    exit 1
  fi
  mkdir -p "$POST_READY_DATA"
  python scripts/prepare_sft_data.py \
    --train "$POST_DATA_ROOT/train.jsonl" \
    --tokenizer "$HRM_TOKENIZER" \
    --output "$POST_READY_DATA" \
    --epochs 1 \
    --seed "${POST_SEED:-42}" \
    --context-size 4097
  python scripts/starcoder_pipeline/verify_hrm_data.py "$POST_READY_DATA" --epochs 1
}

run_eval() {
  local checkpoint="$1"
  local output="$2"
  shift 2
  python "$script_dir/evaluate_localization.py" \
    --checkpoint "$checkpoint" \
    --conditions-dir "$POST_DATA_ROOT/eval_conditions" \
    --output "$output" \
    --max-context "${POST_MAX_CONTEXT:-4096}" \
    --max-generation "${POST_MAX_GENERATION:-128}" \
    --batch-size "${POST_EVAL_BATCH:-2}" \
    --seed "${POST_SEED:-42}" \
    "$@"
}

run_frozen() {
  run_eval "$HRM_BASE_CHECKPOINT" "$POST_RESULTS/eval/frozen" --epoch "$HRM_BASE_EPOCH"
  export HRM_DATA_PATH="$HRM_CODE_VALIDATION"
  bash scripts/starcoder_pipeline/evaluate_validation.sh \
    weights "$HRM_BASE_WEIGHTS" "$POST_RESULTS/eval/frozen/code_retention.json" 1000000000
}

run_train() {
  local run_name="$1"
  local scope="$2"
  local learning_rate="$3"
  local max_steps="$4"
  local data_path="$5"
  local epochs="$6"
  local milestones="$7"
  local output="$8"
  local log_interval="${9:-5}"
  if find "$output" -maxdepth 1 -type d -name 'fsdp2_*' -print -quit 2>/dev/null | grep -q .; then
    echo "checkpoint already exists: $output" >&2
    exit 1
  fi
  python "$script_dir/check_training_budget.py" \
    --data "$data_path" --epochs "$epochs" \
    --global-batch "${POST_GLOBAL_BATCH:-16384}" \
    --micro-batch "${POST_MICRO_BATCH:-4096}" \
    --steps "$max_steps"
  mkdir -p "$output"
  python -m torch.distributed.run --standalone --nproc_per_node=1 pretrain.py \
    --config-name cfg_posttrain_sft \
    "data.path=$data_path" \
    "weights_from=$HRM_BASE_WEIGHTS" \
    "trainable_scope=$scope" \
    "global_batch_size=${POST_GLOBAL_BATCH:-16384}" \
    "micro_batch_size=${POST_MICRO_BATCH:-4096}" \
    "epochs=$epochs" \
    "lr=$learning_rate" \
    "lr_warmup_steps=${POST_WARMUP_STEPS:-20}" \
    "log_interval=$log_interval" \
    "+seed=${POST_SEED:-42}" \
    "+max_steps=$max_steps" \
    "+milestone_tokens=$milestones" \
    "+checkpoint_path=$output" \
    "+project_name=HRM-Code-Posttraining" \
    "+run_name=$run_name"
}

archive_run_metadata() {
  local checkpoint="$1"
  local output="$2"
  mkdir -p "$output/run_metadata"
  for name in all_config.yaml train_metadata.yaml trainable_scope.json run_summary.json; do
    [[ -f "$checkpoint/$name" ]] && cp "$checkpoint/$name" "$output/run_metadata/$name"
  done
  git rev-parse HEAD > "$output/run_metadata/git_commit.txt"
  sha256sum "$POST_DATA_ROOT/manifest.json" > "$output/run_metadata/dataset_manifest.sha256"
}

check_scope() {
  local checkpoint="$1"
  local scope="$2"
  local output="$3"
  python "$script_dir/check_frozen_weights.py" \
    --base "$HRM_BASE_CHECKPOINT" \
    --base-epoch "$HRM_BASE_EPOCH" \
    --adapted "$checkpoint" \
    --scope "$scope" \
    --output "$output"
}

remove_ephemeral() {
  local allowed_root="$1"
  local target="$2"
  local evidence="$3"
  if [[ "${POST_KEEP_EPHEMERAL:-0}" == "0" ]]; then
    python "$script_dir/remove_ephemeral_checkpoint.py" \
      --allowed-root "$allowed_root" --target "$target" --evidence "$evidence"
  fi
}

run_unit() {
  python -m unittest discover -s posttraining/tests -v
}

run_smoke_scope() {
  local scope="$1"
  local label
  label="$(scope_label "$scope")"
  local checkpoint="$POST_CHECKPOINT_ROOT/ephemeral/smoke_$label"
  local result="$POST_RESULTS/smoke/$label"
  run_train "smoke-$label" "$scope" 1e-5 2 "$POST_READY_DATA" 1 '[]' "$checkpoint" 1
  archive_run_metadata "$checkpoint" "$result"
  run_eval "$checkpoint" "$result/eval" --conditions clean --max-instances 4
  check_scope "$checkpoint" "$scope" "$result/frozen_weight_check.json"
  remove_ephemeral "$POST_CHECKPOINT_ROOT/ephemeral" "$checkpoint" "$result/eval/all_conditions.json"
}

run_smoke() {
  run_smoke_scope low
  run_smoke_scope all
  run_smoke_scope high
}

run_overfit() {
  local subset="$POST_DATA_ROOT/overfit16"
  local ready="${POST_READY_DATA}_overfit16"
  local checkpoint="$POST_CHECKPOINT_ROOT/ephemeral/overfit16_low"
  local result="$POST_RESULTS/overfit16"
  python "$script_dir/make_subset.py" --input "$POST_DATA_ROOT/train.jsonl" --output "$subset" --count 16
  python scripts/prepare_sft_data.py \
    --train "$subset/train.jsonl" --tokenizer "$HRM_TOKENIZER" \
    --output "$ready" --epochs 20 --seed "${POST_SEED:-42}" --context-size 4097
  python "$script_dir/evaluate_localization.py" \
    --checkpoint "$HRM_BASE_CHECKPOINT" --epoch "$HRM_BASE_EPOCH" \
    --conditions-dir "$subset/eval_conditions" --conditions clean \
    --output "$result/before" --max-instances 16 \
    --max-context 4096 --max-generation "${POST_MAX_GENERATION:-128}" \
    --batch-size "${POST_EVAL_BATCH:-2}"
  POST_GLOBAL_BATCH=4096 POST_MICRO_BATCH=4096 POST_WARMUP_STEPS=5 \
    run_train overfit16-low low 3e-5 50 "$ready" 20 '[]' "$checkpoint" 1
  archive_run_metadata "$checkpoint" "$result"
  python "$script_dir/evaluate_localization.py" \
    --checkpoint "$checkpoint" --conditions-dir "$subset/eval_conditions" \
    --conditions clean --output "$result/after" --max-instances 16 \
    --max-context 4096 --max-generation "${POST_MAX_GENERATION:-128}" \
    --batch-size "${POST_EVAL_BATCH:-2}"
  python "$script_dir/check_overfit.py" \
    --before "$result/before/clean_summary.json" \
    --after "$result/after/clean_summary.json" \
    --output "$result/comparison.json"
  check_scope "$checkpoint" low "$result/frozen_weight_check.json"
  remove_ephemeral "$POST_CHECKPOINT_ROOT/ephemeral" "$checkpoint" "$result/after/all_conditions.json"
}

run_pilot_scope() {
  local scope="$1"
  local label
  label="$(scope_label "$scope")"
  local steps
  steps="$(ceil_steps "${POST_PILOT_TOKENS:-1000000}" "${POST_GLOBAL_BATCH:-16384}")"
  local candidate_args=()
  IFS=',' read -r -a rates <<< "${POST_LR_GRID:-1e-5,3e-5}"
  for learning_rate in "${rates[@]}"; do
    local lr_label="${learning_rate//./p}"
    local checkpoint="$POST_CHECKPOINT_ROOT/ephemeral/pilot_${label}_${lr_label}"
    local result="$POST_RESULTS/pilot/$label/$lr_label"
    run_train "pilot-$label-$lr_label" "$scope" "$learning_rate" "$steps" "$POST_READY_DATA" 1 '[]' "$checkpoint" 5
    archive_run_metadata "$checkpoint" "$result"
    run_eval "$checkpoint" "$result" --conditions clean
    candidate_args+=(--candidate "$learning_rate" "$result/clean_summary.json")
    remove_ephemeral "$POST_CHECKPOINT_ROOT/ephemeral" "$checkpoint" "$result/all_conditions.json"
  done
  python "$script_dir/select_pilot.py" \
    --scope "$scope" "${candidate_args[@]}" \
    --output "$POST_RESULTS/pilot/$label/selection.json"
}

run_main_scope() {
  local scope="$1"
  local label
  label="$(scope_label "$scope")"
  local selection="$POST_RESULTS/pilot/$label/selection.json"
  [[ -f "$selection" ]] || { echo "missing pilot selection: $selection" >&2; exit 1; }
  local learning_rate
  learning_rate="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_lr"])' "$selection")"
  local steps
  steps="$(ceil_steps "${POST_MAIN_TOKENS:-5000000}" "${POST_GLOBAL_BATCH:-16384}")"
  local halfway=$(( ${POST_MAIN_TOKENS:-5000000} / 2 ))
  local checkpoint="$POST_CHECKPOINT_ROOT/main_$label"
  local result="$POST_RESULTS/main/$label"
  run_train "main-$label" "$scope" "$learning_rate" "$steps" "$POST_READY_DATA" 1 "[$halfway]" "$checkpoint" 5
  archive_run_metadata "$checkpoint" "$result"
  run_eval "$checkpoint" "$result/eval"
  check_scope "$checkpoint" "$scope" "$result/frozen_weight_check.json"

  local milestone
  milestone="$(find "$checkpoint" -maxdepth 1 -type d -name "fsdp2_tokens_${halfway}_step_*" -print -quit)"
  if [[ -n "$milestone" ]]; then
    run_eval "$checkpoint" "$result/milestone_${halfway}" --weights "$milestone"
    if [[ "${POST_KEEP_MILESTONES:-0}" == "0" ]]; then
      python "$script_dir/remove_ephemeral_checkpoint.py" \
        --allowed-root "$checkpoint" --target "$milestone" \
        --evidence "$result/milestone_${halfway}/all_conditions.json"
    fi
  fi

  export HRM_DATA_PATH="$HRM_CODE_VALIDATION"
  local final_weights
  final_weights="$(latest_epoch_dir "$checkpoint")"
  bash scripts/starcoder_pipeline/evaluate_validation.sh \
    weights "$final_weights" "$result/code_retention.json" 1000000000
}

run_compare() {
  python "$script_dir/compare_results.py" \
    --run frozen "$POST_RESULTS/eval/frozen" \
    --run low "$POST_RESULTS/main/low/eval" \
    --run full "$POST_RESULTS/main/full/eval" \
    --run high "$POST_RESULTS/main/high/eval" \
    --retention frozen "$POST_RESULTS/eval/frozen/code_retention.json" \
    --retention low "$POST_RESULTS/main/low/code_retention.json" \
    --retention full "$POST_RESULTS/main/full/code_retention.json" \
    --retention high "$POST_RESULTS/main/high/code_retention.json" \
    --output "$POST_RESULTS/comparison.json"
}

case "$stage" in
  preflight) run_preflight ;;
  inspect) run_inspect ;;
  build) run_build ;;
  prepare) run_prepare ;;
  frozen) run_frozen ;;
  unit) run_unit ;;
  smoke) run_smoke ;;
  overfit) run_overfit ;;
  pilot-low) run_pilot_scope low ;;
  pilot-full) run_pilot_scope all ;;
  pilot-high) run_pilot_scope high ;;
  pilot)
    run_pilot_scope low
    run_pilot_scope all
    run_pilot_scope high
    ;;
  main-low) run_main_scope low ;;
  main-full) run_main_scope all ;;
  main-high) run_main_scope high ;;
  main)
    run_main_scope low
    run_main_scope all
    run_main_scope high
    ;;
  compare) run_compare ;;
esac
