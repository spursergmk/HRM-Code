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
: "${HRM_REPO:?}" "${HRM_ENV:?}" "${HRM_TOKENIZER:?}"
: "${DOWNSTREAM_ROOT:?}" "${DOWNSTREAM_RESULTS:?}"
: "${PATCH_DATA_ROOT:?}" "${PATCH_READY_DATA:?}"
: "${SWE_RETRIEVAL_DATASET:?}" "${SWE_RETRIEVAL_REVISION:?}"
: "${SWE_LITE_DATASET:?}" "${SWE_LITE_REVISION:?}"

# shellcheck disable=SC1091
source "$HRM_ENV/bin/activate"
cd "$HRM_REPO"
export PYTHONPATH="$HRM_REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "$DOWNSTREAM_ROOT" "$DOWNSTREAM_RESULTS"

model_args=()
model_environment() {
  : "${EVAL_LABEL:?set EVAL_LABEL}"
  : "${EVAL_CHECKPOINT:?set EVAL_CHECKPOINT}"
  model_args=(--checkpoint "$EVAL_CHECKPOINT")
  if [[ -n "${EVAL_EPOCH:-}" ]]; then
    model_args+=(--epoch "$EVAL_EPOCH")
  fi
  if [[ -n "${EVAL_WEIGHTS:-}" ]]; then
    model_args+=(--weights "$EVAL_WEIGHTS")
  fi
}

stage="${1:-}"
case "$stage" in
  unit)
    python -m unittest discover -s downstream/tests -v
    ;;
  manifests)
    python downstream/build_swebench_manifests.py \
      --tokenizer "$HRM_TOKENIZER" \
      --output "$DOWNSTREAM_ROOT/swebench_lite_4k" \
      --retrieval-dataset "$SWE_RETRIEVAL_DATASET" \
      --retrieval-revision "$SWE_RETRIEVAL_REVISION" \
      --lite-dataset "$SWE_LITE_DATASET" \
      --lite-revision "$SWE_LITE_REVISION" \
      --seed "${SWE_SEED:-42}"
    ;;
  humaneval)
    model_environment
    python downstream/generate_humaneval.py \
      "${model_args[@]}" --model-label "$EVAL_LABEL" \
      --output "$DOWNSTREAM_RESULTS/humaneval/$EVAL_LABEL"
    ;;
  humaneval-score)
    : "${EVAL_LABEL:?set EVAL_LABEL}"
    bash downstream/run_humaneval_container.sh \
      "$DOWNSTREAM_RESULTS/humaneval/$EVAL_LABEL"
    ;;
  humaneval-matrix)
    exec bash downstream/humaneval_matrix.sh "${2:-all}"
    ;;
  swe-dev|swe-final)
    model_environment
    split="${stage#swe-}"
    python downstream/generate_swebench.py \
      "${model_args[@]}" --model-label "$EVAL_LABEL" \
      --manifest "$DOWNSTREAM_ROOT/swebench_lite_4k/$split.jsonl" \
      --output "$DOWNSTREAM_RESULTS/swebench/$split/$EVAL_LABEL"
    ;;
  validate-dev|validate-final)
    : "${EVAL_LABEL:?set EVAL_LABEL}"
    split="${stage#validate-}"
    python downstream/validate_swebench_predictions.py \
      --predictions "$DOWNSTREAM_RESULTS/swebench/$split/$EVAL_LABEL/predictions.jsonl" \
      --instance-ids "$DOWNSTREAM_ROOT/swebench_lite_4k/${split}_ids.txt" \
      --output "$DOWNSTREAM_RESULTS/swebench/$split/$EVAL_LABEL/validation.json"
    ;;
  swe-gold-smoke)
    bash downstream/run_swebench_harness.sh gold-smoke
    ;;
  swe-score-dev|swe-score-final)
    : "${EVAL_LABEL:?set EVAL_LABEL}"
    split="${stage#swe-score-}"
    bash downstream/run_swebench_harness.sh \
      "$split" "$DOWNSTREAM_RESULTS/swebench/$split/$EVAL_LABEL/predictions.jsonl" \
      "$EVAL_LABEL-$split"
    ;;
  patch-build)
    patch_build_args=()
    if [[ "${PATCH_NO_STREAMING:-1}" == "1" ]]; then
      patch_build_args+=(--no-streaming)
    fi
    python downstream/build_patch_sft_data.py \
      --dataset "$SWE_RETRIEVAL_DATASET" \
      --revision "$SWE_RETRIEVAL_REVISION" \
      --tokenizer "$HRM_TOKENIZER" --output "$PATCH_DATA_ROOT" \
      "${patch_build_args[@]}"
    ;;
  patch-prepare)
    mkdir -p "$PATCH_READY_DATA"
    python scripts/prepare_sft_data.py \
      --train "$PATCH_DATA_ROOT/train.jsonl" --tokenizer "$HRM_TOKENIZER" \
      --output "$PATCH_READY_DATA" --epochs 1 --seed "${SWE_SEED:-42}" \
      --context-size 4097
    python scripts/starcoder_pipeline/verify_hrm_data.py "$PATCH_READY_DATA" --epochs 1
    ;;
  patch-train)
    bash downstream/train_patch_sft.sh
    ;;
  patch-eval)
    model_environment
    : "${PATCH_EVAL_LABEL:=$EVAL_LABEL}"
    python downstream/evaluate_patch_generation.py \
      "${model_args[@]}" --data "${PATCH_EVAL_DATA:-$PATCH_DATA_ROOT/dev.jsonl}" \
      --output "$DOWNSTREAM_RESULTS/patch_proxy/$PATCH_EVAL_LABEL" \
      --max-context 4096 --max-generation 1024 --batch-size 1
    ;;
  patch-overnight)
    exec bash downstream/overnight_patch_v3.sh
    ;;
  oracle-build)
    : "${ORACLE_DATA_ROOT:?set ORACLE_DATA_ROOT}"
    python downstream/build_oracle_span_data.py \
      --source "$PATCH_DATA_ROOT" --tokenizer "$HRM_TOKENIZER" \
      --output "$ORACLE_DATA_ROOT" --max-response-tokens 256 --seed "${SWE_SEED:-42}"
    ;;
  oracle-prepare)
    : "${ORACLE_DATA_ROOT:?}" "${ORACLE_READY_DATA:?}"
    mkdir -p "$ORACLE_READY_DATA"
    python scripts/prepare_sft_data.py \
      --train "$ORACLE_DATA_ROOT/train.jsonl" --tokenizer "$HRM_TOKENIZER" \
      --output "$ORACLE_READY_DATA" --epochs 1 --seed "${SWE_SEED:-42}" \
      --context-size 4097
    python scripts/starcoder_pipeline/verify_hrm_data.py "$ORACLE_READY_DATA" --epochs 1
    ;;
  oracle-eval)
    model_environment
    : "${ORACLE_DATA_ROOT:?}" "${ORACLE_EVAL_LABEL:=$EVAL_LABEL}"
    python downstream/evaluate_oracle_span.py \
      "${model_args[@]}" --data "${ORACLE_EVAL_DATA:-$ORACLE_DATA_ROOT/dev.jsonl}" \
      --tokenizer "$HRM_TOKENIZER" \
      --output "$DOWNSTREAM_RESULTS/oracle_span/$ORACLE_EVAL_LABEL" \
      --max-context 4096 --max-generation 256 --batch-size 2
    ;;
  oracle-pilot)
    exec bash downstream/oracle_span_pilot.sh
    ;;
  *)
    echo "usage: $0 {unit|manifests|humaneval|humaneval-score|humaneval-matrix [generate|score|all]|swe-dev|swe-final|validate-dev|validate-final|swe-gold-smoke|swe-score-dev|swe-score-final|patch-build|patch-prepare|patch-train|patch-eval|patch-overnight|oracle-build|oracle-prepare|oracle-eval|oracle-pilot}" >&2
    exit 2
    ;;
esac
