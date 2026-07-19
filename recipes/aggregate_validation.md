# Aggregate Validation

**Status:** Approved and specified; pending successful GPU execution and result
review.

## Purpose

Evaluate the original HRM-Text weights and an HRM-Code checkpoint on exactly the
same prepared held-out dataset. Metrics are accumulated across all selected
batches before division and written to JSON.

This recipe corrects the earlier practice of reading the final W&B batch summary
as if it were the complete validation result.

## Prerequisites

- The `hrm-code-env` environment is active.
- `HRM_REPO` points to this repository on the GPU instance.
- `HRM_DATA_PATH` points to a prepared held-out dataset containing
  `metadata.json`, `tokens.npy`, tokenizer metadata, and an `epoch_0/` directory
  containing `inst_start.npy`, `inst_len.npy`, `resp_start.npy`, and
  `resp_len.npy` as required by the loader.
- The held-out data are not used for optimizer updates.
- The original HF checkpoint contains `model.safetensors`.
- The HRM-Code checkpoint root contains at least one `fsdp2_epoch_*` directory.

## Inputs

```bash
export HRM_REPO=/root/autodl-tmp/HRM-Text
export HRM_DATA_PATH=/root/autodl-tmp/hrm-code-data/03_ready/hrm_code_validation
export HRM_HF_MODEL=/root/autodl-tmp/models/HRM-Text-1B
export HRM_CODE_CHECKPOINT=/root/autodl-tmp/checkpoints/hrm-code/full
export HRM_RESULTS=/root/autodl-tmp/results/hrm-code
```

## Commands

Create the result directory:

```bash
mkdir -p "$HRM_RESULTS"
```

Evaluate the original model. The large step cap causes evaluation to stop when
the finite data loader is exhausted rather than after only ten batches:

```bash
bash "$HRM_REPO/scripts/starcoder_pipeline/evaluate_validation.sh" \
  hf \
  "$HRM_HF_MODEL" \
  "$HRM_RESULTS/hrm_text_base_validation.json" \
  1000000000
```

Evaluate the trained checkpoint on the same data:

```bash
bash "$HRM_REPO/scripts/starcoder_pipeline/evaluate_validation.sh" \
  checkpoint \
  "$HRM_CODE_CHECKPOINT" \
  "$HRM_RESULTS/hrm_code_validation.json" \
  1000000000
```

Display both results:

```bash
python -m json.tool "$HRM_RESULTS/hrm_text_base_validation.json"
python -m json.tool "$HRM_RESULTS/hrm_code_validation.json"
```

## Outputs

- `hrm_text_base_validation.json`
- `hrm_code_validation.json`

Each file must contain `evaluated_batches` and aggregate `eval/*` metrics.

## Verification

1. Both JSON files exist and parse successfully.
2. `evaluated_batches` is greater than zero and equal for both models.
3. Both runs use the identical `HRM_DATA_PATH` and evaluation configuration.
4. No optimizer step or backward pass is performed (`eval_only=true`).
5. Metrics are reported with an `eval/` prefix, not copied from a W&B
   `train/*` summary.
6. The complete command, Git commit, data manifest, and checkpoint identifier
   are archived with the results.

## Failure interpretation

- **Different batch counts:** data/config changed between runs or a run ended
  early; the comparison is invalid.
- **Only ten batches:** the default recipe argument was used instead of the
  declared full-dataset cap.
- **Missing checkpoint:** `HRM_CODE_CHECKPOINT` must be the root containing
  `fsdp2_epoch_*`, not an unrelated directory.
- **Out of memory:** reduce evaluation micro batch size consistently for both
  models; do not evaluate different sample sets.
- **Unexpected metric mismatch across repeated identical runs:** investigate
  sample ordering, model carry reset, and nondeterministic kernels before using
  the numbers.
