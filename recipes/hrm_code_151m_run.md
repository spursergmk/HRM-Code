# HRM-Code 151.6M-token run

**Status:** Implemented locally; pending D0 passage and GPU verification.

## Purpose

Run the approved private-pilot continuation-pretraining experiment with a D0
data gate, aggregate HRM-Text baseline, smoke test, one 151.6M-token pass,
50M/100M model snapshots, aggregate comparisons, and checkpoint hashes.

## Prerequisites

- RTX PRO 6000 AutoDL instance with at least 28 GiB free.
- Repository, active AutoDL environment, base HRM-Text checkpoint, clean
  Parquet corpus, prepared train data, and prepared validation data.
- The unknown-license private-pilot limitation is explicitly accepted.
- HumanEval/MBPP fingerprints can be downloaded before D0 audit.

## Inputs and outputs

All paths are declared in `HRM-code/config.env`. Results are written under
`HRM_RESULTS`; checkpoints are written under `HRM_CHECKPOINT_ROOT/full`.

## Commands

```bash
cd /root/autodl-tmp/HRM-Code
cp HRM-code/config.env.example HRM-code/config.env
source /root/autodl-tmp/hrm-code-env/bin/activate

# Install the terminal multiplexer once if the AutoDL image omits it.
apt-get update
apt-get install -y tmux

bash HRM-code/run.sh preflight
bash HRM-code/run.sh benchmarks
bash HRM-code/run.sh audit
bash HRM-code/run.sh baseline
bash HRM-code/run.sh smoke
bash HRM-code/run.sh train
bash HRM-code/run.sh evaluate
```

The equivalent combined entry point is `bash HRM-code/run.sh all`, but separate
stages make it easier to inspect every gate before spending GPU time.

## Verification

1. `d0_report.json` reports `status: pass`; warnings are read and accepted.
2. `base_validation.json` exists before training begins.
3. The smoke run completes one optimizer step without NaN/OOM.
4. The checkpoint root contains 50M and 100M weights-only directories and one
   final `fsdp2_epoch_1` directory.
5. All validation JSON files have identical `evaluated_batches`.
6. `comparison.json` and `checkpoint_sha256.txt` exist.
7. The checkpoint archive in Aliyun Drive is verified against the SHA-256 list.

## Failure interpretation

- D0 failure: do not train; inspect the named split, concentration, duplicate,
  contamination, integrity, or license failure.
- Preflight disk failure: archive/delete only known expendable artifacts or use
  a fresh instance; do not lower the guard without recalculating checkpoint
  storage.
- Missing milestone: check effective global batch, milestone list, and whether
  training reached the required optimizer step.
- Different evaluation batch counts: the comparison is invalid.
- Better token metrics alone: insufficient evidence of improved executable code
  ability; run HumanEval before making that claim.
