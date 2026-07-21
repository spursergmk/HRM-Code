# Retrieval-Grounded Localization SFT

**Status:** Implemented; local unit/static checks passed; GPU execution pending.

**Purpose:** Build the pinned localization dataset, validate the post-training
pipeline, run matched Low/Full/High SFT experiments, and compare generated
grounding metrics plus code-LM retention.

## Prerequisites

- the final HRM-Code checkpoint exists at
  `/root/autodl-tmp/checkpoints/hrm-code/full/fsdp2_epoch_1`;
- the held-out code dataset exists at
  `/root/autodl-tmp/hrm-code-data/03_ready/hrm_code_validation`;
- the HRM tokenizer exists under `/root/autodl-tmp/models/HRM-Text-1B`;
- the GPU environment uses CUDA-capable PyTorch with BF16 support;
- at least 18 GiB is free before starting (33 GiB is the planned starting point).

## Server setup

```bash
cd /root/autodl-tmp/HRM-Code
git pull --ff-only origin main

source /root/autodl-tmp/hrm-code-env/bin/activate
python -m pip install -r requirements-autodl.txt

cp posttraining/config.env.example posttraining/config.env
bash posttraining/run.sh preflight
```

Edit `posttraining/config.env` only when the paths differ.

## G0-G1: inspect and build data

```bash
bash posttraining/run.sh inspect

python - <<'PY'
import json
from pathlib import Path
p = Path('/root/autodl-tmp/hrm-code-data/04_posttraining/localization_v1_inspection/inspection.jsonl')
for i, line in enumerate(p.open(), 1):
    row = json.loads(line)
    m = row['metadata']
    print(f"\n===== {i}: {m['instance_id']} =====")
    print(row['instruction'][:2500])
    print('TARGET:', row['response'])
    print('TOKENS:', m['total_tokens'], 'FILES:', m['selected_files'])
PY
```

Manually verify that the issue and code are coherent, the target paths exist in
the supplied candidate set, no gold patch/test text appears, truncation is
explicit, and total tokens do not exceed 4,096. If the inspection passes:

```bash
bash posttraining/run.sh build
python -m json.tool \
  /root/autodl-tmp/hrm-code-data/04_posttraining/localization_v1/manifest.json

bash posttraining/run.sh prepare
```

## G2-G3: frozen baseline and trainer correctness

```bash
bash posttraining/run.sh frozen 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/frozen.log

bash posttraining/run.sh unit
bash posttraining/run.sh smoke 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/smoke.log

bash posttraining/run.sh overfit 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/overfit.log
```

Success requires all unit tests, two optimizer steps for each scope, successful
checkpoint reload, `status=pass` in every frozen-weight check, and a meaningful
improvement on the 16 training examples after intentional overfitting. If the
overfit check does not improve, stop and inspect targets, decoding, and loss
masking rather than spending the main budget.

## G4: matched 1M-token LR pilots

Run each scope separately so that failures and disk use are easy to audit:

```bash
bash posttraining/run.sh pilot-low 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/pilot-low.log
bash posttraining/run.sh pilot-full 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/pilot-full.log
bash posttraining/run.sh pilot-high 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/pilot-high.log

for scope in low full high; do
  python -m json.tool \
    "/root/autodl-tmp/results/hrm-code-posttraining/pilot/$scope/selection.json"
done
```

Every scope receives both `1e-5` and `3e-5`. Selection maximizes clean-dev
Recall@5, then F1, then valid-JSON rate; a complete tie selects the lower LR.
Pilot checkpoints are temporary by default and are deleted only after their
predictions and configs have been archived.

## G5: matched 5M-token main matrix

```bash
bash posttraining/run.sh main-low 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/main-low.log
bash posttraining/run.sh main-full 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/main-full.log
bash posttraining/run.sh main-high 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/main-high.log

bash posttraining/run.sh compare | tee \
  /root/autodl-tmp/results/hrm-code-posttraining/comparison.log
python -m json.tool \
  /root/autodl-tmp/results/hrm-code-posttraining/comparison.json
```

Each main run uses 306 optimizer steps at a 16,384 packed-token global batch,
which crosses 5M tokens. The 2.5M model-only milestone is evaluated before
being deleted by default; the final checkpoint is retained. Code retention is
automatically evaluated on the same held-out V1 dataset after each main run.

## Monitoring

## Unattended overnight execution

Use this only after reviewing `posttraining/config.env` and the earlier
inspection sample:

```bash
cd /root/autodl-tmp/HRM-Code
source /root/autodl-tmp/hrm-code-env/bin/activate
bash posttraining/overnight.sh
```

After a failure that occurred only after successful `prepare`, continue without
rebuilding the data:

```bash
bash posttraining/overnight.sh resume
```

The script retries a complete data rebuild across configured/mirror/official
Hub endpoints, but never retries past a data-quality failure into training.
Progress and terminal status are written to:

```bash
tail -f /root/autodl-tmp/results/hrm-code-posttraining/overnight/overnight.log
cat /root/autodl-tmp/results/hrm-code-posttraining/overnight/status.tsv
```

It removes only generated post-training data, overfit data, and ephemeral
post-training checkpoints before rebuilding. The HRM-Code continuation-
pretraining checkpoint is not in that deletion scope.

Run the long command in `tmux`, then use a second shell:

```bash
watch -n 5 nvidia-smi
tail -f /root/autodl-tmp/results/hrm-code-posttraining/main-low.log
du -sh /root/autodl-tmp/checkpoints/hrm-code-posttraining/*
df -h /root/autodl-tmp
```

Offline W&B artifacts remain in `/root/autodl-tmp/HRM-Code/wandb`. The terminal
progress bar reports optimizer steps; `trainable_scope.json` records the exact
parameter set. Do not interpret training token accuracy as functional success.

## Outputs and verification

- dataset manifest and hashes: `$POST_DATA_ROOT/manifest.json`;
- immutable condition JSONL: `$POST_DATA_ROOT/eval_conditions/`;
- generated predictions and summaries: `$POST_RESULTS/{eval,main}/`;
- LR decisions: `$POST_RESULTS/pilot/*/selection.json`;
- frozen-parameter audits: `frozen_weight_check.json`;
- retained final checkpoints: `$POST_CHECKPOINT_ROOT/main_{low,full,high}`;
- aggregate result: `$POST_RESULTS/comparison.json`.

Do not claim H3 from teacher-forced loss. The primary evidence is generated
clean Recall@5, its bootstrap interval, the noise/ablation response, and the
retention guardrail. HumanEval and SWE-bench resolution remain later external
evaluation stages.

## Failure interpretation

- **No accepted data:** file markers, patch parsing, revision, or evidence
  coverage is incompatible; inspect rejection counts.
- **Prompt overflow:** generation reserve or tokenizer accounting regressed;
  do not train.
- **CUDA OOM:** do not lower the 4,096 micro-token capacity below the longest
  sample; first reduce evaluation batch size, then shorten the data context and
  rebuild all conditions consistently.
- **Frozen-weight mismatch:** scope implementation is invalid; discard the run.
- **All pilot generation invalid:** debug output schema and intentional overfit;
  do not choose an LR from all-zero metrics.
- **Disk pressure:** keep `POST_KEEP_EPHEMERAL=0` and
  `POST_KEEP_MILESTONES=0`; never delete a final checkpoint before verified
  external archival.
