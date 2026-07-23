# HumanEval, SWE-bench-Lite-4K-50, and Patch-SFT

**Status:** Implementation and local unit/static checks complete; GPU and
official-harness execution pending.

**Purpose:** measure functional code generation, freeze a storage-feasible
repository-repair benchmark, and perform leakage-controlled patch SFT after the
completed localization study.

## 1. Experimental contract

Keep these three evidence levels separate:

1. held-out code loss/next-token accuracy measures language modeling;
2. HumanEval pass@1 measures generated function correctness;
3. SWE-bench resolved rate measures whether a generated patch passes repository
   tests.

Valid-diff rate and modified-file recall are pipeline diagnostics, not substitutes
for resolved rate. The final report must call the repository benchmark
`SWE-bench-Lite-4K-50`: a deterministic, repository-stratified subset of Lite
whose prompt fits the native 4K model. It is not the official 300-instance Lite
score.

Leakage firewall:

- patch SFT reads only the retrieval dataset's `train` split;
- inputs contain issue text and locally re-ranked BM25 code only;
- targets use the human `patch`, never `test_patch`;
- gold files may reject an unusable training row but are never inserted into an
  input or used to choose development/final benchmark instances;
- the frozen final 50 examples are evaluated once after all choices are fixed.

## 2. Two-plane storage layout

On the 80G GPU instance retain the repository, tokenizer, selected start/final
weights, patch-SFT data, frozen manifests, generations, and compact metrics.
Do not install the full SWE-bench image cache there. Copy manifests and
prediction JSONL to a separate x86_64 Docker host with at least 120G free, or
use the supported cloud execution path. Return only harness logs and reports.

Keep at most one temporary pilot checkpoint. After its generations, configs,
and hashes are archived, delete it before the next pilot. Never delete the
selected localization start or accepted patch-SFT final weights before a
verified external copy exists.

## 3. GPU-instance setup and immutable manifests

```bash
cd /root/autodl-tmp/HRM-Code
source /root/autodl-tmp/hrm-code-env/bin/activate

cp -n downstream/config.env.example downstream/config.env
# Verify every path, especially PATCH_START_WEIGHTS. Both low and full runs
# must start from the same main_low/fsdp2_epoch_1 directory.

bash downstream/run.sh unit
bash downstream/run.sh manifests 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-downstream/manifests.log

python -m json.tool \
  /root/autodl-tmp/hrm-code-downstream/swebench_lite_4k/manifest.json
```

Pass only if there are exactly 20 dev and 50 final instances, no overlap, all
prompts fit 4K with a 1,024-token response reserve, revisions and SHA-256 hashes
are recorded, and `selection_uses_gold` is false. Archive the whole
`swebench_lite_4k` directory before evaluating a model.

## 4. HumanEval baseline matrix

Run the same deterministic configuration—164 tasks, one completion, temperature
0, 4,096 context, 512 generated tokens—for the CPT checkpoint and the completed
localization variants. Example for the continuation-pretrained checkpoint:

```bash
export EVAL_LABEL=hrm_code_cpt
export EVAL_CHECKPOINT=/root/autodl-tmp/checkpoints/hrm-code/full
export EVAL_EPOCH=1
unset EVAL_WEIGHTS

bash downstream/run.sh humaneval
bash downstream/run.sh humaneval-score
```

For a model-only or direct DCP directory:

```bash
export EVAL_LABEL=localization_low
export EVAL_CHECKPOINT=/root/autodl-tmp/checkpoints/hrm-code-posttraining/main_low
unset EVAL_EPOCH
export EVAL_WEIGHTS=/root/autodl-tmp/checkpoints/hrm-code-posttraining/main_low/fsdp2_epoch_1
bash downstream/run.sh humaneval
bash downstream/run.sh humaneval-score
```

Repeat for `localization_full` and optionally `localization_high`. Record
pass@1 and evaluator image ID. Treat generated code as untrusted; the provided
runner disables networking and bounds memory, CPU, and process count.

## 5. Official SWE-bench harness smoke test

Copy the frozen manifest directory to the execution host at the same
`DOWNSTREAM_ROOT` path, clone and install the official SWE-bench repository,
then set `SWE_BENCH_REPO` in `downstream/config.env`. Before scoring any model:

```bash
bash downstream/run.sh swe-gold-smoke
```

The official gold patch for one frozen dev instance must resolve. A failure is
an evaluator/environment problem; do not interpret model scores until it is
fixed.

## 6. Frozen SWE development baseline

Generate on the GPU instance:

```bash
export EVAL_LABEL=localization_low
export EVAL_CHECKPOINT=/root/autodl-tmp/checkpoints/hrm-code-posttraining/main_low
unset EVAL_EPOCH
export EVAL_WEIGHTS=/root/autodl-tmp/checkpoints/hrm-code-posttraining/main_low/fsdp2_epoch_1

bash downstream/run.sh swe-dev
bash downstream/run.sh validate-dev
```

Copy `predictions.jsonl` to the execution host and run:

```bash
export EVAL_LABEL=localization_low
bash downstream/run.sh swe-score-dev
```

Repeat under identical prompts and harness settings for the CPT, localization
full, and any Transformer comparator. The final 50 remains untouched.

## 7. Build and inspect patch-SFT data

```bash
bash downstream/run.sh patch-build 2>&1 | tee \
  /root/autodl-tmp/results/hrm-code-downstream/patch-build.log

python -m json.tool \
  /root/autodl-tmp/hrm-code-data/06_patch_sft/patch_v1/manifest.json
sed -n '1,3p' \
  /root/autodl-tmp/hrm-code-data/06_patch_sft/patch_v1/inspection.jsonl

bash downstream/run.sh patch-prepare
```

For this bounded 18,817-row dataset, `PATCH_NO_STREAMING=1` is the accepted
default: download/cache the pinned Parquet shards once, then rebuild locally.
On repeated TLS failures, stop the single active builder, switch between the
official and configured mirror endpoint, retain the partial cache, and rerun.
Do not launch duplicate builders.

Pass only if train >=200, dev >=20, train/dev instance overlap is zero,
`test_split_used=false`, `test_patch_used=false`, every target is a valid
unified diff, and each complete instruction/response is <=4,096 tokens. Check
wrappers at line level: Markdown fences inside added/removed documentation lines
are legitimate patch content and must not be rejected merely because the string
` ``` ` occurs. Manually inspect at least 20 rows for coherent
issue/context/patch alignment and absence of hidden test text.

## 8. Trainer gates and LR pilots

First run a two-step smoke for each scope, then intentionally overfit 16 rows.
The reusable trainer is invoked with environment variables; for the ordinary
prepared data:

```bash
# 1M tokens / 16,384 tokens per optimizer step = 62 steps (ceiling).
export PATCH_MAX_STEPS=62
export PATCH_LR=1e-5
export PATCH_SCOPE=low
export PATCH_RUN_NAME=pilot_low_1e-5
bash downstream/run.sh patch-train
```

Run the matrix `{low, all} x {1e-5, 3e-5}`. Both scopes must use the unchanged
`PATCH_START_WEIGHTS` pointing to localization `main_low`; this isolates the
trainable-scope effect. After each run, point evaluation to its final epoch:

```bash
export EVAL_LABEL=pilot_low_1e-5
export EVAL_CHECKPOINT=/root/autodl-tmp/checkpoints/hrm-code-patch-sft/pilot_low_1e-5
export EVAL_WEIGHTS=/root/autodl-tmp/checkpoints/hrm-code-patch-sft/pilot_low_1e-5/fsdp2_epoch_1
unset EVAL_EPOCH
bash downstream/run.sh patch-eval
bash downstream/run.sh humaneval
bash downstream/run.sh humaneval-score
```

Before pilots, construct and prepare a deterministic 16-row subset, repeat it,
and train 50 steps:

```bash
python posttraining/make_subset.py \
  --input /root/autodl-tmp/hrm-code-data/06_patch_sft/patch_v1/train.jsonl \
  --output /root/autodl-tmp/hrm-code-data/06_patch_sft/patch_overfit16 \
  --count 16

python scripts/prepare_sft_data.py \
  --train /root/autodl-tmp/hrm-code-data/06_patch_sft/patch_overfit16/train.jsonl \
  --tokenizer /root/autodl-tmp/models/HRM-Text-1B/tokenizer.json \
  --output /root/autodl-tmp/hrm-code-data/07_ready/patch_overfit16 \
  --epochs 20 --seed 42 --context-size 4097

export PATCH_EVAL_DATA=/root/autodl-tmp/hrm-code-data/06_patch_sft/patch_overfit16/train.jsonl
export EVAL_LABEL=patch_overfit16_before
export PATCH_EVAL_LABEL=patch_overfit16_before
export EVAL_CHECKPOINT=/root/autodl-tmp/checkpoints/hrm-code-posttraining/main_low
export EVAL_EPOCH=1
unset EVAL_WEIGHTS
bash downstream/run.sh patch-eval

export PATCH_TRAIN_DATA=/root/autodl-tmp/hrm-code-data/07_ready/patch_overfit16
export PATCH_EPOCHS=20 PATCH_SCOPE=low PATCH_LR=3e-5 PATCH_MAX_STEPS=50
export PATCH_CHECKPOINT_INTERVAL=17 PATCH_SAVE_OPTIMIZER_STATE=false
export PATCH_RUN_NAME=patch_overfit16_low
bash downstream/run.sh patch-train

export PATCH_EVAL_DATA=/root/autodl-tmp/hrm-code-data/06_patch_sft/patch_overfit16/train.jsonl
export EVAL_LABEL=patch_overfit16_low
export PATCH_EVAL_LABEL=patch_overfit16_after
export EVAL_CHECKPOINT=/root/autodl-tmp/checkpoints/hrm-code-patch-sft/patch_overfit16_low
export EVAL_WEIGHTS="$(find "$EVAL_CHECKPOINT" -maxdepth 1 -type d \
  -name 'fsdp2_epoch_*' | sort -V | tail -1)"
unset EVAL_EPOCH
bash downstream/run.sh patch-eval
unset PATCH_TRAIN_DATA PATCH_EPOCHS PATCH_EVAL_DATA PATCH_EVAL_LABEL
unset PATCH_CHECKPOINT_INTERVAL PATCH_SAVE_OPTIMIZER_STATE
```

Continue only if target loss falls and generated structural-validity, file,
exact-patch, and patch-similarity metrics on those same 16 rows improve
materially. Structural validity must verify hunk line counts; a header plus an
`@@` marker alone is not sufficient. Manually inspect generations for repetition
or malformed hunks. This is a trainer sanity check, not a generalization result.

If low scope reaches correct file targeting but zero structural validity, run a
matched 50-step full-scope overfit from the same start before increasing the
step budget. This isolates trainable scope from optimization duration. Do not
start pilots unless at least one scope produces structurally valid, manually
plausible diffs; file recall alone is insufficient.

Select LR within each scope using, in order: dev executable resolved rate when
available; valid-diff and file-recall proxy; HumanEval retention. Reject any
candidate with invalid output collapse or a material HumanEval regression.
Never use final-50 feedback for selection.

## 9. Matched one-pass patch-v1 main runs

The strict-valid V3 rebuild contains 4,613,218 estimated packed train tokens,
supporting 281 complete 16,384-token optimizer steps (4,603,904 nominal tokens).
Confirm this count with `check_training_budget.py` after packing, then use the
same confirmed count for both scopes. Do not repeat a hidden prefix merely to
round the budget to 5M:

```bash
export PATCH_SCOPE=low
export PATCH_LR=3e-5              # replace with selected low LR
export PATCH_MAX_STEPS=281
export PATCH_RUN_NAME=patch_main_low
bash downstream/run.sh patch-train

export PATCH_SCOPE=all
export PATCH_LR=1e-5              # replace with selected full LR
export PATCH_MAX_STEPS=281
export PATCH_RUN_NAME=patch_main_full
bash downstream/run.sh patch-train
```

Evaluate both on the internal patch dev proxy, HumanEval, and the frozen
20-instance SWE dev harness. Freeze one winner using dev resolved rate with
HumanEval as a retention guardrail. Archive configuration, start-weight hash,
data-manifest hash, predictions, and official harness logs.

### Unattended V3 execution

The short-project path now advances full scope only; failed low-scope overfit
remains diagnostic evidence. This command performs strict data/hash validation,
packing and the 281-step budget gate, frozen-dev baseline generation, 62-step
full-scope pilots at `1e-5` and `3e-5`, automatic selection, one 281-step main
run, HumanEval generation, and frozen SWE-dev generation/format validation:

```bash
bash downstream/run.sh patch-overnight
```

The runner is locked and fail-closed. It requires 18 GiB free before training,
saves weights without optimizer state, deletes each pilot checkpoint only after
patch-dev and HumanEval artifacts exist, and reuses safely completed output on
rerun. It does **not** execute HumanEval, run the SWE-bench Docker harness,
inspect final-50, or claim resolved rate. Monitor it with:

```bash
tail -F /root/autodl-tmp/results/hrm-code-downstream/overnight_patch_v3/overnight.log
cat /root/autodl-tmp/results/hrm-code-downstream/overnight_patch_v3/status.tsv
watch -n 5 nvidia-smi
```

Completion is recorded as `pipeline COMPLETE`. A `FAILED` line stops all later
stages; inspect the preceding traceback, fix the cause, and rerun the same
command. The main checkpoint is retained.

## 10. One-shot final comparison

After the model, prompt, generation budget, and harness configuration are
locked, generate exactly once for each final comparator:

```bash
export EVAL_LABEL=patch_main_low
export EVAL_CHECKPOINT=/root/autodl-tmp/checkpoints/hrm-code-patch-sft/patch_main_low
export EVAL_WEIGHTS=/root/autodl-tmp/checkpoints/hrm-code-patch-sft/patch_main_low/fsdp2_epoch_1
unset EVAL_EPOCH
bash downstream/run.sh swe-final
bash downstream/run.sh validate-final
```

On the execution host:

```bash
export EVAL_LABEL=patch_main_low
bash downstream/run.sh swe-score-final
```

Report at least: generated count, valid-diff rate, apply rate if exposed by the
harness, resolved count/rate, bootstrap interval, HumanEval pass@1, context and
generation limits, exact frozen instance IDs, model/data revisions, and failed
instance categories. Compare the same frozen CPT/localization/patch-SFT and
Transformer variants; do not extrapolate this subset score to full Lite.

## 11. Stopping rule and later RL

Patch-SFT is complete for the short project when the official harness is gold-
smoke validated, all frozen baselines are scored, low/full main runs are matched,
one final comparison is executed, and artifacts reproduce the table. Continue
to GRPO/RLVR only later, after valid patch generation and isolated repository
execution are stable. Its reward should combine apply/test outcomes with format
guards on train-only instances; HumanEval and final-50 remain evaluation-only.

## 12. HumanEval retention matrix after the V3 failure

Generate one temperature-zero completion for every HumanEval task from the CPT,
localization low/full/high, and patch-main checkpoints:

```bash
bash downstream/run.sh humaneval-matrix generate
```

Generated programs are untrusted. Never run them directly in the training
environment. On a Docker-capable host, execute and summarize them with:

```bash
bash downstream/run.sh humaneval-matrix score
python -m json.tool \
  /root/autodl-tmp/results/hrm-code-downstream/humaneval/comparison.json
```

The scorer pins the evaluator, disables networking, uses a read-only root,
drops capabilities, and records pass@1, image identity, and hashes. If the GPU
host has no Docker daemon, transfer the compact HumanEval result directories and
repository to a Docker host, then run
`bash downstream/score_humaneval_matrix.sh /path/to/humaneval`; do not execute
model code unsandboxed.

## 13. Oracle-span repair pilot

Only after HumanEval is frozen, derive a diagnostic dataset from patch train/dev
without test data. Retain strict single-file, single-hunk examples whose target
replacement is at most 256 tokens. Supply the issue, gold file, and exact old
code span; supervise only the replacement plus the existing answer terminator:

```bash
bash downstream/run.sh oracle-pilot
```

The pilot compares the frozen localization-low start with 50-step low-scope
(`3e-5`) and full-scope (`1e-5`) runs. It passes feasibility only if a candidate
has nonzero exact replacements, or both less than 10% generation-limit hits and
at least +0.05 similarity over frozen. This is an oracle conditional-edit
diagnostic, not retrieval, patch-application, or SWE-bench evidence.
