# HumanEval, SWE-bench, and Patch-SFT

This directory implements the next functional-evaluation stage for HRM-Code.
It deliberately separates model generation from execution of untrusted code.

## What is measured

- **HumanEval:** one deterministic completion per task, scored with the pinned
  official OpenAI evaluator as pass@1 inside a restricted Docker container.
- **SWE-bench:** unified-diff generation on frozen 4K-compatible subsets, then
  executable grading with the official SWE-bench harness.
- **Patch-SFT:** train-only SWE-bench examples with local BM25 context and the
  human patch as target. The benchmark test patch is never used for training,
  prompt construction, or subset selection.

The 20-instance set is for development. The disjoint 50-instance set is used
once for the final comparison and must be reported as
`SWE-bench-Lite-4K-50`, not as an official full SWE-bench Lite score.

## Storage architecture

The 80G GPU instance keeps code, compact manifests, weights, prompts, and model
predictions. HumanEval can run in a small restricted local container. The
official SWE-bench harness belongs on a separate x86_64 Docker host with at
least 120G free, or its supported cloud execution path. This prevents benchmark
images from consuming the training disk.

## Entry points

```bash
cp downstream/config.env.example downstream/config.env
bash downstream/run.sh unit
bash downstream/run.sh manifests
bash downstream/run.sh patch-build
bash downstream/run.sh patch-prepare
```

Model evaluation is selected only by environment variables:

```bash
export EVAL_LABEL=hrm_code_cpt
export EVAL_CHECKPOINT=/root/autodl-tmp/checkpoints/hrm-code/full
export EVAL_EPOCH=1
bash downstream/run.sh humaneval
bash downstream/run.sh swe-dev
bash downstream/run.sh validate-dev
```

For a DCP weights directory, omit `EVAL_EPOCH` and set `EVAL_WEIGHTS` instead.
See [`recipes/humaneval_swebench_patch_sft.md`](../recipes/humaneval_swebench_patch_sft.md)
for the complete gates, model matrix, scoring, and patch-SFT commands.

Run the complete deterministic HumanEval generation matrix on the GPU host:

```bash
bash downstream/run.sh humaneval-matrix generate
```

On a host with a working Docker daemon, execute and summarize it with:

```bash
bash downstream/run.sh humaneval-matrix score
```

After HumanEval is frozen, run the bounded diagnostic with
`bash downstream/run.sh oracle-pilot`. Oracle-span supplies the gold edit span
and is not a SWE-bench score.

## Safety and claim boundary

Generated programs and repository tests are untrusted. Never execute either in
the training environment without isolation. Internal valid-diff and file-recall
metrics are debugging proxies; only the official executable harness produces a
SWE-bench resolved rate.
