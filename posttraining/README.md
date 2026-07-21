# Retrieval-Grounded Post-Training

This directory implements the first post-training experiment for HRM-Code:
supervised file localization from a repository issue and retrieved source files.
It is designed to test whether adapting only the HRM low-level module improves
grounding while preserving the code-language-model capability acquired during
continuation pretraining.

## Frozen experiment contract

- **Source:** pinned `princeton-nlp/SWE-bench_bm25_13K` training split.
- **Input:** issue, repository identifier, and locally BM25-ranked candidate
  files under the existing 4,096-token model limit.
- **Target:** `{"files":["path/to/file.py"]}` parsed from the human patch.
- **Training:** target-only SFT; GRPO is deliberately deferred.
- **Variants:** frozen HRM-Code, low-level only, full model, and high-level only.
- **Primary metric:** generated file Recall@5 on a deterministic internal dev
  split, with Recall@1, F1, valid JSON, exact set, hallucinated paths, and
  bootstrap intervals.
- **Controls:** clean retrieval, oracle files, 25%/50% irrelevant-code noise,
  and removal of gold-file evidence.
- **Retention:** the same held-out code-LM dataset used before post-training.

The published dataset records files selected by its retrieval process, but its
serialized `text` does not retain upstream numeric BM25 scores or their rank.
The builder therefore parses the candidate files and applies a deterministic
local BM25 implementation to the issue and file text. The manifest records this
limitation; local scores must not be reported as the original retrieval scores.

## Safety and leakage controls

The builder never places the gold patch, test patch, or test results in the
model input. Gold patch headers are used only to construct the JSON target and
audit evidence coverage. It uses only the declared training split, creates a
stable hash-based internal dev subset, and rejects training/dev rows whose gold
files do not survive clean 4K packing.

All clean dev rows are retained for the primary metric. A control condition is
kept only when it can be constructed validly from that row; its effect is then
paired against the same instance's clean prediction. The manifest requires at
least 50 clean dev rows and 10 rows for each control.

The exact HRM tokenizer is applied after final serialization. Training samples
must fit 4,096 stored tokens, while generation prompts additionally reserve 128
tokens for output. Every accepted row records source revision, instance ID,
token counts, retained/truncated files, evidence coverage, condition, and SHA256.

## Files

| File | Purpose |
|---|---|
| `build_localization_data.py` | Build audited train/dev and frozen context conditions |
| `evaluate_localization.py` | Deterministic generation and file-localization metrics |
| `models/trainable_scope.py` | Freeze all, low-only, or high-only parameters |
| `check_frozen_weights.py` | Reload models and prove frozen parameters are bit-identical |
| `check_training_budget.py` | Prove prepared shuffles can supply the requested steps |
| `select_pilot.py` | Select LR from internal clean-dev metrics only |
| `compare_results.py` | Aggregate model, noise, and retention comparisons |
| `run.sh` | Gated server launcher |
| `overnight.sh` | Locked, retrying, fail-closed end-to-end overnight runner |
| `validate_localization_data.py` | Deep JSONL, hash, split, token-budget, and sample-count gate |
| `config.env.example` | Server paths and frozen hyperparameters |
| `tests/` | Unit tests for packing, parsing, metrics, and parameter scopes |

## Required order

Do not jump directly to the main runs. Execute:

```text
preflight -> inspect -> manual review -> build -> prepare -> frozen
          -> unit -> smoke -> overfit -> pilot -> main -> compare
```

`inspect` creates only 20 accepted examples. Read the exact serialized prompts
before approving `build`. The pilot grid is `1e-5` and `3e-5` for every scope,
using approximately 1M packed tokens. Main runs use the independently selected
LR and approximately 5M packed tokens per scope.

With `POST_KEEP_EPHEMERAL=0`, smoke, overfit, and pilot checkpoints are deleted
only after a valid evaluation JSON exists. Their configs, trainable-scope audit,
predictions, and metrics remain under `POST_RESULTS`. With
`POST_KEEP_MILESTONES=0`, the 50% main checkpoint is evaluated and then removed;
the final Low/Full/High checkpoints remain. These defaults are intentional for
a server with about 33 GiB free disk.

The complete copyable procedure is in
[`recipes/posttraining_localization_sft.md`](../recipes/posttraining_localization_sft.md).

## Unattended overnight run

After `config.env` has been reviewed, the full gated sequence can be run with:

```bash
bash posttraining/overnight.sh
```

The runner performs preflight and unit checks, rebuilds generated localization
data with up to three endpoint attempts, verifies hashes, split isolation,
token limits, targets, and minimum sample counts, then runs preparation,
smoke/overfit tests, all pilot and main variants, and comparison. Any failed
gate stops the pipeline. It deletes only regenerated post-training data and
ephemeral post-training checkpoints; it does not touch the base continuation-
pretraining checkpoint. It also refuses to overwrite an existing `main_*`
post-training checkpoint.

If execution stopped after successful preparation, reuse the validated data:

```bash
bash posttraining/overnight.sh resume
```

Resume mode repeats preflight, unit tests, deep source-data validation, and
prepared-data verification before entering frozen evaluation.
