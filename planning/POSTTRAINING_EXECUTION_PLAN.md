# HRM-Code Retrieval-Grounded Post-Training Execution Plan

## 1. Immediate objective

The continuation-pretraining stage is complete. The selected HRM-Code
checkpoint reaches loss `0.98546` and next-token accuracy `0.79300` on the same
296 held-out batches used for the frozen HRM-Text reference. The next project
claim is therefore no longer "can the code CPT pipeline run?" It is:

> Does retrieval-grounded supervision applied only to the HRM low-level module
> improve use of retrieved repository evidence while preserving previously
> measured capability better than full-model adaptation?

The short-sprint experiment will first operationalize grounding as **file
localization from an issue plus retrieved code**. Patch generation is a second
stage after localization works. This decomposition is deliberate: a failed
end-to-end SWE-bench run confounds retrieval, localization, context truncation,
patch syntax, repository setup, and test execution.

## 2. Responsibility boundary

- **This workstream:** retrieval-grounded HRM data, module-freezing support,
  HRM post-training, internal grounding evaluation, retention checks, and HRM
  artifacts.
- **Teammate workstream:** the CoT/Transformer model and the shared downstream
  HumanEval/SWE-bench evaluation pipeline.
- **Integration point:** provide the teammate with frozen HRM, low-only, and
  full-adaptation checkpoints plus one prompt schema and generation adapter.
  Shared benchmark results are imported only after the evaluator is frozen.

The HRM post-training work must not wait for the entire external benchmark
harness. It does require its own deterministic held-out localization evaluator
before any expensive adaptation run.

## 3. Scope decision: localization first, patch generation second

### P0: Grounded localization (required)

Input:

```text
repository identifier
issue/problem statement
ranked retrieved file chunks under a fixed token budget
instruction to return a ranked JSON list of files that should be modified
```

Target:

```json
{"files": ["path/to/file.py", "path/to/other.py"]}
```

Gold file paths are parsed from the training split's human patch. The gold
patch, test patch, test names, and oracle file labels must never appear in the
input.

Why P0 comes first:

- it is directly retrieval-grounded;
- output parsing and Recall@k are objective;
- it fits the existing 4K context window;
- it separates evidence use from patch-generation and execution failures;
- it creates a reusable data/evaluation pipeline for H2 noise experiments.

### P1: Grounded patch generation (conditional)

For instances that fit the context and output budgets, use the same issue and
retrieved context but train against the unified diff. Measure valid-diff rate,
patch-application rate, and eventually executable resolution. P1 begins only
after P0 generation, parsing, and held-out scoring pass their gates.

## 4. Source data and split policy

Use a pinned revision of `princeton-nlp/SWE-bench_bm25_13K`. The official
dataset provides issue records with BM25-retrieved repository text and includes
an approximately 18.8K-row train split. Use only its declared training split
for gradient updates.

Split rules:

1. training examples come only from the official train split;
2. choose a deterministic development subset before training, preferably using
   an existing official dev split; if an internal split is required, hash by
   `instance_id` and report repository composition;
3. never use SWE-bench, Lite, or Verified test results for prompt, LR, epoch, or
   checkpoint selection;
4. reserve the teammate's frozen downstream set for final integration;
5. record dataset revision, row IDs, source split, checksums, tokenizer version,
   and every rejection reason.

The first data builder must report how many instances survive each filter:

- malformed or missing patch;
- no parseable modified file;
- no retrieved occurrence of any gold file;
- issue too long;
- context budget overflow;
- empty target;
- duplicate instance;
- patch target too long for P1.

## 5. Context construction under the existing 4K model limit

Do not expand position length during this experiment. Long-context extension
would change two variables at once and create a new pretraining requirement.

The 4,096 limit applies to the complete runtime sequence, not only retrieved
code. For training, enforce:

```text
special tokens + tokenized instruction + tokenized response <= 4,096
```

For generation, enforce:

```text
tokenized prompt + max_new_tokens <= 4,096
```

Use the exact HRM tokenizer after final serialization. Character counts and
the tokenizer used to name the published 13K dataset are not valid proxies.
The current SFT converter is configured with `context_size=4097` and rejects a
stored sample whose length reaches 4,097, leaving at most 4,096 stored tokens
before its autoregressive shift.

Use the following as caps, then compute the retrieved-code allowance
dynamically from the actual issue and response lengths:

| Component | Initial budget |
|---|---:|
| Control tokens and task instruction | 128 tokens |
| Issue statement | up to 768 tokens |
| Retrieved file chunks | up to 2,800 tokens |
| Localization response | up to 128 tokens |
| Safety margin | 272 tokens |

Budgets are measured with the HRM tokenizer, not character counts or the
tokenizer used to create the published 13K dataset. The published `text` keeps
the retrieved candidate files but serializes them by path and does not expose
the upstream numeric BM25 scores. Parse those file boundaries and re-rank the
candidates with the repository's frozen deterministic BM25 implementation;
record that these are local rather than upstream scores. Truncate at chunk
boundaries where possible. If the next complete chunk does not fit, retain a
token-bounded prefix with an explicit truncation marker or skip it; tokenize the
entire sample again after every change. Assert the final inequality and reject
any remaining overflow. Store the local rank, local score, and exact text
supplied to the model.

Each canonical JSONL row contains `instruction`, `response`, and audit metadata
including `instance_id`, repository, source revision/split, gold files,
retrieved file ranks, exact HRM-token counts, truncation decisions, evidence
coverage, condition, seed, and content hash. Gold patches and tests remain in a
separate protected source record and are not serialized into the P0 input.

For the clean evaluation subset, require at least one decisive gold-file chunk
inside the retained context. Instances without retrievable gold evidence are
useful for evaluating the retriever, but cannot measure whether the reader used
evidence it never saw.

## 6. Frozen evaluation conditions

Create every condition once and reuse identical serialized prompts for every
checkpoint:

1. **Normal BM25:** top-ranked context under the fixed budget.
2. **Oracle:** gold-file context under the same token budget; upper bound only.
3. **Noise 25%:** replace 25% of code-context tokens with irrelevant
   same-repository chunks while preserving decisive evidence.
4. **Noise 50%:** same construction at 50%.
5. **Evidence ablation:** remove decisive gold-file chunks.

Retain all eligible clean dev instances for the primary metric. Because some
repositories do not contain enough distinct candidate files for valid matched
noise, construct each control on its eligible subset and compare it only with
the same IDs' clean prompts using paired differences and bootstrap intervals.
Never compare a control aggregate with an unmatched clean population.

Noise is a token ratio, not a number-of-files ratio. Evaluation builders must
be deterministic from `(instance_id, condition, seed)` and must verify that the
gold evidence is retained for the noisy conditions and absent for ablation.

A 6K sequence is not a valid noise condition for the current 4K checkpoint. It
would either overflow the KV cache or be truncated back to 4K, in which case the
extra tokens are never observed. After a separately validated context extension,
6K may be used as a length-stress experiment only if clean and noisy conditions
have the same 6K total length and differ solely in irrelevant-token ratio. It
must be reported separately from the fixed-4K H2 noise comparison.

## 7. Model variants

All variants start from the selected final HRM-Code checkpoint and use the same
training examples, order, token budget, candidate LR grid, optimizer family,
and seed policy.

| ID | Trainable parameters | Role |
|---|---|---|
| PT0 | None | Frozen HRM-Code reference |
| PT-L | `LMHead.model.L_level` only | Primary H3 treatment |
| PT-F | All model parameters | Full-adaptation baseline |
| PT-H | `LMHead.model.H_level` only | Module-specific diagnostic |

The strict low-only and high-only variants leave token embeddings and LM head
frozen. An optional `low+IO` ablation may be added later, but it must not replace
PT-L after results are seen. Every launcher must print and archive the exact
trainable parameter names, count, and fraction before the first forward pass.

The current trainer does not implement these scopes. Add a typed
`trainable_scope` configuration, freeze parameters before FSDP wrapping, and
construct the optimizer from `requires_grad=True` parameters only. Unit tests
must fail if a scope selects zero parameters or unintentionally selects both H
and L modules.

## 8. Training design and budget

### Algorithm choice

Use ordinary target-only supervised fine-tuning with cross-entropy for P0 and
the first P1 experiment. The gold modified files and human patches are already
available, so direct supervised learning is simpler, cheaper, and easier to
interpret than learning the same mapping through sampled rewards.

Do not use GRPO in the initial H3 matrix. Consider a separate, explicitly
labeled reinforcement-learning extension only after:

1. the SFT checkpoint generates valid structured outputs at a useful rate;
2. deterministic multi-sample generation is implemented;
3. rewards are computed only from training instances and cannot expose held-out
   tests;
4. reward-hacking checks and an SFT-vs-SFT+RL comparison are frozen;
5. the additional rollout compute fits the remaining budget.

For localization, a future verifiable reward could combine valid JSON, gold
file Recall/F1, hallucinated-path penalties, and a small length penalty. For
patch generation, valid diff, patch application, and training-instance test
outcomes form a more meaningful reward ladder. Without human preference labels,
this would be reinforcement learning with verifiable rewards rather than RLHF
in the strict sense.

### Smoke stage

- 64-128 examples;
- 2 optimizer steps per trainable scope;
- verify load, forward, backward, optimizer update, checkpoint reload, and no
  gradient on frozen modules;
- deliberately overfit 16 examples as a separate data/target sanity test.

### Pilot selection stage

- deterministic 1M packed sequence-token subset;
- candidate learning rates: `1e-5` and `3e-5` for every trainable variant;
- BF16, AdamATan2, betas `0.9/0.95`, weight decay `0.01`;
- 16K global token batch, 4K micro token batch, 20-step warmup;
- one seed for selection using only the internal development set.

Select the LR separately for PT-L, PT-F, and PT-H using the predefined
development score below. Equal candidate grids and equal pilot budgets prevent
one variant from receiving hidden tuning advantage.

### Main stage

- 5M packed sequence tokens per variant initially;
- one deterministic pass or an explicit max-step limit, whichever comes first;
- checkpoint at 50% and 100% of the token budget;
- run PT-L and PT-F first; run PT-H after those results are archived;
- if the 5M curve is still improving and the data supports it, a predeclared
  decision may extend all surviving variants to 10M tokens;
- do not extend only the apparent winner.

Here `packed sequence tokens` means all prompt and response positions processed
by the model. The trainer's global batch and step count use this quantity even
though loss is masked to response positions. Report packed tokens, supervised
response tokens, and examples separately. At 16K packed tokens per optimizer
step, 5M packed tokens are approximately 306 optimizer steps. Exact duration
must be measured by the smoke run; a rough single-GPU expectation is around two
hours per variant plus evaluation and checkpointing, not a commitment.

## 9. Metrics and success rules

### Primary grounding metric

Macro file Recall@5 on the held-out normal-BM25 localization set. Also report
Recall@1, precision, F1, exact file-set match, valid-JSON rate, and bootstrap
95% confidence intervals.

### Robustness metrics

- absolute and relative Recall@5 drop from clean to 25%/50% noise;
- prediction change under evidence ablation;
- hallucinated file-path rate, where a generated path is absent from supplied
  context and repository metadata.

### Retention guardrails

Immediately available:

- existing held-out code-LM loss and next-token accuracy;
- localization-independent data-format sanity checks.

When the shared generation harness is available:

- HumanEval pass@1;
- one frozen general-reasoning suite selected before evaluation.

For the short experiment, set a provisional retention threshold of no more
than a 2 percentage-point drop in held-out code next-token accuracy and no more
than a 5% relative increase in held-out code loss. These are capability
guardrails, not proof that abstract reasoning was preserved. A full H3 claim
remains incomplete until a declared reasoning benchmark is evaluated.

### Predeclared interpretation

- **Promising H3 evidence:** PT-L improves normal-BM25 Recall@5 over PT0 by at
  least 5 absolute points with a positive bootstrap interval, stays inside the
  retention guardrails, and offers a better grounding/retention trade-off than
  PT-F.
- **H3 not supported:** PT-L does not improve grounding, or violates retention
  while PT-F does not.
- **Inconclusive:** parsing rate is poor, too few evidence-containing examples
  survive, confidence intervals are broad, or the external reasoning evaluator
  is unavailable.

Do not use teacher-forced localization loss as the primary result. It is a
training diagnostic; the primary result comes from generated file lists.

## 10. Execution gates

### Gate G0: freeze the experiment contract

- dataset revision and split IDs;
- prompt and JSON target schema;
- context budgets and conditions;
- metric code and result JSON schema;
- success thresholds above.

### Gate G1: audited data

- data builder produces train/dev JSONL plus manifest;
- no gold patch/test leakage into input;
- token lengths fit 4K;
- retrieval-evidence coverage and all rejection counts are reported;
- ten samples are manually inspected.

### Gate G2: frozen baseline

- PT0 generation works on the complete internal dev set;
- repeated deterministic runs match;
- per-instance predictions are archived.

### Gate G3: trainer correctness

- trainable-scope unit tests pass;
- two-step smoke runs pass for PT-L/PT-F/PT-H;
- frozen parameters are bit-identical before and after the optimizer step;
- all produced checkpoints reload.

### Gate G4: pilot

- equal LR grid and 1M-token budget completed;
- selection uses only the internal dev score;
- failures and peak memory are recorded.

### Gate G5: main comparison

- PT-L/PT-F/PT-H receive the same accepted 5M or 10M budget;
- normal/oracle/noisy/ablation prompts are identical across models;
- retention evaluation uses the same frozen datasets;
- results are reported even if negative.

## 11. Recommended short-sprint schedule

| Work block | Deliverable | Go/no-go decision |
|---|---|---|
| 1. Contract and source inspection | pinned schema, prompt, metric JSON | no training before G0 |
| 2. Data construction | audited P0 train/dev datasets | stop if evidence coverage is too low |
| 3. Baseline evaluator | deterministic PT0 file localization | stop if generation cannot be parsed |
| 4. Freeze implementation | scope tests and two-step smokes | stop if frozen weights change |
| 5. Pilot matrix | equal 1M-token LR pilots | choose LR without test-set access |
| 6. Main matrix | PT-L/PT-F, then PT-H | extend all or none to 10M |
| 7. Evaluation and analysis | grounding/retention tables and failures | support, reject, or mark H3 inconclusive |
| 8. Team integration | checkpoints and adapter for shared harness | add HumanEval/SWE-bench when ready |

## 12. Required artifacts

```text
posttraining/
  README.md
  config/
  data/
    manifest.json
    train.jsonl
    dev.jsonl
    eval_conditions/*.jsonl
  scripts/
  tests/
results/posttraining/
  frozen_predictions.jsonl
  pilot_registry.json
  comparison.json
  failure_analysis.md
checkpoints/posttraining/
  low_only/
  full/
  high_only/
```

Every run records git commit, dataset revision/hash, base checkpoint hash,
scope, trainable parameter count, seed, optimizer, LR schedule, token budget,
wall time, peak memory, checkpoint hash, and aggregate plus per-instance
results.

## 13. Engineering status

The P0 builder, strict parameter scopes, deterministic generator evaluator,
frozen-weight audit, pilot selector, disk-bounded launcher, tests, and recipe
are implemented locally. GPU execution remains gated. The first server output
must still be the 20-instance inspection file showing exact issue, retained
local-BM25 files, generated gold file list, token counts, and truncation audit.
Review those examples manually; only then generate the full train/dev dataset.
