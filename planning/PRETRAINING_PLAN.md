# HRM-Code Pretraining Plan

## Goal

Produce a stable, explicitly versioned `HRM-Code-v0` checkpoint with enough
code capability to make retrieval-grounded adaptation interpretable. This is a
prerequisite, not the central scientific contribution.

## Current pilot

- Prepared corpus: approximately 151.6M tokens and 113,736 PrefixLM samples.
- Default effective optimizer batch: 32,768 tokens.
- A full pass would require approximately 4,628 optimizer steps.
- Completed pilot: 100 steps, approximately 3.28M tokens or 2.16% of a pass.
- Pilot conclusion: the pipeline executes; no baseline or downstream capability
  claim has been established.

## Data decisions

Before scaling, document:

- provenance and explicit license status;
- repository-level train/validation/test isolation;
- exact and near-duplicate removal;
- contamination checks against downstream benchmarks;
- language, repository, file-type, and length distributions;
- proportions of source, tests, documentation, and diffs;
- the PrefixLM split procedure and truncation rate.

The current `license=unknown` pilot is not suitable as the unquestioned basis
of a public model release.

## Scale policy

Do not choose a large final scale in advance. Train through capability-gated
budgets, for example:

1. finish or approach the current 151.6M-token pilot budget;
2. evaluate fixed downstream and held-out metrics;
3. consider 500M tokens only if the learning curve remains useful;
4. consider 1B tokens only after data quality and cost are justified.

Save intermediate checkpoints so performance can be plotted against consumed
training tokens.

### Capability observation is independent of data shards

Storage shards should be consumed according to a deterministic shuffled
manifest. Do not wait for a subjective capability judgment before moving to the
next shard. Observe capability at fixed consumed-token milestones instead.

For the current 151.6M-token pilot, a candidate schedule is:

| Consumed tokens | Approximate optimizer step at 32,768 tokens/step |
|---:|---:|
| 0 | 0 |
| 25M | 763 |
| 50M | 1,526 |
| 100M | 3,052 |
| 151.6M | 4,628 |

At each accepted milestone, run aggregate held-out code evaluation. Run the
more expensive executable/downstream suite only at fewer predefined milestones.
Use validation trends to decide whether to extend the total token budget; do not
repeatedly inspect the final test set.

Suggested stopping evidence, to be numerically fixed before the run:

- aggregate validation loss/accuracy fails to improve beyond noise for two
  successive milestones;
- HumanEval/MBPP or the chosen capability gate fails to improve while compute
  grows substantially;
- held-out reasoning/general-language retention degrades beyond its margin;
- instability, divergence, or budget limits are reached.

### Provisional single-GPU duration estimate

The observed 100-step pilot took approximately 34 minutes with an effective
batch of 32,768 tokens, implying roughly 1,600 training tokens/second. Assuming
the same configuration and throughput:

| Consumed tokens | Pure training time | Planning range with overhead |
|---:|---:|---:|
| 151.6M | about 26.4 hours | 28-32 hours |
| 500M | about 3.6 days | 4-4.5 days |
| 1B | about 7.2 days | 8-9 days |
| 3B | about 21.7 days | 24-28 days |
| 5B | about 36.2 days | 40-45 days |

These are linear extrapolations, not promises. Context extension, more frequent
evaluation/checkpointing, thermal or I/O variation, and changed micro-batching
can reduce throughput substantially. Run a fresh 100-300-step benchmark under
the final configuration before approving a multi-day budget.

## Seven-day summer-school execution choice

The approved short-run budget is one pass over the existing 151.6M-token ready
dataset, conditional on the D0 audit gate in `DATASET_PLAN.md`. No new bulk data
acquisition is on the critical path. Passing the gate freezes the exact data
manifest for all milestones; failing it pauses training and triggers a narrowly
scoped rebuild.

| Milestone | Next-token aggregate validation | HumanEval/MBPP | Checkpoint policy |
|---:|---|---|---|
| 0 | Required | Required baseline | Base reference only |
| 50M tokens / step ~1,526 | Required | No | Upload milestone, keep only if best/latest |
| 100M tokens / step ~3,052 | Required | No | Upload milestone, keep only if best/latest |
| 151.6M dataset tokens / 4,627 complete steps | Required | Required final CPT check | Candidate HRM-Code-v0 |

### Implemented launcher and checkpoint policy

The local `HRM-code/` experiment package now implements:

- D0 clean/ready-data audit and exact-file benchmark fingerprint checks;
- aggregate HRM-Text evaluation before training;
- weights-only DCP snapshots at the first complete optimizer step crossing 50M
  and 100M tokens;
- the existing final epoch model-plus-optimizer checkpoint;
- aggregate evaluation of base, milestones, and final checkpoint plus a JSON
  comparison and checkpoint SHA-256 manifest.

At global batch 32,768, the current 151,642,367-token dataset produces 4,627
complete optimizer steps (151,617,536 consumed positions) and drops the final
24,831-token incomplete tail. GPU execution and D0 passage remain required
before the experiment is considered verified.

HumanEval/MBPP are not part of StarCoderData training. They are executable
downstream checks run at the beginning and end to determine whether improved
next-token modeling transfers to function correctness. Omitting them entirely
would leave the project unable to distinguish lower language-model loss from
useful code generation.

Provisional seven-day allocation:

1. Day 1: preflight, full aggregate base evaluation, and final throughput check.
2. Days 1-2: 151.6M-token CPT with 50M/100M/final milestones.
3. Day 3: aggregate final evaluation and base-versus-HRM-Code HumanEval/MBPP.
4. Day 4: retrieval/localization dataset and fixed baseline pipeline.
5. Day 5: low-level retrieval-grounded H3 adaptation.
6. Day 6: frozen/low-level/full comparison and noise/retention checks; keep the
   high-level-only control optional if time is insufficient.
7. Day 7: consolidate metrics, limitations, repository artifacts, and report.

## Context-length policy

The current prepared data uses a context size near 4K. The
`princeton-nlp/SWE-bench_bm25_13K` name refers to a 13,000-token cap under the
`cl100k_base` tokenizer, not the HRM tokenizer. Before changing the model:

1. retokenize the intended data with the HRM tokenizer;
2. report P50/P90/P95/P99/max input and target lengths;
3. measure truncation under 4K, 8K, 12K, and 16K;
4. select the smallest window that covers the planned experiment.

Extend context progressively, tentatively 4K to 8K to 16K. Each extension must
verify RoPE behavior, attention memory, backward stability, and actual evidence
use. A larger accepted tensor does not prove long-context reasoning.

## Hyperparameters to control

- Effective token batch size, micro batch, and accumulation steps
- Consumed training tokens and optimizer steps
- Learning rate, minimum ratio, and warmup
- Adam betas, weight decay, and gradient clipping
- Context-length mixture and truncation
- Precision and activation/gradient checkpointing
- Random seed, validation interval, and checkpoint interval

Initial values should be inherited from the verified pilot unless a documented
ablation or stability problem justifies a change. Tune one major factor at a
time on a small budget.

## HRM-Code-v0 capability gate

Before beginning the main H3 comparison, the selected checkpoint must have:

- deterministic loading and aggregate evaluation;
- stable or improving held-out code loss;
- non-trivial HumanEval/MBPP behavior or a documented negative result;
- valid generation and patch-format handling;
- demonstrated ability to consume the selected retrieval input length;
- archived data manifest, config, seed, logs, cost, and checkpoint checksum.

The exact numerical thresholds remain open and must be fixed before training.
