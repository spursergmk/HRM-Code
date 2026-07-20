# Parallel Workstreams During HRM-Code CPT

## Purpose

Use the approximately 31-34 hour A1 training window to prepare downstream work
without changing the frozen training data, configuration, running process, or
checkpoint directory.

## Three main downstream workstreams

After checkpoint selection, the program is summarized as:

- evaluation: HumanEval and SWE-bench/Lite plus the practical CoT reference;
- HRM post-training: retrieval-grounded low-level adaptation and controls;
- Transformer control: same-corpus continuation pretraining, pilot first.

The remaining W0-W5 sections decompose these three lines into engineering tasks.

## Global flow

```text
A. HRM-Code continuation pretraining (running)
   ↓
B. Fixed base/milestone/final evaluation
   ↓
C. Select HRM-Code-v0 checkpoint
   ↓
D. Functional code generation: HumanEval
   ↓
E. Retrieval-grounded post-training and H3 controls
   ↓
F. Repository repair: SWE-bench development subset → fixed evaluation
   ↓
G. Scale decision and matched non-HRM architecture comparison
```

The arrows describe scientific dependencies, not a requirement that all
engineering work be sequential. Evaluation and data tooling can be prepared
while A is running, but claims requiring HRM-Code weights must wait for B/C.

## Workstreams that can proceed now

### W0: Protect and observe the running experiment

- monitor process, step, GPU, disk, and milestone checkpoint creation;
- do not edit the remote checkout used by the running process;
- do not move, overwrite, or evaluate a checkpoint while it is being written;
- preserve the exact config, Git commit, log, and D0/base artifacts.

### W1: Unified executable-code evaluation framework

Prepare shared model adapters, run manifests, sandboxing, timeout handling,
per-instance outputs, failure records, and aggregation. Implement two separate
task adapters:

- HumanEval: function generation, unit-test execution, and pass@1;
- SWE-bench/Lite: repository checkout, retrieval/localization, diff generation,
  patch application, repository tests, and resolved rate.

Static/unit tests can be developed locally; GPU model execution waits for the
checkpoint.

### W2: Experiment registry and result tables

Freeze run IDs, model/data hashes, decoding settings, metric names, output JSON
schemas, failure taxonomies, and report tables. This prevents post-result metric
selection and makes negative results usable.

### W3: Retrieval-grounded H3 data specification

Define issue/query, retrieved chunks, gold locations, target patch/answer,
negative chunks, oracle/retrieved/25%/50% noise conditions, train/dev/test
isolation, and low-level/frozen/full controls. Data construction may begin only
after contamination and licensing rules are explicit.

### W4: SWE-bench repository-repair adapter

Within the W1 framework, prepare a tiny development subset,
environment/build-cache policy, retrieval interface, patch format,
application/test runner, timeout policy, and repository-specific failure
taxonomy. Do not spend the final held-out subset on debugging.

### W5: Matched non-HRM comparison specification

Select a roughly 1B Transformer comparator and freeze fairness rules: identical
training samples, token budget, context, tokenizer policy, optimizer budget,
precision, downstream examples, decoding, and compute reporting. Training waits
until the HRM-Code pipeline and evaluation claims are stable.

## Recommended order during the current run

1. W0 continuously, with brief checks rather than constant intervention.
2. W1 shared framework first, then the HumanEval adapter because it is the
   shortest path to a post-A1 capability measurement.
3. W2 alongside W1: freeze evidence and output formats before seeing results.
4. W3 next: it directly serves the proposal's H3 hypothesis.
5. W4 can proceed in the same framework, but only as a small development
   adapter rather than a full benchmark deployment.
6. W5 as a written fairness specification only; avoid starting another costly
   training run before the first learning curve is understood.

## Dependency gates

- Milestone/final LM evaluation requires a complete checkpoint directory.
- HumanEval comparison requires deterministic generation and executable
  harness validation.
- H3 training requires an accepted HRM-Code-v0 checkpoint and frozen
  retrieval-grounded data protocol.
- SWE-bench claims require valid patch application and repository test
  execution, not next-token accuracy.
- Scaling or comparator training requires a decision based on the current
  learning curve, functional metrics, time, and storage cost.

## Immediate next engineering task

Implement the W1 shared evaluation framework and its HumanEval adapter,
while defining the W4 SWE-bench adapter interfaces in parallel. This avoids
duplicating infrastructure without pretending that function synthesis and
repository repair are the same task.
