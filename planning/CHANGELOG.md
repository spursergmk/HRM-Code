# Planning Changelog

## 2026-07-19 - Local HRM-code experiment package implemented

- Created `HRM-code/` with an AutoDL environment helper, explicit path/config
  template, preflight, benchmark fingerprint builder, D0 data audit, staged
  launcher, metric comparison, and documentation.
- Extended `pretrain.py` with weights-only DCP initialization and token-based
  milestone snapshots.
- Added aggregate evaluation support for model-only milestone checkpoints.
- Fixed the current run accounting at 4,627 complete global batches,
  151,617,536 consumed positions, and a dropped 24,831-token tail.
- Added synthetic D0 tests covering a passing private-pilot corpus and a
  blocked exact benchmark match.
- Deferred GitHub authentication, branch creation, commit, push, and PR at the
  user's request.

## 2026-07-19 - HRM-code implementation publish preflight

- Began the requested standalone `HRM-code/` implementation and GitHub publish
  workflow.
- Installed GitHub CLI 2.73.0, but detected that it is not authenticated.
- Paused before branch creation, code implementation, staging, committing, or
  pushing, as required by the authenticated publication workflow.

## 2026-07-19 - One-click readiness audit

- Distinguished a technically runnable launcher from a scientifically ready
  experiment.
- Confirmed that current checkpointing occurs only at epoch end.
- Marked the audit and 151.6M training rows blocked until audit tooling,
  original-model aggregate evaluation, and milestone checkpointing are ready.
- Recommended weights-only 50M/100M snapshots and a final full resumable
  checkpoint rather than three independent training runs.

## 2026-07-19 - Retrieval context conditions clarified

- Clarified that oracle, normal retrieval, and 25%/50% noise are controlled
  retrieval-evaluation conditions, not StarCoderData pretraining filters.
- Defined oracle context as gold-location upper-bound evidence and normal
  context as output from a fixed inference-time retriever.
- Proposed a fixed-token-budget definition for irrelevant-context ratios while
  preserving decisive evidence.
- Distinguished distraction noise from removing the decisive evidence.

## 2026-07-19 - Audit-before-freeze clarification

- Corrected the impression that the current ready dataset needs no scrutiny.
- Distinguished a non-mutating dataset audit from a versioned dataset rebuild.
- Added a mandatory D0 audit pass/fail gate before the 151.6M-token run.
- Added direct benchmark decontamination and concentration checks to the gate.
- Kept non-critical pilot limitations disclosed rather than attempting an
  uncontrolled full rebuild inside the seven-day deadline.

## 2026-07-19 - Seven-day scope and interaction archive

- Established sequence-only per-interaction prompt/response/execution logs.
- Clarified that HumanEval/MBPP are downstream executable evaluations, not
  StarCoderData training phases.
- Fixed the short-project CPT budget at one 151.6M-token pass with aggregate
  validation at 50M, 100M, and 151.6M tokens.
- Scheduled HumanEval/MBPP only before and after CPT.
- Deferred 500M/1B data scaling to preserve time for retrieval-grounded and H3
  experiments within the remaining seven days.

## 2026-07-19 - Shards, milestones, and checkpoint retention

- Clarified data shards, SHA-256 integrity checks, model parameters versus
  training tokens, and token-based capability milestones.
- Recorded approval of the latest-plus-best local checkpoint retention policy.
- Clarified that a 1B-token ready dataset is about 4GB and normally fits locally;
  rolling shard downloads are intended for larger storage pressure.
- Added a candidate 0/25M/50M/100M/151.6M milestone schedule for the pilot and
  separated validation-based stopping decisions from shard rotation.
- Added measured-throughput-based single-GPU duration estimates as a planning
  input; final budgets still require a fresh benchmark.

## 2026-07-19 - Small-disk storage strategy

- Scheduled data compliance as a later but mandatory pre-release phase.
- Added a three-tier raw/clean/ready data lifecycle across CPU, Aliyun Drive,
  and GPU storage.
- Recommended CPU streaming/cleaning and GPU-local active tokenized data, with
  direct GPU processing retained as a bounded fallback.
- Added a 10G emergency free-space watermark and checkpoint offload policy.
- Added streaming processing and active dataset caching to the knowledge
  dictionary.

## 2026-07-19 - License-impact clarification

- Added training-data licensing to the objective knowledge dictionary.
- Clarified that `license=unknown` means permission is unresolved rather than
  permissive, affecting redistribution, checkpoint release, commercial use,
  reproducibility, and institutional risk.

## 2026-07-19 - Current dataset audit and improvement plan

- Recorded explicit approval of the aggregate-validation operation.
- Documented the current StarCoderData-derived corpus, implemented cleaning,
  repository split, PrefixLM conversion, statistics, and license limitation.
- Separated verified properties from missing data-card information.
- Added staged improvements for licensing, benchmark decontamination,
  near-duplicate removal, quality filtering, task mixtures, and long context.
- Added repository splitting, exact deduplication, and PrefixLM samples to the
  knowledge dictionary.

## 2026-07-19 - Knowledge and recipe systems

- Added a cumulative objective-knowledge dictionary and backfilled core terms
  already discussed.
- Added the rule that every objective knowledge question updates the dictionary.
- Separated accepted engineering procedures into the root-level `recipes/`
  directory.
- Clarified aggregate evaluation as numerator/denominator aggregation over the
  declared evaluation set rather than reading the final logged batch.
- Added an initial aggregate-validation recipe with explicit verification
  checks.

## 2026-07-19 - Initial planning system

- Created the planning hub and update protocol.
- Recorded the proposal alignment and corrected interpretation of the pilot.
- Integrated H1, H2, and the complete H3 validation design.
- Created staged matrices for pretraining, base capability evaluation,
  retrieval-grounded adaptation, and SWE-bench validation.
- Added HRM-Code-v0 capability gates, context-extension policy, and evaluation
  rules.
- Recorded unresolved scientific, data, baseline, compute, and metric choices.
- Made careful experimental planning the current project phase.
## 2026-07-19 — GitHub authentication recheck

- Rechecked GitHub CLI authentication after the user reported that connection was complete.
- The configured `spursergmk` account is present, but its token is invalid.
- Repository implementation and publication remain paused until `gh auth status` succeeds.
