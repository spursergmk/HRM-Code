# Roadmap

## Phase 0: Experimental design

**Current priority. Do not begin the next expensive training run yet.**

Deliverables:

- agreed primary research question;
- accepted H1-H3 operational definitions;
- selected baseline and fairness policy;
- dataset and split design;
- context-length decision based on token statistics;
- capability gates and primary metrics;
- compute budget and stopping rules.

Exit gate: every intended run has a row in `EXPERIMENT_MATRIX.md`, a purpose,
an expected artifact, and a success/failure interpretation.

The summer-school execution is now time-boxed to seven days. The current
151.6M-token ready corpus is the full CPT budget; 500M/1B scaling is deferred so
that downstream evaluation and H3 remain deliverable.

The local one-click launcher, D0 audit, aggregate evaluator, preflight, and
step-checkpoint policy are implemented under `HRM-code/`. The remaining gate is
operational: run them on the GPU instance, require D0 to pass, and archive the
produced base metrics before approving the expensive CPT stage.

## Phase 1: Correct aggregate evaluation infrastructure

- Implement and verify complete dataset-level aggregate code validation so that
  the last logged batch is not mistaken for the full validation result.
- Build deterministic generation for HumanEval/MBPP.
- Archive per-instance outputs and executable results.
- Reproduce the frozen HRM-Text reference.

Exit gate: two identical evaluation runs produce matching results within the
declared tolerance.

## Phase 2: Produce HRM-Code-v0

- Audit the current dataset and training-token accounting.
- Run capability-gated continuation pretraining with intermediate checkpoints.
- Select HRM-Code-v0 using validation and code-generation evidence.

Exit gate: the checkpoint passes the criteria in `PRETRAINING_PLAN.md` or a
documented decision accepts a negative capability result.

## Phase 3: Retrieval-grounded dataset and baseline

- Construct issue, repository snapshot, retrieved chunks, gold locations,
  patch, and test records.
- Establish BM25/oracle/noisy retrieval conditions.
- Run localization and generation baselines.

Exit gate: one fixed pipeline can evaluate the same retrieved evidence across
all model variants.

## Phase 4: H3 adaptation

- Train low-level-only, full-model, and high-level-only variants.
- Evaluate grounding, noise robustness, reasoning retention, and efficiency.
- Perform failure analysis.

Exit gate: the H3 claim is supported, rejected, or explicitly inconclusive
according to predefined criteria.

## Phase 5: Downstream SWE-bench validation

- Validate patches on a development subset.
- Freeze prompts and decoding settings.
- Evaluate the held-out subset and populate the proposal's code-RAG table.

## Phase 6: Longer-term extensions

- Scale licensed code and retrieval-grounded data if learning curves justify it.
- Train a compute/data-matched non-HRM architecture.
- Explore supervised trajectories, rejection sampling, and eventually
  execution-grounded RL.
- Consider multilingual or human-centered issue analysis as a separate
  technology-and-humanities direction.

## Phase 7: Data compliance and release gate

- Recover per-repository provenance and license evidence.
- Rebuild or replace the pilot with a permissive-license allowlisted corpus.
- Preserve required attribution and NOTICE information.
- Apply upstream opt-out/deletion updates.
- Complete a release review before publishing data, weights, or commercial-use
  claims.

This phase may follow the private summer-school experiments but is mandatory
before public release.
