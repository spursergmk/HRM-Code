# Roadmap

## Current workstream summary

The A1 continuation-pretraining experiment and aggregate evaluation are
complete. The selected HRM-Code checkpoint reaches loss 0.98546 and next-token
accuracy 0.79300 over the frozen 296-batch validation set. Work now separates
as follows:

1. the user leads retrieval-grounded HRM-Code post-training for H3;
2. the teammate owns the CoT/Transformer model and shared HumanEval/SWE-bench
   evaluation pipeline;
3. both workstreams integrate through frozen prompts, model adapters, and
   identical downstream instances.

Data compliance, experiment records, checkpoint storage, and reporting remain
mandatory supporting work rather than separate research claims.

## Phase 0: Experimental design

**The high-level design is complete. Freeze the concrete P0 data and metric
contract before the next expensive training run.**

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

The CPT launcher, D0 audit, aggregate evaluator, preflight, and checkpoint
policy were executed successfully. The final checkpoint and aggregate metrics
are now inputs to post-training rather than pending gates.

## Phase 1: Correct aggregate evaluation infrastructure

**The aggregate code-LM evaluator is complete. The teammate owns the shared
HumanEval/SWE-bench harness; this workstream still builds its internal
localization generator and scorer in Phase 3.**

- Implement and verify complete dataset-level aggregate code validation so that
  the last logged batch is not mistaken for the full validation result.
- Build deterministic generation for HumanEval.
- Archive per-instance outputs and executable results.
- Reproduce the frozen HRM-Text reference.

Exit gate: two identical evaluation runs produce matching results within the
declared tolerance.

## Phase 2: Produce HRM-Code-v0

**Complete, with the disclosed 50M weights-only recovery.**

- Audit the current dataset and training-token accounting.
- Run capability-gated continuation pretraining with intermediate checkpoints.
- Select HRM-Code-v0 using validation and code-generation evidence.

Exit gate: the checkpoint passes the criteria in `PRETRAINING_PLAN.md` or a
documented decision accepts a negative capability result.

## Phase 3: Retrieval-grounded dataset and baseline — current priority

- First construct issue, retrieved chunks, and gold modified-file records for a
  file-localization task; add patch targets only after this pipeline passes.
- Establish BM25/oracle/noisy retrieval conditions.
- Run deterministic frozen-HRM localization generation and parsing baselines.

Exit gate: one fixed pipeline can evaluate the same retrieved evidence across
all model variants.

## Phase 4: H3 adaptation

- Add tested trainable scopes and train low-level-only, full-model, and
  high-level-only variants from the same final HRM-Code checkpoint.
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
