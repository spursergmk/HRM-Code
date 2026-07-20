# HRM-Code Experiment Planning Hub

This directory is the living source of truth for the research plan. It turns
project discussions into explicit hypotheses, controlled comparisons, decision
gates, and reproducible execution steps.

## Files

| File | Purpose |
|---|---|
| [`PROJECT_CHARTER.md`](PROJECT_CHARTER.md) | Scope, objectives, constraints, and intended contribution |
| [`HYPOTHESES.md`](HYPOTHESES.md) | H1-H3 definitions and falsifiable predictions |
| [`EXPERIMENT_MATRIX.md`](EXPERIMENT_MATRIX.md) | Model variants, data conditions, metrics, and comparisons |
| [`DATASET_PLAN.md`](DATASET_PLAN.md) | Current corpus audit, risks, and next dataset versions |
| [`POSTTRAINING_EXECUTION_PLAN.md`](POSTTRAINING_EXECUTION_PLAN.md) | Retrieval-grounded HRM post-training data, controls, gates, budgets, and deliverables |
| [`CAREER_PORTFOLIO_STRATEGY.md`](CAREER_PORTFOLIO_STRATEGY.md) | Time-boxed path from summer-school artifact to independently explainable internship evidence |
| [`STORAGE_STRATEGY.md`](STORAGE_STRATEGY.md) | Small-disk data lifecycle across CPU, cloud, and GPU |
| [`PRETRAINING_PLAN.md`](PRETRAINING_PLAN.md) | How to produce and select HRM-Code-v0 |
| [`PARALLEL_WORKSTREAMS.md`](PARALLEL_WORKSTREAMS.md) | Work that can proceed safely while an expensive run is active |
| [`COT_BASELINE_SELECTION.md`](COT_BASELINE_SELECTION.md) | Meaning, candidates, fairness rules, and smoke gate for the proposal's CoT baseline |
| [`MATCHED_TRANSFORMER_CONTROL.md`](MATCHED_TRANSFORMER_CONTROL.md) | Practical CoT reference versus same-CPT and from-scratch architecture controls |
| [`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md) | Valid evaluation procedures and metric definitions |
| [`KNOWLEDGE_DICTIONARY.md`](KNOWLEDGE_DICTIONARY.md) | Concise record of objective concepts asked about |
| [`ROADMAP.md`](ROADMAP.md) | Ordered phases, gates, and deliverables |
| [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md) | Unresolved choices that must not be silently assumed |
| [`DECISIONS.md`](DECISIONS.md) | Accepted decisions and their reasons |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed after each substantive discussion |

## Update protocol

After every substantive interaction about this project:

1. Update the relevant planning file rather than leaving the conclusion only in
   chat.
2. Add a dated entry to `CHANGELOG.md`.
3. Add an entry to `DECISIONS.md` only when a choice has actually been accepted.
4. Put unresolved alternatives in `OPEN_QUESTIONS.md`.
5. Keep scientific claims, experimental design, and engineering commands
   separate.
6. Do not start an expensive run unless its row exists in
   `EXPERIMENT_MATRIX.md` and its success criterion is defined.
7. Add objective knowledge questions to `KNOWLEDGE_DICTIONARY.md`.
8. Move engineering steps to the root-level `recipes/` directory only after the
   procedure is accepted; keep tentative procedures here.

The directory structure may be reorganized as the project develops. Links and
this index must be updated when that happens.
