# Decision Log

Only accepted choices belong here. Proposed alternatives remain in
`OPEN_QUESTIONS.md`.

## 2026-07-19

### D001: Planning before further expensive training

**Decision:** The immediate task is to produce a careful, scientifically
defensible experimental plan before starting another substantial training run.

**Reason:** The 100-step run demonstrated pipeline feasibility but did not
establish a baseline or a downstream capability result.

### D002: Current pilot interpretation

**Decision:** Treat the current 100-step checkpoint and its logged accuracies as
pipeline-validation artifacts only.

**Reason:** The run consumed about 2.16% of the prepared token budget, and the
reported metric is next-token accuracy from limited validation-like batches.

### D003: Living planning directory

**Decision:** Maintain `planning/` as the source of truth and update it after
each substantive project discussion.

**Reason:** This converts conversational ideas into reviewable hypotheses,
decisions, and experimental controls.

### D004: Objective knowledge dictionary

**Decision:** Maintain `planning/KNOWLEDGE_DICTIONARY.md` and update it whenever
the user asks about an objective concept.

**Reason:** A concise cumulative glossary supports independent understanding and
prevents the same terminology from remaining opaque across later experiments.

### D005: Separate engineering recipes

**Decision:** Maintain accepted, reproducible engineering procedures in the
root-level `recipes/` directory, separate from tentative research planning.

**Reason:** Plans explain what should be tested; recipes specify exactly how an
accepted operation is executed and verified.

### D006: Approve aggregate validation as the next evaluation operation

**Decision:** The complete aggregate comparison of original HRM-Text and the
current checkpoint on one fixed held-out validation dataset is approved for
execution before interpreting or extending training results.

**Reason:** Checkpoint selection and learning-curve decisions require
dataset-level metrics rather than the final logged batch. Approval does not mean
the recipe has already been executed or verified.

### D007: Defer compliance work with a mandatory release gate

**Decision:** Detailed data-license remediation is a later project task and does
not block the private summer-school pilot. It must be completed before public
dataset/checkpoint release or commercial-use claims.

**Reason:** This protects the short deadline while keeping unresolved
provenance, attribution, and redistribution obligations explicit rather than
silently treating `unknown` as permissive.

### D008: Cloud-durable, local-active storage policy

**Decision:** Use Aliyun Drive for durable clean/ready datasets and checkpoint
archives. Treat both 50G AutoDL disks as bounded work caches; prefer CPU
streaming/cleaning and keep only the active ready dataset plus limited
checkpoints on the GPU instance.

**Reason:** The tokenized pilot is compact enough for local GPU access, whereas
duplicated intermediates and optimizer checkpoints are the main disk risks.
Direct cloud-mounted training would add latency and failure modes.

### D009: Checkpoint retention policy

**Decision:** Keep only the latest restart checkpoint and the currently selected
best checkpoint on the GPU disk. Upload milestone checkpoints, metrics, configs,
and checksums to Aliyun Drive promptly; remove older local copies only after
remote verification under an approved cleanup procedure.

**Reason:** Checkpoints, especially optimizer states, are a greater 50G-disk
risk than the current tokenized dataset. The policy preserves recovery and model
selection without accumulating every checkpoint locally.

### D010: Per-interaction archival

**Decision:** Starting with interaction `001`, archive every prompt, final
response, and execution summary in `interaction_logs/<sequence>.md`.

**Reason:** The archive makes the AI-assisted reasoning and repository changes
auditable without relying on chat history.

### D011: Seven-day pretraining budget

**Decision:** Use the already prepared 151.6M-token private pilot for exactly one
planned continuation-pretraining pass to produce HRM-Code-v0. Do not delay the
short project to acquire 500M or 1B tokens.

**Reason:** The measured run implies about 28-32 hours including overhead for
151.6M tokens. This leaves roughly five days for aggregate evaluation,
HumanEval/MBPP capability checks, retrieval-grounded data, H3 adaptation, and
reporting. A 500M run would consume most of the remaining week and a 1B run is
not expected to finish within seven days.

### D012: Conditional freeze of the current dataset

**Decision:** Do not modify the ready 151.6M-token training data by default, but
require a fast audit before the full run. Freeze it as `private-pilot-v1` only if
the audit finds no critical split corruption, missing/corrupt artifacts,
catastrophic repository/language concentration, or direct downstream benchmark
leakage. Otherwise rebuild the affected data and revise the schedule.

**Reason:** Uncontrolled last-minute curation would consume the seven-day window
and add new variables, while blindly training known-invalid data would make
downstream results uninterpretable. Audit-first is the smallest defensible
compromise.
