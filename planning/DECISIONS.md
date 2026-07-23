# Decision Log

Only accepted choices belong here. Proposed alternatives remain in
`OPEN_QUESTIONS.md`.

## 2026-07-21

### D019: Preserve clean dev and pair each control on its eligible subset

**Decision:** Keep every deterministic clean dev row that passes gold-file
coverage. Construct oracle, noise25, noise50, and evidence-ablation rows
independently; each control is evaluated only on IDs for which it is valid and
is paired against those same IDs' clean prompts. Require at least 50 clean dev
rows and 10 rows per control before training.

**Reason:** Requiring every clean dev row to support every control reduced about
222 clean candidates to roughly 10 joint survivors. That makes the primary
clean Recall@5 and bootstrap interval unusable. Eligible-subset pairing keeps
the main dev set statistically useful without comparing a control against a
different clean population.

### D018: Increase the pre-training internal-dev candidate ratio to 10%

**Decision:** Before any post-training, rebuild localization data with a 10%
hash-based dev-candidate ratio, while retaining only dev rows for which all
clean/oracle/noise25/noise50/ablation conditions can be constructed. Keep the
remaining accepted clean rows in train.

**Reason:** With the original 2% ratio, all roughly 41 candidate rows failed
the strict matched-control construction, yielding 1,813 train rows but zero dev
rows. A larger predeclared candidate pool is required for a usable paired
evaluation set; this change occurs before training and does not inspect model
outcomes.

### D017: Use evaluated model-only checkpoints for post-training

**Decision:** Save post-training checkpoints without optimizer state, rotate
smoke/overfit/pilot artifacts after their generated predictions and configs are
archived, and retain the three final Low/Full/High models. Evaluate then remove
the 50% milestone by default.

**Reason:** Six pilot checkpoints plus three main checkpoints would otherwise
exceed the roughly 33 GiB free server disk. The post-training runs are short
enough to restart, while model-only checkpoints preserve evaluation and model
handoff. Deletion is restricted to generated ephemeral paths and requires an
existing parsed evaluation artifact.

### D016: Re-rank published candidates with local deterministic BM25

**Decision:** Treat `SWE-bench_bm25_13K` as a source of retrieved candidate
files, parse its file markers, and deterministically re-rank those candidates
from the issue plus file path/content before 4K packing.

**Reason:** The published serialized text does not preserve upstream numeric
BM25 scores or ranking. Using filename order as retrieval rank would bias the
context arbitrarily. Local scores are recorded and explicitly distinguished
from upstream scores.

### D015: Budget localization SFT by packed sequence tokens

**Decision:** Define the 1M pilot and 5M/10M main budgets as packed model-input
token positions, including prompt and response, because this is what the current
trainer uses for global batches and optimizer-step accounting. Also report
supervised response tokens and example counts separately.

**Reason:** Localization responses are much shorter than retrieved-code prompts.
Calling the budget "supervised tokens" would imply a radically larger and
ambiguous compute budget that the current trainer does not enforce.

### D014: SFT first; GRPO only as a gated extension

**Decision:** Use target-only cross-entropy SFT for the initial retrieval-
grounded localization and patch-generation experiments. Do not add GRPO to the
core H3 matrix.

**GRPO gate:** Reconsider GRPO only after SFT produces useful parseable
generations, deterministic rollout and verifiable reward infrastructure exists,
reward-hacking controls are frozen, and an equal-data SFT-versus-SFT+GRPO
comparison is affordable.

**Reason:** The current data already contains direct gold targets. SFT is the
lowest-variance, lowest-compute way to test which HRM module should adapt. GRPO
would add generation, reward, and optimization confounders before that basic
causal question is answered.

## 2026-07-20

### D013: Start HRM retrieval-grounded post-training with localization

**Decision:** Move the user's active workstream from continuation pretraining
to retrieval-grounded HRM post-training. Use issue-plus-BM25-context to ranked
modified-file generation as the first falsifiable task, then add unified-diff
generation only after localization passes its data and evaluation gates.

**Controls:** Compare frozen HRM-Code, low-level-only, full-model, and
high-level-only variants from the same final checkpoint. Keep the existing 4K
context window, use only the declared SWE-bench training split for gradients,
and freeze held-out prompts and metrics before training.

**Responsibility:** The teammate owns the CoT/Transformer model and shared
HumanEval/SWE-bench harness; the user owns HRM post-training and its internal
grounding evaluation. The workstreams integrate after producing loadable model
artifacts and fixed adapters.

**Rationale:** Localization directly tests evidence use and isolates failure
causes. Immediate end-to-end repair would entangle retrieval, truncation, patch
formatting, repository setup, and execution, making a short negative result
scientifically ambiguous.

### D011: CoT-LLM model training delegated to the Russian teammate

**Decision:** The teammate will deliver one loadable CoT-capable Transformer
model. The recommended scientific path is continuation pretraining of an open
roughly 1-1.6B general instruction Transformer on the same accepted code-file
manifest, followed by shared HumanEval and SWE-bench/Lite evaluation.

**Reason:** A mature frozen industrial code model is useful as a practical
reference but is too confounded to serve as the only comparison for the early
HRM-Code pilot. A same-corpus Transformer adaptation provides a more informative
pre/post control.

**Allowed autonomy:** The teammate may choose a different checkpoint,
optimizer, implementation, retention mixture, or instruction-recovery stage if
the choice is documented and follows the project logic. The required outcome is
one reproducible loadable model artifact, not a guaranteed positive result.

### D010: Three main downstream workstreams

**Decision:** After the running HRM-Code CPT is evaluated and a checkpoint is
selected, organize the project around three main workstreams:

1. build the shared HumanEval and SWE-bench/Lite evaluation system, including
   the frozen practical CoT reference;
2. post-train HRM-Code on retrieval-grounded data and test the H3 controls;
3. continue-pretrain a comparable Transformer starting checkpoint on the same
   accepted code corpus, beginning with a small pilot before approving the full
   budget.

**Reason:** These workstreams respectively establish functional capability,
test the proposal's central adaptation hypothesis, and provide a more controlled
non-HRM comparison. They share infrastructure while preserving their distinct
scientific questions.

### D009: MBPP removed from the active evaluation matrix

**Decision:** Do not implement or run MBPP in the current summer-school
experiment. Keep HumanEval as the function-level sanity check and SWE-bench/
SWE-bench Lite as the repository-repair targets.

**Reason:** Table 2 of the proposal requires HumanEval but does not contain an
MBPP result column. Removing MBPP reduces engineering scope without removing a
required table deliverable. Existing MBPP fingerprints in the D0 contamination
audit remain harmless additional screening and do not create an evaluation
task.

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
HumanEval capability checks, retrieval-grounded data, H3 adaptation, and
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

### D020: Fail-closed unattended post-training

**Decision:** Permit an overnight end-to-end run only through a locked runner
that rebuilds and deeply validates the data before training. Stop on any failed
stage, require at least 5M packed train tokens, 50 clean dev examples, and 10
examples per control, and refuse to overwrite existing main checkpoints.

**Reason:** Unattended compute is useful only if transient download failures do
not create partial data and weak evaluation data cannot silently advance into
expensive training. Automatic cleanup must remain limited to reproducible
post-training intermediates.

### D021: Separate SWE-bench control and execution planes under 80G

**Decision:** Keep inference, manifests, post-training data, predictions, and
compact results on the 80G instance, but use the official cloud execution path
for Docker-based repository tests. Freeze a disjoint 20-instance development
set and a deterministic, repository-stratified 50-instance final 4K-compatible
subset. Report it as `SWE-bench-Lite-4K-50`, not as the official Lite score.

**Reason:** The official local harness recommends more storage than the entire
instance disk, and containerized providers may also deny nested Docker. A
control/execution split retains reproducible official grading while preserving
space for weights and matched patch-SFT experiments.

### D022: Patch SFT follows the frozen executable contract

**Decision:** Preserve localization as P0, then add a P1 target-only SFT stage
whose outputs are complete unified diffs. Compare low-only and full-model patch
adaptation from the selected localization checkpoint using the same 4K data and
evaluation manifests. Defer GRPO/RLVR and context extension.

**Reason:** The official harness scores patches, not file lists. A valid/apply
gate must precede expensive main runs, and executable rewards are not reliable
until patch generation itself is stable.

### D023: Self-owned Transformer-CoT rescue baseline

**Decision:** Independently prepare Qwen2.5-Coder-1.5B-Instruct as the frozen
practical CoT baseline and, after HRM GPU work finishes, full-SFT it on the same
canonical P0 localization rows with its native tokenizer. Treat same-corpus
151.6M-token Transformer CPT as optional rather than the rescue critical path.

**Reason:** A mature, standard-Transformers, Apache-2.0 model minimizes the risk
that a teammate delay leaves the proposal without a runnable CoT baseline. Its
different pretraining and larger size are disclosed, so it cannot support a
pure architecture claim; a random 1B control would not become useful under the
remaining data/time budget.

### D024: OLMo 2 1B Instruct for matched Transformer CPT

**Decision:** Use `allenai/OLMo-2-0425-1B-Instruct` for the explicitly required
same-scale continuation-pretraining workstream. Retokenize the same canonical
97,580 accepted files, preserve the 4K context and one-pass exposure, pilot
`1e-5`/`2e-5` for 10M native tokens each, then gate the complete pass on code
learning, instruction retention, throughput, and 20G free-space reserve.

**Reason:** OLMo is close in scale, natively 4K, Apache-2.0, standard
Transformers-compatible, and accompanied by open training artifacts. Its
instruction/RLVR start can serve CoT prompts before and after CPT. Qwen Coder
remains a mature practical reference; OLMo provides the less code-specialized
before/after adaptation comparison.

### D025: Train OLMo on a dedicated instance and hand off verified artifacts

**Decision:** Run OLMo native retokenization and CPT on a second GPU instance.
Exchange immutable canonical input manifests through cloud storage, then upload
one Hugging Face final model package and one latest exact-resume checkpoint with
SHA256 manifests. The primary instance downloads into staging and validates
hashes/load/generation before registration.

**Reason:** This parallelizes the critical path without risking the active HRM
process or duplicating incompatible HRM token IDs. Versioned, atomic artifact
handoff makes the result reproducible and prevents partial cloud transfers from
being mistaken for usable checkpoints.

### D026: Freeze functional evaluation before patch SFT

**Decision:** Use the pinned official OpenAI HumanEval evaluator for one-sample
temperature-zero pass@1, and freeze disjoint 20-development/50-final
4K-compatible subsets from SWE-bench Lite before model comparison. Keep model
generation and compact artifacts on the 80G GPU instance; run the official
SWE-bench Docker harness on a separate >=120G execution host or supported cloud
path. Train patch-SFT only on the retrieval dataset's train split, compare low
and full scopes from the identical localization-low start, and never use the
final 50 for selection.

**Reason:** Executable evaluation is the missing evidence between token/local-
ization metrics and repository repair. Freezing the manifests and separating
the execution plane makes the result reproducible under the disk limit, while
the shared initialization and test firewall preserve a meaningful controlled
comparison.

### D027: Use one patch-v1 pass instead of padding to 5M tokens

**Decision:** Set both low and full patch-SFT main runs to the maximum matched
complete-step budget supported by one normalized, rebuilt patch-v1 train pass at
global batch 16,384, subject to the prepared sampler's fail-closed available-
step report. Retain 1M-token pilots. Do not repeat a prefix of the dataset solely
to reach the earlier round 5M target. Freeze the exact step count only after the
wrapper-free manifest exists.

**Resolved count:** The normalized rebuild contains 4,650,846 packed train
tokens, so the nominal one-pass ceiling is 283 complete steps or 4,636,672
tokens. The prepared multipack sampler must still report at least 283 before
this becomes the executed budget.

**V3 replacement:** After preserving trailing context whitespace and enforcing
strict-valid targets, V3 contains 4,613,218 estimated packed train tokens. The
new nominal ceiling is 281 complete steps or 4,603,904 tokens, pending V3
prepared-sampler confirmation. This supersedes the V2 count above.

**Reason:** The accepted train split contains 4,652,937 packed tokens. Quietly
repeating about 7.5% of the data changes exposure and ordering for no scientific
benefit. A matched one-pass low/full comparison is simpler to reproduce and
describe.

### D028: Advance full-scope patch SFT through a fail-closed V3 night run

**Decision:** Treat low-scope patch adaptation as a negative diagnostic after
its 16-example structural failure. On strict-valid V3, run two 62-step
full-scope pilots (`1e-5`, `3e-5`), select only from the frozen internal dev
proxy, and run one 281-step full-scope main model. Generate HumanEval retention
artifacts and frozen SWE-dev predictions, but do not access final-50 or claim
executable SWE-bench results during the unattended run.

**Reason:** Full scope demonstrated that the trainer can learn exact valid
patches, while low scope did not. Sequential pilots with immediate deletion of
evaluated temporary checkpoints fit the 80G disk. Strict data/hash/budget/disk
gates prevent a long unattended run from continuing after a broken prerequisite.

### D029: Close full-diff scaling and run HumanEval before oracle-span rescue

**Decision:** Preserve the failed V3 full-diff result and stop adding patch-SFT
steps. Execute the frozen deterministic HumanEval matrix for CPT,
localization-low/full/high, and patch-main. Then run one bounded oracle-span
pilot comparing the frozen localization-low start with 50-step low- and
full-scope adaptation. Do not call oracle-span results SWE-bench resolution.

**Reason:** The main patch model exhausted its generation budget on 84.2% of
held-out examples and produced no valid diff, so more identical training is not
justified. HumanEval establishes retention first. Oracle-span removes retrieval,
diff serialization, and hunk-count confounds so conditional edit generation and
termination can be tested cheaply.
