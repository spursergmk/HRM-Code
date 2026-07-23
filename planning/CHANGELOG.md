# Planning Changelog

## 2026-07-21 - Dedicated OLMo training instance approved

- Split OLMo CPT from the primary HRM/SWE-bench instance.
- Defined canonical-data input handoff and native OLMo retokenization.
- Defined separate final-model and exact-resume cloud packages with SHA256,
  commit, data, config, environment, and token-accounting metadata.
- Added staged download and load/generation verification before main-instance
  use.

## 2026-07-21 - OLMo starter selected for Transformer CPT

- Selected OLMo 2 1B Instruct as the same-scale, native-4K, Apache-2.0
  Transformer starter.
- Separated it from the mature Qwen Coder practical baseline.
- Defined same-file native retokenization, masked-target causal CPT, two 10M
  learning-rate pilots, one-pass training, milestones, retention gates, and an
  80G storage envelope.
- Preserved difference-in-differences rather than raw cross-tokenizer loss as
  the comparison logic.

## 2026-07-21 - Self-owned Transformer-CoT rescue plan

- Removed teammate delivery as the only route to a proposal-facing CoT model.
- Selected Qwen2.5-Coder-1.5B-Instruct for the time-boxed self-owned practical
  baseline and retained DeepSeek-Coder-1.3B-Instruct as teammate/backup.
- Defined frozen direct/CoT inference, Qwen-native P0 SFT, and later shared P1
  patch-SFT stages with explicit fairness and claim boundaries.
- Deferred random-from-scratch and 151.6M-token matched Transformer CPT until
  after the mandatory baseline and executable evaluation artifacts exist.

## 2026-07-21 - P0 checkpoint dual-use boundary

- Classified final localization checkpoints as immutable component-study
  evidence and reusable weight initializations for P1 patch SFT.
- Distinguished new-task warm-starting from exact optimizer-state resumption.
- Required separate run names, outputs, manifests, and optimizers for P1.

## 2026-07-21 - 80G SWE-bench and patch-SFT plan

- Abandoned context extension for the short sprint.
- Designed a local-control/cloud-execution SWE-bench architecture that avoids
  storing Docker images on the 80G instance.
- Defined a reproducible 20-development/50-final constrained evaluation with a
  strict claim boundary and failure funnel.
- Added a 4K complete-diff SFT contract and matched Low/Full patch-training
  matrix with overfit, format, application, and retention gates.

## 2026-07-21 - Internal clean-shard handoff recipe

- Added a reproducible ZIP, integrity-check, and private-transfer procedure for
  the 13 clean Parquet shards.
- Prohibited committing the dataset archive to GitHub.
- Carried forward the `unknown`-license restriction: internal team research
  only until provenance and release review are complete.

## 2026-07-21 - SWE-bench and context-extension dependency boundary

- Separated model/agent patch inference from the official Docker evaluation
  harness.
- Recorded that the current 50G instances are unsuitable for a conventional
  local SWE-bench harness cache and should use separate/cloud evaluation.
- Kept context extension outside the four-day critical path while allowing an
  isolated 6K/8K feasibility branch after the 4K artifacts are frozen.
- Required any patch SFT data to match the frozen inference schema without
  using held-out benchmark patches or results for training/model selection.

## 2026-07-21 - Post-training closure boundary

- Distinguished completion of localization SFT from completion of end-to-end
  repository repair.
- Required all matched model variants, controls, and retention checks before
  treating H3 localization work as closed.
- Recorded that a missing SWE-bench harness narrows the claim but does not
  invalidate the internal component experiment.

## 2026-07-21 - Python 3.12 inference annotation repair

- Corrected the inference generator annotation to provide yield, send, and
  return types, allowing the module to import under Python 3.12.
- Preserved the validated build and prepared dataset for another resume run.

## 2026-07-21 - Overnight evaluation import and resume repair

- Fixed repository-root Python imports for localization evaluation and frozen-
  weight checks.
- Added a validated resume mode that preserves completed build/prepare outputs.
- Required resume mode to repeat data and prepared-artifact verification before
  proceeding to GPU evaluation and training.

## 2026-07-21 - Control conditions changed to paired eligible subsets

- Rejected the technically passing but scientifically weak build with only
  about 10 jointly eligible dev instances.
- Preserved all clean dev rows and made each oracle/noise/ablation control an
  independently eligible subset of clean dev.
- Added paired within-instance control effects and bootstrap intervals, plus
  hard gates of 50 clean dev and 10 examples per control.

## 2026-07-21 - Dev/control data gate repaired

- Rejected the failed 1,813-train/0-dev build rather than training without a
  held-out generation set.
- Increased the deterministic dev-candidate ratio from 2% to 10% before any
  model adaptation, while continuing to require the same instances across all
  five evaluation conditions.
- Allowed an empty retrieved-code body as a valid evidence-ablation condition.
- Added token-prefix fallback for oversized single-line files and recorded a
  0.20 tolerance around requested irrelevant-code token ratios.

## 2026-07-21 - Fixed-prompt overflow made row-local

- Found a source instance whose fixed task, issue, special tokens, and unusually
  long multi-file JSON target exceeded 4,096 tokens before any code was packed.
- Changed this expected data-quality boundary from a fatal assertion into the
  `fixed_prompt_or_response_overflow` rejection reason.
- Preserved the hard 4K assertion for every accepted row; no sample is silently
  truncated beyond the declared issue/code rules.

## 2026-07-21 - Inspection iterator shutdown fixed

- Confirmed that the first 20-row inspection artifacts were fully written
  before a Hugging Face streaming prefetch thread crashed during interpreter
  shutdown.
- Changed only the bounded inspection stage to non-streaming loading so early
  termination cannot leave a background HTTP request alive.
- Kept the complete build streaming because it naturally exhausts the source
  split and avoids retaining the complete dataset locally.

## 2026-07-21 - Post-training repository implemented

- Added a pinned streaming localization-data builder with local BM25 reranking,
  exact HRM token accounting, a 128-token generation reserve, leakage controls,
  stable train/dev split, SHA256 manifests, and clean/oracle/noise/ablation data.
- Added Low/Full/High trainable scopes, model-only post-training checkpoints,
  frozen-parameter equality checks, deterministic generation metrics, pilot LR
  selection, retention comparison, and unit tests.
- Added a gated server launcher and full recipe from 20-row inspection through
  the 5M-token main matrix.
- Adopted evaluated ephemeral-checkpoint rotation to fit the remaining 33 GiB
  disk while retaining final Low/Full/High models and all small evidence files.

## 2026-07-21 - Post-training token budget corrected

- Redefined the 1M pilot and 5M/10M main budgets as packed sequence tokens,
  matching the trainer's actual global-batch and step accounting.
- Required separate reporting of packed tokens, supervised response tokens, and
  examples because localization targets are much shorter than retrieved prompts.
- Prevented the phrase "5M supervised tokens" from silently expanding the
  planned compute by orders of magnitude.


## 2026-07-21 - Post-training context and row contract clarified

- Defined the 4K constraint over special tokens, instruction, and response for
  training and over prompt plus generation budget for inference.
- Required final serialization and hard length assertions with the HRM
  tokenizer, plus chunk-boundary truncation and rejection accounting.
- Classified 6K input as a separate length-stress condition rather than a
  controlled noise experiment for the current 4K checkpoint.
- Added the canonical localization JSONL fields and separated protected gold
  patch/test sources from model input.


## 2026-07-21 - Internship-value extension strategy added

- Recommended retaining HRM-Code as one of two or three deep portfolio projects
  while limiting the post-summer extension to roughly four to six focused weeks.
- Reframed its value around transferable data, training, post-training,
  evaluation, and debugging skills rather than publication or HRM novelty.
- Added an independent-understanding completion gate and recommended moving next
  to an Agent-execution project instead of scaling CPT indefinitely.


## 2026-07-21 - Independent-submission boundary recorded

- Clarified that faculty supervision is generally not a prerequisite for
  submission, while the authors retain full responsibility for validity and
  compliance.
- Added unresolved checks for collaborator authorship, summer-school project
  ownership, institutional affiliation, and venue-specific AI disclosure.
- Recorded that an AI assistant cannot be an author and cannot replace human
  accountability or independent review.


## 2026-07-21 - Publication readiness assessed

- Classified the current outcome as a credible summer-school/portfolio
  engineering artifact rather than a completed research paper.
- Defined controlled H3 results, downstream generation metrics, uncertainty,
  reproducibility, and failure analysis as the minimum path toward a legitimate
  workshop or student-track submission.
- Kept venue selection open until results exist and explicitly rejected using
  predatory publication as a substitute for evidence.


## 2026-07-21 - Post-training algorithm staged

- Selected ordinary target-only cross-entropy SFT for the initial H3
  localization and patch experiments.
- Deferred GRPO until SFT yields useful structured generations and rollout,
  verifiable reward, reward-hacking, and equal-data comparison infrastructure
  exists.
- Clarified that code execution rewards without human preference data constitute
  RLVR rather than RLHF in the strict sense.


## 2026-07-20 - Retrieval-grounded post-training replanned

- Removed the teammate-owned CoT/Transformer training and shared downstream
  harness from the user's immediate engineering path.
- Selected issue-plus-BM25-context to ranked modified-file generation as the
  first post-training task, with patch generation gated on localization.
- Specified a 4K HRM-token context policy, clean/oracle/noisy/ablation
  conditions, frozen/low/full/high controls, trainable-scope implementation,
  equal pilot tuning, 5M-token initial budgets, and retention guardrails.
- Made the audited data builder and deterministic frozen baseline prerequisites
  for any expensive post-training run.


## 2026-07-20 - HRM-Code aggregate post-CPT evaluation complete

- Evaluated the 50M-token milestone and final HRM-Code checkpoint on exactly
  the same 296 held-out batches as the frozen HRM-Text reference.
- Recorded base/50M/final loss of 1.73460/1.03827/0.98546 and next-token
  accuracy of 0.71035/0.78514/0.79300.
- The final checkpoint improved accuracy by 8.27 percentage points and reduced
  loss by 0.74914; this establishes held-out code language-modeling improvement,
  not functional correctness or repository-repair ability.
- No 100M milestone result was present in the generated comparison, so the
  available learning curve contains base, 50M, and final points.

## 2026-07-20 - Russian teammate CoT-model handoff

- Created a detailed English/Russian explanation of data provenance, cleaning,
  PrefixLM construction, audited statistics, HRM training configuration,
  baseline metrics, observed duration, interruption, and recovery semantics.
- Delegated delivery of one CoT-capable Transformer model to the teammate.
- Recommended same-corpus continuation pretraining of a comparable general
  instruction Transformer while allowing documented exploration consistent
  with the project logic.
- Defined the minimum model artifact, reproducibility, logging, before/after
  evaluation, and model-card requirements.

## 2026-07-20 - Billing interruption and resume semantics

- Recorded that the active A1 run stopped when the AutoDL balance was exhausted.
- Clarified that 50M/100M milestone snapshots are weights-only and cannot
  provide exact optimizer/carry/dataloader continuation.
- Added the requirement for one rolling full recovery checkpoint in future
  long runs, separate from model-only evaluation milestones.
- Deferred the recovery choice until the remote checkpoint inventory and last
  completed step are inspected.

## 2026-07-20 - 50M warm-start recovery implemented

- Verified a complete 4.5G weights-only snapshot at step 1,526 and interruption
  at logged step 2,360.
- Added recovery step accounting, deterministic data-prefix skipping, reset-
  optimizer warmup, progress restoration, and a guarded recovery launcher.
- The recovery redoes steps 1,527 onward from the 50M model state and remains
  explicitly non-exact because Adam moments and RNG state were not checkpointed.

## 2026-07-20 - Three downstream workstreams accepted

- Consolidated the project after A1 into evaluation, HRM retrieval-grounded
  post-training, and same-corpus Transformer continuation control.
- Kept final HRM-Code evaluation/checkpoint selection as prerequisite task zero.
- Required a 10M-25M-token Transformer pilot before approving a full matching
  run.
- Classified data compliance, storage, experiment records, and reporting as
  mandatory supporting work.

## 2026-07-20 - Two-baseline strategy for an early HRM-Code model

- Clarified that CoT is a prompting/post-training behavior rather than an
  architecture and that HRM-Text weights cannot initialize a Transformer.
- Separated the mature practical CoT reference from a same-CPT Transformer
  control and a prohibitively expensive from-scratch architecture control.
- Proposed pre/post paired evaluation and difference-in-differences rather than
  interpreting unequal final scores as a pure architecture effect.
- Kept the starting Transformer checkpoint, base-versus-instruct choice, and
  compute-normalization rule open pending a small pilot.

## 2026-07-20 - MBPP removed and CoT baseline interpreted

- Re-read and visually inspected the proposal PDF: CoT LLM is an unspecified
  baseline category, not a named model.
- Removed MBPP from the active evaluation matrix because Proposal Table 2
  requires HumanEval, SWE-bench, and SWE-bench Lite.
- Documented separate practical-CoT and architecture-matched baseline roles.
- Shortlisted DeepSeek-Coder-1.3B-Instruct as the primary practical candidate,
  Qwen2.5-Coder-1.5B-Instruct as backup, and rejected StarCoder2-3B as the
  primary match due to size and lack of instruction tuning.

## 2026-07-20 - Code benchmark knowledge guide

- Added a reusable comparison of HumanEval, MBPP, SWE-bench, and SWE-bench
  Lite, covering task shape, outputs, execution, metrics, capabilities, costs,
  confounds, and project role.
- Added MBPP and SWE-bench Lite to the concise knowledge dictionary.
- Recorded the requirement to pin SWE-bench Lite revision and instance IDs
  because dataset variants may evolve.

## 2026-07-20 - Unified executable-code evaluation design

- Clarified that HumanEval/MBPP and SWE-bench/Lite share executable downstream
  evaluation infrastructure but differ in task level and executor requirements.
- Revised W1 into a shared framework with separate function-generation and
  repository-repair adapters.
- Kept HumanEval/MBPP on the immediate critical path while allowing a small
  SWE-bench development adapter to be prepared concurrently.

## 2026-07-20 - Parallel workstreams during A1 training

- Separated scientific dependencies from engineering tasks that can run in
  parallel while the GPU performs continuation pretraining.
- Prioritized protecting the active run, preparing HumanEval/MBPP evaluation,
  freezing result schemas, specifying H3 data, designing a small SWE-bench
  development pipeline, and writing matched-comparator fairness rules.
- Selected the functional evaluation harness as the next engineering task
  because it is immediately required when A1 finishes.

## 2026-07-20 - Thought-seed asset class added

- Added `seeds/` for ideas inspired by the project that are worth preserving
  but are not yet commitments to research, learning, or implementation.
- Distinguished seeds from planning, reusable knowledge, recipes, and the
  concise knowledge dictionary.
- Captured S001: safely connecting local VS Code/Codex to remote AutoDL
  workspaces over SSH for controlled training operations.
- Kept S001 outside the current training critical path.

## 2026-07-19 - Reusable engineering knowledge layer added

- Distinguished the concise objective-term dictionary from long-form reusable
  engineering knowledge documents.
- Added `knowledge/experiment_launch_and_monitoring.md`, synthesizing the
  executed clone/config/preflight/audit/baseline/smoke/launch/monitoring flow.
- Organized the experience around failure models, evidence, transferability,
  and operational checklists rather than project-specific copy-paste commands.

## 2026-07-19 - Aggregate baseline and smoke passed

- Recorded the frozen HRM-Text aggregate validation baseline: loss 1.7345972,
  next-token accuracy 0.7103467, exact-response accuracy 0, over 296 batches.
- Replaced the earlier ten-batch last-summary proxy as the official pre-CPT
  code-LM reference.
- Confirmed a one-step 32,768-token global-batch smoke run completed in 23.56
  seconds with forward, backward, optimizer, W&B offline logging, and no OOM.
- Marked A1 ready to launch; extrapolated 4,627 steps to about 30.3 hours of
  pure training time before checkpoint overhead.

## 2026-07-19 - D0 audit passed on AutoDL

- Recorded the first executed D0 report for `hrm_code_100m_v2` and the prepared
  validation split.
- Confirmed ready-data integrity, repository split isolation, zero normalized
  exact duplicates, and zero exact file matches against 3,141 HumanEval/MBPP
  fingerprints.
- Confirmed concentration stayed below the declared thresholds: Python 29.94%
  and the largest repository 0.2424% of train normalized bytes.
- Retained the private-only unknown-license warning and the limitation that the
  contamination scan does not detect near-duplicates or embedded fragments.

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

## 2026-07-21 - Gated overnight post-training automation

- Added a single unattended runner from data rebuild through final comparison.
- Added complete-build network retries and a process lock.
- Added a fail-closed deep data gate for hashes, token budgets, response/gold
  agreement, split isolation, and minimum evaluation sizes.
- Scoped automatic cleanup to regenerated post-training data and ephemeral
  checkpoints; protected base CPT and existing main checkpoints.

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

## 2026-07-21 - Standalone OLMo-Code control repository

- Completed an independent OLMo 2 1B continuation-pretraining repository using
  the canonical StarCoderData-derived Parquet corpus.
- Added native-token data construction, held-out bits-per-byte evaluation,
  instruction-retention pilots, exact resume, 50M/100M checkpoints, verified
  artifact packaging, cloud handoff, and an unattended launcher.
- Added fail-closed dataset and disk gates plus a dedicated accepted recipe.
- Kept GitHub publication manual because the local GitHub credential was not
  usable from Codex.

## 2026-07-21 - Localization post-training result audit

- Confirmed the final gated pipeline completed after two repaired launcher
  failures.
- Recorded low-level adaptation as the clean-localization winner, high-level
  adaptation as the retention winner, and full adaptation as the balanced
  branch.
- Classified H3 as preliminarily supported and documented why the current
  retention proxy and small noise subsets do not establish reasoning retention
  or SWE-bench patch-resolution ability.

## 2026-07-21 - Functional evaluation and patch-SFT implementation

- Implemented deterministic HumanEval generation and a pinned, restricted
  official-evaluator container.
- Implemented test-blind freezing of disjoint SWE-bench Lite 4K dev20/final50
  manifests plus official prediction validation and harness entry points.
- Implemented train-only, token-bounded unified-diff patch-SFT construction,
  internal generation diagnostics, and a reusable matched low/full trainer.
- Accepted a two-plane 80G storage design and prohibited final-50 feedback
  during selection.
- Added the complete executable recipe and recorded decision D026.

## 2026-07-21 - SWE-bench 4K manifests frozen

- Passed all four downstream unit tests on the GPU instance.
- Resolved the SWE-bench Lite dataset revision and found all 300 instances
  eligible under the 4K/1,024-generation-token contract.
- Frozen deterministic dev20/final50 manifests with recorded SHA-256 hashes and
  no gold-dependent selection.
- Reserved final50 for one-shot comparison and recorded the non-fatal invalid
  `OMP_NUM_THREADS` warning.

## 2026-07-21 - Repair silent downstream generation exit

- Diagnosed empty HumanEval/SWE generation logs as a Bash `set -e` interaction:
  the final false optional-weights test became the function's failure status.
- Replaced short-circuit optional argument construction with explicit `if`
  blocks so epoch-only and weights-only checkpoint modes both proceed.

## 2026-07-21 - HRM-Code CPT HumanEval generation passed

- Generated one deterministic completion for all 164 HumanEval tasks from the
  final continuation-pretrained checkpoint.
- Recorded zero prompt overflows under the 4K/512-token contract and pinned the
  resolved dataset revision.
- Kept generation success distinct from the pending official executable pass@1
  score.

## 2026-07-21 - Localization-low SWE dev baseline generated

- Generated all 20 frozen dev predictions with zero prompt overflow and exact
  manifest coverage.
- Measured zero valid unified diffs, establishing a clean pre-patch-SFT format
  baseline rather than an execution-harness failure.
- Completed matched localization-low HumanEval generation for all 164 tasks;
  official pass@1 remains pending.

## 2026-07-21 - OLMo-Code full CPT completed

- Audited a complete 109.65M packed-token, 3,926-step OLMo 2 1B continuation-
  pretraining run using BF16 SDPA and the selected 2e-5 learning rate.
- Confirmed monotonic but nearly saturated held-out improvements from 50M to
  100M to final, with only about 0.01% additional gain after 100M.
- Confirmed stable 3/4 instruction-probe retention and a verified 39-file final
  artifact package.
- Withheld a before/after capability claim pending recovery of the starting
  baseline and shared HumanEval/SWE-bench execution.

## 2026-07-21 - Patch-SFT dataset passed

- Accepted 1,342 train and 185 internal-dev unified-diff examples from the
  pinned retrieval dataset's train split with no test/test-patch use or split
  overlap.
- Recorded the strong short-patch/retrievable-file selection bias caused by the
  4K/1,024-token contract.
- Replaced the round 5M main target with a matched 283-step one-pass low/full
  budget to avoid hidden repeated exposure.

## 2026-07-21 - Patch target wrapper defect caught before training

- Manual inspection found `<patch>...</patch>` wrappers in otherwise coherent
  SWE-bench patch targets, contradicting the raw-unified-diff output contract.
- Marked the initial build superseded, normalized source targets before
  validation/storage, and added an XML-wrapper regression test.
- Required a clean rebuild and new hashes before prepare or training.

## 2026-07-22 - Normalized patch-SFT rebuild passed

- Reprocessed all 18,817 rows after raw-diff normalization and accepted 1,344
  train plus 185 internal-dev examples with new hashes.
- Confirmed no train/dev overlap, test split use, or test-patch use.
- Re-froze the nominal matched one-pass budget at 283 complete steps pending
  sampler confirmation after prepare.
- Ignored `downstream/config.env` to prevent accidental local-config commits.

## 2026-07-22 - Correct wrapper validation semantics

- Corrected an overly broad manual assertion that rejected any triple-backtick
  substring, even when a valid diff legitimately edits Markdown fences.
- Restricted the wrapper check to standalone, unprefixed XML/Markdown wrapper
  lines while retaining the required `diff --git` start contract.

## 2026-07-22 - Patch binary preparation passed

- Prepared 1,344 normalized patch samples into a 4,651,010-token binary epoch
  with maximum sample length exactly 4,096.
- Diagnosed the budget-check failure as a direct-script Python path issue, not a
  missing PyPI dependency; `multipack_sampler.py` is repository-local.
- Made `check_training_budget.py` robust to direct invocation and documented the
  small manifest-versus-prepared newline accounting difference.

## 2026-07-22 - Patch-SFT sampler budget passed

- Confirmed 335 available optimizer steps, accumulation 4, and maximum post-
  shift sample length 4,095 for the normalized one-epoch data.
- Finalized the matched low/full main budget at 283 steps.
- Added a same-16-example pre-training generation baseline to the overfit gate.

## 2026-07-22 - Bound overfit checkpoint disk usage

- Diagnosed a 27/50-step overfit failure as repeated full DCP writes at every
  tiny-data epoch, with the ninth checkpoint failing during serialization.
- Added configurable checkpoint interval and optimizer-state retention to the
  patch trainer.
- Set the 16-row gate to one epoch-17 weights-only checkpoint; intermediate
  failed checkpoints are disposable after logs/config evidence is preserved.

## 2026-07-22 - Overfit disk root cause confirmed

- Measured eight complete 4.5G epoch checkpoints plus a 1.3G corrupt ninth
  write, totaling 37G and leaving the 80G volume at 100% with 3.2M free.
- Confirmed checkpoint frequency, not training compute, as the failure cause.
- Authorized exact cleanup of the reproducible failed-overfit checkpoint root
  before a single-checkpoint rerun.

## 2026-07-22 - Patch overfit training completed

- Completed the 16-example low-scope sanity run at 50 optimizer steps in 4m47s
  with one planned epoch-17 checkpoint.
- Observed final logged target-token loss 0.24249 and accuracy 0.95182 across
  490,733,568 trainable parameters (41.49% of the model).
- Kept the gate provisional pending checkpoint reload and before/after generated
  valid-diff/file-recall metrics; exact-sequence accuracy remained zero as
  expected for long patches.

## 2026-07-22 - Reject superficial diff false positives

- Manual inspection showed repetitive, malformed generated hunks despite 1.0
  header/file proxy scores on the 16 training examples.
- Strengthened unified-diff validation with hunk-header, body-prefix, and old/new
  line-count checks.
- Added exact-patch and mean patch-similarity metrics and kept the overfit gate
  failed pending re-evaluation; no pilot is authorized from file recall alone.

## 2026-07-22 - Low-scope patch overfit fails structural gate

- Strict re-evaluation measured file recall/exact file set 1.0 and mean gold-
  patch similarity 0.27956, but zero structurally valid or exact patches.
- Classified the run as learned task/file targeting without usable patch syntax.
- Chose a matched full-scope 50-step overfit as the next diagnostic before any
  longer low run or 1M-token pilot.

## 2026-07-22 - Full-scope patch overfit passes

- Completed the matched full-50 run with final logged loss 0.00792 and training
  token/exact accuracy 1.0.
- Generated 13/16 exact gold patches, mean similarity 0.85774, and 12/16
  structurally valid diffs, strongly separating full from low scope.
- Flagged the one-sample exact-versus-validator inconsistency for gold-format
  audit before pilot selection; no executable/generalization claim was made.

## 2026-07-22 - Preserve trailing diff context whitespace

- Full gold audit found hunk mismatches in 245/1,344 train and 29/185 dev
  targets and traced them to extractor `.strip()` removing a final one-space
  context line.
- Kept the strict validator, fixed extraction to strip CR/LF only, and added a
  trailing-blank-context regression test.
- Superseded V2 JSON/binaries and required a V3 strict-valid rebuild before any
  pilot; retained overfit only as trainer-scope diagnostic evidence.

## 2026-07-22 - Cache patch source instead of repeated streaming

- Stopped repeated remote streaming after V3 stalled on TLS handshakes for the
  fourth Parquet shard.
- Added a non-streaming builder mode and made it the default for the bounded
  18,817-row pinned dataset, allowing partial downloads and later rebuilds to
  reuse the local Hugging Face cache.

## 2026-07-22 - V3 patch data passes strict audit

- Accepted 1,333 train and 184 dev examples with 100% strict structural
  validity, no split overlap, and no test/test-patch use.
- Frozen new V3 hashes and documented 877 additional hunk-count rejections as
  part of the deliberately strict selected distribution.
- Superseded the 283-step V2 budget with a nominal 281-step V3 one-pass budget,
  pending prepared-sampler confirmation.

## 2026-07-22 - Add fail-closed V3 overnight runner

- Added a locked runner for V3 validation, preparation, sampler-budget checking,
  frozen baseline evaluation, two full-scope pilots, LR selection, the 281-step
  main run, and generation checks.
- Added manifest SHA256 and disk gates; pilot checkpoints are removed only after
  patch-dev and HumanEval evidence exist.
- Kept final-50 and official executable scoring outside unattended selection.
- Documented non-destructive rebase handling when the GitHub `main` branch has
  advanced before publishing the runner.
- Corrected the publication refspec for work committed on
  `codex/hrm-code-pretraining`: push current `HEAD` to remote `main` rather than
  pushing the stale local `main` branch.
- Observed the unattended V3 run pass both pilots, automatic selection, cleanup,
  and the 281-step main training; main patch-dev generation is in progress.
- Clarified that pipeline completion closes patch-SFT development, not the full
  experiment: executable HumanEval/SWE-bench scores and frozen comparisons are
  still required for functional claims.
- Recorded V3 pilot results: both full-scope LRs achieved roughly 0.96 file
  recall but zero strict-valid and exact patches on 184 dev examples; `1e-5`
  was selected only by its higher mean patch similarity (0.1395 vs 0.1336).
- Recorded the 281-step V3 main result: file recall 0.9592, exact file set
  0.9565, strict-valid/exact patch 0, and similarity 0.1275. Longer SFT did not
  produce generalized patch syntax and underperformed the selected pilot proxy.
- Raw main-dev inspection identified repetitive decoding and apparent
  1024-token budget exhaustion: correct file/diff prefixes degrade into repeated
  code blocks and invalid hunk counts. This is not a harmless validator artifact.
- Quantified the failure: mean generation length 940.7 tokens, 155/184 (84.2%)
  at least 1,000 tokens, 184/184 hunk-count mismatches, plus 10 invalid bodies
  and four invalid headers. Non-termination is the dominant failure mode.
- Scoped the H3 conclusion: strong support for retrieval-grounded file
  localization, proxy-only evidence for capability retention, underpowered noise
  controls, and no support for generalized or executable patch repair.
- Proposed retaining HumanEval evaluation while replacing any further full-diff
  training with, at most, one clearly labelled oracle-span replacement pilot;
  recorded this as an open sprint decision rather than a revised confirmatory H3.
- Accepted D029 and implemented a five-checkpoint HumanEval execution matrix
  plus a bounded oracle-span dataset/evaluator and matched 50-step low/full
  feasibility pilot. Both workflows are fail-closed and preserve claim limits.
