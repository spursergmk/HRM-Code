# SWE-bench Under an 80G Instance-Disk Constraint

## Claim boundary

The deliverable is a reproducible **4K-constrained SWE-bench pilot**, not an
official full-suite score. It evaluates whether an HRM-Code system can emit
applicable patches and resolve a frozen, transparently selected subset of
issues. File localization remains a separately reported component result.

## Storage architecture

Use the 80G instance as the control and inference plane only. Keep model
weights, tokenized SFT data, prediction JSONL, manifests, and compact logs
locally. Execute repository tests through the official cloud evaluation path so
that Docker images are not cached on the constrained disk.

Target local budget:

| Asset | Budget |
|---|---:|
| Environment, repository, and source models | 15G |
| Base CPT checkpoint | 5G |
| At most two active post-training checkpoints | 10G |
| Localization and patch-SFT data | 8G |
| Predictions, metrics, and compressed logs | 4G |
| Temporary generation/checkpoint workspace | 15G |
| Mandatory free-space reserve | 20G |

Archive non-selected checkpoints externally only after recording SHA256 and
verifying the archive. Never place Docker's data root on this disk for a full
suite run. If cloud execution is unavailable, an instance-at-a-time local run
with `max_workers=1`, no cache, and immediate cleanup is diagnostic-only and
unsupported below the official storage recommendation.

## Frozen evaluation sets

1. Use a deterministic 20-instance development manifest for debugging,
   selected before model results are examined.
2. Use a disjoint deterministic 50-instance final manifest from SWE-bench Lite.
3. Stratify by repository and cap the number from any one repository.
4. Apply only inference-time eligibility rules: repository and issue are
   available, retrieval succeeds, and the tokenized 4K prompt can be formed
   without gold patch information.
5. Do not select final instances by whether the gold patch is short, whether a
   model succeeds, or what tests report.
6. Record dataset revision, ordered IDs, selection script/version, seed, and
   SHA256. Use the final set once after freezing model and decoding choices.

Call the result `SWE-bench-Lite-4K-50` and never present its resolution rate as
the official 300-instance SWE-bench Lite score.

## Evaluation contract

Each model prediction must contain `instance_id`, `model_name_or_path`, and a
complete `model_patch` unified diff. Record the following funnel:

1. attempted instances;
2. non-empty generations;
3. valid unified diffs;
4. patches that apply;
5. evaluations that complete;
6. resolved instances.

Primary metric: resolved / all 50 frozen instances. Secondary diagnostics:
valid-diff rate, apply rate, completion rate, localization Recall@5, generated
patch tokens, and failure category. Report the binomial uncertainty interval
and all per-instance outputs.

Before model evaluation, the official harness must pass one gold-patch smoke
test and then all 20 development gold patches or document harness failures.

## Patch-SFT data contract

Continue to use only the declared SWE-bench training split for gradients.
Inputs contain the issue and deterministic BM25-retrieved code available at
inference. Targets are complete human unified diffs. Never serialize test
patches, test-patch text, test outcomes, or oracle file labels into training
inputs.

Use the exact HRM tokenizer and enforce:

```text
prompt tokens + target patch tokens + special tokens <= 4096
prompt tokens + generation reserve <= 4096
```

Start with a 1,024-token response reserve. Reduce retrieved context before
rejecting an example, but never truncate a target patch into an invalid diff.
Record every rejection reason and report both packed and supervised tokens.

## Model matrix

Freeze the existing localization experiment before starting patch SFT.

Treat every final P0 checkpoint as immutable evidence: record its metrics,
configuration, commit, data-manifest hash, and checkpoint SHA256, then copy or
reference it read-only as the P1 initialization. P1 uses a new output directory,
run name, optimizer, scheduler, and task manifest. It is warm-start continuation
from learned weights, not exact resumption of the localization run.

| ID | Initialization | Trainable scope | Purpose |
|---|---|---|---|
| P1-0 | final HRM-Code CPT | none | zero-shot patch baseline |
| P1-L | selected localization checkpoint | low only | main efficient patch treatment |
| P1-F | selected localization checkpoint | full model | adaptation/retention comparator |

Use identical patch data, order, packed-token budget, decoding, and development
set. Run an intentional 8- or 16-example patch overfit gate first. Pilot two
learning rates on the 20 development instances, then train each selected main
variant once. Keep GRPO/RLVR out of this phase until valid-diff and patch-apply
rates are stable enough to define reliable rewards.

## Four-day execution order

### Day 1: harness and protocol

- Freeze the 20/50 manifests and hashes.
- Bring up the official cloud harness and pass gold-patch smoke.
- Implement and unit-test prediction JSONL validation.

### Day 2: patch data

- Build audited 4K patch-SFT train/dev artifacts.
- Inspect at least 20 serialized examples.
- Pass token, leakage, diff-parse, split, and 16-example overfit gates.

### Day 3: controlled post-training

- Run P1-L and P1-F pilots on the development set.
- Freeze learning rates and decoding.
- Run the matched main variants and retention evaluation.

### Day 4: final execution and report

- Generate predictions for the frozen 50-instance set once per final model.
- Run the official harness remotely and archive reports.
- Produce the failure funnel, uncertainty, examples, and scoped conclusion.

## Stop rules

- Stop before training if data leakage, invalid target diffs, or split overlap
  is detected.
- Stop the final evaluation if the gold-patch harness smoke fails.
- If fewer than 80% of generated patches are syntactically valid after the
  overfit/pilot gates, debug patch formatting rather than launching main runs.
- If cloud evaluation is unavailable, deliver the frozen prediction artifacts
  and gold-validated controller, and label executable resolution as pending.
