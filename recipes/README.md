# HRM-Code Engineering Recipes

This directory contains accepted engineering procedures. It is deliberately
separate from `planning/`: planning documents may contain alternatives, while a
recipe must be concrete enough to execute and verify.

## Recipe requirements

Every recipe must declare:

- **Status:** specified, verified, or deprecated;
- **Purpose:** the single operation it performs;
- **Prerequisites:** required environment, files, and prior checks;
- **Inputs and outputs:** exact artifacts consumed and produced;
- **Commands:** copyable commands with explicit paths or variables;
- **Verification:** observable evidence of success;
- **Failure interpretation:** common errors and what they mean.

Do not place speculative training configurations here. A procedure moves from
`specified` to `verified` only after it runs successfully and its outputs pass
the listed checks.

## Index

| Recipe | Status | Purpose |
|---|---|---|
| [`aggregate_validation.md`](aggregate_validation.md) | Approved; pending verification | Produce comparable dataset-level metrics for base and trained checkpoints |
| [`hrm_code_151m_run.md`](hrm_code_151m_run.md) | Implemented; pending GPU verification | Run the gated 151.6M-token CPT experiment |
| [`posttraining_localization_sft.md`](posttraining_localization_sft.md) | Implemented; pending GPU verification | Run the retrieval-grounded Low/Full/High SFT matrix |
| [`humaneval_swebench_patch_sft.md`](humaneval_swebench_patch_sft.md) | Implemented; pending GPU/harness verification | Run HumanEval, the frozen 4K SWE-bench subset, and matched patch-SFT |
