# Project Charter

## Working title

**HRM-Code: Retrieval-Grounded Hierarchical Reasoning for Repository-Level Code
Repair**

## Proposal alignment

The summer-school proposal asks whether an HRM can act as a compact reasoning
reader over retrieved evidence. The selected direction is Option B: repository-
level code RAG. The central comparisons concern:

- HRM versus a comparable CoT/Transformer model under the same evidence;
- robustness to irrelevant retrieved code;
- retrieval-grounded adaptation of the HRM low-level module.

## Current state

- A StarCoderData-derived pilot corpus was processed into 113,736 PrefixLM
  samples containing approximately 151.6M tokens.
- The full continuation-pretraining and aggregate evaluation pipeline has
  completed, with a disclosed weights-only recovery after an interruption.
- On the same 296 held-out batches, HRM-Code improved next-token accuracy from
  0.71035 to 0.79300 and reduced loss from 1.73460 to 0.98546.
- These results establish held-out code language-modeling improvement, not
  executable coding, retrieval grounding, reasoning, or SWE-bench repair.
- The retrieval-grounded H3 experiment and shared downstream evaluation remain
  incomplete, so the proposal's central research claim is not yet tested.

## Short-term objective

Produce a scientifically defensible experiment plan and the smallest complete
evidence chain that directly tests the proposal. A successful summer-school
deliverable may report a narrow result, including a negative result, provided
the comparison is controlled and reproducible.

## Longer-term objective

Develop the project into portfolio evidence of independent ability in:

- licensed and leakage-aware data construction;
- continuation pretraining and post-training;
- retrieval and repository-level evaluation;
- controlled architecture comparison;
- failure analysis and technical communication.

For career purposes, continue the project only through a time-boxed four-to-six
week extension that produces retrieval-grounded SFT, controlled evaluation, a
reproducible small demo, and independent understanding. After that completion
gate, move to a second project centered on Agent execution rather than scaling
the same HRM pretraining indefinitely.

## Publication readiness

The current repository is a strong course/summer-school engineering artifact,
but not yet a research paper result. A legitimate short workshop, student
track, or poster submission becomes plausible only after the project adds a
frozen retrieval-grounded task, controlled low/full/high adaptation results,
downstream generation metrics, uncertainty or repeated runs, and honest failure
analysis. A journal or main-track claim would normally require broader evidence,
stronger baselines, public-compliance work, and more than one narrow evaluation
setting. Venue selection must follow the result; the project must not seek a
predatory or misleading outlet merely because its acceptance threshold is low.

## Non-goals for the current sprint

- Chasing a large pretraining token count without evaluation gates.
- Treating next-token accuracy as HumanEval or SWE-bench capability.
- Running agentic RL before a supervised and executable evaluation loop works.
- Claiming an architecture advantage from models trained on unmatched data or
  compute.
