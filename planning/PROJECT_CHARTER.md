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
- The end-to-end continuation-pretraining pipeline works on one RTX PRO 6000.
- A 100-optimizer-step pilot consumed approximately 3.28M tokens, about 2.16%
  of one pass over the prepared corpus.
- The reported 38.4% and 55.7% values are preliminary next-token accuracies from
  limited validation-like runs. They are not aggregate test results and do not
  establish coding ability.
- No proposal evaluation-table entry can currently be filled with a valid
  downstream metric.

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

## Non-goals for the current sprint

- Chasing a large pretraining token count without evaluation gates.
- Treating next-token accuracy as HumanEval or SWE-bench capability.
- Running agentic RL before a supervised and executable evaluation loop works.
- Claiming an architecture advantage from models trained on unmatched data or
  compute.
