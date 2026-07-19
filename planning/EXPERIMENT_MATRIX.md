# Experiment Matrix

## Status legend

- **Planned:** scientifically specified but not implemented
- **Ready:** implementation and data have passed preflight checks
- **Running:** experiment is in progress
- **Complete:** artifacts and aggregate metrics are archived
- **Blocked:** a documented dependency prevents execution

## Phase A: HRM-Code-v0 checkpoint selection

| ID | Starting model | Training data | Token budget | Context | Output | Status |
|---|---|---|---:|---:|---|---|
| A0 | HRM-Text-1B | None | 0 | 4K | Frozen reference metrics | Planned |
| A0-D | N/A | Current clean/ready pilot | N/A | 4K | Audit report and freeze/rebuild decision | Blocked: audit tooling not yet implemented |
| A1 | HRM-Text-1B | Current private code pilot | 151.6M, one pass | 4K | HRM-Code-v0 candidates at 50M/100M/151.6M | Blocked: A0-D, base aggregate result, and step checkpoints |
| A2 | Selected A1 checkpoint | Long-code mixture | TBD | 8K | Long-context candidate | Planned |
| A3 | Selected A2 checkpoint | Long-code mixture | TBD | 16K | 13K-RAG-capable candidate | Planned |

A1 proceeds only if A0-D passes. A2 and A3 proceed only if the preceding
capability gate justifies their cost.
The 100-step pilot is not an A1 result; it established pipeline feasibility.

## Phase B: Base capability evaluation

| ID | Checkpoint | Evaluation | Primary metric | Purpose | Status |
|---|---|---|---|---|---|
| B0 | HRM-Text-1B | Aggregate held-out code LM | Loss, next-token accuracy | Pre-CPT reference | Planned |
| B1 | HRM-Code candidate(s) | Same held-out code LM | Loss, next-token accuracy | Select stable checkpoint | Planned |
| B2 | HRM-Code candidate(s) | HumanEval | pass@1 | Function-generation gate | Planned |
| B3 | HRM-Code candidate(s) | MBPP | pass@1 | Secondary code gate | Planned |
| B4 | Long-context candidate | Retrieval/localization probe | Recall@k, MRR | Context-use gate | Planned |

## Phase C: Proposal experiment matrix

| ID | Model | Adaptation | Context | Grounding | Reasoning retention | Efficiency | Status |
|---|---|---|---|---|---|---|---|
| C0 | CoT/Transformer baseline | None or matched control | Oracle/retrieved/noisy | Required | Required | Required | Planned |
| C1 | HRM-Code | Frozen | Oracle/retrieved/noisy | Required | Reference | Required | Planned |
| C2 | HRM-Code | Low-level only | Oracle/retrieved/noisy | Required | Required | Required | Planned |
| C3 | HRM-Code | Full model | Oracle/retrieved/noisy | Required | Required | Required | Planned |
| C4 | HRM-Code | High-level only | Oracle/retrieved/noisy | Required | Required | Required | Planned |

## Phase D: Downstream repository repair

| ID | Retriever | Reader/generator | Benchmark | Metric | Status |
|---|---|---|---|---|---|
| D0 | Fixed BM25 | CoT baseline | SWE-bench subset | resolve rate | Planned |
| D1 | Fixed BM25 | Frozen HRM-Code | Same subset | resolve rate | Planned |
| D2 | Fixed BM25 | Low-level-adapted HRM | Same subset | resolve rate | Planned |

The same retrieved context, patch format, sampling budget, and test harness must
be used for D0-D2. A small development subset should validate the pipeline; the
held-out final subset must not be used for prompt or hyperparameter tuning.

## Proposal-table mapping

The proposal's text-RAG table cannot be filled by code next-token metrics. If
Option B remains selected, it is out of scope. The code-RAG table can be filled
only after obtaining HumanEval pass@1 and SWE-bench/SWE-bench Lite resolve rates
for the specified CoT, frozen-HRM, and adapted-HRM systems.
