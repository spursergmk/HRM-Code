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
| A0 | HRM-Text-1B | None | 0 | 4K | Frozen reference: loss 1.73460, accuracy 0.71035 over 296 batches | Complete |
| A0-D | N/A | Current clean/ready pilot | N/A | 4K | Passed D0 report with private-license warning | Complete |
| A1 | HRM-Text-1B | Current private code pilot | 151.6M, one pass with disclosed 50M weights-only recovery | 4K | Final: loss 0.98546, accuracy 0.79300 over the same 296 batches; 50M: loss 1.03827, accuracy 0.78514 | Complete; functional evaluation pending |
| A2 | Selected A1 checkpoint | Long-code mixture | TBD | 8K | Long-context candidate | Planned |
| A3 | Selected A2 checkpoint | Long-code mixture | TBD | 16K | 13K-RAG-capable candidate | Planned |
| A4 | Teammate-selected 1-1.6B Transformer-start | Same accepted code manifest | Pilot, then up to 151.6M | 4K | One loadable CoT-capable Transformer-Code model | Assigned; model choice open |

A1 proceeds only if A0-D passes. A2 and A3 proceed only if the preceding
capability gate justifies their cost.
The 100-step pilot is not an A1 result; it established pipeline feasibility.

## Phase B: Base capability evaluation

| ID | Checkpoint | Evaluation | Primary metric | Purpose | Status |
|---|---|---|---|---|---|
| B0 | HRM-Text-1B | Aggregate held-out code LM | Loss 1.73460; accuracy 0.71035; 296 batches | Pre-CPT reference | Complete |
| B1 | HRM-Code 50M milestone | Same aggregate held-out code LM | Loss 1.03827; accuracy 0.78514; 296 batches | Intermediate CPT result | Complete |
| B2 | HRM-Code final | Same aggregate held-out code LM | Loss 0.98546; accuracy 0.79300; 296 batches | Final CPT result; +8.27 accuracy points and -0.74914 loss vs B0 | Complete |
| B1 | HRM-Code candidate(s) | Same held-out code LM | Loss, next-token accuracy | Select stable checkpoint | Planned |
| B2 | HRM-Code candidate(s) | HumanEval | pass@1 | Function-generation gate | Planned |
| B4 | Long-context candidate | Retrieval/localization probe | Recall@k, MRR | Context-use gate | Planned |

## Phase C: Proposal experiment matrix

| ID | Model | Adaptation | Context | Grounding | Reasoning retention | Efficiency | Status |
|---|---|---|---|---|---|---|---|
| C0 | Teammate-delivered CoT-capable Transformer | Same-corpus CPT; exact variant documented | Oracle/retrieved/noisy | Required | Required | Required | Assigned |
| C1 / PT0 | Final HRM-Code | Frozen | 4K oracle/local-BM25/noisy/ablation | File Recall@1/5 reference | Code-LM plus later shared suite | Required | Implemented; awaiting server G1-G2 |
| C2 / PT-L | Final HRM-Code | Low-level only, 5M packed-token initial budget | Same serialized conditions | Primary H3 treatment | Required | Required | Implemented; awaiting G0-G4 |
| C3 / PT-F | Final HRM-Code | Full model, matched budget | Same serialized conditions | Adaptation baseline | Required | Required | Implemented; awaiting G0-G4 |
| C4 / PT-H | Final HRM-Code | High-level only, matched budget | Same serialized conditions | Module diagnostic | Required | Required | Implemented; awaiting PT-L/PT-F |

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
