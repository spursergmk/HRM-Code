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
| A4 | OLMo-2-0425-1B-Instruct Transformer-start | Same 97,580 accepted files; native retokenization | 10M LR pilots, then 109.65M packed-token one-pass run | 4K | Final PPL 2.46585, BPB 0.361084; verified 39-file package | Complete; baseline delta and shared functional evaluation pending |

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
| B3 | HRM-Code CPT and localization variants | HumanEval, 164 tasks, temperature 0, one sample | pass@1 | Function-generation and retention gate | Ready; official pinned evaluator implemented |
| B4 | Long-context candidate | Retrieval/localization probe | Recall@k, MRR | Context-use gate | Planned |

## Phase C: Proposal experiment matrix

| ID | Model | Adaptation | Context | Grounding | Reasoning retention | Efficiency | Status |
|---|---|---|---|---|---|---|---|
| C0 | Teammate-delivered CoT-capable Transformer | Same-corpus CPT; exact variant documented | Oracle/retrieved/noisy | Required | Required | Required | Assigned |
| C1 / PT0 | Final HRM-Code | Frozen | 4K oracle/local-BM25/noisy/ablation | File Recall@1/5 reference | Code-LM plus later shared suite | Required | Implemented; awaiting server G1-G2 |
| C2 / PT-L | Final HRM-Code | Low-level only, 5M packed-token initial budget | Same serialized conditions | Primary H3 treatment | Required | Required | Implemented; awaiting G0-G4 |
| C3 / PT-F | Final HRM-Code | Full model, matched budget | Same serialized conditions | Adaptation baseline | Required | Required | Implemented; awaiting G0-G4 |
| C4 / PT-H | Final HRM-Code | High-level only, matched budget | Same serialized conditions | Module diagnostic | Required | Required | Implemented; awaiting PT-L/PT-F |
| C5 / T0 | Qwen2.5-Coder-1.5B-Instruct | Frozen direct and CoT prompts | Same 4K serialized conditions | Self-owned practical Transformer reference | Required | Required | Planned; rescue baseline |
| C6 / T1 | Same Qwen start | Full SFT, 5M packed-token target after pilot | Same canonical P0 rows, native tokenizer | Trained Transformer comparator | Required | Required | Planned; conditional on gates |

## Phase D: Downstream repository repair

| ID | Retriever | Reader/generator | Benchmark | Metric | Status |
|---|---|---|---|---|---|
| D0 | Fixed local BM25 | Transformer comparator | Frozen dev20/final50 | resolve rate | Planned; comparator pending |
| D1 | Fixed local BM25 | HRM-Code CPT/localization variants | Frozen dev20/final50 | resolve rate | Ready; generation adapter and harness runner implemented |
| D2 | Fixed local BM25 | Patch-SFT low | Same frozen sets | resolve rate plus HumanEval retention | Diagnostic complete; V2 whitespace-corrupted data superseded, pilot blocked |
| D3 | Fixed local BM25 | Patch-SFT full | Same frozen sets | resolve rate plus HumanEval retention | Trainer sanity passed; V3 strict-valid rebuild required before pilot |

The same retrieved context, patch format, sampling budget, and test harness must
be used for D0-D3. A small development subset should validate the pipeline; the
held-out final subset must not be used for prompt or hyperparameter tuning.
The reported name is `SWE-bench-Lite-4K-50`, not the official full Lite score.

## Proposal-table mapping

The proposal's text-RAG table cannot be filled by code next-token metrics. If
Option B remains selected, it is out of scope. The code-RAG table can be filled
only after obtaining HumanEval pass@1 and SWE-bench/SWE-bench Lite resolve rates
for the specified CoT, frozen-HRM, and adapted-HRM systems.
