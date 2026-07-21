# OLMo-Code Continuation Pretraining Audit — 2026-07-21

## Overall assessment

**Engineering status: complete and artifact-ready. Scientific status: share
with caveats until the starting-model baseline and shared functional evaluations
are joined to the result.**

## Final training state

- starter: `OLMo-2-0425-1B-Instruct`;
- parameters/trainable parameters: 1,484,916,736 / 1,484,916,736;
- precision/attention: BF16 / PyTorch SDPA;
- context: 4K;
- global packed-token batch: 32,768;
- gradient accumulation: 8;
- selected peak learning rate: 2e-5;
- optimizer steps: 3,926;
- consumed packed tokens: 109,653,676;
- consumed supervised target tokens: 102,601,191;
- final recorded throughput: 17,426.7 packed tokens/s;
- peak training VRAM: 16.04 GiB;
- repository commit: `095764c276f7991755c720a475a7c9e24cffd530`;
- final status: complete.

`max_tokens=0` denotes the unbounded full one-pass run mode, not zero training;
the consumed-token and optimizer-step counters establish actual exposure.

## Held-out validation trajectory

All checkpoints used the same 141 examples, 492,828 target tokens, and 1,777,163
target bytes.

| Checkpoint | Bits/byte | Nats/token | Perplexity |
|---|---:|---:|---:|
| 50M | 0.362158 | 0.905223 | 2.472484 |
| 100M | 0.361128 | 0.902648 | 2.466125 |
| Final 109.65M | 0.361084 | 0.902537 | 2.465852 |

From 50M to final, bits/byte fell 0.297% and perplexity fell 0.268%. From 100M
to final, the improvements were only 0.0123% and 0.0111%, respectively. The
curve is still non-worsening but practically plateaued by 100M. Use final for
the frozen one-pass protocol; use the 100M checkpoint only in an explicit
efficiency analysis.

## Retention probe and packaging

The 50M, 100M, and final checkpoints each passed 3/4 fixed instruction probes
(75%). JSON file output, arithmetic, and Python-token probes passed; the
`exact_token` probe returned empty output at every milestone. This stability is
a small format-retention guardrail, not a reasoning or coding benchmark.

The final package hashed 39 files and passed artifact verification. The full
pipeline ended `COMPLETE`, so the final Hugging Face model package is the
transfer candidate.

## Claim boundary and missing checks

The pasted excerpt does not include the starting OLMo baseline or pilot
selection values, although the pipeline reports those stages passed elsewhere.
Without the baseline, no before/after CPT delta is verified. Native perplexity
must not be compared directly with HRM loss because tokenizers differ. The
scientific comparison requires:

1. recover baseline `validation_lm.json`, `instruction_probes.json`, and
   `pilot_selection.json`;
2. run identical HumanEval generation/execution for OLMo-start and OLMo-Code;
3. run the frozen SWE-bench dev20 pipeline with the same retrieval context and
   decoding contract;
4. compare within-architecture before/after deltas, then compare those deltas
   with HRM rather than comparing native token losses directly.

