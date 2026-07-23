# HRM-Code Localization Post-Training: Log Audit

## Completion

The final successful run completed at `2026-07-21T19:09:36+0800`. All 16 unit
tests passed, the data and prepared-data gates passed, all three main training
branches passed, and `comparison.json` was produced. Two earlier launcher
failures remain in the append-only log; they were repaired before the complete
run and do not invalidate the final outputs.

## Data and training

- Source: `princeton-nlp/SWE-bench_bm25_13K`, pinned revision
  `fb9dafc7ed1897afae5b5ea14d00ec9e41cd2dac`.
- Accepted: 1,634 train and 222 development examples.
- Packed tokens: 6,519,753 train and 885,928 development.
- Context/generation: 4,096 / 128 tokens.
- Main branches: low-level only, all parameters, and high-level only.
- Low/high trainable parameters: 490,733,568 of 1,182,793,728 (41.49%).
- Main budget: 306 optimizer steps with accumulation 4, approximately 5.01M
  consumed tokens; each branch therefore used about 75% of the prepared pass.
- Pilot-selected learning rates: low `3e-5`, all `1e-5`, high `1e-5`.

## Final held-out localization

| Branch | Clean Recall@5 | Clean F1 | Exact file set | Valid JSON | Hallucinated path rate |
|---|---:|---:|---:|---:|---:|
| Frozen | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Low | **0.9685** | **0.9700** | **0.9640** | 1.0000 | **0.0000** |
| Full | 0.9595 | 0.9610 | 0.9550 | 1.0000 | **0.0000** |
| High | 0.9234 | 0.9249 | 0.9189 | 1.0000 | 0.0225 |

The paired bootstrap 95% interval for the clean Recall@5 improvement over the
frozen model was `[0.9437, 0.9887]` for low, `[0.9324, 0.9820]` for full, and
`[0.8874, 0.9550]` for high.

## Context controls

| Branch | Oracle R@5 (n=222) | Noise25 R@5 (n=32) | Noise50 R@5 (n=25) | Ablation R@5 (n=222) |
|---|---:|---:|---:|---:|
| Low | 0.9955 | 0.9375 | 0.9600 | 0.0090 |
| Full | 0.9955 | 0.9375 | 1.0000 | 0.0000 |
| High | 0.9775 | 0.8438 | 0.8000 | 0.0000 |

The near-total collapse under evidence ablation and improvement under oracle
context indicate that predictions depend on retrieved evidence rather than
issue text alone. The apparent resistance to 25%/50% noise is promising but is
not reliable evidence because those matched subsets contain only 32 and 25
examples and their confidence intervals are wide.

## Retention proxy

| Branch | Validation accuracy | Loss | Accuracy delta | Relative loss increase |
|---|---:|---:|---:|---:|
| Frozen | 0.7930 | 0.9855 | 0.0000 | 0.00% |
| Low | 0.7848 | 1.0344 | -0.0082 | 4.97% |
| Full | 0.7899 | 1.0083 | -0.0031 | 2.32% |
| High | **0.7918** | **1.0022** | **-0.0012** | **1.70%** |

All branches passed the declared retention guardrail. High-level adaptation
preserved the proxy best; low-level adaptation localized best but caused the
largest proxy degradation.

## Interpretation

H3 receives preliminary, not conclusive, support: adapting the low-level module
produced the strongest clean localization and passed the predeclared retention
guardrail. However, 41.49% trainable parameters is not especially lightweight,
and next-token validation loss/accuracy does not measure reasoning ability.
Therefore the defensible claim is that low-level adaptation improves held-out
file localization while approximately preserving the original language-model
validation proxy—not that reasoning ability has been proven intact.

The later full-scope patch-SFT extension does not change that localization
finding, but it narrows its interpretation. On 184 held-out patch examples the
main model retained 0.9592 file recall yet produced zero strict-valid patches;
84.2% of generations approached the 1,024-token limit. Thus file grounding is
a supported intermediate capability, not evidence of end-to-end repair. The
original H3 remains preliminary/inconclusive until a declared reasoning metric
is executed; executable repair is a separate, currently unsupported extension.

The near-zero final training losses show that the supervised task was fitted
almost perfectly. Strong held-out scores reduce but do not eliminate concerns
about task simplicity, answer leakage through paths/file markers, repository
overlap, or selection bias from requiring complete gold-file coverage. This is
a localization experiment, not SWE-bench patch-resolution evidence.

## Required follow-up

1. Preserve `comparison.json`, prediction JSONL files, manifests, configs, Git
   commit, and low/full/high checkpoints before reclaiming disk.
2. Audit errors and a random sample of successes for answer-copy shortcuts.
3. Run an external repository-disjoint localization set if time permits.
4. Evaluate low/full/high on HumanEval and later SWE-bench patch resolution;
   use these to test actual capability retention and end-to-end usefulness.
5. Treat low as the H3 localization winner, high as the retention winner, and
   full as the most balanced current branch. Do not select one final checkpoint
   until downstream evaluation is available.
