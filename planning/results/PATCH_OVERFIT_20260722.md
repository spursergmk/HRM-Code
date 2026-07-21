# Patch-SFT 16-Example Overfit Audit — 2026-07-22

## Low-scope result at 50 steps

The localization-low start produced no patch signal on the fixed 16 training
examples. After 50 low-scope optimizer steps:

| Metric | Before | Low-50 | Delta |
|---|---:|---:|---:|
| File recall | 0.0 | 1.0 | +1.0 |
| Exact file set | 0.0 | 1.0 | +1.0 |
| Mean gold-patch similarity | 0.0 | 0.27956 | +0.27956 |
| Structurally valid diff rate | 0.0 | 0.0 | 0.0 |
| Exact patch rate | 0.0 | 0.0 | 0.0 |

Training itself completed with final logged target-token loss 0.24249 and
accuracy 0.95182. Generated patches used the correct file headers but contained
repetition and invalid hunk counts. The earlier apparent 1.0 valid-diff score
was rejected after strengthening the parser.

## Interpretation and gate

Low-scope adaptation learned task framing and file targeting but did not pass
the patch-generation sanity gate. This is not generalization evidence and does
not authorize a 1M-token pilot. The next controlled diagnostic is a matched
full-scope 50-step overfit from the identical localization-low start. A full
pass with low failure indicates scope capacity/placement; failure of both points
to generation/data contract or insufficient overfit budget.

## Full-scope result at 50 steps

The matched full-scope run completed in 4m54s with all 1,182,793,728 parameters
trainable. Final logged loss was 0.00792 and both token and exact training
accuracy were 1.0.

| Metric | Low-50 | Full-50 | Full minus low |
|---|---:|---:|---:|
| File recall | 1.0 | 1.0 | 0.0 |
| Exact file set | 1.0 | 1.0 | 0.0 |
| Mean gold-patch similarity | 0.27956 | 0.85774 | +0.57818 |
| Structurally valid diff rate | 0.0 | 0.75 | +0.75 |
| Exact patch rate | 0.0 | 0.8125 | +0.8125 |

This passes the trainer/data/generation sanity gate and strongly localizes the
low result to trainable scope. It does not establish held-out generalization.
The exact-patch rate exceeding structural-validity rate by one sample reveals a
validator/gold-format disagreement that must be audited before pilot selection;
exact equality to a human target is stronger evidence of memorization than the
custom parser's false negative, but neither is executable SWE-bench evidence.
