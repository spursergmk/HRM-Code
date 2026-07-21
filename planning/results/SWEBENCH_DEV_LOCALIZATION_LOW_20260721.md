# SWE-bench Dev Baseline: Localization-Low — 2026-07-21

## Result

The localization-low checkpoint completed generation for all 20 frozen
SWE-bench-Lite-4K development instances. The adapter and prediction schema
passed, but no output was a valid unified diff.

## Metrics

- generated predictions: 20/20;
- prompt overflows: 0;
- prediction-manifest failures: none;
- valid unified diffs: 0;
- valid-diff rate: 0.0;
- context/generation: 4,096/1,024;
- temperature: 0.

## Interpretation

This is a valid pre-patch-SFT baseline. The checkpoint was supervised to return
file localization JSON, not repository patches, so zero valid diffs does not
indicate an evaluator failure. It does establish that localization adaptation
alone is insufficient for executable repository repair. Official resolved rate
is not yet available; invalid patches imply these predictions cannot resolve an
instance.

The same checkpoint also generated all 164 HumanEval samples with zero prompt
overflows. Functional pass@1 remains pending isolated execution.

