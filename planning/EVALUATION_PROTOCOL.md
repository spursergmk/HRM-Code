# Evaluation Protocol

## General rules

1. Validation data may guide model and hyperparameter selection; the final test
   split may not.
2. Split repository-level data by repository or time where possible, not by
   randomly mixing files from the same repository.
3. Use exactly the same examples, retrieval results, prompts, decoding budgets,
   and test harness for compared models.
4. Report aggregate metrics over the full declared set, not the final logged
   batch.
5. Archive per-instance predictions and failures, not only averages.
6. Predefine the primary metric and success threshold before the expensive run.

## Language-modeling evaluation

Report token-weighted loss and next-token accuracy over the complete held-out
split. These metrics diagnose code modeling only; they do not establish program
correctness, grounding, or repository-repair ability.

For a metric represented by a numerator and denominator in each batch, aggregate
first and divide once:

```text
dataset metric = sum(batch numerators) / sum(batch denominators)
```

Do not average per-batch percentages unless all denominators are identical. Do
not use the final W&B log line as the dataset result.

The previously reported 38.4%/4.23 and 55.7%/2.46 values are provisional and
must not be presented as test-set improvements until reproduced by the fixed
aggregate evaluator.

The executed frozen HRM-Text aggregate baseline on the prepared validation set
is 0.7103467 next-token accuracy and 1.7345972 loss over 296 batches. This
replaces the earlier last-batch proxy as the official pre-CPT reference.

## HumanEval

HumanEval is an evaluation benchmark, not a training target. Generate candidate
functions, execute their tests in a sandbox, and report pass@1 with a fully
specified decoding configuration. Prevent direct prompt, solution, or test
leakage from training data. MBPP is excluded from the current project scope.

## Retrieval and grounding

For each issue, save the exact ranked chunks supplied to every model. Evaluate:

- file/function Recall@k and MRR against gold patch locations;
- performance under controlled irrelevant-context ratios;
- evidence-ablation sensitivity;
- hallucinated symbol/interface rate;
- latency and memory.

## SWE-bench

SWE-bench is repository-level issue resolution, not ordinary completion. The
system retrieves or explores code, produces a patch, applies it to the base
repository, and runs executable tests. Report at minimum:

- valid patch-format rate;
- patch application rate;
- resolved-instance rate;
- failure categories by localization, generation, application, environment, and
  tests.

Use a development subset for pipeline debugging. Reserve a held-out benchmark
subset for the final comparison.

## Reasoning retention for H3

Use held-out reasoning tasks absent from retrieval-grounded adaptation. Compare
the same base checkpoint with low-level-only, full, and high-level-only
adaptation. Set the non-inferiority margin before seeing final results and
report uncertainty rather than interpreting non-significance as proof of no
degradation.
