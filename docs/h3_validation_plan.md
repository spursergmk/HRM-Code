# H3 Validation Plan: Low-Level Retrieval-Grounded Adaptation

> This document is retained as a standalone reference. The living, integrated
> version of H3 is maintained in
> [`../planning/HYPOTHESES.md`](../planning/HYPOTHESES.md), with its experiment
> rows in [`../planning/EXPERIMENT_MATRIX.md`](../planning/EXPERIMENT_MATRIX.md).

## Hypothesis

> Lightweight adaptation of the low-level HRM module on retrieval-grounded
> data improves grounding without degrading reasoning ability.

The hypothesis assumes that the high-level HRM module primarily retains
abstract planning and reasoning, while the low-level module can be adapted to
read and execute over concrete retrieved evidence. Freezing the high-level
module may therefore preserve general reasoning better than full-model
fine-tuning.

## Operational definitions

### Improved grounding

The model uses retrieved repository evidence more accurately and faithfully.
For code RAG, this means that it:

- identifies files or functions actually relevant to the issue;
- refers only to symbols and interfaces present in the supplied repository
  context;
- changes its prediction when the decisive evidence changes;
- avoids being distracted by irrelevant retrieved code;
- produces applicable patches that pass executable tests when patch generation
  is evaluated.

### No degradation in reasoning

Performance on held-out reasoning tasks remains within a predefined
non-inferiority margin after adaptation. A default margin may be an absolute
drop of no more than two percentage points, but it must be fixed before the
experiment and adjusted to benchmark variance.

## Compared model variants

All trainable variants should use the same training examples, sample order,
token budget, optimizer family, evaluation code, and random seeds where
applicable.

| Variant | High-level module | Low-level module | Purpose |
|---|---|---|---|
| Frozen HRM-Code | Frozen | Frozen | Zero-shot baseline |
| Low-level adaptation | Frozen | Trainable | Main H3 treatment |
| Full fine-tuning | Trainable | Trainable | Adaptation/forgetting baseline |
| High-level adaptation | Trainable | Frozen | Module-specific control |

An additional parameter-efficient baseline such as LoRA may be included if its
number of trainable parameters is reported and controlled.

## Retrieval conditions

Each model should be evaluated under the same evidence conditions:

1. **Oracle context:** gold modified files or functions are provided.
2. **Retrieved context:** a fixed retriever supplies top-k repository chunks.
3. **Noisy context:** irrelevant chunks are injected at predefined ratios, such
   as 25% and 50%.
4. **Evidence ablation:** decisive evidence is removed to test whether model
   predictions are genuinely evidence-sensitive.

## Evaluation tasks and metrics

### Grounding evaluation

- File-level Recall@1 and Recall@5
- Function-level Recall@1 and Recall@5
- Mean Reciprocal Rank (MRR)
- Symbol or interface hallucination rate
- Patch application rate
- Test pass or SWE-bench resolve rate, when executable evaluation is available
- Performance drop under injected irrelevant context
- Prediction change under decisive-evidence removal or replacement

### Reasoning retention evaluation

Evaluate the same checkpoints before and after adaptation on held-out tasks not
used in retrieval-grounded training. Candidate categories include ARC-like
abstraction, Sudoku or path-finding tasks supported by the HRM implementation,
general code reasoning, and a small mathematical or logical reasoning suite.

For each benchmark, report:

- pre-adaptation score;
- post-adaptation score;
- absolute and relative change;
- variation across seeds or bootstrap confidence intervals;
- whether the change stays inside the predefined non-inferiority margin.

## Core experimental matrix

| Model | Oracle grounding | Retrieved grounding | Noisy grounding | General reasoning |
|---|---:|---:|---:|---:|
| Frozen HRM-Code | Baseline | Baseline | Baseline | Baseline |
| Low-level adaptation | Measure gain | Measure gain | Measure robustness | Test retention |
| Full fine-tuning | Compare gain | Compare gain | Compare robustness | Test forgetting |
| High-level adaptation | Control | Control | Control | Diagnose change |

## Evidence that would support H3

H3 is supported when low-level adaptation:

1. improves predefined grounding metrics over Frozen HRM-Code;
2. retains more performance under irrelevant-context injection;
3. keeps held-out reasoning performance within the non-inferiority margin; and
4. offers a better grounding/retention trade-off than full fine-tuning and the
   high-level-only control.

Grounding gains alone do not establish H3. Likewise, a non-significant drop on
a small reasoning set is not sufficient evidence of non-degradation.

## Prerequisites and decision gates

The starting HRM-Code checkpoint does not need to represent a notionally
"finished" pretraining run, but it must pass a frozen capability gate before H3
adaptation begins:

- stable checkpoint loading and deterministic evaluation;
- non-trivial held-out code modeling performance;
- ability to consume the chosen retrieval-grounded input format;
- a fixed context length sufficient for the selected experiment;
- no overlap between adaptation data and final evaluation instances;
- archived data manifests, licenses, configs, seeds, and baseline metrics.

Testing multiple pretraining checkpoints is preferable when affordable because
it reveals whether the effect of low-level adaptation depends on the amount of
code pretraining.

## Interpretation boundaries

- Ordinary code continuation pretraining is not retrieval-grounded adaptation.
- Lower language-modeling loss does not by itself demonstrate better grounding.
- SWE-bench is repository-level issue resolution, not ordinary code completion.
- A larger context window does not guarantee that the model can identify or use
  relevant evidence inside that window.
- If the base checkpoint has almost no relevant code capability, H3 results may
  reflect a missing prerequisite rather than failure of the hypothesis.
