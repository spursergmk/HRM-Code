# Hypotheses

## H1: Reasoning under shared retrieved evidence

> Given the same retrieved evidence and comparable compute, HRM performs better
> than a comparable CoT/Transformer reader on tasks requiring multi-step
> reasoning over code.

### Operational prediction

Under identical retrieved context, the HRM should improve fault-localization or
patch-generation metrics relative to the selected baseline. Any architecture
claim requires matched data, tokenizer or vocabulary conditions, training token
budget, context length, parameter scale, and evaluation scaffold.

### Initial measurements

- File and function Recall@1/5 and MRR
- Patch application and executable test success
- Latency, memory, and generated-token cost

## H2: Robustness to noisy retrieval

> HRM is more robust than the baseline to irrelevant or misleading retrieved
> code because its reasoning is less coupled to surface-form verbalization.

### Operational prediction

When controlled irrelevant chunks are injected, HRM exhibits a smaller relative
drop in localization, patch, or test metrics than the baseline.

### Context conditions

1. Oracle context: gold modified files/functions are supplied. This is an
   upper-bound reader/generator condition, not a realistic retrieval result.
2. Retrieved context: one fixed retriever supplies top-k chunks using only the
   issue and repository state available at inference time.
3. Noisy context: irrelevant same-repository chunks are injected at predefined
   25% and 50% ratios while retaining the decisive evidence.
4. Evidence ablation: decisive evidence is removed or replaced. This is
   different from distraction noise and tests whether outputs are actually
   evidence-sensitive.

**Proposed noise definition:** use a fixed total code-context token budget and
define noise as `irrelevant context tokens / total code-context tokens`. Preserve
the same gold evidence across clean, 25%, and 50% conditions and replace only
non-gold context. If this is impossible for an instance, mark it ineligible or
use a separately reported additive-noise condition rather than silently changing
the definition.

## H3: Low-level retrieval-grounded adaptation

> Lightweight adaptation of the low-level HRM module on retrieval-grounded data
> improves grounding without degrading reasoning ability.

### Meaning of grounding

Grounding improves when the model uses supplied repository evidence more
accurately and faithfully. It should locate truly relevant code, avoid invented
symbols, respond to changes in decisive evidence, resist irrelevant code, and,
when patch generation is evaluated, produce applicable patches that pass tests.

### Model variants

| Variant | High-level module | Low-level module | Role |
|---|---|---|---|
| Frozen HRM-Code | Frozen | Frozen | Zero-shot reference |
| Low-level adaptation | Frozen | Trainable | Main H3 treatment |
| Full fine-tuning | Trainable | Trainable | Adaptation/forgetting baseline |
| High-level adaptation | Trainable | Frozen | Module-specific control |

All trainable variants must use the same examples, order, token budget,
optimizer family, evaluation code, and seeds where applicable. If LoRA is added,
its trainable-parameter count must be reported.

### Grounding metrics

- File/function Recall@1/5 and MRR
- Symbol or interface hallucination rate
- Patch application rate and executable test success
- Relative degradation under irrelevant-context injection
- Prediction change under decisive-evidence removal or replacement

### Reasoning-retention metrics

Evaluate the same checkpoints on held-out reasoning tasks not used for
retrieval-grounded adaptation. Report pre/post scores, absolute changes,
confidence intervals or seed variation, and a predefined non-inferiority test.
A provisional maximum acceptable absolute drop is two percentage points, to be
revised before the run according to benchmark variance.

### Evidence supporting H3

H3 is supported only if low-level adaptation:

1. improves predefined grounding metrics over Frozen HRM-Code;
2. retains more performance under irrelevant context;
3. keeps reasoning performance within the non-inferiority margin; and
4. provides a better grounding/retention trade-off than full and high-level-only
   adaptation.

Grounding improvement alone is insufficient, and a non-significant change on a
small reasoning set does not prove non-degradation.

## Dependencies among hypotheses

H3 requires a stable HRM-Code starting checkpoint but not an indefinitely
"finished" model. H1 and H2 require a fixed baseline and shared retrieval
conditions. Testing more than one continuation-pretraining checkpoint would
help determine whether adaptation effects depend on base code capability, but
this is optional for the short sprint.
