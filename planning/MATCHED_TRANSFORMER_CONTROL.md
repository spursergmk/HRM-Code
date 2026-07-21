# Matched Transformer Control for HRM-Code

## Core clarification

Chain-of-thought is not a neural architecture. A practical CoT LLM is normally
an autoregressive Transformer whose instruction/post-training and prompt elicit
explicit reasoning tokens. HRM-Text parameters cannot be loaded into a
Transformer simply by changing a config: layer topology, parameter names,
shapes, recurrence, attention blocks, and optimizer state are incompatible.

## Why one baseline cannot answer every question

### Practical mature baseline

A frozen open code-instruction model such as DeepSeek-Coder-1.3B-Instruct asks:

> Is the current HRM system competitive with a usable same-scale coding LLM?

It is intentionally strong and may defeat the early HRM-Code model. That is a
valid practical result, but it does not isolate architecture because pretraining
and post-training histories differ greatly.

### Same-pipeline adaptation control

A comparable pretrained Transformer is evaluated before and after continuation
pretraining on the same code examples and token/compute budget. It asks:

> Does the HRM family benefit from this code adaptation differently from a
> conventional Transformer family?

This is more informative than comparing only final scores, but it still does
not perfectly isolate architecture because the starting checkpoints and
tokenizers differ.

### From-scratch architecture control

A random HRM and random Transformer of matched size are pretrained on identical
data and compute. This is the cleanest architecture comparison, but 151.6M code
tokens are far too little to produce mature 1B models. Under the current budget,
such a run would mainly compare two severely undertrained systems.

## Recommended two-baseline design

### B-practical: frozen CoT reference

- Candidate: `deepseek-ai/deepseek-coder-1.3b-instruct`.
- No additional training.
- Same retrieved context, prompt information, maximum generated tokens, tools,
  patch parser, and executable harness.
- Reports absolute HumanEval and SWE-bench/Lite performance, latency, and token
  use.

### B-controlled: same-CPT Transformer

- Selected starter: `allenai/OLMo-2-0425-1B-Instruct`, a general 1B-class,
  4K-context Transformer with open training artifacts and instruction/RLVR
  behavior measurable before and after code CPT.
- Evaluate its untouched starting checkpoint.
- Continue training on the same accepted StarCoderData files and PrefixLM
  visible-prefix/target definition for the same declared budget.
- Save 50M/100M/final milestones and run the same downstream protocol.
- Compare improvement from each model's own start, not just raw endpoints.

The instruct start may lose instruction behavior during raw-code CPT, so two
fixed 10M-token LR pilots must test retention before the full pass. The base
OLMo checkpoint would be a cleaner LM control but would not immediately serve
as the required CoT reader.

## Primary analysis

For every downstream metric `M`, report:

```text
ΔHRM = M(HRM-Code) - M(HRM-Text)
ΔTransformer = M(Transformer-CPT) - M(Transformer-start)
relative adaptation effect = ΔHRM - ΔTransformer
```

This difference-in-differences view avoids pretending unequal starting models
were identical. It still requires confidence intervals or per-instance paired
results and must not be called a pure architecture effect.

## What “same data and configuration” should mean

- same raw repository/file manifest and split;
- same visible evidence and target semantics;
- same maximum context condition;
- same consumed-data or compute budget, explicitly defined;
- same milestone schedule and randomization policy;
- same precision and hardware class;
- same downstream instances, retrieval results, generation budget, and tests.

It should not mean blindly copying every optimizer hyperparameter. Different
architectures may require different stable learning rates. Freeze a small,
pre-result tuning budget for each family and report it.

## Tokenizer and loss caveat

Different pretrained checkpoints usually require their native tokenizers.
Therefore raw token counts and token-level cross-entropy are not directly
comparable across model families. Prefer:

- paired downstream pass/resolved outcomes;
- exact same raw examples;
- bytes/characters processed and estimated training FLOPs;
- bits-per-byte or another tokenizer-normalized LM metric if LM comparison is
  required.

Do not force the HRM tokenizer onto a mature Transformer solely to make token
accuracy numerically comparable; that would invalidate its pretrained
embedding and output layers.

## Short-project recommendation

1. Finish and evaluate the current HRM-Code run.
2. Add the frozen practical CoT reference; it is cheap and required by the
   proposal even if HRM loses.
3. Only if time and budget remain, run a 10M-25M-token Transformer-CPT pilot to
   verify retention, throughput, and learning direction.
4. Approve the full 151.6M Transformer control only after the pilot.
5. Defer from-scratch 1B architecture comparison to a longer project with a
   much larger pretraining corpus and compute budget.

## Teammate ownership

The Russian teammate owns delivery of one CoT-capable Transformer model. The
recommended route is the same-corpus continuation control, but model choice and
retention/post-training details are delegated provided the final artifact is
loadable, documented, evaluated before/after, and scientifically consistent.
The bilingual handoff is stored at
`docs/team_handoff_cot_training_en_ru.md`.

## Claims this design supports

- practical competitiveness against an existing CoT coding model;
- comparative adaptation gains under a largely matched code-CPT protocol;
- efficiency trade-offs under shared evaluation infrastructure.

It does not by itself prove that HRM architecture is intrinsically superior to
Transformers.
