# Transformer-CoT Rescue and Training Plan

## Objective and claim boundary

Remove the teammate-delivery dependency by producing one independently
reproducible Transformer baseline and one trained Transformer comparator before
the final report. Do not call either a pure architecture control: their mature
pretraining history differs from HRM-Text/HRM-Code.

The short-sprint deliverables are:

1. **T0 practical baseline:** frozen `Qwen/Qwen2.5-Coder-1.5B-Instruct` under
   the same 4K retrieved evidence and executable evaluation contract;
2. **T1 trained comparator:** the same checkpoint fully fine-tuned on the same
   canonical P0 localization examples, then optionally on the shared P1 patch
   examples;
3. direct-output and CoT-prompt inference conditions with explicit output-token
   and latency accounting.

A random 1B Transformer trained on only 151.6M code tokens remains a later
architecture experiment, not a paper-rescue baseline.

## Model selection

Use Qwen2.5-Coder-1.5B-Instruct as the primary self-owned model because it is a
standard Hugging Face causal Transformer, close enough in scale for a disclosed
practical comparison, code-instruction tuned, and Apache-2.0 licensed. Pin the
exact model revision, tokenizer files, chat template, generation configuration,
and file hashes.

DeepSeek-Coder-1.3B-Instruct remains the teammate/backup candidate because it is
closer to HRM's parameter count, but no short-sprint claim requires both.

## Fairness contract

- Restrict every model to the same serialized issue and retrieved code text and
  a 4,096-token runtime limit, even when the Transformer supports more.
- Use the model's native tokenizer and chat template; do not force the HRM
  tokenizer onto Qwen.
- Use identical instance IDs, context conditions, target semantics, seed, and
  deterministic decoding.
- Compare generated task metrics, latency, peak VRAM, generated tokens, and
  trainable parameters. Do not compare raw token loss/accuracy across different
  tokenizers as if they were equivalent.
- Report starting capability and post-SFT change separately. Do not attribute
  endpoint differences solely to architecture.

## Inference conditions

### Direct condition (primary controlled comparison)

Ask for only the required final JSON or unified diff. Use the same output schema
and generation reserve as HRM. This is the primary Low-HRM versus Transformer
comparison.

### CoT condition (proposal-facing practical comparison)

Ask the model to analyze supplied evidence step by step and place the final
answer in an explicitly parseable final block. Count reasoning and final tokens
together, cap total generation identically across compared systems, and archive
the reasoning trace. CoT is an inference protocol here, not a new architecture
or a claim that hidden reasoning is faithful.

Select direct/CoT prompt wording on the frozen 20-instance development set and
never on the final 50 SWE-bench subset.

## P0 localization training

Reuse the canonical JSONL rows and instance split produced by the HRM P0
builder, not HRM-tokenized `tokens.npy`. Retokenize instruction and response
with the pinned Qwen tokenizer/chat template and mask all prompt positions from
loss. Reassert the complete 4K inequality after serialization.

Run matrix:

| ID | Start | Training | Budget | Role |
|---|---|---|---:|---|
| T0-D | Qwen Coder Instruct | none | 0 | frozen direct baseline |
| T0-C | same | none | 0 | frozen CoT-prompt baseline |
| T1-O | same | 16-example full-SFT overfit | 50 steps | pipeline gate |
| T1-P1 | same | full SFT, LR `1e-5` | ~1M packed tokens | pilot |
| T1-P3 | same | full SFT, LR `3e-5` | ~1M packed tokens | pilot |
| T1-M | same | selected full SFT | ~5M packed tokens | final P0 comparator |

The overfit gate requires valid JSON and a clear gain on the same 16 examples.
Pilot selection uses clean Recall@5, then F1, valid JSON, and retention. Evaluate
T0 and T1-M on the exact clean/oracle/noise25/noise50/ablation artifacts used
for HRM, plus the same held-out code-capability test where compatible.

## P1 patch training

After the 80G SWE-bench controller and gold-patch smoke are ready, retokenize
the shared complete-diff P1 JSONL with Qwen's native tokenizer. Use the same
20-development/50-final IDs and 4K contract as HRM. Compare:

- Q0: frozen T0 patch generation;
- Q1: T1-M initialized, full-model patch SFT;
- H1: selected HRM localization checkpoint, low-only patch SFT;
- H2: same HRM start, full-model patch SFT.

The primary practical comparison is final resolution rate on the frozen subset;
valid diff, apply rate, localization, latency, tokens, and VRAM diagnose why.

## Storage and checkpoints

- Keep only one downloaded Qwen source revision (~one BF16 model) and one active
  trained Transformer checkpoint locally.
- Save weights-only pilot/final checkpoints; remove pilots after metrics and
  hashes are archived.
- Keep at least 20G free and stop before saving if the reserve would be crossed.
- Never delete or overwrite the running HRM experiment; prepare code/data now
  and schedule Transformer GPU work only after HRM completion.

## Execution gates

1. Model/tokenizer revision and license manifest.
2. Deterministic load/generate smoke and peak-VRAM measurement.
3. Frozen T0 localization evaluation.
4. Qwen-native P0 data audit and split/hash equality with HRM canonical rows.
5. Sixteen-example overfit.
6. Two-LR pilot and frozen selection.
7. Main P0 SFT and matched control/retention evaluation.
8. P1 patch SFT only after official harness gold validation.

## Time-box and fallback

The paper-rescue minimum is T0-D/T0-C plus the exact same P0 and final
SWE-bench evaluation adapter. If training time remains, T1-M becomes the trained
Transformer comparator. If P1 is delayed, report P0 grounding and explicitly
leave executable patch adaptation pending. Same-corpus 151.6M-token Transformer
CPT is optional and must not displace these deliverables.
