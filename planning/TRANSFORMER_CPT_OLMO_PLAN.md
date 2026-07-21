# Matched Transformer Continuation Pretraining: OLMo 2 1B

## Selected starter

Use `allenai/OLMo-2-0425-1B-Instruct` as the self-owned Transformer starter.
Pin the exact Hugging Face revision before downloading.

Selection reasons:

- 1B-class standard decoder-only Transformer, close to HRM-Code's 1.183B;
- native 4,096-token context, exactly matching the frozen HRM experiment;
- 16 layers, hidden size 2,048, 16 attention heads;
- standard `transformers>=4.48` loading without custom remote model code;
- Apache-2.0 license and unusually complete open training artifacts;
- instruction/RLVR post-training makes frozen and post-CPT CoT prompting
  measurable.

The instruct start is deliberate. Raw-code CPT may improve code modeling while
degrading instruction/CoT behavior; measuring that trade-off is part of the
experiment. The base OLMo checkpoint would be cleaner for language-model CPT
but would not satisfy the immediate CoT-reader requirement.

## Claims

This experiment asks:

> Under the same accepted code files, one-pass scale, 4K context, hardware, and
> milestone protocol, how does a conventional 1B Transformer change from its
> own text/instruction starting checkpoint relative to HRM's change?

Report difference-in-differences on shared downstream metrics. Do not call the
result a pure architecture effect: the starting corpora, tokenizers, and
post-training histories differ.

## Data matching

Use the same 97,580 accepted training files/repository split and deterministic
file order as HRM-Code-v1. Re-run the same prefix/target sample construction
from canonical clean Parquet with the pinned OLMo tokenizer. Never decode and
retokenize HRM `tokens.npy`.

The primary exposure match is **one pass over the same accepted raw files**.
Record:

- accepted/rejected file and sample counts;
- normalized source bytes processed;
- OLMo native prompt/target/total tokens;
- HRM-token count of the same raw manifest for reference;
- estimated training FLOPs and wall time.

Tokenizer-native token totals will differ, so cross-model token loss and
accuracy are not directly comparable. Use bits per byte for held-out LM
comparison and shared generated-task metrics for the main analysis.

## Objective and attention contract

Use an ordinary causal Transformer with prompt positions masked from the loss
and target suffix positions supervised. This matches visible-prefix/target
semantics but does not reproduce HRM's bidirectional PrefixLM attention inside
the visible prefix. Record that difference as part of the architecture/protocol
comparison rather than implementing a fragile custom OLMo attention kernel.

Every stored sequence must satisfy the native tokenizer's 4,096-token limit.
Use BF16 PyTorch SDPA; FlashAttention is not required.

## Training matrix

| ID | Initialization | Data/budget | Purpose |
|---|---|---|---|
| OT0 | frozen OLMo-Instruct | none | Transformer-start reference |
| OTP-1 | OT0 | first 10M native packed tokens, LR `1e-5` | LR/retention pilot |
| OTP-2 | OT0 | same 10M tokens, LR `2e-5` | LR/retention pilot |
| OT-CPT | OT0 | one complete accepted-file pass | final Transformer-Code |

Start with the HRM-scale packed-token batch target of 32,768, BF16, AdamW, the
same beta/weight-decay family, and gradient accumulation as needed. Architecture
specific learning-rate tuning is limited to the two declared 10M-token pilots.
Select by held-out bits per byte, code-generation direction, and instruction/
format retention—not training loss alone.

Save model-only milestones near 50M and 100M native tokens plus final. Preserve
only the selected pilot metrics, not pilot weights, after hash-verified cleanup.

## Evaluation

Evaluate OT0, milestones, and OT-CPT on:

1. OLMo-tokenized held-out files from the same canonical validation manifest;
2. tokenizer-normalized bits per byte;
3. deterministic direct and CoT prompt-format probes;
4. HumanEval when available;
5. the exact P0 clean/oracle/noise/ablation prompts;
6. the frozen SWE-bench-Lite-4K-50 protocol after P1 patch SFT.

For every shared downstream metric `M`, report:

```text
Delta_HRM = M(HRM-Code) - M(HRM-Text)
Delta_OLMo = M(OT-CPT) - M(OT0)
comparative adaptation effect = Delta_HRM - Delta_OLMo
```

## Post-CPT training

After OT-CPT is selected:

- OTL: full-model localization SFT on the same canonical P0 rows;
- OTP: full-model patch SFT on the same canonical P1 rows;
- OT0 remains frozen as the practical before-CPT reference.

Use OLMo's native tokenizer/chat template and the same raw prompts, instance
IDs, 4K context conditions, generation limits, and executable evaluator as HRM.

## Storage policy under 80G

Target allocations:

- source OLMo weights/tokenizer: <=4G;
- one active full training checkpoint and optimizer: <=18G;
- tokenized OLMo train/validation data: <=4G;
- one retained final model-only checkpoint: <=4G;
- logs/metrics: <=2G;
- mandatory free reserve: 20G.

Archive or remove non-selected HRM High/pilot artifacts before OLMo full CPT,
but only after checkpoint hashes and required metrics are verified. Do not keep
multiple OLMo optimizer checkpoints. Refuse a save when the 20G reserve would
be crossed.

## Gates before the full pass

1. pinned revision/license/file-hash manifest;
2. deterministic load/generate and BF16 forward/backward smoke;
3. exact canonical-file and repository-split audit;
4. native-tokenized 4K data audit;
5. 100-step training/checkpoint/reload smoke;
6. two 10M-token pilots with instruction-retention check;
7. measured throughput and disk projection proving the full pass fits the
   remaining schedule and reserve.

If either pilot destroys parseable instruction output or the projected full run
misses the deadline, retain OT0 as the CoT baseline and report the CPT pilot as
a scaling result rather than launching OT-CPT.

## Separate-instance execution and handoff

Run OLMo CPT on a dedicated GPU instance while the primary instance completes
HRM post-training and SWE-bench engineering. Both instances must use the same
pinned repository commit and immutable canonical clean-data manifest. Transfer
the clean Parquet/canonical rows, never HRM-tokenized `tokens.npy`; OLMo performs
native retokenization locally.

Publish two cloud artifacts:

1. `final_model/`: Hugging Face `save_pretrained` weights/config/tokenizer plus
   evaluation metrics; this is sufficient for main-instance evaluation and
   P0/P1 warm-starting;
2. `resume_checkpoint/`: model, optimizer, scheduler, scaler, and step state for
   exact CPT recovery; retain only the latest resumable state.

Each artifact includes `SHA256SUMS`, source model revision, Git commit, data
manifest hash, config, native token count, consumed raw files/bytes, optimizer
step, environment versions, and training log. Upload into a versioned temporary
cloud prefix, verify completion, then mark it ready; never let the main instance
consume a partially uploaded directory.

On the main instance, download into a staging directory, run
`sha256sum -c SHA256SUMS`, load on CPU, execute a deterministic generation smoke,
and only then register the checkpoint for evaluation/post-training. Do not
overwrite the original OLMo starter or any HRM checkpoint.
