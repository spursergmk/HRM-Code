# CoT LLM Baseline Selection

## What the proposal means

`CoT LLM (baseline)` is a placeholder category, not a model repository or a
checkpoint named `cotllm`. The proposal specifies:

- open-weight CoT LLMs of comparable size;
- the same retriever and candidate context as HRM;
- the same decoding budget;
- for code repair, an established or minimal coding-agent scaffold backed by
  the selected LLM.

The PDF does not name the model. Selecting and freezing it is part of G2.

## Two baselines serve different claims

### Practical CoT coding baseline

An existing instruction-tuned code LLM is prompted to reason step by step and
then output the required function or patch. It answers the proposal-level
question: does HRM compete with a usable open-weight CoT reader of similar
size?

### Architecture-matched Transformer control

A conventional Transformer is trained on the same samples, token budget, and
optimizer protocol as HRM-Code. It answers the stronger causal question: does
the HRM architecture help under matched training?

The practical baseline is not an architecture-isolated comparison because its
pretraining and post-training data differ from HRM-Code. Both should eventually
be reported, but only the practical baseline is required immediately for the
proposal table.

The self-owned implementation now assigns these roles explicitly:

- practical mature reference: `Qwen/Qwen2.5-Coder-1.5B-Instruct`;
- same-scale continuation-pretraining starter:
  `allenai/OLMo-2-0425-1B-Instruct`.

## Candidate criteria

1. Open weights and an acceptable model license.
2. Approximately 1-1.6B parameters relative to HRM-Code's 1.183B.
3. Code instruction following and stable `transformers`/vLLM loading.
4. Enough context for the frozen retrieved evidence condition.
5. Deterministic generation support and explicit token accounting.
6. Fits the same single-GPU evaluation environment.
7. No hidden API, proprietary agent, or model-specific retrieval advantage.
8. Pinned model revision, tokenizer, chat template, and generation config.

## Shortlist

| Candidate | Size/context | Advantages | Main fairness concern |
|---|---|---|---|
| `deepseek-ai/deepseek-coder-1.3b-instruct` | 1.3B; 16K | Closest parameter match; code-specific; instruction-tuned | Different large-scale pretraining and 2B-token instruction tuning |
| `Qwen/Qwen2.5-Coder-1.5B-Instruct` | 1.54B; 32K | Strong code instruction model; Apache-2.0; longer context | Roughly 30% larger than HRM and stronger post-training advantage |
| `bigcode/starcoder2-3b` | 3B; 16K | Open code model and documented training | Too large and not instruction-tuned; poor primary CoT match |

## Time-boxed self-owned recommendation

Use `Qwen/Qwen2.5-Coder-1.5B-Instruct` as the primary self-owned rescue baseline
because its standard Transformers support and Apache-2.0 license reduce
four-day integration and release risk. Keep
`deepseek-ai/deepseek-coder-1.3b-instruct` as the closer-size teammate/backup
candidate. The Qwen comparison must disclose its approximately 30% larger
parameter count and mature code-specific post-training; it is a practical
baseline, not an architecture-isolated control.

For the user's explicitly required same-scale continuation-pretraining run,
select `allenai/OLMo-2-0425-1B-Instruct`: it is closer to the HRM parameter
scale, has an exact 4K native context, an Apache-2.0 license, standard
Transformers support, and open base/SFT/DPO/RLVR lineage. Its before/after CPT
comparison is the controlled Transformer workstream; Qwen remains the
no-training practical fallback.

## CoT is an inference condition

For this experiment, CoT means a frozen prompt protocol such as:

```text
Analyze the issue step by step using only the retrieved evidence. Identify the
relevant files and likely cause. Then output only the final patch in the
required unified-diff format.
```

The reasoning and final patch tokens both count toward the declared decoding
budget. The HRM and CoT systems receive identical issue text and retrieved code.
Record latency and total generated tokens because externalized CoT may consume
more inference compute than latent HRM reasoning.

## Acceptance smoke test

Before freezing the baseline:

1. load the exact safetensors revision without executing unreviewed remote code;
2. run deterministic generation twice and confirm identical output;
3. validate prompt/chat-template formatting;
4. produce parseable output on a few HumanEval and non-final SWE-bench
   development instances;
5. measure VRAM, latency, input tokens, reasoning tokens, and patch tokens;
6. verify the same retriever/context and maximum generation budget can be used;
7. archive the model revision, license, tokenizer, prompt, and generation JSON.

## Sources

- Proposal: `SMILES_2026_Malykh_Proposal.pdf`, sections 1.1, 1.2, 1.4, 3 and
  Tables 1-2.
- DeepSeek Coder model card:
  https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct
- Qwen2.5 Coder model card:
  https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct
- StarCoder2 model card: https://huggingface.co/bigcode/starcoder2-3b
