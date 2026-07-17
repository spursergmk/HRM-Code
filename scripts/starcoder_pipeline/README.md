# StarCoderData small-disk pipeline

`stream_clean.py` streams one language subset from the gated
`bigcode/starcoderdata` dataset, applies conservative file/content filters,
deduplicates accepted rows, performs a deterministic repository-level split,
and writes bounded Parquet shards.

The accepted-token quota is estimated as UTF-8 bytes divided by four. It is a
storage/processing pilot estimate, not an exact tokenizer count. Exact quota
construction must use the HRM checkpoint tokenizer in the later tokenization
stage.

This tool intentionally does not enforce a license allowlist because the
dataset's license field/schema must be audited first. Unknown licenses remain
visible in output and must be excluded before production training.

`prepare_hrm_code_data.py` performs the production allowlist gate, constructs
PrefixLM code-completion examples, tokenizes with the original HRM tokenizer,
and writes the V1 binary layout consumed by `dataset_new.py`.

`run_gpu_experiment.sh` launches the one-step, ten-step, or full 100M-token
single-GPU experiment using `config/cfg_code_cpt.yaml`.

`evaluate_validation.sh` compares either the original Hugging Face checkpoint
or an FSDP2 checkpoint on the same deterministic held-out packed batches. It
uses the evaluation-only path in `pretrain.py` and writes aggregate metrics to
JSON without backward or optimizer updates.

The active model attention path is pure PyTorch SDPA (`models/sdpa_prefixlm.py`)
and does not require the external FlashAttention package. Packed sequences are
isolated explicitly and use PrefixLM masks; inference uses the same backend
with the repository's static KV cache.

`prepare_hrm_code_data.py --split {train,validation,test}` converts a selected
repository-level split. The default is `train`. License filtering remains
mandatory and `unknown` is never accepted unless explicitly requested.
