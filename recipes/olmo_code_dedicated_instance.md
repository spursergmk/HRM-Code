# OLMo-Code Dedicated-Instance Recipe

## Status

Accepted implementation recipe for the Transformer control experiment.

## Contract

- Starter: `allenai/OLMo-2-0425-1B-Instruct`, resolved to an immutable Hub SHA
  at download time.
- Input: the same 13 canonical clean Parquet shards used by HRM-Code.
- Accepted files: 97,580 train and 211 validation; `license=unknown` is allowed
  only for the private research pilot.
- Context: 4,096 native OLMo tokens.
- Training: BF16 SDPA, 32,768 packed tokens per optimizer step, target-only
  causal loss, one full prepared-data pass.
- Pilot selection: 10M-token runs at `1e-5` and `2e-5`; minimize held-out bits
  per byte subject to the fixed instruction-retention gate.
- Saved evidence: frozen baseline, pilot metrics, 50M/100M/final metrics,
  exact-resume checkpoint, final portable artifact, and SHA256 manifest.

## Execution

The authoritative implementation is the independent `olmo-code` repository.
On the GPU instance:

```bash
bash scripts/server_setup.sh
source /root/autodl-tmp/olmo-code-env/bin/activate
bash scripts/run.sh preflight
tmux new-session -s olmo-code
bash scripts/overnight.sh
```

Monitor `results/olmo-code/overnight/status.tsv`, the overnight log, GPU use,
and free disk. A successful run ends with `pipeline COMPLETE`.

After interruption during the main run:

```bash
nohup bash scripts/overnight.sh resume > /tmp/olmo-resume-launch.log 2>&1 &
```

## Handoff gate

Only upload the packaged artifact after `verify-artifact` passes. Download the
whole directory on the primary instance and run the same verification before
loading its nested `model/` directory. Keep the exact-resume checkpoint only
when further continuation pretraining may be needed.

## Interpretation

This is a same-scale continuation-pretraining control, not a pure architecture
comparison: the starters, tokenizers, and prior training differ. Compare each
model's before/after delta and shared generated-task metrics. Do not directly
compare token losses across tokenizers.
