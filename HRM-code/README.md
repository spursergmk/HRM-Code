# HRM-Code seven-day continuation-pretraining run

This folder turns the current 151.6M-token pilot into a reproducible single-GPU
experiment. It is an orchestration layer over the repository root; keep this
folder inside the HRM-Text/HRM-Code checkout.

The workflow enforces three gates before the result is treated as an
experiment:

1. **D0 data audit:** checks ready-data integrity, clean-corpus split isolation,
   language/repository concentration, licenses, exact duplicates, length
   statistics, hashes, and exact-file benchmark contamination.
2. **Aggregate base evaluation:** evaluates the untouched HRM-Text checkpoint
   across the complete prepared validation split and writes JSON metrics.
3. **Milestone checkpoints:** saves weights-only snapshots when training first
   crosses 50M and 100M consumed tokens, then saves the normal final
   model-plus-optimizer checkpoint at the end of the epoch.

The current corpus has unknown licenses. The example configuration explicitly
allows this only as a private research pilot. Do not distribute the corpus or
trained weights.

## Expected AutoDL layout

```text
/root/autodl-tmp/
|-- HRM-Text/                         # this repository
|-- models/HRM-Text-1B/              # model.safetensors + tokenizer.json
|-- hrm-code-data/
|   |-- 02_clean/hrm_code_100m_v1/   # language=*/part-*.parquet
|   `-- 03_ready/
|       |-- hrm_code_100m_v2/         # train V1 binary data
|       `-- hrm_code_validation/      # held-out V1 binary data
|-- checkpoints/hrm-code/
`-- results/hrm-code/
```

At least about 30 GiB of free space is recommended before training. The two
model-only milestone snapshots and final model-plus-optimizer checkpoint are
the largest outputs. Upload accepted checkpoints to Aliyun Drive promptly and
verify their SHA-256 manifest before deleting local copies.

## 1. Environment

```bash
cd /root/autodl-tmp/HRM-Code
bash HRM-code/setup_autodl.sh
source /root/autodl-tmp/hrm-code-env/bin/activate
```

FlashAttention is not required. The repository uses the PyTorch SDPA PrefixLM
backend.

## 2. Configure

```bash
cd /root/autodl-tmp/HRM-Code
cp HRM-code/config.env.example HRM-code/config.env
sed -n '1,240p' HRM-code/config.env
```

Edit paths if your instance layout differs. `config.env` is ignored by Git.

## 3. Run each gate visibly

Running stages separately is recommended because it leaves an auditable stop
point before the expensive training run.

```bash
bash HRM-code/run.sh preflight
bash HRM-code/run.sh benchmarks
bash HRM-code/run.sh audit
bash HRM-code/run.sh baseline
bash HRM-code/run.sh smoke
bash HRM-code/run.sh train
bash HRM-code/run.sh evaluate
```

`benchmarks` downloads HumanEval and MBPP metadata and stores only normalized
SHA-256 fingerprints. The audit currently detects exact normalized file
matches, not near-duplicates or embedded solution fragments.

If all prerequisites are already in place, the same sequence can be launched
with:

```bash
bash HRM-code/run.sh all
```

For a costly run, prefer `tmux`:

```bash
tmux new -s hrm-code
bash HRM-code/run.sh train 2>&1 | tee /root/autodl-tmp/results/hrm-code/train.log
```

Detach with `Ctrl-b d`; return with `tmux attach -t hrm-code`.

## Outputs

```text
results/hrm-code/
|-- audit/d0_report.json
|-- benchmark_signatures.json
|-- base_validation.json
|-- milestone_50000000_validation.json
|-- milestone_100000000_validation.json
|-- final_validation.json
|-- comparison.json
`-- checkpoint_sha256.txt

checkpoints/hrm-code/full/
|-- fsdp2_tokens_50000000_step_*/     # weights only
|-- fsdp2_tokens_100000000_step_*/    # weights only
|-- fsdp2_epoch_1/                    # model + optimizer
`-- carry_epoch_1.0.pt
```

## Recovery from a weights-only milestone

If an instance stops after a completed weights-only milestone but before the
final epoch checkpoint, do not use `resume_from`. Use the recovery entry point:

```bash
bash HRM-code/recover_from_weights.sh \
  /path/to/fsdp2_tokens_50000000_step_1526 \
  1526
```

It loads the model snapshot, deterministically skips the matching prefix of the
prepared epoch, resets Adam state, applies a 50-step recovery warmup, and
continues the original global step/LR schedule. This is a disclosed warm-start
recovery, not exact resume: optimizer moments and RNG state were not stored.
Use a separate recovery log and retain the pre-interruption configuration.

At a global token batch of 32,768, 50M and 100M are first crossed at steps
1,526 and 3,052. With the current trainer's complete-batch policy, the
151,642,367-token dataset yields 4,627 optimizer steps and consumes 151,617,536
packed token positions; the 24,831-token incomplete tail is dropped. Checkpoint
metadata records the exact step and approximate consumed-token count.

## Interpreting the result

- Compare aggregate validation loss and token accuracy in `comparison.json`.
- These are next-token metrics, not pass@1 and not SWE-bench resolution rate.
- Run HumanEval generation and execution before claiming better functional
  code generation.
- Keep the final test split untouched while selecting checkpoints.

## Deliberate limitations

- `license=unknown` is accepted only through an explicit private-pilot waiver.
- Contamination scanning is exact-file fingerprinting, not near-duplicate
  detection.
- The final checkpoint contains model and optimizer state but does not preserve
  the exact mid-epoch dataloader cursor. The planned run ends at an epoch
  boundary, so it is suitable for subsequent continuation from a new epoch or
  dataset, not bit-identical recovery from arbitrary interruption.
- Aliyun Drive upload remains manual because no authenticated CLI tool has been
  selected. Generate and verify `checkpoint_sha256.txt` before upload/removal.
