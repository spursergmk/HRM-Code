# HRM-Code

HRM-Code is a reproducible continuation-pretraining project built from
[HRM-Text](https://github.com/sapientinc/HRM-Text). It adapts the public
1.18B-parameter HRM-Text checkpoint to source-code completion using a curated
StarCoderData subset, a pure PyTorch SDPA PrefixLM backend, and a single
NVIDIA RTX PRO 6000 Blackwell GPU.

This fork is designed around a practical workflow:

- **AutoDL CPU instances** stream, filter, deduplicate, and shard source code.
- **Aliyun Drive (8 TB)** is the durable data lake between short-lived instances.
- **AutoDL GPU instances** tokenize the selected Parquet data, train, validate,
  and save FSDP2 checkpoints.
- **A MacBook Air** stores only source code, reports, checksums, and experiment
  metadata; it never needs to hold the corpus.

> **Data-license warning:** the pilot corpus reported below contains only
> `license=unknown` records because the selected StarCoderData view did not
> expose usable license metadata. It is suitable only for private research and
> engineering validation. Do not redistribute the data or resulting checkpoint,
> and do not use it commercially, without reconstructing the corpus with verified
> license metadata and an explicit allowlist.

## Current result

| Item | Result |
|---|---:|
| Base checkpoint | `sapientinc/HRM-Text-1B` |
| Model parameters | 1,182,793,728 |
| Training hardware | RTX PRO 6000 Blackwell Server Edition, 94.97 GiB |
| Software observed | PyTorch 2.8.0 + CUDA 12.8, BF16 |
| Clean source files | 97,580 train / 211 validation / 185 test |
| Prepared training examples | 113,736 |
| Prepared training tokens | 151,642,367 |
| Completed continuation pretraining | 151.6M packed tokens, one data pass |
| Frozen HRM-Text held-out result | loss 1.73460, token accuracy 0.71035 |
| HRM-Code 50M milestone | loss 1.03827, token accuracy 0.78514 |
| Final HRM-Code held-out result | loss 0.98546, token accuracy 0.79300 |
| Held-out evaluation size | 296 identical packed batches per checkpoint |

These are aggregate teacher-forced next-token metrics on one fixed held-out
dataset. They establish successful code-domain adaptation, but they are not
functional code correctness, HumanEval pass@1, or SWE-bench resolution rates.

The full English project review is available as
[`docs/hrm_code_project_review.tex`](docs/hrm_code_project_review.tex) and a
compiled PDF under [`output/pdf/`](output/pdf/).

## What changed from HRM-Text

1. `models/sdpa_prefixlm.py` replaces the external FlashAttention 3 dependency.
   Prefix tokens attend bidirectionally, response tokens attend causally, packed
   samples remain isolated, and static KV-cache inference uses the same backend.
2. `pretrain.py` can initialize from Hugging Face `model.safetensors`, use token
   micro-batches with gradient accumulation, stop after a fixed number of steps,
   disable checkpoint writes for smoke tests, and aggregate held-out metrics.
3. `scripts/starcoder_pipeline/` provides streaming cleaning, exact tokenization,
   integrity checks, GPU checks, deterministic split conversion, launchers, and
   validation comparison.
4. `starcoder_cpu_pipeline/` provides the larger staged CPU workflow with
   resumable inventory, download, cleaning, sampling, tokenization, and manifests.
5. FlashAttention build requirements were removed. This avoids GitHub submodule
   downloads and Hopper-specific build assumptions on AutoDL.
6. `posttraining/` adds a pinned retrieval-grounded file-localization pipeline,
   strict Low/Full/High parameter scopes, deterministic generation metrics,
   noise/evidence controls, frozen-weight audits, and disk-bounded launchers.

## Repository layout

```text
HRM-Code/
|-- config/cfg_code_cpt.yaml              # single-GPU continuation config
|-- HRM-code/                              # gated seven-day experiment launcher
|-- knowledge/                             # reusable engineering knowledge documents
|-- seeds/                                 # future ideas not yet committed to planning
|-- posttraining/                          # retrieval-grounded SFT and evaluation
|-- recipes/                               # approved copyable execution procedures
|-- models/sdpa_prefixlm.py                # pure PyTorch PrefixLM attention
|-- scripts/starcoder_pipeline/            # small-disk and GPU workflow
|-- starcoder_cpu_pipeline/                # staged resumable CPU workflow
|-- docs/hrm_code_project_review.tex       # English review source
|-- output/pdf/                            # compiled review
|-- dataset_new.py                         # packed V1 dataset loader
|-- pretrain.py                            # FSDP2 train/evaluate entry point
`-- requirements-autodl.txt                # lightweight AutoDL dependencies
```

For the current 151.6M-token experiment, start with
[`HRM-code/README.md`](HRM-code/README.md). It provides the D0 data audit,
aggregate base/final evaluation, 50M/100M token checkpointing, preflight checks,
and a single configured launcher.

For retrieval-grounded post-training, start with
[`posttraining/README.md`](posttraining/README.md), then execute the gated
[`posttraining localization recipe`](recipes/posttraining_localization_sft.md).

## End-to-end AutoDL + Aliyun Drive workflow

### 1. Storage layout

Use the same logical layout in Aliyun Drive and under `/root/autodl-tmp`:

```text
HRM-Code/
|-- 00_admin/       # revision, configuration, reports, SHA256 manifests
|-- 01_raw/         # optional raw StarCoderData archive
|-- 02_clean/       # bounded clean Parquet shards
|-- 03_ready/       # tokens.npy, metadata.json, epoch indices
|-- models/         # HRM-Text-1B public checkpoint
`-- checkpoints/    # FSDP2 checkpoints and metrics
```

The CPU instance writes 512 MiB Parquet shards. Upload completed shards through
AutoPanel to Aliyun Drive, verify their hashes, and only then release local disk.
The GPU instance downloads only `02_clean`, the model checkpoint, and the code.
The Mac never receives the data.

### 2. Environment on AutoDL

The AutoDL image already supplies a CUDA-matched PyTorch build. Reuse it instead
of downloading another multi-gigabyte wheel:

```bash
cd /root/autodl-tmp
git clone <YOUR_GITHUB_HRM_CODE_URL> HRM-Code
python -m venv --system-site-packages hrm-code-env
source /root/autodl-tmp/hrm-code-env/bin/activate
python -m pip install -r /root/autodl-tmp/HRM-Code/requirements-autodl.txt
```

Always launch distributed training with the active interpreter:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 ...
```

This avoids accidentally invoking `/root/miniconda3/bin/torchrun` outside the
virtual environment.

### 3. Download the base checkpoint

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download sapientinc/HRM-Text-1B \
  --local-dir /root/autodl-tmp/models/HRM-Text-1B
test -f /root/autodl-tmp/models/HRM-Text-1B/model.safetensors
test -f /root/autodl-tmp/models/HRM-Text-1B/tokenizer.json
```

### 4. Stream and clean StarCoderData on a CPU instance

Accept the gated dataset terms first and export a read-only Hugging Face token.
Pin a dataset revision rather than using `main` in a final run.

```bash
export HF_TOKEN='<READ_ONLY_TOKEN>'
export CLEAN=/root/autodl-tmp/hrm-code-data/02_clean/hrm_code_pilot_v1
mkdir -p "$CLEAN"

python scripts/starcoder_pipeline/stream_clean.py \
  --language python \
  --revision '<PINNED_REVISION>' \
  --output "$CLEAN/language=python" \
  --state-db /root/autodl-tmp/hrm-code-data/00_admin/dedup.sqlite3 \
  --target-tokens 30000000 \
  --shard-mb 512
```

Repeat per language with explicit quotas. The pilot used C, C++, C#, Go, Java,
JavaScript, PHP, Python, Ruby, Rust, Shell, SQL, and TypeScript. Keep the shared
SQLite database so exact normalized-content deduplication spans languages.

For a larger run that archives raw shards first, use
[`starcoder_cpu_pipeline/README.md`](starcoder_cpu_pipeline/README.md).

### 5. Transfer through Aliyun Drive

1. In AutoPanel, upload `02_clean/hrm_code_pilot_v1` and its reports to the
   private Aliyun Drive project directory.
2. On the GPU instance, download that directory into
   `/root/autodl-tmp/hrm-code-data/02_clean/`.
3. Verify the expected Parquet files before tokenization:

```bash
find /root/autodl-tmp/hrm-code-data/02_clean/hrm_code_pilot_v1 \
  -name '*.parquet' -type f | sort
```

Do not publish signed Aliyun Drive links, Hugging Face tokens, cookies, or data.

### 6. Convert the train and held-out splits

Audit licenses before conversion. The command below reproduces the private pilot
only; `--licenses unknown` is deliberately explicit.

```bash
cd /root/autodl-tmp/HRM-Code
export PARQUET='/root/autodl-tmp/hrm-code-data/02_clean/hrm_code_pilot_v1/language=*/part-*.parquet'
export TOKENIZER=/root/autodl-tmp/models/HRM-Text-1B/tokenizer.json

python scripts/starcoder_pipeline/prepare_hrm_code_data.py \
  --input "$PARQUET" \
  --tokenizer "$TOKENIZER" \
  --output /root/autodl-tmp/hrm-code-data/03_ready/hrm_code_train_v1 \
  --split train --licenses unknown --epochs 1

python scripts/starcoder_pipeline/prepare_hrm_code_data.py \
  --input "$PARQUET" \
  --tokenizer "$TOKENIZER" \
  --output /root/autodl-tmp/hrm-code-data/03_ready/hrm_code_validation_v1 \
  --split validation --licenses unknown --epochs 1
```

For a licensed production corpus, omit `--licenses unknown`; the default
allowlist accepts MIT, Apache-2.0, BSD, ISC, Unlicense, CC0, and Artistic-2.0.

Verify both outputs:

```bash
python scripts/starcoder_pipeline/verify_hrm_data.py \
  /root/autodl-tmp/hrm-code-data/03_ready/hrm_code_train_v1 --epochs 1
python scripts/starcoder_pipeline/verify_hrm_data.py \
  /root/autodl-tmp/hrm-code-data/03_ready/hrm_code_validation_v1 --epochs 1
```

### 7. Verify the GPU backend

```bash
python scripts/starcoder_pipeline/check_gpu.py
```

Expected terminal lines include:

```text
PyTorch SDPA BF16 forward/backward: OK
Packed PrefixLM SDPA isolation/causality/backward: OK
```

### 8. Smoke tests and training

```bash
export HRM_REPO=/root/autodl-tmp/HRM-Code
export HRM_DATA_PATH=/root/autodl-tmp/hrm-code-data/03_ready/hrm_code_train_v1
export HRM_HF_MODEL=/root/autodl-tmp/models/HRM-Text-1B
export HRM_CHECKPOINT_ROOT=/root/autodl-tmp/checkpoints/hrm-code
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

bash scripts/starcoder_pipeline/run_gpu_experiment.sh \
  smoke1 global_batch_size=1024 micro_batch_size=1024 log_interval=1

bash scripts/starcoder_pipeline/run_gpu_experiment.sh \
  smoke10 micro_batch_size=1024 log_interval=1

bash scripts/starcoder_pipeline/run_gpu_experiment.sh \
  full micro_batch_size=1024
```

The configured effective batch is 32,768 tokens. With a 1,024-token micro-batch,
each optimizer step accumulates 32 forward/backward micro-steps.

### 9. Aggregate fixed-set validation

```bash
export HRM_DATA_PATH=/root/autodl-tmp/hrm-code-data/03_ready/hrm_code_validation_v1
mkdir -p /root/autodl-tmp/checkpoints/hrm-code/metrics

bash scripts/starcoder_pipeline/evaluate_validation.sh \
  hf /root/autodl-tmp/models/HRM-Text-1B \
  /root/autodl-tmp/checkpoints/hrm-code/metrics/base.json 10

bash scripts/starcoder_pipeline/evaluate_validation.sh \
  checkpoint /root/autodl-tmp/checkpoints/hrm-code/full \
  /root/autodl-tmp/checkpoints/hrm-code/metrics/trained.json 10
```

The evaluator sets the model to inference mode, performs no backward pass or
optimizer update, and aggregates numerator/denominator pairs across the same
deterministic packed batches.

## Reproducing the review PDF

```bash
mkdir -p output/pdf
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  -outdir=output/pdf docs/hrm_code_project_review.tex
```

## Limitations and next work

- The pilot corpus has unknown license metadata and lacks benchmark
  decontamination; it must not be treated as a distributable training release.
- PyTorch SDPA removes the fragile FA3 build, but the current packed implementation
  loops over sequences and may be slower than an optimized varlen kernel.
- Token-level held-out metrics do not measure repository-level issue resolution.
- The next milestones are: evaluate on SWE-bench; continue HRM-Code pretraining
  until scaling evidence indicates an appropriate token budget; and train a
  parameter-matched non-HRM baseline on identical data and metrics.

## Upstream, citation, and license

This project retains the Apache-2.0 license and derives from
[`sapientinc/HRM-Text`](https://github.com/sapientinc/HRM-Text). Please cite the
upstream work when using this repository:

```bibtex
@misc{wang2026hrmtext,
  title={HRM-Text: Efficient Pretraining Beyond Scaling},
  author={Guan Wang and Changling Liu and Chenyu Wang and Cai Zhou and
          Yuhao Sun and Yifei Wu and Shuai Zhen and Luca Scimeca and
          Yasin Abbasi Yadkori},
  year={2026},
  eprint={2605.20613},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```
