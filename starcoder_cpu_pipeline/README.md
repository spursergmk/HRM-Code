# StarCoderData CPU pipeline

This staged pipeline converts `bigcode/starcoderdata` into the V1 binary layout
consumed by `dataset_new.py`. It is intended for AutoDL CPU instances; large
files move between instances through private Aliyun Drive storage rather than a
local laptop.

```text
inventory -> download -> clean -> sample -> tokenize -> verify -> Aliyun Drive
```

- `inventory`: pin a Hugging Face revision and record the Parquet inventory.
- `download`: download one file at a time with resumable state and SHA256.
- `clean`: stream Parquet, filter paths/content/secrets, globally deduplicate
  exact content with SQLite, and split deterministically by repository.
- `sample`: apply deterministic language quotas and write bounded JSONL shards.
- `tokenize`: encode in two streaming passes with the original HRM tokenizer.
- `verify`: check all token/index bounds and write an upload manifest.

## Install

```bash
cd starcoder_cpu_pipeline
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp config.example.yaml config.yaml
```

Edit all paths in `config.yaml`, place the HRM checkpoint's `tokenizer.json` at
the configured location, accept the dataset terms, and export a read-only token:

```bash
export HF_TOKEN='<READ_ONLY_TOKEN>'
```

Never save credentials in the YAML file.

## Smoke test

```bash
python run_pipeline.py inventory --config config.yaml
```

Replace `dataset.revision: main` with the commit SHA written by inventory, then:

```bash
python run_pipeline.py download --config config.yaml --limit 10
python run_pipeline.py clean --config config.yaml --limit 10
```

Temporarily set `sampling.target_tokens: 1000000` and use a new dataset name:

```bash
python run_pipeline.py sample --config config.yaml
python run_pipeline.py tokenize --config config.yaml
python run_pipeline.py verify --config config.yaml --hashes
```

The final directory must contain `metadata.json`, `tokens.npy`,
`tokenizer.json`, `tokenizer_info.json`, `epoch_0/*.npy`, `manifest.json`,
`manifest.sha256`, and `verification_report.json`. Continue only when the report
contains `"ok": true`.

## Full run

```bash
python run_pipeline.py download --config config.yaml
python run_pipeline.py clean --config config.yaml
python run_pipeline.py sample --config config.yaml
python run_pipeline.py tokenize --config config.yaml
python run_pipeline.py verify --config config.yaml --hashes
```

Download and cleaning stages are resumable. Preserve
`00_admin/state/exact_dedup.sqlite3` for the entire data version. Sampled and
tokenized outputs are immutable: choose a new dataset name after changing any
filter, language weight, tokenizer, or context setting.

## Aliyun Drive handoff

Upload through AutoPanel after verification:

1. Optional raw archive: `01_raw/starcoderdata_v1/`.
2. Clean shards: `02_clean/starcoder_clean_v1/`.
3. Reports and configuration: `00_admin/`.
4. Final binary dataset: `04_tokenized/<dataset_name>/`.
5. Randomly download one uploaded version and run `sha256sum -c manifest.sha256`.

JSONL shards default to approximately 1 GiB because uploads may not resume
reliably. `tokens.npy` remains one file for compatibility with the HRM loader;
1B and 5B int32 tokens occupy approximately 4 GB and 20 GB.

## Data governance

- Repository-level validation/test candidates are excluded from training.
- Sampling token counts are estimates; `build_report.json` contains exact counts.
- Exact duplicates are removed; near-duplicate MinHash is not repeated here.
- Preserve repository, path, and license metadata.
- Keep the data private and honor upstream deletion and license obligations.
