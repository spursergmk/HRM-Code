# Small-Disk Storage Strategy

## Constraint

- AutoDL CPU instance: 50G non-expandable data disk.
- AutoDL GPU instance: 50G non-expandable data disk, currently about 33G free.
- Aliyun Drive: durable project storage.
- Local MacBook Air: code, reports, manifests, and small metadata only.

## Data tiers

| Tier | Contents | Retention policy |
|---|---|---|
| Raw stream | Remote StarCoderData rows before filtering | Do not persist locally for the small-disk workflow |
| Clean shards | Filtered, deduplicated, compressed Parquet plus manifests | Durable copy on Aliyun Drive; temporary local working copy |
| Ready dataset | HRM-tokenized `tokens.npy`, indices, tokenizer metadata | Keep locally on the GPU only for active training; archive versioned copy |
| Checkpoints | Model and optimizer state | Keep latest and selected milestones locally; offload older milestones promptly |
| Results | JSON metrics, logs, configs, checksums | Keep locally and archive; small enough to retain everywhere |

## Recommended architecture

```text
Hugging Face stream
        |
        v
AutoDL CPU: filter + exact dedup + bounded Parquet shards
        |
        v
Aliyun Drive: durable clean-shard archive
        |
        v
AutoDL GPU: download selected clean shards -> tokenize -> train
        |
        +--> metrics/configs/checkpoint milestones -> Aliyun Drive
```

The CPU instance remains preferable for acquisition and cleaning because it is
cheaper and prevents paid GPU idle time. The GPU instance should primarily hold
the active ready dataset and current checkpoint.

## Disk policy

1. Never download the full raw StarCoderData archive.
2. Stream one language and one quota at a time.
3. Write bounded 256-512MB compressed Parquet shards.
4. Upload each completed shard and manifest to Aliyun Drive, verify checksum,
   then remove the local shard only under an approved cleanup recipe.
5. Maintain at least 10G free space as an emergency watermark; stop acquisition
   or checkpoint writing before crossing it.
6. Do not retain clean Parquet, multiple ready-dataset versions, and many full
   optimizer checkpoints simultaneously on the GPU.
7. Do not train directly from a mounted cloud drive. Random reads and transient
   network failures make it slower and less reproducible than a local active
   cache.

## Capacity reasoning

The prepared token array uses 32-bit integers, so its main storage cost is
approximately:

```text
stored token bytes = number of tokens * 4
```

Examples, excluding indices and metadata:

| Token count | `tokens.npy` payload |
|---:|---:|
| 151.6M | about 0.61GB |
| 500M | about 2.0GB |
| 1B | about 4.0GB |

Thus the active prepared dataset is not the main 33G risk. Clean source shards,
temporary duplicate copies, Python environments, and especially repeated model
plus optimizer checkpoints are more likely to exhaust the disk.

Actual Parquet and checkpoint sizes must be measured with `du`; estimates do not
authorize a run.

## Can the GPU instance process data directly?

Yes, technically. The existing streaming cleaner and tokenizer can run on the
GPU instance without using the GPU. This is acceptable when:

- the CPU instance is unavailable;
- the selected corpus is bounded and known to fit;
- the GPU would otherwise be idle;
- at least the emergency free-space watermark remains;
- raw data are streamed rather than archived;
- no training job is running concurrently.

It is not the default because acquisition and cleaning consume paid GPU-instance
time, compete for CPU/RAM/network resources, and increase the chance that a data
or checkpoint write fills the only local disk.

## Immediate pilot recommendation

With about 33G free, the current 151.6M-token dataset can be processed and kept
on the GPU as an active dataset. Use this lifecycle:

1. Keep the durable clean Parquet copy on Aliyun Drive.
2. Download only the selected clean version to the GPU.
3. Tokenize to one ready dataset and verify it.
4. Archive its metadata, report, and checksum immediately.
5. Once the ready dataset and cloud clean copy are verified, clean Parquet may
   be removed from the GPU under an approved cleanup recipe.
6. Keep only the latest restart checkpoint and explicitly selected milestone
   checkpoints locally; archive older checkpoints before removal.

## Scaling recommendation

- Up to roughly 500M-1B prepared tokens may fit in principle, but only after
  measuring clean-shard and checkpoint footprints and enforcing lifecycle
  cleanup.
- A 1B-token ready store is only about 4GB, so the current 33G-free GPU should
  normally keep that ready dataset locally in full. Rolling shard downloads are
  not needed at this scale unless clean intermediates or checkpoints consume the
  remaining budget.
- For each scale, create one ready version at a time. Do not keep 150M, 500M,
  1B, and long-context variants together on the GPU.
- Long-context variants should reference the same underlying token store where
  possible rather than duplicating source data without need.
- If checkpoint retention alone approaches the watermark, storage—not data
  download—becomes the scaling bottleneck.

Shard boundaries are storage and transport boundaries, not capability-based
curriculum stages. At larger scales, train a predetermined shuffled shard order,
prefetch the next bounded shard set, and evaluate at fixed consumed-token
milestones independent of shard changes.

## Preflight measurements required

Before the next data movement or training run, record:

```bash
df -h /root/autodl-tmp
du -sh /root/autodl-tmp/hrm-code-data/*
du -sh /root/autodl-tmp/checkpoints/* 2>/dev/null || true
du -sh /root/autodl-tmp/hrm-code-env /root/autodl-tmp/models/* 2>/dev/null || true
```

These commands are diagnostic only. Cleanup commands belong in a separate
approved recipe after exact targets and cloud backups are verified.
