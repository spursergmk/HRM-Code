#!/usr/bin/env python3
"""Fail fast on missing paths, incompatible runtime, and insufficient disk."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def require(path: Path, kind: str = "file") -> None:
    ok = path.is_dir() if kind == "dir" else path.is_file()
    if not ok:
        raise SystemExit(f"missing required {kind}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--train-data", required=True, type=Path)
    parser.add_argument("--validation-data", required=True, type=Path)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--min-free-gib", type=float, default=28.0)
    parser.add_argument("--global-batch-size", type=int, default=32768)
    parser.add_argument("--milestone-tokens", default="50000000,100000000")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()

    require(args.repo / "pretrain.py")
    require(args.base_model / "model.safetensors")
    require(args.base_model / "tokenizer.json")
    for dataset in (args.train_data, args.validation_data):
        require(dataset, "dir")
        for name in ("metadata.json", "tokens.npy", "epoch_0"):
            require(dataset / name, "dir" if name == "epoch_0" else "file")

    train_metadata = json.loads((args.train_data / "metadata.json").read_text())
    dataset_tokens = int(train_metadata["total_length"])
    total_steps = dataset_tokens // args.global_batch_size
    effective_tokens = total_steps * args.global_batch_size
    milestones = [int(value) for value in args.milestone_tokens.split(",") if value]
    if not milestones or any(value <= 0 for value in milestones):
        raise SystemExit("milestone token counts must be positive integers")
    if any(value > effective_tokens for value in milestones):
        raise SystemExit(
            f"a milestone exceeds the {effective_tokens} tokens consumed by complete global batches"
        )

    args.checkpoint_root.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(args.checkpoint_root)
    free_gib = usage.free / 1024**3
    if free_gib < args.min_free_gib:
        raise SystemExit(
            f"only {free_gib:.2f} GiB free under {args.checkpoint_root}; "
            f"require at least {args.min_free_gib:.2f} GiB"
        )

    gpu = None
    if args.require_gpu:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable")
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("GPU/PyTorch combination does not support BF16")
        gpu = torch.cuda.get_device_name(0)

    print(json.dumps({
        "status": "ok",
        "free_gib": round(free_gib, 2),
        "minimum_free_gib": args.min_free_gib,
        "dataset_tokens": dataset_tokens,
        "optimizer_steps": total_steps,
        "effective_consumed_tokens": effective_tokens,
        "dropped_tail_tokens": dataset_tokens - effective_tokens,
        "milestone_steps": {
            str(value): (value + args.global_batch_size - 1) // args.global_batch_size
            for value in milestones
        },
        "gpu": gpu,
    }, indent=2))


if __name__ == "__main__":
    main()
