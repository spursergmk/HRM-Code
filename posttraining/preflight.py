#!/usr/bin/env python3
"""Fail fast before retrieval-grounded post-training."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def require(path: Path, kind: str = "file") -> None:
    valid = path.is_dir() if kind == "dir" else path.is_file()
    if not valid:
        raise SystemExit(f"missing required {kind}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--base-epoch", type=int, required=True)
    parser.add_argument("--base-weights", required=True, type=Path)
    parser.add_argument("--validation-data", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--min-free-gib", type=float, default=18.0)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()

    for file_path in (
        args.repo / "pretrain.py",
        args.repo / "config/cfg_posttrain_sft.yaml",
        args.repo / "posttraining/build_localization_data.py",
        args.tokenizer,
        args.base_checkpoint / "all_config.yaml",
        args.base_checkpoint / "train_metadata.yaml",
        args.validation_data / "metadata.json",
        args.validation_data / "tokens.npy",
    ):
        require(file_path)
    require(args.base_weights, "dir")
    require(args.base_weights / ".metadata")
    if not list(args.base_weights.glob("*.distcp")):
        raise SystemExit(f"no DCP tensor file in {args.base_weights}")
    require(args.base_checkpoint / f"carry_epoch_{args.base_epoch}.0.pt")

    metadata = json.loads((args.validation_data / "metadata.json").read_text())
    if int(metadata["max_seq_len"]) != 4097:
        raise SystemExit(
            f"expected stored max_seq_len=4097, found {metadata['max_seq_len']}"
        )

    args.artifact_root.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(args.artifact_root).free / 1024**3
    if free_gib < args.min_free_gib:
        raise SystemExit(
            f"only {free_gib:.2f} GiB free; require {args.min_free_gib:.2f} GiB"
        )

    gpu = None
    if args.require_gpu:
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise SystemExit("CUDA with BF16 support is required")
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "vram_gib": round(
                torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
            ),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }

    commit = subprocess.run(
        ["git", "-C", str(args.repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(json.dumps({
        "status": "ok",
        "git_commit": commit,
        "free_gib": round(free_gib, 2),
        "validation_tokens": int(metadata["total_length"]),
        "base_weights": str(args.base_weights),
        "gpu": gpu,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
