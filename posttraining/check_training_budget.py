#!/usr/bin/env python3
"""Verify that prepared epoch shuffles can supply the requested optimizer steps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Allow direct execution as `python posttraining/check_training_budget.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from multipack_sampler import MultipackDistributedBatchSampler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--global-batch", required=True, type=int)
    parser.add_argument("--micro-batch", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    args = parser.parse_args()
    if args.global_batch % args.micro_batch:
        raise SystemExit("global batch must be divisible by micro batch on one GPU")
    accumulation = args.global_batch // args.micro_batch
    optimizer_steps = 0
    epoch_micro_batches = []
    max_sample = 0
    samples = 0
    for epoch in range(args.epochs):
        epoch_dir = args.data / f"epoch_{epoch}"
        inst = np.load(epoch_dir / "inst_len.npy", mmap_mode="r")
        resp = np.load(epoch_dir / "resp_len.npy", mmap_mode="r")
        lengths = np.asarray(inst + resp - 1)
        max_sample = max(max_sample, int(lengths.max()))
        samples += len(lengths)
        if int(lengths.max()) > args.micro_batch:
            raise SystemExit(
                f"sample length {int(lengths.max())} exceeds micro batch {args.micro_batch}"
            )
        sampler = MultipackDistributedBatchSampler(
            lengths=lengths,
            batch_max_length=args.micro_batch,
            drop_last_batch=True,
            rank=0,
            num_replicas=1,
        )
        micro_batches = sum(1 for _ in sampler.iter())
        epoch_micro_batches.append(micro_batches)
        optimizer_steps += micro_batches // accumulation
    result = {
        "status": "pass" if optimizer_steps >= args.steps else "fail",
        "requested_optimizer_steps": args.steps,
        "available_optimizer_steps": optimizer_steps,
        "gradient_accumulation_steps": accumulation,
        "epoch_micro_batches": epoch_micro_batches,
        "max_sample_tokens_after_shift": max_sample,
        "sample_epoch_occurrences": samples,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if optimizer_steps < args.steps:
        raise SystemExit("prepared data cannot supply the requested token budget")


if __name__ == "__main__":
    main()
