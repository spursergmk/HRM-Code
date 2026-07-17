#!/usr/bin/env python3
"""Validate an HRM V1 binary dataset without importing CUDA code."""

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    metadata = json.loads((args.dataset / "metadata.json").read_text())
    tokens = np.load(args.dataset / "tokens.npy", mmap_mode="r")
    checked_samples = 0
    for epoch in range(args.epochs):
        epoch_dir = args.dataset / f"epoch_{epoch}"
        arrays = {name: np.load(epoch_dir / f"{name}.npy", mmap_mode="r") for name in (
            "inst_start", "inst_len", "resp_start", "resp_len"
        )}
        sizes = {len(array) for array in arrays.values()}
        if len(sizes) != 1:
            raise SystemExit(f"epoch {epoch}: index array lengths differ")
        if np.any(arrays["inst_len"] <= 0) or np.any(arrays["resp_len"] <= 1):
            raise SystemExit(f"epoch {epoch}: empty instruction/response")
        if np.any(arrays["resp_start"] != arrays["inst_start"] + arrays["inst_len"]):
            raise SystemExit(f"epoch {epoch}: non-contiguous instruction/response")
        ends = arrays["resp_start"] + arrays["resp_len"]
        if int(ends.max()) > len(tokens):
            raise SystemExit(f"epoch {epoch}: token index out of range")
        lengths = arrays["inst_len"] + arrays["resp_len"]
        if int(lengths.max()) >= int(metadata["max_seq_len"]):
            raise SystemExit(f"epoch {epoch}: sample reaches/exceeds context size")
        checked_samples = len(lengths)
    print(json.dumps({
        "status": "ok", "tokens": len(tokens), "samples": checked_samples,
        "epochs": args.epochs, "max_seq_len": metadata["max_seq_len"],
    }, indent=2))


if __name__ == "__main__":
    main()
