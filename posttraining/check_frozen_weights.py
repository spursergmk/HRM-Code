#!/usr/bin/env python3
"""Reload checkpoints and prove that out-of-scope HRM parameters are unchanged."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path


def latest_epoch(root: Path) -> int:
    epochs = [int(path.name.rsplit("_", 1)[-1]) for path in root.glob("fsdp2_epoch_*")]
    if not epochs:
        raise SystemExit(f"no fsdp2_epoch_* checkpoint under {root}")
    return max(epochs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--base-epoch", required=True, type=int)
    parser.add_argument("--adapted", required=True, type=Path)
    parser.add_argument("--adapted-epoch", type=int)
    parser.add_argument("--scope", required=True, choices=["low", "all", "high"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    import torch
    from models.trainable_scope import is_parameter_selected
    from simple_inference_engine import inference_load_checkpoint

    adapted_epoch = args.adapted_epoch or latest_epoch(args.adapted)
    frozen_reference = {}
    if args.scope != "all":
        base = inference_load_checkpoint(str(args.base), args.base_epoch, ckpt_use_ema=False)
        frozen_reference = {
            name: parameter.detach().cpu().clone()
            for name, parameter in base.model.named_parameters()
            if not is_parameter_selected(name, args.scope)
        }
        del base
        gc.collect()
        torch.cuda.empty_cache()

    adapted = inference_load_checkpoint(str(args.adapted), adapted_epoch, ckpt_use_ema=False)
    mismatched = []
    compared_parameters = 0
    compared_tensors = 0
    for name, parameter in adapted.model.named_parameters():
        if is_parameter_selected(name, args.scope):
            continue
        compared_tensors += 1
        compared_parameters += parameter.numel()
        reference = frozen_reference.get(name)
        if reference is None or not torch.equal(reference, parameter.detach().cpu()):
            mismatched.append(name)
    result = {
        "status": "pass" if not mismatched else "fail",
        "scope": args.scope,
        "adapted_epoch": adapted_epoch,
        "frozen_tensors_compared": compared_tensors,
        "frozen_parameters_compared": compared_parameters,
        "mismatched_names": mismatched,
        "note": "scope=all has no frozen parameters; successful model reload is still checked",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if mismatched:
        raise SystemExit("frozen parameters changed")


if __name__ == "__main__":
    main()
