from __future__ import annotations

import argparse
import json
from pathlib import Path

from downstream.common import (
    extract_unified_diff,
    read_jsonl,
    validate_unified_diff,
    write_json,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-generation", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    from simple_inference_engine import inference_generate, inference_load_checkpoint

    rows = read_jsonl(args.manifest)
    ckpt = inference_load_checkpoint(
        str(args.checkpoint), args.epoch, ckpt_use_ema=False,
        ckpt_weights_path=str(args.weights) if args.weights else None,
    )
    prompts = []
    overflows: set[int] = set()
    for index, row in enumerate(rows):
        prompt = row["instruction"].strip()
        if ckpt.tokenize_prompt("direct", prompt).size + args.max_generation > args.max_context:
            overflows.add(index)
        prompts.append((index, ("direct", prompt)))
    generations = [""] * len(rows)
    for index, generation in inference_generate(
        ckpt, iter(prompts), args.max_context, args.max_generation,
        args.batch_size, 0.0,
    ):
        generations[index] = generation

    official, raw = [], []
    valid_count = 0
    for index, (row, generation) in enumerate(zip(rows, generations)):
        patch = "" if index in overflows else extract_unified_diff(generation)
        valid, failures, paths = validate_unified_diff(patch)
        valid_count += int(valid)
        official.append({
            "instance_id": row["instance_id"],
            "model_name_or_path": args.model_label,
            "model_patch": patch,
        })
        raw.append({
            "instance_id": row["instance_id"], "raw_generation": generation,
            "model_patch": patch, "valid_diff": valid,
            "validation_failures": failures, "modified_paths": paths,
            "prompt_overflow": index in overflows,
        })
    args.output.mkdir(parents=True)
    write_jsonl(args.output / "predictions.jsonl", official)
    write_jsonl(args.output / "raw_generations.jsonl", raw)
    summary = {
        "status": "pass", "model": args.model_label,
        "instances": len(rows), "valid_diffs": valid_count,
        "valid_diff_rate": valid_count / max(1, len(rows)),
        "prompt_overflows": len(overflows), "temperature": 0.0,
        "max_context": args.max_context, "max_generation": args.max_generation,
        "manifest": str(args.manifest),
    }
    write_json(args.output / "generation_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
