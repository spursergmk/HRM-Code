from __future__ import annotations

import argparse
import difflib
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
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-generation", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-instances", type=int)
    args = parser.parse_args()
    from simple_inference_engine import inference_generate, inference_load_checkpoint

    rows = read_jsonl(args.data)
    if args.max_instances:
        rows = rows[:args.max_instances]
    ckpt = inference_load_checkpoint(
        str(args.checkpoint), args.epoch, ckpt_use_ema=False,
        ckpt_weights_path=str(args.weights) if args.weights else None,
    )
    prompts = [(i, ("direct", row["instruction"])) for i, row in enumerate(rows)]
    generations = [""] * len(rows)
    for index, text in inference_generate(
        ckpt, iter(prompts), args.max_context, args.max_generation,
        args.batch_size, 0.0,
    ):
        generations[index] = text
    outputs = []
    valid = exact_files = exact_patches = 0
    recalls = []
    similarities = []
    for row, text in zip(rows, generations):
        patch = extract_unified_diff(text)
        is_valid, failures, paths = validate_unified_diff(patch)
        gold_patch = extract_unified_diff(row["response"])
        exact_patch = patch == gold_patch
        similarity = difflib.SequenceMatcher(None, gold_patch, patch).ratio()
        gold = set(row["metadata"]["gold_files"])
        predicted = set(paths)
        recall = len(gold & predicted) / max(1, len(gold))
        recalls.append(recall)
        valid += int(is_valid)
        exact_files += int(gold == predicted)
        exact_patches += int(exact_patch)
        similarities.append(similarity)
        outputs.append({
            "instance_id": row["metadata"]["instance_id"],
            "raw_generation": text, "model_patch": patch,
            "valid_diff": is_valid, "validation_failures": failures,
            "predicted_files": paths, "gold_files": sorted(gold),
            "file_recall": recall, "exact_file_set": gold == predicted,
            "exact_patch": exact_patch, "patch_similarity": similarity,
        })
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / "predictions.jsonl", outputs)
    summary = {
        "status": "pass", "instances": len(rows),
        "valid_diff_rate": valid / max(1, len(rows)),
        "file_recall": sum(recalls) / max(1, len(recalls)),
        "exact_file_set": exact_files / max(1, len(rows)),
        "exact_patch_rate": exact_patches / max(1, len(rows)),
        "mean_patch_similarity": sum(similarities) / max(1, len(similarities)),
        "note": "structural/gold proxy only; not git-apply or executable SWE-bench resolved rate",
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
