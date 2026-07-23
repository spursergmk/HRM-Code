"""Generate and score bounded oracle-span replacements."""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

from downstream.common import read_jsonl, write_json, write_jsonl


def clean_replacement(text: str) -> str:
    cleaned = text
    stripped = cleaned.lstrip()
    if stripped.startswith("```") and stripped.rstrip().endswith("```"):
        lines = stripped.splitlines()
        cleaned = "\n".join(lines[1:-1])
    return cleaned.rstrip("\r\n") + "\n" if cleaned.strip() else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-generation", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    from tokenizers import Tokenizer
    from simple_inference_engine import inference_generate, inference_load_checkpoint

    rows = read_jsonl(args.data)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    ckpt = inference_load_checkpoint(
        str(args.checkpoint), args.epoch, ckpt_use_ema=False,
        ckpt_weights_path=str(args.weights) if args.weights else None,
    )
    prompts = [(i, ("direct", row["instruction"])) for i, row in enumerate(rows)]
    generations = [""] * len(rows)
    for index, text in inference_generate(
        ckpt, iter(prompts), args.max_context, args.max_generation, args.batch_size, 0.0
    ):
        generations[index] = text
    outputs = []
    exact = nonempty = at_limit = 0
    similarities = []
    lengths = []
    for row, raw in zip(rows, generations):
        prediction = clean_replacement(raw)
        gold = clean_replacement(row["response"])
        length = len(tokenizer.encode(raw, add_special_tokens=False).ids)
        similarity = difflib.SequenceMatcher(None, gold, prediction).ratio()
        lengths.append(length)
        similarities.append(similarity)
        exact += int(prediction == gold)
        nonempty += int(bool(prediction.strip()))
        at_limit += int(length >= args.max_generation - 2)
        outputs.append({
            "instance_id": row["metadata"]["instance_id"],
            "path": row["metadata"]["path"],
            "raw_generation": raw,
            "prediction": prediction,
            "gold": gold,
            "exact": prediction == gold,
            "similarity": similarity,
            "generation_tokens": length,
            "at_generation_limit": length >= args.max_generation - 2,
        })
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / "predictions.jsonl", outputs)
    count = max(1, len(rows))
    summary = {
        "status": "pass",
        "task": "oracle-span replacement diagnostic; not SWE-bench",
        "instances": len(rows),
        "exact_replacement_rate": exact / count,
        "mean_similarity": sum(similarities) / count,
        "nonempty_rate": nonempty / count,
        "generation_limit_rate": at_limit / count,
        "mean_generation_tokens": sum(lengths) / count,
        "max_generation": args.max_generation,
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
