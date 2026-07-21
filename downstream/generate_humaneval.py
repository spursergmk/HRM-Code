from __future__ import annotations

import argparse
import json
from pathlib import Path

from downstream.common import write_json, write_jsonl


def clean_completion(prompt: str, generation: str) -> str:
    text = generation.rstrip()
    left_trimmed = text.lstrip()
    if left_trimmed.startswith("```") and left_trimmed.endswith("```"):
        lines = left_trimmed.splitlines()
        text = "\n".join(lines[1:-1]).rstrip()
    if text.startswith(prompt):
        text = text[len(prompt):]
    return text.rstrip() + "\n" if text.strip() else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", default="openai/openai_humaneval")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-generation", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--model-label", required=True)
    args = parser.parse_args()
    if args.max_context > 4096 or args.max_generation <= 0:
        raise ValueError("invalid generation budget")

    from datasets import load_dataset
    from huggingface_hub import HfApi
    from simple_inference_engine import inference_generate, inference_load_checkpoint

    revision = HfApi().dataset_info(args.dataset, revision=args.revision).sha
    rows = list(load_dataset(args.dataset, split="test", revision=revision))
    if len(rows) != 164:
        raise ValueError(f"expected 164 HumanEval rows, got {len(rows)}")
    ckpt = inference_load_checkpoint(
        str(args.checkpoint), args.epoch, ckpt_use_ema=False,
        ckpt_weights_path=str(args.weights) if args.weights else None,
    )
    prompts = []
    overflows: set[int] = set()
    for index, row in enumerate(rows):
        prompt = str(row["prompt"])
        if ckpt.tokenize_prompt("direct", prompt).size + args.max_generation > args.max_context:
            overflows.add(index)
        prompts.append((index, ("direct", prompt)))
    generations = [""] * len(rows)
    for index, generation in inference_generate(
        ckpt, iter(prompts), args.max_context, args.max_generation,
        args.batch_size, 0.0,
    ):
        generations[index] = generation

    official = []
    raw = []
    for index, (row, generation) in enumerate(zip(rows, generations)):
        completion = "" if index in overflows else clean_completion(str(row["prompt"]), generation)
        official.append({"task_id": row["task_id"], "completion": completion})
        raw.append({
            "task_id": row["task_id"], "model": args.model_label,
            "raw_generation": generation, "completion": completion,
            "prompt_overflow": index in overflows,
        })
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / "samples.jsonl", official)
    write_jsonl(args.output / "raw_generations.jsonl", raw)
    manifest = {
        "status": "pass", "dataset": args.dataset,
        "requested_revision": args.revision, "resolved_revision": revision,
        "model": args.model_label, "checkpoint": str(args.checkpoint),
        "weights": str(args.weights) if args.weights else None,
        "temperature": 0.0, "samples_per_task": 1,
        "max_context": args.max_context, "max_generation": args.max_generation,
        "tasks": len(rows), "prompt_overflows": len(overflows),
    }
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
