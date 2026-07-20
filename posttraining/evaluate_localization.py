"""Generate ranked file predictions and score retrieval-grounded localization."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Iterable


def normalize_path(path: str) -> str:
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_prediction(text: str) -> tuple[list[str], bool]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    decoder = json.JSONDecoder()
    for index, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        files = payload.get("files") if isinstance(payload, dict) else None
        if not isinstance(files, list) or not all(isinstance(path, str) for path in files):
            return [], False
        normalized: list[str] = []
        for path in files:
            value = normalize_path(path)
            if value and value not in normalized:
                normalized.append(value)
        return normalized, True
    return [], False


def score_one(predicted: list[str], gold: list[str], available: set[str], valid: bool) -> dict[str, float]:
    gold_set = set(gold)
    predicted_set = set(predicted)
    intersection = len(predicted_set & gold_set)
    precision = intersection / len(predicted_set) if predicted_set else 0.0
    recall = intersection / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    hallucinated = sum(path not in available for path in predicted)
    return {
        "valid_json": float(valid),
        "recall_at_1": len(set(predicted[:1]) & gold_set) / len(gold_set) if gold_set else 0.0,
        "recall_at_5": len(set(predicted[:5]) & gold_set) / len(gold_set) if gold_set else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_file_set": float(predicted_set == gold_set and bool(gold_set)),
        "hallucinated_paths": float(hallucinated),
        "predicted_paths": float(len(predicted)),
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def bootstrap_interval(
    per_instance: list[dict[str, float]], key: str, samples: int, seed: int
) -> list[float]:
    if not per_instance:
        return [0.0, 0.0]
    rng = random.Random(seed)
    estimates = []
    count = len(per_instance)
    for _ in range(samples):
        estimates.append(mean(per_instance[rng.randrange(count)][key] for _ in range(count)))
    estimates.sort()
    lower = estimates[int(0.025 * (samples - 1))]
    upper = estimates[int(0.975 * (samples - 1))]
    return [lower, upper]


def aggregate(per_instance: list[dict[str, float]], bootstrap_samples: int, seed: int) -> dict:
    keys = [
        "valid_json",
        "recall_at_1",
        "recall_at_5",
        "precision",
        "recall",
        "f1",
        "exact_file_set",
    ]
    summary = {key: mean(row[key] for row in per_instance) for key in keys}
    total_predictions = sum(row["predicted_paths"] for row in per_instance)
    summary["hallucinated_path_rate"] = (
        sum(row["hallucinated_paths"] for row in per_instance) / total_predictions
        if total_predictions else 0.0
    )
    summary["instances"] = len(per_instance)
    summary["bootstrap_95"] = {
        key: bootstrap_interval(per_instance, key, bootstrap_samples, seed)
        for key in ("recall_at_1", "recall_at_5", "f1")
    }
    return summary


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate_condition(args, ckpt, condition_path: Path, output_dir: Path) -> dict:
    from simple_inference_engine import inference_generate

    rows = read_jsonl(condition_path)
    if args.max_instances is not None:
        rows = rows[:args.max_instances]
    prompts = []
    overflow_ids: set[int] = set()
    for index, row in enumerate(rows):
        prompt_tokens = ckpt.tokenize_prompt("direct", row["instruction"])
        if prompt_tokens.size + args.max_generation > args.max_context:
            overflow_ids.add(index)
        prompts.append((index, ("direct", row["instruction"].strip())))

    generations = [""] * len(rows)
    for generation_id, text in inference_generate(
        ckpt,
        iter(prompts),
        max_tokens=args.max_context,
        max_generation=args.max_generation,
        batch_size=args.batch_size,
        temp=0.0,
    ):
        generations[generation_id] = text

    predictions_path = output_dir / f"{condition_path.stem}_predictions.jsonl"
    per_instance: list[dict[str, float]] = []
    with predictions_path.open("w", encoding="utf-8") as output:
        for index, (row, generation) in enumerate(zip(rows, generations)):
            predicted, valid = parse_prediction(generation)
            metadata = row["metadata"]
            gold = [normalize_path(path) for path in metadata["gold_files"]]
            available = {normalize_path(path) for path in metadata["available_paths"]}
            scores = score_one(predicted, gold, available, valid and index not in overflow_ids)
            per_instance.append(scores)
            output.write(json.dumps({
                "instance_id": metadata["instance_id"],
                "condition": metadata["condition_name"],
                "generation": generation,
                "prediction_files": predicted,
                "gold_files": gold,
                "prompt_overflow": index in overflow_ids,
                "scores": scores,
            }, ensure_ascii=False, sort_keys=True) + "\n")

    summary = aggregate(per_instance, args.bootstrap_samples, args.seed)
    summary.update({
        "condition": condition_path.stem,
        "checkpoint": str(args.checkpoint),
        "weights": str(args.weights) if args.weights is not None else None,
        "checkpoint_epoch": args.epoch,
        "max_context": args.max_context,
        "max_generation": args.max_generation,
        "batch_size": args.batch_size,
        "temperature": 0.0,
        "prompt_overflows": len(overflow_ids),
        "predictions": str(predictions_path),
    })
    summary_path = output_dir / f"{condition_path.stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--conditions-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-generation", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-instances", type=int)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["clean", "oracle", "noise25", "noise50", "ablation"],
    )
    args = parser.parse_args()
    if args.max_generation <= 0 or args.max_context > 4096:
        raise ValueError("invalid generation/context budget")
    args.output.mkdir(parents=True, exist_ok=True)

    from simple_inference_engine import inference_load_checkpoint

    ckpt = inference_load_checkpoint(
        str(args.checkpoint),
        args.epoch,
        ckpt_use_ema=False,
        ckpt_weights_path=str(args.weights) if args.weights is not None else None,
    )
    summaries = {}
    for condition in args.conditions:
        path = args.conditions_dir / f"{condition}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        summaries[condition] = evaluate_condition(args, ckpt, path, args.output)
    (args.output / "all_conditions.json").write_text(
        json.dumps(summaries, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
