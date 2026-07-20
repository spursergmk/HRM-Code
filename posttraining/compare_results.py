"""Compare frozen, low-only, full, and high-only localization summaries."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def read_predictions(directory: Path, condition: str) -> dict[str, dict]:
    path = directory / f"{condition}_predictions.jsonl"
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["instance_id"]] = row["scores"]
    return rows


def paired_interval(values: list[float], samples: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        estimates.append(sum(values[rng.randrange(len(values))] for _ in values) / len(values))
    estimates.sort()
    return [
        estimates[int(0.025 * (samples - 1))],
        estimates[int(0.975 * (samples - 1))],
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", nargs=2, metavar=("NAME", "DIR"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--retention", action="append", nargs=2, metavar=("NAME", "JSON"), default=[])
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    runs = {}
    run_directories = {}
    for name, directory in args.run:
        run_directories[name] = Path(directory)
        path = run_directories[name] / "all_conditions.json"
        runs[name] = json.loads(path.read_text())
    instance_counts = {
        condition: {name: payload[condition]["instances"] for name, payload in runs.items()}
        for condition in next(iter(runs.values()))
    }
    mismatched = {condition: counts for condition, counts in instance_counts.items() if len(set(counts.values())) != 1}
    if mismatched:
        raise SystemExit(f"condition instance counts differ: {mismatched}")

    retention = {
        name: json.loads(Path(path).read_text()) for name, path in args.retention
    }
    base_clean = runs["frozen"]["clean"] if "frozen" in runs else None
    deltas = {}
    paired_clean_deltas = {}
    within_run_condition_effects = {}
    if base_clean is not None:
        frozen_predictions = read_predictions(run_directories["frozen"], "clean")
        for name, payload in runs.items():
            deltas[name] = {
                metric: payload["clean"][metric] - base_clean[metric]
                for metric in ("recall_at_1", "recall_at_5", "f1", "valid_json")
            }
            predictions = read_predictions(run_directories[name], "clean")
            if set(predictions) != set(frozen_predictions):
                raise SystemExit(f"clean instance IDs differ for run {name}")
            differences = [
                predictions[instance_id]["recall_at_5"]
                - frozen_predictions[instance_id]["recall_at_5"]
                for instance_id in sorted(frozen_predictions)
            ]
            paired_clean_deltas[name] = {
                "recall_at_5_mean_difference": sum(differences) / len(differences),
                "bootstrap_95": paired_interval(
                    differences, args.bootstrap_samples, args.seed
                ),
                "instances": len(differences),
            }
            within_run_condition_effects[name] = {}
            for condition in ("oracle", "noise25", "noise50", "ablation"):
                condition_predictions = read_predictions(run_directories[name], condition)
                if not set(condition_predictions).issubset(predictions):
                    raise SystemExit(
                        f"{condition} contains IDs absent from clean for run {name}"
                    )
                condition_differences = [
                    condition_predictions[instance_id]["recall_at_5"]
                    - predictions[instance_id]["recall_at_5"]
                    for instance_id in sorted(condition_predictions)
                ]
                within_run_condition_effects[name][condition] = {
                    "paired_recall_at_5_difference": (
                        sum(condition_differences) / len(condition_differences)
                    ),
                    "bootstrap_95": paired_interval(
                        condition_differences, args.bootstrap_samples, args.seed
                    ),
                    "instances": len(condition_differences),
                }

    retention_guardrails = {}
    if "frozen" in retention:
        base_accuracy = retention["frozen"]["eval/accuracy"]
        base_loss = retention["frozen"]["eval/loss"]
        for name, metrics in retention.items():
            accuracy_delta = metrics["eval/accuracy"] - base_accuracy
            relative_loss_change = (metrics["eval/loss"] - base_loss) / base_loss
            retention_guardrails[name] = {
                "accuracy_delta": accuracy_delta,
                "relative_loss_change": relative_loss_change,
                "passes": accuracy_delta >= -0.02 and relative_loss_change <= 0.05,
            }

    result = {
        "status": "ok",
        "runs": runs,
        "deltas_from_frozen": deltas,
        "paired_clean_recall5_deltas": paired_clean_deltas,
        "within_run_paired_condition_effects": within_run_condition_effects,
        "retention": retention,
        "retention_guardrails": retention_guardrails,
        "instance_counts": instance_counts,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
