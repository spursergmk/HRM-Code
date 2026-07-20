#!/usr/bin/env python3
"""Select one LR using only the predeclared clean development metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", required=True, choices=["low", "all", "high"])
    parser.add_argument("--candidate", action="append", nargs=2, metavar=("LR", "SUMMARY"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    candidates = []
    for learning_rate, path in args.candidate:
        metrics = json.loads(Path(path).read_text())
        score = (
            float(metrics["recall_at_5"]),
            float(metrics["f1"]),
            float(metrics["valid_json"]),
            -float(learning_rate),
        )
        candidates.append({
            "learning_rate": float(learning_rate),
            "summary": str(path),
            "selection_tuple": list(score),
            "metrics": metrics,
        })
    if max(item["metrics"]["recall_at_5"] for item in candidates) <= 0:
        raise SystemExit(
            "all pilot candidates have zero clean Recall@5; debug generation before LR selection"
        )
    winner = max(candidates, key=lambda item: tuple(item["selection_tuple"]))
    result = {
        "status": "ok",
        "scope": args.scope,
        "rule": "maximize clean Recall@5, then F1, then valid JSON; lower LR breaks a complete tie",
        "selected_lr": winner["learning_rate"],
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
