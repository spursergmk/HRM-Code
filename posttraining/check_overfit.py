#!/usr/bin/env python3
"""Require the intentional 16-example overfit run to improve generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    before = json.loads(args.before.read_text())
    after = json.loads(args.after.read_text())
    metrics = ("recall_at_5", "f1", "exact_file_set", "valid_json")
    deltas = {metric: float(after[metric]) - float(before[metric]) for metric in metrics}
    improved = any(deltas[metric] > 0 for metric in metrics[:3])
    result = {
        "status": "pass" if improved else "fail",
        "rule": "Recall@5, F1, or exact-file-set rate must improve on the 16 training examples",
        "before": {metric: before[metric] for metric in metrics},
        "after": {metric: after[metric] for metric in metrics},
        "deltas": deltas,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not improved:
        raise SystemExit("intentional overfit did not improve generated localization")


if __name__ == "__main__":
    main()
