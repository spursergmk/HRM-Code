"""Select a full-scope patch LR from frozen internal-dev generation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from downstream.common import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", action="append", nargs=2, metavar=("LR", "SUMMARY"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-valid-rate", type=float, default=0.02)
    parser.add_argument("--minimum-similarity-gain", type=float, default=0.02)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    candidates = []
    for raw_lr, raw_path in args.candidate:
        metrics = json.loads(Path(raw_path).read_text())
        lr = float(raw_lr)
        eligible = (
            float(metrics["valid_diff_rate"]) >= args.minimum_valid_rate
            or float(metrics["mean_patch_similarity"])
            >= float(baseline["mean_patch_similarity"]) + args.minimum_similarity_gain
        )
        candidates.append({
            "learning_rate": lr,
            "summary": raw_path,
            "eligible": eligible,
            "metrics": metrics,
        })
    eligible = [row for row in candidates if row["eligible"]]
    if eligible:
        selected = max(
            eligible,
            key=lambda row: (
                float(row["metrics"]["valid_diff_rate"]),
                float(row["metrics"]["mean_patch_similarity"]),
                float(row["metrics"]["exact_patch_rate"]),
                -float(row["learning_rate"]),
            ),
        )
        result = {
            "status": "pass",
            "selected_learning_rate": selected["learning_rate"],
            "rule": "valid diff, then similarity, then exact patch; lower LR breaks ties",
            "candidates": candidates,
        }
    else:
        result = {
            "status": "fail",
            "reason": "no pilot cleared minimum valid-diff or similarity-gain gate",
            "candidates": candidates,
        }
    write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not eligible:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

