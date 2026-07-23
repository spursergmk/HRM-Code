"""Collect oracle-span pilot metrics and enforce a modest feasibility gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from downstream.common import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", action="append", nargs=2, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    candidates = []
    for label, raw_path in args.candidate:
        metrics = json.loads(Path(raw_path).read_text())
        feasible = (
            float(metrics["exact_replacement_rate"]) > 0
            or (
                float(metrics["generation_limit_rate"]) < 0.10
                and float(metrics["mean_similarity"])
                >= float(baseline["mean_similarity"]) + 0.05
            )
        )
        candidates.append({"label": label, "metrics": metrics, "feasible": feasible})
    feasible = [row for row in candidates if row["feasible"]]
    result = {
        "status": "pass" if feasible else "fail",
        "task": "oracle-span pilot feasibility; not SWE-bench",
        "baseline": baseline,
        "candidates": candidates,
        "gate": "exact replacement > 0, or limit rate <10% and similarity gain >=0.05",
        "recommended": max(
            feasible,
            key=lambda row: (
                row["metrics"]["exact_replacement_rate"],
                row["metrics"]["mean_similarity"],
                -row["metrics"]["generation_limit_rate"],
            ),
        )["label"] if feasible else None,
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not feasible:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
