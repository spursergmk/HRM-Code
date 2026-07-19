#!/usr/bin/env python3
"""Create a small base/milestone/final aggregate-metric comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--final", required=True, type=Path)
    parser.add_argument("--milestone", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    paths = [("base", args.base), *[(path.stem, path) for path in args.milestone], ("final", args.final)]
    runs = {name: json.loads(path.read_text()) for name, path in paths}
    counts = {value.get("evaluated_batches") for value in runs.values()}
    if len(counts) != 1:
        raise SystemExit(f"invalid comparison: evaluated batch counts differ: {sorted(counts)}")
    metrics = {
        name: {key: value for key, value in payload.items() if key.startswith("eval/")}
        for name, payload in runs.items()
    }
    result = {
        "status": "ok",
        "evaluated_batches": next(iter(counts)),
        "metrics": metrics,
    }
    common = set(metrics["base"]) & set(metrics["final"])
    result["final_minus_base"] = {
        key: metrics["final"][key] - metrics["base"][key] for key in sorted(common)
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

