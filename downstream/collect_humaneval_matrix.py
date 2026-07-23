"""Collect immutable HumanEval summaries into one comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from downstream.common import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--labels", required=True, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    missing = []
    for label in args.labels:
        path = args.root / label / "summary.json"
        if not path.is_file():
            missing.append(label)
            continue
        rows.append(json.loads(path.read_text()))
    result = {
        "status": "pass" if not missing else "incomplete",
        "models": rows,
        "missing": missing,
        "claim": "deterministic HumanEval pass@1; one completion per task",
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
