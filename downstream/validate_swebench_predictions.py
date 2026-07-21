from __future__ import annotations

import argparse
import json
from pathlib import Path

from downstream.common import read_jsonl, validate_unified_diff, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--instance-ids", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    expected = [line.strip() for line in args.instance_ids.read_text().splitlines() if line.strip()]
    rows = read_jsonl(args.predictions)
    failures = []
    seen = set()
    valid = 0
    for row in rows:
        missing = {"instance_id", "model_name_or_path", "model_patch"} - set(row)
        if missing:
            failures.append(f"missing fields {sorted(missing)}")
            continue
        instance_id = row["instance_id"]
        if instance_id in seen:
            failures.append(f"duplicate instance_id: {instance_id}")
        seen.add(instance_id)
        is_valid, _, _ = validate_unified_diff(str(row["model_patch"]))
        valid += int(is_valid)
    if seen != set(expected):
        failures.append("prediction instance IDs do not exactly match frozen manifest")
    report = {
        "status": "pass" if not failures else "fail",
        "expected": len(expected), "predictions": len(rows),
        "valid_diffs": valid,
        "valid_diff_rate": valid / max(1, len(expected)),
        "failures": failures,
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
