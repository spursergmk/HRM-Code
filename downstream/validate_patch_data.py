"""Fail-closed validation for a frozen patch-SFT JSONL build."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from downstream.common import extract_unified_diff, read_jsonl, validate_unified_diff, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-train", type=int, default=1000)
    parser.add_argument("--minimum-dev", type=int, default=100)
    args = parser.parse_args()

    manifest = json.loads((args.data / "manifest.json").read_text())
    failures: list[str] = []
    split_rows: dict[str, list[dict]] = {}
    strict_failures: Counter[str] = Counter()
    ids: dict[str, set[str]] = {}
    for split, minimum in (("train", args.minimum_train), ("dev", args.minimum_dev)):
        split_path = args.data / f"{split}.jsonl"
        rows = read_jsonl(split_path)
        split_rows[split] = rows
        ids[split] = {row["metadata"]["instance_id"] for row in rows}
        if len(rows) < minimum:
            failures.append(f"{split} has {len(rows)} rows; require {minimum}")
        if len(ids[split]) != len(rows):
            failures.append(f"duplicate instance IDs in {split}")
        for row in rows:
            patch = extract_unified_diff(row["response"])
            valid, reasons, _ = validate_unified_diff(patch)
            if not valid:
                strict_failures.update(reasons)
            if not row["response"].startswith("diff --git "):
                strict_failures["non_diff_start"] += 1
            if int(row["metadata"]["total_tokens"]) > 4096:
                failures.append(f"token overflow: {row['metadata']['instance_id']}")
        actual_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
        expected_hash = manifest.get("sha256", {}).get(f"{split}.jsonl")
        if actual_hash != expected_hash:
            failures.append(
                f"{split} sha256 mismatch: manifest={expected_hash} actual={actual_hash}"
            )
    overlap = ids["train"] & ids["dev"]
    if overlap:
        failures.append(f"train/dev overlap: {len(overlap)}")
    if strict_failures:
        failures.append(f"strict patch failures: {dict(strict_failures)}")
    if manifest.get("test_split_used") is not False:
        failures.append("test_split_used is not false")
    if manifest.get("test_patch_used") is not False:
        failures.append("test_patch_used is not false")

    report = {
        "status": "pass" if not failures else "fail",
        "counts": {key: len(value) for key, value in split_rows.items()},
        "train_dev_overlap": len(overlap),
        "strict_failures": dict(strict_failures),
        "source_manifest_sha256": hashlib.sha256(
            (args.data / "manifest.json").read_bytes()
        ).hexdigest(),
        "failures": failures,
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
