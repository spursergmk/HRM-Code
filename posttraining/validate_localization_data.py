#!/usr/bin/env python3
"""Deep validation gate for generated localization JSONL and its manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


CONDITIONS = ("clean", "oracle", "noise25", "noise50", "ablation")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_and_validate(path: Path, max_tokens: int, generation_reserve: int) -> tuple[list[dict], int]:
    rows = []
    packed_tokens = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            metadata = row["metadata"]
            if row.get("condition") != "direct":
                raise SystemExit(f"invalid training condition in {path}:{line_number}")
            if metadata["total_tokens"] > max_tokens:
                raise SystemExit(f"stored-token overflow in {path}:{line_number}")
            if metadata["runtime_prompt_tokens"] + generation_reserve > max_tokens:
                raise SystemExit(f"generation overflow in {path}:{line_number}")
            response = json.loads(row["response"])
            if response.get("files") != metadata["gold_files"]:
                raise SystemExit(f"response/gold mismatch in {path}:{line_number}")
            if not set(metadata["selected_files"]).issubset(metadata["available_paths"]):
                raise SystemExit(f"selected path absent from candidates in {path}:{line_number}")
            if metadata["sha256"] != hashlib.sha256(
                (row["instruction"] + "\n" + row["response"]).encode()
            ).hexdigest():
                raise SystemExit(f"row hash mismatch in {path}:{line_number}")
            rows.append(row)
            packed_tokens += int(metadata["total_tokens"])
    return rows, packed_tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--minimum-train-tokens", type=int, default=5_000_000)
    parser.add_argument("--minimum-dev", type=int, default=50)
    parser.add_argument("--minimum-control", type=int, default=10)
    args = parser.parse_args()
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "pass":
        raise SystemExit("manifest status is not pass")
    max_tokens = int(manifest["max_total_tokens"])
    generation_reserve = int(manifest["generation_reserve"])

    paths = {
        "train": args.data / "train.jsonl",
        "dev": args.data / "dev.jsonl",
        **{
            condition: args.data / "eval_conditions" / f"{condition}.jsonl"
            for condition in CONDITIONS
        },
    }
    for relative, expected in manifest["sha256"].items():
        path = args.data / relative
        if not path.is_file() or sha256(path) != expected:
            raise SystemExit(f"file hash mismatch: {path}")

    validated = {}
    token_counts = {}
    for name, path in paths.items():
        rows, tokens = read_and_validate(path, max_tokens, generation_reserve)
        validated[name] = rows
        token_counts[name] = tokens

    train_ids = {row["metadata"]["instance_id"] for row in validated["train"]}
    dev_ids = {row["metadata"]["instance_id"] for row in validated["dev"]}
    if len(train_ids) != len(validated["train"]) or len(dev_ids) != len(validated["dev"]):
        raise SystemExit("duplicate instance IDs found")
    if train_ids & dev_ids:
        raise SystemExit("train/dev instance overlap found")
    clean_ids = {row["metadata"]["instance_id"] for row in validated["clean"]}
    if clean_ids != dev_ids:
        raise SystemExit("clean condition IDs do not equal dev IDs")
    for condition in CONDITIONS[1:]:
        condition_ids = {
            row["metadata"]["instance_id"] for row in validated[condition]
        }
        if not condition_ids.issubset(clean_ids):
            raise SystemExit(f"{condition} contains IDs absent from clean")

    counts = {name: len(rows) for name, rows in validated.items()}
    if token_counts["train"] < args.minimum_train_tokens:
        raise SystemExit("train packed tokens are below the main-run budget")
    if counts["dev"] < args.minimum_dev:
        raise SystemExit("clean dev set is too small")
    if any(counts[name] < args.minimum_control for name in CONDITIONS):
        raise SystemExit("one or more control sets are too small")
    if manifest["accepted"].get("train") != counts["train"]:
        raise SystemExit("manifest train count mismatch")
    if manifest["accepted"].get("dev") != counts["dev"]:
        raise SystemExit("manifest dev count mismatch")
    for condition in CONDITIONS:
        if manifest["condition_accepted"].get(condition) != counts[condition]:
            raise SystemExit(f"manifest {condition} count mismatch")

    result = {
        "status": "pass",
        "counts": counts,
        "packed_tokens": token_counts,
        "train_dev_overlap": 0,
        "manifest_sha256": sha256(manifest_path),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
