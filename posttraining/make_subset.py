#!/usr/bin/env python3
"""Create a deterministic tiny overfit set and matching generation condition."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    conditions = args.output / "eval_conditions"
    conditions.mkdir()

    rows = []
    with args.input.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) == args.count:
                break
    if len(rows) != args.count:
        raise SystemExit(f"requested {args.count} rows, found {len(rows)}")

    train = args.output / "train.jsonl"
    clean = conditions / "clean.jsonl"
    rendered = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    train.write_text(rendered, encoding="utf-8")
    clean.write_text(rendered, encoding="utf-8")
    manifest = {
        "status": "pass",
        "count": len(rows),
        "source": str(args.input),
        "sha256": {"train.jsonl": digest(train), "eval_conditions/clean.jsonl": digest(clean)},
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
