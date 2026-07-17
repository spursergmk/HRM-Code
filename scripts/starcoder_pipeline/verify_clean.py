#!/usr/bin/env python3
"""Verify clean StarCoder Parquet shards and their manifest."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    manifest = args.dataset / "manifest.jsonl"
    if not manifest.exists():
        raise SystemExit(f"missing manifest: {manifest}")
    total_rows = total_tokens = total_bytes = 0
    for line_number, line in enumerate(manifest.read_text().splitlines(), 1):
        item = json.loads(line)
        path = args.dataset / item["path"]
        if not path.exists():
            raise SystemExit(f"missing shard at manifest line {line_number}: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise SystemExit(f"checksum mismatch: {path}")
        metadata = pq.ParquetFile(path).metadata
        if metadata.num_rows != item["rows"]:
            raise SystemExit(f"row-count mismatch: {path}")
        total_rows += item["rows"]
        total_tokens += item["estimated_tokens"]
        total_bytes += path.stat().st_size
    print(json.dumps({
        "status": "ok", "shards": line_number, "rows": total_rows,
        "estimated_tokens": total_tokens, "bytes": total_bytes,
    }, indent=2))


if __name__ == "__main__":
    main()
