#!/usr/bin/env python3
"""Stream a StarCoderData language subset into bounded clean Parquet shards.

This program is designed for small disks: source rows are streamed from the
Hub, only selected rows enter the local dedup database, and output is rotated
into bounded shards that can be uploaded and removed independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset


DENY_PATH_PARTS = (
    "/node_modules/", "/vendor/", "/third_party/", "/site-packages/",
    "/__pycache__/", "/dist/", "/build/", "/target/", "/generated/",
)
DENY_BASENAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "composer.lock",
    "cargo.lock", "poetry.lock",
}
DENY_SUFFIXES = (".min.js", ".min.css", ".map", ".pyc", ".class")
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
)


SCHEMA = pa.schema([
    ("sample_id", pa.string()),
    ("content", pa.large_string()),
    ("language", pa.string()),
    ("repo_name", pa.string()),
    ("path", pa.string()),
    ("license", pa.string()),
    ("source_subset", pa.string()),
    ("source_revision", pa.string()),
    ("content_sha256", pa.string()),
    ("normalized_sha256", pa.string()),
    ("byte_length", pa.int64()),
    ("line_count", pa.int32()),
    ("estimated_tokens", pa.int64()),
    ("split", pa.string()),
])


def text_field(row: dict[str, Any], *names: str, default: str = "") -> str:
    for name in names:
        value = row.get(name)
        if value is not None:
            return str(value)
    return default


def normalize(content: str) -> str:
    content = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return content.rstrip() + "\n"


def reject_reason(content: str, path: str, min_bytes: int, max_bytes: int) -> str | None:
    raw = content.encode("utf-8", errors="ignore")
    size = len(raw)
    lower_path = "/" + path.lower().lstrip("/")
    basename = lower_path.rsplit("/", 1)[-1]
    if size < min_bytes:
        return "too_short"
    if size > max_bytes:
        return "too_large"
    if "\x00" in content:
        return "nul_byte"
    if any(part in lower_path for part in DENY_PATH_PARTS):
        return "denied_path"
    if basename in DENY_BASENAMES or lower_path.endswith(DENY_SUFFIXES):
        return "denied_file"
    lines = content.splitlines()
    if not lines:
        return "empty"
    if max(map(len, lines)) > 10_000:
        return "very_long_line"
    if len(lines) > 20 and sum(map(len, lines)) / len(lines) > 500:
        return "high_average_line_length"
    if any(pattern.search(content) for pattern in SECRET_PATTERNS):
        return "secret"
    return None


def stable_split(repo_name: str) -> str:
    value = int.from_bytes(hashlib.sha256(repo_name.encode()).digest()[:8], "big") % 10_000
    if value < 20:
        return "validation"
    if value < 40:
        return "test"
    return "train"


class ShardWriter:
    def __init__(self, output: Path, language: str, target_bytes: int):
        self.output = output / f"language={language}"
        self.output.mkdir(parents=True, exist_ok=True)
        self.target_bytes = target_bytes
        self.rows: list[dict[str, Any]] = []
        self.raw_bytes = 0
        existing = sorted(self.output.glob("part-*.parquet"))
        self.index = int(existing[-1].stem.split("-")[-1]) + 1 if existing else 0
        self.manifest_path = output / "manifest.jsonl"

    def add(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        self.raw_bytes += row["byte_length"]
        if self.raw_bytes >= self.target_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        final = self.output / f"part-{self.index:06d}.parquet"
        partial = final.with_suffix(".parquet.partial")
        table = pa.Table.from_pylist(self.rows, schema=SCHEMA)
        pq.write_table(table, partial, compression="zstd", compression_level=6,
                       row_group_size=4096, use_dictionary=True)
        os.replace(partial, final)
        digest = hashlib.sha256(final.read_bytes()).hexdigest()
        record = {
            "path": str(final.relative_to(self.output.parent)),
            "sha256": digest,
            "bytes": final.stat().st_size,
            "rows": len(self.rows),
            "estimated_tokens": sum(r["estimated_tokens"] for r in self.rows),
        }
        with self.manifest_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps({"flushed": record}, ensure_ascii=False), flush=True)
        self.index += 1
        self.rows.clear()
        self.raw_bytes = 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--state-db", required=True, type=Path)
    parser.add_argument("--target-tokens", required=True, type=int,
                        help="Approximate accepted-token quota for this language.")
    parser.add_argument("--shard-mb", type=int, default=512)
    parser.add_argument("--shuffle-buffer", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--min-bytes", type=int, default=100)
    parser.add_argument("--max-bytes", type=int, default=1_000_000)
    parser.add_argument("--max-seen", type=int, default=0,
                        help="Stop after this many source rows; 0 means no source-row limit.")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    args.state_db.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.state_db)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("CREATE TABLE IF NOT EXISTS seen (hash TEXT PRIMARY KEY)")
    db.commit()

    dataset = load_dataset(
        "bigcode/starcoderdata", data_dir=args.language, split="train",
        streaming=True, revision=args.revision,
    ).shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    writer = ShardWriter(args.output, args.language, args.shard_mb * 1024 * 1024)
    stats: dict[str, int] = {"seen": 0, "accepted": 0, "duplicates": 0, "tokens": 0}
    rejects: dict[str, int] = {}
    started = time.time()

    try:
        for row in dataset:
            stats["seen"] += 1
            if args.max_seen and stats["seen"] > args.max_seen:
                break
            content = text_field(row, "content")
            path = text_field(row, "path", "max_stars_repo_path", "file_path")
            reason = reject_reason(content, path, args.min_bytes, args.max_bytes)
            if reason:
                rejects[reason] = rejects.get(reason, 0) + 1
                continue
            normalized = normalize(content)
            normalized_hash = hashlib.sha256(normalized.encode()).hexdigest()
            inserted = db.execute("INSERT OR IGNORE INTO seen(hash) VALUES (?)", (normalized_hash,))
            if inserted.rowcount == 0:
                stats["duplicates"] += 1
                continue
            repo = text_field(row, "repo_name", "max_stars_repo_name", "repository_name", default="unknown")
            license_name = text_field(row, "license", "licenses", default="unknown")
            raw_hash = hashlib.sha256(content.encode()).hexdigest()
            sample_id = hashlib.sha256(
                f"{args.language}\0{repo}\0{path}\0{raw_hash}".encode()
            ).hexdigest()
            byte_length = len(normalized.encode())
            estimated_tokens = max(1, (byte_length + 3) // 4)
            clean = {
                "sample_id": sample_id,
                "content": normalized,
                "language": args.language,
                "repo_name": repo,
                "path": path,
                "license": license_name,
                "source_subset": args.language,
                "source_revision": args.revision,
                "content_sha256": raw_hash,
                "normalized_sha256": normalized_hash,
                "byte_length": byte_length,
                "line_count": normalized.count("\n"),
                "estimated_tokens": estimated_tokens,
                "split": stable_split(repo),
            }
            writer.add(clean)
            stats["accepted"] += 1
            stats["tokens"] += estimated_tokens
            if stats["accepted"] % 10_000 == 0:
                db.commit()
                print(json.dumps({"progress": stats, "rejects": rejects}), flush=True)
            if stats["tokens"] >= args.target_tokens:
                break
    finally:
        writer.flush()
        db.commit()
        db.close()

    report = {
        "language": args.language,
        "revision": args.revision,
        "target_tokens": args.target_tokens,
        "stats": stats,
        "rejects": rejects,
        "elapsed_seconds": round(time.time() - started, 2),
        "note": "Token counts are byte_length/4 estimates; exact counts require the HRM tokenizer.",
    }
    report_path = args.output / f"report-{args.language}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
