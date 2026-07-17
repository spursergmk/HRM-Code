from __future__ import annotations

import argparse
import base64
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .common import atomic_json, content_sha256, ensure_dir, load_config, stable_u64


CONTENT_FIELDS = ("content", "text", "code")
REPO_FIELDS = ("repo_name", "repository_name", "repo", "max_stars_repo_name")
PATH_FIELDS = ("path", "file_path", "filename")
LICENSE_FIELDS = ("license", "licenses", "max_stars_repo_licenses")
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{30,}"),
    re.compile(r"(?i)(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"][A-Za-z0-9_\-/+=]{16,}"),
)


def first(row: dict[str, Any], fields: tuple[str, ...], default: Any = "") -> Any:
    for field in fields:
        value = row.get(field)
        if value is not None and value != "":
            return value
    return default


def normalize_content(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "strict")
    if not isinstance(value, str):
        raise ValueError("content is not text")
    return value.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n").rstrip() + "\n"


def rejection_reason(content: str, path: str, cfg: dict[str, Any]) -> str | None:
    size = len(content.encode("utf-8"))
    if size < cfg["min_bytes"]:
        return "too_short"
    if size > cfg["max_bytes"]:
        return "too_large"
    lowered = "/" + path.lower().lstrip("/")
    if any(fragment.lower() in lowered for fragment in cfg["rejected_path_fragments"]):
        return "rejected_path"
    if any(lowered.endswith(suffix.lower()) for suffix in cfg["rejected_suffixes"]):
        return "rejected_suffix"
    lines = content.splitlines() or [""]
    lengths = [len(line) for line in lines]
    if max(lengths) > cfg["max_line_chars"]:
        return "line_too_long"
    if sum(lengths) / len(lengths) > cfg["max_mean_line_chars"]:
        return "mean_line_too_long"
    base64_lines = 0
    for line in lines:
        stripped = line.strip()
        if len(stripped) >= 160:
            try:
                base64.b64decode(stripped, validate=True)
                base64_lines += 1
            except Exception:
                pass
    if base64_lines / len(lines) > cfg["max_base64_line_ratio"]:
        return "base64_blob"
    if cfg.get("scan_secrets", True) and any(pattern.search(content) for pattern in SECRET_PATTERNS):
        return "suspected_secret"
    return None


def canonical_license(value: Any) -> str:
    if isinstance(value, list):
        return ",".join(sorted(str(x) for x in value))
    return str(value or "").strip()


def open_dedup(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("CREATE TABLE IF NOT EXISTS seen (hash TEXT PRIMARY KEY, source TEXT NOT NULL) WITHOUT ROWID")
    return db


def run(config_path: str, limit_files: int | None = None) -> None:
    cfg = load_config(config_path)
    paths, ccfg = cfg["paths"], cfg["cleaning"]
    raw_root, clean_root = Path(paths["raw_root"]), ensure_dir(paths["clean_root"])
    state_root = ensure_dir(paths["state_root"])
    db = open_dedup(state_root / "exact_dedup.sqlite3")
    stats_path = state_root / "clean_stats.json"
    stats: Counter[str] = Counter()
    if stats_path.exists():
        stats.update(json.loads(stats_path.read_text(encoding="utf-8")))
    done_file = state_root / "cleaned_files.txt"
    done = set(done_file.read_text().splitlines()) if done_file.exists() else set()
    training_subsets = cfg["dataset"].get("training_subsets", cfg["dataset"].get("languages", []))
    files = [p for lang in training_subsets for p in sorted((raw_root / lang).glob("*.parquet"))]
    processed_files = 0
    for source in files:
        rel = str(source.relative_to(raw_root))
        if rel in done:
            continue
        language = source.parent.name
        out_dir = ensure_dir(clean_root / "train" / f"language={language}")
        output = out_dir / f"{source.stem}.clean.parquet"
        partial = output.with_suffix(".parquet.partial")
        partial.unlink(missing_ok=True)
        # Safely replay a shard if the previous process died before marking it done.
        db.execute("DELETE FROM seen WHERE source = ?", (rel,))
        db.commit()
        writer: pq.ParquetWriter | None = None
        parquet = pq.ParquetFile(source)
        try:
            db.execute("BEGIN")
            for batch in parquet.iter_batches(batch_size=2048):
                accepted: list[dict[str, Any]] = []
                for row in batch.to_pylist():
                    stats["seen"] += 1
                    try:
                        content = normalize_content(first(row, CONTENT_FIELDS))
                    except (UnicodeError, ValueError):
                        stats["reject_decode"] += 1
                        continue
                    repo = str(first(row, REPO_FIELDS, "unknown"))
                    path = str(first(row, PATH_FIELDS, "unknown"))
                    license_name = canonical_license(first(row, LICENSE_FIELDS, ""))
                    if ccfg.get("reject_unknown_license", True) and not license_name:
                        stats["reject_unknown_license"] += 1
                        continue
                    reason = rejection_reason(content, path, ccfg)
                    if reason:
                        stats[f"reject_{reason}"] += 1
                        continue
                    digest = content_sha256(content)
                    inserted = db.execute(
                        "INSERT OR IGNORE INTO seen(hash, source) VALUES (?, ?)", (digest, rel)
                    ).rowcount
                    if not inserted:
                        stats["reject_exact_duplicate"] += 1
                        continue
                    split_key = stable_u64(repo) % 10000
                    split = "validation" if split_key < ccfg["validation_permyriad"] else "test" if split_key < ccfg["validation_permyriad"] + ccfg["test_permyriad"] else "train"
                    if split != "train":
                        stats[f"heldout_{split}"] += 1
                        continue
                    accepted.append({
                        "sample_id": content_sha256(f"{language}\0{repo}\0{path}\0{digest}"),
                        "content": content, "language": language, "repo_name": repo,
                        "path": path, "license": license_name, "content_sha256": digest,
                        "byte_length": len(content.encode("utf-8")), "line_count": content.count("\n"),
                    })
                    stats["accepted"] += 1
                if accepted:
                    table = pa.Table.from_pylist(accepted)
                    if writer is None:
                        writer = pq.ParquetWriter(partial, table.schema, compression="zstd")
                    writer.write_table(table)
            if writer is not None:
                writer.close()
                writer = None
            db.commit()
        except Exception:
            if writer is not None:
                writer.close()
            db.rollback()
            partial.unlink(missing_ok=True)
            raise
        if partial.exists():
            partial.replace(output)
        else:
            # Mark an empty input as completed without creating an invalid parquet.
            output.with_suffix(".empty").touch()
        with done_file.open("a", encoding="utf-8") as f:
            f.write(rel + "\n")
        atomic_json(stats_path, dict(stats))
        print(f"Cleaned {rel}: accepted_total={stats['accepted']:,}")
        processed_files += 1
        if limit_files is not None and processed_files >= limit_files:
            break
    db.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit-files", type=int)
    args = ap.parse_args()
    run(args.config, args.limit_files)


if __name__ == "__main__":
    main()
