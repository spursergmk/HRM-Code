#!/usr/bin/env python3
"""D0 audit for the clean Parquet corpus and prepared HRM V1 datasets."""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


INDEX_NAMES = ("inst_start", "inst_len", "resp_start", "resp_len")


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalized_text_sha256(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.replace("\r\n", "\n").strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def licenses(value: object) -> list[str]:
    if value is None:
        return ["unknown"]
    if isinstance(value, (list, tuple)):
        return [str(item).strip().lower() for item in value] or ["unknown"]
    text = str(value).strip()
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(item).strip().lower() for item in parsed] or ["unknown"]
        except (SyntaxError, ValueError):
            pass
    return [text.lower() or "unknown"]


def audit_ready(path: Path) -> dict[str, Any]:
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    tokens_path = path / "tokens.npy"
    tokens = np.load(tokens_path, mmap_mode="r")
    arrays = {
        name: np.load(path / "epoch_0" / f"{name}.npy", mmap_mode="r")
        for name in INDEX_NAMES
    }
    sizes = {len(value) for value in arrays.values()}
    if len(sizes) != 1:
        raise ValueError(f"{path}: index array lengths differ")
    if len(arrays["inst_len"]) == 0:
        raise ValueError(f"{path}: no samples")
    if np.any(arrays["inst_len"] <= 0) or np.any(arrays["resp_len"] <= 1):
        raise ValueError(f"{path}: invalid instruction/response length")
    if np.any(arrays["resp_start"] != arrays["inst_start"] + arrays["inst_len"]):
        raise ValueError(f"{path}: instruction/response are not contiguous")
    ends = arrays["resp_start"] + arrays["resp_len"]
    if int(ends.max()) > len(tokens):
        raise ValueError(f"{path}: token index out of bounds")
    sample_lengths = arrays["inst_len"] + arrays["resp_len"]
    if int(sample_lengths.max()) >= int(metadata["max_seq_len"]):
        raise ValueError(f"{path}: sample reaches or exceeds context size")
    percentiles = np.percentile(sample_lengths, [50, 90, 95, 99]).tolist()
    files = [metadata_path, tokens_path]
    files.extend(path / "epoch_0" / f"{name}.npy" for name in INDEX_NAMES)
    return {
        "path": str(path),
        "tokens_array_length": int(len(tokens)),
        "metadata_total_length": int(metadata["total_length"]),
        "samples": int(len(sample_lengths)),
        "max_seq_len_stored": int(metadata["max_seq_len"]),
        "sample_length": {
            "p50": percentiles[0], "p90": percentiles[1],
            "p95": percentiles[2], "p99": percentiles[3],
            "max": int(sample_lengths.max()), "mean": float(sample_lengths.mean()),
        },
        "sha256": {str(file.relative_to(path)): sha256_file(file) for file in files},
    }


def share(counter: Counter[str]) -> tuple[str | None, float]:
    total = sum(counter.values())
    if not total:
        return None, 0.0
    key, value = counter.most_common(1)[0]
    return key, value / total


def audit_clean(paths: list[str], benchmark_hashes: set[str]) -> dict[str, Any]:
    split_rows: Counter[str] = Counter()
    split_repos: dict[str, set[str]] = {}
    language_bytes: Counter[str] = Counter()
    repo_bytes: Counter[str] = Counter()
    license_rows: Counter[str] = Counter()
    content_hashes: Counter[str] = Counter()
    contamination: Counter[str] = Counter()
    total_bytes = 0

    for file in paths:
        parquet = pq.ParquetFile(file)
        names = set(parquet.schema.names)
        required = {"content", "language", "repo_name", "license", "split"}
        missing = required - names
        if missing:
            raise ValueError(f"{file}: missing columns {sorted(missing)}")
        for batch in parquet.iter_batches(batch_size=512, columns=sorted(required)):
            for row in batch.to_pylist():
                content = row.get("content") or ""
                language = str(row.get("language") or "unknown")
                repo = str(row.get("repo_name") or "unknown")
                split = str(row.get("split") or "unknown")
                size = len(content.encode("utf-8"))
                split_rows[split] += 1
                split_repos.setdefault(split, set()).add(repo)
                for item in licenses(row.get("license")):
                    license_rows[item] += 1
                content_hash = normalized_text_sha256(content)
                content_hashes[content_hash] += 1
                if content_hash in benchmark_hashes:
                    contamination[content_hash] += 1
                if split == "train":
                    language_bytes[language] += size
                    repo_bytes[repo] += size
                    total_bytes += size

    overlaps: dict[str, int] = {}
    split_names = sorted(split_repos)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            overlaps[f"{left}__{right}"] = len(split_repos[left] & split_repos[right])
    top_language, top_language_share = share(language_bytes)
    top_repo, top_repo_share = share(repo_bytes)
    return {
        "parquet_files": len(paths),
        "rows_by_split": dict(split_rows),
        "repositories_by_split": {key: len(value) for key, value in split_repos.items()},
        "repository_overlap": overlaps,
        "licenses": dict(license_rows.most_common()),
        "train_normalized_bytes": total_bytes,
        "language_bytes": dict(language_bytes.most_common()),
        "top_language": top_language,
        "top_language_share": top_language_share,
        "top_repository": top_repo,
        "top_repository_share": top_repo_share,
        "duplicate_normalized_files": sum(count - 1 for count in content_hashes.values() if count > 1),
        "benchmark_exact_file_matches": sum(contamination.values()),
        "benchmark_match_hashes": dict(contamination),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-glob", required=True)
    parser.add_argument("--train-ready", required=True, type=Path)
    parser.add_argument("--validation-ready", required=True, type=Path)
    parser.add_argument("--benchmark-signatures", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-unknown-license", action="store_true")
    parser.add_argument("--max-language-share", type=float, default=0.60)
    parser.add_argument("--max-repository-share", type=float, default=0.05)
    args = parser.parse_args()

    parquet_paths = sorted(glob.glob(args.clean_glob))
    if not parquet_paths:
        raise SystemExit(f"no Parquet files match: {args.clean_glob}")
    signature_payload = json.loads(args.benchmark_signatures.read_text())
    benchmark_hashes = {item["sha256"] for item in signature_payload.get("signatures", [])}
    if not benchmark_hashes:
        raise SystemExit("benchmark signature file contains no signatures")

    failures: list[str] = []
    warnings: list[str] = []
    try:
        ready_train = audit_ready(args.train_ready)
        ready_validation = audit_ready(args.validation_ready)
        clean = audit_clean(parquet_paths, benchmark_hashes)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        raise SystemExit(f"audit failed while reading data: {error}") from error

    if ready_train["tokens_array_length"] != ready_train["metadata_total_length"]:
        failures.append("train tokens.npy length differs from metadata.total_length")
    if ready_validation["tokens_array_length"] != ready_validation["metadata_total_length"]:
        failures.append("validation tokens.npy length differs from metadata.total_length")
    if any(clean["repository_overlap"].values()):
        failures.append("repository identifiers overlap across clean-data splits")
    if clean["top_language_share"] > args.max_language_share:
        failures.append("largest train language exceeds configured byte-share threshold")
    if clean["top_repository_share"] > args.max_repository_share:
        failures.append("largest train repository exceeds configured byte-share threshold")
    if clean["duplicate_normalized_files"]:
        failures.append("normalized exact duplicate files remain in clean corpus")
    if clean["benchmark_exact_file_matches"]:
        failures.append("exact normalized benchmark file matches detected")
    unknown = clean["licenses"].get("unknown", 0)
    if unknown and args.allow_unknown_license:
        warnings.append("unknown licenses accepted only for this private research pilot")
    elif unknown:
        failures.append("unknown licenses present without private-pilot waiver")

    report = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "warnings": warnings,
        "thresholds": {
            "max_language_share": args.max_language_share,
            "max_repository_share": args.max_repository_share,
        },
        "benchmark_signature_count": len(benchmark_hashes),
        "clean": clean,
        "ready_train": ready_train,
        "ready_validation": ready_validation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

