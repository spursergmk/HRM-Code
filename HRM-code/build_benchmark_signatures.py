#!/usr/bin/env python3
"""Download HumanEval/MBPP and persist only normalized text fingerprints."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\r\n", "\n").strip())


def digest(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def add(signatures: list[dict[str, str]], benchmark: str, kind: str, value: object) -> None:
    values = value if isinstance(value, list) else [value]
    for item in values:
        if isinstance(item, str) and normalize(item):
            signatures.append({
                "benchmark": benchmark,
                "kind": kind,
                "sha256": digest(item),
            })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    from datasets import load_dataset

    signatures: list[dict[str, str]] = []
    humaneval = load_dataset("openai/openai_humaneval", split="test")
    for row in humaneval:
        add(signatures, "HumanEval", "prompt", row.get("prompt"))
        add(signatures, "HumanEval", "solution", row.get("canonical_solution"))
        if isinstance(row.get("prompt"), str) and isinstance(row.get("canonical_solution"), str):
            add(signatures, "HumanEval", "prompt_plus_solution", row["prompt"] + row["canonical_solution"])
        add(signatures, "HumanEval", "tests", row.get("test"))

    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    for row in mbpp:
        add(signatures, "MBPP", "prompt", row.get("text"))
        add(signatures, "MBPP", "solution", row.get("code"))
        add(signatures, "MBPP", "tests", row.get("test_list"))

    unique = {(item["benchmark"], item["kind"], item["sha256"]): item for item in signatures}
    payload = {
        "format": "normalized-whitespace-sha256-v1",
        "datasets": {
            "HumanEval": "openai/openai_humaneval:test",
            "MBPP": "google-research-datasets/mbpp:test",
        },
        "signature_count": len(unique),
        "signatures": sorted(unique.values(), key=lambda x: (x["benchmark"], x["kind"], x["sha256"])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "ok", "output": str(args.output), "signatures": len(unique)}, indent=2))


if __name__ == "__main__":
    main()
