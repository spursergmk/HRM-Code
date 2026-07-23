"""Validate and summarize one pinned HumanEval execution result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from downstream.common import read_jsonl, sha256_file, write_json


def summarize(result_dir: Path) -> dict:
    manifest_path = result_dir / "manifest.json"
    samples_path = result_dir / "samples.jsonl"
    results_path = result_dir / "samples.jsonl_results.jsonl"
    image_path = result_dir / "evaluator_image_id.txt"
    for path in (manifest_path, samples_path, results_path, image_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text())
    samples = read_jsonl(samples_path)
    results = read_jsonl(results_path)
    expected = int(manifest["tasks"])
    if expected != 164 or len(samples) != expected or len(results) != expected:
        raise ValueError(
            f"expected 164 manifest/samples/results rows, got "
            f"{expected}/{len(samples)}/{len(results)}"
        )
    sample_ids = [row["task_id"] for row in samples]
    result_ids = [row["task_id"] for row in results]
    if len(set(sample_ids)) != expected or sample_ids != result_ids:
        raise ValueError("HumanEval task IDs are duplicated or reordered")
    passed = sum(bool(row.get("passed")) for row in results)
    return {
        "status": "pass",
        "model": manifest["model"],
        "tasks": expected,
        "passed": passed,
        "failed": expected - passed,
        "pass@1": passed / expected,
        "temperature": manifest["temperature"],
        "samples_per_task": manifest["samples_per_task"],
        "dataset_revision": manifest["resolved_revision"],
        "evaluator_image_id": image_path.read_text().strip(),
        "sha256": {
            "samples.jsonl": sha256_file(samples_path),
            "samples.jsonl_results.jsonl": sha256_file(results_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", required=True, type=Path)
    args = parser.parse_args()
    summary = summarize(args.result_dir)
    write_json(args.result_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
