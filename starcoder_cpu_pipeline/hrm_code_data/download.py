from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from .common import ensure_dir, load_config, sha256_file


def run(config_path: str, limit: int | None = None) -> None:
    cfg = load_config(config_path)
    ds, paths = cfg["dataset"], cfg["paths"]
    raw_root = ensure_dir(paths["raw_root"])
    state_root = ensure_dir(paths["state_root"])
    manifest_path = state_root / "hf_file_manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"run inventory first: {manifest_path}")
    revision_file = state_root / "hf_revision.txt"
    revision = revision_file.read_text().strip() if revision_file.exists() else ds["revision"]
    result_path = state_root / "download_results.jsonl"
    completed = set()
    if result_path.exists():
        with result_path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("status") == "verified":
                    completed.add(row["path"])
    processed = 0
    with manifest_path.open(encoding="utf-8") as manifest, result_path.open("a", encoding="utf-8") as results:
        for line in manifest:
            row = json.loads(line)
            rel = row["path"]
            if rel in completed:
                continue
            local = Path(hf_hub_download(
                repo_id=ds["repo_id"], repo_type="dataset", revision=revision,
                filename=rel, local_dir=raw_root, token=os.environ.get("HF_TOKEN"),
            ))
            digest = sha256_file(local)
            results.write(json.dumps({
                "path": rel, "size": local.stat().st_size, "sha256": digest,
                "status": "verified",
            }) + "\n")
            results.flush()
            os.fsync(results.fileno())
            print(f"Downloaded {rel} sha256={digest[:12]}")
            processed += 1
            if limit is not None and processed >= limit:
                break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    run(args.config, args.limit)


if __name__ == "__main__":
    main()
