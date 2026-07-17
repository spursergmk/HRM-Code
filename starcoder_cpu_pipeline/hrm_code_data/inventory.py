from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

from .common import atomic_json, ensure_dir, load_config


def run(config_path: str) -> None:
    cfg = load_config(config_path)
    ds = cfg["dataset"]
    state_root = ensure_dir(cfg["paths"]["state_root"])
    api = HfApi()
    info = api.dataset_info(ds["repo_id"], revision=ds.get("revision", "main"), files_metadata=True)
    subsets = ds.get("download_subsets", ds.get("languages", []))
    prefixes = tuple(f"{x}/" for x in subsets)
    manifest_path = state_root / "hf_file_manifest.jsonl"
    count = total = 0
    with manifest_path.with_suffix(".jsonl.partial").open("w", encoding="utf-8") as out:
        for sibling in info.siblings or []:
            path = sibling.rfilename
            if not path.endswith(".parquet") or not path.startswith(prefixes):
                continue
            size = int(sibling.size or 0)
            out.write(json.dumps({
                "path": path,
                "size": size,
                "blob_id": sibling.blob_id,
                "revision": info.sha,
                "status": "pending",
            }, ensure_ascii=False) + "\n")
            count += 1
            total += size
    manifest_path.with_suffix(".jsonl.partial").replace(manifest_path)
    atomic_json(state_root / "inventory_summary.json", {
        "repo_id": ds["repo_id"], "requested_revision": ds.get("revision", "main"),
        "resolved_revision": info.sha, "files": count, "bytes": total,
    })
    (state_root / "hf_revision.txt").write_text(info.sha + "\n", encoding="utf-8")
    print(f"Inventory: {count:,} parquet files, {total / 2**30:.2f} GiB, revision={info.sha}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
