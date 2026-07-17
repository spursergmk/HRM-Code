from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import atomic_json, load_config, sha256_file


def run(config_path: str, name: str | None = None, hashes: bool = False) -> None:
    cfg = load_config(config_path)
    name = name or cfg["tokenization"]["dataset_name"]
    root = Path(cfg["paths"]["tokenized_root"]) / name
    metadata = json.loads((root / "metadata.json").read_text())
    tokens = np.load(root / "tokens.npy", mmap_mode="r")
    errors: list[str] = []
    if len(tokens) != metadata["total_length"]:
        errors.append("tokens.npy length != metadata.total_length")
    epochs = int(cfg["tokenization"]["epochs"])
    sample_count = None
    for epoch in range(epochs):
        ep = root / f"epoch_{epoch}"
        arrays = {k: np.load(ep / f"{k}.npy", mmap_mode="r") for k in ("inst_start", "inst_len", "resp_start", "resp_len")}
        lengths = {len(v) for v in arrays.values()}
        if len(lengths) != 1:
            errors.append(f"epoch {epoch}: index array lengths differ")
            continue
        sample_count = next(iter(lengths))
        if np.any(arrays["inst_len"] <= 0) or np.any(arrays["resp_len"] <= 0):
            errors.append(f"epoch {epoch}: non-positive sample length")
        if np.any(arrays["inst_start"] + arrays["inst_len"] > len(tokens)):
            errors.append(f"epoch {epoch}: instruction out of bounds")
        if np.any(arrays["resp_start"] + arrays["resp_len"] > len(tokens)):
            errors.append(f"epoch {epoch}: response out of bounds")
    manifest = []
    if hashes:
        for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.name.endswith(".partial")):
            manifest.append({"path": str(path.relative_to(root)), "size": path.stat().st_size, "sha256": sha256_file(path)})
        atomic_json(root / "manifest.json", manifest)
        with (root / "manifest.sha256").open("w", encoding="utf-8") as f:
            for row in manifest:
                f.write(f"{row['sha256']}  {row['path']}\n")
    report = {"ok": not errors, "errors": errors, "tokens": len(tokens), "samples": sample_count, "hashed_files": len(manifest)}
    atomic_json(root / "verification_report.json", report)
    if errors:
        raise SystemExit("verification failed: " + "; ".join(errors))
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name")
    ap.add_argument("--hashes", action="store_true")
    args = ap.parse_args()
    run(args.config, args.name, args.hashes)


if __name__ == "__main__":
    main()
