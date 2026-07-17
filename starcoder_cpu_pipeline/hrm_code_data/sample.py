from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from .common import atomic_json, ensure_dir, load_config, stable_u64


def task_for(row: dict, key: int, weights: dict[str, float]) -> tuple[str, str, str]:
    language, path, content = row["language"], row["path"], row["content"]
    x = (key % 1_000_000) / 1_000_000
    file_limit = weights.get("file", 0.5)
    prefix_limit = file_limit + weights.get("prefix", 0.3)
    header = f"Language: {language}\nPath: {path}\n"
    if x < file_limit:
        return header + "Complete the source file.\n", content, "file"
    lines = content.splitlines(keepends=True)
    if x < prefix_limit and len(lines) >= 4:
        cut = max(1, min(len(lines) - 1, int(len(lines) * (0.3 + ((key >> 20) % 4000) / 10000))))
        return header + "Complete this code prefix:\n" + "".join(lines[:cut]), "".join(lines[cut:]), "prefix"
    # Signature-like fallback: use the first non-empty line as context and predict the rest.
    first = next((i for i, line in enumerate(lines) if line.strip()), 0)
    cut = min(len(lines) - 1, first + 1) if len(lines) > 1 else 0
    return header + "Implement the following code declaration or opening:\n" + "".join(lines[:cut]), "".join(lines[cut:]), "signature"


def run(config_path: str, name: str | None = None) -> None:
    cfg = load_config(config_path)
    scfg, paths = cfg["sampling"], cfg["paths"]
    target = int(scfg["target_tokens"])
    chars_per_token = float(scfg["chars_per_token"])
    weights = dict(scfg["language_weights"])
    languages = cfg["dataset"].get("training_subsets", cfg["dataset"].get("languages", []))
    clean_root = Path(paths["clean_root"]) / "train"
    totals: dict[str, int] = defaultdict(int)
    files: dict[str, list[Path]] = {}
    for language in languages:
        files[language] = sorted((clean_root / f"language={language}").glob("*.parquet"))
        for path in files[language]:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(columns=["byte_length"]):
                totals[language] += sum(batch.column(0).to_pylist())
    name = name or cfg["tokenization"]["dataset_name"]
    out_root = ensure_dir(Path(paths["sampled_root"]) / name)
    if any(out_root.glob("samples-*.jsonl")) or any(out_root.glob("samples-*.partial")):
        raise FileExistsError(
            f"sample output is immutable and already exists: {out_root}; choose a new --name"
        )
    selected_weight_sum = sum(weights.get(lang, weights.get("other", 0.0)) for lang in languages)
    if selected_weight_sum <= 0:
        raise ValueError("selected languages have zero total sampling weight")
    targets = {
        lang: int(target * weights.get(lang, weights.get("other", 0.0)) / selected_weight_sum)
        for lang in languages
    }
    fractions = {
        lang: min(1.0, (targets[lang] * chars_per_token) / max(1, totals[lang]))
        for lang in languages
    }
    shard_limit = int(scfg["output_shard_bytes"])
    shard_id = shard_bytes = 0
    out = None
    out_path: Path | None = None
    realized: dict[str, int] = defaultdict(int)
    task_counts: dict[str, int] = defaultdict(int)
    completed = False
    try:
        for language in languages:
            threshold = int(fractions[language] * (2**64 - 1))
            for path in files[language]:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
                    for row in batch.to_pylist():
                        key = stable_u64(scfg["seed"], row["sample_id"])
                        if key > threshold or realized[language] >= targets[language]:
                            continue
                        instruction, response, task = task_for(row, key, scfg["task_weights"])
                        if not response.strip():
                            continue
                        record = json.dumps({
                            "sample_id": row["sample_id"], "instruction": instruction,
                            "response": response, "condition": "direct", "language": language,
                            "task": task, "license": row["license"], "repo_name": row["repo_name"],
                            "path": row["path"],
                        }, ensure_ascii=False) + "\n"
                        encoded = record.encode("utf-8")
                        if out is None or shard_bytes + len(encoded) > shard_limit:
                            if out is not None:
                                out.close()
                                assert out_path is not None
                                out_path.replace(out_path.with_suffix(".jsonl"))
                            out_path = out_root / f"samples-{shard_id:05d}.partial"
                            out = out_path.open("wb")
                            shard_id += 1
                            shard_bytes = 0
                        out.write(encoded)
                        shard_bytes += len(encoded)
                        realized[language] += max(1, int(len(row["content"]) / chars_per_token))
                        task_counts[task] += 1
        completed = True
    finally:
        if out is not None:
            out.close()
            if completed:
                assert out_path is not None
                out_path.replace(out_path.with_suffix(".jsonl"))
    atomic_json(out_root / "sampling_report.json", {
        "target_tokens": target, "estimated_tokens_by_language": dict(realized),
        "source_bytes_by_language": dict(totals), "selection_fraction": fractions,
        "task_counts": dict(task_counts), "seed": scfg["seed"], "shards": shard_id,
    })
    print(f"Sampled ~{sum(realized.values()):,} tokens into {shard_id} JSONL shards: {out_root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name")
    args = ap.parse_args()
    run(args.config, args.name)


if __name__ == "__main__":
    main()
