from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from downstream.common import (
    make_patch_prompt,
    select_stratified,
    sha256_file,
    token_len,
    write_json,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--retrieval-dataset", default="princeton-nlp/SWE-bench_bm25_13K")
    parser.add_argument("--retrieval-revision", required=True)
    parser.add_argument("--lite-dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--lite-revision", default="main")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-count", type=int, default=20)
    parser.add_argument("--final-count", type=int, default=50)
    parser.add_argument("--max-issue-tokens", type=int, default=512)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--generation-reserve", type=int, default=1024)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.max_context > 4096 or args.generation_reserve >= args.max_context:
        raise ValueError("invalid 4K generation contract")

    from datasets import load_dataset
    from huggingface_hub import HfApi
    from tokenizers import Tokenizer

    lite_revision = HfApi().dataset_info(
        args.lite_dataset, revision=args.lite_revision
    ).sha
    lite_rows = load_dataset(
        args.lite_dataset, split="test", revision=lite_revision
    )
    lite_ids = {str(row["instance_id"]) for row in lite_rows}
    retrieval_rows = load_dataset(
        args.retrieval_dataset, split="test",
        revision=args.retrieval_revision, streaming=True,
    )
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    max_instruction_tokens = args.max_context - args.generation_reserve - 3
    eligible = []
    rejects: Counter[str] = Counter()
    for source in retrieval_rows:
        source = dict(source)
        instance_id = str(source.get("instance_id", ""))
        if instance_id not in lite_ids:
            continue
        try:
            instruction, selected, available = make_patch_prompt(
                tokenizer, source, max_issue_tokens=args.max_issue_tokens,
                max_instruction_tokens=max_instruction_tokens,
            )
        except ValueError as error:
            rejects[str(error)] += 1
            continue
        eligible.append({
            "instance_id": instance_id,
            "repo": str(source.get("repo", "")),
            "base_commit": str(source.get("base_commit", "")),
            "instruction": instruction,
            "metadata": {
                "instruction_tokens": token_len(tokenizer, instruction),
                "selected_files": [chunk.path for chunk in selected],
                "available_files": len(available),
                "truncated_files": [chunk.path for chunk in selected if chunk.truncated],
            },
        })
    dev = select_stratified(
        eligible, count=args.dev_count, per_repo_cap=3, seed=args.seed
    )
    final = select_stratified(
        eligible, count=args.final_count, per_repo_cap=5, seed=args.seed + 1,
        excluded={row["instance_id"] for row in dev},
    )
    args.output.mkdir(parents=True)
    paths = {
        "dev": args.output / "dev.jsonl",
        "final": args.output / "final.jsonl",
    }
    write_jsonl(paths["dev"], dev)
    write_jsonl(paths["final"], final)
    for name, rows in (("dev", dev), ("final", final)):
        (args.output / f"{name}_ids.txt").write_text(
            "\n".join(row["instance_id"] for row in rows) + "\n",
            encoding="utf-8",
        )
    manifest = {
        "status": "pass", "seed": args.seed,
        "retrieval_dataset": args.retrieval_dataset,
        "retrieval_revision": args.retrieval_revision,
        "lite_dataset": args.lite_dataset,
        "lite_requested_revision": args.lite_revision,
        "lite_resolved_revision": lite_revision,
        "eligible": len(eligible), "rejected": dict(rejects),
        "counts": {"dev": len(dev), "final": len(final)},
        "max_context": args.max_context,
        "generation_reserve": args.generation_reserve,
        "selection_uses_gold": False,
        "sha256": {path.name: sha256_file(path) for path in paths.values()},
        "final_use": "single frozen comparison only",
    }
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
