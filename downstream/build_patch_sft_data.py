"""Build 4K retrieval-grounded unified-diff SFT data from SWE-bench train only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from downstream.common import (
    extract_unified_diff,
    make_patch_prompt,
    sha256_file,
    stable_key,
    token_len,
    validate_unified_diff,
    write_json,
    write_jsonl,
)
from posttraining.build_localization_data import parse_gold_files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_bm25_13K")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-ratio", type=float, default=0.10)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--max-issue-tokens", type=int, default=512)
    parser.add_argument("--generation-reserve", type=int, default=1024)
    parser.add_argument("--special-tokens", type=int, default=4)
    parser.add_argument("--minimum-train", type=int, default=200)
    parser.add_argument("--minimum-dev", type=int, default=20)
    parser.add_argument("--max-accepted", type=int)
    parser.add_argument(
        "--no-streaming", action="store_true",
        help="Download/cache the bounded dataset before processing.",
    )
    args = parser.parse_args()
    if args.source_split != "train":
        raise ValueError("patch SFT is restricted to the SWE-bench training split")
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 0 < args.dev_ratio < 1 or args.max_context > 4096:
        raise ValueError("invalid split/context contract")

    from datasets import load_dataset
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows = load_dataset(
        args.dataset, split=args.source_split,
        revision=args.revision, streaming=not args.no_streaming,
    )
    accepted: dict[str, list[dict]] = {"train": [], "dev": []}
    rejects: Counter[str] = Counter()
    packed_tokens: Counter[str] = Counter()
    response_tokens: Counter[str] = Counter()
    inspection: list[dict] = []
    source_rows = 0
    for raw in rows:
        source_rows += 1
        source = dict(raw)
        instance_id = str(source.get("instance_id", ""))
        raw_patch = str(source.get("patch", "") or "")
        patch = extract_unified_diff(raw_patch)
        valid, failures, modified_paths = validate_unified_diff(patch)
        if not instance_id:
            rejects["missing_instance_id"] += 1
            continue
        if not valid:
            rejects["invalid_gold_diff:" + ",".join(failures)] += 1
            continue
        target_tokens = token_len(tokenizer, patch)
        if target_tokens > args.generation_reserve:
            rejects["target_exceeds_generation_reserve"] += 1
            continue
        max_instruction_tokens = min(
            args.max_context - args.generation_reserve - 3,
            args.max_context - target_tokens - args.special_tokens,
        )
        try:
            instruction, selected, _ = make_patch_prompt(
                tokenizer, source, max_issue_tokens=args.max_issue_tokens,
                max_instruction_tokens=max_instruction_tokens,
            )
        except ValueError as error:
            rejects[str(error)] += 1
            continue
        selected_paths = {chunk.path for chunk in selected}
        gold_files = parse_gold_files(patch)
        if not gold_files or not set(gold_files).issubset(selected_paths):
            rejects["gold_files_missing_from_bm25_context"] += 1
            continue
        instruction_tokens = token_len(tokenizer, instruction)
        total = instruction_tokens + target_tokens + args.special_tokens
        if total > args.max_context:
            raise AssertionError(f"packed patch sample overflow: {total}")
        split_value = int(stable_key(args.seed, instance_id)[:16], 16) / 16**16
        split = "dev" if split_value < args.dev_ratio else "train"
        row = {
            "instruction": instruction,
            "response": patch + "\n",
            "condition": "direct",
            "metadata": {
                "instance_id": instance_id,
                "repo": str(source.get("repo", "")),
                "base_commit": str(source.get("base_commit", "")),
                "source_split": args.source_split,
                "output_split": split,
                "source_revision": args.revision,
                "instruction_tokens": instruction_tokens,
                "response_tokens": target_tokens,
                "total_tokens": total,
                "gold_files": gold_files,
                "selected_files": [chunk.path for chunk in selected],
                "truncated_files": [chunk.path for chunk in selected if chunk.truncated],
                "target_valid_diff": True,
                "target_modified_paths": modified_paths,
            },
        }
        accepted[split].append(row)
        packed_tokens[split] += total
        response_tokens[split] += target_tokens
        if len(inspection) < 20:
            inspection.append(row)
        if args.max_accepted and sum(map(len, accepted.values())) >= args.max_accepted:
            break

    args.output.mkdir(parents=True)
    paths = {
        "train": args.output / "train.jsonl",
        "dev": args.output / "dev.jsonl",
        "inspection": args.output / "inspection.jsonl",
    }
    write_jsonl(paths["train"], accepted["train"])
    write_jsonl(paths["dev"], accepted["dev"])
    write_jsonl(paths["inspection"], inspection)
    overlap = {
        row["metadata"]["instance_id"] for row in accepted["train"]
    } & {
        row["metadata"]["instance_id"] for row in accepted["dev"]
    }
    passed = (
        len(accepted["train"]) >= args.minimum_train
        and len(accepted["dev"]) >= args.minimum_dev
        and not overlap
    ) or args.max_accepted is not None
    manifest = {
        "status": "pass" if passed else "fail",
        "dataset": args.dataset, "revision": args.revision,
        "source_split": args.source_split, "seed": args.seed,
        "dev_ratio": args.dev_ratio, "source_rows_seen": source_rows,
        "accepted": {key: len(value) for key, value in accepted.items()},
        "rejected": dict(rejects), "packed_tokens": dict(packed_tokens),
        "supervised_response_tokens": dict(response_tokens),
        "max_context": args.max_context,
        "generation_reserve": args.generation_reserve,
        "train_dev_instance_overlap": len(overlap),
        "test_split_used": False,
        "test_patch_used": False,
        "sha256": {path.name: sha256_file(path) for path in paths.values()},
        "limitations": [
            "training eligibility requires gold files to be present in inference-time BM25 context",
            "development split is instance-level rather than repository-level",
            "source repository licenses require separate release review",
        ],
    }
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit("minimum patch-SFT train/dev gates were not met")


if __name__ == "__main__":
    main()
