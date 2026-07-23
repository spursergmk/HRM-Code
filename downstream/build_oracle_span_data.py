"""Build a bounded oracle-span replacement diagnostic from frozen patch JSONL."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from downstream.common import (
    HUNK_HEADER,
    extract_unified_diff,
    read_jsonl,
    sha256_file,
    stable_key,
    validate_unified_diff,
    write_json,
    write_jsonl,
)


def extract_issue(instruction: str) -> str:
    marker = "\n\nIssue:\n"
    end_marker = "\n\nRetrieved code:\n"
    if marker not in instruction or end_marker not in instruction:
        raise ValueError("unrecognized patch instruction")
    return instruction.split(marker, 1)[1].split(end_marker, 1)[0].strip()


def parse_single_hunk(patch: str) -> tuple[str, str, str]:
    valid, failures, paths = validate_unified_diff(patch)
    if not valid:
        raise ValueError("invalid_patch:" + ",".join(failures))
    if len(paths) != 1 or patch.count("diff --git ") != 1:
        raise ValueError("not_single_file")
    lines = patch.splitlines()
    hunk_indices = [i for i, line in enumerate(lines) if line.startswith("@@")]
    if len(hunk_indices) != 1:
        raise ValueError("not_single_hunk")
    start = hunk_indices[0]
    if HUNK_HEADER.fullmatch(lines[start]) is None:
        raise ValueError("invalid_hunk_header")
    old: list[str] = []
    new: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("\\ No newline at end of file"):
            continue
        if not line or line[0] not in " +-":
            raise ValueError("invalid_hunk_body")
        if line[0] in " -":
            old.append(line[1:])
        if line[0] in " +":
            new.append(line[1:])
    if not old or not new or old == new:
        raise ValueError("empty_or_identity_replacement")
    return paths[0], "\n".join(old) + "\n", "\n".join(new) + "\n"


def render_instruction(issue: str, path: str, old_span: str) -> str:
    return (
        "Repair the explicitly marked code span using the issue. "
        "Return only the replacement code. Do not use Markdown fences, a diff, "
        "a file path, or an explanation.\n\n"
        f"Issue:\n{issue}\n\nFile:\n{path}\n\n"
        f"Code span to replace:\n<old_code>\n{old_span}</old_code>\n\n"
        "Replacement code:"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-response-tokens", type=int, default=256)
    parser.add_argument("--max-total-tokens", type=int, default=4096)
    parser.add_argument("--max-issue-tokens", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    accepted: dict[str, list[dict]] = {"train": [], "dev": []}
    rejected: Counter[str] = Counter()
    special_tokens = 4
    for split in ("train", "dev"):
        for row in read_jsonl(args.source / f"{split}.jsonl"):
            try:
                patch = extract_unified_diff(row["response"])
                path, old_span, replacement = parse_single_hunk(patch)
                issue = extract_issue(row["instruction"])
                issue_ids = tokenizer.encode(issue, add_special_tokens=False).ids
                if len(issue_ids) > args.max_issue_tokens:
                    issue = tokenizer.decode(issue_ids[: args.max_issue_tokens]) + "\n[ISSUE TRUNCATED]"
                instruction = render_instruction(issue, path, old_span)
                inst_tokens = len(tokenizer.encode(instruction, add_special_tokens=False).ids)
                response_tokens = len(tokenizer.encode(replacement, add_special_tokens=False).ids)
                if response_tokens > args.max_response_tokens:
                    raise ValueError("response_too_long")
                if inst_tokens + response_tokens + special_tokens > args.max_total_tokens:
                    raise ValueError("total_too_long")
                accepted[split].append({
                    "instruction": instruction,
                    "response": replacement,
                    "condition": "direct",
                    "metadata": {
                        "instance_id": row["metadata"]["instance_id"],
                        "path": path,
                        "oracle_span": True,
                        "instruction_tokens": inst_tokens,
                        "response_tokens": response_tokens,
                        "total_tokens": inst_tokens + response_tokens + special_tokens,
                    },
                })
            except ValueError as error:
                rejected[str(error)] += 1
    for split in accepted:
        accepted[split].sort(key=lambda row: stable_key(args.seed, row["metadata"]["instance_id"]))
    train_ids = {row["metadata"]["instance_id"] for row in accepted["train"]}
    dev_ids = {row["metadata"]["instance_id"] for row in accepted["dev"]}
    if train_ids & dev_ids:
        raise AssertionError("oracle train/dev overlap")
    args.output.mkdir(parents=True)
    hashes = {}
    for split, rows in accepted.items():
        path = args.output / f"{split}.jsonl"
        write_jsonl(path, rows)
        hashes[path.name] = sha256_file(path)
    manifest = {
        "status": "pass" if len(accepted["train"]) >= 300 and len(accepted["dev"]) >= 30 else "fail",
        "task": "oracle-span replacement diagnostic; not SWE-bench",
        "counts": {split: len(rows) for split, rows in accepted.items()},
        "rejected": dict(rejected),
        "max_response_tokens": args.max_response_tokens,
        "max_total_tokens": args.max_total_tokens,
        "supervised_response_tokens": {
            split: sum(row["metadata"]["response_tokens"] for row in rows)
            for split, rows in accepted.items()
        },
        "train_dev_overlap": 0,
        "source_test_used": False,
        "sha256": hashes,
    }
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if manifest["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
