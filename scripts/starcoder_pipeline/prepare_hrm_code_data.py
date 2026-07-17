#!/usr/bin/env python3
"""Convert clean StarCoder Parquet shards directly to HRM V1 binary data."""

from __future__ import annotations

import argparse
import ast
import glob
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


DEFAULT_LICENSES = {
    "apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "isc",
    "unlicense", "cc0-1.0", "artistic-2.0",
}


def normalize_license(value: object) -> list[str]:
    if value is None:
        return ["unknown"]
    if isinstance(value, (list, tuple)):
        return [str(item).strip().lower() for item in value]
    text = str(value).strip()
    if not text:
        return ["unknown"]
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(item).strip().lower() for item in parsed]
        except (SyntaxError, ValueError):
            pass
    return [text.lower()]


def copy_raw_to_npy(raw_path: Path, npy_path: Path, count: int) -> None:
    source = np.memmap(raw_path, dtype=np.int32, mode="r", shape=(count,))
    target = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.int32, shape=(count,))
    chunk = 16 * 1024 * 1024
    for start in range(0, count, chunk):
        target[start:start + chunk] = source[start:start + chunk]
    target.flush()
    del target, source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Parquet glob; quote it in the shell.")
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--context-size", type=int, default=4097)
    parser.add_argument("--target-tokens", type=int, default=0,
                        help="Exact cap including HRM special tokens; 0 keeps all data.")
    parser.add_argument("--prefix-tokens", type=int, default=256)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train",
                        help="Repository-level split to convert.")
    parser.add_argument("--licenses", default=",".join(sorted(DEFAULT_LICENSES)))
    parser.add_argument("--boq", default="<|im_start|>")
    parser.add_argument("--eoq", default="<|im_end|>")
    parser.add_argument("--eoa", default="<|box_end|>")
    parser.add_argument("--condition-token", default="<|object_ref_start|>")
    args = parser.parse_args()

    paths = sorted(glob.glob(args.input, recursive=True))
    if not paths:
        raise SystemExit(f"No Parquet files match: {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "tokens.int32.partial"
    npy_path = args.output / "tokens.npy"
    if raw_path.exists() or npy_path.exists():
        raise SystemExit(f"Output already contains token data: {args.output}")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    def special_id(token: str) -> int:
        value = tokenizer.token_to_id(token)
        if value is None:
            raise ValueError(f"Required special token is absent: {token!r}")
        return value

    boq, eoq, eoa, condition = map(
        special_id, (args.boq, args.eoq, args.eoa, args.condition_token)
    )
    allowed = {item.strip().lower() for item in args.licenses.split(",") if item.strip()}
    inst_start: list[int] = []
    inst_len: list[int] = []
    resp_start: list[int] = []
    resp_len: list[int] = []
    token_count = 0
    accepted_files = accepted_samples = 0
    rejected_licenses: Counter[str] = Counter()

    with raw_path.open("wb") as token_file:
        stop = False
        for path in paths:
            parquet = pq.ParquetFile(path)
            columns = ["content", "language", "repo_name", "path", "license", "split"]
            for batch in parquet.iter_batches(batch_size=256, columns=columns):
                for row in batch.to_pylist():
                    if row.get("split") != args.split:
                        continue
                    licenses = normalize_license(row.get("license"))
                    if not licenses or any(item not in allowed for item in licenses):
                        rejected_licenses.update(licenses or ["unknown"])
                        continue
                    content = row.get("content") or ""
                    code_ids = tokenizer.encode(content, add_special_tokens=False).ids
                    if not code_ids:
                        continue
                    accepted_files += 1
                    language = row.get("language") or "unknown"
                    file_path = row.get("path") or "unknown"
                    repo = row.get("repo_name") or "unknown"
                    base_prompt = (
                        f"Complete a {language} source-code segment.\n"
                        f"Repository: {repo}\nPath: {file_path}\n"
                    )

                    cursor = 0
                    while cursor < len(code_ids):
                        prefix_start = max(0, cursor - args.prefix_tokens)
                        prefix_text = tokenizer.decode(code_ids[prefix_start:cursor]) if cursor else ""
                        prompt = base_prompt
                        if prefix_text:
                            prompt += f"Previous code:\n{prefix_text}\nContinue the code.\n"
                        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                        instruction = [boq, condition, *prompt_ids, eoq]
                        # V1Dataset shifts autoregressive inputs by one and subtracts one
                        # from max_seq_len, so a stored sample must be < context_size.
                        response_budget = args.context_size - len(instruction) - 2
                        if response_budget < 32:
                            raise ValueError(f"Instruction exceeds context for {repo}/{file_path}")
                        response_body = code_ids[cursor:cursor + response_budget]
                        response = [*response_body, eoa]
                        sample_tokens = len(instruction) + len(response)
                        if args.target_tokens and token_count + sample_tokens > args.target_tokens:
                            stop = True
                            break

                        inst_start.append(token_count)
                        inst_len.append(len(instruction))
                        np.asarray(instruction, dtype=np.int32).tofile(token_file)
                        token_count += len(instruction)
                        resp_start.append(token_count)
                        resp_len.append(len(response))
                        np.asarray(response, dtype=np.int32).tofile(token_file)
                        token_count += len(response)
                        accepted_samples += 1
                        cursor += len(response_body)
                    if stop:
                        break
                if stop:
                    break
            if stop:
                break

    if not inst_start:
        raw_path.unlink(missing_ok=True)
        raise SystemExit("No samples survived license/split filtering")

    copy_raw_to_npy(raw_path, npy_path, token_count)
    raw_path.unlink()
    arrays = {
        "inst_start": np.asarray(inst_start, dtype=np.int64),
        "inst_len": np.asarray(inst_len, dtype=np.int64),
        "resp_start": np.asarray(resp_start, dtype=np.int64),
        "resp_len": np.asarray(resp_len, dtype=np.int64),
    }
    sample_lens = arrays["inst_len"] + arrays["resp_len"]
    rng = np.random.Generator(np.random.Philox(seed=args.seed))
    for epoch in range(args.epochs):
        permutation = rng.permutation(len(sample_lens))
        epoch_dir = args.output / f"epoch_{epoch}"
        epoch_dir.mkdir()
        for name, array in arrays.items():
            np.save(epoch_dir / f"{name}.npy", array[permutation])

    shutil.copyfile(args.tokenizer, args.output / "tokenizer.json")
    tokenizer_info = {
        "tokenizer_path": str(args.output),
        "boq": args.boq,
        "eoq": args.eoq,
        "eoa": args.eoa,
        "condition_mapping": {"direct": args.condition_token},
        "vocab_size": tokenizer.get_vocab_size(with_added_tokens=True),
    }
    (args.output / "tokenizer_info.json").write_text(json.dumps(tokenizer_info, indent=2) + "\n")
    metadata = {
        "tokenizer_info": tokenizer_info,
        "vocab_size": None,
        "max_seq_len": args.context_size,
        "total_length": int(sample_lens.sum()),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report = {
        "source_files": len(paths), "accepted_files": accepted_files,
        "accepted_samples": accepted_samples, "exact_tokens": token_count,
        "split": args.split,
        "max_sample_tokens": int(sample_lens.max()),
        "mean_sample_tokens": float(sample_lens.mean()),
        "rejected_licenses": dict(rejected_licenses.most_common()),
        "allowed_licenses": sorted(allowed),
    }
    (args.output / "prepare_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
