from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterator

import numpy as np
from numpy.lib.format import open_memmap
from tokenizers import Tokenizer

from .common import atomic_json, ensure_dir, iter_jsonl, load_config


def encoded_samples(paths: list[Path], tok: Tokenizer, ids: dict[str, int], context_size: int) -> Iterator[tuple[list[int], list[int]]]:
    max_sample = context_size - 1
    for path, line_number, row in iter_jsonl(paths):
        inst_body = tok.encode(row["instruction"], add_special_tokens=False).ids
        inst = [ids["boq"], ids["condition"], *inst_body, ids["eoq"]]
        if len(inst) + 2 > max_sample:
            # Keep the task header rather than silently dropping the whole source file.
            inst = inst[: max_sample // 3] + [ids["eoq"]]
        response = tok.encode(row["response"], add_special_tokens=False).ids
        room = max_sample - len(inst) - 1
        if room <= 0:
            continue
        for offset in range(0, len(response), room):
            chunk = response[offset: offset + room]
            if chunk:
                yield inst, [*chunk, ids["eoa"]]


def token_id(tok: Tokenizer, name: str) -> int:
    value = tok.token_to_id(name)
    if value is None:
        raise ValueError(f"special token not found in tokenizer: {name!r}")
    return value


def run(config_path: str, name: str | None = None) -> None:
    cfg = load_config(config_path)
    tcfg, paths = cfg["tokenization"], cfg["paths"]
    name = name or tcfg["dataset_name"]
    input_root = Path(paths["sampled_root"]) / name
    jsonl_paths = sorted(input_root.glob("samples-*.jsonl"))
    if not jsonl_paths:
        raise FileNotFoundError(f"no sampled JSONL shards under {input_root}")
    output = ensure_dir(Path(paths["tokenized_root"]) / name)
    if (output / "metadata.json").exists() or (output / "tokens.npy").exists():
        raise FileExistsError(
            f"tokenized output is immutable and already exists: {output}; choose a new --name"
        )
    tokenizer_path = Path(tcfg["tokenizer"])
    tok = Tokenizer.from_file(str(tokenizer_path))
    ids = {key: token_id(tok, tcfg[key]) for key in ("boq", "eoq", "eoa")}
    ids["condition"] = token_id(tok, tcfg["condition_token"])
    context_size = int(tcfg["context_size"])

    sample_count = total_tokens = max_len = 0
    for inst, resp in encoded_samples(jsonl_paths, tok, ids, context_size):
        sample_count += 1
        total_tokens += len(inst) + len(resp)
        max_len = max(max_len, len(inst) + len(resp))
    if sample_count == 0:
        raise ValueError("tokenization produced zero samples")
    print(f"Pass 1: samples={sample_count:,}, tokens={total_tokens:,}, max_len={max_len}")

    tokens_partial = output / "tokens.partial.npy"
    tokens = open_memmap(tokens_partial, mode="w+", dtype=np.int32, shape=(total_tokens,))
    arrays = {
        "inst_start": open_memmap(output / "inst_start.base.npy", mode="w+", dtype=np.int64, shape=(sample_count,)),
        "inst_len": open_memmap(output / "inst_len.base.npy", mode="w+", dtype=np.int64, shape=(sample_count,)),
        "resp_start": open_memmap(output / "resp_start.base.npy", mode="w+", dtype=np.int64, shape=(sample_count,)),
        "resp_len": open_memmap(output / "resp_len.base.npy", mode="w+", dtype=np.int64, shape=(sample_count,)),
    }
    token_pos = sample_pos = 0
    for inst, resp in encoded_samples(jsonl_paths, tok, ids, context_size):
        arrays["inst_start"][sample_pos] = token_pos
        arrays["inst_len"][sample_pos] = len(inst)
        tokens[token_pos: token_pos + len(inst)] = inst
        token_pos += len(inst)
        arrays["resp_start"][sample_pos] = token_pos
        arrays["resp_len"][sample_pos] = len(resp)
        tokens[token_pos: token_pos + len(resp)] = resp
        token_pos += len(resp)
        sample_pos += 1
    tokens.flush()
    del tokens
    tokens_partial.replace(output / "tokens.npy")
    for array in arrays.values():
        array.flush()

    rng = np.random.Generator(np.random.Philox(seed=int(tcfg["seed"])))
    for epoch in range(int(tcfg["epochs"])):
        perm = rng.permutation(sample_count)
        epoch_dir = ensure_dir(output / f"epoch_{epoch}")
        for key, base in arrays.items():
            target_path = epoch_dir / f"{key}.partial.npy"
            target = open_memmap(target_path, mode="w+", dtype=np.int64, shape=(sample_count,))
            block = 1_000_000
            for start in range(0, sample_count, block):
                target[start:start + block] = base[perm[start:start + block]]
            target.flush()
            del target
            target_path.replace(epoch_dir / f"{key}.npy")
    for key in arrays:
        (output / f"{key}.base.npy").unlink()

    shutil.copyfile(tokenizer_path, output / "tokenizer.json")
    tokenizer_info = {
        "tokenizer_path": str(output), "boq": tcfg["boq"], "eoq": tcfg["eoq"],
        "eoa": tcfg["eoa"], "condition_mapping": {"direct": tcfg["condition_token"]},
        "vocab_size": tok.get_vocab_size(with_added_tokens=True),
    }
    atomic_json(output / "tokenizer_info.json", tokenizer_info)
    atomic_json(output / "metadata.json", {
        "tokenizer_info": tokenizer_info, "vocab_size": None,
        "max_seq_len": context_size, "total_length": total_tokens,
    })
    atomic_json(output / "build_report.json", {
        "samples": sample_count, "tokens": total_tokens, "max_sample_tokens": max_len,
        "epochs": int(tcfg["epochs"]), "source_shards": len(jsonl_paths),
    })
    print(f"Pass 2 complete: {output}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name")
    args = ap.parse_args()
    run(args.config, args.name)


if __name__ == "__main__":
    main()
