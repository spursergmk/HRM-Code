"""Build audited 4K file-localization SFT data from SWE-bench BM25 text.

The published BM25 dataset contains files selected by BM25, but its text
serialization sorts those selected files by path. Consequently, ``source_order``
below means published serialization order, not a recoverable BM25 score rank.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Protocol


FILE_BLOCK_RE = re.compile(
    r"\[start of (?P<path>[^\]\n]+)\]\n(?P<body>.*?)\n\[end of (?P=path)\]",
    re.DOTALL,
)
DIFF_HEADER_RE = re.compile(r"^diff --git a/(.*?) b/(.*?)$", re.MULTILINE)
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
NUMBERED_LINE_RE = re.compile(r"^(\d+)\s")

TASK = (
    "Identify the repository files that should be modified to solve the issue. "
    'Return only JSON in the form {"files":["path/to/file.py"]}. '
    "Rank the most likely file first and do not invent paths."
)
TRUNCATION_MARKER = "[TRUNCATED TO FIT MODEL CONTEXT]"


class PackingOverflowError(ValueError):
    """The fixed prompt/response alone cannot fit the requested token budget."""


@dataclass(frozen=True)
class CodeChunk:
    path: str
    body: str
    source_order: int
    bm25_score: float = 0.0
    truncated: bool = False


@dataclass(frozen=True)
class PackResult:
    instruction: str
    response: str
    chunks: list[CodeChunk]
    instruction_tokens: int
    response_tokens: int
    special_tokens: int
    total_tokens: int
    code_tokens: int


class EncodingLike(Protocol):
    ids: list[int]


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> EncodingLike: ...
    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str: ...


def normalize_path(path: str) -> str:
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_file_blocks(text: str) -> list[CodeChunk]:
    chunks: list[CodeChunk] = []
    seen: set[str] = set()
    for order, match in enumerate(FILE_BLOCK_RE.finditer(text or "")):
        path = normalize_path(match.group("path"))
        if not path or path in seen:
            continue
        seen.add(path)
        chunks.append(CodeChunk(path=path, body=match.group("body").rstrip(), source_order=order))
    return chunks


def parse_gold_files(patch: str) -> list[str]:
    files: list[str] = []
    for _, target in DIFF_HEADER_RE.findall(patch or ""):
        path = normalize_path(target)
        if path and path != "dev/null" and path not in files:
            files.append(path)
    return files


def parse_old_hunk_lines(patch: str) -> list[int]:
    lines: list[int] = []
    for old_start, old_length, _, _ in HUNK_RE.findall(patch or ""):
        start = int(old_start)
        length = int(old_length or "1")
        lines.extend(range(start, start + max(1, length)))
    return lines


def render_chunk(chunk: CodeChunk) -> str:
    suffix = f"\n{TRUNCATION_MARKER}" if chunk.truncated else ""
    return f"[start of {chunk.path}]\n{chunk.body}{suffix}\n[end of {chunk.path}]"


def render_instruction(repo: str, issue: str, chunks: list[CodeChunk]) -> str:
    code = "\n\n".join(render_chunk(chunk) for chunk in chunks)
    return f"{TASK}\n\nRepository: {repo}\n\nIssue:\n{issue.strip()}\n\nRetrieved code:\n{code}"


def render_response(gold_files: list[str]) -> str:
    return json.dumps({"files": gold_files}, ensure_ascii=False, separators=(",", ":"))


def token_len(tokenizer: TokenizerLike, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def stored_token_count(
    tokenizer: TokenizerLike,
    instruction: str,
    response: str,
    special_tokens: int,
) -> tuple[int, int, int]:
    instruction_tokens = token_len(tokenizer, instruction)
    response_tokens = token_len(tokenizer, response)
    return instruction_tokens, response_tokens, instruction_tokens + response_tokens + special_tokens


def truncate_text_tokens(tokenizer: TokenizerLike, text: str, limit: int, marker: str) -> str:
    if token_len(tokenizer, text) <= limit:
        return text.strip()
    marker_tokens = token_len(tokenizer, "\n" + marker)
    keep = max(1, limit - marker_tokens)
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:keep]
    return tokenizer.decode(ids, skip_special_tokens=False).rstrip() + "\n" + marker


def _truncate_chunk_to_fit(
    tokenizer: TokenizerLike,
    repo: str,
    issue: str,
    accepted: list[CodeChunk],
    chunk: CodeChunk,
    response: str,
    max_total_tokens: int,
    special_tokens: int,
) -> CodeChunk | None:
    lines = chunk.body.splitlines()
    low, high = 0, len(lines)
    best: CodeChunk | None = None
    while low <= high:
        midpoint = (low + high) // 2
        if midpoint == 0:
            candidate = None
            candidate_chunks = accepted
        else:
            candidate = replace(chunk, body="\n".join(lines[:midpoint]), truncated=True)
            candidate_chunks = accepted + [candidate]
        instruction = render_instruction(repo, issue, candidate_chunks)
        _, _, total = stored_token_count(tokenizer, instruction, response, special_tokens)
        if total <= max_total_tokens:
            best = candidate
            low = midpoint + 1
        else:
            high = midpoint - 1

    # A single source line can itself contain thousands of tokens. Preserve the
    # file-boundary preference above, then try a token-bounded prefix so such a
    # line does not leave hundreds of usable context positions empty.
    body_ids = tokenizer.encode(chunk.body, add_special_tokens=False).ids
    low, high = 1, len(body_ids)
    while low <= high:
        midpoint = (low + high) // 2
        body = tokenizer.decode(body_ids[:midpoint], skip_special_tokens=False).rstrip()
        candidate = replace(chunk, body=body, truncated=True)
        instruction = render_instruction(repo, issue, accepted + [candidate])
        _, _, total = stored_token_count(tokenizer, instruction, response, special_tokens)
        if total <= max_total_tokens:
            best = candidate
            low = midpoint + 1
        else:
            high = midpoint - 1
    return best


def pack_chunks(
    tokenizer: TokenizerLike,
    repo: str,
    issue: str,
    response: str,
    chunks: list[CodeChunk],
    max_total_tokens: int,
    special_tokens: int,
    allow_partial_last_chunk: bool = True,
) -> PackResult:
    accepted: list[CodeChunk] = []
    for chunk in chunks:
        candidate_chunks = accepted + [chunk]
        instruction = render_instruction(repo, issue, candidate_chunks)
        _, _, total = stored_token_count(tokenizer, instruction, response, special_tokens)
        if total <= max_total_tokens:
            accepted.append(chunk)
            continue
        if allow_partial_last_chunk:
            partial = _truncate_chunk_to_fit(
                tokenizer,
                repo,
                issue,
                accepted,
                chunk,
                response,
                max_total_tokens,
                special_tokens,
            )
            if partial is not None:
                accepted.append(partial)
        break

    instruction = render_instruction(repo, issue, accepted)
    inst_tokens, resp_tokens, total = stored_token_count(
        tokenizer, instruction, response, special_tokens
    )
    if total > max_total_tokens:
        raise PackingOverflowError(
            f"packed sample overflow: {total} > {max_total_tokens}"
        )
    code_tokens = token_len(tokenizer, "\n\n".join(render_chunk(chunk) for chunk in accepted))
    return PackResult(
        instruction=instruction,
        response=response,
        chunks=accepted,
        instruction_tokens=inst_tokens,
        response_tokens=resp_tokens,
        special_tokens=special_tokens,
        total_tokens=total,
        code_tokens=code_tokens,
    )


def stable_dev_split(instance_id: str, dev_ratio: float, seed: int) -> bool:
    digest = hashlib.sha256(f"{seed}:{instance_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return value < dev_ratio


BM25_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def _bm25_tokens(text: str) -> list[str]:
    return [token.lower() for token in BM25_TOKEN_RE.findall(text)]


def rank_chunks_bm25(issue: str, chunks: list[CodeChunk]) -> list[CodeChunk]:
    """Re-rank published candidate files locally with deterministic BM25."""
    if not chunks:
        return []
    query = _bm25_tokens(issue)
    if not query:
        return chunks
    documents = [_bm25_tokens(f"{chunk.path}\n{chunk.body}") for chunk in chunks]
    average_length = sum(map(len, documents)) / max(1, len(documents))
    document_frequency = Counter(
        token for document in documents for token in set(document)
    )
    query_terms = Counter(query)
    scored: list[CodeChunk] = []
    k1, b = 1.5, 0.75
    for chunk, document in zip(chunks, documents):
        frequencies = Counter(document)
        score = 0.0
        for term, query_frequency in query_terms.items():
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequency[term]
            inverse_document_frequency = math.log(
                1.0 + (len(documents) - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + k1 * (
                1.0 - b + b * len(document) / max(1.0, average_length)
            )
            score += query_frequency * inverse_document_frequency * (
                frequency * (k1 + 1.0) / denominator
            )
        scored.append(replace(chunk, bm25_score=score))
    return sorted(scored, key=lambda chunk: (-chunk.bm25_score, chunk.source_order))


def numbered_lines(chunk: CodeChunk) -> set[int]:
    result: set[int] = set()
    for line in chunk.body.splitlines():
        match = NUMBERED_LINE_RE.match(line)
        if match:
            result.add(int(match.group(1)))
    return result


def evidence_audit(chunks: list[CodeChunk], gold_files: list[str], patch: str) -> dict:
    selected = {chunk.path: chunk for chunk in chunks}
    files_present = [path for path in gold_files if path in selected]
    hunk_lines = set(parse_old_hunk_lines(patch))
    any_hunk_line_present = any(
        numbered_lines(selected[path]) & hunk_lines for path in files_present
    ) if hunk_lines else bool(files_present)
    return {
        "gold_files_present": files_present,
        "all_gold_files_present": set(files_present) == set(gold_files),
        "any_gold_hunk_line_present": any_hunk_line_present,
    }


def _chunk_token_count(tokenizer: TokenizerLike, chunk: CodeChunk) -> int:
    return token_len(tokenizer, render_chunk(chunk))


def build_noise_chunks(
    tokenizer: TokenizerLike,
    clean: list[CodeChunk],
    all_chunks: list[CodeChunk],
    gold_files: set[str],
    ratio: float,
) -> tuple[list[CodeChunk], list[str]] | None:
    """Replace clean non-gold tail chunks with later non-gold distractors."""
    clean_paths = {chunk.path for chunk in clean}
    removable = [chunk for chunk in clean if chunk.path not in gold_files]
    distractors = [
        chunk for chunk in all_chunks
        if chunk.path not in clean_paths and chunk.path not in gold_files
    ]
    if not removable or not distractors:
        return None

    clean_code_tokens = sum(_chunk_token_count(tokenizer, chunk) for chunk in clean)
    target = max(1, int(clean_code_tokens * ratio))
    removed: list[CodeChunk] = []
    removed_tokens = 0
    for chunk in reversed(removable):
        removed.append(chunk)
        removed_tokens += _chunk_token_count(tokenizer, chunk)
        if removed_tokens >= target:
            break
    removed_paths = {chunk.path for chunk in removed}
    kept = [chunk for chunk in clean if chunk.path not in removed_paths]

    injected: list[CodeChunk] = []
    injected_tokens = 0
    for chunk in distractors:
        injected.append(chunk)
        injected_tokens += _chunk_token_count(tokenizer, chunk)
        if injected_tokens >= target:
            break
    return kept + injected, [chunk.path for chunk in injected]


def canonical_row(
    source: dict,
    split: str,
    condition: str,
    packed: PackResult,
    gold_files: list[str],
    all_chunks: list[CodeChunk],
    revision: str,
    seed: int,
    patch: str,
    extra_metadata: dict | None = None,
) -> dict:
    audit = evidence_audit(packed.chunks, gold_files, patch)
    metadata = {
        "instance_id": source["instance_id"],
        "repo": source.get("repo", ""),
        "base_commit": source.get("base_commit", ""),
        "source_split": source.get("source_split", "train"),
        "output_split": split,
        "source_revision": revision,
        "condition_name": condition,
        "seed": seed,
        "gold_files": gold_files,
        "selected_files": [chunk.path for chunk in packed.chunks],
        "selected_local_bm25_scores": [chunk.bm25_score for chunk in packed.chunks],
        "available_paths": [chunk.path for chunk in all_chunks],
        "source_order_note": (
            "candidate files were selected by the published dataset, then re-ranked "
            "with this repository's deterministic local BM25 implementation"
        ),
        "truncated_files": [chunk.path for chunk in packed.chunks if chunk.truncated],
        "instruction_tokens": packed.instruction_tokens,
        "runtime_prompt_tokens": packed.instruction_tokens + packed.special_tokens - 1,
        "response_tokens": packed.response_tokens,
        "special_tokens": packed.special_tokens,
        "total_tokens": packed.total_tokens,
        "code_tokens": packed.code_tokens,
        **audit,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    content_hash = hashlib.sha256(
        (packed.instruction + "\n" + packed.response).encode()
    ).hexdigest()
    metadata["sha256"] = content_hash
    return {
        "instruction": packed.instruction,
        "response": packed.response,
        "condition": "direct",
        "metadata": metadata,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(args) -> Iterable[dict]:
    from datasets import load_dataset

    return load_dataset(
        args.dataset,
        split=args.source_split,
        revision=args.revision,
        streaming=args.streaming,
    )


def prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output is non-empty: {output}; pass --overwrite")
        shutil.rmtree(output)
    (output / "eval_conditions").mkdir(parents=True, exist_ok=True)


def write_jsonl(handle, row: dict) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_bm25_13K")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-total-tokens", type=int, default=4096)
    parser.add_argument("--max-issue-tokens", type=int, default=768)
    parser.add_argument("--special-tokens", type=int, default=4)
    parser.add_argument("--generation-reserve", type=int, default=128)
    parser.add_argument("--dev-ratio", type=float, default=0.10)
    parser.add_argument("--noise-ratio-tolerance", type=float, default=0.20)
    parser.add_argument("--min-dev-samples", type=int, default=50)
    parser.add_argument("--min-control-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-accepted", type=int)
    parser.add_argument("--max-source-rows", type=int)
    parser.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-all-gold", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0 < args.dev_ratio < 1:
        raise ValueError("--dev-ratio must be between 0 and 1")
    if not 0 <= args.noise_ratio_tolerance < 0.5:
        raise ValueError("--noise-ratio-tolerance must be in [0, 0.5)")
    if args.max_total_tokens > 4096:
        raise ValueError("current HRM checkpoint supports at most 4096 stored tokens")
    if not 0 < args.generation_reserve < args.max_total_tokens:
        raise ValueError("--generation-reserve must be between 1 and max total tokens")
    if args.special_tokens < 1:
        raise ValueError("--special-tokens must include at least the answer terminator")

    prepare_output(args.output, args.overwrite)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    for token in ("<|im_start|>", "<|im_end|>", "<|box_end|>", "<|object_ref_start|>"):
        if tokenizer.token_to_id(token) is None:
            raise ValueError(f"required tokenizer token missing: {token}")

    paths = {
        "train": args.output / "train.jsonl",
        "dev": args.output / "dev.jsonl",
        "inspection": args.output / "inspection.jsonl",
        "clean": args.output / "eval_conditions" / "clean.jsonl",
        "oracle": args.output / "eval_conditions" / "oracle.jsonl",
        "noise25": args.output / "eval_conditions" / "noise25.jsonl",
        "noise50": args.output / "eval_conditions" / "noise50.jsonl",
        "ablation": args.output / "eval_conditions" / "ablation.jsonl",
    }
    handles = {name: path.open("w", encoding="utf-8") for name, path in paths.items()}
    rejects: Counter[str] = Counter()
    accepted: Counter[str] = Counter()
    condition_accepted: Counter[str] = Counter()
    token_totals: Counter[str] = Counter()
    supervised_token_totals: Counter[str] = Counter()
    source_rows = 0

    try:
        for source in load_rows(args):
            source = dict(source)
            source["source_split"] = args.source_split
            source_rows += 1
            if args.max_source_rows is not None and source_rows > args.max_source_rows:
                break
            instance_id = str(source.get("instance_id", ""))
            patch = str(source.get("patch", "") or "")
            published_chunks = parse_file_blocks(str(source.get("text", "") or ""))
            gold_files = parse_gold_files(patch)
            if not instance_id:
                rejects["missing_instance_id"] += 1
                continue
            if not gold_files:
                rejects["no_parseable_gold_files"] += 1
                continue
            if not published_chunks:
                rejects["no_file_blocks"] += 1
                continue

            issue = truncate_text_tokens(
                tokenizer,
                str(source.get("problem_statement", "") or ""),
                args.max_issue_tokens,
                "[ISSUE TRUNCATED]",
            )
            if not issue:
                rejects["empty_issue"] += 1
                continue
            chunks = rank_chunks_bm25(issue, published_chunks)
            response = render_response(gold_files)
            response_tokens = token_len(tokenizer, response)
            # Inference prompt = instruction + three prefix/suffix tokens. Stored
            # SFT sample also contains response + one response terminator.
            packing_limit = min(
                args.max_total_tokens,
                args.max_total_tokens
                - args.generation_reserve
                + response_tokens
                + 1,
            )
            try:
                clean = pack_chunks(
                    tokenizer,
                    str(source.get("repo", "")),
                    issue,
                    response,
                    chunks,
                    packing_limit,
                    args.special_tokens,
                )
            except PackingOverflowError:
                rejects["fixed_prompt_or_response_overflow"] += 1
                continue
            if (
                clean.instruction_tokens
                + args.special_tokens
                - 1
                + args.generation_reserve
                > args.max_total_tokens
            ):
                raise AssertionError("generation prompt reserve overflow")
            audit = evidence_audit(clean.chunks, gold_files, patch)
            coverage_ok = audit["all_gold_files_present"] if args.require_all_gold else bool(audit["gold_files_present"])
            if not coverage_ok:
                rejects["insufficient_gold_file_coverage"] += 1
                continue

            is_dev = stable_dev_split(instance_id, args.dev_ratio, args.seed)
            split = "dev" if is_dev else "train"
            clean_row = canonical_row(
                source, split, "clean", clean, gold_files, chunks, args.revision, args.seed, patch
            )

            condition_rows: dict[str, dict] = {"clean": clean_row}
            if is_dev:
                gold_set = set(gold_files)
                oracle_chunks = [chunk for chunk in chunks if chunk.path in gold_set]
                ablation_chunks = [chunk for chunk in chunks if chunk.path not in gold_set]
                noise25 = build_noise_chunks(tokenizer, clean.chunks, chunks, gold_set, 0.25)
                noise50 = build_noise_chunks(tokenizer, clean.chunks, chunks, gold_set, 0.50)
                condition_specs = {
                    "oracle": (oracle_chunks, {}),
                    "ablation": (ablation_chunks, {"gold_evidence_removed": True}),
                }
                if noise25 is None:
                    rejects["dev_noise25_unavailable"] += 1
                else:
                    condition_specs["noise25"] = (
                        noise25[0],
                        {"requested_injected_noise_ratio": 0.25, "injected_files": noise25[1]},
                    )
                if noise50 is None:
                    rejects["dev_noise50_unavailable"] += 1
                else:
                    condition_specs["noise50"] = (
                        noise50[0],
                        {"requested_injected_noise_ratio": 0.50, "injected_files": noise50[1]},
                    )
                for name, (condition_chunks, extra) in condition_specs.items():
                    try:
                        packed = pack_chunks(
                            tokenizer,
                            str(source.get("repo", "")),
                            issue,
                            response,
                            condition_chunks,
                            clean.total_tokens,
                            args.special_tokens,
                        )
                    except PackingOverflowError:
                        rejects[f"dev_{name}_overflow"] += 1
                        continue
                    if name.startswith("noise"):
                        injected_paths = set(extra["injected_files"])
                        injected_tokens = sum(
                            _chunk_token_count(tokenizer, chunk)
                            for chunk in packed.chunks
                            if chunk.path in injected_paths
                        )
                        achieved_ratio = injected_tokens / max(1, packed.code_tokens)
                        requested_ratio = float(extra["requested_injected_noise_ratio"])
                        extra["achieved_injected_noise_ratio"] = achieved_ratio
                        extra["total_token_delta_vs_clean"] = packed.total_tokens - clean.total_tokens
                        if (
                            abs(packed.total_tokens - clean.total_tokens) > 128
                            or abs(achieved_ratio - requested_ratio) > args.noise_ratio_tolerance
                            or not set(gold_files).issubset({chunk.path for chunk in packed.chunks})
                        ):
                            rejects[f"dev_{name}_unmatched"] += 1
                            continue
                    condition_rows[name] = canonical_row(
                        source,
                        split,
                        name,
                        packed,
                        gold_files,
                        chunks,
                        args.revision,
                        args.seed,
                        patch,
                        extra,
                    )
            write_jsonl(handles[split], clean_row)
            if accepted.total() < 20:
                write_jsonl(handles["inspection"], clean_row)
            if is_dev:
                for name, row in condition_rows.items():
                    write_jsonl(handles[name], row)
                    condition_accepted[name] += 1
            accepted[split] += 1
            token_totals[split] += clean.total_tokens
            supervised_token_totals[split] += clean.response_tokens + 1

            if args.max_accepted is not None and accepted.total() >= args.max_accepted:
                break
    finally:
        for handle in handles.values():
            handle.close()

    file_hashes = {str(path.relative_to(args.output)): sha256_file(path) for path in paths.values()}
    required_conditions = ("clean", "oracle", "noise25", "noise50", "ablation")
    has_required_splits = accepted["train"] > 0 and (
        args.max_accepted is not None
        or (
            accepted["dev"] >= args.min_dev_samples
            and all(
                condition_accepted[name] >= args.min_control_samples
                for name in required_conditions
            )
        )
    )
    manifest = {
        "status": "pass" if has_required_splits else "fail",
        "dataset": args.dataset,
        "revision": args.revision,
        "source_split": args.source_split,
        "source_order_note": (
            "published candidate files are re-ranked by deterministic local BM25; "
            "the upstream numeric BM25 scores are not present"
        ),
        "max_total_tokens": args.max_total_tokens,
        "generation_reserve": args.generation_reserve,
        "max_issue_tokens": args.max_issue_tokens,
        "special_tokens": args.special_tokens,
        "dev_ratio": args.dev_ratio,
        "noise_ratio_tolerance": args.noise_ratio_tolerance,
        "seed": args.seed,
        "require_all_gold": args.require_all_gold,
        "minimum_dev_samples": args.min_dev_samples,
        "minimum_control_samples": args.min_control_samples,
        "source_rows_seen": source_rows,
        "accepted": dict(accepted),
        "condition_accepted": dict(condition_accepted),
        "rejected": dict(rejects),
        "packed_tokens": dict(token_totals),
        "supervised_response_tokens": dict(supervised_token_totals),
        "sha256": file_hashes,
        "limitations": [
            "published BM25 text does not retain upstream numeric BM25 scores/ranks; local scores are not identical upstream scores",
            "gold-file coverage is a proxy for decisive evidence; hunk-line coverage is separately audited",
            "source-repository licenses require separate release review",
        ],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if not has_required_splits:
        raise SystemExit("required accepted train/dev samples were not produced")


if __name__ == "__main__":
    main()
