from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from posttraining.build_localization_data import (
    CodeChunk,
    normalize_path,
    parse_file_blocks,
    rank_chunks_bm25,
    render_chunk,
    token_len,
    truncate_text_tokens,
)


PATCH_TASK = (
    "Solve the repository issue using only the retrieved code below. "
    "Return only a complete unified diff beginning with 'diff --git'. "
    "Do not use Markdown fences and do not modify tests."
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    temporary.replace(path)
    return count


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def render_patch_instruction(repo: str, issue: str, chunks: list[CodeChunk]) -> str:
    code = "\n\n".join(render_chunk(chunk) for chunk in chunks)
    return (
        f"{PATCH_TASK}\n\nRepository: {repo}\n\nIssue:\n{issue.strip()}"
        f"\n\nRetrieved code:\n{code}"
    )


def pack_patch_prompt(
    tokenizer,
    *,
    repo: str,
    issue: str,
    chunks: list[CodeChunk],
    max_instruction_tokens: int,
) -> tuple[str, list[CodeChunk]]:
    """Pack BM25-ranked chunks without using gold patch information."""
    accepted: list[CodeChunk] = []
    for chunk in chunks:
        candidate = render_patch_instruction(repo, issue, accepted + [chunk])
        if token_len(tokenizer, candidate) <= max_instruction_tokens:
            accepted.append(chunk)
            continue

        body_ids = tokenizer.encode(chunk.body, add_special_tokens=False).ids
        low, high = 1, len(body_ids)
        best: CodeChunk | None = None
        while low <= high:
            midpoint = (low + high) // 2
            body = tokenizer.decode(
                body_ids[:midpoint], skip_special_tokens=False
            ).rstrip()
            partial = replace(chunk, body=body, truncated=True)
            candidate = render_patch_instruction(repo, issue, accepted + [partial])
            if token_len(tokenizer, candidate) <= max_instruction_tokens:
                best = partial
                low = midpoint + 1
            else:
                high = midpoint - 1
        if best is not None:
            accepted.append(best)
        break

    instruction = render_patch_instruction(repo, issue, accepted)
    if token_len(tokenizer, instruction) > max_instruction_tokens:
        raise ValueError("fixed patch prompt exceeds token budget")
    return instruction, accepted


def make_patch_prompt(
    tokenizer,
    source: dict,
    *,
    max_issue_tokens: int,
    max_instruction_tokens: int,
) -> tuple[str, list[CodeChunk], list[CodeChunk]]:
    issue = truncate_text_tokens(
        tokenizer,
        str(source.get("problem_statement", "") or ""),
        max_issue_tokens,
        "[ISSUE TRUNCATED]",
    )
    chunks = rank_chunks_bm25(
        issue, parse_file_blocks(str(source.get("text", "") or ""))
    )
    if not issue or not chunks:
        raise ValueError("empty issue or retrieved code")
    instruction, selected = pack_patch_prompt(
        tokenizer,
        repo=str(source.get("repo", "")),
        issue=issue,
        chunks=chunks,
        max_instruction_tokens=max_instruction_tokens,
    )
    return instruction, selected, chunks


DIFF_START = re.compile(r"(?m)^diff --git a/[^\n]+ b/[^\n]+$")
DIFF_HEADER = re.compile(r"(?m)^diff --git a/([^\n]+) b/([^\n]+)$")
HUNK_HEADER = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$"
)


def extract_unified_diff(text: str) -> str:
    # Do not use str.strip(): a unified diff may legitimately end with a blank
    # context line represented by a single leading space. Removing that space
    # changes the hunk line count and corrupts an otherwise valid patch.
    cleaned = text
    xml_wrapper = re.search(
        r"^\s*<patch>[^\S\r\n]*\r?\n?(.*?)\r?\n?</patch>\s*$",
        cleaned,
        re.DOTALL,
    )
    if xml_wrapper:
        cleaned = xml_wrapper.group(1)
    fenced = re.search(r"```(?:diff|patch)?\s*(.*?)```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    match = DIFF_START.search(cleaned)
    if not match:
        return ""
    cleaned = cleaned[match.start():]
    # Published exports may wrap patches in XML despite the desired raw-diff
    # model contract. Never teach or emit the closing wrapper as patch content.
    cleaned = cleaned.split("</patch>", 1)[0]
    return cleaned.strip("\r\n") + "\n"


def validate_unified_diff(patch: str) -> tuple[bool, list[str], list[str]]:
    failures: list[str] = []
    paths: list[str] = []
    if not patch.strip():
        failures.append("empty_patch")
        return False, failures, paths
    headers = DIFF_HEADER.findall(patch)
    if not headers:
        failures.append("missing_diff_header")
    for old, new in headers:
        for raw in (old, new):
            path = normalize_path(raw)
            if path == "dev/null":
                continue
            if not path or path.startswith("../") or "/../" in f"/{path}":
                failures.append("unsafe_path")
            elif path not in paths:
                paths.append(path)
        if old.startswith("/tmp/") or new.startswith("/tmp/"):
            failures.append("absolute_path")
    lines = patch.splitlines()
    hunk_indices = [index for index, line in enumerate(lines) if line.startswith("@@")]
    if not hunk_indices:
        failures.append("missing_hunk")
    for position, start in enumerate(hunk_indices):
        match = HUNK_HEADER.fullmatch(lines[start])
        if match is None:
            failures.append("invalid_hunk_header")
            continue
        old_expected = int(match.group(2) or "1")
        new_expected = int(match.group(4) or "1")
        end = len(lines)
        for candidate in range(start + 1, len(lines)):
            if lines[candidate].startswith("@@") or lines[candidate].startswith("diff --git "):
                end = candidate
                break
        old_seen = new_seen = 0
        invalid_body = False
        for line in lines[start + 1:end]:
            if line.startswith("\\ No newline at end of file"):
                continue
            if not line or line[0] not in " +-":
                invalid_body = True
                continue
            if line[0] in " -":
                old_seen += 1
            if line[0] in " +":
                new_seen += 1
        if invalid_body:
            failures.append("invalid_hunk_body")
        if old_seen != old_expected or new_seen != new_expected:
            failures.append("hunk_line_count_mismatch")
    return not failures, sorted(set(failures)), paths


def select_stratified(
    rows: list[dict], *, count: int, per_repo_cap: int, seed: int,
    excluded: set[str] | None = None,
) -> list[dict]:
    excluded = excluded or set()
    ordered = sorted(
        (row for row in rows if row["instance_id"] not in excluded),
        key=lambda row: stable_key(seed, row["instance_id"]),
    )
    selected: list[dict] = []
    repo_counts: dict[str, int] = {}
    for row in ordered:
        repo = row.get("repo", "unknown")
        if repo_counts.get(repo, 0) >= per_repo_cap:
            continue
        selected.append(row)
        repo_counts[repo] = repo_counts.get(repo, 0) + 1
        if len(selected) == count:
            return selected
    raise ValueError(
        f"only {len(selected)} rows available for count={count}, cap={per_repo_cap}"
    )
