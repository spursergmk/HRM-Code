#!/usr/bin/env python3
"""Safely remove a generated checkpoint only after its evaluation was written."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allowed-root", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    root = args.allowed_root.resolve()
    target = args.target.resolve()
    if target == root or root not in target.parents:
        raise SystemExit(f"target is not a strict child of allowed root: {target}")
    if target.is_symlink() or not target.is_dir():
        raise SystemExit(f"target is not a real directory: {target}")
    if not any(target.rglob(".metadata")):
        raise SystemExit(f"target contains no DCP checkpoint metadata: {target}")
    if not args.evidence.is_file():
        raise SystemExit(f"evaluation evidence is missing: {args.evidence}")
    json.loads(args.evidence.read_text())
    shutil.rmtree(target)
    print(json.dumps({
        "status": "removed",
        "target": str(target),
        "recoverable": False,
        "preserved_evidence": str(args.evidence),
    }, indent=2))


if __name__ == "__main__":
    main()
