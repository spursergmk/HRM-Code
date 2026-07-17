#!/usr/bin/env python3
from __future__ import annotations

import argparse

from hrm_code_data import clean, download, inventory, sample, tokenize, verify


def main() -> None:
    ap = argparse.ArgumentParser(description="StarCoderData -> HRM-Code CPU data pipeline")
    ap.add_argument("stage", choices=("inventory", "download", "clean", "sample", "tokenize", "verify"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, help="Download/clean only N files for a smoke test")
    ap.add_argument("--name", help="Override sampled/tokenized dataset name")
    ap.add_argument("--hashes", action="store_true", help="Generate SHA256 upload manifest during verify")
    args = ap.parse_args()
    if args.stage == "inventory":
        inventory.run(args.config)
    elif args.stage == "download":
        download.run(args.config, args.limit)
    elif args.stage == "clean":
        clean.run(args.config, args.limit)
    elif args.stage == "sample":
        sample.run(args.config, args.name)
    elif args.stage == "tokenize":
        tokenize.run(args.config, args.name)
    else:
        verify.run(args.config, args.name, args.hashes)


if __name__ == "__main__":
    main()
