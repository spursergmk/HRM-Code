from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


SCRIPT = Path(__file__).parents[1] / "audit_dataset.py"


def normalized_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.replace("\r\n", "\n").strip())
    return hashlib.sha256(normalized.encode()).hexdigest()


def make_ready(path: Path) -> None:
    path.mkdir()
    np.save(path / "tokens.npy", np.arange(12, dtype=np.int32))
    epoch = path / "epoch_0"
    epoch.mkdir()
    arrays = {
        "inst_start": np.array([0, 6], dtype=np.int64),
        "inst_len": np.array([3, 3], dtype=np.int64),
        "resp_start": np.array([3, 9], dtype=np.int64),
        "resp_len": np.array([3, 3], dtype=np.int64),
    }
    for name, value in arrays.items():
        np.save(epoch / f"{name}.npy", value)
    (path / "metadata.json").write_text(json.dumps({
        "tokenizer_info": {"vocab_size": 16},
        "vocab_size": None,
        "max_seq_len": 8,
        "total_length": 12,
    }))


class AuditDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        make_ready(self.root / "train")
        make_ready(self.root / "validation")
        self.clean = self.root / "clean"
        self.clean.mkdir()
        rows = [
            {"content": "def alpha():\n    return 1\n", "language": "python", "repo_name": "train/a", "license": "unknown", "split": "train"},
            {"content": "function beta() { return 2; }\n", "language": "javascript", "repo_name": "train/b", "license": "unknown", "split": "train"},
            {"content": "def gamma():\n    return 3\n", "language": "python", "repo_name": "valid/c", "license": "unknown", "split": "validation"},
        ]
        pq.write_table(pa.Table.from_pylist(rows), self.clean / "part-000000.parquet")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_audit(self, signature: str) -> subprocess.CompletedProcess[str]:
        signatures = self.root / "signatures.json"
        signatures.write_text(json.dumps({"signatures": [{
            "benchmark": "test", "kind": "solution", "sha256": signature,
        }]}))
        return subprocess.run([
            sys.executable, str(SCRIPT),
            "--clean-glob", str(self.clean / "*.parquet"),
            "--train-ready", str(self.root / "train"),
            "--validation-ready", str(self.root / "validation"),
            "--benchmark-signatures", str(signatures),
            "--output", str(self.root / "report.json"),
            "--allow-unknown-license",
            "--max-language-share", "1.0",
            "--max-repository-share", "1.0",
        ], text=True, capture_output=True)

    def test_clean_fixture_passes_with_private_license_warning(self) -> None:
        result = self.run_audit(normalized_hash("not in corpus"))
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        report = json.loads((self.root / "report.json").read_text())
        self.assertEqual(report["status"], "pass")
        self.assertTrue(report["warnings"])

    def test_exact_benchmark_match_fails(self) -> None:
        result = self.run_audit(normalized_hash("def alpha():\n    return 1\n"))
        self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
        report = json.loads((self.root / "report.json").read_text())
        self.assertIn("exact normalized benchmark file matches detected", report["failures"])


if __name__ == "__main__":
    unittest.main()

