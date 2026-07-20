import json
import unittest

from posttraining.build_localization_data import (
    CodeChunk,
    PackingOverflowError,
    build_noise_chunks,
    pack_chunks,
    parse_file_blocks,
    parse_gold_files,
    rank_chunks_bm25,
    render_response,
    stable_dev_split,
)


class Encoding:
    def __init__(self, ids):
        self.ids = ids


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return Encoding(list(text.encode("utf-8")))

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode("utf-8", errors="ignore")


class LocalizationDataTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()

    def test_parses_published_file_markers(self):
        text = (
            "prefix\n[start of src/a.py]\n1 print('a')\n[end of src/a.py]\n"
            "[start of src/b.py]\n1 print('b')\n[end of src/b.py]"
        )
        chunks = parse_file_blocks(text)
        self.assertEqual([chunk.path for chunk in chunks], ["src/a.py", "src/b.py"])

    def test_parses_gold_files_from_diff(self):
        patch = (
            "diff --git a/src/a.py b/src/a.py\n"
            "diff --git a/src/b.py b/src/b.py\n"
        )
        self.assertEqual(parse_gold_files(patch), ["src/a.py", "src/b.py"])

    def test_legitimate_a_directory_is_not_stripped(self):
        patch = "diff --git a/a/module.py b/a/module.py\n"
        self.assertEqual(parse_gold_files(patch), ["a/module.py"])

    def test_local_bm25_prioritizes_issue_terms(self):
        chunks = [
            CodeChunk("src/alpha.py", "unrelated output", 0),
            CodeChunk("src/parser.py", "def parse_widget_error(): pass", 1),
        ]
        ranked = rank_chunks_bm25("widget parser error", chunks)
        self.assertEqual(ranked[0].path, "src/parser.py")
        self.assertGreater(ranked[0].bm25_score, ranked[1].bm25_score)

    def test_pack_never_exceeds_limit(self):
        chunks = [
            CodeChunk("src/a.py", "1 " + "a" * 200, 0),
            CodeChunk("src/b.py", "1 " + "b" * 200, 1),
        ]
        response = render_response(["src/a.py"])
        packed = pack_chunks(
            self.tokenizer,
            "org/repo",
            "short issue",
            response,
            chunks,
            max_total_tokens=700,
            special_tokens=4,
        )
        self.assertLessEqual(packed.total_tokens, 700)
        self.assertTrue(packed.chunks)

    def test_fixed_prompt_overflow_is_a_rejectable_error(self):
        with self.assertRaises(PackingOverflowError):
            pack_chunks(
                self.tokenizer,
                "org/repo",
                "issue" * 100,
                render_response(["src/a.py"]),
                [],
                max_total_tokens=100,
                special_tokens=4,
            )

    def test_long_single_line_uses_token_prefix_fallback(self):
        packed = pack_chunks(
            self.tokenizer,
            "org/repo",
            "short issue",
            render_response(["src/a.py"]),
            [CodeChunk("src/a.py", "x" * 1000, 0)],
            max_total_tokens=500,
            special_tokens=4,
        )
        self.assertEqual(len(packed.chunks), 1)
        self.assertTrue(packed.chunks[0].truncated)
        self.assertLessEqual(packed.total_tokens, 500)

    def test_noise_replaces_a_clean_non_gold_chunk(self):
        clean = [
            CodeChunk("gold.py", "1 gold", 0),
            CodeChunk("near.py", "1 near", 1),
        ]
        all_chunks = clean + [CodeChunk("later.py", "1 distractor", 2)]
        result = build_noise_chunks(
            self.tokenizer, clean, all_chunks, {"gold.py"}, ratio=0.25
        )
        self.assertIsNotNone(result)
        chunks, injected = result
        self.assertIn("gold.py", [chunk.path for chunk in chunks])
        self.assertEqual(injected, ["later.py"])

    def test_split_is_deterministic(self):
        first = stable_dev_split("org__repo-1", 0.2, 42)
        self.assertEqual(first, stable_dev_split("org__repo-1", 0.2, 42))


if __name__ == "__main__":
    unittest.main()
