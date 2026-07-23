import unittest

from downstream.common import (
    extract_unified_diff,
    select_stratified,
    validate_unified_diff,
)
from downstream.generate_humaneval import clean_completion
from downstream.build_oracle_span_data import parse_single_hunk
from downstream.evaluate_oracle_span import clean_replacement


class CommonTests(unittest.TestCase):
    def test_extract_and_validate_diff(self):
        raw = """```diff
diff --git a/pkg/a.py b/pkg/a.py
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -1 +1 @@
-old
+new
```"""
        patch = extract_unified_diff(raw)
        valid, failures, paths = validate_unified_diff(patch)
        self.assertTrue(valid, failures)
        self.assertEqual(paths, ["pkg/a.py"])

    def test_extract_strips_xml_patch_wrapper(self):
        wrapped = """<patch>
diff --git a/src/a.py b/src/a.py
--- a/src/a.py
+++ b/src/a.py
@@ -1 +1 @@
-old
+new
</patch>
"""
        patch = extract_unified_diff(wrapped)
        self.assertTrue(patch.startswith("diff --git"))
        self.assertNotIn("<patch>", patch)
        self.assertNotIn("</patch>", patch)
        valid, failures, paths = validate_unified_diff(patch)
        self.assertTrue(valid, failures)
        self.assertEqual(paths, ["src/a.py"])

    def test_extract_preserves_final_blank_context_line(self):
        wrapped = (
            "<patch>\n"
            "diff --git a/a.py b/a.py\n"
            "--- a/a.py\n"
            "+++ b/a.py\n"
            "@@ -1,2 +1,2 @@\n"
            " unchanged\n"
            + " \n"
            + "</patch>\n"
        )
        patch = extract_unified_diff(wrapped)
        self.assertTrue(patch.endswith("\n \n"))
        valid, failures, _ = validate_unified_diff(patch)
        self.assertTrue(valid, failures)

    def test_rejects_non_diff(self):
        valid, failures, _ = validate_unified_diff("print('hello')")
        self.assertFalse(valid)
        self.assertIn("missing_diff_header", failures)

    def test_rejects_hunk_count_mismatch(self):
        malformed = """diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -1 +1 @@
-old
+new
+extra
"""
        valid, failures, _ = validate_unified_diff(malformed)
        self.assertFalse(valid)
        self.assertIn("hunk_line_count_mismatch", failures)

    def test_stratified_sets_are_deterministic_and_capped(self):
        rows = [
            {"instance_id": f"id-{i}", "repo": f"repo-{i % 3}"}
            for i in range(30)
        ]
        first = select_stratified(rows, count=6, per_repo_cap=2, seed=42)
        second = select_stratified(rows, count=6, per_repo_cap=2, seed=42)
        self.assertEqual(first, second)
        counts = {}
        for row in first:
            counts[row["repo"]] = counts.get(row["repo"], 0) + 1
        self.assertTrue(all(value <= 2 for value in counts.values()))

    def test_humaneval_fence_cleanup(self):
        self.assertEqual(clean_completion("def f():\n", "```python\n    return 1\n```"), "    return 1\n")

    def test_oracle_single_hunk_replacement(self):
        patch = """diff --git a/pkg/a.py b/pkg/a.py
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -1,3 +1,3 @@
 before
-wrong()
+right()
 after
"""
        path, old, new = parse_single_hunk(patch)
        self.assertEqual(path, "pkg/a.py")
        self.assertEqual(old, "before\nwrong()\nafter\n")
        self.assertEqual(new, "before\nright()\nafter\n")

    def test_oracle_fence_cleanup_preserves_indentation(self):
        self.assertEqual(clean_replacement("```python\n    return 1\n```"), "    return 1\n")


if __name__ == "__main__":
    unittest.main()
