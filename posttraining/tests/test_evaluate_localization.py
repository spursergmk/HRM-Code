import unittest

from posttraining.evaluate_localization import aggregate, parse_prediction, score_one


class LocalizationEvaluationTests(unittest.TestCase):
    def test_parses_json_inside_code_fence(self):
        files, valid = parse_prediction('```json\n{"files":["src/a.py","src/a.py"]}\n```')
        self.assertTrue(valid)
        self.assertEqual(files, ["src/a.py"])

    def test_scores_ranked_recall_and_hallucination(self):
        score = score_one(
            ["src/a.py", "invented.py"],
            ["src/a.py", "src/b.py"],
            {"src/a.py", "src/b.py"},
            True,
        )
        self.assertEqual(score["recall_at_1"], 0.5)
        self.assertEqual(score["recall_at_5"], 0.5)
        self.assertEqual(score["hallucinated_paths"], 1.0)

    def test_aggregate(self):
        rows = [
            score_one(["a.py"], ["a.py"], {"a.py"}, True),
            score_one([], ["b.py"], {"b.py"}, False),
        ]
        summary = aggregate(rows, bootstrap_samples=20, seed=1)
        self.assertEqual(summary["instances"], 2)
        self.assertEqual(summary["recall_at_5"], 0.5)


if __name__ == "__main__":
    unittest.main()
