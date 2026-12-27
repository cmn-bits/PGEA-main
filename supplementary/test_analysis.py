"""Tests for denominators, missing quality data and annotation reproducibility."""
import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


analysis = module("analyze_history")
runner = module("run_attack")


def row(status, original, final, truth, queries, use=".9", ppl="100"):
    return dict(result_type=status, original_output=str(original), perturbed_output=str(final),
                ground_truth_output=str(truth), original_text=f"input {status} {original}",
                perturbed_text="changed text", num_queries=str(queries), original_perplexity="50",
                attack_perplexity=ppl, attack_use_score=use, num_words_perturbed="1")


class AnalysisTests(unittest.TestCase):
    def test_asr_excludes_skipped_but_accuracy_keeps_all_rows(self):
        rows = [row("Successful", 0, 1, 0, 12), row("Failed", 1, 1, 1, 8), row("Skipped", 2, 2, 0, 1)]
        s = analysis.stats(rows, 2)
        self.assertEqual(s["eligible"], 2)
        self.assertEqual(s["asr_pct"], 50)
        self.assertAlmostEqual(s["clean_accuracy_all_rows_pct"], 200/3)
        self.assertEqual(s["clean_accuracy_conditioned_on_valid_pct"], 100)
        self.assertEqual(s["successful_with_invalid_final_label"], 0)
        self.assertEqual(s["status_vs_clean_correct_mismatches"], 0)

    def test_null_flip_not_treated_as_valid_label_success(self):
        s = analysis.stats([row("Successful", 0, 2, 0, 15)], 2)
        self.assertEqual(s["successful_with_invalid_final_label"], 1)
        self.assertEqual(s["valid_label_asr_pct"], 0)

    def test_invalid_quality_measurements_excluded(self):
        rows = [row("Successful", 0, 1, 0, 5, use="-1", ppl="nan"),
                row("Successful", 0, 1, 0, 6, use=".8", ppl="120")]
        s = analysis.stats(rows, 2)
        self.assertEqual(s["attack_use_score_valid_success_count"], 1)
        self.assertEqual(s["attack_use_score_mean_success"], .8)
        self.assertEqual(s["attack_perplexity_valid_success_count"], 1)
        self.assertEqual(s["attack_perplexity_mean_success"], 120)

    def test_empty_denominator_and_wilson_boundaries(self):
        self.assertIsNone(analysis.stats([], 2)["asr_pct"])
        self.assertEqual(analysis.wilson(0, 0), (None, None))
        a, b = analysis.wilson(0, 100)
        self.assertAlmostEqual(a, 0)
        self.assertGreater(b, 0)
        a, b = analysis.wilson(100, 100)
        self.assertLess(a, 100)
        self.assertAlmostEqual(b, 100)

    def test_csv_roundtrip_preserves_multiline_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.csv"
            rows = [{"original_text": 'a,"quoted"\nline', "ground_truth_output": "1"}]
            analysis.write_csv(p, rows)
            self.assertEqual(analysis.read_rows(p), rows)

    def test_k_one_supported_by_new_cli(self):
        args = runner.parse_args(["--output", "unused", "--k", "1", "--dry-run"])
        self.assertEqual(args.k, 1)
        self.assertGreaterEqual(args.call_budget, 2)

    def test_support_groups_order_and_cover_all_eligible_rows(self):
        data = []
        for i in range(9):
            r = row("Successful" if i < 4 else "Failed", 0, 1 if i < 4 else 0, 0, i+2)
            r["original_score"] = str(.9-i*.1)
            data.append(r)
        groups = analysis.support_groups("model", "sst2", data)
        self.assertEqual(sum(g["samples"] for g in groups), 9)
        self.assertEqual(sum(g["successful"] for g in groups), 4)
        self.assertLessEqual(groups[0]["support_max"], groups[-1]["support_min"])


if __name__ == "__main__":
    unittest.main()
