import unittest

from scripts.experiments.lesson1003 import run_lab
from zero2vllm.reference.draft_budget import estimate_decode_cost, model_residency, summarize_generation
from zero2vllm.reference.speculation import generate


class DraftBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_lab()
        cls.variants = {(run["profile"], run["draft_cap"]): run for run in cls.report["variants"]}

    def test_all_candidates_commit_the_exact_baseline(self):
        baseline = self.report["target_only"]
        expected = [0, 1, 2, 3] * 6
        self.assertEqual(baseline["new_token_ids"], expected)
        self.assertEqual(baseline["counts"]["target_rounds"], 24)
        self.assertEqual(baseline["counts"]["target_rows"], 24)
        self.assertIsNone(baseline["counts"]["accepted_per_proposed"])
        self.assertEqual(len(self.variants), 8)
        for run in self.variants.values():
            self.assertEqual(run["new_token_ids"], expected)
            self.assertEqual(run["counts"]["committed"], 24)
        self.assertTrue(self.report["verification"]["passed"])

    def test_late_rejection_leaves_scored_but_unchecked_rows(self):
        counts = self.variants["aligned", 8]["counts"]
        first, last = counts["rounds"][0], counts["rounds"][-1]
        self.assertEqual((first["proposed"], first["reached"], first["accepted"], first["committed"]),
                         (8, 5, 4, 5))
        self.assertEqual((first["rejected_position"], first["target_rows"]), (5, 9))
        self.assertEqual((last["proposed"], last["target_rows"], last["bonus"]), (4, 5, False))
        self.assertEqual((counts["target_rounds"], counts["target_rows"], counts["unchecked"]),
                         (5, 41, 12))
        sixth = counts["positions"][5]
        self.assertEqual((sixth["proposed"], sixth["reached"], sixth["accepted"]), (4, 0, 0))
        self.assertEqual(sixth["accepted_per_proposed"], 0.0)
        self.assertIsNone(sixth["accepted_per_reached"])

    def test_early_rejection_and_cost_can_reverse_the_round_savings(self):
        counts = self.variants["mismatched", 8]["counts"]
        self.assertEqual(counts["first_position_rejections"], 12)
        self.assertEqual((counts["target_rounds"], counts["target_rows"], counts["proposed"]),
                         (18, 144, 126))
        self.assertAlmostEqual(self.variants["mismatched", 8]["cost"]["total_ms"], 219.6)
        self.assertLess(self.variants["mismatched", 8]["modeled_speedup_vs_target_only"], 1)
        self.assertAlmostEqual(self.variants["aligned", 4]["cost"]["total_ms"], 43.0)
        self.assertGreater(self.variants["aligned", 4]["modeled_speedup_vs_target_only"], 2)

    def test_cost_coefficients_compose_and_zero_decode_has_undefined_mean(self):
        counts = self.variants["aligned", 8]["counts"]
        costs = estimate_decode_cost(counts, round_ms=2.0, draft_token_ms=3.0, target_row_ms=4.0)
        self.assertEqual((costs["target_calls_ms"], costs["draft_proposals_ms"], costs["target_rows_ms"]),
                         (10, 108, 164))
        self.assertEqual(costs["total_ms"], 282)
        empty = summarize_generation(generate(lambda _: (1.0,), max_new_tokens=0))
        self.assertEqual((empty["target_rounds"], empty["target_rows"], empty["committed"]), (0, 0, 0))
        self.assertIsNone(estimate_decode_cost(
            empty, round_ms=1.0, draft_token_ms=1.0, target_row_ms=1.0,
        )["ms_per_committed_token"])
        for invalid in (-1.0, float("inf"), float("nan"), 1e308):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                estimate_decode_cost(counts, round_ms=invalid, draft_token_ms=1.0, target_row_ms=1.0)

    def test_residency_counts_weights_once_and_rounds_each_sequence(self):
        plan = model_residency(parameters=10, weight_element_bytes=2, layers=3, kv_heads=2, head_dim=4,
                               kv_element_bytes=2, committed_tokens=4, lookahead_tokens=1,
                               block_size=4, sequences=2)
        self.assertEqual((plan["kv_bytes_per_token"], plan["pages_per_sequence"], plan["weight_bytes"]),
                         (96, 2, 20))
        self.assertEqual((plan["allocated_kv_bytes"], plan["committed_kv_bytes"], plan["total_bytes"]),
                         (1536, 768, 1556))
        residency = self.report["modeled_residency_bytes"]
        self.assertEqual(residency["baseline"]["total_bytes"], 18_415_919_104)
        self.assertEqual([row["total_bytes"] for row in residency["paired"]],
                         [21_494_967_296, 21_511_744_512, 21_511_744_512, 21_511_744_512])


if __name__ == "__main__":
    unittest.main()
