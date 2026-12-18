"""Check post-anchor token identity, acceptance denominators and serial cost attribution."""

import json
from pathlib import Path
import unittest

from scripts.experiments.lesson1009 import run_lab
from zero2vllm.reference.speculative_gains import (
    PREFIXES, by_position, price_case, replay, summarize, verify,
)


class SpeculativeGainsTests(unittest.TestCase):
    def test_every_width_and_budget_delivers_the_same_greedy_ids(self):
        for name, expected in {"A": [5, 1, 3, 7] * 3, "B": [1, 3, 7, 5] * 3}.items():
            for k in range(4):
                for budget in range(1, 13):
                    result = replay(name, k, budget)
                    self.assertEqual(result["output_ids"], expected[:budget])
                    for step in result["rounds"]:
                        self.assertEqual(len(step["draft_ids"]), min(k, budget - step["start"] - 1))
                        self.assertEqual(len(step["output_ids"]), step["accepted"] + 1)

    def test_rejection_removes_all_later_predictions(self):
        b = replay("B", 3)["rounds"]
        self.assertEqual([r["start"] for r in b], [0, 2, 6, 9])
        self.assertEqual([r["accepted"] for r in b], [1, 3, 2, 2])
        self.assertEqual(b[0]["target_ids"], [1, 3, 5, 6])
        self.assertEqual(b[0]["output_ids"], [1, 3])
        self.assertEqual(b[1]["output_ids"], [7, 5, 1, 3])
        first_rejected = verify([*PREFIXES["B"], 0], [2, 3, 7])
        self.assertEqual(first_rejected["output_ids"], [1])
        stats = by_position([first_rejected], 3)
        self.assertEqual(stats[0]["accepted_per_reached"], 0)
        self.assertEqual(stats[1]["accepted_per_offered"], 0)
        self.assertIsNone(stats[1]["accepted_per_reached"])

    def test_no_candidates_pay_only_the_target_and_have_undefined_acceptance(self):
        single = {"B": replay("B", 3, 1)}
        case = price_case(single, 3, 2)
        self.assertEqual(case["cost_ms"], {"target_only": 10, "draft": 0, "verify": 0, "control": 0})
        self.assertEqual(case["speedup"], 1)
        self.assertIsNone(case["acceptance"])
        self.assertIsNone(case["macro_acceptance"])
        self.assertIsNone(case["break_even_draft_ms"])
        self.assertIsNone(case["positions"][0]["accepted_per_offered"])

    def test_aggregate_requests_and_positions_use_different_denominators(self):
        case = run_lab()["cases"]["fast_k3"]
        self.assertEqual((case["rounds"], case["offered"], case["accepted"]), (7, 20, 17))
        self.assertAlmostEqual(case["acceptance"], 17 / 20)
        self.assertAlmostEqual(case["macro_acceptance"], (1 + 8 / 11) / 2)
        self.assertAlmostEqual(case["output_per_round"], 24 / 7)
        pos = case["positions"]
        self.assertEqual([p["offered"] for p in pos], [7, 7, 6])
        self.assertEqual([p["reached"] for p in pos], [7, 7, 5])
        self.assertEqual([p["accepted"] for p in pos], [7, 6, 4])
        self.assertAlmostEqual(pos[2]["accepted_per_offered"], 4 / 6)
        self.assertAlmostEqual(pos[2]["accepted_per_reached"], 4 / 5)
        self.assertAlmostEqual(pos[2]["accepted_per_round"], 4 / 7)

    def test_change_only_the_cost_of_drafting(self):
        cases = run_lab()["cases"]
        base, short = cases["target_only"], cases["fast_k1"]
        fast, slow = cases["fast_k3"], cases["slow_k3"]
        self.assertEqual([case["total_ms"] for case in (base, short, fast, slow)], [240, 180, 144, 264])
        self.assertEqual(short["acceptance"], 1)
        self.assertGreater(short["acceptance"], fast["acceptance"])
        self.assertLess(short["speedup"], fast["speedup"])
        self.assertEqual(fast["positions"], slow["positions"])
        for case, draft in [(fast, 40), (slow, 160)]:
            self.assertEqual(case["cost_ms"], {"target_only": 0, "draft": draft, "verify": 90, "control": 14})
            self.assertAlmostEqual(case["output_tokens_per_second"], 24000 / case["total_ms"])
            self.assertAlmostEqual(case["speedup"], 240 / case["total_ms"])

    def test_global_break_even_hides_a_regression_for_one_request(self):
        case = run_lab(6.8)["cases"]["custom_k3"]
        self.assertEqual(case["break_even_draft_ms"], 6.8)
        self.assertEqual(case["speedup"], 1)
        self.assertEqual(case["requests"]["A"]["total_ms"], 106.2)
        self.assertEqual(case["requests"]["B"]["total_ms"], 133.8)
        self.assertGreater(run_lab(6.79)["cases"]["custom_k3"]["speedup"], 1)
        self.assertLess(run_lab(6.81)["cases"]["custom_k3"]["speedup"], 1)

    def test_width_two_exercise_has_one_target_only_tail_step(self):
        traces = {name: replay(name, 2) for name in PREFIXES}
        case = price_case(traces, k=2, draft_ms=2)
        self.assertEqual(traces["B"]["rounds"][-1]["draft_ids"], [])
        self.assertEqual(case["cost_ms"], {"target_only": 10, "draft": 32, "verify": 96, "control": 16})
        self.assertEqual((case["rounds"], case["offered"], case["accepted"]), (9, 16, 15))
        self.assertEqual(case["total_ms"], 154)

    def test_invalid_controls(self):
        for k, budget in [(4, 12), (-1, 1), (3, 0), (1, 13), (True, 3)]:
            with self.assertRaises(ValueError):
                replay("A", k, budget)
        for cost in (-1, float("nan"), float("inf"), 0.0000001, 1001):
            with self.assertRaises(ValueError):
                summarize(replay("B", 3)["rounds"], cost)

    def test_archived_report_reproduces(self):
        chapter = "docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains"
        archive = Path(__file__).resolve().parents[2] / chapter / "results/cpu-summary.json"
        report = run_lab()
        self.assertTrue(report["passed"])
        self.assertEqual(report, json.loads(archive.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
