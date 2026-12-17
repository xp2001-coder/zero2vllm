from itertools import product
import unittest

from scripts.experiments.lesson1007 import run_lab
from zero2vllm.reference.adaptive_verification import (
    EASY, HARD, POLICIES, draft_limit, greedy_step, prefix_scores, simulate,
)


class AdaptiveVerificationTests(unittest.TestCase):
    def test_prefix_survival_is_not_individual_confidence(self):
        scores = prefix_scores([0.9, 0.8, 0.5])
        self.assertAlmostEqual(1 + sum(scores[:2]), 2.62)
        self.assertAlmostEqual(1 + sum(scores), 2.98)
        self.assertEqual(prefix_scores([1, 0, 1]), [1, 0, 0])
        step = greedy_step(0, [0.5, 0.8, 1], [0, 0, 0], policy="adaptive",
                           batch_size=1, remaining=4, threshold=0.5)
        self.assertEqual(step["verified"], 1)  # include exact tie, never skip position 2

    def test_policy_controls_different_work(self):
        self.assertEqual([draft_limit("dynamic", b) for b in range(1, 9)],
                         [7, 7, 3, 3, 3, 1, 1, 1])
        draws = [0.2, 0.9, 0.2, 0.1, 0.2, 0.8, 0.6]
        runs = {p: greedy_step(0, HARD, draws, policy=p, batch_size=8, remaining=8)
                for p in POLICIES}
        self.assertEqual(runs["dynamic"]["draft_ids"], [1])
        self.assertEqual(runs["fixed_7"]["draft_ids"], runs["adaptive"]["draft_ids"])
        self.assertEqual(runs["adaptive"], {
            "draft_ids": [1, 1, 0, 1, 0, 0, 0], "verified": 2, "target_choices": [1, 0, 0],
            "accepted": 1, "output_ids": [1, 0],
        })
        self.assertEqual(runs["fixed_7"]["accepted"], 1)
        self.assertEqual(len(runs["fixed_7"]["target_choices"]), 8)
        self.assertEqual(runs["target_only"]["output_ids"], [1])

    def test_every_error_pattern_keeps_the_greedy_prefix(self):
        for draws in product((0, 0.99), repeat=7):
            for threshold, v in [(0, 7), (0.5, 2), (1, 0)]:
                r = greedy_step(1, HARD, draws, policy="adaptive", batch_size=1,
                                remaining=8, threshold=threshold)
                first_miss = next((j for j in range(v) if draws[j]), v)
                self.assertEqual(r["output_ids"], ([0, 1] * 4)[:first_miss + 1])
                self.assertEqual(len(r["target_choices"]), v + 1)
                self.assertEqual(len(r["draft_ids"]), 7)

    def test_reserve_last_token_even_if_every_draft_would_match(self):
        for budget in range(1, 9):
            step = greedy_step(0, EASY, [0] * 7, policy="adaptive", batch_size=8,
                               remaining=budget)
            self.assertEqual(step["accepted"], budget - 1)
            self.assertEqual(len(step["output_ids"]), budget)

    def test_arrival_mid_step_waits_and_shares_next_step(self):
        r = simulate("target_only", 1000, requests=2, output_tokens=2)
        # Steps B=1,2,1 take 2990,3180,2990 us. Arrivals at 0 and 1000 us.
        self.assertEqual(r["batch_histogram_1_to_8"], [2, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual((r["steps"], r["request_rounds"]), (3, 4))
        self.assertAlmostEqual(r["queue_p95_ms"], 0.95 * 1.99, delta=0.00051)
        self.assertAlmostEqual(r["latency_p95_ms"], 6.17 + 0.95 * 1.99, delta=0.00051)
        self.assertAlmostEqual(r["latency_p99_ms"], 6.17 + 0.99 * 1.99, delta=0.00051)

    def test_capacity_and_empty_tail(self):
        r = simulate("fixed_7", 100000, requests=10, output_tokens=1)
        self.assertEqual(r["batch_histogram_1_to_8"], [2, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual((r["target_rows"], r["drafted"], r["accepted"]), (10, 0, 0))

    def test_equal_trace_when_no_trimming_or_shortening(self):
        report = run_lab([4], threshold=0)
        self.assertTrue(report["passed"])
        for r in report["results"][1:]:
            self.assertEqual({**r, "policy": "fixed_7"}, report["results"][1])
        high = simulate("dynamic", 80)
        self.assertTrue(high["all_ids_match"])
        self.assertGreater(high["batch_histogram_1_to_8"][-1], 0)
        self.assertLess(high["mean_drafted"], report["results"][1]["mean_drafted"])

    def test_invalid_controls_and_draws(self):
        for p in (-0.1, 1.1, True, float("nan")):
            with self.assertRaises(ValueError):
                prefix_scores([p])
        for policy, batch in [("unknown", 1), ("dynamic", 9), ("adaptive", 0)]:
            with self.assertRaises(ValueError):
                draft_limit(policy, batch)
        for rate in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                simulate("dynamic", rate)
        for draws, threshold in [([], 0.5), ([1], 0.5), ([0.2], float("nan"))]:
            with self.assertRaises(ValueError):
                greedy_step(0, HARD, draws, policy="adaptive", batch_size=1,
                            remaining=2, threshold=threshold)


if __name__ == "__main__":
    unittest.main()
