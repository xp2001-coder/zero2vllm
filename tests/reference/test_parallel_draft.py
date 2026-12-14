from itertools import product
import unittest

from scripts.experiments.lesson1006 import BASE, BIAS, alternate, run_lab
from zero2vllm.reference.parallel_draft import greedy_round, propose_block


class ParallelDraftTests(unittest.TestCase):
    def test_first_bias_reads_anchor_then_each_bias_reads_last_draft(self):
        self.assertEqual(propose_block(BASE, 0)["draft_ids"], [1, 1, 0])
        self.assertEqual(propose_block(BASE, 0, BIAS), {
            "effective_logits": [[0, 7], [3, 1], [2, 3]], "draft_ids": [1, 0, 1],
        })
        self.assertEqual(propose_block(BASE, 1, BIAS)["effective_logits"][0], [3, 4])
        self.assertEqual(BASE, [[0, 4], [0, 1], [2, 0]])

    def test_rejection_invalidates_a_later_matching_row(self):
        block = greedy_round(alternate, [0], BASE)
        self.assertEqual(block["target_choices"], [1, 0, 0, 1])
        self.assertEqual(block["draft_ids"][2], block["target_choices"][2])
        trace = block["verification"]
        self.assertEqual(trace["new_token_ids"], [1, 0])
        self.assertEqual(trace["unchecked_draft_tokens"], 1)
        self.assertEqual(trace["fallback_token_id"], 0)
        self.assertEqual(alternate((0, *trace["new_token_ids"])), 1)

    def test_output_cap_suppresses_bonus(self):
        full = greedy_round(alternate, [0], BASE, BIAS)["verification"]
        self.assertEqual(full["bonus_token_id"], 0)
        for limit in range(4):
            limited = greedy_round(alternate, [0], BASE, BIAS, max_tokens=limit)["verification"]
            self.assertEqual(limited["new_token_ids"], [1, 0, 1][:limit])
            self.assertIsNone(limited["bonus_token_id"])

    def test_all_three_bit_drafts_against_all_binary_transition_rules(self):
        for anchor, transitions, ids in product((0, 1), product((0, 1), repeat=2),
                                                product((0, 1), repeat=3)):
            def target(prefix):
                return transitions[prefix[-1]]

            logits = [[1 - token, token] for token in ids]
            trace = greedy_round(target, [anchor], logits)["verification"]
            baseline = [anchor]
            for _ in range(4):
                baseline.append(target(baseline))
            matches = next((j for j in range(3) if ids[j] != baseline[j + 1]), 3)
            self.assertEqual(trace["accepted_draft_tokens"], matches)
            self.assertEqual(trace["new_token_ids"], baseline[1:matches + 2])

    def test_equal_outputs_do_not_imply_equal_verification_work(self):
        report = run_lab()
        self.assertTrue(report["passed"])
        for case, expected_ids, expected_rows in (
            ("alternate", [1, 0, 1, 0], [7, 4]),
            ("repeat", [1, 1, 1, 1], [6, 7]),
        ):
            for mode, rows in zip(("independent", "markov"), expected_rows, strict=True):
                run = report["cases"][case][mode]
                self.assertEqual(run["output_ids"], expected_ids)
                self.assertEqual(run["target_rows"], rows)
        last = report["cases"]["alternate"]["independent"]["positions"][2]
        self.assertEqual((last["proposed"], last["reached"]), (1, 0))
        self.assertIsNone(last["accepted_per_reached"])

    def test_ties_and_invalid_input(self):
        self.assertEqual(propose_block([[1, 1]], 0)["draft_ids"], [0])
        for logits, anchor, bias in (
            ([], 0, None), ([[]], 0, None), (BASE, -1, None), (BASE, True, None),
            ([[1, 0], [0]], 0, None), ([[float("nan"), 0]], 0, None),
            (BASE, 0, [[0, 1]]), (BASE, 1, [[0], [0, 0]]),
        ):
            with self.assertRaises(ValueError):
                propose_block(logits, anchor, bias)
        with self.assertRaises(ValueError):
            greedy_round(alternate, [], BASE)
        with self.assertRaises(ValueError):
            greedy_round(lambda prefix: 2, [0], BASE)


if __name__ == "__main__":
    unittest.main()
