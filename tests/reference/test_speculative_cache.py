"""Exercise cache visibility independently of graph capacity and stale callbacks."""

from itertools import product
import unittest

from scripts.experiments.lesson1008 import run_lab
from zero2vllm.reference.speculative_cache import (
    PREFIX, TargetCache, cancel_and_reuse, predict, run_round,
)


class SpeculativeCacheTests(unittest.TestCase):
    def test_crossing_a_block_then_rewinding_to_its_start(self):
        example = run_round()
        self.assertEqual(predict(PREFIX), 0)
        self.assertEqual(example["target_choices"], [1, 3, 5, 6])
        self.assertEqual(example["output_ids"], [1, 3])
        self.assertEqual(example["slots_after_score"], [*PREFIX, 0, 1, 1, 0, None, None])
        self.assertEqual((example["written_length"], example["valid_length"],
                          example["context_length"]), (10, 8, 9))
        result = example["resume"]
        self.assertEqual(result["slots_after_write"], [*PREFIX, 0, 1, 3, 0, None, None])
        self.assertEqual((result["write_at"], result["next_id"]), (8, 7))
        self.assertEqual((result["wrong_write_at"], result["no_rewind_next_id"]), (10, 0))
        self.assertEqual(result["cleared_next_id"], result["next_id"])

    def test_every_three_digit_draft_and_verification_depth_matches_greedy(self):
        target = [1, 3, 7, 5, 1]
        for drafts in product(range(10), repeat=3):
            for depth in range(4):
                r = run_round(drafts, verified=depth)
                a = next((i for i in range(depth) if drafts[i] != target[i]), depth)
                self.assertEqual(r["output_ids"], target[:a + 1])
                self.assertEqual(r["written_length"], 7 + depth)
                self.assertEqual(r["valid_length"], 7 + a)
                self.assertEqual(r["resume"]["next_id"], target[a + 1])
                self.assertEqual(r["resume"]["cleared_next_id"], target[a + 1])

    def test_reserved_capacity_does_not_determine_accepted_length(self):
        for size, capacity in [(1, 10), (3, 12), (4, 12), (5, 10), (8, 16)]:
            report = run_lab(size)
            self.assertTrue(report["passed"])
            r = report["cases"]["verify_2"]
            self.assertEqual(r["capacity"], capacity)
            self.assertEqual((r["reserved_length"], r["written_length"], r["valid_length"]),
                             (10, 9, 8))
            self.assertEqual(r["resume"]["write_at"], 8)

    def test_no_draft_is_not_the_same_as_reserving_three_then_trimming_all(self):
        empty, trimmed = run_round([]), run_round(verified=0)
        self.assertEqual((empty["reserved_length"], trimmed["reserved_length"]), (7, 10))
        self.assertEqual((empty["capacity"], trimmed["capacity"]), (8, 12))
        for case in (empty, trimmed):
            self.assertEqual(case["output_ids"], [1])
            self.assertEqual(case["resume"]["next_id"], 3)

    def test_stop_inside_accepted_prefix_on_correction_or_bonus(self):
        for drafts, stop, expected in [
            ([1, 3, 7], 1, [1]), ([1, 3, 7], 3, [1, 3]),
            ([1, 1, 0], 3, [1, 3]), ([1, 3, 7], 5, [1, 3, 7, 5]),
        ]:
            r = run_round(drafts, stop_id=stop)
            self.assertTrue(r["stopped"])
            self.assertEqual(r["output_ids"], expected)
            self.assertEqual(r["valid_length"], 0)
            self.assertIsNone(r["resume"])
        self.assertFalse(run_round(stop_id=0)["stopped"])  # 0 occurs in a rejected suffix only.

    def test_late_host_callback_and_stale_output_rows(self):
        reused = cancel_and_reuse()
        self.assertEqual(reused["buffer_after_reuse"], [5, 1, 5, 6])
        self.assertEqual(reused["new_rows"], [5, 1])
        self.assertFalse(reused["late_rollback_applied"])
        self.assertEqual(reused["valid_after_callback"], 9)
        self.assertEqual((reused["next_id"], reused["unguarded_next_id"]), (3, 7))

    def test_callbacks_cannot_reactivate_released_slots(self):
        cache = TargetCache()
        old = cache.bind(PREFIX)
        with self.assertRaises(RuntimeError):
            cache.bind([0])
        cache.release()
        self.assertFalse(cache.rewind(old, 1))
        with self.assertRaises(RuntimeError):
            cache.score([0])
        new = cache.bind([2])
        self.assertFalse(cache.rewind(old, 0))
        self.assertEqual(cache.score([0]), [4])
        self.assertTrue(cache.rewind(new, 1))
        self.assertEqual(cache.score([3]), [7])

    def test_invalid_bounds_do_not_write_part_of_a_batch(self):
        cache = TargetCache()
        owner = cache.bind(PREFIX)
        for inputs in ([], [0] * 5, [0, 10], [True], [-1]):
            with self.assertRaises(ValueError):
                cache.score(inputs)
        self.assertEqual(cache.valid, len(PREFIX))
        self.assertEqual(cache.rows, [None] * 4)
        for length in (-1, len(PREFIX) + 1):
            with self.assertRaises(ValueError):
                cache.rewind(owner, length)
        for kwargs in ({"verified": -1}, {"verified": 4}, {"drafts": [1] * 4},
                       {"stop_id": 10}, {"block_size": 0}):
            with self.assertRaises(ValueError):
                run_round(**kwargs)


if __name__ == "__main__":
    unittest.main()
