import math
import unittest

from scripts.experiments.lesson1203 import run_lab
from zero2vllm.reference.moe_kernel import EVENTS, quantize, simulate, summarize


class MoEKernelTests(unittest.TestCase):
    def test_alignment_and_empty_expert(self):
        lab = run_lab()
        self.assertEqual(lab["counts"], [4, 1, 3, 0])
        self.assertEqual(lab["aligned_ids"], [0, 2, 5, 6, 3, 8, 1, 4, 7, 8])
        self.assertEqual(lab["block_experts"], [0, 0, 1, 2, 2])
        self.assertEqual(lab["batched_ids"][3], [8] * 4)
        self.assertEqual((lab["aligned_slots"], lab["batched_slots"]), (10, 16))

    def test_hand_computed_gate(self):
        first = simulate()["original"][0]
        self.assertAlmostEqual(first[0], 2.5 / (1 + math.exp(-1)))
        self.assertAlmostEqual(first[1], 0.5 / (1 + math.exp(-1)))

    def test_ties_to_even_and_zero_scale_guard(self):
        self.assertEqual(quantize((1, 2)), ([64, 127], 2 / 127))
        self.assertEqual(quantize((4, 1)), ([127, 32], 4 / 127))
        self.assertEqual(quantize((0, 0)), ([0, 0], 1.0))

    def test_two_different_bugs_preserve_shape(self):
        errors = run_lab()["max_abs_error"]
        self.assertAlmostEqual(errors["qdq_vs_original"], 0.03092957)
        self.assertAlmostEqual(errors["swapped_scales_vs_qdq"], 21.35480073)
        self.assertAlmostEqual(errors["twice_weighted_vs_qdq"], 7.37670201)

    def test_padding_never_changes_the_result(self):
        ref = simulate()["qdq_direct"]
        for block in (1, 2, 3, 4, 8, 128):
            for capacity in (4, 5, 128):
                with self.subTest(block=block, capacity=capacity):
                    lab = run_lab(block, capacity)
                    self.assertEqual(lab["aligned"], ref)
                    self.assertEqual(lab["batched"], ref)
                    self.assertEqual(lab["aligned_slots"],
                                     sum(math.ceil(n / block) * block for n in (4, 1, 3)))
                    ids = [p for p in lab["aligned_ids"] if p != 8]
                    self.assertEqual(sorted(ids), list(range(8)))
                    self.assertEqual(lab["batched_slots"], 4 * capacity)

    def test_reject_capacity_overflow_and_bad_dimensions(self):
        for size in (False, 0, 1.5, 129):
            with self.assertRaises(ValueError):
                simulate(block=size)
            with self.assertRaises(ValueError):
                simulate(capacity=size)
        with self.assertRaisesRegex(ValueError, "busiest expert"):
            simulate(capacity=3)

    def test_one_clock_timeline(self):
        result = summarize(EVENTS)
        self.assertEqual(result["by_category"],
                         dict(route=2, comm=13, gemm=12, act=2, fused=0))
        self.assertEqual(result["window"], 24)
        self.assertEqual(result["busy_union"], 23)
        self.assertEqual(result["gap"], 1)
        self.assertEqual(result["extra_counted"], 6)

    def test_nested_unsorted_and_triple_overlap(self):
        result = summarize([["comm", 12, 15], ["gemm", 10, 20], ["fused", 12, 15],
                            ["gemm", 11, 16], ["comm", 15, 16]])
        self.assertEqual(result["by_category"]["gemm"], 10)
        self.assertEqual(result["busy_union"], 10)
        self.assertEqual(result["extra_counted"], 7)

    def test_custom_trace_does_not_change_numerics(self):
        lab = run_lab(events=[["fused", 5, 8]])
        self.assertEqual(lab["timeline_source"], "user intervals")
        self.assertEqual(lab["timeline"]["by_category"]["gemm"], 0)
        self.assertEqual(lab["timeline"]["window"], 3)
        self.assertEqual(lab["batched"], simulate()["qdq_direct"])

    def test_reject_invalid_timeline(self):
        for trace in ([], None, [1], [["gemm", 1]], [["route", 2, 2]],
                      [["comm", -1, 3]], [["act", True, 3]], [["x", 0, 1]]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                summarize(trace)
