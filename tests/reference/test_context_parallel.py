"""Numerical and ownership invariants for lesson 11.5."""

from itertools import permutations
import json
import math
from pathlib import Path
import unittest

from scripts.experiments.lesson1105 import run_lab
from zero2vllm.reference.context_parallel import Partial, block, compare_paths, partition


class PartialTests(unittest.TestCase):
    def test_merge_rescales_both_sums_and_is_order_independent(self):
        pieces = [
            block([1000, 1000], [0, 2]),
            block([1000 + math.log(3)] * 2, [4, 6]),
            block([1000], [8]),
        ]
        for a, b, c in permutations(pieces):
            for merged in (a.merge(b).merge(c), a.merge(b.merge(c))):
                self.assertAlmostEqual(merged.output, 40 / 9, places=11)
                self.assertAlmostEqual(merged.lse, 1000 + math.log(9), places=11)

    def test_fully_masked_block_is_identity(self):
        empty = block([], [])
        valid = block([-1000], [-7])
        self.assertEqual(empty.merge(valid), valid)
        self.assertEqual(valid.merge(empty), valid)
        self.assertEqual(empty.merge(empty), Partial())
        self.assertEqual(empty.lse, -math.inf)
        with self.assertRaises(ValueError):
            _ = empty.output

    def test_rejects_nonfinite_or_misaligned_visible_inputs(self):
        for scores, values in (([math.inf], [1]), ([0], [math.nan]), ([0, 2], [1])):
            with self.assertRaises(ValueError):
                block(scores, values)


class ContextParallelTests(unittest.TestCase):
    def test_last_row_alone_misses_wrong_average(self):
        data = run_lab()
        self.assertTrue(all(data["checks"].values()))
        self.assertEqual(data["mismatch_rows"]["local_only"], [2, 3, 4, 5])
        self.assertEqual(data["mismatch_rows"]["unweighted"], [2, 3, 4])
        self.assertEqual(data["unweighted"][5], data["dense"][5])
        self.assertAlmostEqual(data["dense"][4], 40 / 9)
        self.assertAlmostEqual(data["unweighted"][4], 14 / 3)
        self.assertEqual(data["local_only"][4], 8)
        self.assertEqual([r["visible_pairs"] for r in data["ranks"]], [3, 7, 11])
        steps = data["probe_trace"]
        self.assertEqual([s["visible"] for s in steps], [[4], [2, 3], [0, 1]])
        self.assertAlmostEqual(steps[1]["running_output"], 38 / 7)
        self.assertAlmostEqual(steps[-1]["running_lse"], math.log(9))

    def test_uneven_shards_and_empty_future_step(self):
        data = run_lab(7, 3, 3)
        self.assertEqual(partition(7, 3), [range(3), range(3, 5), range(5, 7)])
        self.assertEqual([r["send_kv_rows"] for r in data["ranks"]], [5, 5, 4])
        self.assertEqual([r["recv_kv_rows"] for r in data["ranks"]], [4, 5, 5])
        steps = data["probe_trace"]
        self.assertEqual(steps[-1]["visible"], [])
        self.assertIsNone(steps[-1]["block_lse"])
        self.assertEqual(steps[-1]["running_output"], steps[-2]["running_output"])
        json.dumps(data, allow_nan=False)

    def test_future_perturbation_and_nonuniform_queries(self):
        q, k, v = [1, 0, -2, 3], [2, 4, 3, 1], [-1, 6, 7, 8]
        for ranks in range(1, 5):
            orig = compare_paths(q, k, v, ranks, 2)
            changed = compare_paths(q, [2, 4, 3, 999], [-1, 6, 7, 20], ranks, 2)
            for path in ("ring", "all_gather", "dense"):
                self.assertEqual(orig[path][:3], changed[path][:3])
                self.assertNotEqual(orig[path][3], changed[path][3])
                for a, b in zip(orig[path], orig["dense"], strict=True):
                    self.assertAlmostEqual(a, b)

    def test_every_row_is_covered_once_even_for_one_rank(self):
        for n in range(1, 9):
            for ranks in range(1, n + 1):
                for query in range(n):
                    self.assertTrue(all(run_lab(n, ranks, query)["checks"].values()))
        self.assertEqual(run_lab(1, 1)["ranks"][0]["send_kv_rows"], 0)

    def test_invalid_inputs(self):
        for args in ((0, 1), (513, 1), (4, 0), (4, True), (2, 3), (2, 1, -1), (2, 1, 2)):
            with self.assertRaises(ValueError):
                run_lab(*args)
        with self.assertRaises(ValueError):
            compare_paths([1], [], [1], 1, 0)

    def test_published_summary_replays(self):
        sample = Path(__file__).resolve().parents[2] / (
            "docs/chapters/part-11-parallelism/05-context-parallelism-concepts/"
            "results/cpu-summary.json"
        )
        self.assertEqual(json.loads(sample.read_bytes()), run_lab())
