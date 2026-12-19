import json
import math
import unittest

from scripts.experiments.lesson1107 import run_lab
from zero2vllm.reference.decode_parallel import gqa_group, kv_budget, payload, trace


class DecodeParallelTests(unittest.TestCase):
    def test_history_and_current_are_separate(self):
        r = run_lab()
        self.assertEqual(r["positions"], [[0, 1, 4], [2, 3]])
        self.assertEqual(r["current_owner"], 0)
        self.assertAlmostEqual(r["head0_shards"][0]["output"], 10 / 3)
        self.assertAlmostEqual(r["head0_shards"][1]["lse"], math.log(6))
        self.assertAlmostEqual(r["wrong_mean_history"], 25 / 6)
        h = r["heads"][0]
        self.assertAlmostEqual(h["history_output"], 40 / 9)
        self.assertAlmostEqual(h["history_lse"], math.log(9))
        self.assertAlmostEqual(h["ag_rs"], 5)
        self.assertAlmostEqual(h["a2a"], 5)

    def test_asymmetric_probe_preserves_head_order(self):
        r = trace(history=6)
        self.assertEqual([h["owner"] for h in r["heads"]], [0, 0, 1, 1])
        self.assertAlmostEqual(r["heads"][0]["a2a"], 62 / 11)
        self.assertAlmostEqual(r["heads"][2]["ag_rs"], 6)
        self.assertEqual(len({round(h["dense"], 6) for h in r["heads"]}), 4)

    def test_empty_remote_is_neutral(self):
        r = trace(history=1, tp=8, dcp=4)
        self.assertEqual(r["head0_shards"][1:], [None] * 3)
        self.assertEqual([h["a2a"] for h in r["heads"]], [1.0] * 4)
        json.dumps(r, allow_nan=False)

    def test_both_collectives_against_dense(self):
        for tp, dcp in ((2, 1), (4, 1), (4, 2), (8, 2), (8, 4)):
            for interleave in (1, 2, 4):
                for length in (1, 3, 4, 5, 7, 8, 9, 23, 64):
                    r = trace(length, tp, dcp, interleave)
                    self.assertEqual(sorted(sum(r["positions"], [])), list(range(length)))
                    self.assertEqual(list(map(len, r["positions"])), r["cache_before_step"]["rows"])
                    for h in r["heads"]:
                        self.assertAlmostEqual(h["ag_rs"], h["dense"])
                        self.assertAlmostEqual(h["a2a"], h["dense"])

    def test_tp_reuse(self):
        self.assertEqual(gqa_group(8, 2).groups(5)["dcp"], [4, 5])
        self.assertEqual(gqa_group(8, 4).groups(5)["dcp"], [4, 5, 6, 7])
        self.assertEqual(gqa_group(8, 4).total, 8)

    def test_page_cliff(self):
        self.assertEqual(kv_budget(0, 2)["pages_per_rank"], 0)
        self.assertEqual(kv_budget(5, 2)["useful_bytes"], [49152, 32768])
        self.assertEqual(kv_budget(8, 2)["reserved_bytes_per_rank"], 65536)
        self.assertEqual(kv_budget(9, 2)["reserved_bytes_per_rank"], 131072)
        self.assertEqual(kv_budget(8192, 2)["useful_bytes"], [64 << 20] * 2)

    def test_payload(self):
        self.assertEqual(payload(1, 2)["total_per_path"], 0)
        p = payload(2, 2)
        self.assertEqual(p["packed_exchange"], p["lse_gather"] + p["output_rs"])
        self.assertEqual(p["total_per_path"], 1032)
        self.assertEqual(payload(4, 1, q_width=576, out_width=512)["q_gather"], 3456)
        self.assertEqual(payload(4, 1, q_width=576, out_width=512,
                                 replicate_q=True)["total_per_path"], 3084)

    def test_bad_layouts(self):
        for args in ((4, 4), (4, 3), (2, 2), (3, 1), (8, 0), (8, 2, 7, 2)):
            with self.assertRaises(ValueError):
                gqa_group(*args)
        for kwargs in (dict(history=0), dict(history=True), dict(interleave=3), dict(tp=1)):
            with self.assertRaises(ValueError):
                trace(**kwargs)
