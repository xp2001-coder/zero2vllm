import math
import unittest

from scripts.experiments.lesson1108 import run_lab
from zero2vllm.reference.sequence_parallel import pipeline, simulate


class SequenceParallelTests(unittest.TestCase):
    def test_row_order_and_wrong_residual(self):
        report = run_lab()
        self.assertEqual(report["row_ids_by_rank"], [[0, 1, 2], [3, 4, None]])
        dense = report["dense"]
        self.assertEqual(dense["first_row_partials"], [[3, 0], [0, 4]])
        self.assertEqual(dense["sums_by_rank"][1], [[12, 10], [15, 12], [0, 0]])
        self.assertEqual(dense["max_abs_error"], 0)
        self.assertAlmostEqual(dense["wrong_residual_max_abs_error"], 0.2359439)
        for i, row in enumerate(dense["norm_after_gather"]):
            x, y = 3 * i + 4, 4 * i + 4
            rms = math.sqrt((x ** 2 + y ** 2) / 2 + 1)
            self.assertAlmostEqual(row[0], x / rms)
            self.assertAlmostEqual(row[1], y / rms)

    def test_padded_ring_payload(self):
        report = simulate()
        self.assertEqual(report["norm_input_bytes_per_rank"], {"replicated": 24, "sharded": 12})
        self.assertEqual(report["ring_send_bytes_per_rank"],
                         {"all_reduce": 24, "reduce_scatter": 12, "all_gather": 12})
        wide = simulate(element_bytes=4)
        self.assertEqual(wide["ring_send_bytes_per_rank"]["all_reduce"], 48)
        self.assertEqual(wide["dense"], report["dense"])

    def test_gather_does_not_remove_padding(self):
        moe = run_lab()["moe"]
        self.assertEqual(moe["replicated_real_rows"], 10)
        self.assertEqual(moe["chunked_real_rows"], 5)
        self.assertEqual(moe["gathered_before_trim"][-1], [10, 0])
        self.assertEqual(moe["restored"], [[1, 25], [2, 24], [13, 3], [14, 2], [15, 1]])

    def test_more_ranks_than_tokens(self):
        r = run_lab(tokens=1, tp=4)
        self.assertEqual(r["row_ids_by_rank"], [[0], [None], [None], [None]])
        self.assertEqual(r["moe"]["chunked_rows_including_pad"], 4)
        self.assertEqual(r["moe"]["restored"], [[11, 1]])
        self.assertEqual(r["dense"]["wrong_residual_max_abs_error"], 0)

    def test_single_rank(self):
        r = run_lab(tp=1)
        self.assertEqual(r["dense"]["wrong_residual_max_abs_error"], 0)
        self.assertEqual(r["ring_send_bytes_per_rank"]["all_reduce"], 0)
        self.assertEqual(r["moe"]["restored"], r["moe"]["gathered_before_trim"])

    def test_rank_sweep(self):
        for tp in range(1, 7):
            for tokens in range(1, 19):
                report = run_lab(tp=tp, tokens=tokens)
                width = (tokens + tp - 1) // tp
                self.assertEqual(report["padded_rows"], width * tp)
                ranks = report["row_ids_by_rank"]
                self.assertEqual(len(ranks), tp)
                self.assertEqual([len(rows) for rows in ranks], [width] * tp)
                for i in range(tokens):
                    self.assertEqual(ranks[i // width][i % width], i)
                expected = 4 * width * (tp - 1)
                self.assertEqual(report["ring_send_bytes_per_rank"]["all_gather"], expected)

    def test_critical_path_and_setup_cost(self):
        result = pipeline()
        self.assertEqual(result["trace"][1], {"transfer": [5, 8], "gemm": [10, 15]})
        self.assertEqual((result["serial_ticks"], result["pipeline_ticks"]), (32, 25))
        self.assertEqual(pipeline(overhead=9)["saved_ticks"], 0)
        self.assertEqual(pipeline(overhead=10)["saved_ticks"], -1)
        self.assertEqual(pipeline(tiles=1)["saved_ticks"], -2)
        slow_comm = pipeline(comm=5, gemm=3)
        self.assertEqual(slow_comm["trace"][1]["gemm"], [12, 15])
        self.assertEqual(slow_comm["pipeline_ticks"], 25)

    def test_invalid_dimensions(self):
        for kwargs in (dict(tokens=0), dict(tp=True), dict(tp=33), dict(tokens=513),
                       dict(element_bytes=0), dict(tiles=0), dict(tiles=129), dict(gemm=0),
                       dict(comm=-1), dict(overhead=-1), dict(overhead=False)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                simulate(**kwargs)
