import unittest

from scripts.experiments.lesson1204 import run_lab
from zero2vllm.reference.moe_transport import simulate


class MoETransportTests(unittest.TestCase):
    def test_zero_partial_keeps_its_row(self):
        trace = run_lab()["one_batch"]
        self.assertEqual(trace["partials"], [[0.75, 3, 0.75, 3], [0.75, 0, 6.75, 3]])
        self.assertEqual(trace["reduce_scatter"], [[1.5, 3], [7.5, 6]])
        self.assertEqual(trace["wrong_compaction"], [1.5, 9.75, 3.75, 3])

    def test_send_bytes_include_return_direction_only_once(self):
        data = simulate()["traffic"]
        self.assertEqual(data["ag_rs"]["total_bytes"], 65536)
        self.assertEqual(data["per_rank"]["total_bytes"], 49152)
        self.assertEqual(data["per_rank"]["dispatch_bytes"], [8192, 16384])
        self.assertEqual(data["per_rank"]["combine_bytes"], [16384, 8192])
        self.assertEqual(data["ag_rs"]["peak_bytes_by_phase"], data["per_rank"]["peak_bytes_by_phase"])

    def test_two_experts_share_a_row_in_each_direction(self):
        result = run_lab(placement="round_robin")
        data = result["traffic"]
        self.assertEqual(data["per_expert"]["dispatch_rows"], [1, 4])
        self.assertEqual(data["per_rank"]["dispatch_rows"], [1, 2])
        self.assertEqual(data["per_expert"]["total_bytes"], 81920)
        self.assertEqual(result["one_batch"]["remote_packets"][1],
                         {"token": 2, "src": 1, "dst": 0, "experts": [2, 0], "return_value": 7.5})

    def test_empty_origin_can_still_compute(self):
        result = run_lab(split=0)
        self.assertEqual(result["one_batch"]["reduce_scatter"], [[], [1.5, 3, 7.5, 6]])
        self.assertEqual(result["traffic"]["per_rank"]["dispatch_rows"], [0, 4])
        self.assertEqual(result["traffic"]["per_rank"]["combine_bytes"], [32768, 0])

    def test_all_source_splits_keep_complete_output_and_count_only_crossings(self):
        for split in range(5):
            for placement in ("linear", "round_robin"):
                result = run_lab(placement=placement, split=split)
                self.assertEqual(result["one_batch"]["by_destination"], [1.5, 3, 7.5, 6])
                data = result["traffic"]
                for rank in (0, 1):
                    distinct = data["per_rank"]["dispatch_rows"][rank]
                    self.assertLessEqual(distinct, data["ag_rs"]["dispatch_rows"][rank])
                    self.assertLessEqual(distinct, data["per_expert"]["dispatch_rows"][rank])

    def test_break_even_for_a_single_batched_exchange(self):
        for copies, expected in ((1, (6, 16.5)), (8, (20, 20)), (16, (36, 24))):
            model = simulate(copies=copies)["per_rank_model"]
            self.assertEqual((model["low_startup"]["total_us"], model["high_rate"]["total_us"]),
                             expected)

    def test_link_cap_can_eliminate_rate_advantage(self):
        model = simulate(copies=16, cap_kib_us=16)["per_rank_model"]
        self.assertEqual(model["low_startup"]["total_us"], 36)
        self.assertEqual(model["high_rate"]["total_us"], 48)

    def test_payload_scale_tail_and_unchanged_combine(self):
        result = simulate(dispatch="int8")
        self.assertEqual(result["row_bytes"], {"dispatch": 4160, "combine": 8192})
        self.assertEqual(result["traffic"]["per_rank"]["total_bytes"], 37056)
        self.assertEqual(simulate(dispatch="int8", hidden=129)["row_bytes"]["dispatch"], 133)
        self.assertEqual(result["one_batch"], simulate()["one_batch"])

    def test_invalid_params(self):
        for kwargs in (dict(split=-1), dict(split=5), dict(hidden=0), dict(copies=True),
                       dict(cap_kib_us=0), dict(placement="unknown"), dict(dispatch="fp8")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                simulate(**kwargs)
