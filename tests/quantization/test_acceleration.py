import unittest

from scripts.experiments.lesson0914 import run_lab
from zero2vllm.quantization.acceleration import (
    capacity_sweep,
    phase_cost,
    startup_break_even,
    weight_storage_plan,
)


class AccelerationTests(unittest.TestCase):
    def test_phase_gains_depend_on_eligible_fraction_and_overhead(self):
        faster = phase_cost(4, 12, 2)
        self.assertEqual(faster["eligible_fraction"], 0.25)
        self.assertEqual(faster["candidate_ms"], 14)
        self.assertEqual(faster["latency_reduction_fraction"], 0.125)
        self.assertEqual(phase_cost(4, 12, 2, overhead_ms=2)["phase_speedup"], 1)
        self.assertLess(phase_cost(4, 12, 2, overhead_ms=3)["phase_speedup"], 1)

    def test_startup_equality_and_strict_gain_have_different_boundaries(self):
        exact = startup_break_even(4200, 1600, 1390)
        self.assertEqual(exact["min_requests_nonworse"], 20)
        self.assertEqual(exact["min_requests_strictly_faster"], 21)
        noninteger = startup_break_even(4201, 1600, 1390)
        self.assertEqual(noninteger["min_requests_nonworse"], 21)
        self.assertEqual(noninteger["min_requests_strictly_faster"], 21)
        self.assertIsNone(startup_break_even(4200, 1600, 1610)["min_requests_nonworse"])

    def test_storage_counts_subbyte_fields_and_checks_groups(self):
        plan = weight_storage_plan(9, 2, group_size=3)
        self.assertEqual(plan["code_bytes"], 5)
        self.assertEqual(plan["scale_bytes"], 6)
        self.assertEqual(plan["zero_point_bytes"], 2)
        self.assertEqual(plan["candidate_weight_bytes"], 17)
        with self.assertRaisesRegex(ValueError, "whole groups"):
            weight_storage_plan(10, 2, group_size=3)

    def test_capacity_budget_handoff_and_tie_break(self):
        plan = capacity_sweep(4, 1000, 150, 5000, 270, handoff_cap_rps=1)
        self.assertEqual(len(plan["candidates"]), 3)
        for split in plan["candidates"]:
            self.assertEqual(split["prefill_cards"] + split["decode_cards"], 4)
            self.assertEqual(split["bottlenecks"], ["handoff"])
        self.assertEqual(plan["best"]["prefill_cards"], 1)
        with self.assertRaisesRegex(ValueError, "two cards"):
            capacity_sweep(1, 1000, 150, 5000, 270)

    def test_shared_offered_cohort_can_have_lower_tpot_and_lower_goodput(self):
        report = run_lab()
        self.assertEqual(report["source_kind"], "synthetic")
        self.assertEqual(report["storage"]["kv_geometry"]["allocated_tokens_per_sequence"], 2064)
        self.assertEqual(report["storage"]["kv_payload_bytes"]["fp16_shared_by_baseline_and_w4a16"],
                         2_434_793_472)
        baseline, quantized = report["serving"]["runs"]
        self.assertEqual((baseline["offered"], quantized["offered"]), (8, 8))
        self.assertEqual((baseline["completed_rps"], quantized["completed_rps"]), (3.5, 3.5))
        self.assertEqual((baseline["goodput_rps"], quantized["goodput_rps"]), (3, 2))
        self.assertEqual(baseline["completed_request_percentiles"]["tpot_ms"]["p50"], 16)
        self.assertEqual(quantized["completed_request_percentiles"]["tpot_ms"]["p50"], 14)
        self.assertEqual(quantized["completed_request_percentiles"]["max_itl_ms"]["p99"], 35)
        self.assertEqual(quantized["status_counts"]["incomplete"], 1)
        self.assertEqual(quantized["observed_output_tokens_per_second"], 18.5)
        pd = report["pd_capacity"]
        self.assertEqual(pd["baseline"]["best"]["ceiling_rps"], 9)
        self.assertEqual(pd["quantized"]["best"]["ceiling_rps"], 10)
        self.assertEqual(pd["quantized_at_baseline_split"]["ceiling_rps"], 9)
        self.assertEqual(pd["quantized_with_handoff_limit"]["best"]["ceiling_rps"], 9.5)


if __name__ == "__main__":
    unittest.main()
