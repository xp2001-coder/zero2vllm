import unittest

from zero2vllm.reference.pd_surface import holdout, lookup, teaching_sweep


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.s = teaching_sweep()

    def test_checked_rates_and_repeat_counts(self):
        data = lookup(self.s)
        self.assertEqual([v["capacity_rps"] for v in data["stages"].values()], [10, 2])
        self.assertEqual(sum(len(p["trials"]) for stage in data["stages"].values()
                             for p in stage["points"]), 28)
        self.assertIn("too_few_repeats", data["stages"]["P"]["points"][-1]["reasons"])

    def test_different_tail_population(self):
        point = lookup(self.s)["stages"]["D"]["points"][3]
        last = point["trials"][2]
        self.assertEqual(last["completed_latency_ms"]["step_ms"]["p95"], 2.25 + 4 / 126)
        self.assertEqual(last["completed_latency_ms"]["stall_ms"]["p95"], 3)
        self.assertEqual(last["qualified"], 46)
        self.assertIsNone(point["usable_rps"])
        self.assertEqual(lookup(self.s, stall_ms=7)["stages"]["D"]["capacity_rps"], 2.5)

    def test_qref_never_selects(self):
        self.s.pop("scan_reference_rps")
        self.assertEqual(lookup(self.s)["stages"]["P"]["capacity_rps"], 10)
        self.assertEqual(lookup(self.s, first_ms=60)["stages"]["P"]["capacity_rps"], 8)
        self.assertIsNone(lookup(self.s, first_ms=1)["stages"]["P"]["capacity_rps"])

    def test_status_population(self):
        last = lookup(self.s)["stages"]["D"]["points"][-1]["trials"][0]
        self.assertEqual(last["statuses"], dict(timeout=1, rejected=1, error=1, completed=57))
        self.assertEqual(last["offered"], 60)

    def test_partial_failures_reduce_floor(self):
        r = self.s["trials"][6]["record"]["requests"][0]
        r.update(status="timeout", token_times_ms=[])
        self.assertEqual(lookup(self.s)["stages"]["P"]["capacity_rps"], 199 / 20)

    def test_projection_requires_compatible_slice(self):
        self.s["trials"][0]["record"]["identity"]["gpu"] = "other"
        with self.assertRaisesRegex(ValueError, "mixed identity"):
            lookup(self.s)

    def test_cross_phase_mismatch(self):
        for row in self.s["trials"]:
            if row["record"]["phase"] == "decode_fake":
                row["record"]["identity"]["model_revision"] = "different"
        with self.assertRaisesRegex(ValueError, "incompatible stages"):
            lookup(self.s)

    def test_id_and_provenance_cannot_repeat(self):
        self.s["trials"].append(self.s["trials"][0])
        with self.assertRaisesRegex(ValueError, "duplicate attempt"):
            lookup(self.s)
        self.s["trials"][-1] = dict(self.s["trials"][0], attempt_id="other")
        with self.assertRaisesRegex(ValueError, "provenance"):
            lookup(self.s)

    def test_mislabelled_rate(self):
        self.s["trials"][0]["record"]["load"]["request_rate_rps"] = 20
        point = lookup(self.s)["stages"]["P"]["points"][-1]
        self.assertIn("plan_gap_mismatch", point["reasons"])
        self.assertIn("sent_window_rps", point["reasons"])

    def test_saturation_and_invalid_contract(self):
        with self.assertRaises(ValueError):
            lookup(self.s, step_ms=float("nan"))
        self.s["trials"][0]["record"]["load"]["request_rate_rps"] = None
        with self.assertRaisesRegex(ValueError, "saturation"):
            lookup(self.s)

    def test_holdout_is_not_extrapolation(self):
        curve = {6: 36, 8: 44, 10: 64}
        self.assertEqual(holdout(curve, 8)["residual"], -6)
        for bad in (6, 10, 12, 7):
            with self.assertRaises(ValueError):
                holdout(curve, bad)
