from pathlib import Path
import unittest

from zero2vllm.reference.baseline_comparison import compare, example_pair, first_difference, numeric, run_lab
from zero2vllm.reference.single_device import valid_ids
from zero2vllm.reference.cuda_baseline import run_lab as cuda
from zero2vllm.reference.maca_baseline import run_lab as maca


class CompareTests(unittest.TestCase):
    def test_inconsistent_evidence_cannot_produce_rates(self):
        for field in ("missing", "failed", "miscount", "prompt", "unconfigured", "settings"):
            left, right = example_pair()
            run = right["execution"]
            if field == "missing":
                del run["warmup"]
            elif field == "failed":
                run["warmup"]["error"] = "timeout"
            elif field == "miscount":
                run["summary"]["failed"] = 1
            elif field == "prompt":
                run["warmup"]["prompt_ids"] = [11]
            elif field == "unconfigured":
                right["configuration"]["configuration_complete"] = False
            else:
                for report in left, right:
                    del report["workload"]["concurrency"]
            with self.subTest(field=field):
                self.assertIsNone(compare(left, right)["output_tokens_per_second"])

    def test_id_contract(self):
        self.assertTrue(valid_ids([0, 1]))
        for broken in (None, [], [1, True], [0, -1], "123", [3.0]):
            self.assertFalse(valid_ids(broken))

    def test_rates_only_when_aligned(self):
        for key, row in run_lab()["cases"].items():
            if key == "aligned":
                self.assertEqual(row["output_tokens_per_second"], {"cuda": 150, "maca": 150})
            else:
                self.assertIsNone(row["output_tokens_per_second"])

    def test_first_different_position(self):
        cases = run_lab()["cases"]
        self.assertEqual(cases["output"]["mismatches"][0]["first_position"], 1)
        self.assertEqual(cases["prompt"]["mismatches"][0]["first_position"], 2)
        self.assertIsNone(first_difference([3], [3]))
        self.assertEqual(first_difference([], [1]), 0)

    def test_plans_blocked(self):
        record = compare(cuda(), maca())
        self.assertIn("cuda:wrong_target_or_plan", record["blockers"])
        self.assertFalse(record["output_tokens_per_second"])

    def test_failed_measurement(self):
        cases = run_lab()["cases"]
        self.assertEqual(cases["failed"]["failures"][0]["error"], "timeout")
        self.assertEqual(cases["weight"]["blockers"], ["model.revision"])

    def test_tie_sensitivity(self):
        row = run_lab()["logit_example"]
        self.assertFalse(row["outside"])
        self.assertEqual(row["argmax"], [2, 1])
        self.assertEqual(run_lab(atol=0)["logit_example"]["outside"], [0])

    def test_limits(self):
        for bad in [float("inf"), -1, float("nan")]:
            with self.assertRaises(ValueError):
                numeric([0], [1], bad, 0)
        with self.assertRaises(ValueError):
            run_lab(Path("only-one.json"))
        with self.assertRaises(ValueError):
            numeric([1, 2], [3], 0, 0)
