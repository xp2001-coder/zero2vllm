from unittest import TestCase

from zero2vllm.reference.maca_baseline import pairing, run_lab
from zero2vllm.reference.single_device import ROOT


class MacaTests(TestCase):
    def setUp(self):
        self.runtime = {"vllm": "0.22.0", "vllm_metax": "0.22.0",
                        "mcoplib": "0.4.7", "maca": "3.8.0.11"}

    def test_template(self):
        report = run_lab()
        self.assertEqual(report["release_check"]["decision"], "incomplete")
        self.assertEqual(report["execution"]["status"], "not_run")
        self.assertIn("maca", report["release_check"]["missing"])
        with self.assertRaises(ValueError):
            run_lab(mode="offline")

    def test_release_not_device(self):
        self.assertEqual(pairing(self.runtime)["decision"], "matches_release_row")

    def test_unknowns(self):
        for value in ("3.8.0.x", "3.8", "3.7.0.8", "3.8.0."):
            self.assertEqual(pairing(dict(self.runtime, maca=value))["decision"],
                             "check_release_row")
        self.assertEqual(pairing(dict(self.runtime, mcoplib="0.4.3"))["decision"], "check_release_row")

    def test_mismatched_and_unreviewed(self):
        self.assertEqual(pairing(dict(self.runtime, vllm="0.21.0"))["decision"], "plugin_mismatch")
        self.assertEqual(pairing(dict(self.runtime, vllm="0.23.0", vllm_metax="0.23.0"))["decision"],
                         "review_other_release")

    def test_wrong_template(self):
        with self.assertRaises(ValueError):
            run_lab(ROOT / "configs/platforms/cuda/a100.toml")

    def test_edited_wire(self):
        self.assertEqual(run_lab(fault="cut")["practice"]["summary"]["failed"], 1)
