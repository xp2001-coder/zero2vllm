import unittest
from unittest.mock import patch

from zero2vllm.reference.readiness import run_lab


class ReadinessTests(unittest.TestCase):
    def test_cpu(self):
        cpu = run_lab()["cpu"]
        self.assertEqual((cpu["full_positions"], cpu["cached_positions"]), (12, 5))
        self.assertEqual(len(cpu["output"]), 3)

    def test_first_token(self):
        row = run_lab(tokens=1)["cpu"]
        self.assertEqual(row["cached_positions"], row["full_positions"])

    def test_profiles_are_not_device_runs(self):
        for route, name in (("cuda", "runtime.cuda"), ("maca", "runtime.mcoplib")):
            row = run_lab(route)
            self.assertIn(name, row["template"]["missing"])
            self.assertEqual(set(row["gpu"].values()), {"not_run"})

    def test_optional_inventory(self):
        with patch("zero2vllm.reference.readiness.collect_environment",
                   return_value={"packages": {"torch": "present"}}):
            self.assertNotIn("environment", run_lab())
            row = run_lab(inventory=True)
            self.assertIn("packages", row["environment"])
            self.assertEqual(row["gpu"]["cuda"], "not_run")

    def test_limits(self):
        for value in (True, 0, 13, -1):
            with self.assertRaises(ValueError):
                run_lab(tokens=value)
        with self.assertRaises(ValueError):
            run_lab("unknown")
