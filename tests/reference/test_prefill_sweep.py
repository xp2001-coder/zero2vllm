import unittest

from zero2vllm.reference.prefill_sweep import effective_cap, run_lab, simulate


class TestPrefillSweep(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(effective_cap(16, 2, 1, False), 16)
        self.assertEqual(effective_cap(16, 0, 3, True), 16)
        self.assertEqual(effective_cap(16, 2, 3, True), 5)
        self.assertEqual(effective_cap(16, 2, 3, False), 2)

    def test_sweep(self):
        for partial in (1, 2):
            for case in run_lab(partial=partial)["cases"]:
                s = case["summary"]
                rows = case["timeline"]
                for i, expected in enumerate((48, 6)):
                    self.assertEqual(sum(r["chunks"].get(str(i), 0) for r in rows), expected)
                for r in rows:
                    self.assertLessEqual(len(r["chunks"]), partial)
                    self.assertLessEqual(max(r["chunks"].values()), r["cap"])
                    self.assertEqual(sum(r["chunks"].values()) + r["unused"] + 2, s["budget"])
                self.assertEqual(max(s["ttft"]), 12 * len(rows) + 108)

    def test_finish_and_interference(self):
        first = simulate([48, 6], 2, 16, 4, 1)
        second = simulate([48, 6], 2, 16, 4, 2)
        self.assertEqual(first["summary"]["ttft"], [240, 276])
        self.assertEqual(second["summary"]["ttft"], [252, 52])

    def test_partial_tail(self):
        rows = simulate([7], 2, 8, 0, 1)["timeline"]
        self.assertEqual([r["chunks"]["0"] for r in rows], [6, 1])

    def test_no_progress(self):
        with self.assertRaises(ValueError):
            simulate([5], 4, 4, 1, 1)
        with self.assertRaises(ValueError):
            run_lab(prompt=0)
