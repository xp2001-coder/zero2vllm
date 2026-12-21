import unittest

from zero2vllm.reference import hybrid_pages as lab


class HybridPagesTests(unittest.TestCase):

    def test_default_ranges(self):
        result = lab.run_lab()
        self.assertEqual(result["page_bytes"], 48)
        self.assertEqual(result["allocated"], 336)
        self.assertEqual(result["live"], 188)
        swa = result["groups"][1]
        self.assertEqual(swa["interval"], [10, 14])
        self.assertEqual(swa["logical_or_checkpoint"], [2, 3])
        self.assertEqual(swa["physical"], [4, 5])

    def test_empty_and_full_window(self):
        self.assertEqual(lab.run_lab(window=1)["groups"][1]["physical"], [])
        self.assertEqual(lab.run_lab(window=30)["groups"][1]["live"], 168)
        self.assertEqual(lab.pages_for(1, 1, 4), [])

    def test_accounting(self):
        for n in range(1, 25):
            for b in (1, 4, 7, 16):
                r = lab.run_lab(n, b)
                self.assertEqual(r["page_bytes"] % 16, 0)
                for g in r["groups"]:
                    self.assertEqual(g["live"] + g["slack"] + g["padding"], g["allocated"])

    def test_not_minimum(self):
        report = lab.run_lab()
        self.assertEqual(report["joint"]["hit"], 4)
        self.assertEqual([s["after"] for s in report["joint"]["steps"]], [8, 4])
        for limit in range(14):
            sets = [set(v) for v in report["recovery"].values()]
            expected = max(x for x in set.intersection(*sets) if x <= limit)
            self.assertEqual(lab.joint_hit(limit, report["recovery"])["hit"], expected)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            lab.joint_hit(9, {"state": [1]})
        with self.assertRaises(ValueError):
            lab.run_lab(block=0)
