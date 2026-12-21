import unittest

from zero2vllm.reference import context_coverage as lab


class ContextCoverageTests(unittest.TestCase):

    def test_grid(self):
        rows = lab.run_lab()["grid"]
        self.assertEqual([r["visible_count"] for r in rows], [2, 1, 1, None])
        self.assertEqual(rows[-1]["status"], "over_budget")
        self.assertEqual([p["position"] for p in rows[1]["probes"]], [5, 29, 53])
        self.assertTrue(all(p["observed_exact_match"] is None for r in rows for p in r["probes"]))

    def test_window_boundary(self):
        self.assertEqual(lab.grid(64, 64, 64, 31)["visible_count"], 2)
        self.assertEqual(lab.grid(64, 64, 64, 30)["visible_count"], 1)
        self.assertEqual(lab.grid(64, 64, 64, 1)["visible_count"], 0)

    def test_admission(self):
        self.assertEqual(lab.grid(128, 127, 128, 128)["status"], "over_limit")
        self.assertEqual(lab.grid(128, 128, 128, 128)["visible_count"], 3)

    def test_sharing(self):
        rows = lab.row_budget(60)
        self.assertEqual(rows["kv_owner_rows"], 240)
        self.assertEqual(rows["fast_query_rows"], 242)
        self.assertEqual(lab.row_budget(60, selected=60)["fast_query_rows"], 360)

    def test_phase(self):
        self.assertEqual([p["radians"] for p in lab.run_lab()["phases"]], [4, 2.5, 1])
        self.assertEqual(lab.phase(0, 4, 1)["cosine"], 1)

    def test_invalid(self):
        for kwargs in (dict(window=0), dict(limit=-1), dict(slots=0)):
            with self.assertRaises(ValueError):
                lab.run_lab(**kwargs)
        with self.assertRaises(ValueError):
            lab.row_budget(12, shared=6)
