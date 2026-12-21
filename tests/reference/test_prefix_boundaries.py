import unittest

from zero2vllm.reference import prefix_boundaries as lab


class PrefixBoundariesTests(unittest.TestCase):

    def test_boundary(self):
        rows = lab.run_lab()["cases"]
        self.assertEqual([rows[k]["skipped"] for k in ("before", "aligned", "after", "tail")],
                         [0, 4, 4, 8])

    def test_logits(self):
        for b in (1, 3, 7, 16):
            rows = lab.run_lab(b, 20)["cases"]
            self.assertEqual(rows["same_full"]["computed"], b)
            self.assertEqual(rows["same_plus_one"]["computed"], 1)
            for row in rows.values():
                self.assertEqual(row["output"], row["cold_output"])
                self.assertGreater(row["computed"], 0)

    def test_eviction(self):
        self.assertEqual(lab.run_lab()["pressure"][-1]["skipped"], 0)
        self.assertEqual(lab.run_lab(capacity=6)["pressure"][-1]["skipped"], 8)
        self.assertEqual(lab.run_lab(capacity=1)["cases"]["tail"]["skipped"], 4)

    def test_isolation(self):
        self.assertEqual(lab.run_lab()["cases"]["isolated"]["matched"], 0)
        store = lab.Archive(2, 4)
        store.request([1, 1, 2, 2, 3])
        self.assertEqual(store.request([9, 1, 2, 2, 3])["matched"], 0)

    def test_single_and_empty(self):
        store = lab.Archive(1, 2)
        store.request([1])
        self.assertEqual(store.request([1])["computed"], 1)
        with self.assertRaises(ValueError):
            store.request([])
        with self.assertRaises(ValueError):
            lab.run_lab(capacity=0)
