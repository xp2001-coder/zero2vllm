import unittest

from zero2vllm.reference import paged_layout as lab


class PagedLayoutTests(unittest.TestCase):

    def test_wrap_and_nonmonotone_table(self):
        self.assertEqual([lab.locate(i, [7, 2], 4)["slot"] for i in (3, 4, 6)], [31, 8, 10])

    def test_boundaries(self):
        for pos in (-1, 4):
            with self.assertRaises(ValueError):
                lab.locate(pos, [1], 4)
        with self.assertRaises(ValueError):
            lab.locate(0, [-1], 4)

    def test_tail_accounting(self):
        for block in range(1, 18):
            row = lab.footprint([3, 8, 9, 14], block)
            self.assertEqual(row["slots"], 34 + sum(row["tails"]))
            self.assertLess(max(row["tails"]), block)
        self.assertEqual(lab.footprint([8], 4)["waste_bytes"], 0)

    def test_strides_cover_every_byte(self):
        from itertools import product
        from math import prod

        dims = lab.SHAPE
        for layout in lab.LAYOUTS:
            steps = lab.strides(layout, dims)
            reached = {lab.address(dict(zip(dims, point)), steps)
                       for point in product(*(range(s) for s in dims.values()))}
            self.assertEqual(reached, set(range(prod(dims.values()))))

    def test_round_trip(self):
        rows = lab.run_lab()["layouts"]
        self.assertTrue(all(row["matches"] for row in rows))
        self.assertEqual([row["probe"] for row in rows[:2]], [816, 808])
        self.assertFalse(lab.audit_layout("LBHNC", [3, 3], 6)["matches"])

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            lab.run_lab(lengths="1,0")
        with self.assertRaises(ValueError):
            lab.strides("NHD", lab.SHAPE)
