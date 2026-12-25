import unittest

from zero2vllm.reference import decode_partitions as lab


class DecodeTests(unittest.TestCase):
    def test_unequal_masses(self):
        a = lab.state(1, [(1000, 1), (1000, 1)])
        b = lab.state(1, [(1000, 10)])
        self.assertAlmostEqual(lab.merge([None, a, b])[0], 4)
        self.assertIsNone(lab.merge([None]))

    def test_query_specific(self):
        common = [(1, 2), (3, 9)]
        self.assertNotEqual(lab.state(-1, common), lab.state(1, common))

    def test_page_counts(self):
        row = lab.run_lab()["rows"][1]
        self.assertEqual(row["direct_reads"], 244)
        self.assertEqual(row["cascade_reads"], 132)
        self.assertEqual(row["pages"], 18)
        a, b = row["first_two_tables"]
        self.assertEqual(a[:2], b[:2])
        self.assertNotEqual(a[2:], b[2:])

    def test_boundaries(self):
        for splits, prefix in ((128, 0), (1, 3), (7, 1)):
            data = lab.run_lab(splits, prefix)
            for row in data["rows"]:
                self.assertEqual(row["direct"]["first_output"], row["split"]["first_output"])
                self.assertEqual(row["direct"]["first_output"], row["cascade"]["first_output"])

    def test_timing_opt_in(self):
        self.assertEqual(len(lab.run_lab(repeats=2)["rows"][0]["split"]["samples_ns"]), 2)
        self.assertNotIn("samples_ns", lab.run_lab()["rows"][0]["direct"])

    def test_invalid(self):
        for kwargs in (dict(splits=0), dict(prefix_pages=4), dict(repeats=-1)):
            with self.assertRaises(ValueError):
                lab.run_lab(**kwargs)


if __name__ == "__main__":
    unittest.main()
