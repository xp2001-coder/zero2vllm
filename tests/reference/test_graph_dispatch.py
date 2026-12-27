import unittest

from zero2vllm.reference import graph_dispatch as lab


class Lesson0802Tests(unittest.TestCase):
    def test_split_policy(self):
        r = lab.run_lab()["modes"]["FULL_AND_PIECEWISE"]
        self.assertEqual([x["mode"] for x in r["first_cycle"]], ["FULL","PIECEWISE","FULL","NONE"])
        self.assertEqual(r["input_bytes"], 40)
        self.assertEqual(r["total_units"], 66)

    def test_decode_only(self):
        self.assertEqual(lab.dispatch("FULL_DECODE_ONLY", [1, 3], [4]), ("NONE", 4, "disabled"))

    def test_capacity(self):
        self.assertEqual(lab.dispatch("FULL", [5, 4], [8]), ("NONE", 9, "no_capture"))
        self.assertEqual(lab.dispatch("FULL", [5, 4], [16])[1], 16)

    def test_padding_excluded(self):
        for row in lab.run_lab(cap=16)["modes"].values():
            for batch in row["first_cycle"]:
                self.assertTrue(batch["matches"])
                self.assertEqual(len(batch["output"]), sum(batch["queries"]))

    def test_modes_and_cost(self):
        r = lab.run_lab("NONE", repeats=10)
        self.assertEqual(r["selected_total"], 200)
        self.assertEqual(r["modes"]["NONE"]["input_bytes"], 0)

    def test_invalid(self):
        for mode, cap in [("bad", 4), ("FULL", 0), ("NONE", 6)]:
            with self.assertRaises(ValueError):
                lab.run_lab(mode, cap)
        with self.assertRaises(ValueError):
            lab.dispatch("FULL", [1, 0], [1, 2])
