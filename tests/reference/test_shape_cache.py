import unittest

from zero2vllm.reference import shape_cache as lab


class Lesson0803Tests(unittest.TestCase):
    def test_three_windows(self):
        r = lab.run_lab()
        self.assertEqual(r["cold_process"]["compiled"], 3)
        self.assertEqual(r["new_process"]["compiled"], 0)
        self.assertEqual(r["new_process"]["captured"], 2)
        self.assertEqual(r["same_process_next_cycle"], 47)
        self.assertEqual(r["cold_process"]["units"], 191)
        self.assertEqual(r["new_process"]["units"], 71)

    def test_one_slot_excess(self):
        r = lab.run_lab([4,5,8,9])["cold_process"]
        self.assertEqual([x["padding"] for x in r["rows"]], [0,3,0,0])
        self.assertEqual(r["rows"][-1]["compile_key"][-1], "dynamic")

    def test_dynamic_overflow(self):
        r = lab.run_lab([9,10,11])["cold_process"]
        self.assertEqual((r["compiled"], r["captured"]), (1, 0))

    def test_key_change(self):
        for k in ("source","dtype","layout"):
            r = lab.run_lab(change=k)
            self.assertEqual(r["new_process"]["compiled"], 3)
            self.assertEqual(r["persistent_entries"], 6)

    def test_reuse(self):
        rows = lab.run_lab([1,2,3,4])["cold_process"]["rows"]
        self.assertFalse(rows[1]["warm_and_capture"])
        self.assertEqual(sum(r["compile"] for r in rows), 1)

    def test_bad(self):
        for sizes, buckets in [([], [1]), ([2], [4,4]), ([3], [8,4]), ([0], [1])]:
            with self.assertRaises(ValueError):
                lab.run_lab(sizes, buckets)
