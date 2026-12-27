import unittest

from zero2vllm.reference import compile_guards as lab


class Lesson0801Tests(unittest.TestCase):
    def test_specializations(self):
        x = lab.run_lab()
        self.assertEqual([x[k]["specializations"] for k in ("static","bounded","split")], [3, 2, 4])

    def test_hot_graph_still_breaks(self):
        s = lab.run_lab([3, 3])["split"]
        self.assertEqual(s["break_visits"], 2)
        self.assertFalse(s["calls"][1]["new_graphs"])
        self.assertEqual(s["graph_calls"], 4)

    def test_guard_failure_without_break(self):
        r = lab.run_lab([8, 9])["bounded"]
        self.assertEqual(r["break_visits"], 0)
        self.assertEqual(r["specializations"], 2)

    def test_outside_range_is_specialized(self):
        self.assertEqual(lab.run_lab([2, 9, 10, 9])["bounded"]["specializations"], 3)

    def test_arithmetic(self):
        for k in ("static", "bounded", "split"):
            self.assertEqual([x["checksum"] for x in lab.run_lab([1,3,6])[k]["calls"]], [1,9,36])

    def test_invalid(self):
        for bad in [[], [2.0], [-1], [0], [1]*33, [4097]]:
            with self.assertRaises(ValueError):
                lab.run_lab(bad)
