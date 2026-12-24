import unittest

from zero2vllm.reference.microbatch_overlap import admission, run_lab, sketch


class TestMicrobatchOverlap(unittest.TestCase):
    def test_gate(self):
        self.assertFalse(admission(100, 31)["eligible"])
        self.assertTrue(admission(32, 32)["eligible"])
        self.assertFalse(admission(512, 511, True)["eligible"])
        self.assertTrue(admission(512, 512, True)["eligible"])
        self.assertEqual(admission(64, 48)["padding_total"], 16)
        self.assertEqual(admission(32, 32, query=20)["threshold"], 40)

    def test_intersection(self):
        result = sketch()
        self.assertEqual(result["summary"]["intersection"], 9)
        self.assertEqual(result["summary"]["total"], 23)
        self.assertEqual(result["summary"]["net_saved"], 7)
        self.assertTrue(all(r["compute_batch"] != r["comm_batch"]
                            for r in result["intersections"]))

    def test_negative(self):
        self.assertEqual(sketch(overhead=10)["summary"]["net_saved"], -1)
        self.assertEqual(sketch(serialize=True)["summary"]["intersection"], 0)
        self.assertEqual(run_lab(peer=3)["summary"]["selected_time"], 30)

    def test_dependencies(self):
        for comm in (1, 3, 12):
            for expert in (1, 5, 21):
                r = sketch(comm, expert)
                s = r["summary"]
                self.assertEqual(s["core_span"], s["serial_work"] - s["intersection"]
                                 + s["both_idle"])
                self.assertGreaterEqual(s["both_idle"], 0)
                for field, values in (("lane", ("compute", "comm")), ("batch", (0, 1))):
                    for v in values:
                        events = [e for e in r["events"] if e[field] == v]
                        for a, b in zip(events, events[1:]):
                            self.assertLessEqual(a["end"], b["start"])

    def test_invalid(self):
        for args in ({"tokens": 0}, {"peer": 0}, {"comm": 0}, {"overhead": -1}):
            with self.assertRaises(ValueError):
                run_lab(**args)
