import unittest

from zero2vllm.reference import ir_dispatch as lab


class Lesson0806Tests(unittest.TestCase):
    def test_skip_not_error(self):
        r = lab.run_lab()["nodes"]
        self.assertEqual([x["selected"] for x in r], ["demo4","native","native"])
        self.assertEqual([x["skipped"][0]["reason"] for x in r[1:]], ["unaligned_width","stride"])

    def test_presets(self):
        self.assertEqual(lab.run_lab(level=3)["graph_default"], lab.run_lab()["graph_default"])
        self.assertEqual(lab.run_lab(override="NONE")["before_platform_checks"], "NONE")

    def test_priority(self):
        self.assertTrue(all(n["selected"]=="native" for n in lab.run_lab(native_first=True)["nodes"]))

    def test_unavailable(self):
        with self.assertRaises(ValueError):
            lab.choose(["demo4","native"],8,True,{"native"})
        with self.assertRaises(ValueError):
            lab.choose(["demo4"],9,True,{"demo4"})

    def test_equal(self):
        for n in [1,3,7,8,32]:
            for entry in lab.run_lab(n)["nodes"]:
                self.assertEqual(entry["max_error"], 0)

    def test_bad(self):
        for w,l in [(0,2), (4,5)]:
            with self.assertRaises(ValueError):
                lab.run_lab(w,l)
