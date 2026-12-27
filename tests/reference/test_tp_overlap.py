import unittest

from zero2vllm.reference import tp_overlap as lab


class Lesson0805Tests(unittest.TestCase):
    def test_default(self):
        r = lab.run_lab()
        self.assertEqual((r["pipeline_us"],r["overlap_us"],r["net_saving_us"]), (150,66,50))
        self.assertEqual(r["hidden_share_of_chunked_comm"], .75)

    def test_barrier(self):
        r = lab.run_lab(barrier=True)
        self.assertEqual(r["pipeline_us"], 216)
        self.assertEqual(r["overlap_us"], 0)

    def test_negative_gain(self):
        r = lab.run_lab(tax=20)
        self.assertGreater(r["overlap_us"], 0)
        self.assertLess(r["net_saving_us"], 0)

    def test_no_splitting(self):
        self.assertEqual(lab.run_lab(1, tax=0)["overlap_us"], 0)

    def test_dependencies(self):
        for n in (3,6,8):
            for comm, compute in [(31,18), (18,31)]:
                r = lab.run_lab(n, comm, compute, tax=0)
                end = 0
                for tile in r["timeline"]:
                    start,end2 = tile["gemm"]
                    self.assertGreaterEqual(start, max(end,tile["comm"][1]))
                    end = end2
                self.assertEqual(r["timeline"][-1]["comm"][1], comm)
                self.assertEqual(end+r["overlap_us"], comm+compute)

    def test_invalid(self):
        for args in [(0,), (2,1,4), (65,), (4,8,8,-1)]:
            with self.assertRaises(ValueError):
                lab.run_lab(*args)
