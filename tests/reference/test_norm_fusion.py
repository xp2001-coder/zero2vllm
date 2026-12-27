import unittest

from zero2vllm.reference import norm_fusion as lab


class Lesson0804Tests(unittest.TestCase):
    def test_contract(self):
        r = lab.run_lab()
        self.assertTrue(r["eligible"])
        self.assertEqual(r["intermediate_bytes_saved"], 48)
        self.assertEqual(r["split"]["q"][0], [0]*4)
        self.assertEqual(r["split"]["scale"][0], 1)

    def test_reconstruction(self):
        for eps in (1e-12, 1e-5, 1.):
            r = lab.run_lab(eps)["candidate"]
            for err, s in zip(r["max_dq_errors"], r["scale"]):
                self.assertLessEqual(err, s/2+1e-12)

    def test_live_out(self):
        self.assertEqual(lab.run_lab(keep=True)["intermediate_bytes_saved"], 24)

    def test_axis_mismatch(self):
        r = lab.run_lab(fault="tensor")
        self.assertFalse(r["scale_equal"])
        self.assertFalse(r["eligible"])

    def test_rounding(self):
        r = lab.run_lab(fault="truncate")
        self.assertTrue(r["scale_equal"])
        self.assertFalse(r["q_equal"])

    def test_invalid(self):
        for value in [0, -1, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                lab.run_lab(value)
