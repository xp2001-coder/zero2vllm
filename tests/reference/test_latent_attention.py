import unittest

from zero2vllm.reference import latent_attention as lab


class LatentTests(unittest.TestCase):
    def test_logits(self):
        result = lab.run_lab()
        self.assertEqual(result["full"]["logits"], [0, 1, -1, 3, -2])
        self.assertEqual(result["selected"]["ids"], [2, 4])
        self.assertLess(result["retained_mass"], .03)
        self.assertGreater(result["selection_error"], 1)

    def test_every_prefix(self):
        for length in range(1, 6):
            for k in range(1, length + 1):
                out = lab.run_lab(k, length)
                self.assertLess(out["selected"]["error"], 1e-12)
                self.assertLess(max(out["selected"]["ids"]), length)
                if k == length:
                    self.assertAlmostEqual(out["retained_mass"], 1)
                    self.assertAlmostEqual(out["selection_error"], 0)

    def test_tie_break(self):
        self.assertEqual(lab.run_lab(3, 4)["selected"]["ids"], [2, 1, 0])

    def test_invalid_positions(self):
        for ids in ([], [1, 1], [0, -1], [5]):
            with self.assertRaises(ValueError):
                lab.compare(ids)
        for args in ((0, 5), (2, 1), (1, 6)):
            with self.assertRaises(ValueError):
                lab.run_lab(*args)


if __name__ == "__main__":
    unittest.main()
