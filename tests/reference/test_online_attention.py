import unittest

from zero2vllm.reference import online_attention as lab


class OnlineTests(unittest.TestCase):
    def test_rescale(self):
        row = lab.run_lab()["row"]
        self.assertAlmostEqual(row["trace"][1]["alpha"], 0.25)
        self.assertEqual(row["trace"][1]["numerator"], [9.0, 2.25])
        self.assertEqual(row["probabilities"][2], 0)
        self.assertAlmostEqual(sum(row["probabilities"]), 1)
        self.assertEqual(row["output"], [6, 2])

    def test_tiles_and_shift(self):
        for shift in (-10000, 0, 10000):
            for size in (1, 2, 3, 5, 9):
                result = lab.run_lab(size, shift)
                self.assertLess(result["row"]["error"], 1e-12)
                self.assertAlmostEqual(result["row"]["output"][0], 6)
                self.assertIsNone(result["fully_masked"]["output"])

    def test_empty_first_tile(self):
        row = lab.attention([5, -2000], [[2], [7]], [False, True], 1)
        self.assertEqual(row["probabilities"], [0, 1])
        self.assertEqual(row["output"], [7])

    def test_invalid(self):
        for values, mask in (([[1], []], [True, True]), ([[1]], [True]),
                             ([[1], [2]], [0, 1]), ([[1], [float("inf")]], [True, True])):
            with self.assertRaises(ValueError):
                lab.attention([0, 1], values, mask, 1)
        with self.assertRaises(ValueError):
            lab.run_lab(0)
        with self.assertRaises(ValueError):
            lab.run_lab(1, float("nan"))


if __name__ == "__main__":
    unittest.main()
