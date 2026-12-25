import unittest

from zero2vllm.reference import kernel_primitives as lab


class KernelTests(unittest.TestCase):
    def test_strides(self):
        self.assertEqual(lab.strided_add([1, 99, 2], [3, 99, 4], 2, 2, 3),
                         [4, None, 6, None])
        with self.assertRaises(ValueError):
            lab.strided_add([1, 2], [1, 2], 2, 2, 3)

    def test_negative_scores(self):
        self.assertEqual(lab.probabilities([-1002, -1002, 999], 2, 4), [.5, .5, 0])
        with self.assertRaises(ValueError):
            lab.probabilities([1], 0, 4)

    def test_matrix_tail(self):
        self.assertEqual(lab.run_lab()["matmul"], [[4, 4], [2, 5]])
        with self.assertRaises(ValueError):
            lab.matmul([[1]], [[1], [1]], 2)

    def test_attention(self):
        reference = lab.check_attention(1)
        for tile in (2, 3, 4, 8, 128):
            self.assertEqual(reference, lab.check_attention(tile))
            for x, y in reference:
                self.assertAlmostEqual(x + y, 1)

    def test_lab(self):
        for stride in (1, 2, 7):
            data = lab.run_lab(8, stride, 2)
            self.assertEqual(data["masked_lanes"], 5)
            self.assertEqual(data["checksum"], 12297)
            self.assertEqual(data["untouched"], 4099 * (stride-1))
            self.assertEqual(len(data["samples_ns"]), 2)
        for args in ((0,), (1, 0), (1, 1, 101)):
            with self.assertRaises(ValueError):
                lab.run_lab(*args)


if __name__ == "__main__":
    unittest.main()
