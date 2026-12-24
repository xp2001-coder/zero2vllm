import unittest

from zero2vllm.reference import sparse_index_reuse as lab


class SparseIndexReuseTests(unittest.TestCase):

    def test_offset_and_precedence(self):
        self.assertEqual(lab.schedule(3), "FFSSFSSF")
        self.assertEqual(lab.schedule(2), "FFSFSFSF")
        self.assertEqual(lab.schedule(2, "FSFSFSFS"), "FSFSFSFS")

    def test_identity(self):
        result = lab.run_lab(1)
        self.assertEqual(result["baseline"], result["candidate"])
        self.assertEqual(result["candidate"]["mean_abs_error"], 0)
        self.assertEqual(result["candidate"]["overlap"], 1)

    def test_source_and_current_weights(self):
        candidate = lab.run_lab()["candidate"]
        self.assertEqual([r["source"] for r in candidate["rows"]], [0, 1, 1, 1, 4, 4, 4, 7])
        self.assertEqual(candidate["cost"], 44)
        self.assertEqual(candidate["overlap"], 0.875)
        self.assertEqual(candidate["rows"][2]["abs_error"], 0)
        self.assertNotEqual(candidate["rows"][1]["output"], candidate["rows"][2]["output"])
        self.assertGreater(candidate["rows"][3]["abs_error"], 0)

    def test_all_positions(self):
        for freq in (1, 2, 3, 8):
            self.assertEqual(lab.run_lab(freq, 6)["candidate"]["mean_abs_error"], 0)

    def test_invalid_inputs(self):
        for pattern in ("SSSSSSSS", "FSS", "FSSSSSSX"):
            with self.assertRaises(ValueError):
                lab.run_lab(pattern=pattern)
        for k in (0, 7):
            with self.assertRaises(ValueError):
                lab.run_lab(k=k)
