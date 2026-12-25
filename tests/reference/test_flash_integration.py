import unittest

from zero2vllm.reference import flash_integration as lab


class FlashTests(unittest.TestCase):
    def test_boundaries(self):
        data = lab.run_lab()["packed"]
        self.assertEqual(data["cu_q"], [0, 3, 4, 6])
        self.assertEqual(data["cu_k"], [0, 3, 8, 12])
        self.assertEqual([row["keys"] for row in data["rows"]],
                         [[0, 1], [0, 2], [0, 3], [3, 8], [8, 11], [8, 12]])
        self.assertEqual(data["rows"][3]["output"], 5)
        self.assertEqual(data["rows"][3]["wrong_top_left"], 3)

    def test_equal_lengths(self):
        for row in lab.pack([2, 4], [2, 4])["rows"]:
            self.assertEqual(row["output"], row["wrong_top_left"])

    def test_bad_pairs(self):
        for q, k in (([], []), ([3], [2]), ([1], []), ([0], [4]), ([1], [4097])):
            with self.assertRaises(ValueError):
                lab.pack(q, k)

    def test_evidence(self):
        self.assertEqual(lab.evidence("yes", None, None, False)["conclusion"],
                         "no_dispatch_evidence")
        with self.assertRaises(ValueError):
            lab.evidence("yes", "TRITON_ATTN", 3, True)
        with self.assertRaises(ValueError):
            lab.evidence("yes", "FLASH_ATTN", None, True)

    def test_fixture(self):
        self.assertEqual(lab.run_lab(major=10)["candidate"], 4)
        self.assertEqual(lab.run_lab(alibi=True)["candidate"], 2)
        self.assertIsNone(lab.run_lab(dtype="fp32")["candidate"])


if __name__ == "__main__":
    unittest.main()
