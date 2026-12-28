import unittest

from zero2vllm.reference import vision_replay as lab


class Lesson0807Tests(unittest.TestCase):
    def test_shortest(self):
        r = lab.run_lab()
        self.assertEqual(r["shortest_failing_indices"], [0,2])
        self.assertEqual(r["reproducer"][-1]["tail"], [2])
        self.assertEqual(r["reproducer"][-1]["output"], 5)

    def test_alone(self):
        self.assertTrue(lab.replay([(3,)], [4], 2, True)[0]["match"])

    def test_valid_slice(self):
        r = lab.run_lab(fault="none")
        self.assertIsNone(r["shortest_failing_indices"])
        self.assertTrue(all(x["match"] for x in r["trace"]))

    def test_fallback(self):
        self.assertEqual([r["route"] for r in lab.run_lab()["trace"][-2:]], ["item_limit","token_limit"])

    def test_split_buckets(self):
        self.assertIsNone(lab.run_lab([3,4,8])["shortest_failing_indices"])

    def test_invalid(self):
        for sizes in [[], [0], [4,4], [8,4], [4097]]:
            with self.assertRaises(ValueError):
                lab.run_lab(sizes)
