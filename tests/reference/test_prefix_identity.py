import unittest

from zero2vllm.reference import prefix_identity as lab


class PrefixIdentityTests(unittest.TestCase):

    def test_causal_chain(self):
        cases = lab.run_lab()["cases"]
        self.assertEqual(cases["first_id"]["keys_equal"], [False]*4)
        self.assertEqual(cases["last_id"]["shared_tokens"], 12)
        self.assertEqual(cases["repeat"]["shared_tokens"], 16)

    def test_scopes(self):
        for label in ("domain", "adapter_path", "group"):
            self.assertEqual(lab.run_lab()["cases"][label]["shared_tokens"], 0)
        self.assertTrue(all(lab.run_lab()["cases"]["group"]["same_digest"]))

    def test_overlap(self):
        trace = lab.run_lab()["trace"]
        self.assertEqual(trace[1]["extra"][-1], ["mm", "blue", 1])
        self.assertEqual(trace[2]["extra"][-1], ["mm", "blue", -3])
        self.assertEqual([len(row["extra"]) for row in trace], [2, 2, 2, 1])
        self.assertEqual(lab.run_lab(offset=8)["cases"]["media_id"]["shared_tokens"], 8)

    def test_shift_and_tail(self):
        self.assertEqual(lab.run_lab()["cases"]["media_shift"]["shared_tokens"], 4)
        self.assertEqual(lab.run_lab(6)["cases"]["last_id"]["shared_tokens"], 12)
        self.assertEqual(lab.run_lab(offset=12)["cases"]["media_shift"]["shared_tokens"], 8)

    def test_bad_inputs(self):
        for b, offset in ((0, 5), (17, 0), (4, 13), (4, -1)):
            with self.assertRaises(ValueError):
                lab.run_lab(b, offset)
        with self.assertRaises(ValueError):
            lab.trace(lab.Request(salt=""), 4)
