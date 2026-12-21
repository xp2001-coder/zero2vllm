import unittest

from zero2vllm.reference import state_checkpoints as lab


class StateCheckpointsTests(unittest.TestCase):

    def test_reference(self):
        report = lab.run_lab()
        self.assertEqual(report["trajectory"], [0, 1, 5, 15, 37, 83, 177, 367])
        self.assertEqual(report["replay"], [5, 6])
        rows = report["variants"]
        self.assertEqual(rows["restored"]["next_memory"], 369)
        self.assertEqual(rows["missing_conv"]["next_memory"], 353)
        self.assertEqual(rows["stale"]["next_memory"], 750)

    def test_all_strides_and_acceptance(self):
        for stride in range(1, 12):
            for n in range(4):
                report = lab.run_lab(stride, n)
                rows = report["variants"]
                self.assertEqual(rows["cold"], rows["restored"])
                self.assertLess(len(report["replay"]), stride)
                self.assertEqual(rows["cold"] == rows["stale"], n == 3)

    def test_lost_conv_can_hide_until_next_step(self):
        rows = lab.run_lab(2)["variants"]
        self.assertEqual(rows["cold"]["memory"], rows["missing_conv"]["memory"])
        self.assertNotEqual(rows["cold"]["next_memory"], rows["missing_conv"]["next_memory"])

    def test_never_reuse_a_future_state(self):
        seq = [-2, 4, 3, 0]
        saved = lab.checkpoints(seq, 2)
        for t in range(len(seq)+1):
            start, state = lab.restore(seq, saved, t)
            self.assertLessEqual(start, t)
            self.assertEqual(state, lab.advance(seq[:t]))

    def test_invalid(self):
        for stride, accepted in [(0, 0), (1, -1), (2, 4)]:
            with self.assertRaises(ValueError):
                lab.run_lab(stride, accepted)
