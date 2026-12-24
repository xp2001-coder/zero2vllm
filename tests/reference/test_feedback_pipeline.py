import unittest

from zero2vllm.reference.feedback_pipeline import run_lab, timeline


class TestFeedbackPipeline(unittest.TestCase):
    def test_baselines(self):
        s = run_lab()["summary"]
        self.assertEqual(s["sync"]["visible"], [16, 32, 48, 64])
        self.assertEqual(s["overlap"]["visible"], [16, 24, 32, 40])
        self.assertEqual(s["barrier"]["gaps"], 6)
        self.assertEqual(s["overlap"]["gaps"], 0)

    def test_dependencies(self):
        for key in ("sync", "overlap", "barrier"):
            rows = run_lab(steps=12, feedback=13, output=20)["cases"][key]["rows"]
            for i, r in enumerate(rows):
                stages = ["prepare", "device", "feedback", "output"]
                for a, b in zip(stages, stages[1:]):
                    self.assertLessEqual(r[a][1], r[b][0])
                if i:
                    for s in stages:
                        self.assertLessEqual(rows[i - 1][s][1], r[s][0])
                if i >= 2:
                    self.assertLessEqual(rows[i - 2]["feedback"][1], r["prepare"][0])

    def test_cancel_wins(self):
        early = run_lab(cancel=24)["summary"]["cancel"]
        self.assertEqual(early["visible"], [16])
        self.assertEqual(early["late"], 2)
        self.assertEqual(run_lab(cancel=25)["summary"]["cancel"]["visible"], [16, 24])
        self.assertEqual(run_lab(cancel=0)["summary"]["cancel"]["submitted"], 0)
        self.assertEqual(run_lab(cancel=3)["summary"]["cancel"]["prepared_only"], 1)

    def test_slow_output(self):
        s = run_lab(output=20)["summary"]["overlap"]
        self.assertEqual(s["gaps"], 0)
        self.assertEqual(s["visible"], [33, 53, 73, 93])

    def test_one_step(self):
        self.assertEqual(run_lab(steps=1)["summary"]["sync"]["drained"], 16)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            run_lab(steps=0)
        with self.assertRaises(ValueError):
            timeline(1, 2, 0, 1, 1, "sync")
