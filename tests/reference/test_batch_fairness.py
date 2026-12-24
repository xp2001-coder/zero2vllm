import unittest

from zero2vllm.reference.batch_fairness import Job, replay, run_lab


class TestBatchFairness(unittest.TestCase):
    def test_conservation(self):
        for slots in (1, 2, 4):
            result = run_lab(slots, burst=12)
            for run in result["runs"].values():
                s = run["summary"]
                self.assertEqual(slots * s["elapsed"], 28 + s["replay_steps"] + s["idle_slots"])
                for job in result["jobs"]:
                    ticks = run["metrics"][job["name"]]["ticks"]
                    self.assertEqual(len(ticks), job["length"])
                    self.assertEqual(ticks, sorted(set(ticks)))
                    self.assertGreater(ticks[0], job["arrival"])

    def test_barrier(self):
        runs = run_lab()["runs"]
        self.assertEqual(runs["static"]["metrics"]["C"]["ticks"][0], 10)
        self.assertEqual(runs["fcfs"]["metrics"]["C"]["ticks"][0], 5)
        self.assertEqual(runs["priority"]["metrics"]["S0"]["ticks"], [5])
        self.assertEqual(runs["interrupt"]["metrics"]["S0"]["ticks"], [3])

    def test_resume(self):
        jobs = [Job("a", 0, 4, 2), Job("b", 2, 1, 1)]
        r = replay(jobs, 1, "interrupt")
        self.assertEqual(r["metrics"]["a"]["ticks"], [1, 2, 6, 7])
        self.assertEqual(r["summary"]["replay_steps"], 2)

    def test_aging(self):
        r = run_lab(slots=1, burst=30)["runs"]
        self.assertLess(r["aging"]["metrics"]["B"]["ttft"],
                        r["priority"]["metrics"]["B"]["ttft"])

    def test_gap_and_tie(self):
        jobs = [Job("Z", 2, 1, 1), Job("A", 2, 1, 1), Job("n", 9, 1, 0)]
        r = replay(jobs, 1, "priority")
        self.assertEqual(r["metrics"]["Z"]["ticks"], [3])
        self.assertEqual(r["summary"]["idle_slots"], 5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            run_lab(slots=0)
        with self.assertRaises(ValueError):
            replay([Job("a", 0, 1, 0)] * 2, 1, "fcfs")
