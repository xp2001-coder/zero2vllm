import unittest

from zero2vllm.reference.schedule_matrix import Plan, audit, matrix, replay, run_lab


class TestScheduleMatrix(unittest.TestCase):
    def test_async(self):
        cases = matrix()
        self.assertEqual(cases["explicit"]["state"], "reject")
        self.assertEqual(cases["auto"]["state"], "fallback")
        self.assertFalse(cases["auto"]["async_candidate"])
        self.assertEqual(cases["sync"]["concurrency_if_valid"], 2)
        self.assertEqual(cases["fixed"]["concurrency_if_valid"], 3)

    def test_adaptive_guards(self):
        m = matrix()
        self.assertEqual(m["adaptive"]["state"], "verify")
        for key in ("adapter", "pipeline", "partial_graph", "eager"):
            self.assertEqual(m[key]["state"], "reject")
            self.assertIsNone(m[key]["concurrency_if_valid"])
        self.assertEqual(m["eager"]["graph_candidate"], "NONE")
        self.assertEqual(m["pool"]["graph_candidate"], "PIECEWISE")
        self.assertEqual(audit(Plan(spec="dspark_adaptive",
                                    graph="FULL_DECODE_ONLY"))["state"], "verify")

    def test_equivalent_budget(self):
        s = run_lab()["summary"]
        self.assertEqual([x["capacity_rps"] for x in s["layouts"]],
                         [347.826, 285.714, 250.0, 125.0])
        self.assertEqual(s["layouts"][1]["last_wait_ms"], 22)
        self.assertEqual(s["layouts"][0]["last_wait_ms"], 0)

    def test_link(self):
        case = replay(4, 1, 4, 12, 40)
        self.assertEqual(case["summary"]["bottleneck"], "link")
        self.assertEqual(case["summary"]["capacity_rps"], 100)

    def test_nonoverlap(self):
        for run in run_lab(gpus=6)["runs"]:
            free = {}
            for row in run["trace"]:
                prev = row["arrival"]
                for e in row["events"]:
                    key = e["stage"], e["worker"]
                    self.assertGreaterEqual(e["start"], free.get(key, 0))
                    self.assertEqual(e["start"], prev + e["wait"])
                    prev = free[key] = e["end"]

    def test_invalid(self):
        for g in (0, 1, 33):
            with self.assertRaises(ValueError):
                run_lab(gpus=g)
        with self.assertRaises(ValueError):
            audit(Plan(pp=0))
