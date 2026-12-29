import unittest
from itertools import product

from zero2vllm.reference.moe_overlap import decision, schedule, simulate


class OverlapTests(unittest.TestCase):
    def test_default_control(self):
        self.assertEqual(schedule()["ticks"], 28)
        self.assertEqual(schedule(True)["ticks"], 23)
        self.assertEqual(schedule(False, True)["ticks"], 24)
        self.assertEqual(schedule(True, True)["ticks"], 19)

    def test_reference_schedule(self):
        trace = schedule(True, True)
        self.assertEqual(trace["comm_ticks"], 14)
        # D_A under S_A + S_B, D_B under G_A, C_A under G_B.
        self.assertEqual(trace["comm_compute_overlap"], 4 + 4 + 3)
        self.assertEqual(trace["lane_end"], {"main": 16, "aux": 4, "comm": 19})

    def test_all_dependencies_and_intersections(self):
        for flags in product((False, True), repeat=4):
            r = schedule(*flags)
            by_lane = {lane: set() for lane in r["lane_end"]}
            by_id = {}
            for e in r["events"]:
                times = set(range(e["start"], e["end"]))
                self.assertTrue(by_lane[e["lane"]].isdisjoint(times))
                by_lane[e["lane"]].update(times)
                by_id[e["op"], e["batch"]] = e
            for batch in (("A", "B") if flags[0] else ("AB",)):
                dependencies = ["DG", "GC"] + (["QD"] if flags[3] else [])
                for a, b in dependencies:
                    self.assertLessEqual(by_id[a, batch]["end"], by_id[b, batch]["start"])
                self.assertLessEqual(by_id["S", batch]["end"], r["ticks"])
            overlap = by_lane["comm"] & (by_lane["main"] | by_lane["aux"])
            self.assertEqual(r["comm_compute_overlap"], len(overlap))

    def test_only_count_exposed_savings(self):
        base = schedule(True, True)
        fused = schedule(True, True, True)
        self.assertEqual(base["comm_ticks"] - fused["comm_ticks"], 4)
        self.assertEqual(base["ticks"] - fused["ticks"], 2)

    def test_regressions(self):
        self.assertGreater(schedule(True, True, split_tax=3)["ticks"],
                           schedule(False, True)["ticks"])
        self.assertGreater(schedule(True, True, True, True, quant_cost=5)["ticks"],
                           schedule(True, True, True)["ticks"])

    def test_join_waits_for_shared(self):
        r = schedule(True, True, shared_cost=11)
        self.assertEqual(r["ticks"], 22)
        self.assertEqual(r["lane_end"]["comm"], 19)

    def test_gate(self):
        self.assertEqual(decision([64, 31])["mode"], "unsplit")
        self.assertEqual(decision([64, 32], graph_size=64)["mode"], "full")
        self.assertEqual(decision([64, 32], graph_size=80)["mode"], "eager")
        self.assertEqual(decision([64, 32], graph_size=80)["padding"], [0, 32])
        self.assertEqual(decision([512, 511], False)["ubatches"], 1)
        self.assertEqual(decision([512, 512], False)["ubatches"], 2)
        self.assertEqual(decision([512, 512], eligible=False)["ubatches"], 1)

    def test_grid_and_errors(self):
        self.assertEqual(len(simulate()["cases"]), 16)
        for tokens, size in (([10], None), ([1, -2], None), ([64, 64], 32)):
            with self.assertRaises(ValueError):
                decision(tokens, graph_size=size)
        for x in (-1, True, 1.2):
            with self.assertRaises(ValueError):
                schedule(split_tax=x)
