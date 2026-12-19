"""Partition, scheduling and replay checks for lesson 11.3."""

from itertools import combinations, product
import json
import unittest

from scripts.common import ROOT
from scripts.experiments.lesson1103 import run_lab
from zero2vllm.reference.pipeline_parallel import Pipeline, simulate


class LayerCutTests(unittest.TestCase):
    def test_remainders_and_half_open_ranges(self):
        for layers, counts in ((12, [3, 3, 3, 3]), (13, [3, 3, 4, 3]),
                               (14, [3, 4, 4, 3]), (15, [4, 4, 4, 3])):
            model = Pipeline(layers=layers, pp=4)
            self.assertEqual(model.default_counts(), counts)
            spans = model.plan(counts)["ranges"]
            self.assertEqual([i for a, b in spans for i in range(a, b)], list(range(layers)))
        self.assertEqual(Pipeline(9, 2).default_counts(), [5, 4])
        plan = Pipeline().plan([4, 6, 2])
        self.assertEqual(plan["ranges"], [[0, 4], [4, 10], [10, 12]])
        self.assertEqual(plan["stage_ticks"], [6, 6, 6])

    def test_minimax_against_all_contiguous_cuts(self):
        for layers, pp, embed, head, send in product(range(4, 9), range(1, 5),
                                                     (0, 2), (0, 5), (0, 3)):
            model = Pipeline(layers, pp, embed, head, send)
            plan = model.plan(model.balanced_counts())
            peaks = []
            for cuts in combinations(range(1, layers), pp - 1):
                boundaries = (0, *cuts, layers)
                times = [boundaries[i + 1] - boundaries[i] for i in range(pp)]
                times[0] += embed
                times[-1] += head
                peaks.append(max(t + (send if i < pp - 1 else 0) for i, t in enumerate(times)))
            self.assertEqual(max(plan["stage_ticks"]), min(peaks), model)

    def test_bad_cuts_and_costs(self):
        for counts in ([1, 11], [2, 8, 3], [0, 6, 6], [-1, 5, 8], [True, 5, 6]):
            with self.assertRaises(ValueError):
                Pipeline().plan(counts)
        for kwargs in (dict(layers=2), dict(pp=0), dict(head=1.5), dict(embed=-1),
                       dict(send=-2), dict(layers=False)):
            with self.assertRaises(ValueError):
                Pipeline(**kwargs)


class ScheduleTests(unittest.TestCase):
    def test_same_first_finish_different_drains(self):
        result = run_lab(split=[5, 4, 3])
        self.assertTrue(all(result["checks"].values()))
        plans = result["plans"]
        uniform = plans["default"]
        self.assertEqual(uniform["completion_ticks"], [18, 26, 34, 42])
        self.assertEqual(uniform["timeline"][1], [[6, 10], [12, 16], [18, 22], [24, 28]])
        self.assertEqual(uniform["idle_by_stage"], [18, 26, 10])
        self.assertAlmostEqual(uniform["idle_fraction"], 54 / 126)
        self.assertEqual(plans["custom"]["completion_ticks"], [18, 25, 32, 39])
        self.assertEqual(plans["balanced"]["completion_ticks"], [18, 24, 30, 36])

    def test_independent_batches_match_formula_for_any_bottleneck_position(self):
        for costs in product(range(1, 5), repeat=3):
            trace = simulate(costs, 7)
            for i, row in enumerate(trace["timeline"]):
                for j, (start, end) in enumerate(row):
                    self.assertEqual(end - start, costs[i])
                    self.assertEqual(end, sum(costs[:i + 1]) + j * max(costs[:i + 1]))

    def test_autoregressive_dependence(self):
        self.assertEqual(simulate([6, 4, 8], 4, 1)["completion_ticks"], [18, 36, 54, 72])
        trace = simulate([6, 4, 8], 4, 2)
        self.assertEqual(trace["timeline"][0], [[0, 6], [6, 12], [18, 24], [26, 32]])
        self.assertEqual(trace["completion_ticks"], [18, 26, 36, 44])
        self.assertEqual(simulate([6, 6, 6], 4, 2)["completion_ticks"], [18, 24, 36, 42])

    def test_blocking_send_and_degenerate_cases(self):
        cases = run_lab(Pipeline(send=2))["plans"]
        self.assertEqual(cases["default"]["stage_ticks"], [8, 6, 8])
        self.assertEqual(cases["balanced"]["makespan"], 46)
        single = run_lab(Pipeline(pp=1, send=99))["plans"]["default"]
        self.assertEqual(single["stage_ticks"], [18])
        self.assertEqual(single["idle_fraction"], 0)
        self.assertAlmostEqual(simulate([6, 4, 8], 1)["idle_fraction"], 2 / 3)

    def test_bad_schedule_inputs(self):
        for args in (([], 4), ([2, 0], 3), ([1], True), ([1], 3, 0), ([1], -1)):
            with self.assertRaises(ValueError):
                simulate(*args)
        with self.assertRaises(ValueError):
            run_lab(microbatches=2048)

    def test_published_summary(self):
        path = ROOT / "docs/chapters/part-11-parallelism/03-pipeline-parallelism/results/cpu-summary.json"
        self.assertEqual(json.loads(path.read_bytes()), run_lab())
