"""Queue accounting, scope and pinned scoring arithmetic for lesson 11.4."""

from itertools import product
import json
from pathlib import Path
import unittest

from scripts.experiments.lesson1104 import run_lab
from zero2vllm.reference.data_parallel import POLICIES, simulate, snapshot_score


class ReplicaTests(unittest.TestCase):
    def test_burst_equal_counts_unequal_work(self):
        trials = run_lab()["policies"]
        rr = trials["round_robin"]
        self.assertEqual(rr, trials["least_requests"])
        self.assertEqual(rr["counts"], [4, 4])
        self.assertEqual(rr["busy_ticks"], [32, 8])
        self.assertEqual(rr["requests_per_tick"], 0.25)
        self.assertEqual(rr["p95_wait"], 24)
        work = trials["least_work"]
        self.assertEqual([r["rank"] for r in work["trace"]], [0, 1, 1, 0, 0, 1, 1, 0])
        self.assertEqual([r["wait"] for r in work["trace"]], [0, 0, 2, 8, 10, 10, 12, 18])
        self.assertEqual(work["busy_ticks"], [20, 20])
        self.assertEqual(work["requests_per_tick"], 0.4)
        self.assertEqual(work["p95_wait"], 18)
        self.assertEqual(work["mean_wait"], rr["mean_wait"])

    def test_completed_at_arrival_is_not_inflight(self):
        trials = run_lab(gap=2)["policies"]
        self.assertEqual([r["span_ticks"] for r in trials.values()], [32, 24, 22])
        row = trials["least_requests"]["trace"][2]
        self.assertEqual((row["arrival"], row["rank"], row["inflight_before"]), (4, 1, 0))
        self.assertEqual(row["wait"], 0)

    def test_upstream_round_robin_limits_candidate_set(self):
        restricted = run_lab(dp=4, local_size=2)
        work = restricted["policies"]["least_work"]
        self.assertEqual(work["busy_ticks"], [16, 16, 4, 4])
        self.assertEqual([r["rank"] // 2 for r in work["trace"]], [0, 1] * 4)
        self.assertEqual(run_lab(dp=4)["policies"]["least_work"]["span_ticks"], 12)
        self.assertEqual(restricted["global_least_work"], run_lab()["global_least_work"])
        self.assertTrue(all(restricted["checks"].values()))

    def test_remaining_work_is_not_an_offline_optimum(self):
        jobs = [2, 1, 1, 2]
        self.assertEqual(simulate(jobs, 2, "least_work")["span_ticks"], 4)
        self.assertEqual(simulate(jobs, 2, "round_robin")["span_ticks"], 3)

    def test_one_job_sparse_arrivals_and_quantile(self):
        self.assertEqual(simulate([8], 4, "least_work")["busy_fraction"], 0.25)
        self.assertEqual(simulate([1] * 20, 1, "round_robin")["p95_wait"], 18)
        for row in run_lab(gap=8)["global_least_work"]:
            self.assertEqual((row["span_ticks"], row["speedup"]), (58, 1.0))
        self.assertEqual([r["span_ticks"] for r in run_lab()["global_least_work"]],
                         [40, 20, 12, 8])

    def test_fcfs_timing_and_conservation(self):
        for policy, gap, size in product(POLICIES, (0, 1, 4), (1, 2, 4)):
            for service in product((1, 3), repeat=5):
                trial = simulate(service, 4, policy, gap=gap, local_size=size)
                free = [0] * 4
                for i, row in enumerate(trial["trace"]):
                    rank = row["rank"]
                    self.assertEqual(rank // size, i % (4 // size))
                    start = max(free[rank], i * gap)
                    self.assertEqual(row["start"], start)
                    self.assertEqual(row["wait"], start - i * gap)
                    free[rank] = start + service[i]
                    self.assertEqual(row["finish"], free[rank])
                self.assertEqual(sum(trial["busy_ticks"]), sum(service))
                self.assertEqual(sum(trial["counts"]), len(service))
                self.assertEqual(trial["span_ticks"], max(free))

    def test_bad_input(self):
        for kwargs in (dict(dp=0), dict(dp=True), dict(dp=257), dict(gap=-1),
                       dict(service=[]), dict(service=[0]), dict(service=[True]),
                       dict(service=[2.5]), dict(dp=3, local_size=2), dict(local_size=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_lab(**kwargs)
        with self.assertRaises(ValueError):
            simulate([1], 2, "not_a_policy")

    def test_published_report_replays(self):
        path = Path(__file__).resolve().parents[2] / (
            "docs/chapters/part-11-parallelism/04-data-parallelism/results/cpu-summary.json"
        )
        self.assertEqual(json.loads(path.read_bytes()), run_lab())


class SnapshotScoreTests(unittest.TestCase):
    def test_inflight_floor_and_kv_penalty(self):
        self.assertEqual(snapshot_score(1, 1, 0.875, 1, 2), 4.25)
        self.assertEqual(snapshot_score(0, 3, 1.0, 2, 2), 4)
        self.assertEqual(snapshot_score(1, 1, 0.5, 1, 2), 2)
        self.assertEqual(snapshot_score(2, 3, 1.0, 0), 11)

    def test_bad_snapshot(self):
        for args in ((-1, 0, 0, 1, 1), (1, 0, 87.5, 1, 1), (1, 0, 0, 0, 0),
                     (1, 1, float("nan"), 0, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                snapshot_score(*args)
