"""Rank partitions and communication accounting for lesson 11.1."""

from itertools import product
import json
from pathlib import Path
import unittest

from scripts.experiments.lesson1101 import group_mismatch, run_lab
from zero2vllm.reference.parallel_groups import RankGrid


class RankGridTests(unittest.TestCase):
    def test_rank_five_and_its_local_indices(self):
        grid = RankGrid()
        self.assertEqual(grid.total, 8)
        self.assertEqual(grid.coordinates(5), (1, 0, 0, 1))
        self.assertEqual(grid.groups(5), {
            "tp": [4, 5], "pp": [5, 7], "pcp": [5], "dp": [1, 5],
            "dcp": [5], "ep": [0, 1, 4, 5],
        })
        layout = run_lab(grid, 5)["layout"]
        self.assertEqual(layout["ranks_per_replica"], 4)
        self.assertEqual(layout["rank_in_group"], {
            "tp": 1, "pp": 0, "pcp": 0, "dp": 1, "dcp": 0, "ep": 3,
        })

    def test_every_axis_partitions_the_world(self):
        for pcp, tp, dcp in ((1, 4, 2), (2, 3, 1), (2, 3, 2), (2, 3, 6)):
            grid = RankGrid(dp=3, pp=2, pcp=pcp, tp=tp, dcp=dcp)
            coordinates = list(product(range(3), range(2), range(pcp), range(tp)))
            for rank, coord in enumerate(coordinates):
                self.assertEqual(grid.coordinates(rank), coord)
                self.assertEqual(grid.rank(*coord), rank)
                groups = grid.groups(rank)
                for axis, name in enumerate(("dp", "pp", "pcp", "tp")):
                    expected = [
                        i for i, c in enumerate(coordinates)
                        if c[:axis] + c[axis + 1:] == coord[:axis] + coord[axis + 1:]
                    ]
                    self.assertEqual(groups[name], expected)
                self.assertEqual(groups["ep"], [
                    i for i, c in enumerate(coordinates) if c[1] == coord[1]
                ])
                for key, members in groups.items():
                    self.assertIn(rank, members)
                    self.assertEqual(members, sorted(set(members)))
                    for peer in members:
                        self.assertEqual(grid.groups(peer)[key], members)

    def test_dcp_reuses_existing_ranks_and_sorts_full_axis(self):
        for dcp, members in ((1, [5]), (2, [1, 5]), (8, list(range(8)))):
            grid = RankGrid(dp=1, pp=1, tp=4, pcp=2, dcp=dcp)
            self.assertEqual(grid.total, 8)
            self.assertEqual(grid.groups(5)["dcp"], members)
        grid = RankGrid(dp=1, pp=1, tp=8, pcp=1, dcp=2)
        self.assertEqual(grid.groups(5)["dcp"], [4, 5])

    def test_illegal_dcp_even_when_it_divides_total(self):
        for kwargs in (dict(tp=4, dcp=3), dict(tp=4, pcp=2, dcp=4), dict(pp=0),
                       dict(dp=True), dict(tp=1.5), dict(dcp=0), dict(pcp=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RankGrid(**kwargs)

    def test_rejects_out_of_range_coordinates_and_ranks(self):
        grid = RankGrid()
        for rank in (-1, 8, True, 2.5):
            with self.assertRaises(ValueError):
                grid.groups(rank)
        for coord in ((0, 2, 0, 0), (2, 0, 0, 0), (1, 1, 1, 0), (0, 0, 0, -1)):
            with self.assertRaises(ValueError):
                grid.rank(*coord)


class ParallelLabTests(unittest.TestCase):
    def test_same_shape_wrong_sum(self):
        demo = group_mismatch()
        self.assertEqual(demo["tp_sum"], [11, 22, 33, 44])
        self.assertEqual(demo["wrong_sum"], [30, 60, 90, 120])
        self.assertEqual(demo["tp_sum"], demo["expected"])

    def test_single_rank_sends_nothing(self):
        report = run_lab(RankGrid(dp=1, pp=1, tp=1), 0)
        self.assertTrue(all(report["checks"].values()))
        self.assertTrue(all(members == [0] for members in report["layout"]["groups"].values()))
        self.assertEqual(report["tp_all_reduce"]["steps"], 0)
        self.assertEqual(report["tp_all_reduce"]["group_send"], 0)

    def test_only_tp_peers_contribute_to_one_reduction(self):
        grid = RankGrid(dp=1, pp=1, pcp=2, tp=4, dcp=2)
        wire = run_lab(grid, 5, tokens=128)["tp_all_reduce"]
        self.assertEqual((wire["tensor_bytes"], wire["chunk_bytes"]), (1048576, 262144))
        self.assertEqual((wire["steps"], wire["send_per_rank"], wire["group_send"]),
                         (6, 1572864, 6291456))
        self.assertEqual(run_lab(grid, 5, tokens=128, element_bytes=4)
                         ["tp_all_reduce"]["send_per_rank"], 3145728)

    def test_invalid_report_parameters(self):
        for kwargs in (dict(tokens=0), dict(hidden=3), dict(element_bytes=-1)):
            with self.assertRaises(ValueError):
                run_lab(RankGrid(), 5, **kwargs)
        with self.assertRaises(ValueError):
            run_lab(RankGrid(dp=4097), 0)

    def test_published_report_replays(self):
        report = Path(__file__).resolve().parents[2] / (
            "docs/chapters/part-11-parallelism/01-parallel-dimensions-and-communication-basics/"
            "results/cpu-summary.json"
        )
        self.assertEqual(json.loads(report.read_bytes()), run_lab(RankGrid(), 5))
