from dataclasses import replace
import unittest

from zero2vllm.reference.moe_placement import dispatch, placement, reconstruct, simulate
from zero2vllm.reference.moe_routing import route


class PlacementTests(unittest.TestCase):
    def test_linear(self):
        r = simulate()
        self.assertEqual(r["source_to_dest"], [[3, 1], [2, 2]])
        self.assertEqual(r["jobs_per_rank"], [5, 3])
        self.assertEqual(r["remote_jobs"], 3)
        self.assertEqual(r["remote_token_dest_pairs"], 3)

    def test_scatter(self):
        r = simulate(policy="round_robin")
        self.assertEqual(r["source_to_dest"], [[3, 1], [4, 0]])
        self.assertEqual(r["jobs_per_rank"], [7, 1])
        self.assertEqual(r["remote_jobs"], 5)
        self.assertEqual(r["remote_token_dest_pairs"], 3)

    def test_one_copy_per_slot(self):
        r = simulate(policy="replicate")
        self.assertEqual(r["physical_slots"], 6)
        self.assertEqual(r["jobs_per_rank"], [4, 4])
        self.assertEqual(r["remote_jobs"], 0)
        self.assertEqual(r["output"], simulate()["output"])

    def test_reverse_replies(self):
        for ranks in (1, 2, 4):
            for k in range(1, 5):
                for policy in ("linear", "round_robin"):
                    self.assertLess(simulate(ranks, policy, k)["dense_max_error"], 1e-12)

    def test_uneven_partition(self):
        self.assertEqual(placement(7, 3, "linear"), [[0, 1, 2], [3, 4], [5, 6]])
        self.assertEqual(placement(7, 3, "round_robin"), [[0, 3, 6], [1, 4], [2, 5]])

    def test_addresses(self):
        packets = dispatch(route(), [[0, 1], [2, 3]])
        self.assertEqual({(p.source, p.row, p.slot) for p in packets},
                         {(s, r, j) for s in (0, 1) for r in (0, 1) for j in (0, 1)})
        p = next(p for p in packets if (p.source, p.row, p.slot) == (1, 0, 1))
        self.assertEqual((p.dest, p.local_expert, p.weight), (0, 0, .25))

    def test_lost_and_duplicate_packets(self):
        packets = dispatch(route(), [[0, 1], [2, 3]])
        values = [(p, [0] * 4) for p in packets]
        with self.assertRaisesRegex(ValueError, "missing"):
            reconstruct(values[:-1], 2, 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reconstruct(values[:-1] + values[:1], 2, 2)
        with self.assertRaisesRegex(ValueError, "address"):
            reconstruct([(replace(packets[0], row=2), [0] * 4)], 2, 2)

    def test_bad_partition_or_width(self):
        for tables in ([], placement(4, 3, "linear"), [[0]] * 5):
            with self.assertRaisesRegex(ValueError, "split"):
                dispatch(route(), tables)
            with self.assertRaisesRegex(ValueError, "split"):
                reconstruct([], len(tables), 2)
        p = dispatch(route(), [[0, 1], [2, 3]])[0]
        with self.assertRaisesRegex(ValueError, "width"):
            reconstruct([(p, [0] * 3)], 2, 2)

    def test_invalid_mapping(self):
        with self.assertRaisesRegex(ValueError, "no owner"):
            dispatch(route(), [[0], [3]])
        for args in ((3, "linear"), (4, "replicate"), (2, "random")):
            with self.assertRaises(ValueError):
                simulate(*args)
