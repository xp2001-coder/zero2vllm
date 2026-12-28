import math
import unittest

from zero2vllm.reference.moe_routing import ROUTES, ROWS, combine, route, select, simulate


class RoutingTests(unittest.TestCase):
    def test_gate(self):
        self.assertEqual([j.expert for j in route()], [0, 2, 0, 1, 2, 0, 0, 2])
        self.assertEqual([j.slot for j in route()], [0, 1] * 4)
        for job, expected in zip(route(), [.75, .25, .5, .5, .75, .25, .75, .25], strict=True):
            self.assertAlmostEqual(job.weight, expected)

    def test_shared_fixture_matches_gate(self):
        for job in route():
            e, w = ROUTES[job.token][job.slot]
            self.assertEqual(e, job.expert)
            self.assertAlmostEqual(w, job.weight)

    def test_packing_and_load(self):
        r = simulate()
        self.assertEqual(r["packed_to_flat"], [0, 2, 5, 6, 3, 1, 4, 7])
        self.assertEqual(r["count_by_expert"], [4, 1, 3, 0])

    def test_manual_outputs(self):
        r = simulate()
        for actual, expected in zip(r["output"], [[2.75, 0, .25, 0], [.5, 2.5, 0, 0],
                                                [.25, 0, 3.75, 0], [4.25, 0, .75, 4]], strict=True):
            for a, b in zip(actual, expected, strict=True):
                self.assertAlmostEqual(a, b)
        self.assertGreater(r["wrong_order_max_error"], 1)

    def test_full_softmax(self):
        r = simulate(2, False, False)
        self.assertAlmostEqual(r["output"][0][0], 27 / 14)
        self.assertAlmostEqual(r["output"][0][2], 3 / 14)

    def test_shared_once(self):
        for i, (a, b) in enumerate(zip(simulate()["output"], simulate(shared=False)["output"])):
            for j, x in enumerate(ROWS[i]):
                self.assertAlmostEqual(a[j] - b[j], x / 2)

    def test_tie_and_large_logits(self):
        self.assertEqual(select([10000, 10000, -1], 1), [(0, 1.0)])
        self.assertEqual(select([-1, -1, -1], 2), [(0, .5), (1, .5)])

    def test_all_combinations(self):
        for k in range(1, 5):
            for shared in (True, False):
                for renorm in (True, False):
                    self.assertLess(simulate(k, renorm, shared)["dense_max_error"], 1e-12)

    def test_truncated_value(self):
        with self.assertRaisesRegex(ValueError, "width"):
            combine(route(), [[0] * 3] * 8)

    def test_invalid(self):
        for k in (0, 5, True):
            with self.assertRaises(ValueError):
                simulate(k)
        for x in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                select([1, x], 1)
