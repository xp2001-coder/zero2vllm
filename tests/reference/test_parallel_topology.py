import unittest

from scripts.experiments.lesson1109 import run_lab
from zero2vllm.reference.parallel_topology import compare_placements, pd_budget


class TopologyTests(unittest.TestCase):
    def test_rank_five(self):
        g = compare_placements()
        self.assertEqual((g["workers_per_dp"], g["total_workers"], g["nodes"]), (8, 16, 2))
        self.assertEqual(g["probe_groups"], {
            "tp": [4, 5], "pcp": [5, 7], "dcp": [5, 7], "pp": [1, 5],
            "dp": [5, 13], "ep": [4, 5, 6, 7, 12, 13, 14, 15],
        })
        for name, slot in (("packed", (0, 5)), ("striped", (1, 2))):
            row = g[name]["workers"][5]
            self.assertEqual(row["dp_pp_pcp_tp"], [0, 1, 0, 1])
            self.assertEqual((row["node"], row["gpu"]), slot)

    def test_group_counts_not_membership_reports(self):
        g = compare_placements()
        a = g["packed"]["groups_by_span"]
        b = g["striped"]["groups_by_span"]
        self.assertEqual((a["tp"]["one_domain"], b["tp"]["cross_node"]), (8, 8))
        self.assertEqual((a["pp"]["cross_domain"], b["pp"]["one_domain"]), (8, 8))
        self.assertEqual((a["ep"]["cross_node"], b["ep"]["cross_node"]), (2, 2))
        self.assertEqual(g["packed"]["probe_span"]["dp"], "cross_node")
        self.assertEqual(g["striped"]["probe_span"]["dp"], "cross_domain")

    def test_reuse_and_singletons(self):
        for dcp, members in ((1, [5]), (2, [5, 7]), (4, [4, 5, 6, 7])):
            g = compare_placements(dcp=dcp)
            self.assertEqual(g["total_workers"], 16)
            self.assertEqual(g["probe_groups"]["dcp"], members)
        g = compare_placements(tp=4, pcp=1)
        self.assertEqual(g["probe_groups"]["dcp"], [4, 5])
        one = compare_placements(dp=1, pp=1, pcp=1, tp=1, dcp=1, probe_rank=0)
        self.assertEqual(one["packed"]["groups_by_span"]["tp"]["singleton"], 1)

    def test_partial_nodes_and_irregular_groups(self):
        for tp in (1, 2, 3, 4, 5, 8):
            for dp in (1, 2, 3):
                g = run_lab(dp=dp, tp=tp, pp=3, pcp=1, dcp=1, probe_rank=0)["grid"]
                for name in ("packed", "striped"):
                    layout = g[name]
                    rows = layout["workers"]
                    self.assertEqual(len(rows), tp * dp * 3)
                    self.assertTrue(all(w["node"] < g["nodes"] and w["gpu"] < 8 for w in rows))
                    for axis, counts in layout["groups_by_span"].items():
                        width = len(g["probe_groups"][axis])
                        self.assertEqual(sum(counts.values()) * width, len(rows))

    def test_invalid_dimensions_and_probe(self):
        for kw in (dict(dcp=3), dict(tp=4, pcp=1, dcp=3), dict(dp=True),
                   dict(probe_rank=16), dict(probe_rank=-1), dict(dp=100)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                compare_placements(**kw)

    def test_pd_dedicated_roles(self):
        b = run_lab()["pd"]
        self.assertEqual((b["target_req_s"], b["screen"]), (9.6, "candidate"))
        self.assertEqual((b["p"]["instances"], b["d"]["instances"]), (1, 3))
        self.assertEqual((b["cards"], b["node_lower_bound"], b["dedicated_nodes"]), (14, 2, 3))
        self.assertEqual(b["unused_slots"], 10)
        self.assertEqual(b["p"]["placements"][0]["gpu_by_tp_rank"], [0, 1])
        self.assertEqual([x["node"] for x in b["d"]["placements"]], [1, 1, 2])
        self.assertEqual(b["d"]["placements"][1]["gpu_by_tp_rank"], [4, 5, 6, 7])
        self.assertEqual(run_lab(dp=4, pcp=1, dcp=1)["pd"], b)

    def test_kv_budget_and_handoff(self):
        b = pd_budget()
        self.assertEqual((b["payload_mib"], b["required_mib_s"]), (512, 4915.2))
        self.assertEqual([h for s in b["one_handoff"] for h in s["kv_heads"]], list(range(8)))
        routes = [(s["p_rank"], s["d_rank"], s["mib"]) for s in b["one_handoff"]]
        self.assertEqual(routes, [(0, 0, 128), (0, 1, 128), (1, 2, 128), (1, 3, 128)])
        self.assertEqual((b["p"]["total_mib_per_rank"], b["d"]["total_mib_per_rank"]),
                         (20480, 22528))

    def test_ceiling_and_equal_bandwidth(self):
        b = pd_budget(request_rate=10, headroom_percent=0, q_d=5, link_mib_s=5120)
        self.assertEqual((b["p"]["instances"], b["d"]["instances"]), (1, 2))
        self.assertEqual(b["issues"], ["shared_link_at_or_above_capacity"])
        b = pd_budget(request_rate=10, headroom_percent=1, q_d=5)
        self.assertEqual((b["p"]["instances"], b["d"]["instances"]), (2, 3))

    def test_retain_all_conflicts(self):
        self.assertEqual(pd_budget(d_active=40)["issues"], [])
        b = pd_budget(available_nodes=2, d_active=41, link_mib_s=4096)
        self.assertEqual(b["screen"], "blocked")
        self.assertEqual(b["issues"], ["insufficient_dedicated_nodes", "d_rank_memory_exceeded",
                                      "shared_link_at_or_above_capacity"])
        self.assertIn("p_rank_memory_exceeded", pd_budget(limit_mib=20479)["issues"])

    def test_invalid_pd_inputs(self):
        for kw in (dict(q_p=0), dict(q_d=-1), dict(headroom_percent=-1), dict(request_rate=0),
                   dict(link_mib_s=True), dict(d_active=1.5), dict(request_rate=10000)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                pd_budget(**kw)
