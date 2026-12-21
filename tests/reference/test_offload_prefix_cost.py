import unittest

from zero2vllm.reference import offload_prefix_cost as lab


class OffloadPrefixCostTests(unittest.TestCase):

    def test_inventory_vs_prefix(self):
        report = lab.run_lab()
        self.assertEqual(report["lookup"]["hit_objects"], 5)
        self.assertEqual(report["lookup"]["hit_bytes"], 12*lab.MIB)
        row = report["plans"]["tiered"]
        self.assertEqual(row["prefix_objects"], 4)
        self.assertEqual(row["h2d_bytes"], 11*lab.MIB)
        self.assertEqual(row["network_bytes"], 8*lab.MIB)

    def test_costs(self):
        report = lab.run_lab()
        self.assertEqual(report["choice"], "local")
        self.assertEqual([row["total_us"] for row in report["plans"].values()],
                         [4250, 3837.5, 6637.5])
        self.assertEqual(lab.run_lab(remote_rate=16)["choice"], "tiered")

    def test_overlap_bound(self):
        row = lab.run_lab(hide_us=10000)["plans"]["tiered"]
        self.assertEqual(row["total_us"], row["suffix_us"])
        self.assertEqual(row["suffix_us"], 1500)

    def test_gpu_fit(self):
        self.assertEqual(lab.run_lab(gpu_mib=17)["choice"], "local")
        self.assertIsNone(lab.run_lab(gpu_mib=16)["choice"])

    def test_first_miss(self):
        row = lab.scenario([("miss", 2), ("cpu", 1)], ["cpu"], 1, 0)
        self.assertEqual(row["h2d_bytes"], 0)
        self.assertEqual(row["suffix_us"], 750)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            lab.run_lab(hide_us=-1)
        with self.assertRaises(ValueError):
            lab.run_lab(remote_rate=0)
        with self.assertRaises(ValueError):
            lab.inventory([])
