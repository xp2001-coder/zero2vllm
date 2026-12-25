import unittest

from zero2vllm.reference import kernel_dispatch as lab


class DispatchTests(unittest.TestCase):
    def test_profit(self):
        report = lab.run_lab()["schedule"]
        self.assertEqual(report["first_profitable_call"], 101)
        self.assertEqual(report["default_total_us"], report["tuned_total_us"])
        self.assertEqual(report["choice"], "default")
        self.assertEqual(lab.run_lab(calls=101)["schedule"]["choice"], "tune")
        self.assertEqual(lab.run_lab(setup=0)["schedule"]["first_profitable_call"], 1)

    def test_tokens(self):
        self.assertEqual(lab.run_lab(8)["schedule"]["fastest"], "narrow")
        plan = lab.run_lab(9)["schedule"]
        self.assertEqual(plan["fastest"], "wide")
        self.assertIsNone(plan["first_profitable_call"])

    def test_shard(self):
        out = lab.run_lab(tp=4)
        self.assertEqual(out["shape_mkn"], [1, 1024, 96])
        self.assertEqual(out["trace"][0]["reasons"], ["local_n"])
        self.assertEqual(out["schedule"]["setup_us"], 0)

    def test_filter(self):
        out = lab.run_lab(prefer="wide", quant="fp8")
        self.assertTrue(out["preference_absent"])
        self.assertEqual(out["schedule"]["default"], "block")
        self.assertIsNone(lab.run_lab(prefer="wide", tp=4)["schedule"])

    def test_multiple_reasons(self):
        out = lab.run_lab(arch=80, group=64, tp=4)
        self.assertEqual(out["trace"][0]["reasons"], ["arch", "local_n", "group"])
        self.assertEqual(len(out["eligible"]), 1)

    def test_validation(self):
        for options in (dict(tokens=0), dict(arch=75), dict(width=3, tp=2), dict(group=0),
                        dict(prefer="unknown"), dict(quant="float4"), dict(setup=-1)):
            with self.assertRaises(ValueError):
                lab.run_lab(**options)


if __name__ == "__main__":
    unittest.main()
