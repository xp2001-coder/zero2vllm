import unittest

from zero2vllm.reference import attention_capabilities as lab


class CapabilityTests(unittest.TestCase):
    def test_graph_and_selection_are_separate(self):
        result = lab.run_lab()
        self.assertEqual(result["selected"], dict(name="A", graph_shape_ok=False))
        self.assertTrue(result["rows"][2]["both"])

    def test_graph_modes(self):
        for mode, expected in (("always", [True]*3), ("single", [True, False, False]),
                               ("uniform", [True, True, False]), ("never", [False]*3)):
            self.assertEqual([lab.graph_ok(mode, lens) for lens in ([1, 1], [2, 2], [2, 1])],
                             expected)

    def test_forced_rejection(self):
        self.assertEqual(lab.run_lab(block=32)["selected"]["name"], "B")
        result = lab.run_lab(block=32, force="A")
        self.assertEqual(result["rows"][0]["rejected_by"], ["block"])
        self.assertIsNone(result["selected"])

    def test_all_reasons(self):
        result = lab.run_lab(192, "fp32", "fp8", 32)
        self.assertEqual(result["rows"][0]["rejected_by"], ["head", "dtype", "kv", "block"])
        self.assertEqual(result["status"], "rejected")

    def test_invalid(self):
        for kwargs in (dict(head=0), dict(block=-1), dict(lengths=[]),
                       dict(lengths=[1, 0]), dict(force="Z"), dict(kv="int2")):
            with self.assertRaises(ValueError):
                lab.run_lab(**kwargs)


if __name__ == "__main__":
    unittest.main()
