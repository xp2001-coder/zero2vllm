import unittest

from scripts.experiments.lesson1102 import run_lab
from zero2vllm.reference.tensor_parallel import gqa, mlp, vocabulary


class TensorParallelTests(unittest.TestCase):
    def test_exact_trace(self):
        trace = mlp()
        self.assertEqual(trace["local_relu"], [[11, 0], [5, 8]])
        self.assertEqual(trace["partial_outputs"], [[11, 22], [-2, 29]])
        self.assertEqual(trace["output_per_rank"], [[10, 50]] * 2)
        self.assertEqual(trace["bias_on_every_rank"], [11, 49])
        self.assertEqual(trace["reversed_down_shards"], [8, 12])

    def test_forward_multiple_inputs_and_degrees(self):
        for tp in (1, 2, 4):
            for x in ((1, 2), (-2, 3), (0, 0), (-1, -2)):
                trace = mlp(tp, x)
                self.assertEqual(trace["output_per_rank"], [mlp(1, x)["dense"]] * tp)
        self.assertEqual(mlp(2, (0, 0))["dense"], [1, -1])

    def test_correct_lookup_and_padded_logits(self):
        for tp in (1, 2, 4, 8):
            for i, row in enumerate([[-1, 0], [0, -1], [-2, 0], [-2, -1], [-1, -1]]):
                result = vocabulary(i, tp)
                self.assertEqual(result["embedding"], row)
                self.assertEqual(result["contributions"][i // (8 // tp)], row)
                self.assertEqual((result["real_argmax"], result["padded_argmax"]), (0, 5))

    def test_gqa_ranges(self):
        for n in (1, 2, 4, 8, 32):
            for tp in (1, 2, 4, 8):
                plan = gqa(tp, kv_heads=n)
                for r in plan["heads"]:
                    self.assertEqual({q // (32 // n) for q in range(*r["q_range"])},
                                     set(range(*r["kv_range"])))
                self.assertEqual(plan["kv_bytes_group"], max(n, tp) * (64 << 20))

    def test_wire_separate_from_context(self):
        a, b = gqa(8), gqa(8, context=8192, tokens=16)
        self.assertEqual(a["one_all_reduce"]["send_per_rank"], 14336)
        self.assertEqual(a["qkv_weight_bytes_per_rank_per_layer"], 6 << 20)
        self.assertEqual(b["kv_bytes_per_rank"], 2 * a["kv_bytes_per_rank"])
        self.assertEqual(b["one_all_reduce"]["send_per_rank"], 16 * 14336)
        self.assertEqual(run_lab()["gqa"][-1], a)

    def test_reject_bad_contracts(self):
        for fn, args in ((mlp, (3,)), (mlp, (2, (1,))), (gqa, (2, 12, 3)),
                         (gqa, (3,)), (gqa, (0,)), (vocabulary, (5,)), (vocabulary, (-1,))):
            with self.assertRaises(ValueError):
                fn(*args)
