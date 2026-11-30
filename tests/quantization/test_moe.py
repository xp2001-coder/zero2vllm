"""Verify expert grouping and EP ownership against independent token routing."""

from random import Random
import unittest
from unittest.mock import patch

from zero2vllm.quantization.moe import dense_moe_reference, grouped_expert_linear
from zero2vllm.quantization.tensor_contract import dequantize, quantize_asymmetric, quantize_symmetric
from zero2vllm.reference.quantization import matmul


INPUTS = [[2, 3], [1, 2], [3, 0], [-1, 2], [0, 4]]
EXPERTS = [
    [[2, 0], [0, 1]],
    [[0, 1], [-1, 0]],
    [[1, -1], [1, -1]],
    [[10, 0], [0, 10]],
]
ROUTES = [
    [(1, .25), (0, .75)],
    [(0, .5), (1, .5)],
    [(2, .375), (0, .625)],
    [(1, .25), (2, .75)],
    [(0, .25), (1, .75)],
]
EXPECTED = [[2.25, 2.75], [0, 1.5], [4.875, -1.125], [.25, -1], [-3, 1]]


class MoeTests(unittest.TestCase):
    def test_hand_routed_top2_result_and_dispatch(self):
        result = grouped_expert_linear(
            INPUTS, EXPERTS, ROUTES, expert_owners=[0, 1, 1, 0],
            token_owners=[0, 0, 1, 1, 0], rank_count=2,
        )
        self.assertEqual(result['output'], EXPECTED)
        self.assertEqual(dense_moe_reference(INPUTS, EXPERTS, ROUTES), EXPECTED)
        self.assertEqual(result['expert_loads'], [4, 4, 2, 0])
        self.assertEqual(result['rank_loads'], [4, 6])
        self.assertEqual(result['dispatch_counts'], [[3, 3], [1, 3]])
        self.assertEqual(result['remote_route_count'], 4)

    def test_placement_changes_communication_without_changing_output(self):
        result = grouped_expert_linear(
            INPUTS, EXPERTS, ROUTES, expert_owners=[2, 0, 0, 2],
            token_owners=[0, 0, 2, 2, 0], rank_count=3,
        )
        self.assertEqual(result['output'], EXPECTED)
        self.assertEqual(result['dispatch_counts'], [[3, 0, 3], [0, 0, 0], [3, 0, 1]])
        self.assertEqual(result['rank_loads'], [6, 0, 4])
        self.assertEqual(result['remote_route_count'], 6)

    def test_active_quantized_experts_reconstructed_and_batched_once(self):
        experts = [quantize_symmetric(w, bits=4, group_size=1) for w in EXPERTS]
        with (patch('zero2vllm.quantization.moe.dequantize', wraps=dequantize) as restore,
              patch('zero2vllm.quantization.moe.matmul', wraps=matmul) as batch):
            result = grouped_expert_linear(INPUTS, experts, ROUTES)
        self.assertEqual([call.args[0] for call in restore.call_args_list], experts[:3])
        self.assertEqual([len(call.args[0]) for call in batch.call_args_list], [4, 4, 2])
        self.assertEqual(result['output'], EXPECTED)
        self.assertEqual(result['dispatch_counts'], [[10]])
        self.assertEqual(result['remote_route_count'], 0)

    def test_mixed_expert_precisions_match_independent_dense_oracle(self):
        rng = Random(912)
        weights = [[[rng.randint(-23, 29) / 16 for _ in range(3)] for _ in range(5)]
                   for _ in range(4)]
        experts = [
            quantize_symmetric(weights[0], bits=4, group_size=2, pad_to_group=True),
            quantize_asymmetric(weights[1], bits=8, group_size=3),
            weights[2],
            quantize_asymmetric(weights[3], bits=4, group_size=3),
        ]
        inputs = [[rng.randint(-16, 24) / 16 for _ in range(5)] for _ in range(5)]
        dense = [dequantize(experts[0]), dequantize(experts[1]), weights[2], dequantize(experts[3])]
        expected = dense_moe_reference(inputs, dense, ROUTES)
        self.assertEqual(grouped_expert_linear(inputs, experts, ROUTES)['output'], expected)
        self.assertEqual(dense_moe_reference(inputs, experts, ROUTES), expected)
        self.assertNotEqual(expected, dense_moe_reference(inputs, weights, ROUTES))

    def test_top1_and_zero_weight_routes(self):
        top1 = grouped_expert_linear([[2, 3]], EXPERTS, [[(2, 1.0)]])
        self.assertEqual(top1['output'], [[5, -5]])
        self.assertEqual(top1['expert_loads'], [0, 0, 1, 0])
        zero_weight = grouped_expert_linear(
            [[2, 3]], EXPERTS, [[(2, 1.0), (3, 0.0)]],
            rank_count=2, expert_owners=[0, 0, 0, 1],
        )
        self.assertEqual(zero_weight['output'], top1['output'])
        self.assertEqual(zero_weight['expert_loads'], [0, 0, 1, 1])
        self.assertEqual(zero_weight['remote_route_count'], 1)

    def test_route_ids_weights_and_normalization_rejected(self):
        for routes, message in (
            ([[(0, .5), (0, .5)]], 'same expert'),
            ([[(4, 1)]], 'out of range'),
            ([[(True, 1)]], 'out of range'),
            ([[(0, 1.1), (1, -.1)]], 'weights must be finite'),
            ([[(0, float('nan'))]], 'weights must be finite'),
            ([[(0, .6), (1, .3)]], 'sum to one'),
            ([[(0,)]], 'expert ID, weight'),
        ):
            with self.subTest(routes=routes), self.assertRaisesRegex(ValueError, message):
                grouped_expert_linear([[2, 3]], EXPERTS, routes)

    def test_reject_expert_shape_route_count_and_inconsistent_topk(self):
        with self.assertRaisesRegex(ValueError, 'share shape'):
            grouped_expert_linear([[2, 3]], [EXPERTS[0], [[0], [1]]], [[(0, 1)]])
        with self.assertRaisesRegex(ValueError, 'one route list'):
            grouped_expert_linear(INPUTS, EXPERTS, [[(0, 1)]])
        with self.assertRaisesRegex(ValueError, 'fixed top-k'):
            grouped_expert_linear(INPUTS[:2], EXPERTS, [ROUTES[0], [(0, 1)]])

    def test_reject_invalid_owner_maps(self):
        for kwargs, message in (
            ({'rank_count': False}, 'positive integer'),
            ({'rank_count': 2, 'expert_owners': [0, 1]}, 'expert_owners'),
            ({'rank_count': 2, 'token_owners': [2, 0, 0, 0, 1]}, 'token_owners'),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                grouped_expert_linear(INPUTS, EXPERTS, ROUTES, **kwargs)


if __name__ == '__main__':
    unittest.main()
