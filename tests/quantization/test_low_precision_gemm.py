"""Check integer partial scaling and row-wise activation fusion against dense DQ."""
import unittest
from unittest.mock import patch

from zero2vllm.quantization.activation import activation_quantize
from zero2vllm.quantization.low_precision_gemm import (
    dequantized_w8a8,
    fused_dynamic_w8a8,
    integer_w8a8,
    quantize_w8,
)
from zero2vllm.quantization.tensor_contract import QuantizedTensor, quantize_asymmetric, quantize_symmetric


def _fixture(codes, scales, *, axis, group_size):
    return QuantizedTensor(
        shape=(len(codes), len(codes[0])),
        axis=axis,
        group_size=group_size,
        bits=8,
        scheme='symmetric',
        scale_dtype='float64',
        pad_to_group=False,
        q=codes,
        scales=scales,
        zero_points=[[0] * len(row) for row in scales],
    )


class LowPrecisionGemmTests(unittest.TestCase):
    def test_per_output_w8_uses_one_full_k_int_dot(self):
        qx = _fixture([[2, -3, 4]], [[.5]], axis=1, group_size=3)
        qw = _fixture([[2, -1], [1, 3], [-5, 4]], [[3, .25]], axis=0, group_size=3)
        result = integer_w8a8(qx, qw)
        self.assertEqual(result['k_bounds'], [(0, 3)])
        self.assertEqual(result['partials'], [[[-19], [5]]])
        self.assertEqual(result['output'], [[-28.5, .625]])

    def test_w8_groups_split_reduction_into_independent_int_dots(self):
        qx = _fixture([[127, 127, 127]], [[1.0]], axis=1, group_size=3)
        qw = _fixture([[127], [127], [127]], [[1.0], [.25]], axis=0, group_size=2)
        result = integer_w8a8(qx, qw)
        self.assertEqual(result['k_bounds'], [(0, 2), (2, 3)])
        self.assertEqual(result['accumulator_bound_per_group'], [32258, 16129])
        self.assertEqual(result['partials'], [[[32258, 16129]]])
        self.assertTrue(all(type(dot) is int for dot in result['partials'][0][0]))
        self.assertEqual(result['output'], [[36290.25]])
        self.assertEqual(result['output'], dequantized_w8a8(qx, qw))

    def test_unaligned_activation_and_weight_groups_use_union_of_boundaries(self):
        qx = _fixture([[2, -3, 4, -2, 1]], [[.5, 2, .25]], axis=1, group_size=2)
        qw = _fixture([[2], [1], [-5], [3], [-4]], [[3], [.25]], axis=0, group_size=3)
        result = integer_w8a8(qx, qw, bias=[122], relu=True)
        self.assertEqual(result['k_bounds'], [(0, 2), (2, 3), (3, 4), (4, 5)])
        self.assertEqual(result['partials'], [[[1, -20, -6, -4]]])
        self.assertEqual(result['output'], [[.25]])
        self.assertEqual(result['output'], dequantized_w8a8(qx, qw, bias=[122], relu=True))

    def test_relu_and_bias_follow_combination_of_all_scaled_partials(self):
        qx = _fixture([[2, -3]], [[1]], axis=1, group_size=2)
        qw = _fixture([[2, -2], [2, -1]], [[1, 1], [1, 1]], axis=0, group_size=1)
        result = integer_w8a8(qx, qw, bias=[1, 2], relu=True)
        self.assertEqual(result['partials'], [[[4, -6], [-4, 3]]])
        self.assertEqual(result['output'], [[0, 1]])

    def test_integer_output_matches_dense_for_dynamic_and_static_activation(self):
        x = [[.4, 2, -.3, .8, 1.125], [-.07, .01, -.04, .25, .5]]
        w = [[.62, .21], [.33, -.2], [-.15, -.06], [.21, 0], [0, 0]]
        for group_size in (None, 2, 3, 8):
            qw = quantize_w8(w, group_size=group_size, scale_dtype='float32')
            for qx in (
                activation_quantize(x, mode='dynamic_token'),
                activation_quantize(x, mode='static_tensor', calibration=[[1, 1, 1, 1, 1]]),
                activation_quantize(x, mode='dynamic_token_block', block_size=3),
            ):
                with self.subTest(group=group_size, activation=qx.group_size):
                    actual = integer_w8a8(qx, qw, bias=[-.0125, .055], relu=True)['output']
                    expected = dequantized_w8a8(qx, qw, bias=[-.0125, .055], relu=True)
                    for got, want in zip(actual, expected):
                        for value, reference in zip(got, want):
                            self.assertAlmostEqual(value, reference, places=12)

    def test_fused_consumes_one_token_at_a_time_and_matches_every_integer_partial(self):
        x = [[1, 0, -.5, .0625, .125], [.5, 1, 0, -2, .0625], [0, 0, 0, 0, 0]]
        qw = quantize_w8([[1, -.125], [0, 0], [.5, 2], [-2, .0625], [-.25, 0]], group_size=2)
        qx = activation_quantize(x, mode='dynamic_token')
        materialized = integer_w8a8(qx, qw, bias=[.25, -.5], relu=True)
        with (patch('zero2vllm.quantization.low_precision_gemm.activation_quantize',
                    wraps=activation_quantize) as encode,
              patch('zero2vllm.quantization.low_precision_gemm.dequantize',
                    side_effect=AssertionError('Fused path must use integer codes'))):
            fused = fused_dynamic_w8a8(x, qw, bias=[.25, -.5], relu=True)
        self.assertEqual([call.args[0] for call in encode.call_args_list], [[row] for row in x])
        self.assertEqual(fused['peak_activation_code_elements'], 5)
        self.assertEqual(materialized['peak_activation_code_elements'], 15)
        for key in ('output', 'partials', 'k_bounds', 'accumulator_bound_per_group', 'activation_scales'):
            self.assertEqual(fused[key], materialized[key])

    def test_all_zero_tokens_and_weight_groups_preserve_bias_semantics(self):
        x = [[0, 0, 0], [1, -2, 3]]
        qw = quantize_w8([[0, 0], [0, 0], [0, 0]], group_size=2)
        result = fused_dynamic_w8a8(x, qw, bias=[-1, 2], relu=True)
        self.assertEqual(qw.scales, ((1.0, 1.0), (1.0, 1.0)))
        self.assertEqual(result['activation_scales'][0], (1.0,))
        self.assertEqual(result['output'], [[0, 2], [0, 2]])
        self.assertEqual(result['partials'], [[[0, 0], [0, 0]], [[0, 0], [0, 0]]])

    def test_contract_and_shape_errors_are_rejected(self):
        qx = activation_quantize([[.5, .25, .125]], mode='dynamic_token')
        qw = quantize_w8([[1], [2], [3]], group_size=2)
        padded = quantize_symmetric([[1], [2], [3]], bits=8, group_size=2, pad_to_group=True)
        asymmetric = quantize_asymmetric([[1], [2], [3]], bits=8, group_size=2)
        with self.assertRaisesRegex(ValueError, 'agree on K'):
            integer_w8a8(qx, quantize_w8([[1], [2]]))
        for variant in (padded, asymmetric):
            with self.assertRaisesRegex(ValueError, 'unpadded symmetric INT8'):
                integer_w8a8(qx, variant)
        with self.assertRaisesRegex(ValueError, 'agree on K'):
            fused_dynamic_w8a8([[1, 2, 3], [1, 2]], qw)
        with self.assertRaises(ValueError):
            fused_dynamic_w8a8([[.5, float('nan'), .125]], qw)
        with self.assertRaisesRegex(ValueError, 'N finite values'):
            integer_w8a8(qx, qw, bias=[float('inf')])
        with self.assertRaisesRegex(ValueError, 'must be a boolean'):
            dequantized_w8a8(qx, qw, relu=1)


if __name__ == '__main__':
    unittest.main()
