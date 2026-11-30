"""Check fixed-grid INT8 algebra and independent mixed-weight selection."""
import copy
import json
import unittest

from scripts.experiments.lesson0905 import DEFAULT_INPUT, make_report
from zero2vllm.quantization.activation import (
    activation_counts,
    activation_quantize,
    binary16,
    choose_policy,
    integer_linear,
    weight_variant,
)
from zero2vllm.quantization.tensor_contract import QuantizedTensor, dequantize
from zero2vllm.reference.quantization import matmul


class ActivationTests(unittest.TestCase):
    def test_static_range_exceedance_is_distinct_from_endpoint_count(self):
        x = [[-1, 1, 1.125, -1.5]]
        qx = activation_quantize(x, mode='static_tensor', calibration=[[-1, 1, 0, 0]])
        self.assertEqual(qx.scales, ((1/127,),))
        self.assertEqual(qx.q, ((-127, 127, 127, -127),))
        self.assertEqual(activation_counts(x, qx),
                         dict(elements=4, range_exceedances=2, endpoint_codes=4))

    def test_dynamic_row_isolates_other_rows_but_not_other_channels(self):
        x = [[120, 0.125, .25], [1, .5, .25]]
        token = activation_quantize(x, mode='dynamic_token')
        alone = activation_quantize([x[1]], mode='dynamic_token')
        self.assertEqual(token.q[1:], alone.q)
        self.assertEqual(token.scales[1:], alone.scales)
        self.assertEqual(token.q[0], (127, 0, 0))
        block = activation_quantize(x, mode='dynamic_token_block', block_size=2)
        self.assertEqual(block.q[0], (127, 0, 127))
        self.assertEqual(dequantize(block)[0][2], .25)

    def test_zero_groups_and_ties_to_even(self):
        zero = activation_quantize([[0, 0, 0]], mode='dynamic_token_block', block_size=2)
        self.assertEqual(zero.scales, ((1.0, 1.0),))
        self.assertEqual(zero.q, ((0, 0, 0),))
        ties = activation_quantize([[.5, 1.5, -.5, -1.5]], mode='static_tensor',
                                   calibration=[[127, 0, 0, 0]])
        self.assertEqual(ties.q, ((0, 2, 0, -2),))

    def test_integer_linear_dequantizes_each_group_after_the_dot(self):
        qx = QuantizedTensor((2, 3), 1, 2, 8, 'symmetric', 'float64', False,
                             ((2, -3, 4), (-1, 5, -2)), ((.5, 2), (.25, .125)), ((0, 0), (0, 0)))
        qw = QuantizedTensor((3, 2), 0, 3, 8, 'symmetric', 'float64', False,
                             ((2, -1), (1, 3), (-5, 4)), ((3, .25),), ((0, 0),))
        result = integer_linear(qx, qw)
        self.assertEqual(result['k_bounds'], [(0, 2), (2, 3)])
        self.assertEqual(result['partials'], [[[1, -20], [-11, 16]], [[3, 10], [16, -8]]])
        self.assertTrue(all(type(v) is int for row in result['partials'] for terms in row for v in terms))
        self.assertEqual(result['output'], [[-118.5, 6.625], [6.0, .75]])

    def test_integer_and_dense_qdq_agree_with_three_granularities(self):
        x = [[.4, 2, -.3], [-.07, .01, .04]]
        w = [[.62, .21], [.33, -.2], [-.15, -.06]]
        qw = weight_variant(w, 8)['encoded']
        for mode, kwargs in [('static_tensor', {'calibration': [[1, 1, 1]]}),
                             ('dynamic_token', {}),
                             ('dynamic_token_block', {'block_size': 2})]:
            with self.subTest(mode=mode):
                qx = activation_quantize(x, mode=mode, **kwargs)
                expected = matmul(dequantize(qx), dequantize(qw))
                for actual_row, expected_row in zip(integer_linear(qx, qw)['output'], expected):
                    for actual, want in zip(actual_row, expected_row):
                        self.assertAlmostEqual(actual, want, places=12)

    def test_rejects_missing_or_incompatible_contract(self):
        with self.assertRaises(ValueError):
            activation_quantize([[1, 2]], mode='static_tensor', calibration=[[1, 2, 3]])
        with self.assertRaises(ValueError):
            activation_quantize([[1]], mode='dynamic_token_block', block_size=0)
        with self.assertRaises(ValueError):
            activation_quantize([[1]], mode='dynamic_token', calibration=[[1]])
        with self.assertRaises(ValueError):
            integer_linear(activation_quantize([[1, 2]], mode='dynamic_token'),
                           weight_variant([[1]], 8)['encoded'])

    def test_w16_uses_binary16_and_w4_counts_odd_payload_byte_rounding(self):
        self.assertEqual(binary16([[1 + 2**-12]]), [[1.0]])
        with self.assertRaises(ValueError):
            binary16([[1e9]])
        variant = weight_variant([[1], [.1], [.01]], 4)
        self.assertEqual(variant['value_bytes'], 2)
        self.assertEqual(variant['scale_bytes'], 4)
        self.assertEqual(variant['logical_bytes'], 6)


class PolicyTests(unittest.TestCase):
    def test_budget_and_quality_choose_different_points(self):
        a = dict(bits=[4], logical_bytes=10, selection_nmse=.02)
        b = dict(bits=[8], logical_bytes=14, selection_nmse=.009)
        c = dict(bits=[16], logical_bytes=20, selection_nmse=.001)
        rows = [a, b, c]
        self.assertIs(choose_policy(rows, max_bytes=15), b)
        self.assertIs(choose_policy(rows, max_nmse=.01), b)
        self.assertIs(choose_policy(rows, max_bytes=20), c)
        self.assertIs(choose_policy(rows, max_nmse=.03), a)
        self.assertIsNone(choose_policy(rows, max_bytes=5))
        self.assertIsNone(choose_policy(rows, max_nmse=0))

    def test_fixture_exposes_interactions_and_heldout_limit_failure(self):
        fixture = json.loads(DEFAULT_INPUT.read_text(encoding='utf-8'))
        report = make_report(fixture)
        mixed = report['mixed_precision']
        self.assertEqual(len(mixed['policies']), 27)
        self.assertEqual(mixed['fixed_memory']['bits'], [4, 8, 8])
        self.assertEqual(mixed['fixed_quality']['bits'], [4, 4, 8])
        self.assertLessEqual(mixed['fixed_memory']['logical_bytes'], mixed['max_bytes'])
        self.assertLessEqual(mixed['fixed_quality']['selection_nmse'], mixed['max_nmse'])
        self.assertGreater(mixed['fixed_quality']['held_out_nmse'], mixed['max_nmse'])
        self.assertNotAlmostEqual(mixed['all_w4_additive_proxy_nmse'],
                                  mixed['all_w4']['selection_nmse'], places=4)
        self.assertEqual(mixed['all_w4']['logical_bytes'], 140)
        self.assertEqual(mixed['all_fp16']['logical_bytes'], 272)

    def test_heldout_changes_evaluation_but_does_not_change_choices(self):
        fixture = json.loads(DEFAULT_INPUT.read_text(encoding='utf-8'))
        changed = copy.deepcopy(fixture)
        changed['network']['held_out'] = changed['network']['selection']
        left = make_report(fixture)['mixed_precision']
        right = make_report(changed)['mixed_precision']
        for key in ('fixed_memory', 'fixed_quality'):
            self.assertEqual(left[key]['bits'], right[key]['bits'])
            self.assertEqual(left[key]['selection_nmse'], right[key]['selection_nmse'])
            self.assertNotAlmostEqual(left[key]['held_out_nmse'], right[key]['held_out_nmse'])


if __name__ == '__main__':
    unittest.main()
