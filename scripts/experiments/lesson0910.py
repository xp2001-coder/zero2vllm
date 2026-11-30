"""Compare INT8 K-partials, reconstructed Linear and token-local quantization."""

import argparse
import json
from pathlib import Path
from random import Random

from scripts.common import ROOT
from zero2vllm.quantization.activation import activation_counts, activation_quantize
from zero2vllm.quantization.low_precision_gemm import (
    dequantized_w8a8,
    fused_dynamic_w8a8,
    integer_w8a8,
    quantize_w8,
)
from zero2vllm.reference.quantization import matmul


DEFAULT_OUTPUT = ROOT / '.local/runs/part-09-quantization/10-low-precision-gemm/cpu'
SEED = 110
TOLERANCE = 1e-12


def _max_abs(actual, expected):
    return max(abs(a - b) for actual_row, expected_row in zip(actual, expected)
               for a, b in zip(actual_row, expected_row))


def _epilogue(rows, bias, relu):
    return [[max(0.0, value + offset) if relu else value + offset
             for value, offset in zip(row, bias)] for row in rows]


def _case(inputs, original, encoded_a, encoded_w, mode, bias, relu):
    separate = integer_w8a8(encoded_a, encoded_w, bias=bias, relu=relu)
    dense = dequantized_w8a8(encoded_a, encoded_w, bias=bias, relu=relu)
    token_local = None
    if mode == 'dynamic_token':
        fused = fused_dynamic_w8a8(inputs, encoded_w, bias=bias, relu=relu)
        token_local = {
            'partial_sums_exact': fused['partials'] == separate['partials'],
            'activation_scales_exact': fused['activation_scales'] == separate['activation_scales'],
            'max_output_abs_difference': _max_abs(fused['output'], separate['output']),
            'peak_activation_code_elements': fused['peak_activation_code_elements'],
        }
    return {
        'activation_mode': mode,
        'activation_group_size': encoded_a.group_size,
        'weight_group_size': encoded_w.group_size,
        'epilogue': 'bias_relu' if relu else 'bias',
        'k_intervals': separate['k_bounds'],
        'signed_int32_worst_case_per_interval': separate['accumulator_bound_per_group'],
        'activation_scales': separate['activation_scales'],
        'activation_counts': activation_counts(inputs, encoded_a),
        'first_output_integer_partials': separate['partials'][0][0],
        'integer_vs_reconstructed_dense_max_abs': _max_abs(separate['output'], dense),
        'quantized_vs_original_max_abs': _max_abs(separate['output'], _epilogue(original, bias, relu)),
        'output': separate['output'],
        'materialized_activation_code_elements': separate['peak_activation_code_elements'],
        'token_local_quantization': token_local,
    }


def _scaling_witness():
    # The unscaled integer partials cancel, but their scale products differ.
    activations = activation_quantize([[127, 0, -127, 0, 0]], mode='dynamic_token')
    weights = quantize_w8([[127], [0], [254], [0], [0]], group_size=2)
    result = integer_w8a8(activations, weights)
    partials = result['partials'][0][0]
    incorrect = sum(partials) * activations.scales[0][0] * weights.scales[0][0]
    with_relu = integer_w8a8(activations, weights, bias=[0.5], relu=True)
    return {
        'k_intervals': result['k_bounds'],
        'activation_codes': activations.q[0],
        'weight_codes': [row[0] for row in weights.q],
        'activation_scale': activations.scales[0][0],
        'weight_scales': [row[0] for row in weights.scales],
        'integer_partials': partials,
        'wrong_sum_then_scale': incorrect,
        'correct_scale_then_sum': result['output'][0][0],
        'correct_bias_half_and_relu': with_relu['output'][0][0],
    }


def run_lab():
    rng = Random(SEED)
    m, k, n = 4, 7, 5
    weights = [[rng.randint(-96, 96) / 64 for _ in range(n)] for _ in range(k)]
    inputs = [[rng.randint(-64, 64) / 64 for _ in range(k)] for _ in range(m)]
    inputs[1] = [0.0] * k
    inputs[2][4] = 5.0
    calibration = [[0.5, -0.25, 0.125, -0.5, 0.25, 0.0, 0.25]]
    bias = [0.25, -0.5, 0.125, 0.0, 0.5]
    original = matmul(inputs, weights)
    modes = {
        'dynamic_token': activation_quantize(inputs, mode='dynamic_token'),
        'dynamic_token_block': activation_quantize(inputs, mode='dynamic_token_block', block_size=3),
        'static_tensor': activation_quantize(inputs, mode='static_tensor', calibration=calibration),
    }
    cases = []
    for group_size in (None, 4):
        encoded_w = quantize_w8(weights, group_size=group_size)
        for mode, encoded_a in modes.items():
            cases.extend(_case(inputs, original, encoded_a, encoded_w, mode, bias, relu)
                         for relu in (False, True))
    witness = _scaling_witness()
    token_local = [case['token_local_quantization'] for case in cases
                   if case['token_local_quantization'] is not None]
    verified = (
        all(case['integer_vs_reconstructed_dense_max_abs'] <= TOLERANCE for case in cases)
        and all(row['partial_sums_exact'] and row['activation_scales_exact']
                and row['max_output_abs_difference'] == 0 for row in token_local)
        and witness['wrong_sum_then_scale'] == 0
        and witness['correct_scale_then_sum'] == -16129
        and witness['correct_bias_half_and_relu'] == 0
    )
    return {
        'schema_version': 1,
        'scope': 'CPU arithmetic and logical intermediate counts. Device timing is a separate experiment.',
        'seed': SEED,
        'fixture': {'m': m, 'k': k, 'n': n, 'inputs': inputs, 'weights': weights,
                    'calibration': calibration, 'bias': bias},
        'reference_atol': TOLERANCE,
        'scaling_witness': witness,
        'int32_safe_worst_case_terms_for_signed_127': ((1 << 31) - 1) // (127**2),
        'cases': cases,
        'verification_passed': verified,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / 'summary.json'
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n',
                      encoding='utf-8', newline='\n')
    print(f"Low precision GEMM CPU lab: {len(report['cases'])} cases, {output}")
    return 0 if report['verification_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
