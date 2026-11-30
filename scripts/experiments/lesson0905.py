"""Reproduce the lesson 9.5 CPU activation and mixed-weight experiments."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.quantization import QuantizedModelPassport
from zero2vllm.quantization.activation import (
    activation_counts,
    activation_quantize,
    binary16,
    choose_policy,
    integer_linear,
    run_weight_network,
    weight_variant,
)
from zero2vllm.quantization.calibration import digest, error_metrics
from zero2vllm.quantization.tensor_contract import dequantize
from zero2vllm.reference.quantization import matmul
from zero2vllm.reference.quantization_overview import fp32_matrix


LESSON = ROOT / 'docs/chapters/part-09-quantization/05-activation-quantization-and-mixed-precision'
DEFAULT_INPUT = LESSON / 'data/fixture.json'
DEFAULT_OUTPUT = ROOT / '.local/runs/part-09-quantization/05-activation'
PRECISIONS = (4, 8, 16)


def compare_activations(fixture):
    w = fp32_matrix(fixture['weight'])
    w8 = weight_variant(w, 8)
    qw = w8['encoded']
    w4 = weight_variant(w, 4)
    calibration = fixture['calibration']
    block_size = fixture['block_size']
    splits = {}
    for name, values in fixture['eval'].items():
        x = fp32_matrix(values)
        reference = matmul(x, w)
        w8_reference = matmul(x, w8['values'])
        x16 = binary16(x)
        methods = {}
        for label, variant in [('w4a16', w4), ('w8a16', w8)]:
            output = matmul(x16, binary16(variant['values']))
            methods[label] = dict(output=output, output_error=error_metrics(reference, output))
        for mode, options in [
            ('static_tensor', dict(calibration=calibration)),
            ('dynamic_token', {}),
            ('dynamic_token_block', dict(block_size=block_size)),
        ]:
            qx = activation_quantize(x, mode=mode, **options)
            linear = integer_linear(qx, qw)
            restored = dequantize(qx)
            output = linear['output']
            methods[mode] = dict(
                **linear,
                codes=qx.q,
                scales=qx.scales,
                scale_shape=[len(qx.scales), len(qx.scales[0])],
                activation_counts=activation_counts(x, qx),
                restored_activations=restored,
                activation_error=error_metrics(x, restored),
                output_error=error_metrics(reference, output),
                output_error_at_fixed_w8=error_metrics(w8_reference, output),
            )
        splits[name] = dict(input=x, reference_output=reference, w8_reference_output=w8_reference,
                            methods=methods)
    return dict(
        comparison_scope='All W8A8 modes share exactly one symmetric per-output W8 grid.',
        reference='Original FP32 input values promoted to float64 for arithmetic.',
        w4a16_execution='A and restored W rounded to IEEE binary16, multiplied and summed in Python float64.',
        w8a8_execution='Python integer partial sums, each multiplied by its own A scale and W scale.',
        zero_point=0,
        block_size=block_size,
        calibration_rows=len(calibration),
        weight_int4=w4['encoded'].to_dict(),
        weight_int8=qw.to_dict(),
        splits=splits,
    )


def compare_policies(fixture):
    weights = [fp32_matrix(w) for w in fixture['weights']]
    if len(weights) != 3:
        raise ValueError('The lesson enumerates exactly three Linear layers')
    selection = fp32_matrix(fixture['selection'])
    held_out = fp32_matrix(fixture['held_out'])
    reference_s = run_weight_network(selection, weights)
    reference_h = run_weight_network(held_out, weights)
    if not all(math.fsum(v*v for row in out for v in row) for out in (reference_s, reference_h)):
        raise ValueError('The selection and held-out reference outputs need positive energy for NMSE')
    variants = [{bits: weight_variant(w, bits) for bits in PRECISIONS} for w in weights]
    policies = []
    for bits in product(PRECISIONS, repeat=len(weights)):
        selected = [v[p] for v, p in zip(variants, bits)]
        model = [entry['values'] for entry in selected]
        policies.append(dict(bits=list(bits),
            weight_value_bytes=sum(entry['value_bytes'] for entry in selected),
            weight_scale_bytes=sum(entry['scale_bytes'] for entry in selected),
            logical_bytes=sum(entry['logical_bytes'] for entry in selected),
            selection_nmse=error_metrics(reference_s, run_weight_network(selection, model))['nmse']))

    def evaluate_held_out(policy):
        if policy is None:
            return None
        model = [v[p]['values'] for v, p in zip(variants, policy['bits'])]
        return dict(**policy, held_out_nmse=error_metrics(reference_h, run_weight_network(held_out, model))['nmse'])

    by_bits = {tuple(row['bits']): row for row in policies}
    all_fp16 = by_bits[(16,)*len(weights)]
    all_w4 = by_bits[(4,)*len(weights)]
    all_w8 = by_bits[(8,)*len(weights)]
    sensitivity = []
    for layer, w in enumerate(weights):
        isolated = {}
        for bits in (4, 8):
            trial = [16]*len(weights)
            trial[layer] = bits
            isolated[str(bits)] = by_bits[tuple(trial)]['selection_nmse']
        sensitivity.append(dict(layer=layer, weight_shape=[len(w), len(w[0])],
                                one_layer_selection_nmse=isolated))
    base = all_fp16['selection_nmse']
    summed = base + math.fsum(row['one_layer_selection_nmse']['4']-base for row in sensitivity)
    return dict(
        layers=len(weights),
        selection_rows=len(selection),
        held_out_rows=len(held_out),
        scope='Weights vary. All activations use float64 arithmetic. Cost includes each packed logical weight buffer and FP32 scales only.',
        sensitivity=sensitivity,
        all_w4=evaluate_held_out(all_w4),
        all_w8=evaluate_held_out(all_w8),
        all_fp16=evaluate_held_out(all_fp16),
        all_w4_additive_proxy_nmse=summed,
        max_bytes=fixture['max_bytes'],
        max_nmse=fixture['max_nmse'],
        fixed_memory=evaluate_held_out(choose_policy(policies, max_bytes=fixture['max_bytes'])),
        fixed_quality=evaluate_held_out(choose_policy(policies, max_nmse=fixture['max_nmse'])),
        policies=policies,
    )


def make_report(fixture):
    if fixture['schema_version'] != 1:
        raise ValueError('Unsupported fixture schema version')
    return dict(
        schema_version=1,
        fixture_sha256=digest(fixture),
        gpu_validated=False,
        real_model_evaluated=False,
        activation_comparison=compare_activations(fixture['activation']),
        mixed_precision=compare_policies(fixture['network']),
    )


def make_passport(report):
    facts = {
        'provenance': {
            'model': 'Small synthetic Linear and three-layer Linear/ReLU network',
            'algorithm': 'Symmetric amax RTN with static-tensor and dynamic row/K-block A8 grids',
            'calibration_dataset': {'fixture_sha256': report['fixture_sha256']},
        },
        'numerical': {
            'weight_representation': 'W4 [-7,7], W8 [-127,127], or binary16',
            'activation_representation': '[-127,127] for W8A8; binary16 endpoints in W4A16; float64 in mixed-weight network',
            'group_axis': 'K along axis 1 of X[M,K] and axis 0 of W[K,N]',
            'scale_dtype': 'float64 A; float32 W',
            'scale_granularity': 'Static tensor / dynamic token / dynamic token K-block A; per-output W',
            'zero_point': 0,
            'rounding': 'nearest to even',
        },
        'execution': {
            'multiply_dtype': 'Python integers in W8A8; float64 in W4A16 and policy comparison',
            'accumulator_dtype': 'Unbounded Python integer K-partials in W8A8; float64 final reduction',
            'output_dtype': 'float64',
            'runtime': 'Offline CPU reference, unpacked codes, no kernel launch',
        },
    }
    passport = QuantizedModelPassport('lesson-9.5-activation-and-precision', 'CPU synthetic reference')
    for section, entries in facts.items():
        for field, value in entries.items():
            passport.record(section, field, status='verified', observed=value, evidence=('summary.json',))
    for field in ('checkpoint_format', 'packing', 'repack', 'linear_backend', 'actual_kernel'):
        passport.record('execution', field, status='not_applicable', note='Offline math reference')
    return passport.to_dict()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        if any(args.input.resolve() == (args.output_dir/name).resolve()
               for name in ('summary.json', 'cpu-passport.json')):
            raise ValueError('The output files must not overwrite the input fixture')
        report = make_report(json.loads(args.input.read_text(encoding='utf-8')))
        passport = make_passport(report)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, value in [('summary.json', report), ('cpu-passport.json', passport)]:
            (args.output_dir/name).write_text(
                json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(2, f'Invalid fixture or output: {exc}\n')
    print('CPU synthetic references:', args.output_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
