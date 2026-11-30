"""Reproduce quantized TP shards, expert routing and precision choices on CPU."""

import argparse
import json
import math
from pathlib import Path
from random import Random

from scripts.common import ROOT
from zero2vllm.quantization.bitstream import pack_words
from zero2vllm.quantization.moe import dense_moe_reference, grouped_expert_linear
from zero2vllm.quantization.tensor_contract import calculate_effective_bpw, quantize_symmetric
from zero2vllm.quantization.tensor_parallel import (
    column_parallel_linear,
    column_parallel_shards,
    row_parallel_linear,
    row_parallel_shards,
)
from zero2vllm.quantization.weight_only import PackedWeightOnly, explicit_weight_only_linear


DEFAULT_OUTPUT = ROOT / '.local/runs/part-09-quantization/12-moe-parallel/cpu'
ATOL = 1e-12
ROUTES = (
    ((1, 0.25), (0, 0.75)),
    ((0, 0.5), (1, 0.5)),
    ((2, 0.375), (0, 0.625)),
    ((1, 0.25), (2, 0.75)),
    ((0, 0.25), (1, 0.75)),
)
TOKEN_OWNERS = (0, 0, 1, 1, 0)


def _max_abs(a, b):
    return max(abs(x - y) for a_row, b_row in zip(a, b) for x, y in zip(a_row, b_row))


def _mse(a, b):
    terms = [(x - y)**2 for a_row, b_row in zip(a, b) for x, y in zip(a_row, b_row)]
    return math.fsum(terms) / len(terms)


def _tensor_parallel():
    k, n, group = 7, 13, 3
    group_count = (k + group - 1) // group
    weight = PackedWeightOnly(
        k=k, n=n, bits=4, group_size=group, scheme='asymmetric', scale_dtype='float16',
        qwords=tuple(pack_words(((row + 2 * col) % 16 for col in range(n)), 4)
                     for row in range(k)),
        scales=[[(1 + g + col % 4) / 16 for col in range(n)] for g in range(group_count)],
        zero_points=[[(3 + g + 2 * col) % 16 for col in range(n)] for g in range(group_count)],
    )
    inputs = [[1, 2, 0, 1, -1, 0.5, -2]]
    bias = [0.25] * n
    baseline = [[value + offset for value, offset in zip(row, bias)]
                for row in explicit_weight_only_linear(inputs, weight)]
    aligned_columns = column_parallel_shards(weight, [8])
    columns = column_parallel_shards(weight, [5, 9])
    rows = row_parallel_shards(weight, [3, 6])
    col_out = column_parallel_linear(inputs, columns, bias=bias)
    row_out = row_parallel_linear(inputs, rows, bias=bias)
    row_partials = []
    start = 0
    for shard in rows:
        stop = start + shard.k
        row_partials.append(explicit_weight_only_linear([inputs[0][start:stop]], shard)[0][0])
        start = stop

    bad_cut = None
    try:
        row_parallel_shards(weight, [4])
    except ValueError as error:
        bad_cut = str(error)
    return {
        'weight_shape_k_n': [k, n],
        'group_size': group,
        'base_packed_code_bytes': weight.packed_code_bytes,
        'aligned_n_cut_8_packed_code_bytes': sum(shard.packed_code_bytes for shard in aligned_columns),
        'column': {
            'cuts': [5, 9],
            'local_output_widths': [shard.n for shard in columns],
            'sum_packed_code_bytes': sum(shard.packed_code_bytes for shard in columns),
            'rank_1_first_word': f'0x{columns[1].qwords[0][0]:08x}',
            'rank_1_group_1_scale': columns[1].scales[1],
            'rank_1_group_1_zero_point': columns[1].zero_points[1],
            'max_abs_difference': _max_abs(col_out, baseline),
        },
        'row': {
            'cuts': [3, 6],
            'local_input_widths': [shard.k for shard in rows],
            'sum_packed_code_bytes': sum(shard.packed_code_bytes for shard in rows),
            'bias_n0': bias[0],
            'partials_n0': row_partials,
            'result_n0': row_out[0][0],
            'wrong_bias_per_rank_output_n0': math.fsum(partial + bias[0] for partial in row_partials),
            'max_abs_difference': _max_abs(row_out, baseline),
            'cross_group_cut': {'cut': 4, 'rejected': bad_cut is not None, 'message': bad_cut},
        },
    }


def _expert_placement():
    inputs = [[2, 3], [1, 2], [3, 0], [-1, 2], [0, 4]]
    experts = [
        [[2, 0], [0, 1]], [[0, 1], [-1, 0]],
        [[1, -1], [1, -1]], [[1, 1], [1, 1]],
    ]
    baseline = dense_moe_reference(inputs, experts, ROUTES)
    cases = []
    for owners in ([0, 1, 1, 0], [0, 0, 1, 1]):
        grouped = grouped_expert_linear(
            inputs, experts, ROUTES, expert_owners=owners, token_owners=TOKEN_OWNERS, rank_count=2,
        )
        remote = grouped['remote_route_count']
        cases.append({
            'expert_owners': owners,
            **grouped,
            'max_abs_difference': _max_abs(grouped['output'], baseline),
            # One A16 input and one A16 output vector per remote route, without deduplication.
            'nominal_remote_dispatch_bytes': remote * 2 * len(inputs[0]),
            'nominal_remote_return_bytes': remote * 2 * len(baseline[0]),
        })
    loads = cases[0]['expert_loads']
    return {
        'input': inputs, 'expert_weights': experts, 'routes': ROUTES, 'token_owners': TOKEN_OWNERS,
        'placements': cases, 'nominal_tile_m': 4,
        'expert_tile_rows': [((load + 3) // 4) * 4 for load in loads],
        'route_rows': sum(loads),
    }


def _precision_study():
    rng = Random(112)
    k, n, g = 7, 5, 4
    inputs = [[rng.randint(-24, 24) / 16 for _ in range(k)] for _ in ROUTES]
    gains = (1, 1, 6, 1)
    weights = [
        [[gain * rng.randint(-29, 31) / 16 for _ in range(n)] for _ in range(k)]
        for gain in gains
    ]
    full_precision = dense_moe_reference(inputs, weights, ROUTES)
    variants = {
        bits: [quantize_symmetric(w, bits=bits, axis=0, group_size=g, scale_dtype='float16')
               for w in weights]
        for bits in (4, 8)
    }
    policies = [(4,) * len(weights)] + [
        tuple(8 if e == selected else 4 for e in range(len(weights)))
        for selected in range(len(weights))
    ] + [(8,) * len(weights)]
    cases = []
    for bits_by_expert in policies:
        selected = [variants[bits][e] for e, bits in enumerate(bits_by_expert)]
        grouped = grouped_expert_linear(inputs, selected, ROUTES)
        dense_same_weights = dense_moe_reference(inputs, selected, ROUTES)
        cases.append({
            'bits_by_expert': bits_by_expert,
            'modeled_weight_payload_bytes': sum(calculate_effective_bpw(w)['estimated_bytes'] for w in selected),
            'fixed_route_mse_vs_float': _mse(grouped['output'], full_precision),
            'grouped_vs_same_quantized_dense_max_abs': _max_abs(grouped['output'], dense_same_weights),
        })
    return {
        'seed': 112, 'weight_shape_k_n': [k, n], 'group_size': g,
        'expert_weight_gains': gains,
        'fixed_routes': ROUTES,
        'expert_loads': grouped['expert_loads'],
        'policies': cases,
    }


def run_lab():
    tp = _tensor_parallel()
    ep = _expert_placement()
    mixed = _precision_study()
    verified = (
        tp['column']['max_abs_difference'] <= ATOL and tp['row']['max_abs_difference'] <= ATOL
        and tp['row']['cross_group_cut']['rejected']
        and all(row['max_abs_difference'] <= ATOL for row in ep['placements'])
        and all(case['grouped_vs_same_quantized_dense_max_abs'] <= ATOL for case in mixed['policies'])
    )
    return {
        'schema_version': 1,
        'scope': 'CPU tensor sharding and logical expert placement. No collectives or device timing.',
        'reference_atol': ATOL,
        'tensor_parallel': tp,
        'expert_placement': ep,
        'mixed_precision': mixed,
        'verification_passed': verified,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / 'summary.json'
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'MoE and quantized TP lab: {output}')
    return 0 if report['verification_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
