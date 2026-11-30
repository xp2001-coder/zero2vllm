"""Compare the storage of one logical INT4 Linear in three teaching profiles."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.quantization.checkpoint_abi import (
    AWQ_GEMM,
    AWQ_SLOTS,
    GPTQ_DIRECT,
    GPTQ_V1_MINUS_ONE,
    LogicalInt4Linear,
    dequantize_int4_linear,
    int4_linear,
    pack_int4_linear,
    unpack_int4_linear,
)


DEFAULT_OUTPUT = ROOT / '.local/runs/part-09-quantization/07-checkpoint-abi'
N, K, GROUP_SIZE = 16, 32, 8
GROUPS = K // GROUP_SIZE
LAYOUTS = (GPTQ_DIRECT, GPTQ_V1_MINUS_ONE, AWQ_GEMM)


def lesson_fixture():
    """Create dyadic scales and alternating codes that expose slot/axis errors."""
    codes = [[(n + k) % 16 for k in range(K)] for n in range(N)]
    scales = [[(1 + g + n % 4) / 16 for n in range(N)] for g in range(GROUPS)]
    zeros = [[4 + (g + n) % 8 for n in range(N)] for g in range(GROUPS)]
    inputs = [[1.0] + [0.0] * (K - 1), [0.0] * K]
    inputs[1][1], inputs[1][3], inputs[1][23] = 1.0, -1.0, 0.25
    return LogicalInt4Linear(codes, scales, zeros, GROUP_SIZE), inputs


def _word(n: int):
    return {
        'hex': f'0x{n & 0xffffffff:08X}',
        'signed_i32': n,
        'little_endian_bytes': n.to_bytes(4, 'little', signed=True).hex(' '),
    }


def _row_shape(rows):
    return [len(rows), len(rows[0])]


def _storage(checkpoint):
    qweight = checkpoint.qweight
    qzeros = checkpoint.qzeros
    scales = checkpoint.scales
    g_idx = checkpoint.g_idx
    index_bytes = 0 if g_idx is None else 4 * len(g_idx)
    high_bit_example = 1 if checkpoint.layout == AWQ_GEMM else 8
    bytes_by_tensor = {
        'qweight': 4 * len(qweight) * len(qweight[0]),
        'qzeros': 4 * len(qzeros) * len(qzeros[0]),
        'scales': 2 * len(scales) * len(scales[0]),
        'g_idx': index_bytes,
    }
    return {
        'tensors': {
            'qweight': {'shape': _row_shape(qweight), 'dtype': 'I32'},
            'qzeros': {'shape': _row_shape(qzeros), 'dtype': 'I32'},
            'scales': {'shape': _row_shape(scales), 'dtype': 'F16'},
            'g_idx': None if g_idx is None else {'shape': [len(g_idx)], 'dtype': 'I32'},
        },
        'modeled_bytes_by_tensor': bytes_by_tensor,
        'modeled_payload_bytes': sum(bytes_by_tensor.values()),
        'examples': {
            'qweight[0,0]': _word(qweight[0][0]),
            'qzeros[0,0]': _word(qzeros[0][0]),
            f'qweight[0,{high_bit_example}]': _word(qweight[0][high_bit_example]),
        },
    }


def _max_abs_error(actual, expected):
    return max(abs(a - b) for row_a, row_b in zip(actual, expected)
               for a, b in zip(row_a, row_b))


def run_lab():
    layer, inputs = lesson_fixture()
    # Independent formula from the fixture definitions, without an ABI decoder.
    dense = [
        [((n + k) % 16 - (4 + (k // GROUP_SIZE + n) % 8))
         * (1 + k // GROUP_SIZE + n % 4) / 16 for k in range(K)]
        for n in range(N)
    ]
    expected = [[sum(row[k] * weights[k] for k in range(K)) for weights in dense]
                for row in inputs]

    checkpoints = {layout: pack_int4_linear(layer, layout=layout) for layout in LAYOUTS}
    profiles = {}
    for layout, checkpoint in checkpoints.items():
        restored = unpack_int4_linear(checkpoint)
        profiles[layout] = {
            **_storage(checkpoint),
            'logical_roundtrip_exact': restored == layer,
            'weight_max_abs_error': _max_abs_error(dequantize_int4_linear(restored), dense),
            'linear_max_abs_error': _max_abs_error(int4_linear(inputs, restored), expected),
        }

    legacy_as_direct = replace(checkpoints[GPTQ_V1_MINUS_ONE], layout=GPTQ_DIRECT)
    awq = checkpoints[AWQ_GEMM]
    # Simulate one producer mistake: sequential slot order for the first AWQ word.
    bad_awq_word = (0x76543210, awq.qweight[0][1])
    awq_wrong_order = replace(awq, qweight=(bad_awq_word, *awq.qweight[1:]))

    dynamic = replace(layer, g_idx=tuple(k % GROUPS for k in range(K)))
    dynamic_gptq = pack_int4_linear(dynamic, layout=GPTQ_DIRECT)
    dynamic_output = int4_linear(inputs, dynamic)
    symmetric = replace(
        layer,
        codes=tuple(tuple(1 + (n + k) % 15 for k in range(K)) for n in range(N)),
        zero_points=((8,) * N,) * GROUPS,
    )
    failures = {
        'legacy_read_as_direct': _max_abs_error(
            int4_linear(inputs, unpack_int4_linear(legacy_as_direct)), expected),
        'awq_first_weight_word_written_in_plain_order': _max_abs_error(
            int4_linear(inputs, unpack_int4_linear(awq_wrong_order)), expected),
        'noncontiguous_g_idx_replaced_by_k_div_G': _max_abs_error(dynamic_output, expected),
    }
    did_roundtrip_dynamic = unpack_int4_linear(dynamic_gptq) == dynamic
    codes_unchanged = dynamic_gptq.qweight == checkpoints[GPTQ_DIRECT].qweight
    symmetric_exact = all(
        unpack_int4_linear(pack_int4_linear(symmetric, layout=layout)) == symmetric
        for layout in LAYOUTS
    )
    checked = (
        all(row['logical_roundtrip_exact'] and row['weight_max_abs_error'] == 0
            and row['linear_max_abs_error'] == 0 for row in profiles.values())
        and all(error > 0 for error in failures.values())
        and did_roundtrip_dynamic and codes_unchanged and symmetric_exact
    )
    return {
        'schema_version': 1,
        'experiment': 'cpu_int4_checkpoint_abi',
        'scope': 'Synthetic tensor encoding and decoding with a float64 reference Linear.',
        'logical_shape_N_K': [N, K],
        'group_size': GROUP_SIZE,
        'asymmetric_fixture': {
            'code': '(n+k)%16',
            'scale': '(1+g+n%4)/16',
            'zero_point': '4+(g+n)%8',
            'activation_nonzero_entries_by_row': [
                [[k, value] for k, value in enumerate(row) if value] for row in inputs
            ],
            'linear_reference_output': expected,
        },
        'awq_slot_to_logical_channel': AWQ_SLOTS,
        'profiles': profiles,
        'fault_linear_max_abs_errors': failures,
        'noncontiguous_g_idx': {
            'group_map': dynamic.g_idx,
            'qweight_unchanged': codes_unchanged,
            'logical_roundtrip_exact': did_roundtrip_dynamic,
            'weight_at_n0_k1_contiguous': dense[0][1],
            'weight_at_n0_k1_noncontiguous': dequantize_int4_linear(dynamic)[0][1],
        },
        'symmetric_midpoint_z8_narrow_range_roundtrip_exact': symmetric_exact,
        'verification_passed': checked,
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
    print(f'Checkpoint ABI lab: {output}')
    return 0 if report['verification_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
