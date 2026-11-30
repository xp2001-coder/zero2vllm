"""Reproduce byte-level n-bit examples and an exact INT4 layout conversion."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.quantization.bitstream import (
    deserialize_words, pack_words, serialize_words, unpack_words,
)
from zero2vllm.quantization.checkpoint_abi import (
    AWQ_GEMM, GPTQ_DIRECT, LogicalInt4Linear, int4_linear, pack_int4_linear,
    unpack_int4_linear,
)
from zero2vllm.quantization.repack import repack_int4_linear
from zero2vllm.reference.quantization import pack_int4


DEFAULT_OUTPUT = ROOT / '.local/runs/part-09-quantization/08-bit-packing-serialization-and-repack/bitstream'
STREAM_CASES = (
    ('int3-crossing', 3, (0,) * 10 + (7, 5), False, (0xC0000000, 0x0000000B)),
    ('int5-crossing', 5, (0,) * 6 + (31, 21), False, (0xC0000000, 0x000000AF)),
    ('int6-crossing', 6, (0,) * 5 + (63, 37), False, (0xC0000000, 0x0000025F)),
    ('int7-crossing', 7, (0,) * 4 + (127, 85), False, (0xF0000000, 0x000002AF)),
    ('int3-signed', 3, (-4, -1, 0, 3), True, (0x0000063C,)),
    ('int3-autogptq-block', 3, (0,) * 10 + (5,) + (0,) * 10 + (7,) + (0,) * 10,
     False, (0x40000000, 0x80000001, 0x00000003)),
)


def _hex_word(value):
    return f'0x{value & 0xffffffff:08x}'


def _capture_stream(directory, name, bits, values, signed_codes, golden_words):
    words = pack_words(values, bits, signed_codes=signed_codes)
    path = directory / f'{name}.bin'
    path.write_bytes(serialize_words(words))
    payload = path.read_bytes()
    recovered_words = deserialize_words(payload)
    signed_view = deserialize_words(payload, signed_words=True)
    recovered = unpack_words(recovered_words, len(values), bits, signed_codes=signed_codes)
    return {
        'filename': path.name,
        'bits': bits,
        'count': len(values),
        'signed_codes': signed_codes,
        'values': values,
        'word_hex': [_hex_word(word) for word in recovered_words],
        'i32_view': signed_view,
        'serialized_hex': payload.hex(' '),
        'used_bits': len(values) * bits,
        'padding_bits': len(payload) * 8 - len(values) * bits,
        'roundtrip_exact': recovered == values and serialize_words(signed_view, signed_words=True) == payload,
        'matches_golden_words': recovered_words == golden_words,
    }


def _row_padding():
    # Three output rows of length K=11 using 3-bit codes.
    rows = tuple(tuple((n + k) % 8 for k in range(11)) for n in range(3))
    shared = pack_words(tuple(q for row in rows for q in row), 3)
    per_row = tuple(pack_words(row, 3) for row in rows)
    recovered_rows = tuple(unpack_words(words, 11, 3) for words in per_row)
    return {
        'shape_n_k': [3, 11],
        'bits': 3,
        'flattened_word_count': len(shared),
        'per_row_word_count': len(per_row[0]),
        'flattened_bytes': len(serialize_words(shared)),
        'per_row_total_bytes': sum(len(serialize_words(words)) for words in per_row),
        'per_row_roundtrip_exact': recovered_rows == rows,
    }


def _capture_repack():
    n, k, group_size = 16, 24, 8
    groups = k // group_size
    layer = LogicalInt4Linear(
        [[(3 * out + inc) % 16 for inc in range(k)] for out in range(n)],
        [[(1 + group + out % 4) / 16 for out in range(n)] for group in range(groups)],
        [[(2 * out + group + 1) % 16 for out in range(n)] for group in range(groups)],
        group_size,
    )
    awq = pack_int4_linear(layer, layout=AWQ_GEMM)
    gptq = repack_int4_linear(awq, layout=GPTQ_DIRECT)
    recovered = repack_int4_linear(gptq, layout=AWQ_GEMM)
    restored = unpack_int4_linear(gptq)

    input_channels = (10, 0)
    activations = [[float(inc == selected) for inc in range(k)] for selected in input_channels]
    # Formula from the fixture, independent of the packed decoder.
    expected = [
        [((3 * out + inc) % 16 - (2 * out + inc // group_size + 1) % 16)
         * ((1 + inc // group_size + out % 4) / 16) for out in range(n)]
        for inc in input_channels
    ]
    actual = int4_linear(activations, restored)
    lost_zero_permutation = replace(gptq, qzeros=awq.qzeros)
    wrong = int4_linear(activations, unpack_int4_linear(lost_zero_permutation))
    return {
        'shape_n_k': [n, k],
        'group_size': group_size,
        'qweight_shapes': {
            AWQ_GEMM: [len(awq.qweight), len(awq.qweight[0])],
            GPTQ_DIRECT: [len(gptq.qweight), len(gptq.qweight[0])],
        },
        'qweight_word_0_0': {AWQ_GEMM: _hex_word(awq.qweight[0][0]), GPTQ_DIRECT: _hex_word(gptq.qweight[0][0])},
        'qzeros_word_0_0': {AWQ_GEMM: _hex_word(awq.qzeros[0][0]), GPTQ_DIRECT: _hex_word(gptq.qzeros[0][0])},
        'coordinate_k10_n10': {'source_word': _hex_word(awq.qweight[10][1]), 'source_slot': 1,
                               'target_word': _hex_word(gptq.qweight[1][10]), 'target_slot': 2,
                               'one_hot_output_n10': actual[0][10]},
        'inverse_restored_packed_tensors': recovered == awq,
        'logical_tensors_exact': restored == layer,
        'linear_max_abs_error': max(abs(a - b) for ra, rb in zip(actual, expected) for a, b in zip(ra, rb)),
        'wrong_zero_order_at_k0_n1': {'expected': expected[1][1], 'actual': wrong[1][1]},
    }


def run_lab(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    streams = [_capture_stream(output_dir, *case) for case in STREAM_CASES]
    row_padding = _row_padding()
    repack = _capture_repack()
    int4_values = (-8, -1, 0, 7, -7)
    int4_bytes = pack_int4(int4_values)
    checked = (
        all(case['roundtrip_exact'] and case['matches_golden_words'] for case in streams)
        and int4_bytes == bytes.fromhex('f8 70 09')
        and row_padding['per_row_roundtrip_exact']
        and repack['inverse_restored_packed_tensors'] and repack['logical_tensors_exact']
        and repack['linear_max_abs_error'] == 0
        and repack['wrong_zero_order_at_k0_n1'] == {'expected': 0.0, 'actual': -0.25}
    )
    return {
        'schema_version': 1,
        'scope': 'CPU bitstreams and teaching layouts. No model loader or GPU execution.',
        'wire_contract': {'word_bits': 32, 'byteorder': 'little', 'bit_order': 'least_significant_first'},
        'int4_legacy_fixture': {'values': int4_values, 'encoded_hex': int4_bytes.hex(' ')},
        'bitstreams': streams,
        'row_padding': row_padding,
        'repack': repack,
        'verification_passed': checked,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab(args.output_dir)
    output = args.output_dir / 'summary.json'
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'Bitstream and repack lab: {output}')
    return 0 if report['verification_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
