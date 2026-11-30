"""Compare dense, explicit-DQ and tiled-DQ weight-only Linear on CPU."""

import argparse
import json
from pathlib import Path
from random import Random

from scripts.common import ROOT
from zero2vllm.quantization.weight_only import (
    explicit_weight_only_linear,
    float_linear,
    quantize_packed_weights,
    round_a16,
    tiled_weight_only_linear,
)


DEFAULT_OUTPUT = ROOT / '.local/runs/part-09-quantization/09-weight-only/cpu'
SEED = 99
K, N, GROUP_SIZE = 19, 13, 8
M_SWEEP = (1, 4, 16, 64)
TILE_M, TILE_K, TILE_N = 4, 8, 8


def _max_abs_error(actual, expected):
    return max(abs(got - want) for row, ref in zip(actual, expected)
               for got, want in zip(row, ref))


def _case(inputs, weights, packed, dtype):
    m = len(inputs)
    original = float_linear(inputs, weights, dtype=dtype)
    explicit = explicit_weight_only_linear(inputs, packed, dtype=dtype)
    tiled = tiled_weight_only_linear(
        inputs, packed, dtype=dtype, tile_m=TILE_M, tile_k=TILE_K, tile_n=TILE_N,
    )
    return {
        'm': m,
        'k': packed.k,
        'n': packed.n,
        'weight_bits': packed.bits,
        'scheme': packed.scheme,
        'activation_dtype': dtype,
        'scale_dtype': packed.scale_dtype,
        'explicit_vs_original_max_abs': _max_abs_error(explicit, original),
        'tiled_vs_explicit_max_abs': _max_abs_error(tiled, explicit),
        'output_0_0': {
            'original': original[0][0],
            'explicit': explicit[0][0],
            'tiled': tiled[0][0],
        },
        'packed_code_bytes': packed.packed_code_bytes,
        # These counts follow the loops. They are not measured allocation or HBM traffic.
        'explicit_dense_dq_values': packed.k * packed.n,
        'tiled_dq_values_across_m_tiles': ((m + TILE_M - 1) // TILE_M) * packed.k * packed.n,
        'tiled_max_dq_fragment_values': min(TILE_K, packed.k) * min(TILE_N, packed.n),
    }


def run_lab():
    rng = Random(SEED)
    weights = [[rng.randint(-57, 73) / 64 for _ in range(N)] for _ in range(K)]
    inputs = [[rng.randint(-48, 48) / 64 for _ in range(K)] for _ in range(max(M_SWEEP))]
    cases = []
    for dtype in ('float16', 'bfloat16'):
        rounded_weights = round_a16(weights, dtype=dtype)
        for bits in (4, 8):
            for scheme in ('symmetric', 'asymmetric'):
                packed = quantize_packed_weights(
                    rounded_weights, bits=bits, group_size=GROUP_SIZE, scheme=scheme,
                    scale_dtype='float16',
                )
                cases.extend(_case(inputs[:m], rounded_weights, packed, dtype) for m in M_SWEEP)
    return {
        'schema_version': 1,
        'scope': 'CPU math, modeled fragment sizes and operation counts. No device timing.',
        'matrix_convention': 'X[M,K] @ W[K,N]',
        'seed': SEED,
        'fixture': {'k': K, 'n': N, 'group_size': GROUP_SIZE, 'm_sweep': M_SWEEP},
        'tile': {'m': TILE_M, 'k': TILE_K, 'n': TILE_N},
        'cases': cases,
        'verification_passed': all(case['tiled_vs_explicit_max_abs'] == 0 for case in cases),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / 'summary.json'
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f"Weight-only CPU lab: {len(report['cases'])} cases, {output}")
    return 0 if report['verification_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
