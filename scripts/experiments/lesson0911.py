"""Reproduce paged KV quantization, GQA and capacity examples on CPU."""

import argparse
import json
import math
from pathlib import Path
from random import Random

from scripts.common import ROOT
from zero2vllm.quantization.kv_cache import QuantizedKVCache, kv_storage_plan
from zero2vllm.reference.kv_geometry import grouped_attention


DEFAULT_OUTPUT = ROOT / '.local/runs/part-09-quantization/11-kv-cache/cpu'
SEED = 111
BLOCK_SIZE, KV_HEADS, QUERY_HEADS, HEAD_DIM = 8, 2, 4, 8
APPEND_ENDS = (7, 9, 17, 33, 65)
CUTOFFS = (1, 7, 8, 9, 17, 33, 65)
ATOL = 1e-12
MODES = (
    ('float', 'float', 'float'),
    ('key_int8', 'int8', 'float'),
    ('value_int8', 'float', 'int8'),
    ('kv_int8', 'int8', 'int8'),
)


def _max_abs(actual, expected):
    return max(abs(a - b) for x, y in zip(actual, expected) for a, b in zip(x, y))


def _scale_placement_witness():
    # Each positive scalar vector quantizes to code 127. Only the scales differ.
    keys, values = [[[1]], [[2]]], [[[1]], [[3]]]
    cache = QuantizedKVCache(1, kv_heads=1, head_dim=1, scale_dtype='float64')
    cache.append(keys, values)
    exact = (1 + 3 * math.e) / (1 + math.e)
    return {
        'query': [[1]],
        'keys': keys,
        'values': values,
        'correct_output': cache.attention([[1]])[0][0],
        'independent_float_output': exact,
        'wrong_ignore_key_scale_before_softmax': 2.0,
        'wrong_use_first_value_scale_for_both_tokens': 1.0,
    }


def _capacity_model():
    # Qwen3-8B dense GQA geometry from the fixed model config used in the lesson.
    layers, heads, dim, block_size = 36, 8, 128, 16
    budget = 2 * 1024**3
    cases = []
    for tokens in (4096, 4097, 8192):
        plan = kv_storage_plan(tokens, block_size, heads, dim)
        a16 = layers * plan['baseline_allocated_bytes']
        int8 = layers * plan['allocated_bytes']
        cases.append({
            'tokens': tokens, 'allocated_tokens': plan['allocated_tokens'], 'tail_tokens': plan['tail_tokens'],
            'a16_bytes_per_token': layers * plan['baseline_bytes_per_token'],
            'int8_bytes_per_token_with_fp32_scales': layers * plan['bytes_per_token'],
            'a16_allocated_bytes': a16, 'int8_allocated_bytes': int8,
            'a16_sequences_at_budget': budget // a16, 'int8_sequences_at_budget': budget // int8,
        })
    return {
        'geometry': {'layers': layers, 'kv_heads': heads, 'head_dim': dim, 'block_size': block_size},
        'kv_budget_bytes': budget,
        'scope': 'Independent full-length sequences, all layers uniform and fully resident. '
                 'No prefix sharing, workspace, allocator reserve or scheduler limits.',
        'cases': cases,
    }


def run_lab():
    rng = Random(SEED)
    keys = [[[rng.randint(-48, 48) / 32 for _ in range(HEAD_DIM)] for _ in range(KV_HEADS)]
            for _ in range(APPEND_ENDS[-1])]
    values = [[[rng.randint(-64, 64) / 32 for _ in range(HEAD_DIM)] for _ in range(KV_HEADS)]
              for _ in range(APPEND_ENDS[-1])]
    keys[0][0] = [0.0] * HEAD_DIM
    values[19][1][3] = 20.0
    query = [[rng.randint(-32, 32) / 16 for _ in range(HEAD_DIM)] for _ in range(QUERY_HEADS)]
    originals = {upto: grouped_attention(query, keys[:upto], values[:upto]) for upto in CUTOFFS}
    cases = []
    for label, key_dtype, value_dtype in MODES:
        cache = QuantizedKVCache(
            BLOCK_SIZE, kv_heads=KV_HEADS, head_dim=HEAD_DIM, key_dtype=key_dtype, value_dtype=value_dtype,
        )
        prefill_range = cache.append(keys[:APPEND_ENDS[0]], values[:APPEND_ENDS[0]])
        output_before_append = cache.attention(query)
        ranges = [prefill_range]
        for start, stop in zip(APPEND_ENDS, APPEND_ENDS[1:]):
            ranges.append(cache.append(keys[start:stop], values[start:stop]))
        prefixes = []
        for upto in CUTOFFS:
            reconstructed_k, reconstructed_v = cache.gather(upto)
            dense = grouped_attention(query, reconstructed_k, reconstructed_v)
            online = cache.attention(query, upto=upto)
            prefixes.append({
                'exclusive_cutoff': upto,
                'online_vs_dense_reconstructed_max_abs': _max_abs(online, dense),
                'output_vs_float_cache_max_abs': _max_abs(online, originals[upto]),
                'output_head_0': online[0],
            })
        cases.append({
            'mode': label,
            'append_ranges': ranges,
            'earlier_output_unchanged_after_append': cache.attention(query, upto=APPEND_ENDS[0]) == output_before_append,
            'resident_storage': cache.storage_plan(),
            'prefixes': prefixes,
        })
    witness = _scale_placement_witness()
    verified = (
        abs(witness['correct_output'] - witness['independent_float_output']) <= ATOL
        and all(case['earlier_output_unchanged_after_append'] for case in cases)
        and all(row['online_vs_dense_reconstructed_max_abs'] <= ATOL
                for case in cases for row in case['prefixes'])
    )
    return {
        'schema_version': 1,
        'scope': 'CPU GQA and analytical cache storage. No device benchmark or model generation.',
        'seed': SEED,
        'fixture': {'block_size': BLOCK_SIZE, 'kv_heads': KV_HEADS, 'query_heads': QUERY_HEADS,
                    'head_dim': HEAD_DIM, 'tokens_appended': APPEND_ENDS[-1], 'query': query},
        'reference_atol': ATOL,
        'scale_placement_witness': witness,
        'cases': cases,
        'capacity_model': _capacity_model(),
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
    print(f"Quantized KV lab: {len(report['cases'])} cache modes, {output}")
    return 0 if report['verification_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
