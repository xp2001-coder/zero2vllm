import math
from random import Random
import unittest
from unittest.mock import patch

from zero2vllm.quantization.kv_cache import QuantizedKVCache, kv_storage_plan
from zero2vllm.reference.kv_geometry import grouped_attention


class QuantizedKVCacheTests(unittest.TestCase):
    def assert_output_close(self, actual, expected):
        self.assertEqual([len(row) for row in actual], [len(row) for row in expected])
        for actual_row, expected_row in zip(actual, expected):
            for x, y in zip(actual_row, expected_row):
                self.assertTrue(math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-12), (x, y))

    def test_per_token_head_role_scales_and_ties(self):
        cache = QuantizedKVCache(2, kv_heads=2, head_dim=3)
        keys = [[[127, 0.5, -127], [0, 0, 0]],
                [[31.75, 0.125, -31.75], [254, 3, -254]]]
        values = [[[254, 3, -254], [0, -63.5, 63.5]],
                  [[0, 0, 0], [-127, 1.5, 127]]]
        self.assertEqual(cache.append(keys, values), (0, 2))
        self.assertEqual(cache.gather(), (
            [[[127, 0, -127], [0, 0, 0]], [[31.75, 0, -31.75], [254, 4, -254]]],
            [[[254, 4, -254], [0, -63.5, 63.5]], [[0, 0, 0], [-127, 2, 127]]],
        ))

    def test_isolating_k_and_v_keeps_the_other_role_unrounded(self):
        keys = [[[127, 0.500000001]]]
        values = [[[254, 3.000000001]]]
        k_only = QuantizedKVCache(2, kv_heads=1, head_dim=2, value_dtype='float')
        v_only = QuantizedKVCache(2, kv_heads=1, head_dim=2, key_dtype='float')
        for cache in (k_only, v_only):
            cache.append(keys, values)
        self.assertEqual(k_only.gather(), ([[[127, 0]]], values))
        self.assertEqual(v_only.gather(), (keys, [[[254, 4]]]))

    def test_gqa_online_output_matches_independent_dense_oracle_across_pages(self):
        rng = Random(111)
        keys = [[[rng.uniform(-3, 3) for _ in range(3)] for _ in range(2)] for _ in range(5)]
        values = [[[rng.uniform(-3, 3) for _ in range(3)] for _ in range(2)] for _ in range(5)]
        query = [[rng.uniform(-4, 4) for _ in range(3)] for _ in range(4)]
        for block_size in (1, 2, 3, 9):
            cache = QuantizedKVCache(block_size, kv_heads=2, head_dim=3)
            self.assertEqual(cache.append(keys[:2], values[:2]), (0, 2))
            self.assertEqual(cache.append(keys[2:], values[2:]), (2, 5))
            for upto in range(1, 6):
                with self.subTest(block_size=block_size, upto=upto):
                    reconstructed_keys, reconstructed_values = cache.gather(upto)
                    self.assert_output_close(
                        cache.attention(query, upto=upto),
                        grouped_attention(query, reconstructed_keys, reconstructed_values),
                    )

    def test_causal_cut_inside_a_page_does_not_consume_future_values(self):
        cache = QuantizedKVCache(2, kv_heads=1, head_dim=1)
        cache.append([[[0]], [[0]], [[0]]], [[[1]], [[3]], [[8]]])
        self.assertAlmostEqual(cache.attention([[1]], upto=3)[0][0], 4, places=6)
        cache.append([[[100]]], [[[1_000_000]]])
        # The cutoff slices the second page before decoding its future token.
        with patch.object(cache, 'gather', side_effect=AssertionError('Should read pages online')):
            self.assertAlmostEqual(cache.attention([[1]], upto=3)[0][0], 4, places=6)
            self.assertGreater(cache.attention([[1]])[0][0], 900_000)

    def test_online_merge_rescales_old_state_after_larger_page_max(self):
        cache = QuantizedKVCache(1, kv_heads=1, head_dim=1, key_dtype='float', value_dtype='float')
        cache.append([[[-1_000]], [[1_000]]], [[[1]], [[7]]])
        self.assertEqual(cache.attention([[1_000]]), [[7]])
        self.assertEqual(cache.attention([[-1_000]]), [[1]])

    def test_capacity_distinguishes_valid_payload_metadata_and_page_tail(self):
        plan = kv_storage_plan(5, 4, 8, 128)
        self.assertEqual((plan['valid_tokens'], plan['pages'], plan['allocated_tokens'],
                          plan['tail_tokens']), (5, 2, 8, 3))
        self.assertEqual(plan['valid_code_bytes'], 5 * 2048)
        self.assertEqual(plan['valid_scale_bytes'], 5 * 64)
        self.assertEqual(plan['allocated_bytes'], 8 * 2112)
        self.assertEqual(plan['baseline_allocated_bytes'], 8 * 4096)
        mixed = kv_storage_plan(5, 4, 8, 128, key_dtype='float', scale_dtype='float16')
        self.assertEqual(mixed['valid_code_bytes'], 5 * 1024)
        self.assertEqual(mixed['valid_float_bytes'], 5 * 2048)
        self.assertEqual(mixed['valid_scale_bytes'], 5 * 16)
        self.assertEqual(mixed['allocated_bytes'], 8 * 3088)
        self.assertEqual(kv_storage_plan(0, 4, 8, 128)['allocated_bytes'], 0)

    def test_bad_chunk_does_not_publish_either_role(self):
        cache = QuantizedKVCache(2, kv_heads=1, head_dim=1, scale_dtype='float16')
        cache.append([[[1]]], [[[1]]])
        old = cache.gather()
        with self.assertRaisesRegex(ValueError, 'underflow'):
            cache.append([[[4]], [[5]]], [[[1]], [[1e-9]]])
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.gather(), old)
        self.assertEqual(cache.append([[[4]], [[5]]], [[[2]], [[3]]]), (1, 3))
        self.assertEqual(cache.storage_plan()['allocated_tokens'], 4)

    def test_reads_are_copies_and_appended_inputs_are_owned(self):
        keys, values = [[[5.0]]], [[[7.0]]]
        cache = QuantizedKVCache(2, kv_heads=1, head_dim=1, key_dtype='float', value_dtype='float')
        cache.append(keys, values)
        keys[0][0][0] = -1
        result = cache.gather()
        result[1][0][0][0] = -1
        self.assertEqual(cache.gather(), ([[[5.0]]], [[[7.0]]]))

    def test_invalid_shape_prefix_and_query_are_rejected(self):
        cache = QuantizedKVCache(4, kv_heads=2, head_dim=2)
        self.assertEqual(cache.gather(), ([], []))
        with self.assertRaisesRegex(ValueError, 'at least one visible'):
            cache.attention([[0, 0], [0, 0]])
        with self.assertRaisesRegex(ValueError, 'matching nonempty'):
            cache.append([[[1, 2], [3, 4]]], [])
        with self.assertRaisesRegex(ValueError, 'kv_heads'):
            cache.append([[[1, 2]]], [[[1, 2]]])
        cache.append([[[1, 2], [3, 4]]], [[[1, 2], [3, 4]]])
        with self.assertRaisesRegex(ValueError, 'written prefix'):
            cache.gather(2)
        with self.assertRaisesRegex(ValueError, 'written prefix'):
            cache.attention([[0, 0], [0, 0]], upto=-1)
        with self.assertRaisesRegex(ValueError, 'multiple of KV'):
            cache.attention([[0, 0]])
        with self.assertRaisesRegex(ValueError, 'finite'):
            cache.attention([[float('nan'), 0], [0, 0]])


if __name__ == '__main__':
    unittest.main()
