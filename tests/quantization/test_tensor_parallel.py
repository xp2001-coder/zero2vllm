import unittest

from zero2vllm.quantization.bitstream import pack_words, unpack_words
from zero2vllm.quantization.tensor_parallel import (
    column_parallel_linear,
    column_parallel_shards,
    row_parallel_linear,
    row_parallel_shards,
)
from zero2vllm.quantization.weight_only import (
    PackedWeightOnly,
    explicit_weight_only_linear,
    quantize_packed_weights,
)


def _asymmetric_fixture():
    k, n, group_size = 7, 13, 3
    return PackedWeightOnly(
        k=k, n=n, bits=4, group_size=group_size, scheme='asymmetric', scale_dtype='float16',
        qwords=tuple(pack_words(((row + 2 * col) % 16 for col in range(n)), 4) for row in range(k)),
        scales=tuple(tuple((1 + group + col % 4) / 16 for col in range(n)) for group in range(3)),
        zero_points=tuple(tuple((3 + group + 2 * col) % 16 for col in range(n)) for group in range(3)),
    )


class TensorParallelTests(unittest.TestCase):
    def test_column_cut_inside_word_moves_integer_codes_and_metadata(self):
        weight = _asymmetric_fixture()
        shards = column_parallel_shards(weight, [5, 9])
        self.assertEqual([(shard.k, shard.n) for shard in shards], [(7, 5), (7, 4), (7, 4)])
        # Source row K=0, columns [5,9): [10,12,14,0] in low-nibble-first order.
        self.assertEqual(shards[1].qwords[0], (0x0eca,))
        self.assertEqual(shards[1].scales[1], (3/16, 4/16, 5/16, 2/16))
        self.assertEqual(shards[1].zero_points[1], (14, 0, 2, 4))
        for k, source_row in enumerate(weight.qwords):
            gathered = tuple(code for shard in shards
                             for code in unpack_words(shard.qwords[k], shard.n, shard.bits))
            self.assertEqual(gathered, unpack_words(source_row, weight.n, weight.bits))
        self.assertEqual(weight.packed_code_bytes, 56)
        self.assertEqual(sum(shard.packed_code_bytes for shard in shards), 84)
        aligned = column_parallel_shards(weight, [8])
        self.assertEqual(tuple(left + right for left, right in zip(
            aligned[0].qwords, aligned[1].qwords, strict=True)), weight.qwords)
        self.assertEqual(sum(shard.packed_code_bytes for shard in aligned), 56)

    def test_row_cut_keeps_source_groups_and_final_tail(self):
        weight = _asymmetric_fixture()
        shards = row_parallel_shards(weight, (3, 6))
        self.assertEqual([(shard.k, shard.n) for shard in shards], [(3, 13), (3, 13), (1, 13)])
        self.assertEqual(tuple(row for shard in shards for row in shard.qwords), weight.qwords)
        self.assertEqual(tuple(row for shard in shards for row in shard.scales), weight.scales)
        self.assertEqual(tuple(row for shard in shards for row in shard.zero_points), weight.zero_points)
        self.assertEqual(shards[-1].group_size, 3)

    def test_rank_partials_add_before_bias(self):
        weight = _asymmetric_fixture()
        x = [[1, 2, 0, 1, -1, 0.5, -2]]
        col = column_parallel_shards(weight, [5, 9])
        row = row_parallel_shards(weight, [3, 6])
        bias = [0.25] * weight.n
        parts = [explicit_weight_only_linear([x[0][start:stop]], shard)[0][0]
                 for start, stop, shard in zip((0, 3, 6), (3, 6, 7), row, strict=True)]
        self.assertEqual(parts, [-7/16, -1/16, -6/16])
        expected = [[value + offset for value, offset in zip(y, bias)]
                    for y in explicit_weight_only_linear(x, weight)]
        self.assertEqual(expected[0][0], -0.625)
        self.assertEqual(row_parallel_linear(x, row, bias=bias), expected)
        self.assertEqual(column_parallel_linear(x, col, bias=bias), expected)
        self.assertEqual(row_parallel_linear([[0] * weight.k], row, bias=bias), [bias])

    def test_all_contracts_match_unsharded_quantized_baseline(self):
        x = [[(m * 3 + k) / 8 for k in range(7)] for m in range(2)]
        w = [[((n * 9 + k * 7) % 17 - 8) / 5 for n in range(13)] for k in range(7)]
        for bits in (4, 8):
            for scheme in ('symmetric', 'asymmetric'):
                for dtype in ('float16', 'bfloat16'):
                    with self.subTest(bits=bits, scheme=scheme, dtype=dtype):
                        weight = quantize_packed_weights(w, bits=bits, group_size=3, scheme=scheme)
                        expected = explicit_weight_only_linear(x, weight, dtype=dtype)
                        column = column_parallel_linear(
                            x, column_parallel_shards(weight, (5, 9)), dtype=dtype,
                        )
                        row = row_parallel_linear(x, row_parallel_shards(weight, (3, 6)), dtype=dtype)
                        self.assertEqual(column, expected)
                        for found, want in zip(row, expected, strict=True):
                            for a, b in zip(found, want, strict=True):
                                self.assertAlmostEqual(a, b, delta=1e-12)

    def test_misaligned_k_cut_explains_group_constraint(self):
        weight = _asymmetric_fixture()
        with self.assertRaisesRegex(ValueError, 'original quantization group boundaries'):
            row_parallel_shards(weight, [4])
        valid = row_parallel_shards(weight, [3, 6])
        with self.assertRaisesRegex(ValueError, 'Only the final K shard'):
            row_parallel_linear([[1] * 7], valid[::-1])

    def test_shard_and_cut_validation(self):
        weight = _asymmetric_fixture()
        self.assertEqual(column_parallel_shards(weight, []), (weight,))
        self.assertEqual(row_parallel_shards(weight, ()), (weight,))
        for cuts in ([False], [0], [13], [4, 4], [4, 2], None):
            with self.subTest(cuts=cuts), self.assertRaises(ValueError):
                column_parallel_shards(weight, cuts)
        with self.assertRaisesRegex(ValueError, 'PackedWeightOnly'):
            row_parallel_shards(None, [])
        row_shards = row_parallel_shards(weight, [3, 6])
        col_shards = column_parallel_shards(weight, [5, 9])
        with self.assertRaisesRegex(ValueError, 'total shard K'):
            row_parallel_linear([[1, 2]], row_shards)
        with self.assertRaisesRegex(ValueError, 'Bias'):
            column_parallel_linear([[1] * 7], col_shards, bias=[0] * 12)
        with self.assertRaisesRegex(ValueError, 'Bias'):
            row_parallel_linear([[1] * 7], row_shards, bias=[float('nan')] * 13)
        with self.assertRaisesRegex(ValueError, 'shared dimension'):
            column_parallel_linear([[1] * 7], [weight, row_shards[0]])
        with self.assertRaisesRegex(ValueError, 'shared dimension'):
            row_parallel_linear([[1] * 7], col_shards)


if __name__ == '__main__':
    unittest.main()
