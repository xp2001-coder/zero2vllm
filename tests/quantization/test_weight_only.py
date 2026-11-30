from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from zero2vllm.quantization.bitstream import unpack_words
from zero2vllm.quantization.tensor_contract import quantize_asymmetric
from zero2vllm.quantization.weight_only import (
    PackedWeightOnly, explicit_weight_only_linear, float_linear,
    quantize_packed_weights, round_a16, tiled_weight_only_linear,
)


def _signed_fixture():
    # Low slots first: [-7, 0, 7], [7, -7, 0], [-1, 1, 2].
    return PackedWeightOnly(
        k=3, n=3, bits=4, group_size=2, scheme='symmetric', scale_dtype='float16',
        qwords=((0x709,), (0x097,), (0x21f,)),
        scales=((0.5, 0.25, 1), (0.25, 0.5, 0.25)),
        zero_points=((0, 0, 0), (0, 0, 0)),
    )


class WeightOnlyTests(unittest.TestCase):
    def test_a16_rounding_ties_to_even_and_dense_baseline(self):
        fp16 = [[1 + 2**-11, 1 + 3 * 2**-11]]
        bf16 = [[1 + 2**-8, 1 + 3 * 2**-8]]
        self.assertEqual(round_a16(fp16), [[1, 1 + 2**-9]])
        self.assertEqual(round_a16(bf16, 'bfloat16'), [[1, 1 + 2**-6]])
        self.assertEqual(float_linear([[1 + 2**-11]], [[1 + 2**-11]]), [[1]])
        self.assertEqual(float_linear([[1 + 2**-8]], [[1 + 2**-8]], dtype='bfloat16'), [[1]])

    def test_a16_rejects_overflow_and_nonfinite_input(self):
        for dtype, value in (('float16', 1e5), ('bfloat16', 3.4028234e38),
                             ('float16', math.inf), ('bfloat16', math.nan)):
            with self.subTest(dtype=dtype, value=value), self.assertRaises(ValueError):
                round_a16([[value]], dtype)
        with self.assertRaisesRegex(ValueError, 'dtype'):
            round_a16([[1]], 'float32')

    def test_w4_signed_words_negative_codes_and_tail_group(self):
        packed = _signed_fixture()
        x = [[2, -1, 4]]
        expected = [[-11.5, 3.75, 16.0]]
        self.assertEqual(packed.packed_code_bytes, 12)
        self.assertEqual(explicit_weight_only_linear(x, packed), expected)
        self.assertEqual(tiled_weight_only_linear(x, packed, tile_k=2, tile_n=2), expected)

    def test_w8_unsigned_direct_zero_points(self):
        packed = PackedWeightOnly(
            k=2, n=3, bits=8, group_size=2, scheme='asymmetric', scale_dtype='float16',
            qwords=((0xc90880,), (0xc60281,)),
            scales=((0.25, 0.5, 2),),
            zero_points=((128, 4, 200),),
        )
        x = [[1, -2], [0, 1]]
        expected = [[-0.5, 4.0, 10.0], [0.25, -1.0, -4.0]]
        self.assertEqual(explicit_weight_only_linear(x, packed), expected)
        self.assertEqual(tiled_weight_only_linear(x, packed, tile_m=1, tile_k=1, tile_n=2), expected)

    def test_quantizer_reuses_group_contract_and_resets_each_row(self):
        w = [[(i - 2) * (n % 3 + 1) for n in range(9)] for i in range(5)]
        known = quantize_asymmetric(w, bits=4, group_size=3, scale_dtype='float16')
        packed = quantize_packed_weights(w, bits=4, scheme='asymmetric', group_size=3)
        self.assertEqual(packed.scales, known.scales)
        self.assertEqual(packed.zero_points, known.zero_points)
        self.assertTrue(any(z for row in packed.zero_points for z in row))
        self.assertEqual(len(packed.scales), 2)
        self.assertEqual(tuple(unpack_words(words, 9, 4) for words in packed.qwords), known.q)
        self.assertEqual(packed.packed_code_bytes, 5 * 2 * 4)
        self.assertTrue(all(row[-1] <= 0xf for row in packed.qwords))

    def test_tiled_exact_across_ranges_and_m_k_n_tails(self):
        x = [[((m * 5 + k * 3) % 13 - 6) / 7 for k in range(7)] for m in range(5)]
        w = [[((n * 9 + k * 7) % 17 - 8) / 5 for n in range(13)] for k in range(7)]
        for bits in (4, 8):
            for scheme in ('symmetric', 'asymmetric'):
                for dtype in ('float16', 'bfloat16'):
                    packed = quantize_packed_weights(round_a16(w, dtype), bits=bits,
                                                     scheme=scheme, group_size=3)
                    expected = explicit_weight_only_linear(x, packed, dtype=dtype)
                    for tile_m, tile_k, tile_n in ((1, 1, 1), (2, 4, 5), (8, 9, 17)):
                        with self.subTest(bits=bits, scheme=scheme, dtype=dtype,
                                          tile=(tile_m, tile_k, tile_n)):
                            self.assertEqual(tiled_weight_only_linear(
                                x, packed, dtype=dtype, tile_m=tile_m, tile_k=tile_k,
                                tile_n=tile_n), expected)

    def test_tiled_path_avoids_the_explicit_dequantization_route(self):
        packed = _signed_fixture()
        with patch('zero2vllm.quantization.weight_only.unpack_words',
                   side_effect=AssertionError('tiled path decoded full rows')), patch(
                   'zero2vllm.quantization.weight_only._dense_linear',
                   side_effect=AssertionError('tiled path invoked dense Linear')):
            self.assertEqual(tiled_weight_only_linear(
                [[2, -1, 4]], packed, tile_k=2, tile_n=2), [[-11.5, 3.75, 16]])

    def test_input_and_tile_validation(self):
        packed = _signed_fixture()
        for fn in (explicit_weight_only_linear, tiled_weight_only_linear):
            with self.assertRaisesRegex(ValueError, 'Input width'):
                fn([[1, 2]], packed)
            with self.assertRaisesRegex(ValueError, 'finite numeric'):
                fn([[math.inf, 1, 2]], packed)
            with self.assertRaisesRegex(ValueError, 'PackedWeightOnly'):
                fn([[1, 2, 3]], None)
        with self.assertRaisesRegex(ValueError, 'tile_k'):
            tiled_weight_only_linear([[1, 2, 3]], packed, tile_k=0)
        with self.assertRaisesRegex(ValueError, 'Input width'):
            float_linear([[1, 2]], [[1]])

    def test_packed_payload_and_metadata_validation(self):
        packed = _signed_fixture()
        for replacements, error in (
            ({'qwords': ((0x1709,), *packed.qwords[1:])}, 'tail'),
            ({'qwords': ((0x708,), *packed.qwords[1:])}, 'narrow signed range'),
            ({'qwords': ((0x709,),)}, 'one packed word row'),
            ({'scales': ((1,), (1,))}, 'scales must have shape'),
            ({'scales': ((1.00001, 1, 1), (1, 1, 1))}, 'match its declared dtype'),
            ({'zero_points': ((1, 0, 0), (0, 0, 0))}, 'Zero point'),
        ):
            with self.subTest(replacements=replacements), self.assertRaisesRegex(ValueError, error):
                replace(packed, **replacements)


if __name__ == '__main__':
    unittest.main()
