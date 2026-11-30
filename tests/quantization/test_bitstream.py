import random
import unittest

from zero2vllm.quantization.bitstream import (
    deserialize_words,
    pack_words,
    serialize_words,
    unpack_words,
)
from zero2vllm.reference.quantization import pack_int4


def expected_bytes(codes, width):
    """Independent one-bit-at-a-time wire reference."""
    payload = bytearray(4 * ((len(codes) * width + 31) // 32))
    for index, code in enumerate(codes):
        for bit in range(width):
            if (code >> bit) & 1:
                byte_index, shift = divmod(index * width + bit, 8)
                payload[byte_index] |= 1 << shift
    return bytes(payload)


class BitstreamTests(unittest.TestCase):
    def test_three_bit_golden_crossing_with_following_code(self):
        values = (0,) * 10 + (7, 5)
        words = (0xC0000000, 0x0000000B)
        payload = bytes.fromhex('00 00 00 c0 0b 00 00 00')
        self.assertEqual(pack_words(values, 3), words)
        self.assertEqual(serialize_words(words), payload)
        self.assertEqual(unpack_words(deserialize_words(payload), len(values), 3), values)

    def test_five_six_and_seven_bit_golden_boundaries(self):
        for width, values, words in (
            (5, (0,) * 6 + (31,), (0xC0000000, 0x00000007)),
            (6, (0,) * 5 + (63,), (0xC0000000, 0x0000000F)),
            (7, (0,) * 4 + (127,), (0xF0000000, 0x00000007)),
        ):
            with self.subTest(width=width):
                self.assertEqual(pack_words(values, width), words)
                self.assertEqual(unpack_words(words, len(values), width), values)

    def test_signed_code_is_decoded_with_its_own_sign_bit(self):
        words = (0x0000063C,)
        self.assertEqual(pack_words((-4, -1, 0, 3), 3, signed_codes=True), words)
        self.assertEqual(serialize_words(words), bytes.fromhex('3c 06 00 00'))
        self.assertEqual(unpack_words(words, 4, 3, signed_codes=True), (-4, -1, 0, 3))
        self.assertEqual(unpack_words(words, 4, 3), (4, 7, 0, 3))

    def test_twos_complement_crossing_keeps_the_high_sign_bit(self):
        values = (0,) * 10 + (-4, -1)
        words = (0x00000000, 0x0000000F)
        self.assertEqual(pack_words(values, 3, signed_codes=True), words)
        self.assertEqual(unpack_words(words, len(values), 3, signed_codes=True), values)

    def test_i32_and_u32_words_represent_identical_bytes(self):
        payload = bytes.fromhex('00 00 00 c0 0b 00 00 00 ff ff ff ff')
        unsigned = (0xC0000000, 11, 0xFFFFFFFF)
        signed = (-1073741824, 11, -1)
        self.assertEqual(deserialize_words(payload), unsigned)
        self.assertEqual(deserialize_words(payload, signed_words=True), signed)
        self.assertEqual(serialize_words(unsigned), payload)
        self.assertEqual(serialize_words(signed, signed_words=True), payload)

    def test_little_endian_word_order_is_explicit(self):
        self.assertEqual(serialize_words((0x01234567, 0x89ABCDEF)),
                         bytes.fromhex('67 45 23 01 ef cd ab 89'))
        single_word = memoryview(bytes.fromhex('67 45 23 01'))
        self.assertEqual(deserialize_words(single_word), (0x01234567,))

    def test_older_int4_byte_packing_is_prefix_of_new_word_payload(self):
        values = [-8, -1, 0, 7, -7]
        compact = pack_int4(values)
        self.assertEqual(compact, bytes.fromhex('f8 70 09'))
        self.assertEqual(serialize_words(pack_words(values, 4, signed_codes=True)), compact + b'\0')

    def test_wire_reference_matches_all_widths_with_and_without_signs(self):
        rng = random.Random(908)
        for width in range(2, 9):
            for signed in (False, True):
                bound = 1 << (width - int(signed))
                minimum = -bound if signed else 0
                values = tuple(rng.randrange(minimum, bound) for _ in range(101))
                with self.subTest(width=width, signed_codes=signed):
                    words = pack_words(iter(values), width, signed_codes=signed)
                    self.assertEqual(serialize_words(words), expected_bytes(values, width))
                    self.assertEqual(unpack_words(words, len(values), width,
                                                  signed_codes=signed), values)

    def test_full_words_and_empty_stream_are_canonical(self):
        self.assertEqual(pack_words([], 7), ())
        self.assertEqual(unpack_words((), 0, 7), ())
        self.assertEqual(serialize_words(()), b'')
        self.assertEqual(deserialize_words(b''), ())
        self.assertEqual(pack_words((255,) * 4, 8), (0xFFFFFFFF,))
        self.assertEqual(unpack_words((0xFFFFFFFF,), 4, 8), (255,) * 4)

    def test_reject_truncated_extra_word_and_noncanonical_padding(self):
        for words in ((), (0, 0)):
            with self.assertRaisesRegex(ValueError, 'Word count'):
                unpack_words(words, 1, 3)
        with self.assertRaisesRegex(ValueError, 'Unused high tail bits'):
            unpack_words((0x80,), 2, 3)
        with self.assertRaisesRegex(ValueError, 'multiple of four bytes'):
            deserialize_words(bytes.fromhex('00 00 00 c0 0b 00 00'))

    def test_reject_out_of_range_values_and_wrong_word_view(self):
        for values, width, signed in (
            ((True,), 3, False), ((4,), 3, True), ((-5,), 3, True), ((-1,), 3, False),
        ):
            with self.subTest(values=values, signed=signed):
                with self.assertRaisesRegex(ValueError, 'Code must be an integer'):
                    pack_words(values, width, signed_codes=signed)
        with self.assertRaisesRegex(ValueError, 'U32'):
            unpack_words((-1,), 4, 8)
        with self.assertRaisesRegex(ValueError, 'Word must be an integer'):
            serialize_words((-1,))
        with self.assertRaisesRegex(ValueError, 'Word must be an integer'):
            serialize_words((0xFFFFFFFF,), signed_words=True)

    def test_reject_invalid_dimensions_and_implicit_modes(self):
        with self.assertRaisesRegex(ValueError, 'from 2 to 8'):
            pack_words((1,), True)
        with self.assertRaisesRegex(ValueError, 'from 2 to 8'):
            unpack_words((1,), 1, 9)
        with self.assertRaisesRegex(ValueError, 'nonnegative integer'):
            unpack_words((), False, 3)
        with self.assertRaisesRegex(ValueError, 'signed_codes must be a boolean'):
            pack_words((1,), 3, signed_codes=1)
        with self.assertRaisesRegex(ValueError, 'signed_words must be a boolean'):
            deserialize_words(b'', signed_words=1)
        with self.assertRaisesRegex(ValueError, 'bytes-like'):
            deserialize_words([0, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
