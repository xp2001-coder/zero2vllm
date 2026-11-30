"""A reference low-bit stream with LSB-first codes in 32-bit words."""


WORD_BITS = 32
WORD_BYTES = WORD_BITS // 8
WORD_MASK = (1 << WORD_BITS) - 1


def _code_mask(bits, signed_codes):
    if type(bits) is not int or not 2 <= bits <= 8:
        raise ValueError('bits must be an integer from 2 to 8')
    if type(signed_codes) is not bool:
        raise ValueError('signed_codes must be a boolean')
    return (1 << bits) - 1


def pack_words(values, bits, *, signed_codes=False):
    """Pack integer codes into U32 words, writing zeroes in unused tail bits.

    Code i starts at stream bit i * bits. Word 0 carries bits 0 through 31,
    and bit 0 of a code goes at its starting position. Signed codes use
    two's complement within their own bit width.
    """
    mask = _code_mask(bits, signed_codes)
    minimum = -(1 << (bits - 1)) if signed_codes else 0
    maximum = minimum + mask
    words = []
    buffer = 0
    buffered_bits = 0
    for value in values:
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f'Code must be an integer in [{minimum}, {maximum}]')
        buffer |= (value & mask) << buffered_bits
        buffered_bits += bits
        if buffered_bits >= WORD_BITS:
            words.append(buffer & WORD_MASK)
            buffer >>= WORD_BITS
            buffered_bits -= WORD_BITS
    if buffered_bits:
        words.append(buffer)
    return tuple(words)


def unpack_words(words, count, bits, *, signed_codes=False):
    """Read exactly count codes from a canonical U32 stream."""
    mask = _code_mask(bits, signed_codes)
    if type(count) is not int or count < 0:
        raise ValueError('count must be a nonnegative integer')
    words = tuple(words)
    bit_length = count * bits
    expected = (bit_length + WORD_BITS - 1) // WORD_BITS
    if len(words) != expected:
        raise ValueError('Word count does not match the requested code count and width')
    if any(type(word) is not int or not 0 <= word <= WORD_MASK for word in words):
        raise ValueError('Words must be U32 integers')
    tail_bits = bit_length % WORD_BITS
    if tail_bits and words[-1] >> tail_bits:
        raise ValueError('Unused high tail bits must be zero')

    sign_bit = 1 << (bits - 1)
    values = []
    for index in range(count):
        word_index, shift = divmod(index * bits, WORD_BITS)
        code = words[word_index] >> shift
        if shift + bits > WORD_BITS:
            code |= words[word_index + 1] << (WORD_BITS - shift)
        code &= mask
        if signed_codes and code & sign_bit:
            code -= 1 << bits
        values.append(code)
    return tuple(values)


def serialize_words(words, *, signed_words=False):
    """Write U32 or I32 word values as four little-endian bytes per word."""
    if type(signed_words) is not bool:
        raise ValueError('signed_words must be a boolean')
    minimum = -(1 << (WORD_BITS - 1)) if signed_words else 0
    maximum = minimum + WORD_MASK
    payload = bytearray()
    for word in words:
        if type(word) is not int or not minimum <= word <= maximum:
            raise ValueError(f'Word must be an integer in [{minimum}, {maximum}]')
        payload.extend(word.to_bytes(WORD_BYTES, 'little', signed=signed_words))
    return bytes(payload)


def deserialize_words(payload, *, signed_words=False):
    """Read four-byte little-endian words as either U32 or I32 integers."""
    if type(signed_words) is not bool:
        raise ValueError('signed_words must be a boolean')
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ValueError('Word payload must be bytes-like')
    data = bytes(payload)
    if len(data) % WORD_BYTES:
        raise ValueError('Payload length must be a multiple of four bytes')
    return tuple(int.from_bytes(data[offset:offset + WORD_BYTES], 'little', signed=signed_words)
                 for offset in range(0, len(data), WORD_BYTES))
