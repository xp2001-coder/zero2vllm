"""CPU reference for bias-free W4A16 and W8A16 Linear.

W[K,N] is packed along N, with each K row starting at a word boundary.
Scales and zero points have shape [ceil(K / G),N]. A16 rounding models
operand storage; multiplication and ordered accumulation use Python float.
"""

from dataclasses import dataclass
import math
import struct

from zero2vllm.quantization.algorithms import matrix
from zero2vllm.quantization.bitstream import WORD_BYTES, pack_words, unpack_words
from zero2vllm.quantization.tensor_contract import (
    SCALE_BITS, cast_scale, quantize_asymmetric, quantize_symmetric,
)


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer')


def _fp16(value):
    try:
        return struct.unpack('<e', struct.pack('<e', value))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError('Operand cannot be represented as finite float16') from exc


def _bf16(value):
    try:
        word = int.from_bytes(struct.pack('<f', value), 'little')
    except (OverflowError, struct.error) as exc:
        raise ValueError('Operand cannot be represented as finite bfloat16') from exc
    # Round the low 16 bits to nearest even using the retained low bit as tie-breaker.
    rounded = (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', rounded.to_bytes(4, 'little'))[0]


def _a16_rounder(dtype):
    if dtype == 'float16':
        return _fp16
    if dtype == 'bfloat16':
        return _bf16
    raise ValueError('dtype must be float16 or bfloat16')


def _round_finite(value, rounder):
    result = rounder(value)
    if not math.isfinite(result):
        raise ValueError('Operand cannot be represented as a finite A16 value')
    return result


def _round_matrix(values, rounder):
    return [[_round_finite(v, rounder) for v in row] for row in matrix(values)]


def round_a16(values, dtype='float16'):
    """Round a finite matrix to FP16, or to BF16 through FP32."""
    return _round_matrix(values, _a16_rounder(dtype))


@dataclass(frozen=True)
class PackedWeightOnly:
    """Validated per-row U32 codes and per-group affine parameters."""

    k: int
    n: int
    bits: int
    group_size: int
    scheme: str
    scale_dtype: str
    qwords: tuple[tuple[int, ...], ...]
    scales: tuple[tuple[float, ...], ...]
    zero_points: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        for name in ('k', 'n', 'group_size'):
            _positive_int(getattr(self, name), name)
        if type(self.bits) is not int or self.bits not in (4, 8):
            raise ValueError('Only 4- and 8-bit weights are supported')
        if self.scheme not in ('symmetric', 'asymmetric'):
            raise ValueError('Expected symmetric or asymmetric quantization')
        if self.scale_dtype not in SCALE_BITS:
            raise ValueError('Unknown scale dtype')

        for field in ('qwords', 'scales', 'zero_points'):
            object.__setattr__(self, field, tuple(tuple(row) for row in getattr(self, field)))
        if len(self.qwords) != self.k:
            raise ValueError('Expected one packed word row per K')
        for row in self.qwords:
            codes = unpack_words(row, self.n, self.bits, signed_codes=self.signed_codes)
            if self.signed_codes and -(1 << (self.bits - 1)) in codes:
                raise ValueError('Symmetric weights use a narrow signed range')

        groups = (self.k + self.group_size - 1) // self.group_size
        for field in ('scales', 'zero_points'):
            rows = getattr(self, field)
            if len(rows) != groups or any(len(row) != self.n for row in rows):
                raise ValueError(f'{field} must have shape [ceil(K / G),N]')
        for row in self.scales:
            if any(type(value) not in (float, int) or cast_scale(value, self.scale_dtype) != value
                   for value in row):
                raise ValueError('Each scale must already match its declared dtype')
        max_zero_point = 0 if self.signed_codes else (1 << self.bits) - 1
        for row in self.zero_points:
            if any(type(value) is not int or not 0 <= value <= max_zero_point for value in row):
                raise ValueError('Zero point is outside the declared integer range')

    @property
    def signed_codes(self):
        return self.scheme == 'symmetric'

    @property
    def packed_code_bytes(self):
        """Word payload size, including unused tail bits in each K row."""
        return self.k * len(self.qwords[0]) * WORD_BYTES


def quantize_packed_weights(values, *, bits=4, group_size=8, scheme='symmetric',
                            scale_dtype='float16'):
    """Quantize W[K,N] along K and pack each row independently along N."""
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError('Only 4- and 8-bit weights are supported')
    if scheme not in ('symmetric', 'asymmetric'):
        raise ValueError('Expected symmetric or asymmetric quantization')
    quantize = quantize_symmetric if scheme == 'symmetric' else quantize_asymmetric
    tensor = quantize(values, bits=bits, axis=0, group_size=group_size, scale_dtype=scale_dtype)
    return PackedWeightOnly(
        k=tensor.shape[0],
        n=tensor.shape[1],
        bits=bits,
        group_size=tensor.group_size,
        scheme=scheme,
        scale_dtype=scale_dtype,
        qwords=tuple(pack_words(row, bits, signed_codes=scheme == 'symmetric') for row in tensor.q),
        scales=tensor.scales,
        zero_points=tensor.zero_points,
    )


def _check_k(inputs, k):
    if len(inputs[0]) != k:
        raise ValueError('Input width must match weight K')


def _packed_inputs(inputs, packed, dtype):
    if not isinstance(packed, PackedWeightOnly):
        raise ValueError('Expected PackedWeightOnly weights')
    rounder = _a16_rounder(dtype)
    x = _round_matrix(inputs, rounder)
    _check_k(x, packed.k)
    return x, rounder


def _dense_linear(inputs, weights):
    # Match the tiled path's K-order accumulator even on Python versions
    # where sum() uses a compensated floating-point summation.
    columns = tuple(zip(*weights))
    output = []
    for row in inputs:
        result = []
        for column in columns:
            accumulated = 0.0
            for x, w in zip(row, column):
                accumulated += x * w
            result.append(accumulated)
        output.append(result)
    return output


def float_linear(inputs, weights, *, dtype='float16'):
    """Dense A16 operands with serial float64 accumulation in K order."""
    rounder = _a16_rounder(dtype)
    x = _round_matrix(inputs, rounder)
    w = _round_matrix(weights, rounder)
    _check_k(x, len(w))
    return _dense_linear(x, w)


def explicit_weight_only_linear(inputs, packed, *, dtype='float16'):
    """Materialize the complete dequantized A16 W[K,N], then multiply."""
    x, rounder = _packed_inputs(inputs, packed, dtype)
    dense = []
    for k, words in enumerate(packed.qwords):
        scales = packed.scales[k // packed.group_size]
        zero_points = packed.zero_points[k // packed.group_size]
        codes = unpack_words(words, packed.n, packed.bits, signed_codes=packed.signed_codes)
        dense.append([_round_finite(scale * (code - zero), rounder)
                      for code, scale, zero in zip(codes, scales, zero_points)])
    return _dense_linear(x, dense)


def tiled_weight_only_linear(inputs, packed, *, dtype='float16', tile_m=4, tile_k=8, tile_n=8):
    """Decode one weight fragment per M/K/N tile and reuse it across its M rows."""
    for label, size in (('tile_m', tile_m), ('tile_k', tile_k), ('tile_n', tile_n)):
        _positive_int(size, label)
    x, rounder = _packed_inputs(inputs, packed, dtype)
    y = [[0.0] * packed.n for _ in x]
    slots = 32 // packed.bits
    modulus = 1 << packed.bits
    mask = modulus - 1
    sign_bit = modulus // 2

    for m_start in range(0, len(x), tile_m):
        m_stop = min(m_start + tile_m, len(x))
        for n_start in range(0, packed.n, tile_n):
            n_stop = min(n_start + tile_n, packed.n)
            for k_start in range(0, packed.k, tile_k):
                k_stop = min(k_start + tile_k, packed.k)
                fragment = []
                for k in range(k_start, k_stop):
                    scales = packed.scales[k // packed.group_size]
                    zero_points = packed.zero_points[k // packed.group_size]
                    weights = []
                    for n in range(n_start, n_stop):
                        word, slot = divmod(n, slots)
                        code = (packed.qwords[k][word] >> (slot * packed.bits)) & mask
                        if packed.signed_codes and code >= sign_bit:
                            code -= modulus
                        weights.append(_round_finite(scales[n] * (code - zero_points[n]), rounder))
                    fragment.append(weights)

                for m in range(m_start, m_stop):
                    for n in range(n_start, n_stop):
                        accumulated = y[m][n]
                        for k, weights in enumerate(fragment, start=k_start):
                            accumulated += x[m][k] * weights[n - n_start]
                        y[m][n] = accumulated
    return y
