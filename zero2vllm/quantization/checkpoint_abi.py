"""Decode three teaching INT4 checkpoint layouts into one logical Linear.

Logical weights are [N,K]. Group parameter rows are [K/G,N]. This subset
has complete groups and 32-bit packing words. It does not choose a layout
from tensor names, run a model loader, or implement a GPU kernel.
"""

from dataclasses import dataclass

from zero2vllm.quantization.tensor_contract import cast_scale
from zero2vllm.reference.quantization import matmul


GPTQ_DIRECT = 'gptq-direct'
GPTQ_V1_MINUS_ONE = 'gptq-v1-minus-one'
AWQ_GEMM = 'awq-gemm'
WORD_CODES = 8
PLAIN_SLOTS = tuple(range(WORD_CODES))
AWQ_SLOTS = (0, 2, 4, 6, 1, 3, 5, 7)
AWQ_LOGICAL_TO_SLOT = tuple(AWQ_SLOTS.index(channel) for channel in PLAIN_SLOTS)


def _matrix(values, rows, columns, name, is_valid):
    result = tuple(tuple(row) for row in values)
    if len(result) != rows or any(len(row) != columns for row in result):
        raise ValueError(f'{name} must have shape [{rows},{columns}]')
    if any(not is_valid(value) for row in result for value in row):
        raise ValueError(f'Invalid value in {name}')
    return result


def _nibble(value):
    return type(value) is int and 0 <= value < 16


def _i32(value):
    return type(value) is int and -(1 << 31) <= value < (1 << 31)


def _exact_float16(value):
    return type(value) in (int, float) and cast_scale(value, 'float16') == value


def _group_count(n, k, group_size):
    if any(type(value) is not int or value <= 0 for value in (n, k, group_size)):
        raise ValueError('N, K and group size must be positive integers')
    if k % group_size:
        raise ValueError('K must be divisible by group size in this lesson')
    return k // group_size


def _groups(k, group_size, g_idx):
    if g_idx is None:
        return tuple(index // group_size for index in range(k))
    result = tuple(g_idx)
    if len(result) != k or any(type(group) is not int or not 0 <= group < k // group_size for group in result):
        raise ValueError('g_idx must give one valid group ID for each input channel')
    return result


@dataclass(frozen=True)
class LogicalInt4Linear:
    """Unsigned logical codes and numeric affine parameters for a bias-free Linear."""

    codes: tuple[tuple[int, ...], ...]
    scales: tuple[tuple[float, ...], ...]
    zero_points: tuple[tuple[int, ...], ...]
    group_size: int
    g_idx: tuple[int, ...] | None = None

    def __post_init__(self):
        if not self.codes or not self.codes[0]:
            raise ValueError('Expected nonempty logical codes [N,K]')
        n, k = self.shape
        groups = _group_count(n, k, self.group_size)
        for name, rows, columns, validator in (
            ('codes', n, k, _nibble),
            ('scales', groups, n, _exact_float16),
            ('zero_points', groups, n, _nibble),
        ):
            object.__setattr__(self, name, _matrix(getattr(self, name), rows, columns, name, validator))
        object.__setattr__(self, 'g_idx', _groups(k, self.group_size, self.g_idx))

    @property
    def shape(self):
        return len(self.codes), len(self.codes[0])


def _pack_word(values):
    raw = sum(value << (4 * slot) for slot, value in enumerate(values))
    return raw - (1 << 32) if raw >= (1 << 31) else raw


def _unpack_slot(word, slot):
    return (word >> (4 * slot)) & 15


def _packed_shape(layout, n, k):
    if layout not in (GPTQ_DIRECT, GPTQ_V1_MINUS_ONE, AWQ_GEMM):
        raise ValueError('Choose an explicit GPTQ or AWQ teaching layout')
    if n % WORD_CODES or (layout != AWQ_GEMM and k % WORD_CODES):
        raise ValueError('Packed axes must contain complete 8-code words')
    return (k, n // WORD_CODES) if layout == AWQ_GEMM else (k // WORD_CODES, n)


@dataclass(frozen=True)
class PackedInt4Linear:
    """A selected on-disk tensor convention represented as Python I32 values."""

    layout: str
    n: int
    k: int
    group_size: int
    qweight: tuple[tuple[int, ...], ...]
    qzeros: tuple[tuple[int, ...], ...]
    scales: tuple[tuple[float, ...], ...]
    g_idx: tuple[int, ...] | None

    def __post_init__(self):
        groups = _group_count(self.n, self.k, self.group_size)
        weight_rows, weight_cols = _packed_shape(self.layout, self.n, self.k)
        for name, rows, columns, validator in (
            ('qweight', weight_rows, weight_cols, _i32),
            ('qzeros', groups, self.n // WORD_CODES, _i32),
            ('scales', groups, self.n, _exact_float16),
        ):
            object.__setattr__(self, name, _matrix(getattr(self, name), rows, columns, name, validator))
        if self.layout == AWQ_GEMM:
            if self.g_idx is not None:
                raise ValueError('The AWQ GEMM teaching layout uses implicit contiguous groups')
        elif self.g_idx is None:
            raise ValueError('The GPTQ teaching layout requires explicit g_idx')
        else:
            object.__setattr__(self, 'g_idx', _groups(self.k, self.group_size, self.g_idx))


def pack_int4_linear(layer, *, layout):
    """Encode a logical Linear using a single, explicit layout profile."""
    n, k = layer.shape
    _packed_shape(layout, n, k)
    awq = layout == AWQ_GEMM
    g_idx = layer.g_idx
    if awq:
        if g_idx != _groups(k, layer.group_size, None):
            raise ValueError('The AWQ GEMM teaching layout uses implicit contiguous groups')
        g_idx = None
        qweight = [
            [_pack_word(layer.codes[start + offset][channel] for offset in AWQ_SLOTS)
             for start in range(0, n, WORD_CODES)]
            for channel in range(k)
        ]
    else:
        qweight = [
            [_pack_word(row[start:start + WORD_CODES]) for row in layer.codes]
            for start in range(0, k, WORD_CODES)
        ]

    zero_offset = int(layout == GPTQ_V1_MINUS_ONE)
    if zero_offset and any(0 in row for row in layer.zero_points):
        raise ValueError('Legacy minus-one zero-points must be in [1,15] in this lesson')
    slots = AWQ_SLOTS if awq else PLAIN_SLOTS
    qzeros = [
        [_pack_word(row[start + offset] - zero_offset for offset in slots)
         for start in range(0, n, WORD_CODES)]
        for row in layer.zero_points
    ]
    return PackedInt4Linear(layout, n, k, layer.group_size, qweight, qzeros, layer.scales, g_idx)


def unpack_int4_linear(checkpoint):
    """Decode words and recover the numeric zero-points and group map."""
    if checkpoint.layout == AWQ_GEMM:
        slots = AWQ_LOGICAL_TO_SLOT
        codes = [
            [_unpack_slot(row[out // WORD_CODES], slots[out % WORD_CODES])
             for row in checkpoint.qweight]
            for out in range(checkpoint.n)
        ]
    else:
        slots = PLAIN_SLOTS
        codes = [
            [_unpack_slot(checkpoint.qweight[inc // WORD_CODES][out], inc % WORD_CODES)
             for inc in range(checkpoint.k)]
            for out in range(checkpoint.n)
        ]
    zero_offset = int(checkpoint.layout == GPTQ_V1_MINUS_ONE)
    zeros = [
        [_unpack_slot(row[out // WORD_CODES], slots[out % WORD_CODES]) + zero_offset
         for out in range(checkpoint.n)]
        for row in checkpoint.qzeros
    ]
    if zero_offset and any(16 in row for row in zeros):
        raise ValueError('Legacy minus-one nibble resolves to zero-point 16, outside the teaching range')
    return LogicalInt4Linear(codes, checkpoint.scales, zeros, checkpoint.group_size, checkpoint.g_idx)


def dequantize_int4_linear(layer):
    """Apply W[n,k] = S[g_idx[k],n] * (Q[n,k] - Z[g_idx[k],n])."""
    return [
        [layer.scales[group][out] * (code - layer.zero_points[group][out])
         for code, group in zip(row, layer.g_idx)]
        for out, row in enumerate(layer.codes)
    ]


def int4_linear(inputs, layer):
    """Compute X @ W.T using explicit dequantization and float64 CPU arithmetic."""
    return matmul(inputs, list(zip(*dequantize_int4_linear(layer))))
