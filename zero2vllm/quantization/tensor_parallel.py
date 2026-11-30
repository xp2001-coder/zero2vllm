"""CPU tensor-parallel reference for the 9.9 packed W[K,N] contract."""

from dataclasses import replace
import math

from zero2vllm.quantization.algorithms import matrix
from zero2vllm.quantization.bitstream import pack_words, unpack_words
from zero2vllm.quantization.weight_only import PackedWeightOnly, explicit_weight_only_linear


def _spans(length, cuts):
    if not isinstance(cuts, (list, tuple)):
        raise ValueError('Cuts must be an ordered list or tuple of interior offsets')
    if any(type(cut) is not int or not 0 < cut < length for cut in cuts):
        raise ValueError('Cuts must be integer interior offsets')
    offsets = (0, *cuts, length)
    spans = tuple(zip(offsets, offsets[1:]))
    if any(start >= stop for start, stop in spans):
        raise ValueError('Cuts must be strictly increasing')
    return spans


def _require_packed(weight):
    if not isinstance(weight, PackedWeightOnly):
        raise ValueError('Expected PackedWeightOnly weights')


def column_parallel_shards(weight, cuts):
    """Split logical N and repack the same codes into each shard's N words.

    Cuts are interior global offsets. Each parameter row follows the output
    slice. A cut may split a U32 word without changing the quantized values.
    """
    _require_packed(weight)
    spans = _spans(weight.n, cuts)
    if not cuts:
        return (weight,)
    codes = [
        unpack_words(row, weight.n, weight.bits, signed_codes=weight.signed_codes)
        for row in weight.qwords
    ]
    return tuple(
        replace(
            weight, n=stop - start,
            qwords=tuple(pack_words(row[start:stop], weight.bits, signed_codes=weight.signed_codes)
                         for row in codes),
            scales=tuple(row[start:stop] for row in weight.scales),
            zero_points=tuple(row[start:stop] for row in weight.zero_points),
        )
        for start, stop in spans
    )


def row_parallel_shards(weight, cuts):
    """Split K at original group boundaries and keep the final short group.

    An interior cut through a group would require mapping local rows to source
    groups. The uniform local group grid used here rejects that cut.
    """
    _require_packed(weight)
    spans = _spans(weight.k, cuts)
    group_size = weight.group_size
    if any(cut % group_size for cut in cuts):
        raise ValueError('K cuts must align with the original quantization group boundaries')
    return tuple(
        replace(
            weight, k=stop - start, qwords=weight.qwords[start:stop],
            scales=weight.scales[start // group_size:(stop + group_size - 1) // group_size],
            zero_points=weight.zero_points[start // group_size:(stop + group_size - 1) // group_size],
        )
        for start, stop in spans
    )


def _compatible_shards(shards, shared_dim):
    if not isinstance(shards, (list, tuple)) or not shards:
        raise ValueError('Expected a nonempty list or tuple of shards')
    for shard in shards:
        _require_packed(shard)
    first = shards[0]
    fields = (shared_dim, 'bits', 'group_size', 'scheme', 'scale_dtype')
    if any(getattr(shard, field) != getattr(first, field) for shard in shards for field in fields):
        raise ValueError('Shards must agree on the shared dimension and quantization contract')
    return first


def _check_bias(bias, n):
    if bias is None:
        return
    if not isinstance(bias, (list, tuple)) or len(bias) != n:
        raise ValueError('Bias must be a finite vector matching output N')
    try:
        valid = all(type(value) in (int, float) and math.isfinite(value) for value in bias)
    except OverflowError as error:
        raise ValueError('Bias must be a finite vector matching output N') from error
    if not valid:
        raise ValueError('Bias must be a finite vector matching output N')


def _add_bias(output, bias):
    if bias is None:
        return output
    return [[value + offset for value, offset in zip(row, bias)] for row in output]


def column_parallel_linear(inputs, shards, *, bias=None, dtype='float16'):
    """Compute X against each output shard and concatenate in rank order."""
    _compatible_shards(shards, 'k')
    _check_bias(bias, sum(shard.n for shard in shards))
    parts = [explicit_weight_only_linear(inputs, shard, dtype=dtype) for shard in shards]
    output = [[value for part in row_parts for value in part] for row_parts in zip(*parts)]
    return _add_bias(output, bias)


def row_parallel_linear(inputs, shards, *, bias=None, dtype='float16'):
    """Slice X the same way as W, sum the rank contributions, and add bias once."""
    first = _compatible_shards(shards, 'n')
    if any(shard.k % first.group_size for shard in shards[:-1]):
        raise ValueError('Only the final K shard may end within a quantization group')
    _check_bias(bias, first.n)
    x = matrix(inputs)
    if len(x[0]) != sum(shard.k for shard in shards):
        raise ValueError('Input width must match total shard K')
    parts = []
    start = 0
    for shard in shards:
        stop = start + shard.k
        parts.append(explicit_weight_only_linear([row[start:stop] for row in x], shard, dtype=dtype))
        start = stop
    output = [[math.fsum(values) for values in zip(*row_parts)] for row_parts in zip(*parts)]
    return _add_bias(output, bias)
