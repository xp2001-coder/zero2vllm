"""Symmetric INT8 GEMM with integer K-partials and a floating epilogue.

The reference models X[M,K] @ W[K,N]. Python integers retain exact sums;
the reported signed-INT32 bound is analytical rather than a wraparound model.
"""
import math

from zero2vllm.quantization.activation import activation_quantize
from zero2vllm.quantization.tensor_contract import QuantizedTensor, dequantize, quantize_symmetric
from zero2vllm.reference.quantization import matmul


def quantize_w8(values, *, group_size=None, scale_dtype='float64'):
    """Quantize W[K,N] per output column, optionally in multiple K groups."""
    return quantize_symmetric(
        values, bits=8, axis=0, group_size=group_size, scale_dtype=scale_dtype,
    )


def _require_int8(tensor, axes):
    if (not isinstance(tensor, QuantizedTensor) or tensor.bits != 8
            or tensor.scheme != 'symmetric' or tensor.axis not in axes
            or tensor.pad_to_group):
        raise ValueError('Expected unpadded symmetric INT8 with a supported group axis')


def _require_pair(qx, qw):
    _require_int8(qx, (None, 1))
    _require_int8(qw, (0,))
    if qx.shape[1] != qw.shape[0]:
        raise ValueError('X[M,K] and W[K,N] must agree on K')


def _check_epilogue(bias, relu, n):
    if type(relu) is not bool:
        raise ValueError('relu must be a boolean')
    if bias is not None and (
        not isinstance(bias, (list, tuple)) or len(bias) != n
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in bias)
    ):
        raise ValueError('bias must have N finite values')


def _finish(value, offset, relu):
    value += offset
    if not math.isfinite(value):
        raise ValueError('The floating epilogue result must be finite')
    return max(0.0, value) if relu else value


def _k_bounds(k, activation_group, weight_group):
    # The product of the two scales is constant within a common interval.
    edges = sorted(set(range(0, k, activation_group))
                   | set(range(0, k, weight_group)) | {k})
    return list(zip(edges, edges[1:]))


def _integer_row(codes, scales, activation_group, qw, bounds, bias, relu):
    output, partials = [], []
    for n in range(qw.shape[1]):
        raw, scaled = [], []
        for start, stop in bounds:
            dot = sum(codes[k] * qw.q[k][n] for k in range(start, stop))
            raw.append(dot)
            scaled.append(dot * scales[start // activation_group]
                          * qw.scales[start // qw.group_size][n])
        output.append(_finish(math.fsum(scaled), 0.0 if bias is None else bias[n], relu))
        partials.append(raw)
    return output, partials


def _report(output, partials, bounds, scales, peak_codes):
    return {
        'output': output,
        'partials': partials,
        'k_bounds': bounds,
        'accumulator_bound_per_group': [(stop - start) * 127**2 for start, stop in bounds],
        'activation_scales': scales,
        'peak_activation_code_elements': peak_codes,
    }


def integer_w8a8(qx, qw, *, bias=None, relu=False):
    """Multiply materialized INT8 operands, scale each K-partial and apply epilogue."""
    _require_pair(qx, qw)
    m, k = qx.shape
    _check_epilogue(bias, relu, qw.shape[1])
    activation_group = qx.group_size or k
    bounds = _k_bounds(k, activation_group, qw.group_size)
    output, partials = [], []
    for index, codes in enumerate(qx.q):
        scales = qx.scales[0 if qx.axis is None else index]
        row, raw = _integer_row(codes, scales, activation_group, qw, bounds, bias, relu)
        output.append(row)
        partials.append(raw)
    return _report(output, partials, bounds, qx.scales, m * k)


def dequantized_w8a8(qx, qw, *, bias=None, relu=False):
    """Independent reference: recover floating operands before the dot."""
    _require_pair(qx, qw)
    _check_epilogue(bias, relu, qw.shape[1])
    return [[_finish(value, 0.0 if bias is None else bias[n], relu)
             for n, value in enumerate(row)]
            for row in matmul(dequantize(qx), dequantize(qw))]


def fused_dynamic_w8a8(inputs, qw, *, bias=None, relu=False):
    """Quantize and consume one complete activation row before advancing.

    Each token's scale still requires a row-wide amax. This CPU schedule
    avoids a full activation code tensor. The reported code count measures
    logical values rather than Python objects, aggregate memory, or I/O.
    """
    _require_int8(qw, (0,))
    if not isinstance(inputs, (list, tuple)) or not inputs:
        raise ValueError('Expected a nonempty activation matrix')
    k, n = qw.shape
    _check_epilogue(bias, relu, n)
    bounds = _k_bounds(k, k, qw.group_size)
    output, partials, activation_scales = [], [], []
    for values in inputs:
        encoded = activation_quantize([values], mode='dynamic_token')
        if encoded.shape[1] != k:
            raise ValueError('X[M,K] and W[K,N] must agree on K')
        scales = encoded.scales[0]
        row, raw = _integer_row(encoded.q[0], scales, k, qw, bounds, bias, relu)
        output.append(row)
        partials.append(raw)
        activation_scales.append(scales)
        del encoded
    return _report(output, partials, bounds, tuple(activation_scales), k)
