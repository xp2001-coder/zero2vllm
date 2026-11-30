"""CPU reference for X[M,K] @ W[K,N] with symmetric INT8 activation grids.

All code values and partial sums are Python integers. Floating scales and
output computation use Python arithmetic. This module allocates no packed
buffers and launches no low-precision kernel.
"""
import math
import struct

from zero2vllm.quantization.algorithms import code, matrix, matmul
from zero2vllm.quantization.calibration import parameters_from_range
from zero2vllm.quantization.tensor_contract import (
    QuantizedTensor,
    calculate_effective_bpw,
    dequantize,
    quantize_symmetric,
)
from zero2vllm.reference.quantization_overview import fp32_matrix


def activation_quantize(values, *, mode, calibration=None, block_size=None):
    """Encode INT8 with a frozen global scale, or dynamic row/K-group scales."""
    if mode == 'static_tensor':
        if calibration is None or block_size is not None:
            raise ValueError('Static tensor quantization requires calibration and no block size')
        x, calib = fp32_matrix(values), fp32_matrix(calibration)
        if len(calib[0]) != len(x[0]):
            raise ValueError('Activation and calibration tensors must agree on K')
        amax = max(abs(v) for row in calib for v in row)
        grid = parameters_from_range(-amax, amax, bits=8)
        codes = [[code(v, grid) for v in row] for row in x]
        return QuantizedTensor(
            shape=(len(x), len(x[0])),
            axis=None,
            group_size=None,
            bits=8,
            scheme='symmetric',
            scale_dtype='float64',
            pad_to_group=False,
            q=codes,
            scales=((grid.scale,),),
            zero_points=((0,),),
        )
    if calibration is not None:
        raise ValueError('Dynamic modes do not take calibration data')
    if mode == 'dynamic_token' and block_size is None:
        return quantize_symmetric(values, bits=8, axis=1, group_size=None)
    if mode == 'dynamic_token_block' and block_size is not None:
        return quantize_symmetric(values, bits=8, axis=1, group_size=block_size)
    raise ValueError('Choose dynamic_token or dynamic_token_block with a block size')


def activation_counts(values, encoded):
    """Count out-of-range values independently from values on endpoint codes."""
    if (not isinstance(encoded, QuantizedTensor) or encoded.bits != 8
            or encoded.scheme != 'symmetric'):
        raise ValueError('Activation counts expect symmetric INT8 codes')
    x = fp32_matrix(values)
    if (len(x), len(x[0])) != encoded.shape:
        raise ValueError('Activation shapes must match')
    qmax = encoded.integer_range[1]
    range_exceedances = 0
    endpoint_codes = 0
    for m, row in enumerate(x):
        for k, value in enumerate(row):
            a, b = encoded.parameter_index(m, k)
            # Compare in normalized units. A grid constructed from amax can
            # differ from its analytical endpoint by a floating-point ulp.
            u = abs(value) / encoded.scales[a][b]
            exceeds = u > qmax and not math.isclose(u, qmax, rel_tol=1e-14)
            range_exceedances += exceeds
            endpoint_codes += abs(encoded.q[m][k]) == qmax
    return dict(
        elements=math.prod(encoded.shape),
        range_exceedances=range_exceedances,
        endpoint_codes=endpoint_codes,
    )


def integer_linear(qx, qw):
    """Apply a scale product to each integer K-partial before adding outputs.

    qx has one global scale or one scale per token/K group. qw has a single
    scale per output column. The tail group uses only the logical K cells.
    """
    if (not isinstance(qx, QuantizedTensor) or not isinstance(qw, QuantizedTensor)
            or qx.bits != 8 or qw.bits != 8 or qx.scheme != 'symmetric'
            or qw.scheme != 'symmetric' or qx.axis not in (None, 1)
            or qw.axis != 0 or qx.pad_to_group or qw.pad_to_group):
        raise ValueError('Expected unpadded symmetric INT8 A and W with supported axes')
    m_count, k_count = qx.shape
    if qw.shape[0] != k_count or qw.group_size != k_count:
        raise ValueError('Expected same K and a full-K group per output column')
    n_count = qw.shape[1]
    group_size = qx.group_size or k_count
    bounds = [(start, min(start+group_size, k_count))
              for start in range(0, k_count, group_size)]
    output = []
    partials = []
    for m in range(m_count):
        row = []
        row_partials = []
        for n in range(n_count):
            raw = []
            terms = []
            for start, stop in bounds:
                dot = sum(qx.q[m][k] * qw.q[k][n] for k in range(start, stop))
                a, b = qx.parameter_index(m, start)
                raw.append(dot)
                terms.append(dot * qx.scales[a][b] * qw.scales[0][n])
            row.append(math.fsum(terms))
            row_partials.append(raw)
        output.append(row)
        partials.append(row_partials)
    return dict(output=output, partials=partials, k_bounds=bounds,
                accumulator_bound_per_group=[(hi-lo)*127**2 for lo, hi in bounds])


def binary16(values):
    """Round values to IEEE binary16 and return exact promoted Python floats."""
    try:
        return [[struct.unpack('<e', struct.pack('<e', v))[0] for v in row]
                for row in matrix(values)]
    except (OverflowError, struct.error) as exc:
        raise ValueError('Value cannot be represented as finite binary16') from exc


def weight_variant(values, bits):
    """Per-output W4/W8 or binary16, plus a logical buffer size estimate."""
    w = fp32_matrix(values)
    if type(bits) is not int or bits not in (4, 8, 16):
        raise ValueError('Weight precision must be 4, 8 or 16')
    if bits == 16:
        payload_bytes = 2*len(w)*len(w[0])
        return dict(values=binary16(w), encoded=None, value_bytes=payload_bytes,
                    scale_bytes=0, logical_bytes=payload_bytes)
    encoded = quantize_symmetric(w, bits=bits, axis=0, group_size=None,
                                 scale_dtype='float32')
    cost = calculate_effective_bpw(encoded)
    return dict(values=dequantize(encoded), encoded=encoded,
                value_bytes=(cost['weight_bits']+cost['byte_padding_bits'])//8,
                scale_bytes=cost['scale_bits']//8, logical_bytes=cost['estimated_bytes'])


def run_weight_network(values, weights):
    """Evaluate a small bias-free Linear/ReLU stack with floating activations."""
    features = matrix(values)
    if not weights:
        raise ValueError('Expected at least one Linear layer')
    for i, w in enumerate(weights):
        w = matrix(w)
        if len(features[0]) != len(w):
            raise ValueError('Linear input width does not match the weight K axis')
        features = matmul(features, w)
        if i+1 < len(weights):
            features = [[max(0.0, v) for v in row] for row in features]
    return features


def choose_policy(rows, *, max_bytes=None, max_nmse=None):
    """Select from evaluated rows using only selection-split NMSE and cost."""
    if (max_bytes is None) == (max_nmse is None):
        raise ValueError('Supply exactly one budget or quality limit')
    if max_bytes is not None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError('Byte budget must be a nonnegative integer')
        feasible = [row for row in rows if row['logical_bytes'] <= max_bytes]
        return min(feasible, key=lambda r: (r['selection_nmse'], r['logical_bytes'], r['bits']),
                   default=None)
    if type(max_nmse) not in (float, int) or not math.isfinite(max_nmse) or max_nmse < 0:
        raise ValueError('NMSE limit must be nonnegative and finite')
    feasible = [row for row in rows if row['selection_nmse'] <= max_nmse]
    return min(feasible, key=lambda r: (r['logical_bytes'], r['selection_nmse'], r['bits']),
               default=None)
