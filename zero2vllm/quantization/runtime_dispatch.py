"""CPU teaching contracts for one W4A16 Linear's load-to-apply lifecycle.

This module uses two checkpoint layouts from 9.7 and a canonical CPU
layout. Its small dispatch table is a policy example, not vLLM's registry.
"""

from dataclasses import dataclass
from pathlib import Path
import struct

from zero2vllm.quantization.checkpoint_abi import (
    AWQ_GEMM,
    GPTQ_DIRECT,
    GPTQ_V1_MINUS_ONE,
    WORD_CODES,
    PackedInt4Linear,
    int4_linear,
    pack_int4_linear,
    unpack_int4_linear,
)
from zero2vllm.quantization.export_audit import read_metadata, read_safetensors_header
from zero2vllm.quantization.repack import repack_int4_linear


MARLIN_OPS = frozenset({'gptq_marlin_repack', 'marlin_gemm'})
AWQ_DQ_OP = 'awq_dequantize'


@dataclass(frozen=True)
class CheckpointConfig:
    quant_method: str
    disk_layout: str
    group_size: int


@dataclass(frozen=True)
class LinearRoute:
    config: CheckpointConfig
    n: int
    k: int
    layer_method: str
    kernel_candidate: str
    prepared_layout: str
    rejected_candidates: tuple[str, ...]


def parse_config(directory):
    """Validate the two exact producer profiles used in this experiment."""
    config, _ = read_metadata(Path(directory) / 'config.json')
    quant = config.get('quantization_config')
    if not isinstance(quant, dict):
        raise ValueError('Expected config.json: quantization_config object')
    bits, group = quant.get('bits'), quant.get('group_size')
    if type(bits) is not int or bits != 4 or type(group) is not int or group <= 0:
        raise ValueError('This lab needs bits=4 and a positive group_size')
    method = quant.get('quant_method')
    if method == 'awq' and quant.get('version') == 'gemm' and quant.get('zero_point') is True:
        return CheckpointConfig(method, AWQ_GEMM, group)
    if method == 'gptq' and quant.get('sym') is True and quant.get('checkpoint_format') == 'gptq':
        if quant.get('desc_act') is not False:
            raise ValueError('Grouped GPTQ teaching profile requires desc_act=false')
        return CheckpointConfig(method, GPTQ_V1_MINUS_ONE, group)
    raise ValueError('Unsupported profile: expected affine AWQ GEMM or symmetric legacy GPTQ')


def select_route(config, n, k, *, platform, capability, registered_ops,
                 activation_dtype='float16', batch_invariant=False, requested='auto'):
    """Select a method and expected post-load ABI before opening tensor payloads.

    The table models an SM80 example and pure AWQ explicit-DQ fallback.
    It omits other devices, kernels, padding and per-shape heuristics.
    """
    if requested not in ('auto', 'marlin', 'awq-dq'):
        raise ValueError('Unknown teaching kernel request')
    if any(type(x) is not int or x <= 0 or x % WORD_CODES for x in (n, k)):
        raise ValueError('Local N and K must be positive multiples of 8')
    if k % config.group_size:
        raise ValueError(f'Local K={k} cuts a group of {config.group_size}')
    if platform != 'cuda':
        raise ValueError(f'No verified teaching policy for platform {platform!r}')

    reasons = []
    if activation_dtype not in ('float16', 'bfloat16'):
        reasons.append(f'A16 required, got {activation_dtype}')
    if capability is None or capability < 80:
        reasons.append('Teaching Marlin profile requires SM80 or later')
    if config.group_size not in (32, 64, 128):
        reasons.append(f'Unsupported Marlin teaching group_size {config.group_size}')
    if batch_invariant:
        reasons.append('Marlin disabled by the batch-invariant policy')
    ops = set(registered_ops)
    missing_ops = sorted(MARLIN_OPS - ops)
    if missing_ops:
        reasons.append('Missing Marlin operator registration: ' + ', '.join(missing_ops))

    if requested != 'awq-dq' and not reasons:
        method = 'AutoAWQMarlinLinearMethod' if config.quant_method == 'awq' else 'AutoGPTQLinearMethod'
        return LinearRoute(config, n, k, method, 'MarlinLinearKernel',
                           GPTQ_DIRECT, ())
    if (requested != 'marlin' and config.quant_method == 'awq' and activation_dtype == 'float16'
            and AWQ_DQ_OP in ops):
        return LinearRoute(config, n, k, 'AutoAWQLinearMethod', 'AWQ explicit DQ + matmul',
                           AWQ_GEMM, tuple(reasons))
    detail = '; '.join(reasons) or 'AWQ DQ requires affine AWQ weights and registered awq_dequantize'
    raise ValueError(f'No compatible kernel under the teaching policy: {detail}')


def parameter_specs(route):
    """Describe the disk-layout slots allocated by a single-rank Linear."""
    config, n, k = route.config, route.n, route.k
    groups = k // config.group_size
    awq = config.disk_layout == AWQ_GEMM
    return {
        'qweight': {
            'dtype': 'I32', 'shape': [k, n // WORD_CODES] if awq else [k // WORD_CODES, n],
            'input_dim': 0, 'output_dim': 1, 'packed_dim': 1 if awq else 0, 'packed_factor': WORD_CODES,
        },
        'qzeros': {
            'dtype': 'I32', 'shape': [groups, n // WORD_CODES],
            'input_dim': 0, 'output_dim': 1, 'packed_dim': 1, 'packed_factor': WORD_CODES,
        },
        'scales': {
            'dtype': 'F16', 'shape': [groups, n],
            'input_dim': 0, 'output_dim': 1, 'packed_dim': None, 'packed_factor': None,
        },
    }


def load_weights(directory, prefix, route):
    """Load exact packed tensor names for one local projection and check its schema."""
    config, n, k = route.config, route.n, route.k
    path = Path(directory) / 'model.safetensors'
    header = read_safetensors_header(path)
    slots = {}
    trace = {}
    with path.open('rb') as stream:
        for role, spec in parameter_specs(route).items():
            dtype, shape = spec['dtype'], spec['shape']
            name = f'{prefix}.{role}'
            tensor = header['tensors'].get(name)
            if tensor is None:
                raise ValueError(f'Missing checkpoint tensor {name}')
            if tensor['shape'] != shape or tensor['dtype'] != dtype:
                raise ValueError(f'{name}: expected {dtype} {shape}, '
                                 f"got {tensor['dtype']} {tensor['shape']}")
            start, stop = tensor['data_offsets']
            stream.seek(8 + header['header_bytes'] + start)
            payload = stream.read(stop - start)
            if len(payload) != stop - start:
                raise ValueError(f'{name}: incomplete tensor payload')
            fmt = '<i' if dtype == 'I32' else '<e'
            values = [value for value, in struct.iter_unpack(fmt, payload)]
            columns = shape[1]
            slots[role] = tuple(tuple(values[i:i + columns]) for i in range(0, len(values), columns))
            trace[role] = {'checkpoint_name': name, 'shape': shape, 'dtype': dtype,
                           'data_offsets': [start, stop], 'payload_bytes': len(payload)}
    g_idx = None if config.disk_layout == AWQ_GEMM else tuple(i // config.group_size for i in range(k))
    return PackedInt4Linear(config.disk_layout, n, k, config.group_size, **slots, g_idx=g_idx), trace


def _check_abi(route, weights, expected_layout):
    expected = (expected_layout, route.n, route.k, route.config.group_size)
    got = (weights.layout, weights.n, weights.k, weights.group_size)
    if got != expected:
        raise ValueError(f'Packed ABI mismatch: expected {expected}, got {got}')


def process_weights_after_loading(route, loaded):
    """Prepare the CPU ABI once. Do not materialize floating-point weights."""
    _check_abi(route, loaded, route.config.disk_layout)
    if loaded.layout == route.prepared_layout:
        return loaded
    if loaded.layout == AWQ_GEMM:
        return repack_int4_linear(loaded, layout=route.prepared_layout)
    logical = unpack_int4_linear(loaded)
    # Our synthetic legacy producer stores z-1 for the symmetric midpoint z=8.
    # Check the bytes here. The native symmetric GPU path uses its type's bias.
    if any(z != 8 for row in logical.zero_points for z in row):
        raise ValueError('Unexpected legacy zero-point for a symmetric GPTQ checkpoint')
    return pack_int4_linear(logical, layout=route.prepared_layout)


def apply_reference(route, prepared, inputs):
    """Check that the selected consumer receives its ABI, then compute CPU Linear."""
    _check_abi(route, prepared, route.prepared_layout)
    return int4_linear(inputs, unpack_int4_linear(prepared))
