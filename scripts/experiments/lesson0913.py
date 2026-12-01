"""Replay a W4A16 Linear from serialized tensors to a checked CPU consumer."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import struct

from scripts.common import ROOT
from scripts.experiments.lesson0906 import write_fixture
from zero2vllm.quantization.checkpoint_abi import (
    AWQ_GEMM,
    GPTQ_DIRECT,
    GPTQ_V1_MINUS_ONE,
    LogicalInt4Linear,
    int4_linear,
    pack_int4_linear,
    unpack_int4_linear,
)
from zero2vllm.quantization.runtime_dispatch import (
    AWQ_DQ_OP,
    MARLIN_OPS,
    apply_reference,
    load_weights,
    parameter_specs,
    parse_config,
    process_weights_after_loading,
    select_route,
)


DEFAULT_OUTPUT = ROOT / '.local/runs/part-09-quantization/13-runtime-integration'
PREFIX = 'model.layers.0.self_attn.o_proj'
N, K, GROUP_SIZE = 64, 128, 32
SPARSE_INPUTS = (
    ((0, 1.0),),
    ((1, 1.0), (41, -0.5), (72, 0.25), (127, 2.0)),
)
SM80 = dict(platform='cuda', capability=80, registered_ops=MARLIN_OPS | {AWQ_DQ_OP})


def _code(n, k):
    return (n + 3 * k + k // GROUP_SIZE) % 16


def _scale(g, n):
    return (1 + g + n % 4) / 16


def _zero(g, n, affine):
    return 5 + (g + n) % 7 if affine else 8


def _tensor(rows, dtype):
    fmt = '<i' if dtype == 'I32' else '<e'
    payload = b''.join(struct.pack(fmt, value) for row in rows for value in row)
    return {'dtype': dtype, 'shape': [len(rows), len(rows[0])], 'payload_hex': payload.hex()}


def create_fixture(affine):
    """Produce deterministic bytes with one real tensor name per packed role."""
    groups = K // GROUP_SIZE
    logical = LogicalInt4Linear(
        [[_code(n, k) for k in range(K)] for n in range(N)],
        [[_scale(g, n) for n in range(N)] for g in range(groups)],
        [[_zero(g, n, affine) for n in range(N)] for g in range(groups)],
        GROUP_SIZE,
    )
    layout = AWQ_GEMM if affine else GPTQ_V1_MINUS_ONE
    checkpoint = pack_int4_linear(logical, layout=layout)
    quant = dict(bits=4, group_size=GROUP_SIZE)
    if affine:
        quant.update(quant_method='awq', version='gemm', zero_point=True)
    else:
        quant.update(quant_method='gptq', checkpoint_format='gptq', sym=True, desc_act=False)
    return {
        'schema_version': 1,
        'config': {'quantization_config': quant},
        'tensors': {f'{PREFIX}.{name}': _tensor(getattr(checkpoint, name), dtype)
                    for name, dtype in (('qweight', 'I32'), ('qzeros', 'I32'), ('scales', 'F16'))},
    }


def _expected(affine):
    # Direct equation from sparse inputs, no decoder or packed words involved.
    return [[sum(x * (_code(n, k) - _zero(k // GROUP_SIZE, n, affine))
                 * _scale(k // GROUP_SIZE, n) for k, x in row) for n in range(N)]
            for row in SPARSE_INPUTS]


def _dense_inputs():
    rows = [dict(entries) for entries in SPARSE_INPUTS]
    return [[row.get(k, 0.0) for k in range(K)] for row in rows]


def _max_abs(actual, expected):
    return max(abs(x - y) for row, reference in zip(actual, expected, strict=True)
               for x, y in zip(row, reference, strict=True))


def _packed_snapshot(weights):
    result = {'layout': weights.layout}
    for role in ('qweight', 'qzeros', 'scales'):
        rows = getattr(weights, role)
        value = rows[0][0]
        result[role] = {'shape': [len(rows), len(rows[0])],
                        'first_value': value if role == 'scales' else f'0x{value & 0xffffffff:08x}'}
    return result


def _run(directory, affine, **selection):
    config = parse_config(directory)
    route = select_route(config, N, K, **(SM80 | selection))
    loaded, assigned = load_weights(directory, PREFIX, route)
    prepared = process_weights_after_loading(route, loaded)
    inputs = _dense_inputs()
    output = apply_reference(route, prepared, inputs)
    return {
        'configuration': asdict(config),
        'environment': {
            'platform': selection.get('platform', SM80['platform']),
            'capability': selection.get('capability', SM80['capability']),
            'registered_ops': sorted(selection.get('registered_ops', SM80['registered_ops'])),
            'activation_dtype': selection.get('activation_dtype', 'float16'),
            'batch_invariant': selection.get('batch_invariant', False),
            'requested': selection.get('requested', 'auto'),
        },
        'create_weights': {
            'layer_method': route.layer_method,
            'kernel_candidate': route.kernel_candidate,
            'required_cpu_layout': route.prepared_layout,
            'rejected_candidates': route.rejected_candidates,
            'registered_parameters': parameter_specs(route),
        },
        'load_weights': {'assigned_parameters': assigned,
                         'container_sha256': sha256((directory / 'model.safetensors').read_bytes()).hexdigest()},
        'process_weights_after_loading': {
            'before': _packed_snapshot(loaded),
            'after': _packed_snapshot(prepared),
            'reused_loaded_object': loaded is prepared,
        },
        'apply': {'actual_consumer': 'CPU reference Linear', 'output_shape_M_N': [len(output), len(output[0])],
                  'output_first_four_per_row': [row[:4] for row in output],
                  'max_abs_vs_scalar_equation': _max_abs(output, _expected(affine))},
    }, route, loaded


def _reject(phase, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError as error:
        return {'phase': phase, 'rejected': True, 'message': str(error)}
    return {'phase': phase, 'rejected': False}


def _write_checkpoint(root, name, fixture):
    destination = root / name
    destination.mkdir(parents=True, exist_ok=True)
    write_fixture(destination, fixture)
    return destination


def _faults(output_dir, routes):
    awq_route, awq_loaded, gptq_loaded = routes
    config = awq_route.config
    phase = 'create_weights'
    result = {
        'forced_marlin_in_batch_invariant': _reject(
            phase, select_route, config, N, K, **SM80, requested='marlin', batch_invariant=True,
        ),
        'unverified_metax_registry': _reject(
            phase, select_route, config, N, K, platform='metax', capability=None, registered_ops=(),
        ),
        'local_k_cuts_a_group': _reject(phase, select_route, config, N, 80, **SM80),
        'apply_before_repack': _reject('apply', apply_reference, awq_route, awq_loaded, _dense_inputs()),
    }
    fixture = create_fixture(False)
    fixture['config']['quantization_config']['desc_act'] = True
    grouped_desc_act = _write_checkpoint(output_dir, 'invalid-desc-act', fixture)
    result['grouped_desc_act'] = _reject('configuration', parse_config, grouped_desc_act)

    fixture = create_fixture(True)
    fixture['tensors'][f'{PREFIX}.zeros'] = fixture['tensors'].pop(f'{PREFIX}.qzeros')
    renamed = _write_checkpoint(output_dir, 'invalid-parameter-name', fixture)
    result['missing_qzeros_destination'] = _reject('load_weights', load_weights, renamed, PREFIX, awq_route)
    return result, {
        'legacy_zeros_read_as_direct_max_abs': _max_abs(
            int4_linear(_dense_inputs(), unpack_int4_linear(replace(gptq_loaded, layout=GPTQ_DIRECT))),
            _expected(False),
        ),
    }


def run_lab(output_dir):
    awq = _write_checkpoint(output_dir, 'awq-gemm', create_fixture(True))
    gptq = _write_checkpoint(output_dir, 'gptq-legacy', create_fixture(False))
    awq_case, awq_route, awq_loaded = _run(awq, True)
    gptq_case, _, gptq_loaded = _run(gptq, False)
    batch_case, _, _ = _run(awq, True, batch_invariant=True)
    missing_op_case, _, _ = _run(awq, True, registered_ops={AWQ_DQ_OP, 'marlin_gemm'})
    cases = {
        'awq_marlin_candidate': awq_case,
        'gptq_marlin_candidate': gptq_case,
        'awq_batch_invariant_fallback': batch_case,
        'awq_missing_repack_op_fallback': missing_op_case,
    }
    faults, silent = _faults(output_dir, (awq_route, awq_loaded, gptq_loaded))
    verified = (
        all(case['apply']['max_abs_vs_scalar_equation'] == 0 for case in cases.values())
        and all(case['create_weights']['kernel_candidate'] == 'MarlinLinearKernel'
                for case in (awq_case, gptq_case))
        and all(case['process_weights_after_loading']['reused_loaded_object']
                and case['create_weights']['rejected_candidates'] for case in (batch_case, missing_op_case))
        and all(case['rejected'] for case in faults.values())
        and silent['legacy_zeros_read_as_direct_max_abs'] > 0
    )
    return {
        'schema_version': 1,
        'scope': 'CPU only. Dispatch profiles are modeled, and the prepared ABI is a teaching layout.',
        'projection': PREFIX, 'logical_shape_N_K': [N, K], 'group_size': GROUP_SIZE,
        'nonzero_inputs_by_row': SPARSE_INPUTS,
        'runs': cases, 'rejected_cases': faults, 'silent_error_injection': silent,
        'verification_passed': verified,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab(args.output_dir)
    output = args.output_dir / 'summary.json'
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n',
                      encoding='utf-8', newline='\n')
    print(f'Quantized Linear runtime lab: {output}')
    return 0 if report['verification_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
