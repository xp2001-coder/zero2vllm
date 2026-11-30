"""Bounded, header-only inventory of local Hugging Face-style exports."""
from collections import defaultdict
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path


# A course limit, not the maximum supported by the upstream safetensors reader.
MAX_METADATA_BYTES = 16 * 1024 * 1024
DTYPE_BYTES = {
    'BOOL': 1, 'U8': 1, 'I8': 1,
    'F8_E4M3': 1, 'F8_E5M2': 1, 'F8_E8M0': 1,
    'I16': 2, 'U16': 2, 'F16': 2, 'BF16': 2,
    'I32': 4, 'U32': 4, 'F32': 4,
    'I64': 8, 'U64': 8, 'F64': 8,
}
CONFIG_KEYS = ('quantization_config', 'compression_config')


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key!r}')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f'Invalid JSON constant: {value}')


def _decode_object(data, label):
    try:
        obj = json.loads(
            data.decode('utf-8'), object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'{label}: {exc}') from exc
    if not isinstance(obj, dict):
        raise ValueError(f'{label}: expected a JSON object')
    return obj


def read_metadata(path):
    """Read a bounded UTF-8 JSON object and attest its bytes."""
    with path.open('rb') as stream:
        data = stream.read(MAX_METADATA_BYTES + 1)
    if len(data) > MAX_METADATA_BYTES:
        raise ValueError(f'{path.name}: metadata exceeds course size limit')
    return _decode_object(data, path.name), sha256(data).hexdigest()


def _tensor_shape(value):
    return (
        isinstance(value, list)
        and len(value) <= 64
        and all(type(dim) is int and 0 <= dim <= 2**64 - 1 for dim in value)
    )


def read_safetensors_header(path):
    """Validate a subset of safetensors using only its prefix, header and file size."""
    with path.open('rb', buffering=0) as stream:
        file_bytes = os.fstat(stream.fileno()).st_size
        size_prefix = stream.read(8)
        if len(size_prefix) != 8:
            raise ValueError(f'{path.name}: incomplete header size prefix')
        header_bytes = int.from_bytes(size_prefix, 'little')
        if not 2 <= header_bytes <= MAX_METADATA_BYTES:
            raise ValueError(f'{path.name}: invalid header size or course limit exceeded')
        payload_bytes = file_bytes - 8 - header_bytes
        if payload_bytes < 0:
            raise ValueError(f'{path.name}: header extends beyond file size')
        header = stream.read(header_bytes)
    if len(header) != header_bytes or not header.startswith(b'{'):
        raise ValueError(f'{path.name}: invalid safetensors header')
    entries = _decode_object(header, path.name)
    metadata = entries.pop('__metadata__', {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError(f'{path.name}: metadata values must be strings')

    spans = []
    tensors = {}
    for name, entry in entries.items():
        if not name or not isinstance(entry, dict):
            raise ValueError(f'{path.name}: invalid tensor descriptor for {name!r}')
        shape, dtype, offsets = entry.get('shape'), entry.get('dtype'), entry.get('data_offsets')
        if not _tensor_shape(shape) or not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
            raise ValueError(f'{path.name}: unsupported shape or dtype for tensor {name!r}')
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int for x in offsets)):
            raise ValueError(f'{path.name}: invalid offsets for tensor {name!r}')
        start, stop = offsets
        if not 0 <= start <= stop <= payload_bytes:
            raise ValueError(f'{path.name}: tensor {name!r} extends beyond the payload')
        if stop - start != prod(shape) * DTYPE_BYTES[dtype]:
            raise ValueError(f'{path.name}: shape and dtype disagree with tensor {name!r} byte span')
        spans.append((start, stop, name))
        tensors[name] = dict(shape=shape, dtype=dtype, data_offsets=offsets,
                             payload_bytes=stop - start)

    cursor = 0
    for start, stop, name in sorted(spans):
        if start != cursor:
            raise ValueError(f'{path.name}: overlapping offsets or a payload hole at {name!r}')
        cursor = stop
    if cursor != payload_bytes:
        raise ValueError(f'{path.name}: bytes outside the declared tensor spans')
    return dict(
        header_sha256=sha256(header).hexdigest(),
        header_bytes=header_bytes, payload_bytes=payload_bytes, file_bytes=file_bytes,
        tensors=tensors,
    )


def _local_file(root, name):
    if (not isinstance(name, str) or not name or name in ('.', '..')
            or any(char in name for char in '/\\:\0')):
        raise ValueError('Expected a filename within the checkpoint directory')
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing or out-of-directory checkpoint file: {name!r}')
    return path


def _read_inventory(root):
    single, index = root / 'model.safetensors', root / 'model.safetensors.index.json'
    if single.exists() and index.exists():
        raise ValueError('Expected one checkpoint layout, found both a single file and an index')
    if single.exists():
        name = single.name
        return {name: read_safetensors_header(_local_file(root, name))}, None

    record, index_hash = read_metadata(_local_file(root, index.name))
    weight_map = record.get('weight_map')
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError('A shard index needs a nonempty weight_map')
    expected = defaultdict(set)
    for name, shard in weight_map.items():
        if not name or not isinstance(shard, str) or not shard.endswith('.safetensors'):
            raise ValueError('Expected a tensor name mapped to a .safetensors filename')
        expected[shard].add(name)

    files = {}
    for filename, names in sorted(expected.items()):
        data = read_safetensors_header(_local_file(root, filename))
        observed = set(data['tensors'])
        if observed != names:
            raise ValueError(f'{filename}: index and header disagree '
                             f'(missing={sorted(names - observed)}, extra={sorted(observed - names)})')
        files[filename] = data
    return files, index_hash


def _quantization_declarations(config):
    fields = (
        'quant_method', 'format', 'quantization_status', 'config_groups', 'ignore',
        'bits', 'group_size', 'sym', 'zero_point', 'desc_act', 'version',
        'activation_scheme', 'weight_block_size',
    )
    declarations = {}
    for name in CONFIG_KEYS:
        candidate = config.get(name)
        if candidate is None:
            continue
        if not isinstance(candidate, dict):
            raise ValueError(f'config.json: {name} must be an object when present')
        groups = candidate.get('config_groups')
        if groups is not None and not isinstance(groups, dict):
            raise ValueError(f'config.json: {name}.config_groups must be an object when present')
        declarations[name] = {key: candidate[key] for key in fields if key in candidate}
    return declarations


def _contract_report(contract, declarations, tensors):
    if (not isinstance(contract, dict) or type(contract.get('schema_version')) is not int
            or contract['schema_version'] != 1):
        raise ValueError('Unsupported export contract schema version')
    if contract.keys() - {'schema_version', 'config_key', 'provenance', 'quantization', 'roles'}:
        raise ValueError('Unknown export contract fields')
    provenance = contract.get('provenance', {})
    fields = ('framework', 'framework_revision', 'algorithm', 'scheme')
    if (not isinstance(provenance, dict) or any(
        key not in fields or not isinstance(value, str) or not value.strip()
        for key, value in provenance.items()
    )):
        raise ValueError('Expected text provenance for framework, framework_revision, algorithm or scheme')
    expected = contract.get('quantization', {})
    if (not isinstance(expected, dict) or any(
        key not in ('quant_method', 'format') or not isinstance(value, str) or not value.strip()
        for key, value in expected.items()
    )):
        raise ValueError('Expected quantization declaration checks for quant_method or format')
    config_key = contract.get('config_key')
    if config_key is not None and config_key not in CONFIG_KEYS:
        raise ValueError('config_key must select quantization_config or compression_config')
    if config_key is None and len(declarations) == 1:
        config_key = next(iter(declarations))
    mismatches = []
    if config_key is None and len(declarations) > 1 and expected:
        mismatches.append(dict(field='config_key', expected='an explicit selection',
                               observed=list(declarations), issue='ambiguous_config'))
    else:
        observed_quant = declarations.get(config_key, {})
        if config_key is not None and config_key not in declarations:
            mismatches.append(dict(field='config_key', expected=config_key,
                                   observed=list(declarations), issue='missing_config'))
        mismatches.extend(dict(field=key, expected=value, observed=observed_quant.get(key))
                          for key, value in expected.items() if value != observed_quant.get(key))
    roles = contract.get('roles', [])
    if not isinstance(roles, list) or not (roles or expected):
        raise ValueError('A contract needs expected roles or quantization declarations')
    role_checks = []
    for entry in roles:
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str) or not entry[key].strip()
            for key in ('role', 'tensor')
        ):
            raise ValueError('Each role needs a nonempty role and exact tensor name')
        if entry.keys() - {'role', 'tensor', 'dtype', 'shape'}:
            raise ValueError('Unknown tensor role fields')
        shape, dtype = entry.get('shape'), entry.get('dtype')
        if 'shape' in entry and not _tensor_shape(shape):
            raise ValueError('Invalid expected tensor shape')
        if 'dtype' in entry and (not isinstance(dtype, str) or dtype not in DTYPE_BYTES):
            raise ValueError('Unsupported expected tensor dtype')
        name = entry['tensor']
        observed = tensors.get(name)
        problems = []
        if observed is None:
            problems.append('missing_tensor')
        else:
            if 'shape' in entry and shape != observed['shape']:
                problems.append('shape_mismatch')
            if 'dtype' in entry and dtype != observed['dtype']:
                problems.append('dtype_mismatch')
        role_checks.append(dict(expected=entry, observed=observed, issues=problems))

    return dict(
        status='mismatch' if mismatches or any(r['issues'] for r in role_checks) else 'matched',
        producer_declarations=provenance, config_key=config_key,
        quantization_mismatches=mismatches, roles=role_checks,
    )


def audit_checkpoint(directory, *, contract=None):
    """Inspect an export directory without loading weights or running a model."""
    root = Path(directory).resolve()
    config, config_hash = read_metadata(_local_file(root, 'config.json'))
    declarations = _quantization_declarations(config)
    files, index_hash = _read_inventory(root)
    inventory = {}
    for filename, file in files.items():
        for name, info in file['tensors'].items():
            inventory[name] = dict(shard=filename, **info)
    checked = _contract_report(contract, declarations, inventory) if contract is not None else dict(
        status='not_requested', producer_declarations={}, config_key=None,
        quantization_mismatches=[], roles=[],
    )
    return dict(
        schema_version=1,
        verification_scope='Local config, optional shard index, and safetensors headers only.',
        config=dict(
            sha256=config_hash, architectures=config.get('architectures'),
            model_type=config.get('model_type'), quantization_declarations=declarations,
        ),
        container='safetensors',
        index_sha256=index_hash,
        shards={
            filename: {key: val for key, val in file.items() if key != 'tensors'}
            for filename, file in files.items()
        },
        inventory=dict(sorted(inventory.items())),
        contract=checked,
        weight_values_read=False,
        runtime_validated=False,
    )
