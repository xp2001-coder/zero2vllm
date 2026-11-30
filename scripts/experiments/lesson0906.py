"""Inspect a small teaching export or a local checkpoint without loading weights."""
import argparse
import json
from pathlib import Path
import tempfile

from scripts.common import ROOT
from zero2vllm.quantization.export_audit import audit_checkpoint, read_metadata


LESSON = ROOT / 'docs/chapters/part-09-quantization/06-quantization-frameworks-and-export'
DEFAULT_FIXTURE = LESSON / 'data/fixture.json'
DEFAULT_OUTPUT = ROOT / '.local/runs/part-09-quantization/06-export'


def write_fixture(directory, fixture):
    """Write a valid small container from literal bytes, with no external exporter."""
    if type(fixture.get('schema_version')) is not int or fixture['schema_version'] != 1:
        raise ValueError('Unsupported fixture schema version')
    config = json.dumps(fixture['config'], ensure_ascii=False, indent=2) + '\n'
    (directory / 'config.json').write_text(config, encoding='utf-8', newline='\n')

    payload = bytearray()
    header = {}
    for name, spec in fixture['tensors'].items():
        start = len(payload)
        payload.extend(bytes.fromhex(spec['payload_hex']))
        header[name] = dict(dtype=spec['dtype'], shape=spec['shape'],
                            data_offsets=[start, len(payload)])
    encoded = json.dumps(header, separators=(',', ':')).encode('utf-8')
    encoded += b' ' * ((-len(encoded)) % 8)
    with (directory / 'model.safetensors').open('wb') as stream:
        stream.write(len(encoded).to_bytes(8, 'little'))
        stream.write(encoded)
        stream.write(payload)


def run_fixture(directory, fixture, contract):
    # Creation is explicit and owned by this command. Inspect exactly the same files
    # an external export would expose to the header reader.
    with tempfile.TemporaryDirectory(prefix='lesson0906-fixture-', dir=directory) as tmp:
        checkpoint = Path(tmp)
        write_fixture(checkpoint, fixture)
        return audit_checkpoint(checkpoint, contract=contract)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Local export directory')
    parser.add_argument('--contract', type=Path, help='Optional producer declarations and tensor roles in JSON')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        output_dir = args.output_dir.resolve()
        output = (output_dir / 'summary.json').resolve()
        if not output.is_relative_to(output_dir):
            raise ValueError('The summary path must be within the output directory')
        if args.contract is not None and output == args.contract.resolve():
            raise ValueError('The summary must not overwrite the contract file')
        if args.checkpoint is not None and output.is_relative_to(args.checkpoint.resolve()):
            raise ValueError('The summary must be written outside the checkpoint directory')
        contract = read_metadata(args.contract)[0] if args.contract is not None else None
        if args.checkpoint is not None:
            report = audit_checkpoint(args.checkpoint, contract=contract)
            report['source_kind'] = 'local_checkpoint'
        else:
            fixture, fixture_hash = read_metadata(DEFAULT_FIXTURE)
            output_dir.mkdir(parents=True, exist_ok=True)
            report = run_fixture(output_dir, fixture, fixture['contract'] if contract is None else contract)
            report['source_kind'] = 'teaching_fixture'
            report['fixture_sha256'] = fixture_hash
        output_dir.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
        output.write_text(text, encoding='utf-8', newline='\n')
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(2, f'Invalid checkpoint or input: {exc}\n')
    print(f"Export preflight ({report['contract']['status']}): {output}")
    return 1 if report['contract']['status'] == 'mismatch' else 0


if __name__ == '__main__':
    raise SystemExit(main())
