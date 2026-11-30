import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.experiments.lesson0906 import DEFAULT_FIXTURE, main, write_fixture
from zero2vllm.quantization.export_audit import (
    MAX_METADATA_BYTES,
    audit_checkpoint,
    read_safetensors_header,
)


class ExportAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.checkpoint = self.directory / 'checkpoint'
        self.checkpoint.mkdir()
        self.fixture = json.loads(DEFAULT_FIXTURE.read_text(encoding='utf-8'))
        write_fixture(self.checkpoint, self.fixture)
        self.file = self.checkpoint / 'model.safetensors'

    def write_header(self, header, payload=b'', *, path=None):
        if not isinstance(header, bytes):
            header = json.dumps(header, separators=(',', ':')).encode('utf-8')
        (path or self.file).write_bytes(len(header).to_bytes(8, 'little') + header + payload)

    def write_index(self, mapping):
        (self.checkpoint / 'model.safetensors.index.json').write_text(
            json.dumps({'weight_map': mapping}), encoding='utf-8',
        )

    def test_fixture_reports_distinct_declared_and_observed_fields(self):
        result = audit_checkpoint(self.checkpoint, contract=self.fixture['contract'])
        self.assertEqual(result['contract']['status'], 'matched')
        self.assertEqual(result['contract']['producer_declarations']['framework'], 'zero2vllm fixture writer')
        quant = result['config']['quantization_declarations']['quantization_config']
        self.assertEqual(quant['format'], 'teaching-packed-int4-v1')
        self.assertEqual(quant['config_groups']['group_0']['weights']['group_size'], 4)
        self.assertEqual(result['inventory']['linear.weight_scale']['shape'], [2, 2])
        self.assertEqual(result['shards']['model.safetensors']['payload_bytes'], 32)
        self.assertFalse(result['weight_values_read'])
        self.assertFalse(result['runtime_validated'])

    def test_inventory_without_contract_does_not_guess_role_or_producer(self):
        result = audit_checkpoint(self.checkpoint)
        self.assertEqual(result['contract']['status'], 'not_requested')
        self.assertEqual(result['contract']['producer_declarations'], {})
        self.assertEqual(result['contract']['roles'], [])

    def test_contract_mismatch_distinguishes_format_shape_dtype_and_absence(self):
        contract = copy.deepcopy(self.fixture['contract'])
        contract['quantization']['format'] = 'another-format'
        contract['roles'][0]['shape'] = [2, 2]
        contract['roles'][0]['dtype'] = 'I8'
        contract['roles'][1]['tensor'] = 'renamed.scale'
        result = audit_checkpoint(self.checkpoint, contract=contract)['contract']
        self.assertEqual(result['status'], 'mismatch')
        self.assertEqual(result['quantization_mismatches'][0]['field'], 'format')
        self.assertEqual(result['roles'][0]['issues'], ['shape_mismatch', 'dtype_mismatch'])
        self.assertEqual(result['roles'][1]['issues'], ['missing_tensor'])

    def test_legacy_top_level_key_is_observed_and_supported_by_contract(self):
        config = self.fixture['config']
        config['compression_config'] = config.pop('quantization_config')
        write_fixture(self.checkpoint, self.fixture)
        contract = copy.deepcopy(self.fixture['contract'])
        del contract['config_key']
        result = audit_checkpoint(self.checkpoint, contract=contract)
        self.assertEqual(list(result['config']['quantization_declarations']), ['compression_config'])
        self.assertEqual(result['contract']['config_key'], 'compression_config')
        self.assertEqual(result['contract']['status'], 'matched')

    def test_ambiguous_config_requires_explicit_selection_for_format(self):
        config = self.fixture['config']
        config['compression_config'] = {'quant_method': 'other', 'format': 'other'}
        write_fixture(self.checkpoint, self.fixture)
        contract = copy.deepcopy(self.fixture['contract'])
        del contract['config_key']
        result = audit_checkpoint(self.checkpoint, contract=contract)
        self.assertEqual(len(result['config']['quantization_declarations']), 2)
        self.assertEqual(result['contract']['quantization_mismatches'][0]['issue'], 'ambiguous_config')
        contract['config_key'] = 'quantization_config'
        self.assertEqual(audit_checkpoint(self.checkpoint, contract=contract)['contract']['status'], 'matched')

    def test_header_size_checks_before_reading_header(self):
        for prefix, pattern in [
            (b'1234567', 'incomplete header size'),
            ((MAX_METADATA_BYTES + 1).to_bytes(8, 'little'), 'course limit'),
            ((128).to_bytes(8, 'little'), 'extends beyond file size'),
        ]:
            with self.subTest(pattern=pattern):
                self.file.write_bytes(prefix)
                with self.assertRaisesRegex(ValueError, pattern):
                    read_safetensors_header(self.file)

    def test_rejects_invalid_data_spans(self):
        for second, data, pattern in [
            ([0, 1], b'x', 'overlapping offsets'),
            ([2, 3], b'xyz', 'payload hole'),
            ([1, 2], b'x', 'extends beyond the payload'),
            ([1, 2], b'xyz', 'outside the declared tensor spans'),
            ([1, 3], b'xyz', 'shape and dtype disagree'),
        ]:
            with self.subTest(second=second, pattern=pattern):
                self.write_header({
                    'a': {'dtype': 'I8', 'shape': [1], 'data_offsets': [0, 1]},
                    'b': {'dtype': 'I8', 'shape': [1], 'data_offsets': second},
                }, data)
                with self.assertRaisesRegex(ValueError, pattern):
                    read_safetensors_header(self.file)

    def test_scalar_empty_tensor_and_out_of_order_entries(self):
        self.write_header({
            'b': {'dtype': 'F16', 'shape': [1], 'data_offsets': [4, 6]},
            'zero': {'dtype': 'F16', 'shape': [0, 5], 'data_offsets': [4, 4]},
            'a': {'dtype': 'F32', 'shape': [], 'data_offsets': [0, 4]},
        }, b'\0' * 6)
        report = read_safetensors_header(self.file)
        self.assertEqual(report['tensors']['a']['payload_bytes'], 4)
        self.assertEqual(report['tensors']['zero']['payload_bytes'], 0)

    def test_duplicate_tensor_keys_and_unsupported_dtype_are_rejected(self):
        self.write_header(b'{"a":{},"a":{}}')
        with self.assertRaisesRegex(ValueError, 'Duplicate JSON key'):
            read_safetensors_header(self.file)
        self.write_header({'a': {'dtype': 'F4', 'shape': [1], 'data_offsets': [0, 1]}}, b'x')
        with self.assertRaisesRegex(ValueError, 'unsupported shape or dtype'):
            read_safetensors_header(self.file)

    def test_shard_index_matches_every_header(self):
        first = 'model-00001-of-00002.safetensors'
        second = 'model-00002-of-00002.safetensors'
        self.file.rename(self.checkpoint / first)
        self.write_header({'extra': {'dtype': 'I8', 'shape': [1], 'data_offsets': [0, 1]}},
                          b'x', path=self.checkpoint / second)
        mapping = dict.fromkeys(self.fixture['tensors'], first)
        mapping['extra'] = second
        self.write_index(mapping)
        report = audit_checkpoint(self.checkpoint, contract=self.fixture['contract'])
        self.assertEqual(list(report['shards']), [first, second])
        self.assertEqual(report['inventory']['extra']['shard'], second)
        self.assertEqual(report['contract']['status'], 'matched')
        self.write_index({'missing': first})
        with self.assertRaisesRegex(ValueError, 'index and header disagree'):
            audit_checkpoint(self.checkpoint)

    def test_shard_index_does_not_follow_parent_paths(self):
        self.file.rename(self.directory / self.file.name)
        self.write_index({'linear.weight_packed': '../model.safetensors'})
        with self.assertRaisesRegex(ValueError, 'within the checkpoint directory'):
            audit_checkpoint(self.checkpoint)

    def test_cli_reports_mismatch_as_exit_one(self):
        contract = {
            'schema_version': 1,
            'roles': [{'role': 'scale', 'tensor': 'does.not.exist'}],
        }
        contract_path = self.directory / 'contract.json'
        contract_path.write_text(json.dumps(contract), encoding='utf-8')
        output = self.directory / 'report'
        argv = ['--checkpoint', str(self.checkpoint), '--contract', str(contract_path),
                '--output-dir', str(output)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(argv), 1)
        report = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(report['source_kind'], 'local_checkpoint')
        self.assertEqual(report['contract']['roles'][0]['issues'], ['missing_tensor'])

    def test_contract_rejects_misspelled_role_field(self):
        contract = copy.deepcopy(self.fixture['contract'])
        contract['roles'][0]['dtpye'] = contract['roles'][0].pop('dtype')
        with self.assertRaisesRegex(ValueError, 'Unknown tensor role fields'):
            audit_checkpoint(self.checkpoint, contract=contract)


if __name__ == '__main__':
    unittest.main()
