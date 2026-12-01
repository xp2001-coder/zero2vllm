from pathlib import Path
import tempfile
import unittest

from scripts.experiments.lesson0906 import write_fixture
from scripts.experiments.lesson0913 import K, N, PREFIX, SM80, create_fixture, run_lab
from zero2vllm.quantization.checkpoint_abi import AWQ_GEMM, GPTQ_DIRECT
from zero2vllm.quantization.runtime_dispatch import (
    load_weights,
    parse_config,
    process_weights_after_loading,
    select_route,
)


class RuntimeDispatchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_end_to_end_replay_checks_all_phases(self):
        report = run_lab(self.root)
        self.assertTrue(report['verification_passed'])
        runs = report['runs']
        awq = runs['awq_marlin_candidate']
        gptq = runs['gptq_marlin_candidate']
        fallback = runs['awq_batch_invariant_fallback']
        self.assertEqual(awq['create_weights']['layer_method'], 'AutoAWQMarlinLinearMethod')
        self.assertEqual(gptq['create_weights']['layer_method'], 'AutoGPTQLinearMethod')
        self.assertEqual(fallback['create_weights']['layer_method'], 'AutoAWQLinearMethod')
        self.assertEqual(awq['create_weights']['registered_parameters']['qweight']['packed_dim'], 1)
        self.assertEqual(gptq['create_weights']['registered_parameters']['qweight']['packed_dim'], 0)
        self.assertEqual(awq['apply'], fallback['apply'])
        self.assertEqual(awq['apply']['output_first_four_per_row'][0],
                         [-0.3125, -0.625, -0.9375, -1.25])
        self.assertEqual(awq['process_weights_after_loading']['before']['qweight']['shape'], [128, 8])
        self.assertEqual(awq['process_weights_after_loading']['after']['qweight']['shape'], [16, 64])
        self.assertEqual(gptq['process_weights_after_loading']['before']['qzeros']['first_value'], '0x77777777')
        self.assertEqual(gptq['process_weights_after_loading']['after']['qzeros']['first_value'], '0x88888888')
        self.assertTrue(all(fault['rejected'] for fault in report['rejected_cases'].values()))
        self.assertGreater(report['silent_error_injection']['legacy_zeros_read_as_direct_max_abs'], 0)

    def test_same_bytes_different_shape_rejected_by_destination(self):
        fixture = create_fixture(True)
        fixture['tensors'][f'{PREFIX}.qweight']['shape'].reverse()
        write_fixture(self.root, fixture)
        config = parse_config(self.root)
        route = select_route(config, N, K, **SM80)
        with self.assertRaisesRegex(ValueError, r'expected I32 \[128, 8\], got I32 \[8, 128\]'):
            load_weights(self.root, PREFIX, route)

    def test_loaded_awq_bytes_support_two_distinct_post_load_abis(self):
        write_fixture(self.root, create_fixture(True))
        config = parse_config(self.root)
        marlin = select_route(config, N, K, **SM80)
        fallback = select_route(config, N, K, **SM80, requested='awq-dq')
        loaded, assigned = load_weights(self.root, PREFIX, marlin)
        self.assertEqual(loaded.layout, AWQ_GEMM)
        self.assertEqual(assigned['qweight']['payload_bytes'], 4096)
        self.assertEqual(assigned['qzeros']['data_offsets'], [4096, 4224])
        self.assertIs(process_weights_after_loading(fallback, loaded), loaded)
        self.assertEqual(process_weights_after_loading(marlin, loaded).layout, GPTQ_DIRECT)

    def test_gptq_cannot_fallback_to_awq_consumer(self):
        write_fixture(self.root, create_fixture(False))
        config = parse_config(self.root)
        with self.assertRaisesRegex(ValueError, 'requires affine AWQ'):
            select_route(config, N, K, **SM80, requested='awq-dq')


if __name__ == '__main__':
    unittest.main()
