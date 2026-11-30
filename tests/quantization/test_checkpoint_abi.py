import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.experiments.lesson0907 import LAYOUTS, lesson_fixture, main, run_lab
from zero2vllm.quantization.checkpoint_abi import (
    AWQ_GEMM,
    AWQ_LOGICAL_TO_SLOT,
    AWQ_SLOTS,
    GPTQ_DIRECT,
    GPTQ_V1_MINUS_ONE,
    LogicalInt4Linear,
    dequantize_int4_linear,
    int4_linear,
    pack_int4_linear,
    unpack_int4_linear,
)


class CheckpointAbiTests(unittest.TestCase):
    def setUp(self):
        self.logical, self.inputs = lesson_fixture()

    def test_gptq_golden_words_gather_along_input_channels(self):
        checkpoint = pack_int4_linear(self.logical, layout=GPTQ_DIRECT)
        self.assertEqual((len(checkpoint.qweight), len(checkpoint.qweight[0])), (4, 16))
        self.assertEqual(checkpoint.qweight[0][0], 0x76543210)
        self.assertEqual(checkpoint.qweight[1][0], -19088744)
        self.assertEqual(checkpoint.qweight[0][8].to_bytes(4, 'little', signed=True).hex(), '98badcfe')
        self.assertEqual(checkpoint.qzeros[0][0].to_bytes(4, 'little', signed=True).hex(), '547698ba')
        self.assertEqual(checkpoint.g_idx[:10], (0, 0, 0, 0, 0, 0, 0, 0, 1, 1))

    def test_awq_golden_words_interleave_output_channels_for_weights_and_zeros(self):
        checkpoint = pack_int4_linear(self.logical, layout=AWQ_GEMM)
        self.assertEqual(AWQ_SLOTS, (0, 2, 4, 6, 1, 3, 5, 7))
        self.assertEqual(AWQ_LOGICAL_TO_SLOT, (0, 4, 1, 5, 2, 6, 3, 7))
        self.assertEqual((len(checkpoint.qweight), len(checkpoint.qweight[0])), (32, 2))
        self.assertEqual(checkpoint.qweight[0][0], 0x75316420)
        self.assertEqual(checkpoint.qweight[0][1] & 0xffffffff, 0xFDB9ECA8)
        self.assertEqual(checkpoint.qzeros[0][0] & 0xffffffff, 0xB975A864)
        self.assertIsNone(checkpoint.g_idx)

    def test_legacy_minus_one_changes_words_not_the_correctly_decoded_result(self):
        direct = pack_int4_linear(self.logical, layout=GPTQ_DIRECT)
        legacy = pack_int4_linear(self.logical, layout=GPTQ_V1_MINUS_ONE)
        self.assertEqual(legacy.qweight, direct.qweight)
        self.assertEqual(legacy.qzeros[0][0] & 0xffffffff, 0xA9876543)
        self.assertEqual(unpack_int4_linear(legacy).zero_points, self.logical.zero_points)
        wrong = unpack_int4_linear(replace(legacy, layout=GPTQ_DIRECT))
        self.assertEqual(wrong.zero_points[0][0], 3)
        self.assertEqual(dequantize_int4_linear(wrong)[0][0], -0.1875)
        self.assertEqual(dequantize_int4_linear(self.logical)[0][0], -0.25)

    def test_legacy_subset_rejects_unrepresentable_zero_in_both_directions(self):
        layer = replace(self.logical, zero_points=((0,) * 16,) * 4)
        direct = pack_int4_linear(layer, layout=GPTQ_DIRECT)
        self.assertEqual(unpack_int4_linear(direct), layer)
        with self.assertRaisesRegex(ValueError, 'Legacy minus-one zero-points'):
            pack_int4_linear(layer, layout=GPTQ_V1_MINUS_ONE)
        legacy = pack_int4_linear(self.logical, layout=GPTQ_V1_MINUS_ONE)
        bad_first_row = (0x0000000F, legacy.qzeros[0][1])
        invalid = replace(legacy, qzeros=(bad_first_row, *legacy.qzeros[1:]))
        with self.assertRaisesRegex(ValueError, 'zero-point 16'):
            unpack_int4_linear(invalid)

    def test_all_profiles_restore_the_same_linear_with_hand_checked_outputs(self):
        expected_first_row = [-0.25, -0.5, -0.75, -1.0] * 2 + [0.25, 0.5, 0.75, 1.0] * 2
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                restored = unpack_int4_linear(pack_int4_linear(self.logical, layout=layout))
                self.assertEqual(restored, self.logical)
                output = int4_linear(self.inputs, restored)
                self.assertEqual(output[0], expected_first_row)
                self.assertEqual(output[1][0], -0.078125)
                self.assertEqual(output[1][14], 2.703125)

    def test_g_idx_can_change_values_without_changing_words(self):
        contig = pack_int4_linear(self.logical, layout=GPTQ_DIRECT)
        logical = replace(self.logical, g_idx=tuple(k % 4 for k in range(32)))
        changed = pack_int4_linear(logical, layout=GPTQ_DIRECT)
        self.assertEqual(changed.qweight, contig.qweight)
        self.assertEqual(changed.qzeros, contig.qzeros)
        self.assertEqual(unpack_int4_linear(changed).g_idx, logical.g_idx)
        self.assertEqual(dequantize_int4_linear(logical)[0][1], -0.5)
        self.assertEqual(dequantize_int4_linear(self.logical)[0][1], -0.1875)
        with self.assertRaisesRegex(ValueError, 'implicit contiguous groups'):
            pack_int4_linear(logical, layout=AWQ_GEMM)

    def test_tensor_count_does_not_make_packed_axes_interchangeable(self):
        gptq = pack_int4_linear(self.logical, layout=GPTQ_DIRECT)
        awq = pack_int4_linear(self.logical, layout=AWQ_GEMM)
        self.assertEqual(sum(map(len, gptq.qweight)), sum(map(len, awq.qweight)))
        with self.assertRaisesRegex(ValueError, r'qweight must have shape \[32,2\]'):
            replace(awq, qweight=gptq.qweight)

    def test_packed_abi_rejects_bad_dtype_scales_and_group_metadata(self):
        checkpoint = pack_int4_linear(self.logical, layout=GPTQ_DIRECT)
        first = (0xFEDCBA98, *checkpoint.qweight[0][1:])
        with self.assertRaisesRegex(ValueError, 'Invalid value in qweight'):
            replace(checkpoint, qweight=(first, *checkpoint.qweight[1:]))
        first_scale = (0.1, *checkpoint.scales[0][1:])
        with self.assertRaisesRegex(ValueError, 'Invalid value in scales'):
            replace(checkpoint, scales=(first_scale, *checkpoint.scales[1:]))
        with self.assertRaisesRegex(ValueError, 'g_idx must give one valid group ID'):
            replace(checkpoint, g_idx=(4,) * 32)
        with self.assertRaisesRegex(ValueError, 'requires explicit g_idx'):
            replace(checkpoint, g_idx=None)

    def test_awq_only_packs_the_output_axis_but_keeps_complete_groups(self):
        small = LogicalInt4Linear(((3,) * 6,) * 8, ((0.25,) * 8,) * 2,
                                  ((2,) * 8,) * 2, group_size=3)
        restored = unpack_int4_linear(pack_int4_linear(small, layout=AWQ_GEMM))
        self.assertEqual(restored, small)
        with self.assertRaisesRegex(ValueError, 'complete 8-code words'):
            pack_int4_linear(small, layout=GPTQ_DIRECT)
        with self.assertRaisesRegex(ValueError, 'divisible by group size'):
            replace(small, group_size=4)

    def test_fault_cases_and_symmetric_midpoint_report(self):
        report = run_lab()
        self.assertTrue(report['verification_passed'])
        self.assertTrue(report['symmetric_midpoint_z8_narrow_range_roundtrip_exact'])
        self.assertEqual(report['fault_linear_max_abs_errors'], {
            'legacy_read_as_direct': 0.25,
            'awq_first_weight_word_written_in_plain_order': 0.5625,
            'noncontiguous_g_idx_replaced_by_k_div_G': 2.078125,
        })
        self.assertEqual(report['profiles'][GPTQ_DIRECT]['modeled_payload_bytes'], 544)
        self.assertEqual(report['profiles'][AWQ_GEMM]['modeled_payload_bytes'], 416)

    def test_cli_report_is_deterministic_and_uses_supplied_output_directory(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            destination = Path(temporary) / 'report'
            argv = ['--output-dir', str(destination)]
            self.assertEqual(main(argv), 0)
            baseline = (destination / 'summary.json').read_bytes()
            self.assertEqual(main(argv), 0)
            self.assertEqual((destination / 'summary.json').read_bytes(), baseline)
            self.assertEqual(json.loads(baseline)['logical_shape_N_K'], [16, 32])


if __name__ == '__main__':
    unittest.main()
