from dataclasses import replace
import unittest

from zero2vllm.quantization.checkpoint_abi import (
    AWQ_GEMM,
    GPTQ_DIRECT,
    GPTQ_V1_MINUS_ONE,
    LogicalInt4Linear,
    dequantize_int4_linear,
    int4_linear,
    pack_int4_linear,
    unpack_int4_linear,
)
from zero2vllm.quantization.repack import repack_int4_linear


N, K, GROUP_SIZE = 16, 24, 8


class RepackTests(unittest.TestCase):
    def setUp(self):
        groups = K // GROUP_SIZE
        self.logical = LogicalInt4Linear(
            [[(3 * out + inc) % 16 for inc in range(K)] for out in range(N)],
            [[(1 + group + out % 4) / 16 for out in range(N)] for group in range(groups)],
            [[(2 * out + group + 1) % 16 for out in range(N)] for group in range(groups)],
            GROUP_SIZE,
        )
        self.awq = pack_int4_linear(self.logical, layout=AWQ_GEMM)
        self.gptq = pack_int4_linear(self.logical, layout=GPTQ_DIRECT)

    def test_repack_matches_hand_computed_words_and_little_endian_bytes(self):
        result = repack_int4_linear(self.awq, layout=GPTQ_DIRECT)
        self.assertEqual(self.awq.qweight[0][0], 0x5F932C60)
        self.assertEqual(result.qweight[0][0], 0x76543210)
        self.assertEqual(self.awq.qzeros[0][0] & 0xffffffff, 0xFB73D951)
        self.assertEqual(result.qzeros[0][0] & 0xffffffff, 0xFDB97531)
        self.assertEqual(self.awq.qweight[10][1], 0x71B54E82)
        self.assertEqual(result.qweight[1][10] & 0xffffffff, 0xDCBA9876)
        self.assertEqual(result.qweight[1][10].to_bytes(4, 'little', signed=True).hex(), '7698badc')

    def test_both_directions_match_independent_packer_and_restore_exactly(self):
        for source, target in ((self.awq, self.gptq), (self.gptq, self.awq)):
            with self.subTest(layout=source.layout):
                result = repack_int4_linear(source, layout=target.layout)
                self.assertEqual(result, target)
                self.assertEqual(result.scales, source.scales)
                self.assertEqual(unpack_int4_linear(result), self.logical)
                self.assertEqual(repack_int4_linear(result, layout=source.layout), source)

    def test_basis_inputs_match_dense_oracle_after_repack(self):
        basis = [[float(inc == pos) for inc in range(K)] for pos in range(K)]
        dense_reference = [
            [
                (1 + inc // GROUP_SIZE + out % 4) / 16
                * ((3 * out + inc) % 16 - (2 * out + inc // GROUP_SIZE + 1) % 16)
                for out in range(N)
            ]
            for inc in range(K)
        ]
        for source, layout in ((self.awq, GPTQ_DIRECT), (self.gptq, AWQ_GEMM)):
            with self.subTest(layout=layout):
                restored = unpack_int4_linear(repack_int4_linear(source, layout=layout))
                result = int4_linear(basis, restored)
                self.assertEqual(result, dense_reference)
                self.assertEqual(result[10][10], 0.5)

    def test_skipping_zero_repack_keeps_shape_and_changes_weight(self):
        repacked = repack_int4_linear(self.awq, layout=GPTQ_DIRECT)
        wrong = replace(repacked, qzeros=self.awq.qzeros)
        self.assertEqual(dequantize_int4_linear(unpack_int4_linear(repacked))[1][0], 0.0)
        self.assertEqual(dequantize_int4_linear(unpack_int4_linear(wrong))[1][0], -0.25)

    def test_awq_target_rejects_noncontiguous_group_map(self):
        dynamic = replace(self.gptq, g_idx=tuple(inc % (K // GROUP_SIZE) for inc in range(K)))
        with self.assertRaisesRegex(ValueError, 'requires contiguous groups'):
            repack_int4_linear(dynamic, layout=AWQ_GEMM)

    def test_gptq_target_rejects_partial_input_word(self):
        layer = LogicalInt4Linear(((1,) * 6,) * 8, ((0.5,) * 8,) * 2,
                                  ((2,) * 8,) * 2, group_size=3)
        awq = pack_int4_linear(layer, layout=AWQ_GEMM)
        with self.assertRaisesRegex(ValueError, 'complete 8-code input words'):
            repack_int4_linear(awq, layout=GPTQ_DIRECT)

    def test_legacy_zero_convention_is_rejected_on_either_side(self):
        midpoint = replace(self.logical, zero_points=((8,) * N,) * (K // GROUP_SIZE))
        legacy = pack_int4_linear(midpoint, layout=GPTQ_V1_MINUS_ONE)
        with self.assertRaisesRegex(ValueError, 'GPTQ direct on both sides'):
            repack_int4_linear(legacy, layout=AWQ_GEMM)
        with self.assertRaisesRegex(ValueError, 'GPTQ direct on both sides'):
            repack_int4_linear(self.awq, layout=GPTQ_V1_MINUS_ONE)

    def test_same_layout_can_reuse_the_checkpoint(self):
        for checkpoint in (self.awq, self.gptq):
            self.assertIs(repack_int4_linear(checkpoint, layout=checkpoint.layout), checkpoint)


if __name__ == '__main__':
    unittest.main()
