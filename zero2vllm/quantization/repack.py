"""Rearrange packed INT4 words between two teaching layouts."""

from zero2vllm.quantization.checkpoint_abi import (
    AWQ_GEMM,
    AWQ_LOGICAL_TO_SLOT,
    AWQ_SLOTS,
    GPTQ_DIRECT,
    WORD_CODES,
    PackedInt4Linear,
    _groups,
    _pack_word,
    _unpack_slot,
)


def repack_int4_linear(checkpoint: PackedInt4Linear, *, layout: str) -> PackedInt4Linear:
    """Relocate code and zero-point slots without materializing dense weights.

    Both layouts store the numeric zero point directly. The output is another
    teaching layout with the same logical codes, scales, and group mapping.
    """
    layouts = (AWQ_GEMM, GPTQ_DIRECT)
    if checkpoint.layout not in layouts or layout not in layouts:
        raise ValueError('Repack requires AWQ GEMM or GPTQ direct on both sides')
    if checkpoint.layout == layout:
        return checkpoint

    n, k, group_size = checkpoint.n, checkpoint.k, checkpoint.group_size
    contiguous_groups = _groups(k, group_size, None)
    if layout == GPTQ_DIRECT:
        if k % WORD_CODES:
            raise ValueError('GPTQ direct needs complete 8-code input words')
        # Each output word gathers eight input channels for one output channel.
        qweight = [
            [
                _pack_word(
                    _unpack_slot(checkpoint.qweight[input_channel][out // WORD_CODES],
                                 AWQ_LOGICAL_TO_SLOT[out % WORD_CODES])
                    for input_channel in range(start, start + WORD_CODES)
                )
                for out in range(n)
            ]
            for start in range(0, k, WORD_CODES)
        ]
        zero_slots = AWQ_LOGICAL_TO_SLOT
        g_idx = contiguous_groups
    else:
        if checkpoint.g_idx != contiguous_groups:
            raise ValueError('AWQ GEMM requires contiguous groups')
        # Each output word gathers eight output channels in AWQ slot order.
        qweight = [
            [
                _pack_word(
                    _unpack_slot(checkpoint.qweight[input_channel // WORD_CODES][start + offset],
                                 input_channel % WORD_CODES)
                    for offset in AWQ_SLOTS
                )
                for start in range(0, n, WORD_CODES)
            ]
            for input_channel in range(k)
        ]
        zero_slots = AWQ_SLOTS
        g_idx = None

    qzeros = [
        [_pack_word(_unpack_slot(word, slot) for slot in zero_slots) for word in group]
        for group in checkpoint.qzeros
    ]
    return PackedInt4Linear(layout, n, k, group_size, qweight, qzeros, checkpoint.scales, g_idx)
