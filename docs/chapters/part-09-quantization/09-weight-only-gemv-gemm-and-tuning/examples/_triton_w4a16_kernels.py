"""CUDA Triton kernels for the teaching K-packed UINT4 layout."""

import triton
import triton.language as tl


@triton.jit
def _dequantize_tile(Packed, Scale, Zero, k, n, mask, N: tl.constexpr, G: tl.constexpr):
    # Two adjacent input channels share a byte at [k // 2, n].
    packed = tl.load(Packed + (k // 2) * N + n, mask=mask, other=0).to(tl.int32)
    code = (packed >> (4 * (k % 2))) & 15
    param_offset = (k // G) * N + n
    zero = tl.load(Zero + param_offset, mask=mask, other=0).to(tl.int32)
    scale = tl.load(Scale + param_offset, mask=mask, other=0).to(tl.float32)
    return ((code - zero).to(tl.float32) * scale).to(tl.float16)


@triton.jit
def dequantize_w4(Packed, Scale, Zero, Dense,
                  K: tl.constexpr, N: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr):
    """Explicit baseline: write the entire reconstructed FP16 matrix."""
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = flat < K * N
    values = _dequantize_tile(Packed, Scale, Zero, flat // N, flat % N, valid, N, G)
    tl.store(Dense + flat, values, mask=valid)


@triton.jit
def fused_w4a16(X, Packed, Scale, Zero, Y,
                M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, G: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Unpack and dequantize only the K-by-N tile needed by this dot."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k_in_tile = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block_k in range(tl.cdiv(K, BK)):
        k = block_k * BK + k_in_tile
        x = tl.load(X + m[:, None] * K + k[None, :],
                    mask=(m[:, None] < M) & (k[None, :] < K), other=0)
        w = _dequantize_tile(
            Packed, Scale, Zero, k[:, None], n[None, :],
            (k[:, None] < K) & (n[None, :] < N), N, G,
        )
        acc = tl.dot(x, w, acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.float16),
             mask=(m[:, None] < M) & (n[None, :] < N))
