"""Triton kernels for symmetric row-scale W8A8 with an FP16 output."""

import triton
import triton.language as tl


@triton.jit
def quantize_tokens(X, QX, SX, K: tl.constexpr, BK: tl.constexpr):
    """One program reduces and quantizes all valid columns in a token row."""
    m = tl.program_id(0)
    k = tl.arange(0, BK)
    x = tl.load(X + m * K + k, mask=k < K, other=0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.where(amax > 0, tl.div_rn(amax, 127.0), 1.0)
    value = tl.div_rn(x, scale)
    lower_f32 = tl.floor(value)
    lower = lower_f32.to(tl.int32)
    fraction = value - lower_f32
    next_integer = (fraction > 0.5) | ((fraction == 0.5) & ((lower & 1) != 0))
    code = tl.minimum(tl.maximum(lower + next_integer.to(tl.int32), -127), 127)
    tl.store(QX + m * K + k, code.to(tl.int8), mask=k < K)
    tl.store(SX + m, scale)


@triton.jit
def _scale_and_bias(acc, sx, sw, bias):
    # Scale the completed integer dot, then add bias in the output domain.
    return (acc.to(tl.float32) * (sx * sw) + bias.to(tl.float32)).to(tl.float16)


@triton.jit
def int8_gemm(QX, QW, SX, SW, Bias, Out,
              M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              FUSE_EPILOGUE: tl.constexpr):
    """Write INT32 dots, or apply row/column scales and bias before storing."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k_tile = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for tile in range(tl.cdiv(K, BK)):
        k = tile * BK + k_tile
        qx = tl.load(QX + m[:, None] * K + k[None, :],
                     mask=(m[:, None] < M) & (k[None, :] < K), other=0)
        # QW is stored [N, K], supplying a logical [BK, BN] operand.
        qw = tl.load(QW + n[None, :] * K + k[:, None],
                     mask=(n[None, :] < N) & (k[:, None] < K), other=0)
        acc = tl.dot(qx, qw, acc, out_dtype=tl.int32)
    output_offset = m[:, None] * N + n[None, :]
    valid = (m[:, None] < M) & (n[None, :] < N)
    if FUSE_EPILOGUE:
        sx = tl.load(SX + m, mask=m < M, other=0)[:, None]
        sw = tl.load(SW + n, mask=n < N, other=0)[None, :]
        b = tl.load(Bias + n, mask=n < N, other=0)[None, :]
        out = _scale_and_bias(acc, sx, sw, b)
        tl.store(Out + output_offset, out, mask=valid)
    else:
        tl.store(Out + output_offset, acc, mask=valid)


@triton.jit
def separate_epilogue(Dots, SX, SW, Bias, Y,
                      M: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = flat < M * N
    m = flat // N
    n = flat % N
    acc = tl.load(Dots + flat, mask=valid, other=0)
    sx = tl.load(SX + m, mask=valid, other=0)
    sw = tl.load(SW + n, mask=valid, other=0)
    b = tl.load(Bias + n, mask=valid, other=0)
    tl.store(Y + flat, _scale_and_bias(acc, sx, sw, b), mask=valid)
