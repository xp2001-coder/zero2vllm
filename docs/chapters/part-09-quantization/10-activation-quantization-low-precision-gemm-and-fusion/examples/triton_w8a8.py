"""Measure dynamic INT8 activations and W8A8 epilogues on NVIDIA CUDA (SM80+)."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


TILE = (16, 32, 64)


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--m', type=int, nargs='+', default=[1, 16, 128])
    parser.add_argument('--k', type=int, default=4096)
    parser.add_argument('--n', type=int, default=4096)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--samples', type=int, default=9)
    parser.add_argument('--iterations', type=int, default=10, help='forwards per event pair')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--check-only', action='store_true', help='run correctness checks without timing')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if min(*args.m, args.k, args.n, args.warmup, args.samples, args.iterations) <= 0:
        parser.error('shapes and iteration counts must be positive')
    if args.k > 8192 or args.n > 8192 or max(args.m) > 1024:
        parser.error('teaching limits are K,N <= 8192 and M <= 1024')
    if args.k * args.n > 1 << 25:
        parser.error('the single-layer fixture is limited to 2**25 weights')
    if not 0 <= args.seed < 1 << 63:
        parser.error('seed must be in [0, 2**63)')
    return args


def symmetric_row_quantize(torch, rows):
    """Independent CPU reference: FP32 scales/division, ties to even, narrow INT8."""
    values = rows.double()
    amax = values.abs().amax(dim=1)
    scales = torch.where(amax > 0, amax / 127.0, 1.0).float()
    ratios = (values / scales.double()[:, None]).float()
    codes = ratios.round().clamp(-127, 127).to(torch.int8)
    return codes.contiguous(), scales.contiguous()


def _measure(torch, step, args):
    for _ in range(args.warmup):
        step()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(args.samples)]
    for start, stop in pairs:
        start.record()
        stop.record()
    pairs[-1][1].synchronize()
    for start, stop in pairs:
        start.record()
        for _ in range(args.iterations):
            step()
        stop.record()
    pairs[-1][1].synchronize()
    times = [start.elapsed_time(stop) / args.iterations for start, stop in pairs]
    return {
        'median_ms': median(times),
        'p95_sample_mean_ms': sorted(times)[math.ceil(0.95 * len(times)) - 1],
        'sample_mean_ms': times,
    }


def _error(actual, expected):
    reference = expected.float()
    delta = actual.float() - reference
    rmse = delta.square().mean().sqrt().item()
    reference_rms = reference.square().mean().sqrt().item()
    return {
        'max_abs': delta.abs().max().item(), 'rmse': rmse,
        'relative_l2': rmse / reference_rms if reference_rms else None,
    }


def _probe_indices(size):
    return sorted({0, min(1, size - 1), size // 2, size - 1})


def _check_dots(torch, qx, qw, sx, sw, bias, dots, output):
    """Verify a few rows/columns independently, including the final tiles."""
    rows = _probe_indices(qx.shape[0])
    cols = _probe_indices(qw.shape[0])
    expected_dots = qx[rows].to(torch.int64) @ qw[cols].to(torch.int64).t()
    sampled_dots = dots[rows][:, cols].cpu()
    torch.testing.assert_close(sampled_dots.to(torch.int64), expected_dots, rtol=0, atol=0)
    expected = (expected_dots.float() * (sx[rows, None] * sw[None, cols]) + bias[cols].float()).half()
    torch.testing.assert_close(output[rows][:, cols].cpu(), expected, rtol=0, atol=0)
    return {'rows': rows, 'columns': cols}


def _fixture(torch, args):
    rng = torch.Generator().manual_seed(args.seed)
    x = (torch.randn((max(args.m), args.k), generator=rng, dtype=torch.float32) * 0.25).half()
    w_nk = (torch.randn((args.n, args.k), generator=rng, dtype=torch.float32) * 0.125).half()
    bias = (torch.randn(args.n, generator=rng, dtype=torch.float32) * 0.01).half()
    if len(x) >= 2:
        x[1].zero_()
    if len(x) >= 3 and args.k >= 5:
        x[2].zero_()
        x[2, :5] = torch.tensor([127, 0.5, 1.5, -0.5, -1.5], dtype=torch.float16)
    if args.n >= 2:
        w_nk[-1].zero_()
    return x, w_nk, bias


def _run(torch, triton, kernels, args):
    device = torch.device('cuda', torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if capability < (8, 0):
        raise SystemExit('The teaching Triton route requires NVIDIA CUDA SM80 or newer.')
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    x_host, w_host, bias_host = _fixture(torch, args)
    # W is quantized once. QW is row-major [N,K], with one scale per output.
    qw_host, sw_host = symmetric_row_quantize(torch, w_host)
    qx_host, sx_host = symmetric_row_quantize(torch, x_host)
    x_all = x_host.to(device)
    w = w_host.t().contiguous().to(device)
    qw, sw, bias = (tensor.to(device) for tensor in (qw_host, sw_host, bias_host))
    k, n = args.k, args.n
    bm, bn, bk = TILE
    rows = []
    for m in args.m:
        x = x_all[:m]
        qx = torch.empty((m, k), dtype=torch.int8, device=device)
        sx = torch.empty(m, dtype=torch.float32, device=device)
        dots = torch.empty((m, n), dtype=torch.int32, device=device)
        out_original = torch.empty((m, n), dtype=torch.float16, device=device)
        out_separate = torch.empty_like(out_original)
        out_fused = torch.empty_like(out_original)

        def original():
            torch.addmm(bias, x, w, out=out_original)

        def quantize():
            kernels.quantize_tokens[(m,)](x, qx, sx, k, triton.next_power_of_2(k))

        def dot(output, fused):
            grid = triton.cdiv(m, bm), triton.cdiv(n, bn)
            kernels.int8_gemm[grid](
                qx, qw, sx, sw, bias, output, m, n, k, bm, bn, bk, fused,
                num_warps=4, num_stages=2, enable_fp_fusion=False,
            )

        def epilogue():
            kernels.separate_epilogue[(triton.cdiv(m * n, 256),)](
                dots, sx, sw, bias, out_separate, m, n, 256, enable_fp_fusion=False,
            )

        def split_path():
            quantize()
            dot(dots, False)
            epilogue()

        def fused_path():
            quantize()
            dot(out_fused, True)

        original()
        split_path()
        torch.testing.assert_close(qx.cpu(), qx_host[:m], rtol=0, atol=0)
        torch.testing.assert_close(sx.cpu(), sx_host[:m], rtol=0, atol=0)
        checked = _check_dots(torch, qx_host[:m], qw_host, sx_host[:m], sw_host, bias_host,
                              dots, out_separate)
        fused_path()
        torch.testing.assert_close(out_fused, out_separate, rtol=0, atol=0)
        intermediate_bytes = dots.numel() * dots.element_size()
        row = {
            'm': m, 'checked_dot_coordinates': checked,
            'quantization_error_split_vs_original': _error(out_separate, out_original),
            'implementation_error_fused_vs_split': _error(out_fused, out_separate),
            'split_int32_intermediate_bytes': intermediate_bytes,
            'split_int32_nominal_write_read_bytes': 2 * intermediate_bytes,
        }
        if not args.check_only:
            # Isolated stage timings reuse valid buffers produced by the preceding checks.
            paths = {
                'original_fp16_total': original, 'split_int8_total': split_path, 'fused_epilogue_total': fused_path,
                'token_quantize': quantize, 'int8_dot_to_int32': lambda: dot(dots, False),
                'separate_epilogue': epilogue, 'int8_dot_with_fused_epilogue': lambda: dot(out_fused, True),
            }
            row['latency'] = {name: _measure(torch, step, args) for name, step in paths.items()}
        rows.append(row)
    return {
        'schema_version': 1,
        'environment': {
            'device': torch.cuda.get_device_name(device), 'compute_capability': list(capability),
            'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'triton': triton.__version__,
        },
        'configuration': {
            'k': k, 'n': n, 'seed': args.seed, 'tile_m_n_k': list(TILE),
            'x_shape': '[M,K]', 'qw_shape': '[N,K]',
            'quantization': 'symmetric [-127,127]; activations per row, weights per output channel',
            'scales': 'FP32', 'dot': 'INT8 x INT8 => INT32', 'scaled_epilogue': 'FP32', 'output_dtype': 'FP16',
            'abs_int32_dot_upper_bound': k * 127 ** 2,
        },
        'timing': {
            'mode': 'check_only' if args.check_only else 'cuda_event',
            'warmup': args.warmup, 'samples': args.samples, 'iterations_per_sample': args.iterations,
            'scope': 'Repeated resident buffers. Totals include live activation quantization for INT8. '
                     'Weight quantization, allocations and initial JIT are outside timing. '
                     'Isolated stage timings are measured separately from totals.',
        },
        'correctness': {
            'token_quantization_exact': True,
            'sampled_int32_dots_exact': True,
            'sampled_split_epilogue_exact': True,
            'whole_fused_vs_split_exact': True,
        },
        'rows': rows,
    }


def main(argv=None):
    args = _arguments(argv)
    try:
        import torch
        import triton
    except ImportError as exc:
        raise SystemExit('Install compatible NVIDIA CUDA PyTorch and Triton first.') from exc
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise SystemExit('A visible NVIDIA CUDA GPU is required to create the report.')
    import _triton_w8a8_kernels as kernels

    with torch.inference_mode():
        report = _run(torch, triton, kernels, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n',
                           encoding='utf-8', newline='\n')
    print(f'W8A8 lab: {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
