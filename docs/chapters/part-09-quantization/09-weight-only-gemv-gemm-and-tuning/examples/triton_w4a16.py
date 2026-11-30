"""Measure one teaching W4A16 Linear on Linux with an NVIDIA CUDA GPU (SM80+)."""

import argparse
import json
import math
from pathlib import Path
import statistics


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--m', type=int, nargs='+', default=[1, 4, 16, 64, 256])
    parser.add_argument('--k', type=int, default=4096)
    parser.add_argument('--n', type=int, default=4096)
    parser.add_argument('--group-size', type=int, default=128)
    parser.add_argument('--tile-m', type=int, choices=(16, 32, 64), default=16)
    parser.add_argument('--tile-n', type=int, choices=(16, 32, 64, 128), default=32)
    parser.add_argument('--tile-k', type=int, choices=(32, 64, 128), default=32)
    parser.add_argument('--num-warps', type=int, choices=(4, 8), default=4)
    parser.add_argument('--num-stages', type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--samples', type=int, default=15)
    parser.add_argument('--iterations', type=int, default=10, help='forwards per event pair')
    parser.add_argument('--seed', type=int, default=2026)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true', help='skip timing')
    mode.add_argument('--profile', choices=('original', 'explicit', 'fused'),
                      help='time one path after checking all paths')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if min(*args.m, args.k, args.n, args.group_size, args.warmup, args.samples, args.iterations) <= 0:
        parser.error('shapes, group size, warmups, samples, and iterations must be positive')
    if not 0 <= args.seed < 1 << 63:
        parser.error('seed must be in [0, 2**63)')
    padded_m = max(args.m) + args.tile_m - 1
    padded_k = args.k + args.tile_k - 1
    padded_n = args.n + args.tile_n - 1
    if max(padded_m * padded_k, padded_k * padded_n + 256, padded_m * padded_n) >= 1 << 31:
        parser.error('tile addresses must fit in signed 32-bit element offsets')
    return args


def affine_pack(torch, weight, group_size):
    """Prepare UINT4 bytes and an unpacked FP16 oracle from the same logical codes."""
    k, n = weight.shape
    group_size = min(group_size, k)
    groups = (k + group_size - 1) // group_size
    # Include zero in the min/max range. K padding does not add other samples.
    padded = torch.nn.functional.pad(weight.float(), (0, 0, 0, groups * group_size - k))
    grouped = padded.reshape(groups, group_size, n)
    low = grouped.amin(dim=1).clamp_max(0)
    high = grouped.amax(dim=1).clamp_min(0)
    span = high - low
    scale = torch.where(span > 0, span / 15, 1.0).clamp_min(2.0 ** -14).half()
    # Quantize with the stored FP16 scale, so DQ agrees with its real representation.
    zero = (-low / scale.float()).round().clamp_(0, 15).to(torch.uint8)
    scale_f32 = scale.float()[:, None, :]
    zero_f32 = zero.float()[:, None, :]
    codes = (grouped.div(scale_f32).round() + zero_f32).clamp_(0, 15).to(torch.uint8)
    reference = ((codes.float() - zero_f32) * scale_f32).half().reshape(-1, n)[:k].contiguous()
    codes = codes.reshape(-1, n)[:k]
    if k % 2:
        codes = torch.nn.functional.pad(codes, (0, 0, 0, 1))
    packed = codes[::2] | (codes[1::2] << 4)
    return packed.contiguous(), scale.contiguous(), zero.contiguous(), reference


def _measure(torch, step, args):
    for _ in range(args.warmup):
        step()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(args.samples)]
    # Initialize events before collecting short intervals.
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
    milliseconds = [start.elapsed_time(stop) / args.iterations for start, stop in pairs]
    return {
        'median_ms': statistics.median(milliseconds),
        'p95_sample_mean_ms': sorted(milliseconds)[math.ceil(0.95 * len(milliseconds)) - 1],
        'sample_mean_ms': milliseconds,
    }


def _error(actual, expected):
    reference = expected.float()
    delta = actual.float() - reference
    rmse = delta.square().mean().sqrt().item()
    reference_rms = reference.square().mean().sqrt().item()
    return {
        'max_abs': delta.abs().max().item(),
        'rmse': rmse,
        'relative_l2': rmse / reference_rms if reference_rms else None,
    }


def _payload_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _run(torch, triton, dequantize_w4, fused_w4a16, args):
    device = torch.device('cuda', torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if torch.version.cuda is None or capability < (8, 0):
        raise SystemExit('The teaching Triton route requires NVIDIA CUDA SM80 or newer.')
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    rng = torch.Generator(device=device).manual_seed(args.seed)
    group_size = min(args.group_size, args.k)
    w = torch.randn((args.k, args.n), device=device, dtype=torch.float16, generator=rng) * 0.125
    x_all = torch.randn((max(args.m), args.k), device=device, dtype=torch.float16, generator=rng) * 0.25
    packed, scale, zero, dense_reference = affine_pack(torch, w, group_size)
    scratch = torch.empty_like(w)

    def decode():
        dequantize_w4[(triton.cdiv(args.k * args.n, 256),)](
            packed, scale, zero, scratch, args.k, args.n, group_size, 256,
        )

    decode()
    if not torch.equal(scratch, dense_reference):
        raise RuntimeError('Explicit DQ disagrees with the independently reconstructed FP16 weights.')
    del dense_reference

    rows = []
    for m in args.m:
        x = x_all[:m]
        out_original = torch.empty((m, args.n), device=device, dtype=torch.float16)
        out_explicit = torch.empty_like(out_original)
        out_fused = torch.empty_like(out_original)

        def original():
            torch.mm(x, w, out=out_original)

        def explicit():
            decode()
            torch.mm(x, scratch, out=out_explicit)

        def fused():
            grid = triton.cdiv(m, args.tile_m), triton.cdiv(args.n, args.tile_n)
            fused_w4a16[grid](
                x, packed, scale, zero, out_fused, m, args.k, args.n, group_size,
                args.tile_m, args.tile_n, args.tile_k, num_warps=args.num_warps,
                num_stages=args.num_stages,
            )

        original()
        explicit()
        fused()
        torch.testing.assert_close(out_fused, out_explicit, atol=0.002, rtol=0.002)
        row = {
            'm': m,
            'quantization_error_explicit_vs_original': _error(out_explicit, out_original),
            'implementation_error_fused_vs_explicit': _error(out_fused, out_explicit),
        }
        paths = {'original': original, 'explicit': explicit, 'fused': fused}
        if not args.check_only:
            selected = (args.profile,) if args.profile else tuple(paths)
            row['latency'] = {name: _measure(torch, paths[name], args) for name in selected}
        rows.append(row)

    return {
        'schema_version': 1,
        'environment': {
            'device': torch.cuda.get_device_name(device),
            'compute_capability': list(capability),
            'torch': torch.__version__,
            'cuda_build': torch.version.cuda,
            'triton': triton.__version__,
        },
        'configuration': {
            'k': args.k, 'n': args.n, 'group_size': group_size,
            'requested_group_size': args.group_size, 'seed': args.seed,
            'tile_m_n_k': [args.tile_m, args.tile_n, args.tile_k],
            'warps': args.num_warps, 'stages': args.num_stages,
            'activation_dtype': 'fp16', 'dequantized_weight_dtype': 'fp16',
            'fused_accumulator_dtype': 'fp32', 'output_dtype': 'fp16',
            'packed_shape': list(packed.shape), 'group_parameter_shape': list(scale.shape),
        },
        'weight_bytes': {
            'dense_original': _payload_bytes(w), 'packed_codes': _payload_bytes(packed),
            'fp16_scales': _payload_bytes(scale), 'u8_zero_points': _payload_bytes(zero),
            'dense_explicit_dq_scratch': _payload_bytes(scratch),
        },
        'timing': {
            'warmup': args.warmup, 'samples': args.samples, 'iterations_per_sample': args.iterations,
            'mode': 'check_only' if args.check_only else args.profile or 'all',
            'scope': 'CUDA event per-forward averages on repeated resident buffers. '
                     'Explicit includes DQ and matmul. Output/scratch allocation, packing, '
                     'and initial compilation are outside intervals.',
        },
        'correctness': {
            'explicit_dq_matches_fp16_oracle_exactly': True, 'fused_vs_explicit_atol': 0.002,
            'fused_vs_explicit_rtol': 0.002,
        },
        'rows': rows,
    }


def main(argv=None):
    args = _arguments(argv)
    try:
        import torch
        import triton
    except ImportError as error:
        raise SystemExit('Install a compatible CUDA PyTorch and Triton environment first.') from error
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise SystemExit('A visible NVIDIA CUDA GPU is required to create a measurement report.')
    from _triton_w4a16_kernels import dequantize_w4, fused_w4a16

    with torch.inference_mode():
        report = _run(torch, triton, dequantize_w4, fused_w4a16, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'W4A16 lab: {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
