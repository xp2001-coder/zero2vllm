"""Compare a single-GPU AWQ Linear with its own on-disk dequantized reference."""

import argparse
from contextlib import nullcontext
from functools import partial
import json
import os
from pathlib import Path


LAYER = "model.layers.0.mlp.down_proj"
AWQ_SLOT = (0, 4, 1, 5, 2, 6, 3, 7)
PROMPT = "Write one sentence about quantized inference."


def tensor_meta(tensor):
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
    }


def class_name(obj):
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def disk_reference(model_dir, prefix):
    """Read three K rows only and expand their AWQ v1 words without vLLM."""
    import torch
    from safetensors import safe_open

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    quant = config["quantization_config"]
    if (
        quant["quant_method"] != "awq"
        or quant["bits"] != 4
        or quant["version"].lower() != "gemm"
        or not quant["zero_point"]
        or not isinstance(quant["group_size"], int)
        or quant["group_size"] <= 0
    ):
        raise ValueError("Expected groupwise 4-bit AutoAWQ GEMM with direct zero-points")
    index_path = model_dir / "model.safetensors.index.json"
    weight_map = (
        json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        if index_path.is_file()
        else {}
    )
    meta = {}

    def read_rows(role, indices):
        name = f"{prefix}.{role}"
        filename = weight_map[name] if weight_map else "model.safetensors"
        with safe_open(model_dir / filename, framework="pt", device="cpu") as shard:
            view = shard.get_slice(name)
            shape = view.get_shape()
            rows = [] if indices is None else [view[i, :] for i in indices]
            meta[role] = {"name": name, "shard": filename, "shape": shape, "dtype": view.get_dtype()}
            return shape, rows

    group_size = quant["group_size"]
    (k, n_packed), _ = read_rows("qweight", None)
    if k < 2 * group_size or k % group_size:
        raise ValueError("Expected at least two full K groups")
    input_indices = (0, group_size, k - 1)
    groups = tuple(i // group_size for i in input_indices)
    _, packed = read_rows("qweight", input_indices)
    zero_shape, zeros = read_rows("qzeros", groups)
    scale_shape, scales = read_rows("scales", groups)
    n = 8 * n_packed
    if zero_shape != [k // group_size, n_packed] or scale_shape != [k // group_size, n]:
        raise ValueError(f"Unexpected zero-point/scale shapes: {zero_shape}, {scale_shape}")
    for role, allowed in (("qweight", ("I32",)), ("qzeros", ("I32",)), ("scales", ("F16", "BF16"))):
        dtype = meta[role]["dtype"]
        if dtype not in allowed:
            raise ValueError(f"Expected {role} dtype in {allowed}, got {dtype}")
    if f"{prefix}.bias" in weight_map:
        raise ValueError("This probe expects an unbiased Linear")

    shifts = 4 * torch.tensor(AWQ_SLOT, dtype=torch.int32)

    def unpack(word_row):
        return ((word_row[:, None] >> shifts) & 0xF).reshape(n).float()

    loaded_scales = [s.to(torch.float16).float() for s in scales]
    if not all(torch.isfinite(s).all().item() and (s > 0).all().item() for s in loaded_scales):
        raise ValueError("Expected finite, strictly positive scales after the FP16 cast")
    contributions = [(unpack(q) - unpack(z)) * s
                     for q, z, s in zip(packed, zeros, loaded_scales, strict=True)]
    coefficients = (1.0, -0.5, 0.25)
    y = sum(value * row for value, row in zip(coefficients, contributions, strict=True))
    info = {"quantization_config": quant, "tensors": meta, "k": k, "n": n, "reference_scale_dtype": "torch.float16",
            "input_indices": input_indices, "input_coefficients": coefficients}
    return info, y


def probe_layer(model, *, prefix, disk, expected_values, nvtx):
    import torch

    layer = model.get_submodule(prefix)
    if getattr(layer, "bias", None) is not None:
        raise ValueError("This probe expects an unbiased Linear")
    method = layer.quant_method
    kernel = getattr(method, "kernel", None)
    tensors = {
        role: tensor_meta(getattr(layer, role))
        for role in ("qweight", "qzeros", "scales", "g_idx")
        if isinstance(getattr(layer, role, None), torch.Tensor)
    }
    # The probe requests FP16 at engine construction and TP=1.
    device = layer.qweight.device
    if device.type != "cuda":
        raise ValueError(f"Expected GPU-resident layer, got {device}")
    expected = torch.tensor(expected_values, dtype=torch.float32)
    checks = {}
    with torch.inference_mode():
        for m in (1, 17):
            x = torch.zeros((m, disk["k"]), device=device, dtype=torch.float16)
            for i, coeff in zip(disk["input_indices"], disk["input_coefficients"], strict=True):
                x[:, i] = coeff
            torch.cuda.synchronize(device)
            label = f"lesson0913:{prefix}:M{m}"
            print(f"Start {label} pid={os.getpid()}", flush=True)
            with torch.cuda.nvtx.range(label) if nvtx else nullcontext():
                result = layer(x)
                torch.cuda.synchronize(device)
            print(f"End {label} pid={os.getpid()}", flush=True)
            y = result[0] if isinstance(result, tuple) else result
            if tuple(y.shape) != (m, disk["n"]):
                raise ValueError(f"Unexpected output shape {tuple(y.shape)}")
            got = y.float().cpu()
            checks[str(m)] = {
                "passed": torch.allclose(got, expected.expand_as(got), rtol=6e-3, atol=2e-5),
                "max_abs_error": (got - expected).abs().max().item(),
                "output_first8": got[0, :8].tolist(),
                "atol": 2e-5,
                "rtol": 6e-3,
            }
    return {
        "pid": os.getpid(),
        "method": class_name(method),
        "kernel_object": None if kernel is None else class_name(kernel),
        "post_load_tensors": tensors,
        "layer_checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--layer", default=LAYER)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disk-only", action="store_true")
    parser.add_argument("--linear-backend", choices=("auto", "marlin"))
    parser.add_argument("--nvtx", action="store_true", help="NVIDIA-only NVTX ranges")
    args = parser.parse_args()

    disk, expected = disk_reference(args.model_dir.resolve(), args.layer)
    report = {"layer": args.layer, "disk": disk, "disk_output_first8": expected[:8].tolist()}
    success = True
    if not args.disk_only:
        import torch
        import vllm
        from vllm import LLM, SamplingParams
        from vllm.platforms import current_platform

        kwargs = {}
        if args.linear_backend is not None:
            kwargs["linear_backend"] = args.linear_backend
        llm = LLM(model=str(args.model_dir.resolve()), dtype="float16", tensor_parallel_size=1,
                  model_impl="vllm", load_format="safetensors", enforce_eager=True,
                  max_model_len=512, gpu_memory_utilization=0.8,
                  enable_prefix_caching=False, **kwargs)
        workers = llm.apply_model(
            partial(probe_layer, prefix=args.layer, disk=disk, expected_values=expected.tolist(), nvtx=args.nvtx)
        )
        if len(workers) != 1:
            raise RuntimeError(f"Expected exactly one model worker, got {len(workers)}")
        info = workers[0]
        success = all(check["passed"] for check in info["layer_checks"].values())
        report.update(vllm=vllm.__version__, torch=torch.__version__,
                      platform=class_name(current_platform),
                      resolved_quantization=llm.model_config.quantization,
                      requested_linear_backend=args.linear_backend, worker=info)
        if success:
            params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
            completion = llm.generate([PROMPT], params, use_tqdm=False)[0]
            report["offline"] = {"prompt_token_ids": completion.prompt_token_ids,
                                 "output_token_ids": list(completion.outputs[0].token_ids)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
