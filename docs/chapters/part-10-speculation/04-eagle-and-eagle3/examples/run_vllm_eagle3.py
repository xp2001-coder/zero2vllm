"""Check the lesson's EAGLE-3 pair and compare one single-card run to Greedy."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import struct
from time import perf_counter


TARGET_ID = "Qwen/Qwen3-8B"
MAX_MODEL_LEN = 2048
PROMPTS = {
    "explain": "用一段中文解释推测解码如何减少大模型逐 token 推理的轮数。",
    "code": "Write a Python function that merges two sorted lists. Explain the invariant.",
}


def check_weights(path, vocab, draft_vocab, hidden):
    with path.open("rb") as file:
        length = int.from_bytes(file.read(8), "little")
        if not 0 < length <= 1_000_000:
            raise ValueError("unexpected EAGLE-3 safetensors header length")
        header = json.loads(file.read(length))
        expected_shapes = {
            "fc.weight": [hidden, 3 * hidden],
            "lm_head.weight": [draft_vocab, hidden],
            "d2t": [draft_vocab],
        }
        for name, shape in expected_shapes.items():
            if header.get(name, {}).get("shape") != shape:
                raise ValueError(f"unexpected shape for {name}; expected {shape}")
        mapping = header["d2t"]
        start, end = mapping["data_offsets"]
        if mapping["dtype"] != "I64" or start < 0 or end - start != 8 * draft_vocab:
            raise ValueError("invalid d2t offset tensor")
        file.seek(8 + length + start)
        offsets = file.read(end - start)
        if len(offsets) != end - start:
            raise ValueError("incomplete d2t tensor")
    targets = [index + offset for index, (offset,) in enumerate(struct.iter_unpack("<q", offsets))]
    if min(targets) < 0 or max(targets) >= vocab or len(set(targets)) != draft_vocab:
        raise ValueError("d2t must map each draft ID to a distinct in-range target ID")
    return {
        "tensor_shapes": expected_shapes,
        "mapped_target_id_range": [min(targets), max(targets)],
        "d2t_sha256": hashlib.sha256(offsets).hexdigest(),
    }


def preflight(target, draft):
    target_file = (target / "config.json").read_bytes()
    draft_file = (draft / "config.json").read_bytes()
    target_config, draft_config = json.loads(target_file), json.loads(draft_file)
    speculator = draft_config["speculators_config"]
    if speculator["algorithm"] != "eagle3" or speculator["verifier"]["name_or_path"] != TARGET_ID:
        raise ValueError(f"expected the EAGLE-3 checkpoint trained for {TARGET_ID}")
    if speculator["verifier"]["architectures"] != target_config["architectures"]:
        raise ValueError("target architecture differs from the draft verifier configuration")
    layer = draft_config["transformer_layer_config"]
    target_hidden = draft_config.get("target_hidden_size")
    if target_hidden is None:
        target_hidden = layer["hidden_size"]
    if target_hidden != target_config["hidden_size"] or target_hidden != layer["hidden_size"]:
        raise ValueError("unexpected hidden size for this lesson's pair")
    vocab = target_config["vocab_size"]
    draft_vocab = draft_config["draft_vocab_size"]
    if vocab != layer["vocab_size"] or not 0 < draft_vocab < vocab:
        raise ValueError("incompatible target or reduced draft vocabulary")
    weight_file = draft / "model.safetensors"
    return {
        "verifier": TARGET_ID,
        "target_architecture": target_config["architectures"],
        "draft_layer_model_type": layer["model_type"],
        "target_hidden_size": target_hidden,
        "draft_hidden_layers": layer["num_hidden_layers"],
        "target_vocab_size": vocab,
        "draft_vocab_size": draft_vocab,
        "target_config_sha256": hashlib.sha256(target_file).hexdigest(),
        "draft_config_sha256": hashlib.sha256(draft_file).hexdigest(),
        "draft_weights": check_weights(weight_file, vocab, draft_vocab, target_hidden)
        if weight_file.is_file() else None,
    }


def benchmark(args):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if vllm.__version__.split("+", 1)[0] != "0.34.0":
        raise ValueError(f"expected upstream vLLM 0.34.0, found {vllm.__version__}")
    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
        raise ValueError("expose exactly one A100 for the upstream comparison")
    speculative = {
        "method": "eagle3",
        "model": str(args.draft),
        "num_speculative_tokens": args.k,
        "draft_tensor_parallel_size": 1,
    } if args.k else None
    model = LLM(
        model=str(args.target), tensor_parallel_size=1, dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN, enable_prefix_caching=False, enforce_eager=True,
        gpu_memory_utilization=0.85, trust_remote_code=False, max_num_seqs=1,
        speculative_config=speculative, per_request_spec_decode_metrics="detailed" if args.k else "none",
    )
    tokenizer = model.get_tokenizer()
    params = SamplingParams(temperature=0, max_tokens=args.output_tokens, seed=1004)
    requests = {}
    for name, prompt in PROMPTS.items():
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
        batch = [{"prompt_token_ids": prompt_ids}]
        if len(prompt_ids) + args.output_tokens + args.k > MAX_MODEL_LEN:
            raise ValueError(f"{name}: prompt plus reserved output exceeds model length")
        model.generate(batch, params, use_tqdm=False)
        runs = []
        for _ in range(args.repeats):
            started = perf_counter()
            result = model.generate(batch, params, use_tqdm=False)[0].outputs[0]
            elapsed = perf_counter() - started
            stats = result.spec_decode_metrics
            runs.append({
                "token_ids": list(result.token_ids),
                "finish_reason": result.finish_reason,
                "stop_reason": result.stop_reason,
                "offline_seconds": elapsed,
                "speculative_decoding": None if stats is None else stats.to_dict(),
            })
        requests[name] = {"prompt_token_ids": prompt_ids, "runs": runs}
    return {
        "device": torch.cuda.get_device_name(0), "vllm": vllm.__version__, "torch": torch.__version__,
        "k": args.k, "output_tokens": args.output_tokens, "repeats": args.repeats, "requests": requests,
    }


def compare(base, candidate):
    if base["measurement"]["k"] != 0:
        raise ValueError("expected a K=0 baseline report")
    if base["preflight"] != candidate["preflight"]:
        raise ValueError("baseline and candidate preflight reports differ")
    first, second = base["measurement"], candidate["measurement"]
    for setting in ("device", "vllm", "torch", "output_tokens", "repeats"):
        if first[setting] != second[setting]:
            raise ValueError(f"baseline and candidate differ in {setting}")
    summary = {}
    for name in PROMPTS:
        baseline, run = first["requests"][name], second["requests"][name]
        reference = baseline["runs"][0]
        same = baseline["prompt_token_ids"] == run["prompt_token_ids"] and all(
            trial[key] == reference[key]
            for trial in baseline["runs"] + run["runs"]
            for key in ("token_ids", "finish_reason", "stop_reason")
        )
        observed = all(
            (trial["speculative_decoding"] or {}).get("num_spec_steps", 0) > 0 for trial in run["runs"]
        )
        speedup = None
        if same and observed:
            speedup = (
                median(item["offline_seconds"] for item in baseline["runs"])
                / median(item["offline_seconds"] for item in run["runs"])
            )
        summary[name] = {"same_tokens_and_stop": same, "draft_observed": observed, "offline_speedup": speedup}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--k", type=int, choices=(0, 1, 3, 5), default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-tokens", type=int, default=96)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.output_tokens) < 1:
        parser.error("--repeats and --output-tokens must be positive")
    if not args.preflight_only and bool(args.k) != bool(args.baseline):
        parser.error("give --baseline exactly when running with K > 0")
    args.target, args.draft = args.target.resolve(), args.draft.resolve()
    report = {"preflight": preflight(args.target, args.draft)}
    if not args.preflight_only:
        if report["preflight"]["draft_weights"] is None:
            parser.error("download model.safetensors before benchmarking")
        report["measurement"] = benchmark(args)
    if args.baseline is not None and not args.preflight_only:
        report["comparisons"] = compare(json.loads(args.baseline.read_text(encoding="utf-8")), report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(args.output)
    if not all(row["same_tokens_and_stop"] and row["draft_observed"]
               for row in report.get("comparisons", {}).values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
