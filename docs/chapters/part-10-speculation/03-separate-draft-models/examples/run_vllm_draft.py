"""Check local tokenizer compatibility and measure one single-card draft setup."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter


PROMPTS = {
    "repeated": "Continue this cyclic token sequence in the same style.\n"
    + "A B C D " * 12 + "A B",
    "open": "Write the next sentence of a new story. The elevator stopped between "
    "floors, and an unfamiliar voice asked to see the sky.",
}
TOKENIZER_CASES = {**PROMPTS, "zh": "写一行关于推测解码的说明。", "code": "\n  x += 123\n"}
METRIC_NAMES = {
    "vllm:spec_decode_num_drafts": "draft_steps",
    "vllm:spec_decode_num_draft_tokens": "proposed_tokens",
    "vllm:spec_decode_num_accepted_tokens": "accepted_tokens",
    "vllm:spec_decode_num_accepted_tokens_per_pos": "accepted_per_position",
}


def check_tokenizers(target_path, draft_path):
    from transformers import AutoTokenizer

    def load(path):
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        return (
            AutoTokenizer.from_pretrained(
                path, use_fast=True, local_files_only=True, trust_remote_code=False
            ),
            config["vocab_size"],
        )

    target, target_size = load(target_path)
    draft, draft_size = load(draft_path)
    vocab = target.get_vocab()
    if vocab != draft.get_vocab():
        raise ValueError("target and draft token-to-ID maps differ")
    if target_size != draft_size or min(vocab.values()) < 0 or max(vocab.values()) >= target_size:
        raise ValueError("token IDs and model config vocab_size are incompatible")
    special_ids = {
        name: getattr(target, name) for name in (
            "bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id",
            "all_special_ids",
        )
    }
    if any(getattr(draft, name) != value for name, value in special_ids.items()):
        raise ValueError("target and draft special token IDs differ")

    cases = {key: target.encode(text, add_special_tokens=False) for key, text in TOKENIZER_CASES.items()}
    for key, token_ids in cases.items():
        if token_ids != draft.encode(TOKENIZER_CASES[key], add_special_tokens=False):
            raise ValueError(f"plain text encoding differs for {key}")
    mapping_bytes = json.dumps(vocab, sort_keys=True, ensure_ascii=True).encode("ascii")
    return {
        "target_path": str(target_path), "draft_path": str(draft_path),
        "target_tokenizer": type(target).__name__, "draft_tokenizer": type(draft).__name__,
        "mapping_entries": len(vocab), "tokenizer_map_sha256": hashlib.sha256(mapping_bytes).hexdigest(),
        "model_config_vocab_size": target_size, "special_token_ids": special_ids,
        "plain_text_probe_ids": cases,
    }


def snapshot_counters(engine):
    get_metrics = getattr(engine, "get_metrics", None)
    if get_metrics is None:
        return {}
    try:
        metrics = get_metrics()
    except NotImplementedError:
        return {}
    totals = {}
    for metric in metrics:
        name = METRIC_NAMES.get(metric.name)
        if name == "accepted_per_position" and hasattr(metric, "values"):
            values = [int(value) for value in metric.values]
            if name in totals:
                values = [a + b for a, b in zip(totals[name], values, strict=True)]
            totals[name] = values
        elif name is not None and hasattr(metric, "value"):
            totals[name] = totals.get(name, 0) + int(metric.value)
    return totals


def delta_counters(before, after):
    result = dict.fromkeys(METRIC_NAMES.values())
    for name in before.keys() & after.keys():
        start, end = before[name], after[name]
        if isinstance(start, list) and isinstance(end, list):
            if len(start) == len(end) and all(a <= b for a, b in zip(start, end)):
                result[name] = [b - a for a, b in zip(start, end)]
        elif isinstance(start, int) and isinstance(end, int) and start <= end:
            result[name] = end - start
    return result


def device_memory(torch):
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    except (AttributeError, RuntimeError, NotImplementedError) as exc:
        return {"error": str(exc)}
    return {"used_bytes": total_bytes - free_bytes, "total_bytes": total_bytes}


def run_device(args, preflight):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if vllm.__version__.split("+", 1)[0] != args.vllm_version:
        raise ValueError(f"expected {args.vllm_version}, found {vllm.__version__}")
    if torch.cuda.device_count() != 1:
        raise ValueError("expose exactly one device")
    prompt_ids = preflight["plain_text_probe_ids"][args.workload]
    if len(prompt_ids) + args.output_tokens > 1024:
        raise ValueError("prompt and output budget exceed max_model_len=1024")
    if len(prompt_ids) + args.k + 2 > 1024:
        raise ValueError("prompt and speculative budget exceed max_model_len=1024")
    speculative_config = None if args.k == 0 else {
        "method": "draft_model", "model": preflight["draft_path"],
        "num_speculative_tokens": args.k, "draft_tensor_parallel_size": 1,
    }

    device_name = torch.cuda.get_device_name(0)
    memory = {"before_engine": device_memory(torch)}
    started = perf_counter()
    engine = LLM(
        model=preflight["target_path"], tensor_parallel_size=1, dtype="float16",
        max_model_len=1024, enforce_eager=True, enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_memory_utilization, disable_log_stats=False,
        speculative_config=speculative_config,
    )
    engine_start_seconds = perf_counter() - started
    memory["after_engine"] = device_memory(torch)

    prompts = [{"prompt_token_ids": prompt_ids}]
    params = SamplingParams(temperature=0.0, max_tokens=args.output_tokens, ignore_eos=True, seed=1003)
    engine.generate(prompts, params, use_tqdm=False)
    records = []
    for _ in range(args.repeat):
        before = snapshot_counters(engine)
        started = perf_counter()
        response = engine.generate(prompts, params, use_tqdm=False)[0].outputs[0]
        elapsed = perf_counter() - started
        delta = delta_counters(before, snapshot_counters(engine))
        records.append({
            "completion_token_ids": list(response.token_ids), "finish_reason": response.finish_reason,
            "offline_wall_seconds": elapsed, "spec_counter_deltas": delta,
        })
    memory["after_generate"] = device_memory(torch)
    return {
        "scope": "Single offline request, one warmup, engine init excluded from generation timing.",
        "device": device_name, "vllm": vllm.__version__, "torch": torch.__version__,
        "workload": args.workload, "prompt_token_ids": prompt_ids, "output_tokens": args.output_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization, "speculative_config": speculative_config,
        "k": args.k, "repeat": args.repeat, "engine_start_seconds": engine_start_seconds,
        "median_offline_wall_seconds": median(row["offline_wall_seconds"] for row in records),
        "device_memory_snapshots": memory, "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="Local target model snapshot")
    parser.add_argument("--draft", type=Path, required=True, help="Local draft model snapshot")
    parser.add_argument("--vllm-version", choices=("0.34.0", "0.29.0"))
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--k", type=int, default=0, help="Set zero to disable speculative decoding")
    parser.add_argument("--workload", choices=PROMPTS, default="repeated")
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.k < 0 or min(args.output_tokens, args.repeat) < 1:
        parser.error("K must be nonnegative and repeat and output-token counts must be positive")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if not args.preflight_only and args.vllm_version is None:
        parser.error("set --vllm-version when starting a device engine")

    preflight = check_tokenizers(args.target.resolve(), args.draft.resolve())
    report = {"tokenizer_preflight": preflight}
    if not args.preflight_only:
        report["measurement"] = run_device(args, preflight)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(args.output)


if __name__ == "__main__":
    main()
