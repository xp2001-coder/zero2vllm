"""Inspect a fixed Qwen3-4B / DSpark pair or run one side of a greedy comparison."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter


TARGET_CONFIG = "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a"
DRAFT_CONFIG = "494e5665481ff8216c4e857a531c401f72b7fb795434a8201f45252c0ad7568a"
TARGET_SHARDS = {
    "model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "model-00003-of-00003.safetensors": "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
}
DRAFT_SHARDS = {
    "model.safetensors": "f9e31587608441f235d46410e7201f8cb1647be5cd077065c89cc02c37ae86a7",
}
PROMPTS = {
    "copy": "请连续输出 20 行，每行只写 north south east west。",
    "explain": "用一个例子向刚学 Python 的人解释生成器和列表的区别。",
}


def preflight(target, draft):
    raw_t = (target / "config.json").read_bytes()
    raw_d = (draft / "config.json").read_bytes()
    t, d = json.loads(raw_t), json.loads(raw_d)
    if t["architectures"] != ["Qwen3ForCausalLM"] or d["architectures"] != ["Qwen3DSparkModel"]:
        raise ValueError("expected a Qwen3 target and a Qwen3 DSpark draft")
    taps = d["target_layer_ids"]
    if (d["num_target_layers"] != t["num_hidden_layers"] or not taps
            or taps != sorted(set(taps)) or not 0 <= min(taps) <= max(taps) < t["num_hidden_layers"]
            or t["hidden_size"] != d["hidden_size"] or t["vocab_size"] != d["vocab_size"]):
        raise ValueError("incompatible target layers, hidden width or vocabulary")
    k = d["block_size"]
    if k != 7 or not d.get("sample_from_anchor", True) or not 0 <= d["mask_token_id"] < t["vocab_size"]:
        raise ValueError("expected a seven-slot, anchor-sampling block and a valid mask ID")
    if hashlib.sha256(raw_t).hexdigest() != TARGET_CONFIG or hashlib.sha256(raw_d).hexdigest() != DRAFT_CONFIG:
        raise ValueError("configuration bytes differ from the two pinned snapshots")
    return {
        "target_config_sha256": TARGET_CONFIG, "draft_config_sha256": DRAFT_CONFIG,
        "target_layer_ids": taps, "capture_points": [i + 1 for i in taps],
        "fc_input_width": t["hidden_size"] * len(taps), "markov_rank": d["markov_rank"],
        "sample_from_anchor": d.get("sample_from_anchor", True), "block_size": k,
        "full_block_query": ["anchor"] + [d["mask_token_id"]] * (k - 1),
        "full_block_verification_rows": k + 1,
    }


def check_shards(directory, expected):
    for name, digest in expected.items():
        with (directory / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"unexpected weights in {name}")


def measure(args):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if vllm.__version__.split("+", 1)[0] != "0.34.0":
        raise ValueError("this experiment targets upstream vLLM 0.34.0")
    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
        raise ValueError("expose a single A100 for the upstream experiment")
    spec = {
        "method": "dspark", "model": str(args.draft.resolve()),
        "num_speculative_tokens": args.k, "draft_sample_method": "greedy",
        "enable_adaptive_verification": False,
    } if args.k else None
    llm = LLM(
        model=str(args.target.resolve()), dtype="bfloat16", trust_remote_code=False,
        tensor_parallel_size=1, max_model_len=2048, max_num_seqs=1,
        enable_prefix_caching=False, enforce_eager=True, gpu_memory_utilization=0.85,
        speculative_config=spec, per_request_spec_decode_metrics="detailed" if args.k else "none",
    )
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=0, max_tokens=96, seed=1006)
    requests = {}
    for name, prompt in PROMPTS.items():
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        batch = [{"prompt_token_ids": ids}]
        llm.generate(batch, params, use_tqdm=False)
        runs = []
        for _ in range(3):
            start = perf_counter()
            out = llm.generate(batch, params, use_tqdm=False)[0].outputs[0]
            seconds = perf_counter() - start
            metrics = out.spec_decode_metrics
            runs.append({
                "ids": list(out.token_ids), "finish": out.finish_reason, "stop": out.stop_reason,
                "seconds": seconds, "metrics": metrics.to_dict() if metrics is not None else None,
            })
        requests[name] = {"prompt_ids": ids, "runs": runs}
    return {
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "vllm": vllm.__version__, "k": args.k, "requests": requests,
    }


def compare(base, test):
    if base["k"] != 0 or test["k"] != 7 or any(
        base[key] != test[key] for key in ("preflight", "device", "torch", "vllm")
    ):
        raise ValueError("use the matching K=0 baseline")
    summary = {}
    for name in PROMPTS:
        a, b = base["requests"][name], test["requests"][name]
        same = a["prompt_ids"] == b["prompt_ids"] and all(
            run[key] == a["runs"][0][key]
            for run in a["runs"] + b["runs"] for key in ("ids", "finish", "stop")
        )
        full = all(7 in (run["metrics"] or {}).get("per_step_drafted", []) for run in b["runs"])
        ratio = None
        if same and full:
            ratio = median(r["seconds"] for r in a["runs"]) / median(r["seconds"] for r in b["runs"])
        summary[name] = {"same_ids_and_stop": same, "observed_seven": full, "offline_speedup": ratio}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--k", type=int, choices=(0, 7))
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if (args.k == 7) != bool(args.baseline):
        parser.error("supply --baseline only and always for K=7")
    if args.baseline and args.baseline.resolve() == args.output.resolve():
        parser.error("do not overwrite the baseline")
    report = {"preflight": preflight(args.target, args.draft)}
    if not args.preflight_only:
        check_shards(args.target, TARGET_SHARDS)
        if args.k:
            check_shards(args.draft, DRAFT_SHARDS)
        report.update(measure(args))
        if args.baseline:
            report["comparisons"] = compare(json.loads(args.baseline.read_bytes()), report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report.get("comparisons", report["preflight"]), indent=2))
    if any(row["offline_speedup"] is None for row in report.get("comparisons", {}).values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
