"""Inspect the Qwen3.5-0.8B MTP weights and compare single-card greedy runs."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter


SHARD = "model.safetensors-00001-of-00001.safetensors"
SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
PROMPTS = {
    "copy": "请逐字重复三遍这句话，每遍独占一行：月光照在安静的湖面上。",
    "explain": "给初学者举一个生活中的例子，解释什么是缓存，以及何时需要更新缓存。",
}


def preflight(target):
    """Only the configuration and index are required for the first pass."""
    config_file = (target / "config.json").read_bytes()
    index_file = (target / "model.safetensors.index.json").read_bytes()
    config = json.loads(config_file)
    text = config["text_config"]
    layers = (["linear_attention"] * 3 + ["full_attention"]) * 6
    if (config["model_type"] != "qwen3_5" or text["hidden_size"] != 1024
            or text["num_hidden_layers"] != len(layers) or text["layer_types"] != layers
            or text["mtp_num_hidden_layers"] != 1 or text["mtp_use_dedicated_embeddings"]
            or not text["tie_word_embeddings"]):
        raise ValueError("expected the lesson's Qwen3.5-0.8B text and MTP configuration")

    weights = json.loads(index_file)["weight_map"]
    mtp = sorted(name for name in weights if name.startswith("mtp."))
    required = {
        "mtp.fc.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
        "mtp.norm.weight", "model.language_model.embed_tokens.weight",
    }
    required.update("mtp.layers.0." + name + ".weight" for name in (
        "input_layernorm", "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj",
        "mlp.down_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.o_proj", "self_attn.k_norm", "self_attn.q_norm",
    ))
    for name in sorted(required):
        if weights.get(name) != SHARD:
            raise ValueError(f"missing or misplaced tensor: {name}")
    digest = None
    if (target / SHARD).is_file():
        with (target / SHARD).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != SHA256:
            raise ValueError("weight SHA-256 differs from the pinned Qwen3.5-0.8B shard")
    return {
        "config_sha256": hashlib.sha256(config_file).hexdigest(),
        "index_sha256": hashlib.sha256(index_file).hexdigest(),
        "weight_sha256": digest,
        "hidden_size": text["hidden_size"], "mtp_layers": text["mtp_num_hidden_layers"],
        "linear_attention": layers.count("linear_attention"),
        "full_attention": layers.count("full_attention"), "mtp_tensors": mtp,
    }


def positions(metrics, k):
    """Count positions per request. A short draft never gets padded to K."""
    if not metrics or not metrics.get("num_spec_steps"):
        return []
    drafted = metrics["per_step_drafted"]
    accepted = metrics["per_step_accepted"]
    pairs = list(zip(drafted, accepted, strict=True))
    if (len(pairs) != metrics["num_spec_steps"] or metrics["num_spec_tokens"] != k
            or sum(drafted) != metrics["num_draft_tokens"]
            or sum(accepted) != metrics["num_accepted_draft_tokens"]
            or any(not 0 <= a <= d <= k for d, a in pairs)):
        raise ValueError("inconsistent per-step proposal and acceptance metrics")
    rows = []
    for j in range(1, k + 1):
        proposed = sum(d >= j for d, a in pairs)
        reached = sum(d >= j and a >= j - 1 for d, a in pairs)
        hits = sum(a >= j for d, a in pairs)
        rows.append({
            "position": j, "proposed": proposed, "reached": reached, "accepted": hits,
            "accepted_per_proposed": hits / proposed if proposed else None,
            "accepted_per_reached": hits / reached if reached else None,
        })
    return rows


def measure(args):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if vllm.__version__.split("+", 1)[0] != "0.34.0":
        raise ValueError("this probe targets upstream vLLM 0.34.0")
    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
        raise ValueError("expose one A100 for this upstream experiment")
    spec = {"method": "mtp", "num_speculative_tokens": args.k} if args.k else None
    model = LLM(
        model=str(args.target.resolve()), dtype="bfloat16", trust_remote_code=False,
        tensor_parallel_size=1, language_model_only=True, max_model_len=2048, max_num_seqs=1,
        gpu_memory_utilization=0.85, enforce_eager=True, enable_prefix_caching=False,
        speculative_config=spec, per_request_spec_decode_metrics="detailed" if args.k else "none",
    )
    params = SamplingParams(temperature=0, max_tokens=96, seed=1005)
    tokenizer = model.get_tokenizer()
    requests = {}
    for name, prompt in PROMPTS.items():
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        batch = [{"prompt_token_ids": ids}]
        model.generate(batch, params, use_tqdm=False)
        runs = []
        for _ in range(3):
            start = perf_counter()
            out = model.generate(batch, params, use_tqdm=False)[0].outputs[0]
            seconds = perf_counter() - start
            stats = out.spec_decode_metrics
            metrics = stats.to_dict() if stats is not None else None
            runs.append({
                "token_ids": list(out.token_ids), "finish_reason": out.finish_reason,
                "stop_reason": out.stop_reason, "offline_seconds": seconds,
                "metrics": metrics, "positions": positions(metrics, args.k),
            })
        requests[name] = {"prompt_token_ids": ids, "runs": runs}
    return {
        "k": args.k, "requests": requests, "device": torch.cuda.get_device_name(0),
        "vllm": vllm.__version__, "torch": torch.__version__,
    }


def compare(base, candidate):
    if base["k"] != 0 or any(base[key] != candidate[key] for key in (
        "preflight", "device", "vllm", "torch",
    )):
        raise ValueError("expected a matching K=0 baseline")
    summary = {}
    for name in PROMPTS:
        ref = base["requests"][name]
        test = candidate["requests"][name]
        same = ref["prompt_token_ids"] == test["prompt_token_ids"] and all(
            run[key] == ref["runs"][0][key]
            for run in ref["runs"] + test["runs"]
            for key in ("token_ids", "finish_reason", "stop_reason")
        )
        observed = all(run["positions"] and run["positions"][-1]["proposed"] > 0
                       for run in test["runs"])
        speedup = None
        if same and observed:
            speedup = (median(run["offline_seconds"] for run in ref["runs"])
                       / median(run["offline_seconds"] for run in test["runs"]))
        summary[name] = {
            "same_tokens_and_stop": same, "k_observed": observed, "offline_speedup": speedup,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--k", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.preflight_only and (args.k or args.baseline):
        parser.error("omit --k and --baseline for preflight")
    if bool(args.k) != bool(args.baseline):
        parser.error("use --baseline exactly for K > 0")
    if args.baseline and args.baseline.resolve() == args.output.resolve():
        parser.error("save the candidate separately from the baseline")
    report = {"preflight": preflight(args.target)}
    if not args.preflight_only:
        if report["preflight"]["weight_sha256"] is None:
            parser.error("download the complete checkpoint before running the model")
        report.update(measure(args))
        if args.baseline:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            report["comparisons"] = compare(baseline, report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(args.output)
    if any(row["offline_speedup"] is None for row in report.get("comparisons", {}).values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
