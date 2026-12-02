"""Run one fixed-prompt device smoke test and save raw IDs and metric deltas."""

import argparse
import json
from pathlib import Path
import time


PROMPTS = {
    "repeated": "Continue this cyclic token sequence in the same style.\n"
                + "A B C D " * 12 + "A B",
    "open": "Write the next sentence of a new story. The elevator stopped between "
            "floors, and an unfamiliar voice asked to see the sky.",
}
METRICS = (
    "vllm:spec_decode_num_drafts",
    "vllm:spec_decode_num_draft_tokens",
    "vllm:spec_decode_num_accepted_tokens",
)


def counters(engine):
    totals = {}
    for metric in engine.get_metrics():
        if metric.name in METRICS:
            totals[metric.name] = totals.get(metric.name, 0) + metric.value
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local model snapshot")
    parser.add_argument("--method", choices=("baseline", "ngram", "ngram_gpu", "suffix"), required=True)
    parser.add_argument("--workload", choices=PROMPTS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.model / "config.json").is_file():
        parser.error("--model must point to a local snapshot containing config.json")

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    version = vllm.__version__.split("+", 1)[0]
    method = args.method
    if method in ("ngram_gpu", "suffix") and version != "0.34.0":
        parser.error(f"this {method} probe uses vLLM 0.34.0's configuration")
    if torch.cuda.device_count() != 1:
        parser.error("expose exactly one device for the single-card probe")
    speculative_config = None
    if method in ("ngram", "ngram_gpu"):
        speculative_config = {
            "method": method, "num_speculative_tokens": 4,
            "prompt_lookup_min": 1, "prompt_lookup_max": 4,
        }
    elif method == "suffix":
        speculative_config = {
            "method": "suffix", "num_speculative_tokens": 4,
            "suffix_decoding_max_tree_depth": 4, "suffix_decoding_corpus_tokens": 0,
            "enable_adaptive_verification": False,
        }

    engine = LLM(model=str(args.model.resolve()), tensor_parallel_size=1, dtype="float16",
                 max_model_len=1024, enforce_eager=True, enable_prefix_caching=False,
                 disable_log_stats=False, speculative_config=speculative_config)
    tokenizer = engine.get_tokenizer()
    prompt_ids = tokenizer.encode(PROMPTS[args.workload], add_special_tokens=False)
    prompt = [{"prompt_token_ids": prompt_ids}]
    params = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True, seed=1002)
    engine.generate(prompt, params, use_tqdm=False)
    before = counters(engine)
    started = time.perf_counter()
    result = engine.generate(prompt, params, use_tqdm=False)[0].outputs[0]
    elapsed = time.perf_counter() - started
    after = counters(engine)
    report = {
        "scope": "Single offline request after one warmup. No serving or device-kernel timing.",
        "method": method, "workload": args.workload, "vllm": vllm.__version__,
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
        "prompt_token_ids": prompt_ids, "completion_token_ids": list(result.token_ids),
        "finish_reason": result.finish_reason, "offline_wall_seconds": elapsed,
        "speculative_config": speculative_config,
        "spec_counter_deltas": {name: total - before.get(name, 0) for name, total in after.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(args.output)


if __name__ == "__main__":
    main()
