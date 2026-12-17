"""Replay a fixed arrival schedule on one A100, then trace a separate DSpark pass."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import runpy
from time import perf_counter, sleep
from unittest.mock import patch


MODES = ("target", "fixed", "adaptive", "dynamic")
SCHEDULE = [[1, 4, 7], [5, 16, 3], [17, 32, 0]]
TOKENS = 96


def spec_config(mode, draft):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    if mode == "target":
        return None
    config = {
        "method": "dspark", "model": str(draft.resolve()),
        "num_speculative_tokens": 7, "draft_sample_method": "greedy",
        "enable_adaptive_verification": mode == "adaptive",
    }
    if mode == "dynamic":
        config["num_speculative_tokens_per_batch_size"] = [r.copy() for r in SCHEDULE]
    return config


def percentile(values, p):
    """Lesson 1.4 linear interpolation, with p expressed in percent."""
    if not values or not 0 <= p <= 100 or not all(map(math.isfinite, values)):
        raise ValueError("expected finite observations and a percentile in [0, 100]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * (p / 100)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize_steps(steps, accepted):
    """Single-card DSpark block7. K applies to the next proposal, not today's drafts."""
    if not steps:
        raise ValueError("no GPU runner observations")
    scheduled = verified = query_rows = retained_slots = 0
    histogram = Counter()
    for row in steps:
        b, k = row["batch"], row["k"]
        s, v = row["scheduled"], row["verified"]
        if (any(type(n) is not int for n in (b, k, s, v))
                or not (1 <= b <= 32 and 0 <= k <= 7 and 0 <= v <= s <= 7 * b)):
            raise ValueError(f"inconsistent runner observation: {row}")
        histogram[k] += 1
        scheduled += s
        verified += v
        query_rows += 7 * b if k else 0
        retained_slots += b * k
    if type(accepted) is not int or not 0 <= accepted <= verified:
        raise ValueError("acceptance outside verification budget")
    return {
        "steps": len(steps), "k_histogram": dict(histogram),
        "draft_query_rows": query_rows, "retained_slots": retained_slots,
        "scheduled": scheduled, "verified": verified, "trimmed": scheduled - verified,
        "accepted": accepted,
    }


@contextmanager
def trace_steps(runner):
    """Observe host integers on an in-process runner. No GPU readback or graph changes."""
    rows = []
    prepare, propose = runner.prepare_inputs, runner.speculator.propose

    def observe_inputs(scheduler_output, *args, **kwargs):
        batch = prepare(scheduler_output, *args, **kwargs)
        scheduled = sum(map(len, scheduler_output.scheduled_spec_decode_tokens.values()))
        rows.append({
            "batch": int(batch.num_reqs),
            "planned_k": int(scheduler_output.num_spec_tokens_to_schedule),
            "scheduled": scheduled, "verified": int(batch.num_draft_tokens),
            "target_rows": int(batch.num_tokens),
            "target_rows_padded": int(batch.num_tokens_after_padding),
        })
        return batch

    def observe_proposal(*args, **kwargs):
        if not rows or "k" in rows[-1]:
            raise RuntimeError("expected one DSpark proposal per runner batch")
        rows[-1]["k"] = int(kwargs["num_speculative_tokens"])
        return propose(*args, **kwargs)

    with patch.object(runner, "prepare_inputs", observe_inputs), \
            patch.object(runner.speculator, "propose", observe_proposal):
        yield rows


def replay(engine, params, prompts, count, qps, phase):
    """Inject arrivals due by each step boundary. Keep injection lag in latency."""
    requests = [{} for _ in range(count)]
    sent = finished = 0
    start = perf_counter()
    while finished < count:
        now = perf_counter()
        while sent < count and start + sent / qps <= now:
            due = start + sent / qps
            requests[sent] = {"due": due, "lag_ms": (perf_counter() - due) * 1000}
            prompt = {"prompt_token_ids": prompts[sent % len(prompts)]}
            engine.add_request(f"{phase}-{sent}", prompt, params)
            sent += 1
        if not engine.has_unfinished_requests():
            if sent == count:
                raise RuntimeError("request disappeared before completion")
            sleep(max(0.0, start + sent / qps - perf_counter()))
            continue
        outputs = engine.step()
        observed = perf_counter()
        for request in outputs:
            i = int(request.request_id.split("-")[-1])
            row = requests[i]
            out = request.outputs[0]
            elapsed = (observed - row["due"]) * 1000
            if out.token_ids:
                row.setdefault("ttft_ms", elapsed)
            if request.finished:
                if len(out.token_ids) != TOKENS or out.finish_reason != "length":
                    raise RuntimeError("unexpected output length or stop")
                row.update(ids=list(out.token_ids), e2e_ms=elapsed,
                           tpot_ms=(elapsed - row["ttft_ms"]) / (TOKENS - 1))
                if phase == "trace":
                    if out.spec_decode_metrics is None:
                        raise RuntimeError("missing request speculation metrics")
                    metrics = out.spec_decode_metrics.to_dict()
                    row["accepted"] = metrics["num_accepted_draft_tokens"]
                    row["scheduled"] = metrics["num_draft_tokens"]
                finished += 1
    for row in requests:
        del row["due"]
    return requests


def measure(args, previous):
    import torch
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    if vllm.__version__.split("+", 1)[0] != "0.34.0":
        raise ValueError("use upstream vLLM 0.34.0")
    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
        raise ValueError("expose exactly one A100")
    config = spec_config(args.mode, args.draft)
    engine = LLMEngine.from_engine_args(EngineArgs(
        model=str(args.target.resolve()), dtype="bfloat16", trust_remote_code=False,
        distributed_executor_backend="uni", tensor_parallel_size=1, seed=1007,
        enable_prefix_caching=False, async_scheduling=False, enforce_eager=False,
        max_model_len=2048, max_num_batched_tokens=2048, max_num_seqs=32,
        gpu_memory_utilization=0.85, attention_backend="TRITON_ATTN",
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        speculative_config=config, per_request_spec_decode_metrics="summary" if config else "none",
    ))
    runner = engine.model_executor.driver_worker.model_runner
    graph_mode = engine.vllm_config.compilation_config.cudagraph_mode
    if not graph_mode.has_full_cudagraphs():
        raise RuntimeError("expected a full decode CUDA graph mode")
    if (args.mode == "dynamic"
            and not engine.vllm_config.speculative_config.uses_dynamic_speculative_decoding()):
        raise RuntimeError("dynamic schedule was disabled")
    if (runner.adaptive_verification is not None) != (args.mode == "adaptive"):
        raise RuntimeError("effective adaptive verification differs from requested mode")
    if config and runner.speculator.num_query_per_req != 7:
        raise RuntimeError("expected seven DSpark query rows")
    if args.mode == "adaptive" and not runner.speculator.use_confidence_head:
        raise RuntimeError("expected the pinned DSpark confidence head")
    tokenizer = engine.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        ) for text in previous["PROMPTS"].values()
    ]
    workload = {
        "prompts": prompts, "tokens": TOKENS, "count": args.requests, "qps": args.qps,
        "torch": str(torch.__version__), "vllm": vllm.__version__,
        "device": torch.cuda.get_device_name(0),
    }
    reference = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_bytes())
        if baseline["mode"] != "target" or baseline["workload"] != workload:
            raise ValueError("use the target-only result for this device, version and workload")
        reference = [r["ids"] for r in baseline["requests"]]
        if len(reference) != args.requests:
            raise ValueError("incomplete target baseline")

    params = SamplingParams(temperature=0, max_tokens=TOKENS, ignore_eos=True, seed=1007)
    replay(engine, params, prompts, 32, math.inf, "warmup")
    rows = replay(engine, params, prompts, args.requests, args.qps, "timed")
    report = {
        "mode": args.mode, "workload": workload, "requests": rows,
        "cudagraph_mode": graph_mode.name,
        "schedule": SCHEDULE if args.mode == "dynamic" else None,
        "timing_ms": {
            key: {f"p{p}": percentile([r[key] for r in rows], p) for p in (50, 95, 99)}
            for key in ("lag_ms", "ttft_ms", "tpot_ms", "e2e_ms")
        },
    }
    if reference is not None:
        with trace_steps(runner) as steps:
            diagnostic = replay(engine, params, prompts, args.requests, args.qps, "trace")
        summary = summarize_steps(steps, sum(r["accepted"] for r in diagnostic))
        if args.mode != "adaptive" and summary["trimmed"]:
            raise RuntimeError("unexpected trimming without adaptive verification")
        if summary["scheduled"] != sum(r["scheduled"] for r in diagnostic):
            raise RuntimeError("runner / scheduler counters disagree; inspect preemption and limits")
        report["diagnostic"] = {**summary, "trace": steps}
        report["mismatched_requests"] = [
            i for i, ids in enumerate(reference)
            if ids != rows[i]["ids"] or ids != diagnostic[i]["ids"]
        ]
        report["trace_mismatch_ids"] = {
            i: diagnostic[i]["ids"] for i in report["mismatched_requests"]
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--qps", type=float, required=True)
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.requests < 1 or not math.isfinite(args.qps) or args.qps <= 0:
        parser.error("use a positive request count and positive finite QPS")
    if bool(args.baseline) != (args.mode != "target"):
        parser.error("--baseline is required only for the three DSpark modes")
    if args.output.exists():
        parser.error("choose a new output file")

    # Reuse the pinned model/config checks and the two prompts from lesson 10.6.
    previous = runpy.run_path(str(
        Path(__file__).resolve().parents[2]
        / "06-other-draft-methods-and-parallel-proposals/examples/run_vllm_dspark.py"
    ))
    previous["preflight"](args.target, args.draft)
    previous["check_shards"](args.target, previous["TARGET_SHARDS"])
    if args.mode != "target":
        previous["check_shards"](args.draft, previous["DRAFT_SHARDS"])
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN"] = "128"
    report = measure(args, previous)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report["timing_ms"], indent=2))
    if report.get("mismatched_requests"):
        raise SystemExit("greedy IDs differ; inspect mismatched_requests before comparing times")


if __name__ == "__main__":
    main()
