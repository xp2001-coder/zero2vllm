"""Check greedy recovery after cancellation, prefix reuse and graph replay on one A100."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import runpy
from unittest.mock import patch


MODES = ("target", "spec", "apc", "graph", "async")
TOKENS = 96
CANCEL_AFTER = 9


def options(mode, draft):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    graph = mode in ("graph", "async")
    return {
        "enable_prefix_caching": mode in ("apc", "graph", "async"),
        "async_scheduling": mode == "async",
        "enforce_eager": not graph,
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY" if graph else "NONE"},
        "per_request_spec_decode_metrics": "none" if mode == "target" else "detailed",
        "speculative_config": None if mode == "target" else {
            "method": "dspark", "model": str(draft.resolve()), "num_speculative_tokens": 7,
            "draft_sample_method": "greedy", "enable_adaptive_verification": False,
        },
    }


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def first_difference(expected, observed):
    return None if expected == observed else common_prefix(expected, observed)


def make_prompts(tokenizer):
    shared = "请阅读下面的库存记录，最后按照问题作答。\n" + "".join(
        f"第 {n} 行，北仓 {n + 2} 箱，南仓 {n + 4} 箱。\n" for n in range(1, 13)
    )
    prompts = {}
    for name, suffix in (("A", "从第一行开始复述记录，每条记录独占一行。"),
                         ("B", "解释两个仓库的数量关系，并用最后三行举例。")):
        prompts[name] = tokenizer.apply_chat_template(
            [{"role": "user", "content": shared + suffix}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
    common = common_prefix(prompts["A"], prompts["B"])
    lengths = list(map(len, prompts.values()))
    if not 64 <= common < min(lengths) or max(lengths) + TOKENS + 7 > 2048:
        raise ValueError("verify the template, prompt overlap and context limit")
    return prompts


def run_request(engine, params, name, prompt, *, cancel=False):
    internal = engine.add_request(name, {"prompt_token_ids": prompt}, params)
    for _ in range(TOKENS * 3):
        for request in engine.step():
            if request.request_id != name:
                raise RuntimeError(f"unexpected output for {request.request_id} during {name}")
            out = request.outputs[0]
            ids = list(out.token_ids)  # cumulative, not deltas
            if cancel and len(ids) >= CANCEL_AFTER and not request.finished:
                queue = engine.engine_core.engine_core.batch_queue
                pending = sum(internal in item[1].num_scheduled_tokens for item in queue or ())
                engine.abort_request([name])  # external ID
                if engine.has_unfinished_requests():
                    raise RuntimeError("unexpected live request in the frontend after abort")
                return {"ids": ids, "pending_batches": pending}
            if request.finished:
                if cancel:
                    raise RuntimeError("request finished before the cancellation point")
                return {
                    "ids": ids, "finish": out.finish_reason, "stop": out.stop_reason,
                    "cached": request.num_cached_tokens,
                    "metrics": out.spec_decode_metrics.to_dict() if out.spec_decode_metrics else {},
                }
    raise RuntimeError(f"no resolution after {TOKENS * 3} engine steps for {name}")


def errors_for_run(mode, report, reference):
    """Fail a correctness check or flag a path that was not actually exercised."""
    opts = options(mode, Path("."))
    errors = []
    if set(report["completed"]) != {"A", "B"}:
        raise ValueError("expected both complete requests")
    prompts = report["workload"]["prompts"]
    shared = common_prefix(prompts["A"], prompts["B"])
    if mode != "target":
        if reference["mode"] != "target" or reference["workload"] != report["workload"]:
            raise ValueError("use a target baseline with identical snapshots, prompts and device")
        if reference["errors"]:
            raise ValueError("the target baseline failed")
        partial = report["cancelled"]["ids"]
        baseline = reference["completed"]["A"]["ids"]
        if not CANCEL_AFTER <= len(partial) < TOKENS or partial != baseline[:len(partial)]:
            errors.append("cancelled A differs from target prefix")
        if mode == "async" and not report["cancelled"]["pending_batches"]:
            errors.append("no pending batch for A at abort")
    followed_rejection = False
    for name, row in report["completed"].items():
        if len(row["ids"]) != TOKENS or row["finish"] != "length" or row["stop"] is not None:
            errors.append(f"{name}: unexpected length or stop")
        if mode != "target":
            mismatch = first_difference(reference["completed"][name]["ids"], row["ids"])
            if mismatch is not None:
                errors.append(f"{name}: first ID difference at offset {mismatch}")
            drafted = row["metrics"].get("per_step_drafted", [])
            accepted = row["metrics"].get("per_step_accepted", [])
            if 7 not in drafted:
                errors.append(f"{name}: no full seven-candidate step")
            if len(drafted) != len(accepted) or any(
                not 0 <= a <= d <= 7 for a, d in zip(accepted, drafted)
            ):
                errors.append(f"{name}: inconsistent draft metrics")
            elif any(a < d for a, d in zip(accepted[:-1], drafted[:-1])):
                followed_rejection = True
        limit = shared if name == "B" else len(prompts["A"]) - 1
        cached = row["cached"]
        if opts["enable_prefix_caching"]:
            if not isinstance(cached, int) or not 0 < cached <= limit:
                errors.append(f"{name}: missing or inconsistent prefix hit")
        elif cached != 0:
            errors.append(f"{name}: unexpected cache count")
    if mode != "target" and not followed_rejection:
        errors.append("no rejection followed by another verification step")
    if bool(report["graph_rows"]) == opts["enforce_eager"]:
        errors.append("unexpected target FULL replay coverage")
    return errors


def measure(args, snapshots):
    import torch
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    if vllm.__version__.split("+", 1)[0] != "0.34.0":
        raise ValueError("this probe requires upstream vLLM 0.34.0")
    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
        raise ValueError("expose exactly one A100")
    opts = options(args.mode, args.draft)
    engine = LLMEngine.from_engine_args(EngineArgs(
        model=str(args.target.resolve()), trust_remote_code=False, dtype="bfloat16",
        tensor_parallel_size=1, distributed_executor_backend="uni", seed=1008,
        max_model_len=2048, max_num_batched_tokens=2048, max_num_seqs=4,
        gpu_memory_utilization=0.85, attention_backend="TRITON_ATTN", **opts,
    ))
    config = engine.vllm_config
    runner = engine.model_executor.driver_worker.model_runner
    graph = config.compilation_config.cudagraph_mode
    if (config.cache_config.enable_prefix_caching != opts["enable_prefix_caching"]
            or config.scheduler_config.async_scheduling != opts["async_scheduling"]
            or graph.has_full_cudagraphs() == opts["enforce_eager"]
            or runner.adaptive_verification is not None):
        raise RuntimeError("effective execution options differ from requested options")
    prompts = make_prompts(engine.get_tokenizer())
    workload = {
        "snapshots": snapshots, "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__), "vllm": vllm.__version__,
        "prompts": prompts, "tokens": TOKENS,
    }
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=TOKENS, seed=1008)
    graph_rows = []
    manager = runner.cudagraph_manager
    replay = manager.run_fullgraph if manager is not None else None

    def record(desc):
        output = replay(desc)
        graph_rows.append(int(desc.num_tokens))
        return output

    report = {
        "mode": args.mode, "workload": workload, "graph_mode": graph.name,
        "graph_rows": graph_rows, "block_size": engine.engine_core.engine_core.scheduler.block_size,
        "common": common_prefix(prompts["A"], prompts["B"]),
    }
    with patch.object(manager, "run_fullgraph", record) if manager is not None else nullcontext():
        if args.mode != "target":
            report["cancelled"] = run_request(engine, params, "A-old", prompts["A"], cancel=True)
        report["completed"] = {
            name: run_request(engine, params, name, prompts[name]) for name in ("B", "A")
        }
    reference = json.loads(args.baseline.read_bytes()) if args.baseline else None
    report["errors"] = errors_for_run(args.mode, report, reference)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if bool(args.baseline) != (args.mode != "target"):
        parser.error("supply --baseline for all modes except target")
    if args.output.exists():
        parser.error("choose a new output file")
    previous = runpy.run_path(str(
        Path(__file__).resolve().parents[2]
        / "06-other-draft-methods-and-parallel-proposals/examples/run_vllm_dspark.py"
    ))
    snapshots = previous["preflight"](args.target, args.draft)
    previous["check_shards"](args.target, previous["TARGET_SHARDS"])
    if args.mode != "target":
        previous["check_shards"](args.draft, previous["DRAFT_SHARDS"])
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    report = measure(args, snapshots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print("mode", args.mode, "FULL replays", len(report["graph_rows"]))
    for name, row in report["completed"].items():
        print(name, "cache hits", row["cached"], "scheduled", row["metrics"].get("num_draft_tokens", 0))
    if report["errors"]:
        raise SystemExit("\n".join(report["errors"]))


if __name__ == "__main__":
    main()
