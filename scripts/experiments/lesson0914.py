"""Recompute phase gains, storage, joint SLOs and P/D capacity on CPU."""

import argparse
from itertools import accumulate
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.quantization.acceleration import (
    capacity_sweep,
    phase_cost,
    startup_break_even,
    weight_storage_plan,
)
from zero2vllm.quantization.kv_cache import kv_storage_plan
from zero2vllm.reference.disaggregation import analyze


DEFAULT_OUTPUT = ROOT / ".local/runs/part-09-quantization/14-end-to-end/summary.json"
WINDOW_END_MS = 2000
BASELINE_EVENTS = (
    (65, (15, 15, 15, 15), "completed"),
    (70, (16, 16, 16, 16), "completed"),
    (74, (16, 16, 16, 16), "completed"),
    (79, (16, 16, 16, 16), "completed"),
    (82, (17, 17, 17, 17), "completed"),
    (94, (17, 17, 17, 17), "completed"),
    (105, (18, 18, 18, 18), "completed"),
    (240, (30,), "timeout"),
)
QUANTIZED_EVENTS = (
    (55, (13, 13, 13, 13), "completed"),
    (60, (14, 14, 14, 14), "completed"),
    (64, (14, 14, 14, 14), "completed"),
    (69, (14, 14, 14, 14), "completed"),
    (72, (9, 9, 35, 9), "completed"),
    (83, (32, 9, 9, 10), "completed"),
    (108, (14, 14, 14, 14), "completed"),
    (230, (25,), "incomplete"),
)


def _trace_run(name, weight_dtype, workload, events):
    rows = []
    for request, (ttft, gaps, status) in zip(workload, events, strict=True):
        times = list(accumulate(gaps, initial=request["arrival_ms"] + ttft))
        rows.append({
            "id": request["id"],
            "status": status,
            "end_ms": times[-1] if status == "completed" else WINDOW_END_MS,
            "token_arrivals_ms": times,
        })
    return {
        "name": name,
        "allocation": [{"role": "mixed", "gpus": 1}],
        "configuration": {"weight_dtype": weight_dtype},
        "requests": rows,
    }


def _synthetic_trace():
    workload = [
        {"id": f"req-{index}", "arrival_ms": arrival, "input_tokens": 1000, "output_tokens": 5}
        for index, arrival in enumerate((0, 180, 360, 540, 720, 900, 1080, 1700), start=1)
    ]
    return {
        "schema_version": 1,
        "source_kind": "synthetic",
        "provenance": "Hand-authored same-clock token events for lesson 9.14.",
        "clock": "client_monotonic_ms",
        "contract": {
            "model_revision": "educational-example",
            "tokenizer_revision": "fixed-token-counts",
            "precision": "FP16 activation and KV; run-specific weight format",
            "workload_revision": "lesson0914-v1",
            "generation_config": "fixed requested length",
            "cache_policy": "no prefix reuse",
            "gpu_model": "synthetic single-device profile",
            "runtime_revision": "no inference engine",
            "gpu_count": 1,
        },
        "window": {"start_ms": 0, "end_ms": WINDOW_END_MS},
        "slo": {"ttft_ms": 100, "tpot_ms": 18, "max_itl_ms": 30},
        "workload": workload,
        "runs": [
            _trace_run("fp16", "FP16", workload, BASELINE_EVENTS),
            _trace_run("w4a16", "INT4 plus scale and zero-point", workload, QUANTIZED_EVENTS),
        ],
    }


def _storage_example():
    weights = weight_storage_plan(7_000_000_000, 1_000_000_000)
    layers, sequences, kv_heads, head_dim = 36, 8, 8, 128
    context_tokens, block_size = 2051, 16
    fp16_kv = kv_storage_plan(context_tokens, block_size, kv_heads, head_dim, key_dtype="float",
                             value_dtype="float")
    int8_kv = kv_storage_plan(context_tokens, block_size, kv_heads, head_dim, scale_dtype="float16")
    fp16_bytes = layers * sequences * fp16_kv["allocated_bytes"]
    int8_bytes = layers * sequences * int8_kv["allocated_bytes"]
    return {
        "weights": weights,
        "kv_geometry": {
            "num_layers": layers,
            "concurrent_sequences": sequences,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "block_size": block_size,
            "context_tokens_per_sequence": context_tokens,
            "allocated_tokens_per_sequence": fp16_kv["allocated_tokens"],
        },
        "kv_payload_bytes": {
            "fp16_shared_by_baseline_and_w4a16": fp16_bytes,
            "int8_separate_sensitivity_per_token_head_fp16_scales": int8_bytes,
        },
        "weight_plus_kv_payload_bytes": {
            "fp16": weights["baseline_weight_bytes"] + fp16_bytes,
            "w4a16": weights["candidate_weight_bytes"] + fp16_bytes,
        },
        "scope": "Synthetic parameter counts. No allocator, workspace, checkpoint, or device peaks.",
    }


def _capacity_example():
    baseline = capacity_sweep(8, 1000, 150, 3000, 300)
    quantized = capacity_sweep(8, 1000, 150, 5000, 270)
    limited = capacity_sweep(8, 1000, 150, 5000, 270, handoff_cap_rps=9.5)
    old_p = baseline["best"]["prefill_cards"]
    return {
        "baseline": baseline,
        "quantized": quantized,
        "quantized_at_baseline_split": quantized["candidates"][old_p - 1],
        "quantized_with_handoff_limit": limited,
        "scope": "Independent assumed SLO-qualified role rates. Not inferred from the request trace.",
    }


def run_lab():
    prefill = phase_cost(40, 40, 2)
    decode = phase_cost(4, 12, 2)
    generated_tokens = 96
    decode_steps = generated_tokens - 1
    baseline = prefill["baseline_ms"] + decode_steps * decode["baseline_ms"]
    candidate = prefill["candidate_ms"] + decode_steps * decode["candidate_ms"]
    trace = _synthetic_trace()
    return {
        "schema_version": 1,
        "source_kind": "synthetic",
        "scope": "CPU calculations only. Phase, storage, request trace and capacity inputs are illustrative.",
        "phases": {"prefill_including_first_token": prefill, "decode_per_later_token": decode},
        "startup": {
            "generated_tokens_per_request": generated_tokens,
            "decode_steps_per_request": decode_steps,
            "serial_example": startup_break_even(4200, baseline, candidate),
            "slower_steady_example": startup_break_even(4200, baseline, baseline + 10),
        },
        "storage": _storage_example(),
        "request_trace": trace,
        "serving": analyze(trace),
        "pd_capacity": _capacity_example(),
        "evidence_pending": ["GPU numerical comparison", "model quality", "device timing and memory", "online load"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(f"Synthetic acceleration report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
