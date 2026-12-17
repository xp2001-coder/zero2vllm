"""Sweep synthetic arrival rates while controlling the draft and verification budgets."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.adaptive_verification import (
    CAPACITY, DRAFT_US, EASY, HARD, POLICIES, ROW_US, STEP_US,
    draft_limit, greedy_step, prefix_scores, simulate,
)


DEFAULT_OUTPUT = ROOT / ".local/runs/part-10-speculation/07-adaptive-verification/summary.json"
RATES = (4, 60, 80)
REQUESTS, TOKENS, SEED = 128, 32, 1007


def run_lab(qps=RATES, threshold=0.5):
    if not qps or len(set(qps)) != len(qps):
        raise ValueError("provide one or more distinct request rates")
    draws = [0.2, 0.9, 0.2, 0.1, 0.2, 0.8, 0.6]
    example = greedy_step(0, HARD, draws, policy="adaptive", batch_size=1,
                          remaining=TOKENS, threshold=threshold)
    rows = [
        simulate(policy, rate, requests=REQUESTS, output_tokens=TOKENS, seed=SEED,
                 threshold=threshold)
        for rate in qps for policy in POLICIES
    ]
    checks = {
        "same_target_ids": all(r["all_ids_match"] for r in rows),
        "same_output_budget": all(r["output_tokens"] == REQUESTS * TOKENS for r in rows),
        "accepted_plus_target": all(r["accepted"] + r["request_rounds"] == r["output_tokens"]
                                    for r in rows),
        "draft_and_verification_counts": all(
            0 <= r["accepted"] <= r["verified"] <= r["drafted"]
            and (r["policy"] == "adaptive" or r["verified"] == r["drafted"])
            and r["target_rows"] == r["verified"] + r["request_rounds"]
            for r in rows
        ),
        "each_request_counted_once_per_step": all(
            sum(b * n for b, n in enumerate(r["batch_histogram_1_to_8"], 1)) == r["request_rounds"]
            for r in rows
        ),
    }
    return {
        "schema_version": 1,
        "scope": "Synthetic decode queue. No prefill, real models, hardware times or vLLM runs.",
        "workload": {
            "requests": REQUESTS, "output_tokens_per_request": TOKENS, "seed": SEED,
            "max_active": CAPACITY, "even_request": list(EASY), "odd_request": list(HARD),
            "step_us": STEP_US, "draft_token_us": DRAFT_US, "target_row_us": ROW_US,
            "threshold": threshold,
            "dynamic_limits_for_batch_1_to_8": [draft_limit("dynamic", b) for b in range(1, 9)],
        },
        "worked_example": {
            "anchor": 0, "draws": draws,
            "prefix_scores": [round(p, 8) for p in prefix_scores(HARD)], **example,
        },
        "results": rows, "checks": checks, "passed": all(checks.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qps", type=int, nargs="+", default=RATES, help="offered requests per second")
    parser.add_argument("--threshold", type=float, default=0.5, help="minimum prefix survival score")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        report = run_lab(args.qps, args.threshold)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    print("QPS  policy       mean_D  mean_V   rows    A   queue95   p95_ms   p99_ms")
    for r in report["results"]:
        print(f"{r['qps']:3}  {r['policy']:<11} {r['mean_drafted']:7.3f} {r['mean_verified']:7.3f}"
              f" {r['target_rows']:6} {r['accepted']:4} {r['queue_p95_ms']:9.3f}"
              f" {r['latency_p95_ms']:8.3f} {r['latency_p99_ms']:8.3f}")
    print(f"Report: {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
