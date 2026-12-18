"""Compare equal-output greedy traces under explicit, synthetic decode costs."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.speculative_cache import predict
from zero2vllm.reference.speculative_gains import (
    CONTROL_MS, PREFIXES, TARGET_MS, VERIFY_POSITION_MS, price_case, replay,
)


DEFAULT_OUTPUT = ROOT / ".local/runs/part-10-speculation/09-speculative-gains/summary.json"


def run_lab(draft_ms=None):
    traces = {k: {name: replay(name, k) for name in PREFIXES} for k in (0, 1, 3)}
    cases = {
        "target_only": price_case(traces[0], 0, 0),
        "fast_k1": price_case(traces[1], 1, 2),
        "fast_k3": price_case(traces[3], 3, 2),
        "slow_k3": price_case(traces[3], 3, 8),
    }
    if draft_ms is not None:
        cases["custom_k3"] = price_case(traces[3], 3, draft_ms)

    fast, slow = cases["fast_k3"], cases["slow_k3"]
    checks = {
        "equal_output_ids": all(
            trace["output_ids"] == traces[0][name]["output_ids"]
            for group in traces.values() for name, trace in group.items()
        ),
        "output_accounting": all(
            c["output_tokens"] == 24 == c["rounds"] + c["accepted"] for c in cases.values()
        ),
        "position_accounting": all(
            sum(p[field] for p in c["positions"]) == c[field]
            for c in cases.values() for field in ("offered", "accepted")
        ),
        "serial_costs": all(
            round(sum(r["total_ms"] for r in c["requests"].values()), 6)
            == c["total_ms"] == round(sum(c["cost_ms"].values()), 6)
            for c in cases.values()
        ),
        "same_acceptance_opposite_gains": (
            fast["acceptance"] == slow["acceptance"] and fast["speedup"] > 1 > slow["speedup"]
        ),
        "higher_acceptance_lower_speedup": (
            cases["fast_k1"]["acceptance"] > fast["acceptance"]
            and cases["fast_k1"]["speedup"] < fast["speedup"]
        ),
    }
    return {
        "schema_version": 1,
        "scope": "Serial post-anchor greedy replay. Synthetic costs only, no device or wall-clock timing.",
        "cost_model_ms": {
            "target_step_or_verify_base": TARGET_MS,
            "verify_per_candidate": VERIFY_POSITION_MS,
            "control_per_speculative_round": CONTROL_MS,
        },
        "baseline": {
            name: {"prefix": list(prefix), "anchor": predict(prefix), "output_ids": traces[0][name]["output_ids"]}
            for name, prefix in PREFIXES.items()
        },
        "cases": cases,
        "traces": {f"k{k}": traces[k] for k in (1, 3)},
        "checks": checks, "passed": all(checks.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-ms", type=float, help="append a K=3 case at this cost per proposed ID")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        report = run_lab(args.draft_ms)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print("Synthetic serial decode costs after the anchor (no device timing)")
    print("case           R   D   A  output   accept       ms  token/s  speedup")
    for name, case in report["cases"].items():
        acceptance = "-" if not case["offered"] else f"{case['acceptance']:.2%}"
        print(f"{name:13} {case['rounds']:2}  {case['offered']:2}  {case['accepted']:2}"
              f"  {case['output_tokens']:6}  {acceptance:>7}  {case['total_ms']:7.2f}"
              f"  {case['output_tokens_per_second']:7.2f}  {case['speedup']:6.2f}x")
    print(f"Checks passed: {report['passed']}. Report: {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
