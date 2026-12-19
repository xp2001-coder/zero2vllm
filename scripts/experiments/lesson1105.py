"""Trace one query and compare dense, all-gather and ring causal attention."""

import argparse
import json
from math import isclose, log
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.context_parallel import compare_paths


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/05-context-parallelism/summary.json"


def _round_report(value):
    if isinstance(value, dict):
        return {k: _round_report(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_report(v) for v in value]
    return round(value, 10) if isinstance(value, float) else value


def run_lab(tokens=6, ranks=3, query=None):
    if type(tokens) is not int or not 1 <= tokens <= 512:
        raise ValueError("the quadratic CPU example requires 1 <= tokens <= 512")
    if query is None:
        query = min(4, tokens - 1)
    # With q=1 the unnormalized weights repeat 1,1,3,3 (head width = 1).
    weights = [1 if j % 4 < 2 else 3 for j in range(tokens)]
    values = [2 * j for j in range(tokens)]
    result = compare_paths([1.0] * tokens, [log(w) for w in weights], values, ranks, query)
    summaries = result["ranks"]
    wrong = {}
    for path in ("all_gather", "ring", "local_only", "unweighted"):
        wrong[path] = [
            i for i, (actual, ref) in enumerate(zip(result[path], result["dense"], strict=True))
            if not isclose(actual, ref, rel_tol=0, abs_tol=1e-10)
        ]
    checks = {
        "dense_matches_all_gather": not wrong["all_gather"],
        "dense_matches_ring": not wrong["ring"],
        "causal_pair_count": sum(r["visible_pairs"] for r in summaries) == tokens * (tokens + 1) // 2,
        "probe_exact_cover": sorted(
            j for step in result["probe_trace"] for j in step["visible"]
        ) == list(range(query + 1)),
        "ring_conservation": (
            sum(r["send_kv_rows"] for r in summaries)
            == sum(r["recv_kv_rows"] for r in summaries) == (ranks - 1) * tokens
        ),
    }
    return _round_report({
        "schema_version": 1,
        "scope": "CPU scalar causal attention simulation, logical KV rows, no device timing.",
        "input": {"tokens": tokens, "ranks": ranks, "probe": query,
                  "q": 1, "exp_k": weights, "v": values},
        **result, "mismatch_rows": wrong, "checks": checks,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=6)
    parser.add_argument("--ranks", type=int, default=3)
    parser.add_argument("--query", type=int, help="global row to trace (default: min(4, tokens-1))")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        report = run_lab(args.tokens, args.ranks, args.query)
    except ValueError as exc:
        parser.error(str(exc))
    if not all(report["checks"].values()):
        raise RuntimeError(report["checks"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    i = report["input"]["probe"]
    print("Query", i, "KV order", [s["kv_owner"] for s in report["probe_trace"]])
    for name in ("dense", "all_gather", "ring", "local_only", "unweighted"):
        print(name, report[name][i])
    print("Visible pairs by rank", [r["visible_pairs"] for r in report["ranks"]])
    print("Checks passed. Report:", args.output)


if __name__ == "__main__":
    main()
