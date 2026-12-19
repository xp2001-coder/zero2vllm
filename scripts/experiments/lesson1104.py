"""Compare routing, queue delay and replica scaling on a fixed arrival trace."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.data_parallel import POLICIES, simulate, snapshot_score


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/04-data-parallelism/summary.json"
DEFAULT_SERVICE = (8, 2) * 4


def run_lab(service=DEFAULT_SERVICE, dp=2, gap=0, local_size=None):
    if type(dp) is not int or not 1 <= dp <= 256:
        raise ValueError("this report requires 1 <= dp <= 256")
    results = {
        policy: simulate(service, dp, policy, gap=gap, local_size=local_size)
        for policy in POLICIES
    }
    # Keep a global pool for the scaling sweep even in the restricted-pool lab.
    scale_out = []
    for replicas in (1, 2, 4, 8):
        trial = simulate(service, replicas, "least_work", gap=gap)
        span = trial["span_ticks"]
        if replicas == 1:
            baseline = span
        scale_out.append({
            "dp": replicas, "span_ticks": span,
            "requests_per_tick": trial["requests_per_tick"],
            "speedup": baseline / span, "efficiency": baseline / (span * replicas),
        })

    size = dp if local_size is None else local_size
    total = sum(service)
    checks = {
        "conserved_work": all(sum(r["busy_ticks"]) == total for r in results.values()),
        "one_assignment_per_request": all(
            [row["request"] for row in r["trace"]] == list(range(len(service)))
            for r in results.values()
        ),
        "within_pool": all(
            row["rank"] // size == row["request"] % (dp // size)
            for r in results.values() for row in r["trace"]
        ),
        "span_bounds": all(
            r["span_ticks"] * dp >= total
            and r["span_ticks"] >= max(i * gap + s for i, s in enumerate(service))
            for r in results.values()
        ),
    }
    # An independent, static example. These scores do not drive simulate().
    snapshots = [
        dict(waiting=1, running=1, kv_usage=0.875, inflight=1, clients=2),
        dict(waiting=0, running=3, kv_usage=0.5, inflight=2, clients=2),
    ]
    return {
        "schema_version": 1,
        "scope": "Synthetic dense FCFS queues in logical ticks. No batching or device timing.",
        "input": {"service": list(service), "gap": gap, "dp": dp, "local_size": size},
        "policies": results,
        "global_least_work": scale_out,
        "fixed_snapshot": [{**s, "score": snapshot_score(**s)} for s in snapshots],
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dp", type=int, default=2, help="total replica count")
    parser.add_argument("--local-size", type=int, help="replicas per node, defaults to all")
    parser.add_argument("--service", type=int, nargs="+", default=DEFAULT_SERVICE,
                        help="positive service ticks in arrival order")
    parser.add_argument("--gap", type=int, default=0, help="ticks between arrivals")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        report = run_lab(args.service, args.dp, args.gap, args.local_size)
    except ValueError as exc:
        parser.error(str(exc))
    if not all(report["checks"].values()):
        raise RuntimeError(report["checks"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    for policy, result in report["policies"].items():
        print(policy, "busy", result["busy_ticks"], "span", result["span_ticks"],
              "mean_wait", result["mean_wait"], "p95_wait", result["p95_wait"],
              "req/tick", round(result["requests_per_tick"], 4))
    print("Global least_work (DP, span):",
          [(row["dp"], row["span_ticks"]) for row in report["global_least_work"]])
    print("Fixed scores:", [s["score"] for s in report["fixed_snapshot"]])
    print("Checks passed. Report:", args.output)


if __name__ == "__main__":
    main()
