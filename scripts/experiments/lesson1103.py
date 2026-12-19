"""Compare layer cuts and trace dependent or independent forward microbatches."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.pipeline_parallel import Pipeline, simulate


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/03-pipeline/summary.json"


def run_lab(model=Pipeline(), microbatches=4, streams=None, split=None):
    if type(microbatches) is not int or microbatches < 1:
        raise ValueError("microbatches must be a positive integer")
    if model.pp * microbatches > 4096 or model.layers > 4096:
        raise ValueError("report limit: at most 4096 stage intervals and 4096 layers")
    if streams is None:
        streams = microbatches

    cases = {"default": model.default_counts(), "balanced": model.balanced_counts()}
    if split is not None:
        cases["custom"] = split
    results = {}
    checks = {}
    work = model.layers + model.embed + model.head + (model.pp - 1) * model.send
    for label, counts in cases.items():
        plan = model.plan(counts)
        costs = plan["stage_ticks"]
        trace = simulate(costs, microbatches, streams)
        results[label] = {**plan, **trace}
        first, *rest = trace["completion_ticks"]
        checks[label + "_work"] = first == sum(costs) == work
        checks[label + "_idle"] = (
            sum(trace["idle_by_stage"]) == model.pp * trace["makespan"] - microbatches * work
        )
        if streams >= microbatches:
            checks[label + "_cadence"] = all(
                end == work + j * max(costs) for j, end in enumerate(rest, start=1)
            )
        else:
            checks[label + "_feedback"] = all(
                trace["timeline"][0][j][0] >= trace["completion_ticks"][j - streams]
                for j in range(streams, microbatches)
            )
    best = max(results["balanced"]["stage_ticks"])
    fixed = model.overheads()
    checks["optimal_peak"] = (
        all(value < best for value in fixed)
        and (min(best - 1 - value for value in fixed) < 1
             or sum(best - 1 - value for value in fixed) < model.layers)
    )
    return {
        "schema_version": 1,
        "scope": "Simulated FIFO forward passes, one tick per layer. No device timing.",
        "inputs": {**asdict(model), "microbatches": microbatches, "streams": streams},
        "plans": results,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in asdict(Pipeline()).items():
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--streams", type=int, help="independent chains (default: one per batch)")
    parser.add_argument("--split", type=int, nargs="+", help="extra plan: layer counts in PP order")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        model = Pipeline(args.layers, args.pp, args.embed, args.head, args.send)
        result = run_lab(model, args.microbatches, args.streams, args.split)
    except ValueError as exc:
        parser.error(str(exc))
    if not all(result["checks"].values()):
        raise RuntimeError(result["checks"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    for name, plan in result["plans"].items():
        print(name, "layers", plan["counts"], "ticks", plan["stage_ticks"])
        for i, row in enumerate(plan["timeline"]):
            print("  PP", i, " ".join(f"[{a},{b})" for a, b in row))
        print("  done", plan["completion_ticks"], "span", plan["makespan"],
              "idle", format(plan["idle_fraction"], ".2%"))
    print("Checks passed. Report:", args.output)


if __name__ == "__main__":
    main()
