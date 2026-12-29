"""Screen P/D sweep records and preserve failed trials. Offline, no model."""
import argparse
import json
from pathlib import Path
from statistics import median

from scripts.common import ROOT
from zero2vllm.reference.pd_surface import holdout, lookup, teaching_sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="sweep containing raw lesson 13.2 records")
    parser.add_argument("--dump-trials", type=Path, help="write a reusable copy of the input")
    parser.add_argument("--first-ms", type=float, default=80)
    parser.add_argument("--step-ms", type=float, default=2.5)
    parser.add_argument("--stall-ms", type=float, default=5)
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-13-disaggregation/03-surface/summary.json")
    args = parser.parse_args()
    try:
        paths = [p.resolve() for p in (args.input, args.dump_trials, args.output) if p]
        if len(paths) != len(set(paths)):
            raise ValueError("use distinct files for input, output and trial dump")
        sweep = json.loads(args.input.read_text(encoding="utf-8-sig")) if args.input else teaching_sweep()
        result = lookup(sweep, args.first_ms, args.step_ms, args.stall_ms)
        knots = {p["target_rps"]: median(t["completed_latency_ms"]["first_ms"]["p95"]
                                        for t in p["trials"])
                 for p in result["stages"]["P"]["points"] if not p["reasons"]}
        if len(knots) >= 3:
            result["prefill_holdout_ms"] = holdout(knots, sorted(knots)[len(knots) // 2])
        for path, data in ((args.output, result), (args.dump_trials, sweep)):
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                encoding="utf-8", newline="\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    for role, stage in result["stages"].items():
        print(role, "capacity (req/s)", stage["capacity_rps"])
        for p in stage["points"]:
            print(p["target_rps"], len(p["trials"]), p["reasons"] or "eligible")
    if "prefill_holdout_ms" in result:
        print("P holdout (ms)", result["prefill_holdout_ms"])


if __name__ == "__main__":
    main()
