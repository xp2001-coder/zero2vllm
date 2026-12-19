"""Replay synthetic launch failures and compare evidence across ranks (CPU only)."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.distributed_launch import CASES, GRID, GROUPS, diagnose, simulate


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/10-launch/summary.json"


def run_lab(case="all", *, target=3, timeout=4, delay=5):
    cases = {}
    for name in CASES if case == "all" else (case,):
        events = simulate(name, target=target, timeout=timeout, delay=delay)
        cases[name] = {"diagnosis": diagnose(events), "events": events}
    return {
        "schema_version": 1,
        "scope": "Synthetic two-node MP layout, logical ticks. No workers or network.",
        "world_size": GRID.total,
        "tp_groups": [list(group) for group in GROUPS],
        "params": {"target": target, "timeout": timeout, "delay": delay},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--target", type=int, default=3, help="fault rank or its node (0..3)")
    parser.add_argument("--timeout", type=int, default=4, help="positive wait budget in ticks")
    parser.add_argument("--delay", type=int, default=5, help="extra ticks in the delay case")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = vars(parser.parse_args())
    path = args.pop("output")
    try:
        report = run_lab(**args)
    except ValueError as exc:
        parser.error(str(exc))
    for case, result in report["cases"].items():
        print(case, json.dumps(result["diagnosis"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
