"""Verify a routed SwiGLU in two layouts and account for timeline intervals."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.moe_kernel import EVENTS, simulate, summarize


DEFAULT_OUTPUT = ROOT / ".local/runs/part-12-moe/03-fused-moe/summary.json"


def run_lab(block=2, capacity=4, events=None):
    report = simulate(block, capacity)
    errors = report["max_abs_error"]
    if errors["aligned_vs_qdq"] or errors["batched_vs_qdq"]:
        raise RuntimeError("permuting the routes changed the output")
    trace = EVENTS if events is None else events
    return {
        "schema_version": 1,
        "scope": "CPU reference. No GPU kernels, collectives or wall-clock measurements.",
        **report,
        "timeline_source": "synthetic ticks" if events is None else "user intervals",
        "timeline": summarize(trace),
        "events": [list(event) for event in trace],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, default=2, help="rows per M tile")
    parser.add_argument("--capacity", type=int, default=4, help="slots per expert")
    parser.add_argument("--events", type=Path, help="JSON array of [category, start, end]")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        events = None
        if args.events is not None:
            if args.events.resolve() == args.output.resolve():
                raise ValueError("events and output must be different files")
            events = json.loads(args.events.read_text(encoding="utf-8-sig"))
            if not isinstance(events, list):
                raise ValueError("events file must contain a JSON array")
        report = run_lab(args.block, args.capacity, events)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("routes per expert:", report["counts"])
    print("aligned IDs:", report["aligned_ids"])
    print("aligned / batched slots:", report["aligned_slots"], report["batched_slots"])
    print("max errors:", report["max_abs_error"])
    print(report["timeline_source"], report["timeline"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
