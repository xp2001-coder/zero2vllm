"""Reproduce speculative cache rollback, fixed buffers and stale completion events."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.speculative_cache import PREFIX, cancel_and_reuse, predict, run_round


DEFAULT_OUTPUT = ROOT / ".local/runs/part-10-speculation/08-speculative-cache/summary.json"


def run_lab(block_size=4):
    cases = {f"verify_{v}": run_round(verified=v, block_size=block_size) for v in range(4)}
    cases["reject_first"] = run_round([2, 1, 0], block_size=block_size)
    cases["accept_all"] = run_round([1, 3, 7], block_size=block_size)
    cases["stop_at_3"] = run_round([1, 3, 7], block_size=block_size, stop_id=3)
    reuse = cancel_and_reuse(block_size)

    running = [case for case in cases.values() if not case["stopped"]]
    next_rows = [case["resume"] for case in running]
    reference = list(PREFIX)
    for _ in range(6):
        reference.append(predict(reference))
    outputs = reference[len(PREFIX) + 1:]
    example = cases["verify_3"]["resume"]
    stop = cases["stop_at_3"]
    checks = {
        "greedy_ids": all(r["output_ids"] == outputs[:len(r["output_ids"])] for r in cases.values()),
        "block_capacity": all(
            r["capacity"] % block_size == 0
            and r["written_length"] <= r["reserved_length"] <= r["capacity"]
            and r["capacity"] - r["reserved_length"] < block_size for r in cases.values()
        ),
        "visible_prefix": all(
            r["written_length"] == len(PREFIX) + 1 + r["verified"]
            and r["valid_length"] == len(PREFIX) + 1 + r["accepted_before_stop"]
            and r["resume"]["write_at"] == r["context_length"] - 1 == r["valid_length"]
            for r in running
        ),
        "stale_tail_invisible": all(
            r["reference_next_id"] == r["cleared_next_id"] == r["next_id"] for r in next_rows
        ),
        "no_rewind_diverges": example["next_id"] == 7 and example["no_rewind_next_id"] == 0,
        "stop_releases_owner": (
            stop["output_ids"] == [1, 3] and stop["valid_length"] == 0 and stop["resume"] is None
        ),
        "buffer_reuse": (
            reuse["buffer_after_reuse"] == [5, 1, 5, 6] and reuse["new_rows"] == [5, 1]
            and not reuse["late_rollback_applied"] and reuse["valid_after_callback"] == 9
            and reuse["next_id"] == reuse["reference_next_id"] != reuse["unguarded_next_id"]
        ),
    }
    return {
        "schema_version": 1,
        "scope": "CPU token-slot simulation only. No model, CUDA graph, vLLM or device timing.",
        "prefix": list(PREFIX), "anchor": predict(PREFIX), "block_size": block_size,
        "reference_after_anchor": outputs, "cases": cases, "cancel_and_reuse": reuse,
        "checks": checks, "passed": all(checks.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-size", type=int, default=4, help="positions per toy cache block")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not 1 <= args.block_size <= 128:
        parser.error("choose a block size from 1 to 128")
    report = run_lab(args.block_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("case           cap  V  A  written  valid  context  next  no_rewind")
    for name, r in report["cases"].items():
        next_row = r["resume"] or {}
        print(f"{name:14} {r['capacity']:3} {r['verified']:2} {r['accepted_before_stop']:2}"
              f" {r['written_length']:8} {r['valid_length']:6} {r['context_length']:8}"
              f" {next_row.get('next_id', '-'):>5} {next_row.get('no_rewind_next_id', '-'):>10}")
    reuse = report["cancel_and_reuse"]
    print(f"reuse: next={reuse['next_id']}, unguarded={reuse['unguarded_next_id']}")
    print(f"Checks passed: {report['passed']}. Report: {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
