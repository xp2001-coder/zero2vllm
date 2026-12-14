"""Compare independent and Markov-corrected proposals on two binary targets."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.draft_budget import summarize_generation
from zero2vllm.reference.parallel_draft import greedy_round


DEFAULT_OUTPUT = ROOT / ".local/runs/part-10-speculation/06-parallel-draft/summary.json"
BASE = [[0, 4], [0, 1], [2, 0]]
BIAS = [[0, 3], [3, 0]]
OUTPUT_TOKENS = 4


def alternate(prefix):
    return 1 - prefix[-1]


def repeat(prefix):
    return prefix[-1]


def run_policy(target, anchor, transition):
    output, blocks, traces = [], [], []
    while len(output) < OUTPUT_TOKENS:
        remaining = OUTPUT_TOKENS - len(output)
        prefix = [anchor, *output]
        block = greedy_round(target, prefix, BASE[:remaining], transition, max_tokens=remaining)
        trace = block.pop("verification")
        traces.append(trace)
        blocks.append({"anchor": prefix[-1], **block, "committed_ids": trace["new_token_ids"]})
        output.extend(trace["new_token_ids"])
    counts = summarize_generation({"rounds": traces, "new_token_ids": output})
    for block, stats in zip(blocks, counts["rounds"], strict=True):
        block.update(accepted=stats["accepted"], reached=stats["reached"],
                     rejected_position=stats["rejected_position"], bonus=stats["bonus"])
    return {
        "output_ids": output, "blocks": blocks, "target_rows": counts["target_rows"],
        "target_rounds": counts["target_rounds"], "positions": counts["positions"],
    }


def compare(target, anchor):
    baseline = []
    for _ in range(OUTPUT_TOKENS):
        baseline.append(target((anchor, *baseline)))
    return {
        "anchor": anchor, "target_only_ids": baseline,
        "independent": run_policy(target, anchor, None),
        "markov": run_policy(target, anchor, BIAS),
    }


def run_lab():
    cases = {"alternate": compare(alternate, 0), "repeat": compare(repeat, 1)}
    first = cases["alternate"]["independent"]["blocks"][0]
    # Deliberately keep a matching token from a row conditioned on the rejected ID.
    wrong = first["committed_ids"] + [first["draft_ids"][2]]
    correct = cases["alternate"]["target_only_ids"][:3]
    checks = {
        "all_outputs_match_greedy": all(
            case[mode]["output_ids"] == case["target_only_ids"]
            for case in cases.values() for mode in ("independent", "markov")
        ),
        "matching_third_row_not_reached": (
            first["draft_ids"][2] == first["target_choices"][2]
            and first["rejected_position"] == 2 and first["reached"] == 2
        ),
        "skipping_rejection_changes_output": wrong != correct,
        "markov_helps_on_alternation": (
            first["accepted"] == 1 and cases["alternate"]["markov"]["blocks"][0]["accepted"] == 3
        ),
        "markov_hurts_on_repetition": (
            cases["repeat"]["independent"]["blocks"][0]["accepted"] == 2
            and cases["repeat"]["markov"]["blocks"][0]["accepted"] == 1
        ),
    }
    return {
        "schema_version": 1,
        "scope": "Fixed CPU scores and greedy choices only. No model weights or device timings.",
        "base_logits": BASE, "transition_bias": BIAS, "output_tokens": OUTPUT_TOKENS,
        "cases": cases, "counterexample": {"skipped_rejection": wrong, "target_only": correct},
        "checks": checks, "passed": all(checks.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    for name, case in report["cases"].items():
        print(f"{name}: target={case['target_only_ids']}")
        for mode in ("independent", "markov"):
            policy = case[mode]
            first = policy["blocks"][0]
            print(f"  {mode}: first={first['draft_ids']} accepted={first['accepted']} "
                  f"rounds={policy['target_rounds']} rows={policy['target_rows']}")
    print(f"Report: {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
