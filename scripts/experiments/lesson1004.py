"""Compare one greedy linear draft with a causal draft tree."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

from scripts.common import ROOT
from zero2vllm.reference.eagle_tree import DraftNode, tree_layout, verify_tree_greedy
from zero2vllm.reference.speculation import generate, verify_drafts


DEFAULT_OUTPUT = ROOT / ".local/runs/part-10-speculation/04-eagle-tree/summary.json"
PREFIX = (6, 7)
SYMBOLS = ("A", "B", "C", "D", "E", "F", "P", "Q")
A, B, C, D, E, F = range(6)
LINEAR = (A, C)
NODES = (
    DraftNode(A, None),
    DraftNode(B, None),
    DraftNode(C, 0),
    DraftNode(D, 0),
    DraftNode(E, 1),
)
NEXT_TOKEN = {(): B, (A,): C, (B,): E, (A, C): D, (A, D): E, (B, E): F}


def next_token(context):
    if context[:len(PREFIX)] != PREFIX:
        raise ValueError("the toy target expects the fixed prefix P Q")
    return NEXT_TOKEN.get(context[len(PREFIX):], C)


def one_hot(token_id):
    return tuple(float(index == token_id) for index in range(len(SYMBOLS)))


def target(context):
    return one_hot(next_token(context))


def run_lab():
    budget = 3
    baseline = generate(target, prefix=PREFIX, max_new_tokens=budget, greedy=True)
    linear_contexts = [PREFIX + LINEAR[:offset] for offset in range(len(LINEAR) + 1)]
    linear_trace = verify_drafts(
        LINEAR, [one_hot(token) for token in LINEAR],
        [target(context) for context in linear_contexts],
        random.Random(1004), max_tokens=budget,
    )
    layout = tree_layout(NODES, len(PREFIX))
    tree = verify_tree_greedy(next_token, NODES, prefix=PREFIX, max_tokens=budget)
    eos = verify_tree_greedy(next_token, NODES, prefix=PREFIX, max_tokens=budget, eos_token_id=E)
    limited = verify_tree_greedy(next_token, NODES, prefix=PREFIX, max_tokens=1)
    leaf = len(NODES) - 1
    correct_context = tree["target_contexts"][leaf + 1]
    tri_context = PREFIX + tuple(node.token_id for node in NODES[:leaf + 1])
    comparison = {
        "row": leaf,
        "tree_context_ids": correct_context,
        "tree_next_id": next_token(correct_context),
        "ordinary_causal_context_ids": tri_context,
        "ordinary_causal_next_id": next_token(tri_context),
    }
    output = baseline["new_token_ids"]
    checks = {
        "linear_commits_correct_prefix": linear_trace["new_token_ids"] == output[:len(linear_trace["new_token_ids"])],
        "tree_matches_target_only": tree["output_ids"] == output,
        "ordinary_causal_mask_changes_leaf_result": comparison["tree_next_id"] != comparison["ordinary_causal_next_id"],
        "eos_stops_before_bonus": eos["output_ids"] == [B, E] and eos["extra_token_id"] is None,
        "budget_stops_before_next_acceptance": limited["output_ids"] == [B] and limited["accepted_rows"] == [1],
    }
    return {
        "schema_version": 1,
        "scope": "Deterministic CPU oracle for causal ancestry and greedy commitment. "
                 "Scoring rows count contexts. No EAGLE weights or device timing.",
        "symbol_by_token_id": SYMBOLS,
        "prefix_ids": PREFIX,
        "output_budget": budget,
        "target_only": {
            "output_ids": output,
            "target_rounds": len(baseline["rounds"]),
            "target_score_rows": len(baseline["rounds"]),
        },
        "linear_one_round": {
            "target_score_rows": len(linear_contexts),
            "target_contexts": linear_contexts,
            "trace": linear_trace,
        },
        "tree_one_round": {
            "nodes": [asdict(node) for node in NODES],
            "layout": asdict(layout),
            "trace": tree,
        },
        "ordinary_causal_counterexample": comparison,
        "boundaries": {"accepted_eos": eos, "remaining_budget_one": limited},
        "checks": checks,
        "passed": all(checks.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(f"Causal draft-tree report: {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
