"""Sweep draft length on deterministic greedy traces and model decode cost and KV residency."""

import argparse
from functools import partial
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.draft_budget import estimate_decode_cost, model_residency, summarize_generation
from zero2vllm.reference.speculation import generate


DEFAULT_OUTPUT = ROOT / ".local/runs/part-10-speculation/03-draft-model/summary.json"
PREFIX = (0, 1)
OUTPUT_BUDGET = 24
VOCABULARY_SIZE = 4
DRAFT_CAPS = (1, 2, 4, 8)
SEED = 7
PROFILES = {
    "aligned": {"period": 5, "mismatch_residues": (4,)},
    "mismatched": {"period": 4, "mismatch_residues": (0, 1, 3)},
}
DEFAULT_COST_MS = {"round_ms": 3.0, "draft_token_ms": 0.4, "target_row_ms": 0.8}
TARGET_GEOMETRY = {"parameters": 8_000_000_000, "layers": 36, "kv_heads": 8, "head_dim": 128}
DRAFT_GEOMETRY = {"parameters": 600_000_000, "layers": 28, "kv_heads": 8, "head_dim": 128}
SHARED_GEOMETRY = {
    "weight_element_bytes": 2, "kv_element_bytes": 2, "committed_tokens": 4_095,
    "block_size": 16, "sequences": 4,
}


def _row(context, *, period=1, mismatch_residues=()):
    output_index = len(context) - len(PREFIX)
    wrong = int(output_index % period in mismatch_residues)
    token = (output_index + wrong) % VOCABULARY_SIZE
    return tuple(float(i == token) for i in range(VOCABULARY_SIZE))


def _run(draft=None, *, draft_cap=1, cost_ms):
    target_callback_evaluations = 0

    def target(context):
        nonlocal target_callback_evaluations
        target_callback_evaluations += 1
        return _row(context)

    trace = generate(target, draft, prefix=PREFIX, max_new_tokens=OUTPUT_BUDGET,
                     draft_length=draft_cap, seed=SEED, greedy=True)
    counts = summarize_generation(trace)
    return {"new_token_ids": trace["new_token_ids"], "counts": counts,
            "target_callback_evaluations": target_callback_evaluations,
            "cost": estimate_decode_cost(counts, **cost_ms)}


def _residency_sweep():
    baseline = model_residency(**TARGET_GEOMETRY, **SHARED_GEOMETRY, lookahead_tokens=0)
    variants = []
    for cap in DRAFT_CAPS:
        target = model_residency(**TARGET_GEOMETRY, **SHARED_GEOMETRY, lookahead_tokens=cap)
        draft = model_residency(**DRAFT_GEOMETRY, **SHARED_GEOMETRY, lookahead_tokens=cap)
        total = target["total_bytes"] + draft["total_bytes"]
        variants.append({"draft_cap": cap, "target": target, "draft": draft, "total_bytes": total,
                         "incremental_bytes": total - baseline["total_bytes"]})
    return {"baseline": baseline, "paired": variants}


def _verify_counts(counts):
    return (
        counts["target_rows"] == counts["target_rounds"] + counts["proposed"]
        and counts["proposed"] == counts["reached"] + counts["unchecked"]
        and counts["reached"] == counts["accepted"] + counts["rejected"]
        and counts["fallbacks"] == counts["rejected"]
        and counts["committed"] == counts["accepted"] + counts["fallbacks"] + counts["bonuses"]
        and all(counts[name] == sum(position[name] for position in counts["positions"])
                for name in ("proposed", "reached", "accepted"))
    )


def run_lab(*, round_ms=DEFAULT_COST_MS["round_ms"], draft_token_ms=DEFAULT_COST_MS["draft_token_ms"],
            target_row_ms=DEFAULT_COST_MS["target_row_ms"]):
    cost_ms = {"round_ms": round_ms, "draft_token_ms": draft_token_ms, "target_row_ms": target_row_ms}
    baseline = _run(cost_ms=cost_ms)
    baseline_total_ms = baseline["cost"]["total_ms"]
    variants = []
    for profile, rule in PROFILES.items():
        draft = partial(_row, **rule)
        for cap in DRAFT_CAPS:
            result = _run(draft, draft_cap=cap, cost_ms=cost_ms)
            total_ms = result["cost"]["total_ms"]
            variants.append({
                "profile": profile,
                "draft_cap": cap,
                **result,
                "same_tokens_as_target_only": result["new_token_ids"] == baseline["new_token_ids"],
                "modeled_speedup_vs_target_only": baseline_total_ms / total_ms if total_ms else None,
            })
    verification = {
        "all_greedy_runs_match_target_only": all(run["same_tokens_as_target_only"] for run in variants),
        "round_work_balances": all(_verify_counts(run["counts"]) for run in variants),
        "target_callbacks_match_scored_rows": all(
            run["target_callback_evaluations"] == run["counts"]["target_rows"]
            for run in [baseline, *variants]
        ),
    }
    verification["passed"] = all(verification.values())
    return {
        "schema_version": 1,
        "scope": "Fixed CPU greedy traces. Rounds group sequentially evaluated target rows. "
                 "Time coefficients and BF16 weight/KV residency are modeled inputs. "
                 "No hardware timings or device allocation are collected.",
        "config": {"prefix_token_ids": PREFIX, "output_budget": OUTPUT_BUDGET,
                   "vocabulary_size": VOCABULARY_SIZE, "draft_caps": DRAFT_CAPS, "seed": SEED,
                   "profile_rules": PROFILES, "assumed_cost_ms": cost_ms},
        "target_only": baseline,
        "variants": variants,
        "modeled_residency_bytes": _residency_sweep(),
        "verification": verification,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--round-ms", type=float, default=DEFAULT_COST_MS["round_ms"])
    parser.add_argument("--draft-token-ms", type=float, default=DEFAULT_COST_MS["draft_token_ms"])
    parser.add_argument("--target-row-ms", type=float, default=DEFAULT_COST_MS["target_row_ms"])
    args = parser.parse_args(argv)
    try:
        report = run_lab(round_ms=args.round_ms, draft_token_ms=args.draft_token_ms,
                         target_row_ms=args.target_row_ms)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(f"Draft budget report: {args.output}")
    return 0 if report["verification"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
