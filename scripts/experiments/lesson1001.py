"""Exercise exact rejection sampling and fixed CPU speculative traces."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

from scripts.common import ROOT
from zero2vllm.reference.speculation import generate, one_token_law, verify_drafts


DEFAULT_OUTPUT = ROOT / ".local/runs/part-10-speculation/01-rejection-sampling/summary.json"
VOCABULARY = ("A", "B", "C")
TARGET = {
    (): (0.5, 0.375, 0.125),
    (0,): (0.125, 0.625, 0.25),
    (1,): (0.25, 0.125, 0.625),
    (2,): (0.5, 0.25, 0.25),
    (0, 1): (0, 0.25, 0.75),
}
DRAFT = {
    (): (0.75, 0.25, 0),
    (0,): (0.125, 0.75, 0.125),
    (1,): (0.5, 0.25, 0.25),
    (2,): (0.25, 0.25, 0.5),
}


def target_model(context):
    return TARGET.get(context, TARGET[()])


def draft_model(context):
    return DRAFT.get(context, DRAFT[()])


class FixedDraws:
    def __init__(self, *values):
        self.values = iter(values)

    def random(self):
        return next(self.values)


def _fixed_trace(draws, **limits):
    draft_ids = [0, 1]
    q_rows = [DRAFT[()], DRAFT[(0,)]]
    p_rows = [TARGET[()], TARGET[(0,)], TARGET[(0, 1)]]
    return {
        "uniform_draws": list(draws),
        **verify_drafts(draft_ids, q_rows, p_rows, FixedDraws(*draws), **limits),
    }


def _empirical_joint(trials, seed):
    pairs = [(first, second) for first in range(len(VOCABULARY)) for second in range(len(VOCABULARY))]
    expected = [TARGET[()][first] * TARGET[(first,)][second] for first, second in pairs]
    runs = {}
    for name, model in (("target_only", None), ("speculative", draft_model)):
        rng = random.Random(seed)
        counts = Counter()
        for _ in range(trials):
            output = generate(target_model, model, max_new_tokens=2, draft_length=2, seed=rng.getrandbits(64))
            counts[tuple(output["new_token_ids"])] += 1
        frequencies = [counts[pair] / trials for pair in pairs]
        total_variation = math.fsum(abs(x - y) for x, y in zip(expected, frequencies, strict=True)) / 2
        runs[name] = {"counts": [counts[pair] for pair in pairs], "probabilities": frequencies,
                      "total_variation_to_target": total_variation}
    return {"trials_per_method": trials, "seed": seed, "token_id_pairs": pairs,
            "exact_target_probabilities": expected, "runs": runs}


def _greedy_draft_model(context):
    return (0, 0, 1) if context == (0,) else draft_model(context)


def run_lab(trials=10000, seed=2026):
    if type(trials) is not int or not 1 <= trials <= 100000:
        raise ValueError("trials must be an integer in [1, 100000]")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    law = one_token_law(TARGET[()], DRAFT[()])
    wrong = [a + law["reject_probability"] * p for a, p in zip(law["accepted_mass"], TARGET[()], strict=True)]
    one_token = {"target_probabilities": TARGET[()], "draft_probabilities": DRAFT[()],
                 **law, "incorrect_target_resample_probabilities": wrong}
    fixed_cases = {
        "first_rejection": _fixed_trace((0.9, 0.8)),
        "second_rejection": _fixed_trace((0.3, 0.95, 0.6)),
        "all_accepted": _fixed_trace((0.3, 0.75, 0.8)),
        "accepted_eos": _fixed_trace((0.3, 0.75), eos_token_id=1),
        "fallback_eos": _fixed_trace((0.9, 0.8), eos_token_id=2),
        "remaining_budget": _fixed_trace((0.3,), max_tokens=1),
    }
    greedy_target = generate(target_model, max_new_tokens=6, seed=seed, greedy=True)
    greedy_spec = generate(target_model, _greedy_draft_model, max_new_tokens=6, seed=seed, greedy=True)
    expected_fixed = ([2], [0, 2], [0, 1, 2], [0, 1], [2], [0])
    verification = {
        "one_token_law_matches_target": tuple(law["output_probabilities"]) == TARGET[()],
        "fixed_cases_match": tuple(row["new_token_ids"] for row in fixed_cases.values()) == expected_fixed,
        "greedy_matches_target": greedy_spec["new_token_ids"] == greedy_target["new_token_ids"],
    }
    verification["passed"] = all(verification.values())
    return {
        "schema_version": 1,
        "scope": "CPU reference with made-up categorical distributions. No engine or GPU timing.",
        "vocabulary": VOCABULARY,
        "one_token": one_token,
        "fixed_block": {
            "draft_token_ids": [0, 1],
            "target_rows": [TARGET[()], TARGET[(0,)], TARGET[(0, 1)]],
            "draft_rows": [DRAFT[()], DRAFT[(0,)]],
            "cases": fixed_cases,
        },
        "boundary_laws": {
            "identical_distributions": one_token_law(TARGET[()], TARGET[()]),
            "disjoint_support": one_token_law((1, 0, 0), (0, 1, 0)),
        },
        "greedy": {"target_only": greedy_target, "speculative": greedy_spec},
        "two_token_joint": _empirical_joint(trials, seed),
        "verification": verification,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    try:
        report = run_lab(trials=args.trials, seed=args.seed)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(f"Speculative sampling report: {args.output}")
    return 0 if report["verification"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
