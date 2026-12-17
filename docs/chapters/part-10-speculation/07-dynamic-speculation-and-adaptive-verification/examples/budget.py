"""Enumerate verification budgets for two decode requests using illustrative costs."""

import argparse
from itertools import accumulate
import math
from operator import mul


ESTIMATES = ((0.90, 0.80, 0.50), (0.60, 0.50, 0.90))
UPDATED = (ESTIMATES[0], (0.95, 0.90, 0.60))


def ranking(probabilities):
    """Sort by prefix survival, then request and position for equal scores."""
    slots = []
    for request, row in enumerate(probabilities):
        if any(not 0 <= p <= 1 for p in row):
            raise ValueError("conditional probabilities must be in [0, 1]")
        for position, survival in enumerate(accumulate(row, mul), start=1):
            slots.append((survival, request, position))
    return sorted(slots, key=lambda slot: (-slot[0], slot[1], slot[2]))


def budget_table(probabilities, step_ms):
    """One anchor per request, no prefill, no EOS and enough room for a bonus."""
    scores = [score for score, _, _ in ranking(probabilities)]
    if len(step_ms) != len(scores) + 1:
        raise ValueError("supply the total step time for every budget, including 0")
    if any(not math.isfinite(ms) or ms <= 0 for ms in step_ms):
        raise ValueError("step times must be finite and positive")
    expected = accumulate(scores, initial=len(probabilities))
    return [(b, tokens, ms, 1000 * tokens / ms)
            for b, (tokens, ms) in enumerate(zip(expected, step_ms, strict=True))]


def allocate(probabilities, budget):
    slots = ranking(probabilities)
    if not 0 <= budget <= len(slots):
        raise ValueError("budget exceeds available positions")
    lengths = [0] * len(probabilities)
    for _, request, _ in slots[:budget]:
        lengths[request] += 1
    return lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--middle-ms", type=float, default=12,
                        help="illustrative full step time at 5 or 6 target rows")
    parser.add_argument("--refresh", action="store_true",
                        help="update B's estimates only after choosing the total budget")
    args = parser.parse_args()
    costs = [8, 10, 10, args.middle_ms, args.middle_ms, 16, 16]
    table = budget_table(ESTIMATES, costs)
    print("budget  rows  E[tokens]  step_ms  E[tokens]/s")
    for b, expected, ms, rate in table:
        print(f"{b:6}  {b + 2:4}  {expected:9.3f}  {ms:7.2f}  {rate:11.2f}")
    budget = max(table, key=lambda row: row[-1])[0]
    fresh = UPDATED if args.refresh else ESTIMATES
    print(f"budget={budget}, admitted [A, B]={allocate(fresh, budget)}")


if __name__ == "__main__":
    main()
