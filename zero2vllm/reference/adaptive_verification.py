"""Toy decode queue with two distinct controls: how much to draft and how much to score."""

from itertools import accumulate
from operator import mul
import random

from .metrics import percentile


POLICIES = ("target_only", "fixed_7", "dynamic", "adaptive")
EASY = (0.95,) * 7
HARD = (0.90, 0.80, 0.50, 0.40, 0.30, 0.20, 0.10)
CAPACITY = 8
STEP_US, DRAFT_US, ROW_US = 2800, 80, 190


def _probability(p):
    return type(p) in (int, float) and 0 <= p <= 1


def prefix_scores(conditional):
    """Estimated probability of accepting positions 1 through j, for each j."""
    conditional = tuple(conditional)
    if not all(_probability(p) for p in conditional):
        raise ValueError("conditional probabilities must be in [0, 1]")
    return list(accumulate(conditional, mul))


def draft_limit(policy, batch_size):
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    if type(batch_size) is not int or not 1 <= batch_size <= CAPACITY:
        raise ValueError("batch size must be in [1, 8]")
    if policy == "target_only":
        return 0
    if policy == "dynamic":
        return 7 if batch_size <= 2 else 3 if batch_size <= 5 else 1
    return 7


def greedy_step(anchor, conditional, draws, *, policy, batch_size, remaining, threshold=0.5):
    """The target alternates bits. An inaccurate draft repeats the previous bit."""
    if type(anchor) is not int or anchor not in (0, 1):
        raise ValueError("expected a binary anchor")
    if type(remaining) is not int or remaining < 1:
        raise ValueError("each round needs space for one target token")
    if not _probability(threshold):
        raise ValueError("threshold must be in [0, 1]")
    d = min(draft_limit(policy, batch_size), remaining - 1)
    if len(conditional) < d or len(draws) < d:
        raise ValueError("missing conditional probabilities or draft draws")
    scores = prefix_scores(conditional[:d])
    drafts = []
    previous = anchor
    for p, u in zip(conditional[:d], draws[:d], strict=True):
        if not _probability(u) or u == 1:
            raise ValueError("draws must be in [0, 1)")
        previous = 1 - previous if u < p else previous
        drafts.append(previous)

    # Count the entire proposal above even when the target sees only its prefix.
    v = sum(score >= threshold for score in scores) if policy == "adaptive" else d
    targets = [1 - x for x in [anchor, *drafts[:v]]]
    accepted = next((i for i in range(v) if drafts[i] != targets[i]), v)
    return {
        "draft_ids": drafts, "verified": v, "target_choices": targets,
        "accepted": accepted, "output_ids": drafts[:accepted] + [targets[accepted]],
    }


def simulate(policy, qps, *, requests=128, output_tokens=32, seed=1007, threshold=0.5):
    """Admit in arrival order at step boundaries and drain every request to completion."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    for name, value in (("qps", qps), ("requests", requests), ("output_tokens", output_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    arrivals = [round(i * 1_000_000 / qps) for i in range(requests)]
    rng = random.Random(seed)
    # Index by (request, committed length, candidate offset), independently of batching.
    draws = [[[rng.random() for _ in range(7)] for _ in range(output_tokens)] for _ in arrivals]
    outputs = [[] for _ in arrivals]
    waits, latencies, active = [], [], []
    next_request = now = steps = rounds = drafted = verified = accepted = 0
    batch_hist = [0] * CAPACITY
    while active or next_request < requests:
        if not active:
            now = max(now, arrivals[next_request])
        while (len(active) < CAPACITY and next_request < requests
               and arrivals[next_request] <= now):
            waits.append(now - arrivals[next_request])
            active.append(next_request)
            next_request += 1

        steps += 1
        batch_hist[len(active) - 1] += 1
        cost = STEP_US
        for i in active:
            ids = outputs[i]
            step = greedy_step(
                ids[-1] if ids else 0, EASY if i % 2 == 0 else HARD, draws[i][len(ids)],
                policy=policy, batch_size=len(active), remaining=output_tokens - len(ids),
                threshold=threshold,
            )
            d, v = len(step["draft_ids"]), step["verified"]
            cost += d * DRAFT_US + (v + 1) * ROW_US
            drafted += d
            verified += v
            accepted += step["accepted"]
            rounds += 1
            ids.extend(step["output_ids"])
        now += cost
        continuing = []
        for i in active:
            if len(outputs[i]) == output_tokens:
                latencies.append(now - arrivals[i])
            else:
                continuing.append(i)
        active = continuing

    target = [(j + 1) % 2 for j in range(output_tokens)]
    return {
        "policy": policy, "qps": qps, "steps": steps, "batch_histogram_1_to_8": batch_hist,
        "request_rounds": rounds, "drafted": drafted, "verified": verified, "accepted": accepted,
        "target_rows": verified + rounds, "output_tokens": sum(map(len, outputs)),
        "mean_drafted": round(drafted / rounds, 3), "mean_verified": round(verified / rounds, 3),
        "queue_p95_ms": round(percentile(waits, 0.95) / 1000, 3),
        "latency_p95_ms": round(percentile(latencies, 0.95) / 1000, 3),
        "latency_p99_ms": round(percentile(latencies, 0.99) / 1000, 3),
        "all_ids_match": all(ids == target for ids in outputs),
    }
