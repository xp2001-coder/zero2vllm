"""Logical queues for lesson 11.4. One non-preemptive server per dense replica."""

from collections import deque
from math import ceil
from typing import Sequence


POLICIES = ("round_robin", "least_requests", "least_work")


def _nonnegative(name, n):
    if type(n) is not int or n < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _positive(name, n):
    if type(n) is not int or n < 1:
        raise ValueError(f"{name} must be a positive integer")


def snapshot_score(waiting, running, kv_usage, inflight, clients=1):
    """Arithmetic only for vLLM v0.34.0's default online DP selection branch."""
    for name, n in (("waiting", waiting), ("running", running), ("inflight", inflight)):
        _nonnegative(name, n)
    _positive("clients", clients)
    if type(kv_usage) not in (int, float) or not 0 <= kv_usage <= 1:
        raise ValueError("kv_usage must be a fraction in [0, 1]")
    floor = max(waiting + running, clients * inflight)
    return floor + waiting * 6.0 * max(0.0, kv_usage - 0.5)


def simulate(
    service: Sequence[int], dp: int, policy: str, *, gap: int = 0,
    local_size: int | None = None,
):
    """Dispatch request i at tick i * gap. Ties rotate in each candidate pool.

    A restricted pool models an upstream router cycling over equal-size nodes.
    least_work sees exact residual service of already assigned jobs. No policy
    uses future arrivals or the service demand of the request being routed.
    """
    _positive("dp", dp)
    _nonnegative("gap", gap)
    if not service:
        raise ValueError("service cannot be empty")
    for ticks in service:
        _positive("service ticks", ticks)
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    if local_size is None:
        local_size = dp
    _positive("local_size", local_size)
    if dp % local_size:
        raise ValueError("local_size must divide dp")
    nodes = dp // local_size
    # Per replica, store unfinished requests in FCFS order by finish time.
    pending = [deque() for _ in range(dp)]
    busy = [0] * dp
    counts = [0] * dp
    trace = []

    for i, ticks in enumerate(service):
        arrival = i * gap
        base = i % nodes * local_size
        # Each node sees one new request per pass through all nodes.
        offset = (i // nodes) % local_size
        candidates = [base + (offset + j) % local_size for j in range(local_size)]
        for rank in candidates:
            queue = pending[rank]
            while queue and queue[0] <= arrival:
                queue.popleft()

        def next_start(rank):
            return pending[rank][-1] if pending[rank] else arrival

        if policy == "round_robin":
            chosen = candidates[0]
        elif policy == "least_requests":
            chosen = min(candidates, key=lambda r: len(pending[r]))
        else:
            chosen = min(candidates, key=next_start)

        start = next_start(chosen)
        finish = start + ticks
        trace.append({
            "request": i, "arrival": arrival, "rank": chosen,
            "inflight_before": len(pending[chosen]), "start": start,
            "finish": finish, "wait": start - arrival,
        })
        pending[chosen].append(finish)
        busy[chosen] += ticks
        counts[chosen] += 1

    span = max(row["finish"] for row in trace)  # First arrival is at zero.
    waits = sorted(row["wait"] for row in trace)
    n = len(trace)
    return {
        "counts": counts,
        "busy_ticks": busy,
        "span_ticks": span,
        "requests_per_tick": n / span,
        "mean_wait": sum(waits) / n,
        "p95_wait": waits[ceil(0.95 * n) - 1],
        "busy_fraction": sum(busy) / (dp * span),
        "trace": trace,
    }
