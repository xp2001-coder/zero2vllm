"""Audit a documented subset of v0.34.0 guards and replay full-batch arrivals."""
from dataclasses import asdict, dataclass, replace
from heapq import heapify, heappop, heappush
from math import ceil


@dataclass(frozen=True)
class Plan:
    asynchronous: str = "auto"
    executor_async: bool = True
    graph: str = "FULL"
    spec: str = "off"
    pp: int = 1
    lora: bool = False
    eager: bool = False
    pooling: bool = False


def audit(plan):
    """Only the represented guards are evaluated. A clear row still needs a test."""
    if plan.asynchronous not in ("on", "off", "auto") or plan.pp < 1:
        raise ValueError("unknown scheduling mode or invalid PP")
    if plan.spec not in ("off", "fixed", "dspark_adaptive") or plan.graph not in (
        "NONE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE", "PIECEWISE"
    ):
        raise ValueError("unknown speculative or graph mode")
    denied = []
    changes = []
    enabled = plan.asynchronous != "off"
    if plan.asynchronous == "on" and not plan.executor_async:
        denied.append("executor lacks async")
    elif plan.asynchronous == "auto" and (plan.pooling or not plan.executor_async):
        enabled = False
        changes.append("auto disables async for pooling or unsupported executor")
    graph = plan.graph
    if plan.pooling and graph.startswith("FULL"):
        graph = "PIECEWISE"
        changes.append("pooling drops full graph")
    if plan.eager and graph != "NONE":
        graph = "NONE"
        changes.append("eager disables graphs")
    if plan.spec == "dspark_adaptive":
        if plan.lora:
            denied.append("adaptive verification with LoRA")
        if not graph.startswith("FULL"):
            denied.append("adaptive verification needs full graphs")
        if plan.pp > 1:
            denied.append("adaptive verification with PP")
    state = "reject" if denied else "fallback" if changes else "verify"
    return {"requested": asdict(plan), "state": state, "blocked": denied,
            "changes": changes, "async_candidate": enabled, "graph_candidate": graph,
            "concurrency_if_valid": None if denied else plan.pp + int(enabled)}


def matrix():
    base = Plan()
    adaptive = replace(base, asynchronous="on", spec="dspark_adaptive")
    rows = {
        "baseline": base,
        "explicit": replace(base, asynchronous="on", executor_async=False),
        "auto": replace(base, executor_async=False),
        "pool": replace(base, pooling=True),
        "fixed": replace(base, asynchronous="on", spec="fixed", pp=2, lora=True),
        "adaptive": adaptive,
        "adapter": replace(adaptive, lora=True),
        "pipeline": replace(adaptive, pp=2),
        "partial_graph": replace(adaptive, graph="PIECEWISE"),
        "eager": replace(adaptive, eager=True),
        "sync": replace(base, asynchronous="off", pp=2),
    }
    return {key: audit(row) for key, row in rows.items()}


def replay(gpus, prefill_gpus, batch, period, transfer, batches=12):
    """Each resource takes a whole batch. Ready batches are served in order."""
    if min(gpus, batch, period, transfer, batches) < 1 or not 0 <= prefill_gpus < gpus:
        raise ValueError("positive capacities and a valid split required")
    p, d = 6 + 2 * batch, 12 + 5 * batch
    stages = ([("prefill", prefill_gpus, p), ("link", 1, transfer),
               ("decode", gpus - prefill_gpus, d)] if prefill_gpus
              else [("colocated", gpus, p + d)])
    rates = {name: 1000 * count * batch / duration for name, count, duration in stages}
    pools = {name: [(0, i) for i in range(count)] for name, count, _ in stages}
    for pool in pools.values():
        heapify(pool)
    trace = []
    for i in range(batches):
        arrival = ready = i * period
        events = []
        for name, _, duration in stages:
            free, worker = heappop(pools[name])
            start = max(ready, free)
            events.append({"stage": name, "worker": worker, "wait": start - ready,
                           "start": start, "end": start + duration})
            ready = start + duration
            heappush(pools[name], (ready, worker))
        trace.append({"arrival": arrival, "events": events, "latency": ready - arrival})
    latencies = sorted(t["latency"] for t in trace)
    summary = {"prefill_gpus": prefill_gpus, "capacity_rps": round(min(rates.values()), 3),
               "bottleneck": min(rates, key=rates.get),
               "p95_ms": latencies[ceil(.95 * batches) - 1],
               "last_wait_ms": sum(e["wait"] for e in trace[-1]["events"])}
    return {"stage_rps": {k: round(v, 3) for k, v in rates.items()},
            "summary": summary, "trace": trace}


def run_lab(gpus=4, batch=4, period=12, transfer=10):
    if not 2 <= gpus <= 32 or not 1 <= batch <= 256 or not 1 <= min(period, transfer):
        raise ValueError("gpus 2..32, batch 1..256, period and transfer positive")
    cases = matrix()
    runs = [replay(gpus, p, batch, period, transfer) for p in range(gpus)]
    return {"version": "v0.34.0", "evidence": "subset of source guards; synthetic queue",
            "gpus": gpus, "batch": batch, "period_ms": period, "transfer_ms": transfer,
            "matrix": cases, "runs": runs, "summary": {
                "decisions": {k: row["state"] for k, row in cases.items()},
                "arrival_rps": round(1000 * batch / period, 3),
                "layouts": [r["summary"] for r in runs]}}
