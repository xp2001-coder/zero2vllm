"""Threshold audit and two-microbatch dependency sketch, in synthetic ticks."""


def admission(tokens, peer, prefill=False, query=1):
    if min(tokens, peer, query) < 1:
        raise ValueError("positive rank counts and query length required")
    threshold = max(512 if prefill else 32, 2 * query)
    padded = max(tokens, peer)
    return {"rank_tokens": [tokens, peer], "contains_prefill": prefill,
            "query": query, "threshold": threshold, "pad_per_rank": padded,
            "padding_total": 2 * padded - tokens - peer,
            "eligible": min(tokens, peer) >= threshold}


def sketch(comm=3, expert=5, overhead=2, serialize=False):
    """Reserve intervals on one compute lane and one communication lane."""
    if comm < 1 or expert < 1 or overhead < 0:
        raise ValueError("positive costs and nonnegative overhead required")
    free = {"compute": 0, "comm": 0}
    ready = [0, 0]
    events = []
    for name, lane, duration in (("attention", "compute", 4), ("dispatch", "comm", comm),
                                 ("expert", "compute", expert), ("combine", "comm", comm)):
        # A0 -> A1 and D0 -> D1 share lanes but not batch dependencies.
        for b in (0, 1):
            start = max(free[lane], ready[b])
            if serialize:
                start = max(start, max(free.values()))
            end = start + duration
            ready[b] = free[lane] = end
            events.append({"batch": b, "name": name, "lane": lane, "start": start, "end": end})
    events.sort(key=lambda e: e["start"])
    intersections = []
    for c in events:
        for d in events:
            if c["lane"] != "compute" or d["lane"] != "comm":
                continue
            a, b = max(c["start"], d["start"]), min(c["end"], d["end"])
            if a < b:
                intersections.append({"start": a, "end": b, "compute_batch": c["batch"],
                                      "comm_batch": d["batch"]})
    overlap = sum(e["end"] - e["start"] for e in intersections)
    baseline = sum(e["end"] - e["start"] for e in events)
    end = max(ready)
    return {"events": events, "intersections": intersections, "summary": {
        "serial_work": baseline, "intersection": overlap, "both_idle": end - baseline + overlap,
        "core_span": end, "overhead": overhead, "total": end + overhead,
        "net_saved": baseline - end - overhead}}


def run_lab(tokens=64, peer=48, query=1, comm=3, expert=5, overhead=2, prefill=False):
    gate = admission(tokens, peer, prefill, query)
    attempts = {"two_lanes": sketch(comm, expert, overhead),
                "forced_serial": sketch(comm, expert, overhead, True)}
    s = attempts["two_lanes"]["summary"]
    return {"unit": "synthetic tick", "gate": gate, "counterfactuals": attempts,
            "summary": {"eligible": gate["eligible"], "threshold": gate["threshold"],
                        "if_split": s, "selected_time": s["total"] if gate["eligible"]
                        else s["serial_work"]}}
