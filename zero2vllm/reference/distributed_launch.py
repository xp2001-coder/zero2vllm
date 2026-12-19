"""Offline two-node launch traces. Ticks are logical events, not elapsed seconds."""

from .parallel_groups import RankGrid


GRID = RankGrid(dp=1, pp=2, tp=2)
GROUPS = [GRID.groups(rank)["tp"] for rank in range(0, GRID.total, GRID.tp)]
CASES = ("ok", "capacity", "split", "exit", "mismatch", "transport", "stall", "delay")


def simulate(case="ok", *, target=3, timeout=4, delay=5):
    """Emit a preflight, a rendezvous and two independent rounds of TP probes.

    Each node owns one stage. The probes are scalar SUMs, not a model forward.
    Each group's first entry starts its deadline. Completion wins a tie.
    """
    if case not in CASES:
        raise ValueError(f"unknown case: {case}")
    GRID.coordinates(target)
    if type(timeout) is not int or timeout < 1:
        raise ValueError("timeout must be a positive integer")
    if type(delay) is not int or delay < 0:
        raise ValueError("delay must be a non-negative integer")

    events = []

    def log(tick, event, **fields):
        events.append({"tick": tick, "event": event, **fields})

    target_node = target // GRID.tp
    slots = [GRID.tp] * GRID.pp
    if case == "capacity":
        # Four slots in total, but the MP layout cannot borrow a remote slot.
        slots[target_node] -= 1
        slots[1 - target_node] += 1
    for node, count in enumerate(slots):
        log(0, "inventory", node=node, available=count, required=GRID.tp)
    if min(slots) < GRID.tp:
        return events

    for rank in range(GRID.total):
        node, local = divmod(rank, GRID.tp)
        endpoint = "other:29501" if case == "split" and node == target_node else "a:29501"
        log(1, "join", rank=rank, node=node, local_rank=local, endpoint=endpoint)
    if len({e["endpoint"] for e in events if e["event"] == "join"}) > 1:
        for rank in range(GRID.total):
            log(1 + timeout, "join_timeout", rank=rank)
        return events

    for rank in range(GRID.total):
        log(2, "joined", rank=rank)

    for seq, start in enumerate((3, 6)):
        for group in GROUPS:
            fault = case if seq == 1 and target in group else "ok"
            if fault == "exit":
                log(start - 1, "worker_exit", rank=target)
            entries = []
            deadline = start + timeout
            for rank in group:
                if rank == target and fault == "exit":
                    continue
                arrival = start + (delay if fault == "delay" and rank == target else 0)
                if arrival > deadline:
                    continue  # The observation stops when the first waiter times out.
                count = 2 if fault == "mismatch" and rank == target else 1
                log(arrival, "enter", rank=rank, seq=seq, op="sum",
                    dtype="int32", count=count, value=rank + 1)
                entries.append(events[-1])

            finish = max(e["tick"] for e in entries) + 1
            if fault == "transport":
                log(start + 1, "link_error", rank=target, seq=seq)
            signatures = {_signature(e) for e in entries}
            if (len(entries) == len(group) and len(signatures) == 1
                    and fault not in ("transport", "stall") and finish <= deadline):
                result = sum(e["value"] for e in entries)
                for rank in group:
                    log(finish, "done", rank=rank, seq=seq, result=result)
            else:
                for entry in entries:
                    if entry["tick"] == start and not (
                        fault == "transport" and entry["rank"] == target
                    ):
                        log(deadline, "timeout", rank=entry["rank"], seq=seq)

    return sorted(events, key=lambda e: (e["tick"], e.get("rank", -1)))


def _signature(entry):
    return entry["op"], entry["dtype"], entry["count"]


def diagnose(events):
    """Compare the trace to the two-round contract, without access to the fault label.

    Missing records indicate missing evidence. They cannot prove a worker died.
    """
    inventory = {e["node"]: e["available"] for e in events if e["event"] == "inventory"}
    if set(inventory) != set(range(GRID.pp)):
        return {"finding": "incomplete_inventory"}
    short = [n for n in sorted(inventory) if inventory[n] < GRID.tp]
    if short:
        return {"finding": "insufficient_slots", "nodes": short}

    joins = [e for e in events if e["event"] == "join"]
    expected = list(range(GRID.total))
    if sorted(e["rank"] for e in joins) != expected:
        return {"finding": "rank_inventory_mismatch"}
    for entry in joins:
        node, local = divmod(entry["rank"], GRID.tp)
        if (entry["node"], entry["local_rank"]) != (node, local):
            return {"finding": "mapping_mismatch", "rank": entry["rank"]}
    endpoints = sorted({e["endpoint"] for e in joins})
    if len(endpoints) > 1:
        return {"finding": "different_endpoints", "endpoints": endpoints}
    if sorted(e["rank"] for e in events if e["event"] == "joined") != expected:
        return {"finding": "join_incomplete"}

    for seq in (0, 1):
        for group in GROUPS:
            context = {"group": list(group), "seq": seq}
            records = [e for e in events if e.get("rank") in group and e.get("seq") == seq]
            entries = [e for e in records if e["event"] == "enter"]
            missing = sorted(set(group) - {e["rank"] for e in entries})
            if missing:
                # An exit later in the trace cannot explain an earlier missing event.
                deadline = max((e["tick"] for e in records if e["event"] == "timeout"),
                               default=-1)
                exited = sorted(
                    e["rank"] for e in events
                    if e["event"] == "worker_exit" and e["rank"] in missing
                    and e["tick"] <= deadline
                )
                if exited:
                    return {"finding": "worker_exited", "ranks": exited, **context}
                return {"finding": "missing_entry", "ranks": missing, **context}
            if len(entries) != len(group):
                return {"finding": "duplicate_entry", **context}
            if any(_signature(e) != ("sum", "int32", 1) for e in entries):
                return {"finding": "signature_mismatch", **context}
            errors = [e["rank"] for e in records if e["event"] == "link_error"]
            if errors:
                return {"finding": "link_error_reported", "ranks": sorted(errors), **context}
            done = [e for e in records if e["event"] == "done"]
            if sorted(e["rank"] for e in done) != group:
                return {"finding": "completion_unconfirmed", **context}
            if any(e["result"] != sum(r + 1 for r in group) for e in done):
                return {"finding": "wrong_sum", **context}
    return {"finding": "passed"}
