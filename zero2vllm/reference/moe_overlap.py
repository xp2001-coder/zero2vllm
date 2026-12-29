"""A single-layer, two-microbatch scheduling model. Units are synthetic ticks."""
from itertools import product

from zero2vllm.reference.moe_kernel import summarize


def decision(tokens, uniform_decode=True, graph_size=None, eligible=True):
    """Selected V2 DP predicates with DBO requested, DP>1, default thresholds."""
    if len(tokens) < 2 or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("provide at least two nonnegative DP token counts")
    if graph_size is not None and (type(graph_size) is not int or graph_size < max(tokens)):
        raise ValueError("a candidate graph must fit the largest rank")
    threshold = 32 if uniform_decode else 512
    if not eligible or min(tokens) < threshold:
        return {"threshold": threshold, "mode": "unsplit", "ubatches": 1}
    graph = graph_size is not None and 2 * min(tokens) >= graph_size
    padded = graph_size if graph else max(tokens)
    return {"threshold": threshold, "mode": "full" if graph else "eager", "ubatches": 2,
            "tokens_per_rank": padded, "padding": [padded - n for n in tokens]}


def schedule(dbo=False, overlap=False, fusion=False, quant=False, *,
             split_tax=0, quant_cost=1, shared_cost=2):
    """Fixed stream order, same input volume. Returns a feasible schedule, not an optimum."""
    if any(type(t) is not int or t < 0 for t in (split_tax, quant_cost, shared_cost)):
        raise ValueError("costs must be nonnegative integer ticks")
    batches = ("A", "B") if dbo else ("AB",)
    units = 2 // len(batches)
    launch = 0 if fusion else 1
    events = []
    free = {"main": 0, "aux": 0, "comm": 0}

    def put(op, batch, lane, length, ready=0):
        start = max(free[lane], ready)
        end = start + length
        if length:
            events.append({"op": op, "batch": batch, "lane": lane, "start": start, "end": end})
        free[lane] = end
        return end

    dispatched = {}
    for b in batches:
        # The shared branch reads the unquantized input.
        if overlap:
            put("S", b, "aux", units * shared_cost)
        ready = put("Q", b, "main", units * quant_cost) if quant else 0
        dispatched[b] = put("D", b, "comm", launch + units * (2 if quant else 3), ready)
    for b in batches:
        core = units * (4 if quant else 6) + (split_tax if dbo else 0)
        ready = put("G", b, "main", core, dispatched[b])
        if not overlap:
            ready = put("S", b, "main", units * shared_cost)
        put("C", b, "comm", launch + 2 * units, ready)

    # Re-use lesson 12.3's independent union-of-intervals check. Record both
    # expert branches as fused regions instead of counting individual GEMMs.
    events.sort(key=lambda e: (e["start"], e["lane"]))
    spans = [["comm" if e["lane"] == "comm" else "fused", e["start"], e["end"]]
             for e in events]
    timeline = summarize(spans)
    if timeline["window"] != max(free.values()):
        raise RuntimeError("end of the last event must match the final join")
    return {"ticks": timeline["window"], "comm_ticks": timeline["by_category"]["comm"],
            "comm_compute_overlap": timeline["extra_counted"], "lane_end": free,
            "events": events}


def simulate(split_tax=0, quant_cost=1, shared_cost=2):
    options = dict(split_tax=split_tax, quant_cost=quant_cost, shared_cost=shared_cost)
    rows = []
    for d, s, f, q in product((False, True), repeat=4):
        result = schedule(d, s, f, q, **options)
        rows.append({"dbo": d, "shared_overlap": s, "fusion": f, "quant": q,
                     **{key: result[key] for key in ("ticks", "comm_ticks", "comm_compute_overlap")}})
    return {
        "schema_version": 1,
        "scope": "CPU scheduling model, synthetic ticks. DP predicates are separate examples.",
        "params": options,
        "decisions": {
            "below": decision([64, 31]), "boundary": decision([64, 32], graph_size=64),
            "too_much_graph_padding": decision([64, 32], graph_size=80),
            "mixed": decision([64, 32], uniform_decode=False),
        },
        "cases": rows,
        "traces": {name: schedule(*flags, **options) for name, flags in (
            ("serial", ()), ("dbo", (True,)), ("both", (True, True)),
            ("all", (True, True, True, True)))},
    }
