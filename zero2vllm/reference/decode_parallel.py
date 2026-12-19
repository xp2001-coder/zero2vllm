"""Scalar GQA decode over striped history, with two distinct state exchanges."""

from math import exp, fsum, isclose, log

from zero2vllm.reference.attention import softmax
from zero2vllm.reference.context_parallel import block
from zero2vllm.reference.parallel_groups import RankGrid


def _positive(*dims):
    if any(type(d) is not int or d < 1 for d in dims):
        raise ValueError("expected positive integer dimensions")


def gqa_group(tp, dcp, q_heads=8, kv_heads=2):
    """One PP stage and PCP=1. Require each group to stay inside a KV replica set."""
    _positive(tp, dcp, q_heads, kv_heads)
    if q_heads % kv_heads or q_heads % tp or max(tp, kv_heads) % min(tp, kv_heads):
        raise ValueError("incompatible Q, KV and TP partitions")
    grid = RankGrid(dp=1, pp=1, tp=tp, dcp=dcp)
    if dcp > 1:
        if tp <= kv_heads or dcp > tp // kv_heads:
            raise ValueError("DCP exceeds the number of TP copies of one KV head")
        if (q_heads // kv_heads) % dcp:
            raise ValueError("DCP must divide query heads per KV head")
        if (tp // kv_heads) % dcp:
            raise ValueError("teaching layout requires groups aligned with KV copies")
    return grid


def kv_budget(history, dcp, interleave=2, page=4, *, row_bytes=16384):
    """Useful and page-rounded bytes for one local KV head or MLA latent row."""
    _positive(dcp, interleave, page, row_bytes)
    if type(history) is not int or history < 0 or page % interleave or dcp > 128:
        raise ValueError("need nonnegative history, DCP <= 128 and interleave dividing page")
    cycles, tail = divmod(history, dcp * interleave)
    counts = [cycles * interleave + min(interleave, max(0, tail - r * interleave))
              for r in range(dcp)]
    pages = (history + dcp * page - 1) // (dcp * page)
    return {"rows": counts, "useful_bytes": [n * row_bytes for n in counts],
            "pages_per_rank": pages, "reserved_bytes_per_rank": pages * page * row_bytes}


def payload(dcp, local_heads, rows=1, q_width=128, out_width=128, *, replicate_q=False):
    """One-way payload per rank, BF16 Q/O and FP32 LSE. Excludes self and padding."""
    _positive(dcp, local_heads, rows, q_width, out_width)
    units = rows * local_heads * (dcp - 1)
    query = 0 if replicate_q else units * q_width * 2
    lse, out = units * 4, units * out_width * 2
    return {"q_gather": query, "lse_gather": lse, "output_rs": out,
            "packed_exchange": lse + out, "total_per_path": query + lse + out}


def _combine_ag_rs(parts, dcp, heads):
    # All-gather only the log denominators. Correct on each source before summing.
    lse = [[row[h].lse for row in parts] for h in range(heads)]
    peaks = [max(col) for col in lse]
    totals = [m + log(fsum(exp(v - m) for v in col)) for m, col in zip(peaks, lse)]
    scaled = [[s.output * exp(s.lse - totals[h]) if s.mass else 0.0
               for h, s in enumerate(row)] for row in parts]
    local = heads // dcp
    return [(fsum(row[h] for row in scaled), totals[h])
            for owner in range(dcp) for h in range(owner * local, (owner + 1) * local)]


def _combine_a2a(parts, dcp, heads):
    # Send (output, LSE) to the head owner. Only the receiver normalizes.
    result = []
    local = heads // dcp
    for owner in range(dcp):
        inbox = [[(s.output, s.lse) if s.mass else None
                  for s in row[owner * local:(owner + 1) * local]] for row in parts]
        for packets in zip(*inbox):
            valid = [p for p in packets if p is not None]
            peak = max(lse for _, lse in valid)
            mass = fsum(exp(lse - peak) for _, lse in valid)
            result.append((fsum(o * exp(lse - peak) for o, lse in valid) / mass,
                           peak + log(mass)))
    return result


def trace(history=5, tp=4, dcp=2, interleave=2):
    """One new row. Follow the first DCP group of an 8-Q / 2-KV model."""
    grid = gqa_group(tp, dcp)
    if tp < 2 or type(history) is not int or not 1 <= history <= 4096:
        raise ValueError("this example needs TP >= 2 and 1..4096 history rows")
    cache = kv_budget(history, dcp, interleave)
    positions = [[i for i in range(history) if i // interleave % dcp == r]
                 for r in range(dcp)]
    # Scalar scores are dimensionless and already scaled. The last KV is current.
    keys = [log(3) if i % 6 in (2, 3) else 0.0 for i in range(history + 1)]
    values = [2 * i for i in range(history + 1)]
    local_heads = 8 // tp
    queries = [1, -1, 0, 2][:local_heads * dcp]
    parts = [[block([q * keys[i] for i in pos], [values[i] for i in pos])
              for q in queries] for pos in positions]
    ag = _combine_ag_rs(parts, dcp, len(queries))
    a2a = _combine_a2a(parts, dcp, len(queries))
    results = []
    for h, q in enumerate(queries):
        dense = fsum(w * v for w, v in zip(softmax([q * k for k in keys]), values))

        def finish(state):
            out, lse = state
            return block([lse, q * keys[-1]], [out, values[-1]]).output

        if not all(isclose(finish(path[h]), dense, rel_tol=1e-12, abs_tol=1e-12)
                   for path in (ag, a2a)):
            raise RuntimeError("distributed decode differs from full attention")
        results.append({"head": h, "query": q, "owner": h // local_heads,
                        "history_output": ag[h][0], "history_lse": ag[h][1],
                        "ag_rs": finish(ag[h]), "a2a": finish(a2a[h]), "dense": dense})
    probe = [row[0] for row in parts]
    return {
        "group": grid.groups(0)["dcp"], "tp_world": grid.total, "positions": positions,
        "cache_before_step": cache, "current_owner": history // interleave % dcp,
        "head0_shards": [{"output": s.output, "lse": s.lse} if s.mass else None for s in probe],
        "wrong_mean_history": fsum(s.output for s in probe if s.mass) / sum(bool(s.mass) for s in probe),
        "heads": results, "bytes_per_rank": payload(dcp, local_heads),
    }
