"""Trace activation rows across TP. No GPU, weights, or distributed runtime."""

import math

from zero2vllm.reference.collectives import all_gather, all_reduce, reduce_scatter, wire_budget


def _positive(*values):
    if any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("expected positive integer dimensions and stage durations")


def _pairs(flat):
    return [flat[i:i + 2] for i in range(0, len(flat), 2)]


def _norm(row, residual):
    # Gamma = 1, epsilon = 1 for hand arithmetic and finite padded rows.
    x, y = row[0] + residual[0], row[1] + residual[1]
    rms = math.sqrt((x * x + y * y) / 2 + 1)
    return [x / rms, y / rms]


def _error(actual, expected):
    return max(abs(x - y) for a, b in zip(actual, expected, strict=True)
               for x, y in zip(a, b, strict=True))


def _dense(tokens, tp, width):
    padded = width * tp
    # X[i,r] = i+1+r. Each rank holds one row of the projection W.
    weights = [(3, 0) if r % 2 == 0 else (0, 2) for r in range(tp)]
    partials = [
        [(i + 1 + r) * w if i < tokens else 0
         for i in range(padded) for w in weight]
        for r, weight in enumerate(weights)
    ]
    residual = [[1, 2 * i] if i < tokens else [0, 0] for i in range(padded)]
    full = _pairs(all_reduce(partials)[0])
    baseline = [_norm(full[i], residual[i]) for i in range(tokens)]

    shards = [_pairs(flat) for flat in reduce_scatter(partials)]
    local, wrong = [], []
    for rank, rows in enumerate(shards):
        start = rank * width
        local.append([_norm(row, residual[start + j]) for j, row in enumerate(rows)])
        # Deliberate bug: each rank consumes rank 0's residual slice.
        wrong.extend(_norm(row, residual[j]) for j, row in enumerate(rows))
    # The lesson 11.1 collectives handle integers. Concatenate floating-point
    # shards directly in rank order to model the activation all-gather.
    restored = [row for shard in local for row in shard][:tokens]
    return {
        "first_row_partials": [rank[:2] for rank in partials],
        "sums_by_rank": shards,
        "norm_after_gather": [[round(x, 8) for x in row] for row in restored],
        "max_abs_error": _error(restored, baseline),
        "wrong_residual_max_abs_error": round(_error(wrong[:tokens], baseline), 8),
    }


def _moe(tokens, tp, width):
    # Independent example. Each TP member starts with the SAME full matrix.
    replicated = [[i + 1, tokens - i] for i in range(tokens)]
    padded = replicated + [[0, 0]] * (width * tp - tokens)

    def expert(x, y):
        # Toy top-1. A bias makes leaked padding visible even for zero input.
        return [x + 10, y] if x >= y else [x, y + 20]

    chunks = [padded[r * width:(r + 1) * width] for r in range(tp)]
    outputs = [[value for row in rows for value in expert(*row)] for rows in chunks]
    gathered = _pairs(all_gather(outputs)[0])
    reference = [expert(*row) for row in replicated]
    return {
        "replicated_real_rows": tokens * tp,
        "chunked_real_rows": tokens,
        "chunked_rows_including_pad": width * tp,
        "gathered_before_trim": gathered,
        "restored": gathered[:tokens],
        "matches_direct": gathered[:tokens] == reference,
    }


def pipeline(tiles=4, comm=3, gemm=5, overhead=2):
    """Independent two-stage thought experiment in ticks, one resource per stage."""
    _positive(tiles, comm, gemm)
    if type(overhead) is not int or overhead < 0:
        raise ValueError("overhead must be a nonnegative integer")
    if tiles > 128:
        raise ValueError("teaching limit: 128 tiles")
    trace = []
    finish = overhead
    for i in range(tiles):
        transfer = overhead + i * comm
        ready = transfer + comm
        start = max(ready, finish)
        finish = start + gemm
        trace.append({"transfer": [transfer, ready], "gemm": [start, finish]})
    serial = tiles * (comm + gemm)
    return {"trace": trace, "serial_ticks": serial, "pipeline_ticks": finish,
            "saved_ticks": serial - finish}


def simulate(tokens=5, tp=2, element_bytes=2, tiles=4, comm=3, gemm=5, overhead=2):
    """Run two H=2 row-layout examples and a separate scheduling model."""
    _positive(tokens, tp, element_bytes)
    if tokens > 512 or tp > 32:
        raise ValueError("teaching limits: 512 rows and 32 TP ranks")
    timing = pipeline(tiles, comm, gemm, overhead)
    width = (tokens + tp - 1) // tp
    labels = list(range(tokens)) + [None] * (width * tp - tokens)
    full_elements = width * tp * 2
    sent = {op: wire_budget(op, full_elements, tp, element_bytes)["send_per_rank"]
            for op in ("all_reduce", "reduce_scatter", "all_gather")}
    return {
        "params": dict(tokens=tokens, tp=tp, element_bytes=element_bytes, tiles=tiles,
                       comm=comm, gemm=gemm, overhead=overhead),
        "row_ids_by_rank": [labels[i:i + width] for i in range(0, len(labels), width)],
        "padded_rows": len(labels),
        "norm_input_bytes_per_rank": {
            "replicated": full_elements * element_bytes, "sharded": width * 2 * element_bytes,
        },
        "ring_send_bytes_per_rank": sent,
        "dense": _dense(tokens, tp, width),
        "moe": _moe(tokens, tp, width),
        "timing_model": timing,
    }
