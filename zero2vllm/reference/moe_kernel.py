"""CPU model of a routed SwiGLU layer. No vLLM, GPU kernels or collectives."""

import math

from zero2vllm.reference.moe_routing import ROUTES


# Keep the same top-2 decisions as in lesson 12.1. The two-channel activations
# and small expert projections here are chosen for hand calculations.
INPUTS = ((1, 2), (2, -1), (4, 1), (-0.5, 1))
NUM_EXPERTS = 4
TOP_K = 2
PAD = len(INPUTS) * TOP_K

# One synthetic rank, two independent chunks A and B. Same clock, [start, end).
EVENTS = (
    ("route", 0, 2),
    ("comm", 2, 6), ("comm", 6, 9),   # dispatch A and B
    ("gemm", 6, 10), ("act", 10, 11), ("gemm", 11, 13),
    ("comm", 13, 16),                 # combine A
    ("gemm", 13, 17), ("act", 17, 18), ("gemm", 18, 20),
    ("comm", 21, 24),                 # combine B
)


def summarize(events):
    """Count the union per category and across all categories on one clock."""
    if not isinstance(events, (list, tuple)) or not events:
        raise ValueError("expected a nonempty list of [category, start, end] events")
    groups = {name: [] for name in ("route", "comm", "gemm", "act", "fused")}
    for item in events:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError("expected [category, start, end]")
        name, start, end = item
        if not isinstance(name, str) or name not in groups:
            raise ValueError("category must be route, comm, gemm, act or fused")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("event times must be integers with 0 <= start < end")
        groups[name].append((start, end))

    def covered(spans):
        total = right = 0
        for start, end in sorted(spans):
            total += max(0, end - max(start, right))
            right = max(right, end)
        return total

    spans = [span for group in groups.values() for span in group]
    window = max(end for _, end in spans) - min(start for start, _ in spans)
    busy = covered(spans)
    by_category = {key: covered(group) for key, group in groups.items()}
    return {
        "by_category": by_category,
        "category_sum": sum(by_category.values()),
        "busy_union": busy,
        "window": window,
        "gap": window - busy,
        "extra_counted": sum(by_category.values()) - busy,
    }


def quantize(row):
    """Symmetric row INT8, ties to even, a positive scale even for a zero row."""
    scale = max(map(abs, row)) / 127 or 1.0
    return [min(127, max(-127, round(x / scale))) for x in row], scale


def _layouts(block, capacity):
    if any(type(v) is not int or not 1 <= v <= 128 for v in (block, capacity)):
        raise ValueError("block and capacity must be integers in [1, 128]")
    buckets = [[] for _ in range(NUM_EXPERTS)]
    for token, choices in enumerate(ROUTES):
        for slot, (expert, _) in enumerate(choices):
            buckets[expert].append(token * TOP_K + slot)
    counts = [len(ids) for ids in buckets]
    if capacity < max(counts):
        raise ValueError(f"capacity {capacity} < busiest expert load {max(counts)}")
    aligned, batched = [], []
    for ids in buckets:
        aligned.append(ids + [PAD] * (-len(ids) % block))
        batched.append(ids + [PAD] * (capacity - len(ids)))
    return counts, aligned, batched


def _direct(rows):
    """Per-token oracle. No permutation, padding or matrix multiplication."""
    out = []
    for (x, y), choices in zip(rows, ROUTES, strict=True):
        a = b = 0.0
        for expert, weight in choices:
            v = weight * (x / (1 + math.exp(-x))) * (expert * x + y)
            a += v
            b += (1 - expert) * v
        out.append([a, b])
    return out


def _project(rows, weights):
    """X @ W.T with W stored as [output channel, input channel]."""
    return [[sum(x * w for x, w in zip(row, column, strict=True))
             for column in weights] for row in rows]


def _grouped(layout, codes, scales, *, double_weight=False):
    """Gather by route, evaluate grouped projections, scatter back, reduce."""
    routed = [None] * PAD
    for expert, slots in enumerate(layout):
        ids = [p for p in slots if p != PAD]
        if not ids:
            continue
        tokens = [p // TOP_K for p in ids]
        rows = [[value * scales[t] for value in codes[t]] for t in tokens]
        gate_up = _project(rows, ((1, 0), (expert, 1)))
        mid = [[g / (1 + math.exp(-g)) * u] for g, u in gate_up]
        projected = _project(mid, ((1,), (1 - expert,)))
        for p, row in zip(ids, projected, strict=True):
            t, slot = divmod(p, TOP_K)
            target, weight = ROUTES[t][slot]
            if target != expert or routed[p] is not None:
                raise ValueError("wrong or duplicate route")
            factor = weight * weight if double_weight else weight
            routed[p] = [factor * x for x in row]
    if None in routed:
        raise ValueError("missing route")
    return [[a + b for a, b in zip(routed[p], routed[p + 1], strict=True)]
            for p in range(0, PAD, TOP_K)]


def _error(left, right):
    return max(abs(x - y) for row, ref in zip(left, right, strict=True)
               for x, y in zip(row, ref, strict=True))


def simulate(block=2, capacity=4):
    counts, aligned, batched = _layouts(block, capacity)
    codes, scales = zip(*(quantize(row) for row in INPUTS), strict=True)
    decoded = [[q * scale for q in row] for row, scale in zip(codes, scales, strict=True)]
    original, reference = _direct(INPUTS), _direct(decoded)
    grouped = _grouped(aligned, codes, scales)
    fixed = _grouped(batched, codes, scales)
    # Two deliberate mistakes that leave every tensor shape unchanged.
    swapped = list(scales)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    wrong_scale = _grouped(aligned, codes, swapped)
    twice = _grouped(aligned, codes, scales, double_weight=True)

    def rounded(rows):
        return [[round(value, 8) for value in row] for row in rows]

    return {
        "block": block, "capacity": capacity, "counts": counts, "sentinel": PAD,
        "aligned_ids": [p for bucket in aligned for p in bucket],
        "block_experts": [e for e, ids in enumerate(aligned) for _ in ids[::block]],
        "batched_ids": batched,
        "aligned_slots": sum(map(len, aligned)), "batched_slots": capacity * NUM_EXPERTS,
        "int8": list(codes), "scales": list(scales),
        "original": rounded(original), "qdq_direct": rounded(reference),
        "aligned": rounded(grouped), "batched": rounded(fixed),
        "max_abs_error": {
            "qdq_vs_original": round(_error(reference, original), 8),
            "aligned_vs_qdq": round(_error(grouped, reference), 8),
            "batched_vs_qdq": round(_error(fixed, reference), 8),
            "swapped_scales_vs_qdq": round(_error(wrong_scale, reference), 8),
            "twice_weighted_vs_qdq": round(_error(twice, reference), 8),
        },
    }
