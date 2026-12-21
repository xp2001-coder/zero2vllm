"""Probe placement and one-hop visibility. No model or measured quality."""
from math import cos


def place(prompt, depth):
    if prompt < 2 or not 0 <= depth < 100:
        raise ValueError("need a prompt and a depth in [0,100)")
    return (prompt-1) * depth // 100


def row_budget(prompt, layers=6, shared=2, selected=1):
    """Only selected query rows reach the final shared layers in this toy."""
    if not 0 <= shared < layers or not 1 <= selected <= prompt:
        raise ValueError("invalid layer sharing or selected rows")
    return dict(kv_owner_rows=(layers-shared)*prompt,
                independent_kv_rows=layers*prompt, normal_query_rows=layers*prompt,
                fast_query_rows=(layers-shared)*prompt + shared*selected)


def grid(total, limit, slots, window):
    if min(limit, slots, window) < 1 or total < 6:
        raise ValueError("expected positive limits and sufficient prompt length")
    prompt = total - 4
    status = "over_limit" if total > limit else "over_budget" if total > slots else "admitted"
    first_visible = max(0, prompt-window)
    probes = []
    for depth in (10, 50, 90):
        pos = place(prompt, depth)
        probes.append(dict(depth=depth, position=pos, distance=prompt-1-pos,
                           direct=pos >= first_visible, observed_exact_match=None))
    return dict(total=total, prompt=prompt, reserve=4, status=status,
                visible_from=first_visible, probes=probes, rows=row_budget(prompt),
                visible_count=sum(p["direct"] for p in probes) if status == "admitted" else None)


def phase(distance, factor, weight):
    """Blend one illustrative inverse frequency, without YaRN's band selection."""
    if distance < 0 or factor < 1 or not 0 <= weight <= 1:
        raise ValueError("invalid phase inputs")
    base = 1 / 16
    rate = weight * base + (1-weight) * base / factor
    return dict(weight=weight, radians=distance*rate, cosine=round(cos(distance*rate), 8))


def run_lab(window=24, limit=128, slots=96):
    return dict(window=window, limit=limit, slots=slots,
                grid=[grid(total, limit, slots, window) for total in (32, 64, 96, 128)],
                distance=64, factor=4, phases=[phase(64, 4, w) for w in (1, 0.5, 0)])
