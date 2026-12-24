"""Stable online weighted reductions for a single query and vector values."""

import math


def attention(scores, values, visible, tile):
    """Compare a tiled numerator to a dense reference. None denotes an empty row."""
    if type(tile) is not int or tile < 1:
        raise ValueError("tile must be a positive integer")
    if not scores or len(scores) != len(values) or len(scores) != len(visible):
        raise ValueError("expected one value and mask per score")
    width = len(values[0])
    if not width or any(len(v) != width for v in values):
        raise ValueError("values must form a rectangle")
    if any(type(x) is not bool for x in visible):
        raise ValueError("mask must be boolean")
    if not all(map(math.isfinite, scores)) or not all(all(map(math.isfinite, v)) for v in values):
        raise ValueError("expected finite inputs")

    peak, mass, numerator = None, 0.0, [0.0] * width
    trace = []
    for start in range(0, len(scores), tile):
        stop = min(len(scores), start + tile)
        ids = [i for i in range(start, stop) if visible[i]]
        alpha = 1.0
        if ids:
            high = max(scores[i] for i in ids)
            if peak is not None:
                high = max(high, peak)
                alpha = math.exp(peak - high)
            weights = [math.exp(scores[i] - high) for i in ids]
            mass = alpha * mass + sum(weights)
            numerator = [alpha * old + sum(w * values[i][j] for i, w in zip(ids, weights))
                         for j, old in enumerate(numerator)]
            peak = high
        trace.append(dict(stop=stop, valid=len(ids), alpha=alpha, peak=peak,
                          mass=mass, numerator=numerator))

    output = [x / mass for x in numerator] if mass else None
    # Revisit scores only to audit probabilities, outside the streaming pass.
    probs = [math.exp(s - peak) / mass if keep else 0.0 for s, keep in zip(scores, visible)]
    allowed = [s for s, keep in zip(scores, visible) if keep]
    if not allowed:
        return dict(trace=trace, output=None, probabilities=probs, dense=None, error=None)
    maximum = max(allowed)
    dense_weights = [math.exp(s - maximum) if keep else 0.0 for s, keep in zip(scores, visible)]
    dense_probs = [w / math.fsum(dense_weights) for w in dense_weights]
    dense = [math.fsum(p * v for p, v in zip(dense_probs, column)) for column in zip(*values)]
    error = max(abs(x - y) for x, y in zip(probs + output, dense_probs + dense))
    return dict(trace=trace, output=output, probabilities=probs, dense=dense, error=error)


def run_lab(tile=2, shift=0):
    if not math.isfinite(shift) or abs(shift) > 10000:
        raise ValueError("absolute shift must be at most 10000")
    scores = [shift + x for x in [0, 0, 42, math.log(4), 0]]
    values = [[1, 0], [3, 1], [99, 99], [8, 2], [6, 5]]
    mask = [True, True, False, True, True]
    result = attention(scores, values, mask, tile)
    if result["error"] > 1e-12:
        raise ArithmeticError("online reduction failed")
    return dict(scores=scores, values=values, visible=mask, tile=tile,
                row=result, fully_masked=attention(scores, values, [False] * 5, tile))
