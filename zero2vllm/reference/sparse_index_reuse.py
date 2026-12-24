"""One query, eight DSA-like layers and deterministic synthetic attention scores."""


# Each row ranks all six logical positions for the current layer.
RANKINGS = (
    (0, 1, 2, 3, 4, 5),
    (0, 1, 2, 4, 5, 3),
    (1, 0, 3, 2, 4, 5),
    (1, 4, 0, 2, 3, 5),
    (4, 3, 1, 2, 5, 0),
    (4, 3, 2, 1, 0, 5),
    (4, 2, 3, 1, 5, 0),
    (2, 5, 4, 1, 0, 3),
)
VALUES = (1, 2, -3, 4, -5, 6)


def schedule(frequency, pattern="", offset=2):
    if frequency < 1:
        raise ValueError("expected positive frequency")
    if pattern:
        if len(pattern) != len(RANKINGS) or pattern[0] != "F" or set(pattern) - set("FS"):
            raise ValueError("use eight F/S flags beginning with F")
        return pattern
    return "".join("S" if max(i-offset+1, 0) % frequency else "F"
                   for i in range(len(RANKINGS)))


def attend(order, selected):
    """Use positive integer weights from this layer, even when IDs are shared."""
    weights = [2**(5-order.index(i)) for i in selected]
    return sum(w*VALUES[i] for w, i in zip(weights, selected)) / sum(weights)


def evaluate(pattern, k):
    if not 1 <= k <= len(VALUES):
        raise ValueError("k must be in 1..6")
    schedule(1, pattern)
    if not pattern:
        raise ValueError("expected a nonempty pattern")
    rows = []
    source = 0
    for i, (mode, order) in enumerate(zip(pattern, RANKINGS)):
        if mode == "F":
            source = i
        reference = order[:k]
        chosen = RANKINGS[source][:k]
        y, expected = attend(order, chosen), attend(order, reference)
        rows.append(dict(layer=i, mode=mode, source=source, selected=list(chosen),
                         fresh=list(reference), common=len(set(chosen) & set(reference)),
                         output=round(y, 8), baseline=round(expected, 8),
                         abs_error=round(abs(y-expected), 8)))
    fresh = pattern.count("F")
    # Hypothetical costs: full selection 6, reuse 1, downstream k per layer.
    return dict(pattern=pattern, index_calls=fresh, score_entries=fresh*len(VALUES),
                index_bits=32*k, cost=fresh*6 + pattern.count("S") + len(rows)*k,
                overlap=round(sum(r["common"] for r in rows)/(len(rows)*k), 6),
                mean_abs_error=round(sum(r["abs_error"] for r in rows)/len(rows), 8),
                worst_layer=max(rows, key=lambda r: r["abs_error"])["layer"], rows=rows)


def run_lab(frequency=3, k=2, pattern=""):
    return dict(k=k, frequency=frequency, offset=2, values=list(VALUES),
                baseline=evaluate(schedule(1), k),
                candidate=evaluate(schedule(frequency, pattern), k),
                stress=evaluate(schedule(8), k))
