"""Two logical ranks, four tokens. Exact row semantics and a separate link model."""

from zero2vllm.reference.moe_routing import ROUTES


OWNERS = {"linear": (0, 0, 1, 1), "round_robin": (0, 1, 0, 1)}


def _trace(owners, split):
    """Compare a dense gather/reduce with one packet per (row, destination)."""
    inputs = [1, 2, 3, 4]
    sources = [0] * split + [1] * (len(inputs) - split)
    direct = [sum(w * (e + 1) * x for e, w in row) for x, row in zip(inputs, ROUTES)]

    # Each rank sees the full batch but computes only local contributions.
    partials = [
        [sum(w * (e + 1) * x for e, w in row if owners[e] == rank)
         for x, row in zip(inputs, ROUTES)]
        for rank in (0, 1)
    ]
    reduced = [a + b for a, b in zip(*partials)]
    # Deliberate bug: lose row identities, then pad back to the right length.
    compact = [[v for v in row if v != 0] + [0] * row.count(0) for row in partials]
    wrong = [a + b for a, b in zip(*compact)]

    # A packet retains every expert choice at its destination. Include local
    # work in the numerical check, but never charge it to the inter-rank link.
    packets = {}
    for token, row in enumerate(ROUTES):
        for e, weight in row:
            packets.setdefault((token, owners[e]), []).append((e, weight))

    output = [0.0] * len(inputs)
    remote = []
    for (token, dest), choices in packets.items():
        partial = sum(w * (e + 1) for e, w in choices) * inputs[token]
        output[token] += partial
        if sources[token] != dest:
            remote.append({"token": token, "src": sources[token], "dst": dest,
                           "experts": [e for e, _ in choices], "return_value": partial})
    return {
        "direct": direct, "partials": partials,
        "reduce_scatter": [reduced[:split], reduced[split:]],
        "wrong_compaction": wrong, "remote_packets": remote, "by_destination": output,
    }


def _traffic(rows, dispatch_width, combine_width):
    """rows[s] counts only rows crossing to rank 1-s. Count sends once."""
    sent = [n * dispatch_width for n in rows]
    returned = [n * combine_width for n in reversed(rows)]
    return {
        "dispatch_rows": rows, "dispatch_bytes": sent, "combine_bytes": returned,
        "total_bytes": sum(sent) + sum(returned),
        "peak_bytes_by_phase": [max(sent), max(returned)],
    }


def _model(peaks, cap_kib_us):
    """Two sequential phases. Within each phase both directions can overlap."""
    result = {}
    for profile, startup, rate in (("low_startup", 2, 16), ("high_rate", 8, 64)):
        effective = min(rate, cap_kib_us)
        times = [startup + size / (1024 * effective) for size in peaks]
        result[profile] = {
            "startup_us_per_phase": startup, "effective_kib_us": effective,
            "dispatch_us": times[0], "combine_us": times[1], "total_us": sum(times),
        }
    return result


def simulate(*, placement="linear", split=2, copies=1, hidden=4096, dispatch="fp16",
             cap_kib_us=64):
    """Replay one batch. Scale payload counts only, never the four-row trace."""
    for name, value, lo, hi in (
        ("split", split, 0, 4), ("copies", copies, 1, 1_000_000),
        ("hidden", hidden, 1, 1_000_000), ("cap_kib_us", cap_kib_us, 1, 1_000_000),
    ):
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    if placement not in tuple(OWNERS):
        raise ValueError("placement must be linear or round_robin")
    if dispatch not in ("fp16", "int8"):
        raise ValueError("dispatch must be fp16 or int8")

    trace = _trace(OWNERS[placement], split)
    rows = {"ag_rs": [split, 4 - split], "per_expert": [0, 0], "per_rank": [0, 0]}
    for packet in trace["remote_packets"]:
        rows["per_rank"][packet["src"]] += 1
        rows["per_expert"][packet["src"]] += len(packet["experts"])

    # A hypothetical INT8 row carries an FP16 scale per group of up to 128.
    send_width = 2 * hidden if dispatch == "fp16" else hidden + 2 * ((hidden + 127) // 128)
    traffic = {
        name: _traffic([n * copies for n in counts], send_width, 2 * hidden)
        for name, counts in rows.items()
    }
    return {
        "params": {"placement": placement, "split": split, "copies": copies,
                   "hidden": hidden, "dispatch": dispatch, "cap_kib_us": cap_kib_us},
        "one_batch": trace,
        "row_bytes": {"dispatch": send_width, "combine": 2 * hidden},
        "traffic": traffic,
        "per_rank_model": _model(traffic["per_rank"]["peak_bytes_by_phase"], cap_kib_us),
    }
