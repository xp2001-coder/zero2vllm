"""Inspectable TP forward pass and GQA ownership. No device execution."""

from zero2vllm.reference.collectives import all_gather, all_reduce, wire_budget


def _positive(*values):
    if any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("dimensions and degrees must be positive integers")


def _project(x, w):
    """Row vector times a logical [input, output] matrix."""
    if len(x) != len(w) or not x or not w[0] or any(len(r) != len(w[0]) for r in w):
        raise ValueError("incompatible matrix shape")
    return [sum(a * b for a, b in zip(x, col)) for col in zip(*w)]


def _plus(x, bias):
    if len(x) != len(bias):
        raise ValueError("one bias per output channel required")
    return [a + b for a, b in zip(x, bias)]


def mlp(tp=2, x=(1, 2), up=((1, 2, 3, 4), (5, -2, 1, 2)),
        down=((1, 2), (3, -1), (-2, 1), (1, 3)), bias=(1, -1)):
    """Integer ReLU MLP. Only the final sum is on the forward path."""
    _positive(tp)
    hidden = [max(0, v) for v in _project(x, up)]
    dense = _plus(_project(hidden, down), bias)
    if len(hidden) % tp:
        raise ValueError("intermediate width must divide evenly across TP ranks")
    width = len(hidden) // tp
    pre, local, weights = [], [], []
    for rank in range(tp):
        span = slice(rank * width, (rank + 1) * width)
        pre.append(_project(x, [row[span] for row in up]))
        local.append([max(0, v) for v in pre[-1]])
        weights.append(down[span])
    partials = [_project(h, w) for h, w in zip(local, weights)]
    output = [_plus(row, bias) for row in all_reduce(partials)]
    # Independent diagnostics. Never feed the gathered activations to the row layer.
    swapped = [_project(h, w) for h, w in zip(local, reversed(weights))]
    return {
        "pre_activation": pre, "local_relu": local, "partial_outputs": partials,
        "output_per_rank": output, "dense": dense,
        "debug_gather": all_gather(local)[0],
        "bias_on_every_rank": all_reduce([_plus(v, bias) for v in partials])[0],
        "reversed_down_shards": _plus(all_reduce(swapped)[0], bias),
    }


def vocabulary(token, tp=2):
    """Five real rows, padded to eight. A complete logit gather for teaching."""
    _positive(tp)
    table = [[-1, 0], [0, -1], [-2, 0], [-2, -1], [-1, -1]]
    size = len(table)
    if type(token) is not int or not 0 <= token < size or 8 % tp:
        raise ValueError("token outside real vocabulary or TP does not divide 8")
    padded = table + [[0, 0] for _ in range(8 - size)]
    width = len(padded) // tp
    masked, logits = [], []
    for start in range(0, len(padded), width):
        rows = padded[start:start + width]
        offset = token - start
        masked.append(rows[offset] if 0 <= offset < width else [0, 0])
        # Fixed decoder hidden vector [1, 1], independent of the input lookup.
        logits.append([a + b for a, b in rows])
    full = all_gather(logits)[0]
    return {
        "token": token, "owner": token // width, "offset": token % width,
        "contributions": masked, "embedding": all_reduce(masked)[0],
        "local_logits": logits, "real_logits": full[:size],
        "padded_argmax": full.index(max(full)),
        "real_argmax": full.index(max(full[:size])),
    }


def gqa(tp, q_heads=32, kv_heads=4, head_dim=128, layers=32, context=4096,
        tokens=1, element_bytes=2):
    """Uniform GQA with no PP, DCP or PCP. One full-context sequence."""
    _positive(tp, q_heads, kv_heads, head_dim, layers, context, tokens, element_bytes)
    if q_heads % kv_heads or q_heads % tp or max(kv_heads, tp) % min(kv_heads, tp):
        raise ValueError("need Q divisible by KV and TP, and KV divisible by TP or vice versa")
    if tp > 1024:
        raise ValueError("this report lists at most 1024 ranks")
    nq, nk = q_heads // tp, max(1, kv_heads // tp)
    copies = max(1, tp // kv_heads)
    owners = []
    for rank in range(tp):
        first_kv = (rank // copies) * nk
        owners.append({"rank": rank, "q_range": [rank * nq, (rank + 1) * nq],
                       "kv_range": [first_kv, first_kv + nk]})
    cache = 2 * layers * context * nk * head_dim * element_bytes
    hidden = q_heads * head_dim
    return {
        "tp": tp, "heads": owners, "copies_per_kv_head": copies,
        "kv_bytes_per_rank": cache, "kv_bytes_group": cache * tp,
        "qkv_weight_bytes_per_rank_per_layer": hidden * (nq + 2 * nk) * head_dim * element_bytes,
        "one_all_reduce": wire_budget("all_reduce", tokens * hidden, tp, element_bytes),
    }
