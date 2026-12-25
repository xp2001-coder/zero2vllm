"""Compare expanded and absorbed MLA on fixed or selected key positions."""

import math


LATENT = ((0, 0), (2, 1), (1, 3), (4, 0), (0, 2))
POSITION = (0, 0, 1, -1, 0)
UK = ((2, 1), (1, 2))
UV = ((1, -1), (2, 1))
QUERY = (1, -1)
INDEX = (0, 1)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def project(x, matrix):
    return [dot(x, col) for col in zip(*matrix, strict=True)]


def mix(weights, vectors):
    return [math.fsum(w * v for w, v in zip(weights, col, strict=True))
            for col in zip(*vectors, strict=True)]


def softmax(logits):
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    return [w / math.fsum(weights) for w in weights]


def compare(ids):
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids) or any(
        type(i) is not int or not 0 <= i < len(LATENT) for i in ids
    ):
        raise ValueError("expected unique valid positions")
    expanded = [dot(QUERY, project(LATENT[i], UK)) + POSITION[i] for i in ids]
    values = [project(LATENT[i], UV) for i in ids]
    dense = mix(softmax(expanded), values)

    absorbed_q = [dot(QUERY, row) for row in UK]
    logits = [dot(absorbed_q, LATENT[i]) + POSITION[i] for i in ids]
    context = mix(softmax(logits), [LATENT[i] for i in ids])
    absorbed = project(context, UV)
    error = max(abs(x - y) for x, y in zip(absorbed, dense))
    if expanded != logits or error > 1e-12:
        raise ArithmeticError("absorption mismatch")
    return dict(ids=ids, logits=logits, expanded=dense, absorbed=absorbed, error=error)


def run_lab(top_k=2, visible=5):
    if not 1 <= top_k <= visible <= len(LATENT):
        raise ValueError("expected 1 <= top-k <= visible <= 5")
    full = compare(range(visible))
    probs = softmax(full["logits"])
    index_scores = [dot(INDEX, c) for c in LATENT[:visible]]
    ids = sorted(range(visible), key=lambda i: (-index_scores[i], i))[:top_k]
    selected = compare(ids)
    gap = max(abs(x - y) for x, y in zip(full["absorbed"], selected["absorbed"]))
    return dict(index_scores=index_scores, full=full, selected=selected,
                retained_mass=math.fsum(probs[i] for i in ids), selection_error=gap,
                latent_elements=visible * 2, position_elements=visible,
                gathered_elements=top_k * 3)
