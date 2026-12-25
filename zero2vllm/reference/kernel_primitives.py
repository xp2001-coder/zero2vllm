"""CPU reference ladder for strided addition, reductions and causal attention."""

import math
import platform
import statistics
import time


def strided_add(x, y, size, stride, tile):
    if min(size, stride, tile) < 1 or min(len(x), len(y)) <= (size - 1) * stride:
        raise ValueError("invalid extent or stride")
    out = [None] * (size * stride)
    for start in range(0, size, tile):
        for lane in range(tile):
            i = start + lane
            if i < size:
                out[i * stride] = x[i * stride] + y[i * stride]
    return out


def probabilities(row, limit, tile):
    if not 1 <= limit <= len(row) or tile < 1:
        raise ValueError("invalid visible prefix or tile")
    padded = math.ceil(len(row) / tile) * tile
    scores = [row[j] if j < limit else -math.inf for j in range(padded)]
    peak = max(scores)
    exps = [math.exp(s - peak) for s in scores]
    total = sum(exps)
    return [v / total for v in exps[:len(row)]]


def matmul(a, b, tile):
    m, k, n = len(a), len(b), len(b[0]) if b else 0
    if (min(m, k, n, tile) < 1 or any(len(r) != k for r in a)
            or any(len(r) != n for r in b)):
        raise ValueError("incompatible matrix dimensions")
    out = [[0.0] * n for _ in range(m)]
    for row in range(0, m, tile):
        for col in range(0, n, tile):
            for base in range(0, k, tile):
                for i in range(row, min(m, row + tile)):
                    for j in range(col, min(n, col + tile)):
                        for h in range(base, min(k, base + tile)):
                            out[i][j] += a[i][h] * b[h][j]
    return out


def check_attention(tile):
    q = [[1, 0, 1], [0, 1, -1], [1, 2, -1]]
    k = [[1, 2, 1], [0, 0, 1], [4, 0, 1], [1, 1, 2], [7, 9, 1]]
    v = [[i, 1-i] for i in range(len(k))]
    scale = 1 / math.sqrt(3)
    scores = matmul(q, list(zip(*k)), tile)
    probs = [probabilities([s * scale for s in row], i + 3, tile)
             for i, row in enumerate(scores)]
    output = matmul(probs, v, tile)
    # Independent oracle on each visible prefix, using small bounded scores.
    for i, query in enumerate(q):
        weights = [math.exp(sum(a * b for a, b in zip(query, key)) * scale)
                   for key in k[:i+3]]
        for j, actual in enumerate(output[i]):
            expected = sum(w * val[j] for w, val in zip(weights, v)) / sum(weights)
            if not math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0):
                raise ArithmeticError("attention mismatch")
    return [[round(x, 9) for x in row] for row in output]


def run_lab(tile=4, stride=2, repeats=0):
    if not 1 <= tile <= 256 or not 1 <= stride <= 16 or not 0 <= repeats <= 100:
        raise ValueError("tile 1..256, stride 1..16, repeats 0..100")
    size = 4099
    x = [i if i % stride == 0 else math.nan for i in range(size * stride)]
    y = [3 - i if i % stride == 0 else math.nan for i in range(size * stride)]
    out = strided_add(x, y, size, stride, tile)
    if any(v != (None if i % stride else 3) for i, v in enumerate(out)):
        raise ArithmeticError("wrong store or stride")
    row = probabilities([-1002, -1002, 999], 2, tile)
    matrix = matmul([[1, 2, 3], [2, 1, 0]], [[1, 2], [0, 1], [1, 0]], tile)
    result = dict(size=size, tile=tile, stride=stride, masked_lanes=(-size) % tile,
                  untouched=out.count(None), checksum=sum(out[::stride]),
                  probabilities=row, matmul=matrix, attention=check_attention(tile))
    if repeats:
        samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            strided_add(x, y, size, stride, tile)
            samples.append(time.perf_counter_ns() - start)
        result.update(system=platform.system(), processor=platform.processor(),
                      python=platform.python_version(), timer="CPU perf_counter_ns",
                      samples_ns=samples, median_ns=statistics.median(samples))
    return result
