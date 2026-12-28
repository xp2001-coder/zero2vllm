"""Small, explicit MoE forward pass. No device, model download or framework required."""
from dataclasses import asdict, dataclass
from math import exp, fsum, isfinite, log

# X and gate columns are in feature order. The last feature affects experts only.
ROWS = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 2))
GATE = ((2, 0, 1, 0), (2, 2, 0, 0), (1, 0, 2, 0), (0, 0, 0, 0))
EXPERTS = len(GATE[0])

# Hand-computed top-2 fixture shared by the layout, transport and balancing labs.
ROUTES = (
    ((0, 0.75), (2, 0.25)),
    ((0, 0.50), (1, 0.50)),
    ((2, 0.75), (0, 0.25)),
    ((0, 0.75), (2, 0.25)),
)


@dataclass(frozen=True)
class Assignment:
    token: int
    slot: int
    expert: int
    weight: float


def select(logits, k, renormalize=True):
    """Softmax in a shifted coordinate system. Ties favor smaller ids here."""
    if type(k) is not int or not 1 <= k <= len(logits):
        raise ValueError("top-k must be between 1 and the number of experts")
    if not all(isfinite(x) for x in logits):
        raise ValueError("logits must be finite")
    peak = max(logits)
    mass = [exp(x - peak) for x in logits]
    ids = sorted(range(len(logits)), key=lambda e: (-logits[e], e))[:k]
    denom = fsum(mass[e] for e in ids) if renormalize else fsum(mass)
    return [(e, mass[e] / denom) for e in ids]


def route(k=2, renormalize=True):
    jobs = []
    for t, row in enumerate(ROWS):
        logits = [sum(a * b for a, b in zip(row, col, strict=True)) * log(3)
                  for col in zip(*GATE)]
        for j, (e, w) in enumerate(select(logits, k, renormalize)):
            jobs.append(Assignment(t, j, e, w))
    return jobs


def expert(e, row):
    # Four distinct linear maps with an easily recognized output coordinate.
    return [(e + 1) * v + (sum(row) if i == e else 0) for i, v in enumerate(row)]


def combine(jobs, values, shared=True):
    out = [[v / 2 if shared else 0.0 for v in row] for row in ROWS]
    for job, value in zip(jobs, values, strict=True):
        if len(value) != len(ROWS[job.token]):
            raise ValueError("expert output width differs from hidden size")
        for h, v in enumerate(value):
            out[job.token][h] += job.weight * v
    return out


def dense(jobs, shared):
    """Independent all-expert baseline. One matrix of scalar weights per batch."""
    weight = [[0.0] * EXPERTS for _ in ROWS]
    for job in jobs:
        weight[job.token][job.expert] = job.weight
    out = []
    for t, x in enumerate(ROWS):
        bank = [expert(e, x) for e in range(EXPERTS)]
        out.append([fsum(w * y for w, y in zip(weight[t], column, strict=True))
                    + (0.5 * x[h] if shared else 0) for h, column in enumerate(zip(*bank))])
    return out


def max_error(a, b):
    return max(abs(x - y) for u, v in zip(a, b, strict=True) for x, y in zip(u, v, strict=True))


def simulate(k=2, renormalize=True, shared=True):
    jobs = route(k, renormalize)
    order = sorted(range(len(jobs)), key=lambda i: jobs[i].expert)
    packed = [jobs[i] for i in order]
    values = [expert(j.expert, ROWS[j.token]) for j in packed]
    actual = combine(packed, values, shared)
    reference = dense(jobs, shared)
    wrong = combine(jobs, values, shared)  # lost the permutation
    counts = [sum(j.expert == e for j in jobs) for e in range(EXPERTS)]
    if max_error(actual, reference) > 1e-12 or sum(counts) != len(ROWS) * k:
        raise RuntimeError("dispatch lost an assignment or combined it incorrectly")
    return {
        "schema_version": 1, "scope": "CPU, toy linear experts, no capacity limit or dropping",
        "params": {"top_k": k, "renormalize": renormalize, "shared": shared},
        "input": ROWS, "routes": [asdict(j) for j in jobs],
        "count_by_expert": counts, "packed_to_flat": order, "packed_values": values,
        "output": actual, "dense_max_error": max_error(actual, reference),
        "wrong_order_output": wrong, "wrong_order_max_error": max_error(wrong, reference),
    }
