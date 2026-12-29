"""Expert ownership and an in-process dispatch/return reference for lesson 12.2."""
from dataclasses import asdict, dataclass

from zero2vllm.reference.moe_routing import EXPERTS, ROWS, dense, expert, max_error, route


def placement(experts, ranks, policy):
    """Each list maps local slot -> logical expert, including any extra copies."""
    if type(experts) is not int or type(ranks) is not int or not 1 <= ranks <= experts:
        raise ValueError("expected 1 <= ranks <= experts")
    if policy == "linear":
        q, rem = divmod(experts, ranks)
        starts = [r * q + min(rem, r) for r in range(ranks + 1)]
        return [list(range(a, b)) for a, b in zip(starts, starts[1:])]
    if policy == "round_robin":
        return [list(range(r, experts, ranks)) for r in range(ranks)]
    if policy == "replicate" and (experts, ranks) == (4, 2):
        return [[0, 1, 2], [2, 3, 0]]
    raise ValueError("use linear, round_robin or replicate (4 experts on 2 ranks only)")


@dataclass(frozen=True)
class Packet:
    source: int
    row: int
    slot: int
    dest: int
    local_expert: int
    weight: float


def _rows_per_rank(ranks):
    if type(ranks) is not int or ranks < 1 or len(ROWS) % ranks:
        raise ValueError("split four token rows evenly across 1, 2 or 4 ranks")
    return len(ROWS) // ranks


def dispatch(jobs, tables):
    """Local copies win, then the lowest owner rank. Send to exactly one copy."""
    per_source = _rows_per_rank(len(tables))
    packets = []
    for job in jobs:
        src, row = divmod(job.token, per_source)
        owners = [r for r, table in enumerate(tables) if job.expert in table]
        if not owners:
            raise ValueError(f"expert {job.expert} has no owner")
        dest = src if src in owners else owners[0]
        packets.append(Packet(src, row, job.slot, dest, tables[dest].index(job.expert),
                              job.weight))
    return sorted(packets, key=lambda p: (p.dest, p.local_expert))


def reconstruct(replies, ranks, k):
    """Replies can arrive in any order. Never identify a token by local row alone."""
    size = _rows_per_rank(ranks)
    seen = set()
    output = [[v / 2 for v in row] for row in ROWS]
    for packet, value in replies:
        key = (packet.source, packet.row, packet.slot)
        if key in seen:
            raise ValueError("duplicate reply")
        if not (0 <= packet.source < ranks and 0 <= packet.row < size and 0 <= packet.slot < k):
            raise ValueError("invalid reply address")
        seen.add(key)
        token = packet.source * size + packet.row
        if len(value) != len(ROWS[token]):
            raise ValueError("reply width differs from hidden size")
        for h, y in enumerate(value):
            output[token][h] += packet.weight * y
    if len(seen) != len(ROWS) * k:
        raise ValueError("missing reply")
    return output


def simulate(ranks=2, policy="linear", k=2):
    size = _rows_per_rank(ranks)
    tables = placement(EXPERTS, ranks, policy)
    jobs = route(k)
    packets = dispatch(jobs, tables)
    matrix = [[0] * ranks for _ in tables]
    replies = []
    remote = set()
    for p in packets:
        matrix[p.source][p.dest] += 1
        if p.dest != p.source:
            remote.add((p.source, p.row, p.dest))
        logical = tables[p.dest][p.local_expert]
        x = ROWS[p.source * size + p.row]
        replies.append((p, expert(logical, x)))
    actual = reconstruct(reversed(replies), ranks, k)
    err = max_error(actual, dense(jobs, shared=True))
    if err > 1e-12:
        raise RuntimeError("expert placement changed token outputs")
    return {
        "schema_version": 1, "scope": "CPU, simulated EP, equal input partitions, no wire timing",
        "params": {"ranks": ranks, "placement": policy, "top_k": k},
        "local_to_logical": tables, "physical_slots": sum(map(len, tables)),
        "packets": [asdict(p) for p in packets], "source_to_dest": matrix,
        "jobs_per_rank": list(map(sum, zip(*matrix))),
        "remote_jobs": len(packets) - sum(matrix[r][r] for r in range(ranks)),
        "remote_token_dest_pairs": len(remote), "output": actual, "dense_max_error": err,
    }
