"""Integer collective semantics and one-way payload budgets in group-rank order."""


def _check_rows(rows, *, equal=True):
    if not isinstance(rows, (tuple, list)) or not rows:
        raise ValueError("need a non-empty rank group")
    for row in rows:
        if not isinstance(row, (tuple, list)) or any(type(x) is not int for x in row):
            raise ValueError("each rank supplies a vector of integers")
        if equal and len(row) != len(rows[0]):
            raise ValueError("expected the same vector length on every rank")


def _chunk(n, p):
    if n % p:
        raise ValueError("equal chunks require a full length divisible by the group size")
    return n // p


def all_reduce(rows):
    """Sum like positions and give every rank an independent copy."""
    _check_rows(rows)
    total = [sum(column) for column in zip(*rows)]
    return [total.copy() for _ in rows]


def all_gather(rows):
    """Concatenate equal-length local shards in group-rank order."""
    _check_rows(rows)
    full = [item for row in rows for item in row]
    return [full.copy() for _ in rows]


def reduce_scatter(rows):
    """Rank j keeps only the sum over chunk j of each input."""
    _check_rows(rows)
    width = _chunk(len(rows[0]), len(rows))
    return [
        [sum(row[i] for row in rows) for i in range(j * width, (j + 1) * width)]
        for j in range(len(rows))
    ]


def _check_counts(counts):
    _check_rows(counts)
    if len(counts[0]) != len(counts) or any(n < 0 for row in counts for n in row):
        raise ValueError("send_counts must be a square matrix of nonnegative counts")


def all_to_all(rows, send_counts=None):
    """Split by destination, then concatenate incoming chunks in source order."""
    _check_rows(rows, equal=send_counts is None)
    p = len(rows)
    if send_counts is None:
        width = _chunk(len(rows[0]), p)
        send_counts = [[width] * p for _ in rows]
    _check_counts(send_counts)
    if len(send_counts) != p:
        raise ValueError("need one send-count row per source")
    outputs = [[] for _ in rows]
    for row, counts in zip(rows, send_counts):
        if sum(counts) != len(row):
            raise ValueError("send counts must cover the entire source vector")
        start = 0
        for destination, count in enumerate(counts):
            outputs[destination].extend(row[start:start + count])
            start += count
    return outputs


def wire_budget(op, full_elements, group_size, element_bytes=2):
    """Equal ring chunks or direct equal all-to-all, excluding self transfers.

    full_elements counts one rank's full output for all_gather and one rank's
    input for the other operations. This models payload, not physical traffic.
    """
    if op not in ("all_reduce", "reduce_scatter", "all_gather", "all_to_all"):
        raise ValueError(f"unknown collective: {op}")
    if (type(group_size) is not int or group_size < 1
            or type(element_bytes) is not int or element_bytes < 1
            or type(full_elements) is not int or full_elements < 0):
        raise ValueError("need positive group and element sizes and a nonnegative element count")
    chunk_bytes = _chunk(full_elements, group_size) * element_bytes
    phases = 2 if op == "all_reduce" else 1
    sent = phases * (group_size - 1) * chunk_bytes
    return {
        "send_per_rank": sent, "recv_per_rank": sent,
        "group_send": group_size * sent, "group_recv": group_size * sent,
    }


def exchange_budget(send_counts, element_bytes=2):
    """Direct all-to-all traffic with arbitrary counts indexed by [source][destination]."""
    _check_counts(send_counts)
    if type(element_bytes) is not int or element_bytes < 1:
        raise ValueError("need a positive integer element size")
    sent = [0] * len(send_counts)
    received = [0] * len(send_counts)
    for src, counts in enumerate(send_counts):
        for dst, n in enumerate(counts):
            if src != dst:
                sent[src] += n * element_bytes
                received[dst] += n * element_bytes
    return {
        "send_per_rank": sent, "recv_per_rank": received,
        "group_send": sum(sent), "group_recv": sum(received),
    }


def demo():
    """Run the same two local vectors through four independent operations."""
    rows = [[1, 2, 3, 4], [10, 20, 30, 40]]
    outputs = {
        "all_reduce": all_reduce(rows),
        "all_gather": all_gather(rows),
        "reduce_scatter": reduce_scatter(rows),
        "all_to_all": all_to_all(rows),
    }
    element_bytes = 2
    wire = {}
    for op, result in outputs.items():
        full = len(result[0]) if op == "all_gather" else len(rows[0])
        wire[op] = wire_budget(op, full, len(rows), element_bytes)
    return {
        "group": [4, 5], "inputs": rows, "outputs": outputs,
        "element_bytes": element_bytes, "wire_bytes": wire,
    }
