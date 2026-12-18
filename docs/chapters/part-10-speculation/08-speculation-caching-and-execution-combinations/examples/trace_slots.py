"""Trace physical KV writes for two batches with equal token counts. Standard library."""

from itertools import accumulate


PAD = -1
BLOCK_SIZE = 4
# The examples use one attention group, private pages and no shared writes.
TABLES = {"A": (5, 2, 9), "B": (7, 3)}
STARTS = {"A": 6, "B": 2}


def local_position(position, *, ranks, rank, interleave, block_size=BLOCK_SIZE):
    """Map a sharded global token to this rank's local position, or None."""
    if (position < 0 or not 0 <= rank < ranks or interleave <= 0
            or block_size <= 0 or block_size % interleave):
        raise ValueError("check position, rank and interleave within a local block")
    stripe, offset = divmod(position, interleave)
    cycle, owner = divmod(stripe, ranks)
    return cycle * interleave + offset if owner == rank else None


def slot(blocks, position):
    """This example never maps real tokens to block zero (the null block)."""
    if position is None:
        return PAD
    if position < 0:
        raise ValueError("negative position")
    page, offset = divmod(position, BLOCK_SIZE)
    if page >= len(blocks) or blocks[page] <= 0:
        raise ValueError("no writable page")
    return blocks[page] * BLOCK_SIZE + offset


def layout(widths, capacity=8):
    """Widths include each request's anchor. Padding has no request owner."""
    if len(widths) != len(STARTS) or min(widths) < 1 or sum(widths) > capacity:
        raise ValueError("one positive width per request, within graph capacity")
    rows = []
    for request, width in zip(STARTS, widths, strict=True):
        start = STARTS[request]
        for pos in range(start, start + width):
            rows.append((request, pos, slot(TABLES[request], pos)))
    slots = [row[2] for row in rows]
    if len(set(slots)) != len(slots):
        raise ValueError("two writes alias a private slot")
    return {
        "boundaries": list(accumulate(widths, initial=0)),
        "rows": rows,
        "slots": slots + [PAD] * (capacity - len(slots)),
    }


def conflicts(batch, proposed_slots):
    """Compare each write to the current batch, including its padding tail."""
    return [i for i, (want, got) in enumerate(zip(batch["slots"], proposed_slots, strict=True))
            if want != got]


def main():
    first, second = layout((4, 2)), layout((2, 4))
    for step, batch in enumerate((first, second), 1):
        print("step", step, "boundaries", batch["boundaries"], "slots", batch["slots"])
    errors = conflicts(second, first["slots"])
    print("stale mapping: wrong rows", errors)
    i = errors[0]
    request, position, expected = second["rows"][i]
    print(f"row {i}: {request}[{position}] needs slot {expected}, got {first['slots'][i]}")
    for rank in (0, 1):
        positions = [local_position(p, ranks=2, rank=rank, interleave=2) for p in range(6, 10)]
        print(f"rank {rank}: local positions", positions)


if __name__ == "__main__":
    main()
