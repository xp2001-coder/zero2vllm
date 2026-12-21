"""Logical slots and byte addresses in dense, unpadded toy KV caches."""
from math import prod


LAYOUTS = ("LBHNC", "LBNHC", "LHBNC", "BLHNC", "BLNHC", "BHLNC")
SHAPE = dict(L=2, B=10, H=2, N=4, C=8)


def locate(position, table, block):
    if block < 1 or not 0 <= position < len(table) * block:
        raise ValueError("invalid block size or position")
    logical, offset = divmod(position, block)
    page = table[logical]
    if page < 0:
        raise ValueError("padding has no writable slot")
    return dict(logical=logical, page=page, offset=offset, slot=page * block + offset)


def strides(layout, shape):
    """Return byte strides by axis. The final axis counts bytes."""
    if layout not in LAYOUTS or any(shape[a] < 1 for a in layout):
        raise ValueError("unexpected layout or extent")
    return {a: prod(shape[b] for b in layout[i + 1:]) for i, a in enumerate(layout)}


def address(coord, steps, shape=SHAPE):
    if any(not 0 <= coord[a] < shape[a] for a in shape):
        raise ValueError("coordinate outside cache")
    return sum(coord[a] * steps[a] for a in shape)


def audit_layout(layout, table, position):
    steps = strides(layout, SHAPE)
    data = bytearray(prod(SHAPE.values()))
    for t in range(len(table) * SHAPE["N"]):
        item = locate(t, table, SHAPE["N"])
        for h in range(SHAPE["H"]):
            coord = dict(L=1, B=item["page"], H=h, N=item["offset"], C=0)
            data[address(coord, steps)] = 1 + 2 * t + h
    # Independent gather: read whole pages in logical order, select head 1.
    gathered = [data[address(dict(L=1, B=p, H=1, N=n, C=0), steps)]
                for p in table for n in range(SHAPE["N"])]
    slot = locate(position, table, SHAPE["N"])
    probe = dict(L=1, B=slot["page"], H=1, N=slot["offset"], C=0)
    return dict(layout=layout, byte_strides=steps, probe=address(probe, steps),
                gathered=gathered, matches=gathered == list(range(2, len(gathered)*2+1, 2)))


def footprint(lengths, block, token_bytes=131072):
    if block < 1 or not lengths or min(lengths) < 1 or token_bytes < 1:
        raise ValueError("expected positive lengths, block and token bytes")
    pages = [(n + block - 1) // block for n in lengths]
    tails = [p * block - n for p, n in zip(pages, lengths)]
    slots = sum(pages) * block
    return dict(block=block, pages=pages, slots=slots, tails=tails,
                waste_fraction=round(sum(tails) / slots, 6),
                waste_bytes=sum(tails) * token_bytes, table_bytes=4 * sum(pages))


def run_lab(block=4, lengths="3,8,9,14"):
    requests = [int(n) for n in lengths.split(",")]
    table = [7, 2, 9]
    return dict(lengths=requests, token_bytes=131072,
                capacity=[footprint(requests, block * i) for i in (1, 2, 4)],
                mapping=dict(table=table, position=6, shape=SHAPE, **locate(6, table, 4)),
                layouts=[audit_layout(layout, table, 6) for layout in LAYOUTS])
