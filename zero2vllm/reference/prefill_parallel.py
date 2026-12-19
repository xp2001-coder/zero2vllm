"""Single-request prefill layout with logical rank groups and synthetic KV pages."""

from zero2vllm.reference.collectives import wire_budget
from zero2vllm.reference.parallel_groups import RankGrid


def _positive(*args):
    if any(type(n) is not int or n < 1 for n in args):
        raise ValueError("expected positive integer dimensions")


def _position(pos):
    if type(pos) is not int or pos < 0:
        raise ValueError("positions and prefix lengths must be nonnegative integers")


def cache_slot(pos, blocks, block_size=4, degree=1, rank=0, interleave=1):
    """Return a local slot or None for a non-owner in a DCP-sharded group."""
    _position(pos)
    _positive(block_size, degree, interleave)
    if type(rank) is not int or not 0 <= rank < degree or block_size % interleave:
        raise ValueError("invalid DCP rank or interleave must divide block size")
    page, offset = divmod(pos, block_size * degree)
    stripe, within = divmod(offset, interleave)
    local_stripe, owner = divmod(stripe, degree)
    if rank != owner:
        return None
    if page >= len(blocks):
        raise ValueError("block table does not cover this position")
    _position(blocks[page])
    return blocks[page] * block_size + local_stripe * interleave + within


def plan(tokens=8, prefix=2, tp=2, pcp=2, dcp=1, block_size=4, interleave=2, row_bytes=16):
    """Mirror the paired-chunk rule for one prefill. Only DCP=1 or DCP=PCP."""
    _positive(tokens, tp, pcp, dcp, block_size, interleave, row_bytes)
    _position(prefix)
    if dcp not in (1, pcp):
        raise ValueError("this lab only covers DCP=1 or DCP=PCP")
    if block_size % interleave:
        raise ValueError("interleave must divide block size")
    if tp * pcp > 64 or tokens > 512 or prefix + tokens > 8192:
        raise ValueError("teaching limits: 64 ranks, 512 new and 8192 total positions")
    grid = RankGrid(dp=1, pp=1, pcp=pcp, tp=tp, dcp=dcp)
    chunks = 2 * pcp
    size = (tokens + chunks - 1) // chunks
    replicated = dcp > 1 and (chunks - 1) * size >= tokens
    queries = []
    for r in range(pcp):
        offsets = range(tokens) if replicated else (
            i for c in (r, chunks - 1 - r)
            for i in range(c * size, min(tokens, (c + 1) * size))
        )
        queries.append([prefix + i for i in offsets])

    # Gather pads to a common local row count. Only the first copy can write.
    width = max(map(len, queries))
    gathered = [p for rows in queries for p in rows + [None] * (width - len(rows))]
    restore = [None] * tokens
    write_positions = []
    for j, pos in enumerate(gathered):
        first = pos is not None and restore[pos - prefix] is None
        write_positions.append(pos if first else None)
        if first:
            restore[pos - prefix] = j
    if None in restore:
        raise RuntimeError("missing query row")
    restored = [gathered[i] for i in restore]
    pages = (prefix + tokens + block_size * dcp - 1) // (block_size * dcp)
    # Deliberately non-contiguous; physical IDs are local to each rank.
    blocks = ([7, 3, 9] + list(range(10, 10 + max(0, pages - 3))))[:pages]
    ranks = []
    for r in range(pcp):
        g = grid.rank(0, 0, r, 0)
        slots = [None if pos is None else cache_slot(
            pos, blocks, block_size, dcp, r % dcp, interleave
        ) for pos in write_positions]
        ranks.append({
            "pcp_rank": r, "tp_group": grid.groups(g)["tp"], "queries": queries[r],
            "causal_pairs": sum(q + 1 for q in queries[r]), "slots_in_gather_order": slots,
        })
    return {
        "params": dict(tokens=tokens, prefix=prefix, tp=tp, pcp=pcp, dcp=dcp,
                       block_size=block_size, interleave=interleave, row_bytes=row_bytes),
        "world_size": grid.total,
        "pcp_groups": [grid.groups(t)["pcp"] for t in range(tp)],
        "chunk_size": size, "replicated_prefill": replicated, "local_width": width,
        "ranks": ranks, "gathered_positions": gathered, "restore_index": restore,
        "restored_positions": restored, "block_table": blocks,
        "one_gather": wire_budget("all_gather", width * pcp, pcp, row_bytes),
    }
