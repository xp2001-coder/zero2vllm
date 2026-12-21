"""Model one uniform page pool with full, sliding and recurrent groups."""


def pages_for(start, stop, block):
    if block <= 0 or not 0 <= start <= stop:
        raise ValueError("invalid interval or block")
    if start == stop:
        return []
    return list(range(start // block, (stop - 1) // block + 1))


def joint_hit(limit, boundaries):
    """Reduce a candidate until every group can resume exactly there."""
    if limit < 0 or not boundaries or any(0 not in points for points in boundaries.values()):
        raise ValueError("each group must allow restarting from zero")
    steps = []
    candidate = limit
    while True:
        previous = candidate
        for name, points in boundaries.items():
            value = max(p for p in points if p <= candidate)
            if value < candidate:
                steps.append(dict(group=name, before=candidate, after=value))
                candidate = value
        if candidate == previous:
            return dict(steps=steps, hit=candidate)


def run_lab(length=14, block=4, window=5):
    if not 1 <= length <= 2048 or block <= 0 or window <= 0:
        raise ValueError("length in 1..2048 and positive block/window required")
    # A teaching allocator, not a vLLM grouping heuristic.
    sizes = {"full": 8*block, "swa": 12*block, "ssm": 28}
    page = ((max(sizes.values()) + 15) // 16) * 16
    rows = []
    next_page = 0
    for name, start, width in (("full", 0, 8), ("swa", max(0, length-window+1), 12),
                               ("ssm", length, None)):
        logical = pages_for(start, length, block) if width else [length]
        live = (length-start)*width if width else sizes[name]
        count = len(logical)
        physical = list(range(next_page, next_page+count))
        next_page += count
        raw = count * sizes[name]
        rows.append(dict(group=name, interval=[start, length] if width else None,
                         logical_or_checkpoint=logical, physical=physical, live=live,
                         slack=raw-live, padding=count*page-raw, allocated=count*page))
    # Separate historical fixture: an earlier checkpoint need not exist.
    recovery = {"full": [0, 4, 8, 12], "swa": [0, 4, 12], "ssm": [0, 4, 8]}
    return dict(length=length, block=block, window=window, page_bytes=page, groups=rows,
                alias={"full_reader": "full"}, allocated=page*next_page,
                live=sum(r["live"] for r in rows), recovery=recovery,
                joint=joint_hit(12, recovery))
