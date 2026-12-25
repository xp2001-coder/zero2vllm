"""Scalar paged decode, partition and prefix merging with optional CPU timing."""

import math
import platform
import statistics
import time


PAGE = 8


def state(query, pairs):
    if not pairs:
        return None
    scores = [query * key for key, _ in pairs]
    high = max(scores)
    weights = [math.exp(x - high) for x in scores]
    total = math.fsum(weights)
    value = math.fsum(w * v for w, (_, v) in zip(weights, pairs)) / total
    return value, high + math.log(total)


def merge(parts):
    valid = [p for p in parts if p is not None]
    if not valid:
        return None
    return state(1, [(lse, value) for value, lse in valid])


def make_batch(length, batch, prefix):
    """Store shared pages once and allocate suffix pages in reverse physical order."""
    shared = [(i % 9 - 4, i % 13) for i in range(prefix)]
    pages = [shared[i:i + PAGE] for i in range(0, prefix, PAGE)]
    requests = []
    for i in range(batch):
        size = length - i % 4
        suffix = [(j % 7 - 2, i - j % 5) for j in range(size - prefix)]
        table = list(range(prefix // PAGE))
        for offset in range(0, len(suffix), PAGE):
            table.append(len(pages))
            pages.append(suffix[offset:offset + PAGE])
        requests.append((1 - i % 3, size, table, shared + suffix))
    pages.reverse()
    for _, _, table, _ in requests:
        table[:] = [len(pages) - 1 - p for p in table]
    return pages, requests


def execute(mode, pages, requests, prefix, splits):
    def read(table, start, stop):
        return [pages[table[j // PAGE]][j % PAGE] for j in range(start, stop)]

    result = []
    if mode == "cascade":
        common = read(requests[0][2], 0, prefix)
    for q, size, table, _ in requests:
        if mode == "cascade":
            parts = [state(q, common), state(q, read(table, prefix, size))]
        elif mode == "split":
            width = math.ceil(size / splits)
            parts = [state(q, read(table, i, min(size, i + width)))
                     for i in range(0, size, width)]
        elif mode == "direct":
            result.append(state(q, read(table, 0, size)))
            continue
        else:
            raise ValueError("unknown reduction")
        result.append(merge(parts))
    return result


def run_lab(splits=4, prefix_pages=2, repeats=0):
    if not 1 <= splits <= 128 or not 0 <= prefix_pages <= 3 or not 0 <= repeats <= 100:
        raise ValueError("splits 1..128, prefix-pages 0..3, repeats 0..100")
    prefix = prefix_pages * PAGE
    rows = []
    for length in (32, 1024):
        for batch in (1, 8):
            pages, requests = make_batch(length, batch, prefix)
            expected = [state(q, pairs) for q, _, _, pairs in requests]
            tokens = sum(size for _, size, _, _ in requests)
            row = dict(length=length, batch=batch, pages=len(pages), direct_reads=tokens,
                       cascade_reads=tokens - prefix * (batch - 1),
                       first_two_tables=[r[2] for r in requests[:2]] if length == 32 else [])
            for mode in ("direct", "split", "cascade"):
                actual = execute(mode, pages, requests, prefix, splits)
                error = max(abs(x - y) for pair, ref in zip(actual, expected, strict=True)
                            for x, y in zip(pair, ref))
                if error > 1e-12:
                    raise ArithmeticError("paged reduction mismatch")
                stats = dict(pass_1e_12=True, first_output=round(actual[0][0], 9))
                if repeats:
                    samples = []
                    for _ in range(repeats):
                        start = time.perf_counter_ns()
                        execute(mode, pages, requests, prefix, splits)
                        samples.append(time.perf_counter_ns() - start)
                    stats.update(median_ns=statistics.median(samples), samples_ns=samples)
                row[mode] = stats
            rows.append(row)
    result = dict(page=PAGE, prefix=prefix, splits=splits, repeats=repeats, rows=rows)
    if repeats:
        result.update(python=platform.python_version(), system=platform.system(),
                      processor=platform.processor(), timer="CPU perf_counter_ns")
    return result
