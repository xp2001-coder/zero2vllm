"""Find the smallest ordered batch pair exposing stale tokens in a vision graph buffer."""
from itertools import combinations

# Each image contributes a variable number of patch tokens.
TRACE = ((2,2), (5,), (3,), (2,1,1), (9,))


def replay(trace, budgets, items, stale):
    buffers, rows = {}, []
    for patches in trace:
        if not patches or any(type(n) is not int or not 1 <= n <= 4096 for n in patches):
            raise ValueError("expected 1..4096 tokens per item")
        x = [i+1 for i, n in enumerate(patches) for _ in range(n)]
        bucket = next((b for b in budgets if len(x)<=b), None)
        if len(patches) > items or bucket is None:
            why = "item_limit" if len(patches)>items else "token_limit"
            rows.append({"items": list(patches), "route": why, "match": True,
                         "reference": sum(x), "output": sum(x)})
            continue
        storage = buffers.setdefault(bucket, [0]*bucket)
        storage[:len(x)] = x
        # The deliberately incorrect path reduces the entire capacity.
        output = sum(storage if stale else storage[:len(x)])
        rows.append({"items": list(patches), "route": "capture", "budget": bucket,
                     "valid": len(x), "tail": storage[len(x):], "output": output,
                     "reference": sum(x), "match": output == sum(x)})
    return rows


def run_lab(budgets=(4,8), items=2, fault="stale"):
    if not 1 <= len(budgets) <= 16 or any(type(x) is not int or not 1 <= x <= 4096 for x in budgets):
        raise ValueError("use 1..16 budgets in 1..4096")
    if list(budgets) != sorted(set(budgets)) or type(items) is not int or not 1 <= items <= 8:
        raise ValueError("budgets must increase and item limit must be in 1..8")
    if fault not in ("stale", "none"):
        raise ValueError("unknown fault")
    def run(indices):
        return replay([TRACE[i] for i in indices], budgets, items, fault=="stale")
    rows = run(range(len(TRACE)))
    smallest = None
    if any(not r["match"] for r in rows):
        smallest = next(list(idx) for size in range(1,len(TRACE)+1)
                        for idx in combinations(range(len(TRACE)),size)
                        if any(not r["match"] for r in run(idx)))
    return {"kind": "injected vision buffer fault on CPU, not an engine defect",
            "budgets": list(budgets), "max_items": items, "fault": fault, "trace": rows,
            "shortest_failing_indices": smallest, "reproducer": run(smallest) if smallest else []}
