"""Separate persistent compilation artifacts from per-process graph captures."""
def process(sizes, buckets, persistent, identity):
    captures, rows = set(), []
    for n in sizes:
        bucket = next((b for b in buckets if b >= n), None)
        # Assume shape-specialized capture paths and a single dynamic overflow path.
        shape = bucket or "dynamic"
        key = (*identity, shape)
        new_code = key not in persistent
        persistent.add(key)
        capture = bucket is not None and bucket not in captures
        if capture:
            captures.add(bucket)
        rows.append({"tokens": n, "compile_key": list(key), "bucket": bucket,
                     "padding": (bucket or n)-n, "compile": new_code, "warm_and_capture": capture,
                     "units": (bucket or n)+40*new_code+12*capture+(5 if bucket is None else 1)})
    return {"rows": rows, "compiled": sum(r["compile"] for r in rows), "captured": len(captures),
            "padding": sum(r["padding"] for r in rows), "units": sum(r["units"] for r in rows)}


def run_lab(sizes=(3,4,5,8,3,9), buckets=(4,8), change="none"):
    if not 1 <= len(sizes) <= 256 or not 1 <= len(buckets) <= 32 or any(
            type(v) is not int or not 1 <= v <= 65536 for v in (*sizes, *buckets)):
        raise ValueError("use positive lengths up to 65536, at most 256 batches and 32 buckets")
    if sorted(set(buckets)) != list(buckets):
        raise ValueError("pass distinct, increasing bucket sizes")
    base = {"source": "v1", "dtype": "fp16", "layout": "row"}
    variants = {"source": "v2", "dtype": "bf16", "layout": "column"}
    if change not in (*variants, "none"):
        raise ValueError("unknown change")
    cache = set()
    first = process(sizes, buckets, cache, tuple(base.values()))
    if change != "none":
        base[change] = variants[change]
    second = process(sizes, buckets, cache, tuple(base.values()))
    steady = sum((r["bucket"] or r["tokens"])+(1 if r["bucket"] else 5) for r in second["rows"])
    return {"kind": "illustrative cost units and keys", "change": change,
            "cold_process": first, "new_process": second, "same_process_next_cycle": steady,
            "persistent_entries": len(cache)}
