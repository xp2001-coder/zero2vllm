"""Serial link model for a variable-size object manifest, not a device benchmark."""
from math import isfinite


MIB = 1 << 20
OBJECTS = (("cpu", 1), ("cpu", 1), ("cpu", 1), ("remote", 8), ("miss", 5), ("cpu", 1))


def inventory(objects):
    if not objects or any(t not in ("cpu", "remote", "miss") or n <= 0 for t, n in objects):
        raise ValueError("invalid inventory")
    sizes = [n for t, n in objects if t != "miss"]
    total = sum(n for _, n in objects)
    return dict(objects=len(objects), hit_objects=len(sizes), bytes=total*MIB,
                hit_bytes=sum(sizes)*MIB, object_rate=round(len(sizes)/len(objects), 6),
                byte_rate=round(sum(sizes)/total, 6))


def scenario(objects, allowed, remote_rate, hide_us):
    """Stop at the first unavailable object. Use 250 us/MiB as a compute proxy."""
    if not 0 < remote_rate <= 100000 or hide_us < 0 or not isfinite(hide_us):
        raise ValueError("invalid transfer assumptions")
    selected = []
    for tier, size in objects:
        if tier == "miss" or tier not in allowed:
            break
        selected.append((tier, size))
    moved = sum(n for _, n in selected)
    remote = [n for t, n in selected if t == "remote"]
    fetch_us = len(remote) * 250 + sum(remote) * 1000 / remote_rate
    copy_us = len(selected) * 50 + moved * 1000 / 16
    exposed_us = max(0.0, fetch_us + copy_us - hide_us)
    compute_us = (sum(n for _, n in objects) - moved) * 250
    return dict(prefix_objects=len(selected), network_bytes=sum(remote)*MIB,
                h2d_bytes=moved*MIB, fetch_us=round(fetch_us, 4),
                copy_us=round(copy_us, 4), exposed_us=round(exposed_us, 4),
                suffix_us=compute_us, total_us=round(exposed_us + compute_us, 4))


def run_lab(remote_rate=2, hide_us=0, gpu_mib=20):
    if gpu_mib < 1:
        raise ValueError("expected a positive GPU budget")
    lookup = inventory(OBJECTS)
    plans = {name: scenario(OBJECTS, tiers, remote_rate, hide_us)
             for name, tiers in (("cold", ()), ("local", ("cpu",)),
                                 ("tiered", ("cpu", "remote")))}
    fits = lookup["bytes"] <= gpu_mib*MIB
    return dict(objects=[dict(tier=t, mib=s) for t, s in OBJECTS], lookup=lookup,
                remote_mib_per_ms=remote_rate, hide_us=hide_us, plans=plans,
                gpu_budget_bytes=gpu_mib*MIB, gpu_required_bytes=lookup["bytes"],
                fits=fits, choice=min(plans, key=lambda k: plans[k]["total_us"]) if fits else None)
