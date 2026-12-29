"""A two-rank MoE replay. Only the replica index rule mirrors vLLM's Triton path."""

from itertools import combinations

from zero2vllm.reference.moe_routing import ROUTES


BASE = ((0, 1), (2, 3))
REPLICAS = ((0, 3, 2), (2, 1, 0))
EXPERT_MIB = 8


def _integer(name, value, lower, upper=None):
    if type(value) is not int or value < lower or (upper is not None and value > upper):
        raise ValueError(f"invalid {name}: {value}")


def replay(layout, *, swapped=False, drift=False, weights=None):
    """Count physical work and evaluate scalar experts F_e(x) = (e+1)x.

    weights optionally describes the actual contents of the slots, deliberately
    separate from the map used by the dispatcher to expose a stale-weight bug.
    """
    if len(layout) != 2 or not layout[0] or len(layout[0]) != len(layout[1]):
        raise ValueError("expected two ranks with equal positive slot counts")
    width = len(layout[0])
    mapping = [e for row in layout for e in row]
    if set(mapping) != set(range(4)) or any(type(e) is not int for e in mapping):
        raise ValueError("the four logical experts must all be present")
    if weights is None:
        weights = layout
    if len(weights) != 2 or any(len(row) != width for row in weights):
        raise ValueError("weight layout shape mismatch")
    resident = [e for row in weights for e in row]
    if any(type(e) is not int or not 0 <= e < 4 for e in resident):
        raise ValueError("invalid resident expert")

    copies = [[p for p, expert in enumerate(mapping) if expert == e] for e in range(4)]
    physical = [0] * len(mapping)
    logical = [0] * 4
    result = [0.0] * 4
    expected = [0.0] * 4
    remote = 0
    visits = []
    order = (1, 0, 2, 3) if swapped else (0, 1, 2, 3)
    for row, token in enumerate(order):
        source, local = divmod(row, 2)
        x = token + 1
        for expert, gate in ROUTES[token]:
            if drift:
                expert = (0, 2, 3, 1)[expert]
            # Each source runs its own top-k invocation with two token rows.
            h = (local * 2654435769) & 0xFFFFFFFF
            slots = copies[expert]
            p = slots[h % len(slots)]
            logical[expert] += 1
            physical[p] += 1
            remote += p // width != source
            visits.append([token, expert, p])
            result[token] += gate * (resident[p] + 1) * x
            expected[token] += gate * (expert + 1) * x
    loads = [sum(physical[:width]), sum(physical[width:])]
    return {
        "slot_experts": mapping, "visits_token_expert_slot": visits,
        "expert_load": logical, "slot_load": physical, "rank_load": loads,
        "balancedness": sum(loads) / (2 * max(loads)), "remote_pairs": remote,
        "output": result, "reference": expected, "correct": result == expected,
    }


def plan(load):
    """Exhaust the six ways to assign two of four unique experts to rank 0."""
    if len(load) != 4:
        raise ValueError("expected four expert counts")
    for count in load:
        _integer("expert count", count, 0)
    candidates = []
    for left in combinations(range(4), 2):
        right = tuple(e for e in range(4) if e not in left)
        targets = (left, right)
        peak = max(sum(load[e] for e in row) for row in targets)
        moves = sum(len(set(new) - set(old)) for new, old in zip(targets, BASE))
        candidates.append((peak, moves, targets))
    _, _, targets = min(candidates)
    # Keep each surviving local expert in its original slot.
    layout = []
    for new, old in zip(targets, BASE):
        incoming = iter(sorted(set(new) - set(old)))
        layout.append(tuple(e if e in new else next(incoming) for e in old))
    return tuple(layout)


def migration(*, steps=8, drift_after=None, transfer_mib_ms=16, hide_percent=80, remote_us=0):
    """Estimate exposed cost and replay future batches after the map switch."""
    _integer("steps", steps, 1)
    if drift_after is None:
        drift_after = steps
    _integer("drift_after", drift_after, 0, steps)
    _integer("transfer_mib_ms", transfer_mib_ms, 1)
    _integer("hide_percent", hide_percent, 0, 100)
    _integer("remote_us", remote_us, 0)
    old = replay(BASE)
    new_layout = plan(old["expert_load"])
    new = replay(new_layout)
    drift_old = replay(BASE, drift=True)
    drift_new = replay(new_layout, drift=True)
    moved = sum(len(set(b) - set(a)) for a, b in zip(BASE, new_layout))
    mib = moved * EXPERT_MIB
    transfer = (mib * 1000 + transfer_mib_ms - 1) // transfer_mib_ms
    switch = 200 if moved else 0
    exposed = switch + transfer - transfer * hide_percent // 100

    def cost(row):
        return 100 * max(row["rank_load"]) + remote_us * row["remote_pairs"]

    gain = cost(old) - cost(new)
    drift_gain = cost(drift_old) - cost(drift_new)
    before = drift_after * cost(old) + (steps - drift_after) * cost(drift_old)
    after = exposed + drift_after * cost(new) + (steps - drift_after) * cost(drift_new)
    return {
        "steps": steps, "drift_after": drift_after, "remote_us": remote_us,
        "transfer_mib_ms": transfer_mib_ms, "hide_percent": hide_percent,
        "moved_mib": mib, "transfer_us": transfer, "switch_us": switch,
        "exposed_us": exposed, "stable_saving_us_per_step": gain,
        "drift_saving_us_per_step": drift_gain,
        "first_strict_win_if_stable": exposed // gain + 1 if gain > 0 else None,
        "stay_us": before, "move_us": after, "net_saved_us": before - after,
        "initial": old, "rearranged": new, "drift_initial": drift_old,
        "drift_rearranged": drift_new, "stale_weights": replay(new_layout, weights=BASE),
    }


def slot_screen(ranks, slots_per_rank=3):
    """Capacity only. This does not change a live group or recover weights."""
    _integer("ranks", ranks, 1)
    _integer("slots_per_rank", slots_per_rank, 1)
    slots = ranks * slots_per_rank
    return {
        "ranks": ranks, "slots_per_rank": slots_per_rank, "slots": slots,
        "margin": slots - 4, "fits": slots >= 4,
        "single_layer_mib": slots * EXPERT_MIB,
    }
