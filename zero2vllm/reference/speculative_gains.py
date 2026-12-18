"""Greedy speculation replay with a separate, synthetic serial decode cost model."""

from .speculative_cache import PREFIX, predict


PREFIXES = {"A": (3, *PREFIX[1:]), "B": PREFIX}
# Fixtures keyed by committed length, not a second model or a measured draft trace.
DRAFT_IDS = {"A": (5, 1, 3, 7) * 3, "B": (1, 3, 7, 5) * 3}
DRAFT_ROWS = {("B", 0): (1, 1, 0), ("B", 6): (7, 5, 0)}
TARGET_MS = 10
VERIFY_POSITION_MS = 1
CONTROL_MS = 2


def verify(history, draft):
    """Score the whole proposal, but commit only through the first correction or bonus."""
    choices = [predict([*history, *draft[:i]]) for i in range(len(draft) + 1)]
    accepted = next((i for i, token in enumerate(draft) if token != choices[i]), len(draft))
    return {
        "draft_ids": list(draft),
        "target_ids": choices,
        "accepted": accepted,
        "output_ids": [*draft[:accepted], choices[accepted]],
    }


def replay(name, k, output_tokens=12):
    """Start after the anchor and reserve one output slot per round for the target."""
    if type(k) is not int or not 0 <= k <= 3:
        raise ValueError("k must be an integer from 0 to 3")
    if type(output_tokens) is not int or not 1 <= output_tokens <= len(DRAFT_IDS[name]):
        raise ValueError("output_tokens must be an integer from 1 to 12")
    prefix = PREFIXES[name]
    anchor = predict(prefix)
    outputs, rounds = [], []
    while len(outputs) < output_tokens:
        start = len(outputs)
        d = min(k, output_tokens - start - 1)
        row = DRAFT_ROWS.get((name, start), DRAFT_IDS[name][start:start + d])
        step = verify([*prefix, anchor, *outputs], row[:d])
        rounds.append({"start": start, **step})
        outputs.extend(step["output_ids"])
    return {"output_ids": outputs, "rounds": rounds}


def _ratio(a, b):
    return round(a / b, 8) if b else None


def by_position(rounds, k):
    """A later position can be scored in parallel yet unreachable after a rejection."""
    positions = []
    for j in range(1, k + 1):
        offered = [r for r in rounds if len(r["draft_ids"]) >= j]
        reached = sum(r["accepted"] >= j - 1 for r in offered)
        accepted = sum(r["accepted"] >= j for r in offered)
        positions.append({
            "position": j, "offered": len(offered), "reached": reached, "accepted": accepted,
            "accepted_per_offered": _ratio(accepted, len(offered)),
            "accepted_per_reached": _ratio(accepted, reached),
            "accepted_per_round": _ratio(accepted, len(rounds)),
        })
    return positions


def summarize(rounds, draft_ms):
    """Price a fixed replay. A zero-width round pays only for one target token."""
    if not 0 <= draft_ms <= 1000 or round(draft_ms, 6) != draft_ms:
        raise ValueError("draft_ms must be between 0 and 1000 with up to six decimal places")
    widths = [len(r["draft_ids"]) for r in rounds]
    offered = sum(widths)
    accepted = sum(r["accepted"] for r in rounds)
    outputs = sum(len(r["output_ids"]) for r in rounds)
    speculative = sum(d > 0 for d in widths)
    baseline = TARGET_MS * outputs
    target = TARGET_MS * (len(rounds) - speculative)
    verify_ms = TARGET_MS * speculative + VERIFY_POSITION_MS * offered
    control = CONTROL_MS * speculative
    fixed = target + verify_ms + control
    draft = round(offered * draft_ms, 6)
    total = round(fixed + draft, 6)
    return {
        "rounds": len(rounds), "offered": offered, "accepted": accepted,
        "acceptance": _ratio(accepted, offered), "output_tokens": outputs,
        "output_per_round": _ratio(outputs, len(rounds)),
        "cost_ms": {"target_only": target, "draft": draft, "verify": verify_ms, "control": control},
        "total_ms": total, "output_tokens_per_second": _ratio(1000 * outputs, total),
        "speedup": _ratio(baseline, total),
        "break_even_draft_ms": _ratio(baseline - fixed, offered),
    }


def price_case(traces, k, draft_ms):
    """Pool raw counts and times, and separately compute the mean request acceptance."""
    requests = {name: summarize(t["rounds"], draft_ms) for name, t in traces.items()}
    rounds = [r for t in traces.values() for r in t["rounds"]]
    rates = [r["accepted"] / r["offered"] for r in requests.values() if r["offered"]]
    return {
        "k": k, "draft_ms": draft_ms,
        **summarize(rounds, draft_ms),
        "macro_acceptance": _ratio(sum(rates), len(rates)),
        "positions": by_position(rounds, k), "requests": requests,
    }
