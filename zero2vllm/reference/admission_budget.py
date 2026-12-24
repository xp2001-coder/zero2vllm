"""One-round resource ledger. Exclusive 16-position KV blocks, no eviction."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Limits:
    batched: int = 4096
    scheduled: int = 4096
    slots: int = 3
    blocks: int = 512
    encoder: int = 64
    draft: int = 0
    lookahead: int = 0
    model_len: int = 8192


def pages(positions):
    return (positions + 15) // 16


def ledger(limits, prompt=6000, encoder_cost=0, reserve_full=False):
    if min(asdict(limits).values()) < 0 or min(limits.scheduled, limits.slots,
                                                limits.batched, prompt, limits.model_len) < 1:
        raise ValueError("invalid capacity")
    if encoder_cost < 0:
        raise ValueError("negative encoder cost")
    left = {k: getattr(limits, k)
            for k in ("slots", "scheduled", "batched", "blocks", "encoder")}
    rows = []
    for name, context, need, enc in (("D1", 31, 1, 0), ("D2", 32, 1, 0),
                                     ("P", 0, prompt, encoder_cost)):
        caps = {"request": need, "scheduled": left["scheduled"],
                "input": max(0, left["batched"] - limits.draft)}
        amount = min(caps.values())
        pages_needed = pages(context + amount + limits.lookahead) - pages(context)
        checks = {"length": context + need + 1 <= limits.model_len,
                  "slot": left["slots"] > 0, "encoder": enc <= left["encoder"],
                  "tokens": amount > 0, "kv": pages_needed <= left["blocks"]}
        if reserve_full and name == "P":
            checks["full_prompt"] = pages(prompt) <= left["blocks"]
        rejected = [k for k, good in checks.items() if not good]
        before = left.copy()
        if not rejected:
            left["slots"] -= 1
            left["scheduled"] -= amount
            left["batched"] -= amount + limits.draft
            left["blocks"] -= pages_needed
            left["encoder"] -= enc
        rows.append({"id": name, "context": context, "caps": caps, "candidate": amount,
                     "new_pages": pages_needed, "encoder_cost": enc, "rejected": rejected,
                     "issued": 0 if rejected else amount, "before": before, "after": left.copy()})
    return {"limits": asdict(limits), "prompt": prompt, "reserve_full": reserve_full,
            "rows": rows, "remaining": left}


def run_lab(budget=4096, scheduled=4096, blocks=512):
    if min(budget, scheduled) < 1 or blocks < 0:
        raise ValueError("positive token limits and nonnegative blocks required")
    default = {"batched": budget, "scheduled": scheduled, "blocks": blocks}

    def case(**overrides):
        return Limits(**(default | overrides))

    runs = {"base": ledger(case()), "lower_issue": ledger(case(scheduled=min(scheduled, 3072))),
            "spec": ledger(case(draft=2, lookahead=2)),
            "slot": ledger(case(slots=2)), "kv": ledger(case(blocks=256)),
            "encoder": ledger(case(), encoder_cost=65),
            "length": ledger(case(model_len=4096)),
            "full": ledger(case(blocks=257), reserve_full=True)}
    summary = {k: {"issued": [r["issued"] for r in run["rows"]],
                   "prompt_failed": run["rows"][-1]["rejected"]}
               for k, run in runs.items()}
    return {"unit": "positions and 16-position blocks", "cases": runs, "summary": summary}
