"""Inspect synthetic per-shard dispatch, explicit filtering and tuning costs."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Kernel:
    name: str
    quant: str
    arch: int
    n_multiple: int
    group: int
    small_us: int
    large_us: int


# These timings and predicates are invented, not measurements of real products.
KERNELS = (
    Kernel("wide", "int4", 90, 128, 128, 12, 20),
    Kernel("narrow", "int4", 80, 32, 0, 8, 30),
    Kernel("block", "fp8", 90, 64, 128, 11, 17),
    Kernel("portable", "fp8", 80, 16, 0, 16, 39),
)


def schedule(candidates, calls, setup):
    baseline = candidates[0]
    winner = min(candidates, key=lambda item: item["us"])
    delta = baseline["us"] - winner["us"]
    trial_cost = setup if len(candidates) > 1 else 0
    automatic = baseline["us"] * calls
    tuned = winner["us"] * calls + trial_cost
    return dict(default=baseline["name"], fastest=winner["name"],
                setup_us=trial_cost, default_total_us=automatic, tuned_total_us=tuned,
                first_profitable_call=trial_cost // delta + 1 if delta else None,
                choice="tune" if tuned < automatic else "default")


def run_lab(tokens=1, width=384, tp=1, arch=90, quant="int4", group=128,
            prefer="auto", calls=100, setup=400):
    if min(tokens, width, tp, calls) < 1 or width % tp or setup < 0:
        raise ValueError("require positive dimensions, even sharding and nonnegative setup")
    if arch not in (80, 90, 100) or group not in (64, 128) or quant not in ("int4", "fp8"):
        raise ValueError("invalid synthetic architecture, group or quantization")
    if prefer not in ["auto", *(row.name for row in KERNELS)]:
        raise ValueError("unknown preference")
    local = width // tp
    family = [row for row in KERNELS if row.quant == quant]
    filtered = [row for row in family if row.name == prefer]
    pool = filtered or family
    trace, allowed = [], []
    for row in pool:
        reasons = []
        if arch < row.arch:
            reasons.append("arch")
        if local % row.n_multiple:
            reasons.append("local_n")
        if row.group and row.group != group:
            reasons.append("group")
        trace.append(dict(kernel=asdict(row), reasons=reasons))
        if not reasons:
            allowed.append(dict(name=row.name, us=row.small_us if tokens <= 8 else row.large_us))
    return dict(synthetic=True, shape_mkn=[tokens, 1024, local], global_n=width, tp=tp,
                arch=arch, quant=quant, group=group, prefer=prefer, calls=calls,
                preference_absent=prefer != "auto" and not filtered, trace=trace,
                eligible=allowed, schedule=schedule(allowed, calls, setup) if allowed else None)
