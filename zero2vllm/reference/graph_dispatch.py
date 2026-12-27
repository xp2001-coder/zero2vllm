"""Replay graph-mode selection with immutable buffer slots and eager fallback."""
MODES = {"NONE": ("NONE", "NONE"), "PIECEWISE": ("PIECEWISE", "PIECEWISE"),
         "FULL": ("FULL", "FULL"), "FULL_DECODE_ONLY": ("FULL", "NONE"),
         "FULL_AND_PIECEWISE": ("FULL", "PIECEWISE")}
BATCHES = ((1, 1, 1), (1, 3), (1, 1), (4, 5))


def dispatch(mode, lengths, sizes):
    if mode not in MODES or not lengths or any(type(n) is not int or n < 1 for n in lengths):
        raise ValueError("choose a mode and a nonempty batch of positive lengths")
    # This lab assumes one query token per decode request and no speculative path.
    decode = all(n == 1 for n in lengths)
    requested = MODES[mode][0 if decode else 1]
    count = sum(lengths)
    size = min((s for s in sizes if s >= count), default=None)
    if requested == "NONE" or size is None:
        return "NONE", count, "disabled" if requested == "NONE" else "no_capture"
    return requested, size, "decode" if decode else "mixed"


def run_lab(mode="FULL_AND_PIECEWISE", cap=8, repeats=3):
    if mode not in MODES or type(cap) is not int or cap not in (1, 2, 4, 8, 16):
        raise ValueError("cap must be one of 1, 2, 4, 8, 16")
    if type(repeats) is not int or not 1 <= repeats <= 1000:
        raise ValueError("use 1..1000 repeats")
    sizes = [v for v in (1, 2, 4, 8, 16) if v <= cap]
    results = {}
    for option in MODES:
        buffers, rows = {}, []
        for i, lengths in enumerate(BATCHES):
            path, size, why = dispatch(option, lengths, sizes)
            live = list(range(10*i+1, 10*i+sum(lengths)+1))
            if path == "NONE":
                storage = live
            else:
                storage = buffers.setdefault((path, size), [0]*size)
                storage[:] = live + [0]*(size-len(live))
            output = [2*v+1 for v in storage][:len(live)]
            rows.append({"queries": list(lengths), "mode": path, "reason": why,
                         "bucket": size, "padding": size-len(live), "output": output,
                         "matches": output == [2*v+1 for v in live]})
        # Deliberately simple model: one 4-byte input per slot, no private graph memory.
        captures = len(buffers)
        step = sum({"FULL": 1, "PIECEWISE": 3, "NONE": 5}[r["mode"]] for r in rows)
        results[option] = {"observed_keys": captures, "input_bytes": 4*sum(map(len, buffers.values())),
                           "first_cycle": rows, "startup_units": 12*captures,
                           "submit_units_per_cycle": step, "total_units": 12*captures+step*repeats}
    return {"kind": "synthetic work units, not CUDA time or memory usage",
            "selected": mode, "sizes": sizes, "repeats": repeats,
            "selected_total": results[mode]["total_units"], "modes": results}
