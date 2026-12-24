"""Deterministic dependency trace for decode, host feedback and client delivery."""


def timeline(steps, prepare, device, feedback, output, mode, cancel=None):
    """Model a single stream; cancellation at delivery wins ties."""
    if steps < 1 or min(prepare, device, feedback, output) <= 0:
        raise ValueError("steps and durations must be positive")
    if mode not in ("sync", "overlap", "barrier") or (cancel is not None and cancel < 0):
        raise ValueError("invalid mode or cancellation time")
    rows = []
    prep_end = gpu_end = host_end = out_end = 0
    holes = rejected = 0
    for i in range(steps):
        # One preparation lane. Reuse a slot after its host feedback drains.
        if mode == "sync":
            ready = out_end
        else:
            ready = max(prep_end, rows[i - 2]["feedback"][1] if i >= 2 else 0)
        if cancel is not None and ready >= cancel:
            break
        prep_end = ready + prepare
        gate = host_end if mode == "barrier" else 0
        gpu_start = max(gpu_end, prep_end, gate)
        if cancel is not None and gpu_start >= cancel:
            rejected += 1
            break
        hole = gpu_start - gpu_end if i else 0
        cause = "feedback" if gate > max(gpu_end, prep_end) else "input"
        holes += hole
        gpu_end = gpu_start + device
        host_start = max(host_end, gpu_end)
        host_end = host_start + feedback
        out_start = max(host_end, out_end)
        out_end = out_start + output
        delivered = cancel is None or out_end < cancel
        rows.append({"id": i, "prepare": [ready, prep_end], "device": [gpu_start, gpu_end],
                     "feedback": [host_start, host_end], "output": [out_start, out_end],
                     "gap": hole, "gate": cause if hole else None, "delivered": delivered})
    visible = [r["output"][1] for r in rows if r["delivered"]]
    return {"rows": rows, "summary": {"submitted": len(rows), "visible": visible,
            "late": len(rows) - len(visible), "prepared_only": rejected, "gaps": holes,
            "device_done": gpu_end, "drained": max(prep_end, out_end)}}


def run_lab(steps=4, prepare=3, device=8, feedback=2, output=3, cancel=24):
    if not 1 <= steps <= 256:
        raise ValueError("steps 1..256")
    args = steps, prepare, device, feedback, output
    runs = {m: timeline(*args, m) for m in ("sync", "overlap", "barrier")}
    runs["cancel"] = timeline(*args, "overlap", cancel)
    return {"unit": "synthetic tick", "steps": steps, "prepare": prepare, "device": device,
            "feedback": feedback, "output": output, "cancel": cancel, "cases": runs,
            "summary": {k: v["summary"] for k, v in runs.items()}}
