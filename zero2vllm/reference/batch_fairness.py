"""Iteration-level toy scheduler. One output token or replay position per slot."""
from dataclasses import asdict, dataclass
from math import ceil


@dataclass(frozen=True)
class Job:
    name: str
    arrival: int
    length: int
    priority: int


def replay(jobs, slots, policy):
    """Use arrival order for ties, with input order as the final tie-breaker."""
    if policy not in {"static", "fcfs", "priority", "interrupt", "aging"}:
        raise ValueError("unknown policy")
    if slots < 1 or not jobs or len({j.name for j in jobs}) != len(jobs):
        raise ValueError("need positive slots and unique jobs")
    if any(j.arrival < 0 or j.length < 1 for j in jobs):
        raise ValueError("invalid arrival or length")
    order = {j: i for i, j in enumerate(jobs)}
    future = sorted(jobs, key=lambda j: j.arrival)
    waiting, running, timeline = [], [], []
    emitted = {j: [] for j in jobs}
    replay_left = dict.fromkeys(jobs, 0)
    queued = dict.fromkeys(jobs, 0)
    t = spent = 0

    def key(job):
        rank = 0 if policy in {"static", "fcfs"} else job.priority
        if policy == "aging":
            rank -= queued[job] // 2
        return rank, job.arrival, order[job]

    while future or running or waiting:
        if not running and not waiting:
            t = future[0].arrival
        while future and future[0].arrival <= t:
            waiting.append(future.pop(0))
        victims = []
        if policy == "interrupt":
            keep = sorted(running + waiting, key=key)[:slots]
            for j in running.copy():
                if j not in keep:
                    victims.append(j.name)
                    running.remove(j)
                    waiting.append(j)
                    replay_left[j] = len(emitted[j])
        if policy != "static" or not running:
            waiting.sort(key=key)
            while waiting and len(running) < slots:
                running.append(waiting.pop(0))
        for j in waiting:
            queued[j] += 1
        row = {"step": t, "waiting": [j.name for j in waiting],
               "evicted": victims, "replay": [], "produce": []}
        for j in running.copy():
            if replay_left[j]:
                row["replay"].append(j.name)
                replay_left[j] -= 1
                spent += 1
                continue
            row["produce"].append(j.name)
            emitted[j].append(t + 1)
            if len(emitted[j]) == j.length:
                running.remove(j)
        timeline.append(row)
        t += 1

    elapsed = t - min(j.arrival for j in jobs)
    metrics = {j.name: {"ttft": ts[0] - j.arrival, "latency": ts[-1] - j.arrival,
                        "waiting": queued[j], "ticks": ts}
               for j, ts in emitted.items()}
    tails = sorted(r["latency"] for r in metrics.values())
    produced = sum(j.length for j in jobs)
    summary = {"elapsed": elapsed, "tokens_per_step": round(produced / elapsed, 4),
               "p95_latency": tails[ceil(.95 * len(tails)) - 1],
               "max_wait": max(queued.values()), "replay_steps": spent,
               "idle_slots": slots * elapsed - produced - spent}
    return {"metrics": metrics, "timeline": timeline, "summary": summary}


def run_lab(slots=2, burst=6, long_length=9):
    if not (1 <= slots <= 16 and 1 <= burst <= 64 and 2 <= long_length <= 128):
        raise ValueError("slots 1..16, burst 1..64, long-length 2..128")
    jobs = [Job("A", 0, long_length, 3), Job("B", 0, 4, 3),
            Job("C", 1, 3, 3)]
    jobs += [Job(f"S{i}", 2 + i, 1, 0) for i in range(burst)]
    runs = {p: replay(jobs, slots, p)
            for p in ("static", "fcfs", "priority", "interrupt", "aging")}
    return {"unit": "synthetic iteration", "slots": slots,
            "jobs": [asdict(j) for j in jobs], "runs": runs,
            "summary": {k: v["summary"] for k, v in runs.items()}}
