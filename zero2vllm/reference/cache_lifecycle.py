"""A synchronous pool of named completed blocks and an independent routing toy."""
from collections import Counter


class Pool:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("expected positive capacity")
        self.capacity = capacity
        self.refs = Counter()
        self.idle = []  # oldest first
        self.owners = {}
        self.events = []

    def record(self, action, **fields):
        self.events.append(dict(action=action, refs=dict(self.refs),
                                idle=self.idle.copy(), **fields))

    def admit(self, request, keys):
        if request in self.owners or not keys or len(set(keys)) != len(keys):
            raise ValueError("use a new request and distinct block names")
        busy = {k for k, count in self.refs.items() if count}
        if len(busy.union(keys)) > self.capacity:
            self.record("blocked", request=request)
            return False
        hits = [k for k in keys if k in self.refs]
        for key in hits:
            if not self.refs[key]:
                self.idle.remove(key)
        removed = []
        for key in keys:
            if key not in self.refs and len(self.refs) == self.capacity:
                victim = self.idle.pop(0)
                del self.refs[victim]
                removed.append(victim)
            self.refs[key] += 1
        self.owners[request] = tuple(keys)
        self.record("admit", request=request, hits=hits, evicted=removed,
                    recompute=[k for k in keys if k not in hits])
        return True

    def release(self, request, preempt=False):
        for key in reversed(self.owners.pop(request)):
            self.refs[key] -= 1
            if not self.refs[key]:
                self.idle.append(key)
        self.record("preempt" if preempt else "finish", request=request)

    def reset(self):
        success = not self.owners
        if success:
            self.idle.clear()
            self.refs.clear()
        self.record("reset", success=success)
        return success


def route(policy, gap, count=6):
    """Workers initially hold X and Y. A hot X request never displaces another X."""
    if policy not in ("affinity", "earliest") or gap < 0 or count < 1:
        raise ValueError("invalid routing experiment")
    done = [0, 0]
    ready = [0, None]
    rows = []
    for i in range(count):
        now = i * gap
        # Do not predict unpublished completions for the affinity policy.
        warm = [r is not None and r <= now for r in ready]
        waits = [max(t-now, 0) for t in done]
        costs = [2 if hit else 5 for hit in warm]
        if policy == "affinity":
            worker = min(range(2), key=lambda j: (not warm[j], waits[j]))
        else:
            worker = min(range(2), key=lambda j: waits[j]+costs[j])
        hit = warm[worker]
        done[worker] = now + waits[worker] + costs[worker]
        if ready[worker] is None:
            ready[worker] = done[worker]
        rows.append(dict(arrival=now, worker=worker, hit_at_arrival=hit,
                         wait=waits[worker], finish=done[worker]))
    return dict(rows=rows, hits=sum(row["hit_at_arrival"] for row in rows),
                total_wait=sum(row["wait"] for row in rows), makespan=max(done))


def run_lab(capacity=3, gap=1):
    if capacity < 3:
        raise ValueError("fixture requires at least three blocks")
    pool = Pool(capacity)
    pool.admit("A", ["X", "XA"])
    pool.admit("B", ["X", "XB"])
    pool.reset()
    if not pool.admit("C", ["Y"]):
        pool.release("B", preempt=True)
        pool.admit("C", ["Y"])
    pool.release("C")
    pool.release("A")
    if "B" not in pool.owners:
        pool.admit("B", ["X", "XB"])
    pool.release("B")
    pool.reset()
    return dict(capacity=capacity, events=pool.events,
                routing={p: route(p, gap) for p in ("affinity", "earliest")})
