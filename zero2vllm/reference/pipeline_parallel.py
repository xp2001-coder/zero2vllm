"""Forward-only pipeline arithmetic for lesson 11.3. Time is in integer ticks."""

from dataclasses import dataclass
from itertools import accumulate, pairwise


def _check_int(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class Pipeline:
    """One tick per layer. Embedding, head and blocking sends occupy their stage."""

    layers: int = 12
    pp: int = 3
    embed: int = 2
    head: int = 4
    send: int = 0

    def __post_init__(self):
        _check_int("layers", self.layers)
        _check_int("pp", self.pp)
        if self.layers < self.pp:
            raise ValueError("this model needs at least one layer per stage")
        for name in ("embed", "head", "send"):
            _check_int(name, getattr(self, name), 0)

    def default_counts(self):
        """vLLM v0.34.0's default order for assigning the leftover layers."""
        base, extra = divmod(self.layers, self.pp)
        result = [base] * self.pp
        for i in range(extra):
            result[self.pp - 2 - i] += 1
        return result

    def overheads(self):
        ticks = [self.send] * (self.pp - 1) + [self.head]
        ticks[0] += self.embed
        return ticks

    def balanced_counts(self):
        """Minimize peak stage time when all layers take exactly one tick."""
        counts = [1] * self.pp
        costs = [value + 1 for value in self.overheads()]
        for _ in range(self.layers - self.pp):
            i = min(range(self.pp), key=costs.__getitem__)
            counts[i] += 1
            costs[i] += 1
        return counts

    def plan(self, counts):
        if len(counts) != self.pp:
            raise ValueError("need exactly pp layer counts")
        for n in counts:
            _check_int("layers per stage", n)
        if sum(counts) != self.layers:
            raise ValueError("layer counts must sum to layers")
        ranges = [[a, b] for a, b in pairwise(accumulate(counts, initial=0))]
        costs = [n + fixed for n, fixed in zip(counts, self.overheads(), strict=True)]
        return {"counts": list(counts), "ranges": ranges, "stage_ticks": costs}


def simulate(stage_ticks, microbatches, streams=None):
    """FIFO stages with unlimited buffers. Each stream waits for its own last output.

    Row i of timeline holds [start, finish) for stage i, in microbatch order.
    Batch j belongs to stream j % streams. Feedback is instantaneous.
    """
    if not stage_ticks:
        raise ValueError("need at least one stage")
    for cost in stage_ticks:
        _check_int("stage ticks", cost)
    _check_int("microbatches", microbatches)
    if streams is None:
        streams = microbatches
    _check_int("streams", streams)

    timeline = [[] for _ in stage_ticks]
    free = [0] * len(stage_ticks)
    finishes = []
    for j in range(microbatches):
        ready = finishes[j - streams] if j >= streams else 0
        for i, cost in enumerate(stage_ticks):
            start = max(ready, free[i])
            end = start + cost
            timeline[i].append([start, end])
            ready = free[i] = end
        finishes.append(ready)

    makespan = finishes[-1]
    idle = [makespan - microbatches * t for t in stage_ticks]
    return {
        "timeline": timeline,
        "completion_ticks": finishes,
        "makespan": makespan,
        "idle_by_stage": idle,
        "idle_fraction": sum(idle) / (len(stage_ticks) * makespan),
    }
