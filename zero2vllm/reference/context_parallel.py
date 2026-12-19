"""Single-head, scalar causal attention over one sequence (lesson 11.5).

Indices denote global positions, even while KV blocks travel around the ring.
The rank loop models ownership and data dependencies, not network timings.
"""

from dataclasses import dataclass
from math import exp, fsum, inf, isfinite, log

from zero2vllm.reference.attention import softmax


@dataclass(frozen=True)
class Partial:
    """One query's maximum score, shifted denominator and shifted numerator."""

    maximum: float = -inf
    mass: float = 0.0
    numerator: float = 0.0

    @property
    def output(self) -> float:
        if not self.mass:
            raise ValueError("no visible keys for this query")
        return self.numerator / self.mass

    @property
    def lse(self) -> float:
        return self.maximum + log(self.mass) if self.mass else -inf

    def merge(self, other: "Partial") -> "Partial":
        # Avoid exp(-inf - -inf) even when both blocks are fully masked.
        if not self.mass:
            return other
        if not other.mass:
            return self
        peak = max(self.maximum, other.maximum)
        a = exp(self.maximum - peak)
        b = exp(other.maximum - peak)
        return Partial(peak, a * self.mass + b * other.mass,
                       a * self.numerator + b * other.numerator)


def block(scores: list[float], values: list[float]) -> Partial:
    """Summarize one already masked KV subset. Exclude invisible keys first."""
    if len(scores) != len(values):
        raise ValueError("scores and values must have the same length")
    if not all(map(isfinite, scores)) or not all(map(isfinite, values)):
        raise ValueError("visible scores and values must be finite")
    if not scores:
        return Partial()
    peak = max(scores)
    weights = [exp(score - peak) for score in scores]
    return Partial(peak, fsum(weights), fsum(w * v for w, v in zip(weights, values)))


def partition(tokens: int, ranks: int) -> list[range]:
    """Contiguous nonempty shards, assigning any remainder to the first ranks."""
    if type(tokens) is not int or type(ranks) is not int or not 1 <= ranks <= tokens:
        raise ValueError("require integers with 1 <= ranks <= tokens")
    width, extra = divmod(tokens, ranks)
    offsets = [r * width + min(r, extra) for r in range(ranks + 1)]
    return [range(start, end) for start, end in zip(offsets, offsets[1:])]


def compare_paths(queries: list[float], keys: list[float], values: list[float],
                  ranks: int, probe: int) -> dict:
    """Compare independent dense, materialized all-gather and streamed ring rows."""
    n = len(queries)
    shards = partition(n, ranks)
    if len(keys) != n or len(values) != n:
        raise ValueError("Q, K and V must have equal lengths")
    if type(probe) is not int or not 0 <= probe < n:
        raise ValueError("require 0 <= query < tokens")

    # Independent reference: no shard, no merge, a true causal prefix per row.
    dense = []
    for i, query in enumerate(queries):
        weights = softmax([query * key for key in keys[:i + 1]])
        dense.append(fsum(w * v for w, v in zip(weights, values)))

    # Simulate one all-gather result shared by all ranks in this CPU process.
    kv_blocks = [[(j, keys[j], values[j]) for j in shard] for shard in shards]
    gathered = [item for kv in kv_blocks for item in kv]
    full = []
    ring = []
    local_only = []
    unweighted = []
    traffic = []
    trace = []
    for rank, rows in enumerate(shards):
        owners = [(rank - step) % ranks for step in range(ranks)]
        pairs = 0
        for i in rows:
            full.append(block([queries[i] * k for j, k, _ in gathered if j <= i],
                              [v for j, _, v in gathered if j <= i]).output)
            running = Partial()
            parts = []
            for step, owner in enumerate(owners):
                visible = [(j, k, v) for j, k, v in kv_blocks[owner] if j <= i]
                pairs += len(visible)
                part = block([queries[i] * k for _, k, _ in visible],
                             [v for _, _, v in visible])
                running = running.merge(part)
                if part.mass:
                    parts.append(part.output)
                if i == probe:
                    trace.append({
                        "step": step, "kv_owner": owner,
                        "visible": [j for j, _, _ in visible],
                        "block_output": part.output if part.mass else None,
                        "block_lse": part.lse if part.mass else None,
                        "running_output": running.output, "running_lse": running.lse,
                    })
            ring.append(running.output)
            local_only.append(parts[0])  # local block always contains key i
            unweighted.append(fsum(parts) / len(parts))

        # The last block is consumed but never forwarded by this rank.
        traffic.append({
            "rank": rank, "query_rows": [rows.start, rows.stop],
            "kv_order": owners, "visible_pairs": pairs,
            "send_kv_rows": sum(len(shards[o]) for o in owners[:-1]),
            "recv_kv_rows": sum(len(shards[o]) for o in owners[1:]),
        })
    return {
        "dense": dense, "all_gather": full, "ring": ring,
        "local_only": local_only, "unweighted": unweighted,
        "ranks": traffic, "probe_trace": trace,
    }
