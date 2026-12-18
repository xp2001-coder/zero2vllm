"""Rank arithmetic for one non-elastic MoE world (vLLM v0.34.0, ExternalDP=1).

This is a membership calculation. It never creates a distributed process group.
"""

from dataclasses import dataclass
from itertools import product
from math import prod


AXES = ("dp", "pp", "pcp", "tp")


@dataclass(frozen=True)
class RankGrid:
    dp: int = 2
    pp: int = 2
    pcp: int = 1
    tp: int = 2
    dcp: int = 1

    def __post_init__(self):
        for name in (*AXES, "dcp"):
            n = getattr(self, name)
            if type(n) is not int or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.pcp == 1:
            if self.tp % self.dcp:
                raise ValueError("with PCP=1, DCP must divide TP")
        elif self.dcp not in (1, self.pcp, self.tp * self.pcp):
            raise ValueError("with PCP>1, DCP must be 1, PCP or TP*PCP")

    @property
    def sizes(self):
        return self.dp, self.pp, self.pcp, self.tp

    @property
    def total(self):
        return prod(self.sizes)

    def rank(self, dp, pp, pcp, tp):
        """Flatten the coordinates from slowest to fastest varying axis."""
        result = 0
        for name, value, size in zip(AXES, (dp, pp, pcp, tp), self.sizes):
            if type(value) is not int or not 0 <= value < size:
                raise ValueError(f"{name} coordinate must be in [0, {size})")
            result = result * size + value
        return result

    def coordinates(self, rank):
        if type(rank) is not int or not 0 <= rank < self.total:
            raise ValueError(f"rank must be in [0, {self.total})")
        q, tp = divmod(rank, self.tp)
        q, pcp = divmod(q, self.pcp)
        dp, pp = divmod(q, self.pp)
        return dp, pp, pcp, tp

    def groups(self, rank):
        """Return the ordered peers for this rank, not a global group creation order."""
        dp, pp, pcp, tp = coords = self.coordinates(rank)
        result = {}
        for axis, (name, size) in enumerate(zip(AXES, self.sizes)):
            result[name] = [
                self.rank(*coords[:axis], i, *coords[axis + 1:]) for i in range(size)
            ]

        # DCP walks PCP first. Full TP x PCP membership uses sorted global ranks.
        if self.pcp == 1:
            start = tp // self.dcp * self.dcp
            result["dcp"] = result["tp"][start:start + self.dcp]
        elif self.dcp == 1:
            result["dcp"] = [rank]
        elif self.dcp == self.pcp:
            result["dcp"] = result["pcp"].copy()
        else:
            result["dcp"] = [
                self.rank(dp, pp, c, t) for c, t in product(range(self.pcp), range(self.tp))
            ]
        # EP membership in this MoE layout. Actual routing is a separate decision.
        result["ep"] = [
            self.rank(d, pp, c, t)
            for d, c, t in product(range(self.dp), range(self.pcp), range(self.tp))
        ]
        return result
