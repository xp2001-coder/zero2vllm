"""Inspect one rank and account for one tensor-parallel ring all-reduce."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference import collectives
from zero2vllm.reference.parallel_groups import AXES, RankGrid


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/01-groups/summary.json"


def group_mismatch():
    """A fixed two-replica, two-stage counterexample, independent of CLI dimensions."""
    grid = RankGrid()
    inputs = [[3, 4], [1, 2]]
    weights = [[1, 2, 3, 4], [5, 10, 15, 20]]
    partials = {}
    for replica, x in enumerate(inputs):
        for t, scalar in enumerate(x):
            r = grid.rank(replica, 0, 0, t)
            partials[str(r)] = [scalar * w for w in weights[t]]

    def combine(group):
        return collectives.all_reduce([partials[str(r)] for r in group])[0]

    tp, dp = grid.groups(5)["tp"], grid.groups(5)["dp"]
    expected = [sum(x * w for x, w in zip(inputs[1], column)) for column in zip(*weights)]
    return {
        "inputs": inputs, "weights": weights, "stage_zero_partials": partials,
        "expected": expected, "tp_group": tp, "tp_sum": combine(tp),
        "wrong_group": dp, "wrong_sum": combine(dp),
    }


def run_lab(grid, rank, tokens=1, hidden=4096, element_bytes=2):
    if any(type(n) is not int or n < 1 for n in (tokens, hidden, element_bytes)):
        raise ValueError("tokens, hidden and element_bytes must be positive integers")
    if grid.total > 4096:
        raise ValueError("this teaching report lists at most 4096 ranks")
    coords = grid.coordinates(rank)
    groups = grid.groups(rank)
    elements = tokens * hidden
    if elements % grid.tp:
        raise ValueError("this equal-chunk ring needs tokens * hidden divisible by TP")
    wire = collectives.wire_budget("all_reduce", elements, grid.tp, element_bytes)
    example, ops = group_mismatch(), collectives.demo()
    outputs = ops["outputs"]
    checks = {
        "round_trip": grid.rank(*coords) == rank,
        "group_sizes": all(len(groups[name]) == getattr(grid, name) for name in (*AXES, "dcp"))
        and len(groups["ep"]) == grid.dp * grid.pcp * grid.tp,
        "tp_matches_dense": example["tp_sum"] == example["expected"],
        "wrong_group_same_shape": (
            len(example["wrong_sum"]) == len(example["expected"])
            and example["wrong_sum"] != example["expected"]
        ),
        "scatter_then_gather": (
            collectives.all_gather(outputs["reduce_scatter"]) == outputs["all_reduce"]
        ),
        "ring_group_bytes": wire["group_send"] == 2 * (grid.tp - 1) * elements * element_bytes,
    }
    return {
        "schema_version": 1,
        "scope": "Logical MoE ranks, ExternalDP=1, no elastic EP or external launcher. No device timing.",
        "layout": {
            "degrees": asdict(grid), "ranks_per_replica": grid.total // grid.dp,
            "total_ranks": grid.total, "rank": rank, "coordinates": dict(zip(AXES, coords)),
            "groups": groups, "rank_in_group": {k: v.index(rank) for k, v in groups.items()},
        },
        "tp_all_reduce": {
            "shape": [tokens, hidden], "element_bytes": element_bytes,
            "tensor_bytes": elements * element_bytes, "steps": 2 * (grid.tp - 1),
            "chunk_bytes": elements // grid.tp * element_bytes, **wire,
        },
        "fixed_examples": {"rank_5": example, "collectives": ops},
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = RankGrid()
    for axis in (*AXES, "dcp"):
        parser.add_argument(f"--{axis}", type=int, default=getattr(defaults, axis))
    parser.add_argument("--rank", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--element-bytes", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        grid = RankGrid(args.dp, args.pp, args.pcp, args.tp, args.dcp)
        result = run_lab(grid, args.rank, args.tokens, args.hidden, args.element_bytes)
    except ValueError as exc:
        parser.error(str(exc))
    if not all(result["checks"].values()):
        raise RuntimeError(result["checks"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    layout, wire = result["layout"], result["tp_all_reduce"]
    print("rank", args.rank, "of", grid.total, "coordinates", layout["coordinates"])
    for name, members in layout["groups"].items():
        print(name.upper(), members, "index", layout["rank_in_group"][name])
    print("TP ring bytes: tensor", wire["tensor_bytes"], "send/rank", wire["send_per_rank"],
          "recv/rank", wire["recv_per_rank"], "send/group", wire["group_send"])
    example = result["fixed_examples"]["rank_5"]
    print("Fixed rank 5: TP", example["tp_sum"], "wrong DP", example["wrong_sum"])
    print("Checks passed. Report:", args.output)


if __name__ == "__main__":
    main()
