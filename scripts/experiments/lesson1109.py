"""Compare rank placements and screen a separate, synthetic P/D deployment."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.parallel_topology import compare_placements, pd_budget


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/09-topology/summary.json"


def run_lab(*, dp=2, pp=2, pcp=2, tp=2, dcp=2, probe_rank=5, **budget):
    grid = compare_placements(dp=dp, pp=pp, pcp=pcp, tp=tp, dcp=dcp, probe_rank=probe_rank)
    pd = pd_budget(**budget)
    for name in ("packed", "striped"):
        rows = grid[name]["workers"]
        if len({(w["node"], w["gpu"]) for w in rows}) != grid["total_workers"]:
            raise RuntimeError(f"duplicate slot in {name}")
    slots = [(item["node"], gpu) for pool in (pd["p"], pd["d"])
             for item in pool["placements"] for gpu in item["gpu_by_tp_rank"]]
    if len(set(slots)) != len(slots) or len(slots) != pd["cards"]:
        raise RuntimeError("invalid P/D packing")
    if sum(s["mib"] for s in pd["one_handoff"]) != pd["payload_mib"]:
        raise RuntimeError("lost or duplicated KV bytes")
    return {
        "schema_version": 1,
        "scope": "CPU only. Independent MoE membership and dense GQA P/D examples. "
                 "Synthetic inventory and rates, no hardware or backend validation.",
        "grid": grid, "pd": pd,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    grid_args = parser.add_argument_group("MoE group arithmetic only")
    for axis in ("dp", "pp", "pcp", "tp", "dcp"):
        grid_args.add_argument("--" + axis, type=int, default=2)
    grid_args.add_argument("--probe-rank", type=int, default=5)
    pd_args = parser.add_argument_group("separate GQA P/D screen with dedicated nodes")
    for name, value, help_text in (
        ("request-rate", 8, "incoming requests/s"),
        ("headroom-percent", 20, "extra capacity in percent"),
        ("q-p", 10, "requests/s per TP2 prefill instance"),
        ("q-d", 4, "requests/s per TP4 decode instance"),
        ("available-nodes", 3, "available 8-GPU hosts"),
        ("d-active", 32, "resident requests per decode instance"),
        ("limit-mib", 24576, "memory budget per rank in MiB"),
        ("link-mib-s", 6144, "shared one-way payload capacity in MiB/s"),
    ):
        pd_args.add_argument("--" + name, type=int, default=value, help=help_text)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = vars(parser.parse_args())
    path = args.pop("output")
    try:
        result = run_lab(**args)
    except ValueError as exc:
        parser.error(str(exc))

    grid, pd = result["grid"], result["pd"]
    print("MoE workers:", grid["total_workers"], "probe:", grid["probe_rank"],
          grid["probe_groups"])
    for name in ("packed", "striped"):
        counts = grid[name]["groups_by_span"]
        print(name, "cross-node groups:", {k: v["cross_node"] for k, v in counts.items()})
    print("GQA P/D instances:", pd["p"]["instances"], pd["d"]["instances"],
          "cards:", pd["cards"], "node lower bound:", pd["node_lower_bound"],
          "dedicated nodes:", pd["dedicated_nodes"])
    print("MiB/rank P,D:", pd["p"]["total_mib_per_rank"], pd["d"]["total_mib_per_rank"],
          "shared MiB/s:", pd["required_mib_s"])
    print("P/D:", pd["screen"], *pd["issues"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
