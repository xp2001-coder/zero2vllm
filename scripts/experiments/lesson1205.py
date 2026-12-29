"""Replay four MoE tokens and price a synthetic expert remapping."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.moe_balance import REPLICAS, migration, replay, slot_screen


DEFAULT_OUTPUT = ROOT / ".local/runs/part-12-moe/05-eplb/summary.json"


def run_lab(**options):
    cost = migration(**options)
    first = replay(REPLICAS)
    second = replay(REPLICAS, swapped=True)
    for row in (cost["initial"], cost["rearranged"], cost["drift_initial"],
                cost["drift_rearranged"], first, second):
        if sum(row["rank_load"]) != 8 or not row["correct"]:
            raise RuntimeError("lost a route or changed a logical output")
    if cost["stale_weights"]["correct"]:
        raise RuntimeError("the stale-weight counterexample was not detected")
    return {
        "schema_version": 1,
        "scope": "Single-layer CPU replay. Synthetic microseconds and MiB. "
                 "No GPU, distributed group, vLLM execution or fault recovery.",
        "migration": cost, "replicated": first, "swapped": second,
        "capacity_only": [slot_screen(n) for n in (2, 3, 1)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8, help="future batches after switch")
    parser.add_argument("--drift-after", type=int, help="stable batches before traffic changes")
    parser.add_argument("--transfer-mib-ms", type=int, default=16, help="shared MiB per ms")
    parser.add_argument("--hide-percent", type=int, default=80, help="hidden transfer fraction, 0..100")
    parser.add_argument("--remote-us", type=int, default=0, help="extra us per remote pair")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = vars(parser.parse_args())
    path = args.pop("output")
    try:
        result = run_lab(**args)
    except ValueError as exc:
        parser.error(str(exc))
    m = result["migration"]
    print("rank load:", m["initial"]["rank_load"], "->", m["rearranged"]["rank_load"])
    print("stale weights correct:", m["stale_weights"]["correct"])
    print("replicas, original / swapped:", result["replicated"]["rank_load"],
          result["swapped"]["rank_load"])
    print("exposed us:", m["exposed_us"], "first strict win if stable:",
          m["first_strict_win_if_stable"])
    print("stay / move / saved us:", m["stay_us"], m["move_us"], m["net_saved_us"])
    print("slot margins at 2 / 3 / 1 ranks:", [s["margin"] for s in result["capacity_only"]])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
