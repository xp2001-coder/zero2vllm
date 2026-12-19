"""Compare AG+RS with packed All-to-All on one logical DCP group."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.decode_parallel import trace


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/07-dcp/summary.json"


def run_lab(history=5, tp=4, dcp=2, interleave=2):
    return {
        "schema_version": 1, "scope": "CPU scalar attention, separate BF16 byte model",
        "params": dict(history=history, tp=tp, dcp=dcp, interleave=interleave),
        **trace(history, tp, dcp, interleave),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=int, default=5, help="previous positions, excluding current")
    parser.add_argument("--tp", type=int, default=4, help="TP degree for eight Q and two KV heads")
    parser.add_argument("--dcp", type=int, default=2)
    parser.add_argument("--interleave", type=int, default=2, help="stripe size, must divide four")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        r = run_lab(args.history, args.tp, args.dcp, args.interleave)
    except ValueError as exc:
        parser.error(str(exc))
    print("DCP", r["group"], "history counts", r["cache_before_step"]["rows"])
    print("head   owner  history    AG+RS     A2A      dense")
    for h in r["heads"]:
        print(f"{h['head']:4} {h['owner']:6} {h['history_output']:9.5f} "
              f"{h['ag_rs']:9.5f} {h['a2a']:9.5f} {h['dense']:9.5f}")
    print("send/rank (B)", r["bytes_per_rank"]["total_per_path"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
