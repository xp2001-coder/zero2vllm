"""Trace query placement, hidden-state restoration and KV writes during prefill."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.prefill_parallel import plan


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/06-pcp/summary.json"


def run_lab(**kwargs):
    report = plan(**kwargs)
    p = report["params"]
    expected = list(range(p["prefix"], p["prefix"] + p["tokens"]))
    if expected != report["restored_positions"]:
        raise RuntimeError("wrong query order")
    for r in report["ranks"]:
        slots = [s for s in r["slots_in_gather_order"] if s is not None]
        if len(slots) != len(set(slots)):
            raise RuntimeError("duplicate local KV write")
    writers = [sum(slot is not None for slot in column) for column in
               zip(*(r["slots_in_gather_order"] for r in report["ranks"]))]
    if sum(writers) != p["tokens"] * (p["pcp"] // p["dcp"]):
        raise RuntimeError("incorrect number of KV writes")
    return {"schema_version": 1, "scope": "Single prefill, synthetic slots and payload. CPU only.",
            **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value, help_text in (
        ("tokens", 8, "new query rows"), ("prefix", 2, "already cached rows"),
        ("tp", 2, "tensor-parallel degree"), ("pcp", 2, "prefill group size"),
        ("dcp", 1, "1 or PCP for this teaching layout"), ("block-size", 4, "local page size"),
        ("interleave", 2, "consecutive rows per cache stripe"),
        ("row-bytes", 16, "bytes per row of one gathered tensor"),
    ):
        parser.add_argument("--" + name, type=int, default=value, help=help_text)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = vars(parser.parse_args())
    path = args.pop("output")
    try:
        result = run_lab(**args)
    except ValueError as exc:
        parser.error(str(exc))
    print("PCP groups:", result["pcp_groups"])
    for rank in result["ranks"]:
        print("TP", rank["tp_group"], "Q", rank["queries"], "pairs", rank["causal_pairs"],
              "slots", rank["slots_in_gather_order"])
    print("restore:", result["restore_index"], "send/rank:", result["one_gather"]["send_per_rank"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
