"""Compare TP activation layouts, toy MoE routing, and an idealized pipeline."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.sequence_parallel import simulate


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/08-sp/summary.json"


def run_lab(**kwargs):
    report = simulate(**kwargs)
    ids = [i for rows in report["row_ids_by_rank"] for i in rows if i is not None]
    if ids != list(range(report["params"]["tokens"])):
        raise RuntimeError("incorrect row order or coverage")
    if report["dense"]["max_abs_error"] != 0 or not report["moe"]["matches_direct"]:
        raise RuntimeError("sharded and full outputs differ")
    sent = report["ring_send_bytes_per_rank"]
    if sent["reduce_scatter"] + sent["all_gather"] != sent["all_reduce"]:
        raise RuntimeError("inconsistent equal-size ring budgets")
    return {"schema_version": 1,
            "scope": "CPU, H=2. Synthetic inputs, ideal ring payloads and hypothetical ticks.",
            **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default, help_text in (
        ("tokens", 5, "real activation rows"), ("tp", 2, "logical group size"),
        ("element-bytes", 2, "payload bytes per element, does not affect arithmetic"),
        ("tiles", 4, "independent tiles in the timing model"),
        ("comm", 3, "transfer ticks per tile"), ("gemm", 5, "compute ticks per tile"),
        ("overhead", 2, "extra startup ticks for the pipeline only"),
    ):
        parser.add_argument("--" + name, type=int, default=default, help=help_text)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = vars(parser.parse_args())
    path = args.pop("output")
    try:
        result = run_lab(**args)
    except ValueError as exc:
        parser.error(str(exc))
    print("rows:", result["row_ids_by_rank"])
    dense, moe, timing = result["dense"], result["moe"], result["timing_model"]
    print("max error, correct / wrong residual:", dense["max_abs_error"],
          dense["wrong_residual_max_abs_error"])
    print("send B/rank:", result["ring_send_bytes_per_rank"])
    print("MoE real rows, replicated / sharded:", moe["replicated_real_rows"],
          moe["chunked_real_rows"], "match:", moe["matches_direct"])
    print("ticks, serial / pipelined:", timing["serial_ticks"], timing["pipeline_ticks"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
