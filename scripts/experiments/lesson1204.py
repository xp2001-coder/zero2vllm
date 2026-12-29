"""Compare MoE row exchange, activation bytes and synthetic link profiles."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.moe_transport import OWNERS, simulate


DEFAULT_OUTPUT = ROOT / ".local/runs/part-12-moe/04-all-to-all-backends/summary.json"


def run_lab(**kwargs):
    result = simulate(**kwargs)
    trace = result["one_batch"]
    if sum(trace["reduce_scatter"], []) != trace["direct"] or trace["by_destination"] != trace["direct"]:
        raise RuntimeError("expert combine did not restore the original rows")
    return {
        "schema_version": 1,
        "scope": ("CPU scalar replay. Inter-rank activation payload and optional scales only. "
                  "Synthetic, full-duplex link model. No hardware measurements."),
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placement", choices=tuple(OWNERS), default="linear")
    parser.add_argument("--split", type=int, default=2, help="rank 0 owns the first N rows (0..4)")
    parser.add_argument("--copies", type=int, default=1, help="batches packed into one exchange")
    parser.add_argument("--hidden", type=int, default=4096, help="logical hidden width for bytes")
    parser.add_argument("--dispatch", choices=("fp16", "int8"), default="fp16",
                        help="payload model only, combine stays FP16")
    parser.add_argument("--cap-kib-us", type=int, default=64, help="link ceiling per direction")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = vars(parser.parse_args())
    path = args.pop("output")
    try:
        report = run_lab(**args)
    except ValueError as exc:
        parser.error(str(exc))
    trace = report["one_batch"]
    print("correct / wrong rows:", trace["direct"], trace["wrong_compaction"])
    for name, data in report["traffic"].items():
        print(name, "dispatch rows:", data["dispatch_rows"], "round trip B:", data["total_bytes"])
    for name, data in report["per_rank_model"].items():
        print(name, "synthetic round trip us:", data["total_us"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
