"""Compare sixteen synthetic MoE schedules and inspect the stream dependencies."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.moe_overlap import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-tax", type=int, default=0, help="extra ticks per split G")
    parser.add_argument("--quant-cost", type=int, default=1, help="ticks per half-batch for Q")
    parser.add_argument("--shared-cost", type=int, default=2, help="ticks per half-batch for S")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-12-moe/06-overlap/summary.json")
    args = parser.parse_args()
    try:
        result = simulate(args.split_tax, args.quant_cost, args.shared_cost)
    except ValueError as exc:
        parser.error(str(exc))
    print("DBO shared_overlap fusion quant | ticks comm overlap")
    for r in result["cases"]:
        bits = [int(r[k]) for k in ("dbo", "shared_overlap", "fusion", "quant")]
        print(*bits, "|", r["ticks"], r["comm_ticks"], r["comm_compute_overlap"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
