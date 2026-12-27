"""Schedule dependent all-gather and GEMM tiles, then audit the exposed critical path."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.tp_overlap import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--comm", type=int, default=80)
    parser.add_argument("--compute", type=int, default=120)
    parser.add_argument("--tax", type=int, default=2)
    parser.add_argument("--barrier", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-08-compilation/05-communication-fusion-and-async-tp/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab(args.chunks, args.comm, args.compute, args.tax, args.barrier)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
