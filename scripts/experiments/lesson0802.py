"""Replay graph-mode selection with immutable buffer slots and eager fallback."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.graph_dispatch import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("NONE","PIECEWISE","FULL","FULL_DECODE_ONLY","FULL_AND_PIECEWISE"), default="FULL_AND_PIECEWISE")
    parser.add_argument("--cap", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-08-compilation/02-cuda-graph-execution-modes/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab(args.mode, args.cap, args.repeats)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
