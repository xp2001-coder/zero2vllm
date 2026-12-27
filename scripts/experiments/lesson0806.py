"""Follow an RMSNorm node through default selection, arguments and implementation choice."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.ir_dispatch import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--override", choices=("NONE","FULL","PIECEWISE"))
    parser.add_argument("--native-first", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-08-compilation/06-optimization-levels-customop-and-vllm-ir/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab(args.width, args.level, args.override, args.native_first)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
