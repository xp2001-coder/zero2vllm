"""Contrast graph breaks with guard misses and inspect real FX on demand."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.compile_guards import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="2,5,2,9,5")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--torch", action="store_true", help="also record a local CPU torch.compile run")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-08-compilation/01-torch-compile-integration/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab([int(x) for x in args.sizes.split(",")], args.limit, args.torch)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
