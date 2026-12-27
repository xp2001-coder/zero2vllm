"""Separate persistent compilation artifacts from per-process graph captures."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.shape_cache import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="3,4,5,8,3,9")
    parser.add_argument("--buckets", default="4,8")
    parser.add_argument("--change", choices=("none","dtype","source","layout"), default="none")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-08-compilation/03-shape-specialization-and-compilation-caches/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab([int(x) for x in args.sizes.split(",")], [int(x) for x in args.buckets.split(",")], args.change)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
