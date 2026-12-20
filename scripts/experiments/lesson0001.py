"""Run the tiny CPU path and distinguish inventory from execution."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.readiness import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=("cpu", "cuda", "maca"), default="cpu")
    parser.add_argument("--inventory", action="store_true", help="include this interpreter's package inventory")
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-00-orientation/01-learning-paths-and-environment-setup/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab(args.route, args.tokens, args.inventory)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
