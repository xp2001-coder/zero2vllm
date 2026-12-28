"""Find the smallest ordered batch pair exposing stale tokens in a vision graph buffer."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.vision_replay import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", default="4,8")
    parser.add_argument("--items", type=int, default=2)
    parser.add_argument("--fault", choices=("stale","none"), default="stale")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-08-compilation/07-multimodal-graphs-and-compilation-debugging/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab([int(x) for x in args.budgets.split(",")], args.items, args.fault)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
