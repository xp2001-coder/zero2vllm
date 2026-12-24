"""Reconstruct preparation, execution, feedback and cancellation dependencies."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.feedback_pipeline import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--prepare", type=int, default=3)
    parser.add_argument("--device", type=int, default=8)
    parser.add_argument("--feedback", type=int, default=2)
    parser.add_argument("--delivery", type=int, default=3)
    parser.add_argument("--cancel", type=int, default=24)
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-06-scheduling/04/summary.json")
    args = parser.parse_args()
    output = args.output
    args.output = args.delivery
    del args.delivery
    try:
        data = run_lab(**vars(args))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8", newline="\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(data["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
