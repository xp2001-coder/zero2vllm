"""Replay mixed arrivals and audit queueing, fairness, preemption and throughput."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.batch_fairness import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--burst", type=int, default=6)
    parser.add_argument("--long-length", type=int, default=9)
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-06-scheduling/01/summary.json")
    args = parser.parse_args()
    output = args.output
    del args.output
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
