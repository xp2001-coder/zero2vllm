"""Replay shared references, preemption and replica queues."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.cache_lifecycle import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, default=3,
                        help="number of retained blocks, at least 3")
    parser.add_argument("--gap", type=int, default=1,
                        help="integer arrival interval in synthetic ticks")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-05-kv-cache/04/summary.json")
    args = parser.parse_args()
    try:
        data = run_lab(args.capacity, args.gap)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print({p: [r["hits"], r["total_wait"], r["makespan"]]
           for p, r in data["routing"].items()})


if __name__ == "__main__":
    main()
