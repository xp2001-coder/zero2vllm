"""Check microbatch thresholds, communication overlap and critical paths."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.microbatch_overlap import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--peer", type=int, default=48)
    parser.add_argument("--query", type=int, default=1)
    parser.add_argument("--comm", type=int, default=3)
    parser.add_argument("--expert", type=int, default=5)
    parser.add_argument("--overhead", type=int, default=2)
    parser.add_argument("--prefill", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-06-scheduling/05/summary.json")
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
