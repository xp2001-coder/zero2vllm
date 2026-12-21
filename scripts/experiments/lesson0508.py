"""Separate context admission, direct visibility and cross-layer sharing."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.context_coverage import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=24,
                        help="window including the query position")
    parser.add_argument("--limit", type=int, default=128,
                        help="maximum total length")
    parser.add_argument("--slots", type=int, default=96,
                        help="budget in full-history token equivalents")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-05-kv-cache/08/summary.json")
    args = parser.parse_args()
    try:
        data = run_lab(args.window, args.limit, args.slots)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print([(r["total"], r["status"], r["visible_count"]) for r in data["grid"]])


if __name__ == "__main__":
    main()
