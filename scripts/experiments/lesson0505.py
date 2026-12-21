"""Account for live ranges, aligned pages and joint recovery points."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.hybrid_pages import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=14,
                        help="number of committed tokens (1..2048)")
    parser.add_argument("--block", type=int, default=4,
                        help="positions per attention block")
    parser.add_argument("--window", type=int, default=5,
                        help="sliding window including the new token")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-05-kv-cache/05/summary.json")
    args = parser.parse_args()
    try:
        data = run_lab(args.length, args.block, args.window)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print("allocated", data["allocated"], "live", data["live"], "joint hit", data["joint"]["hit"])


if __name__ == "__main__":
    main()
