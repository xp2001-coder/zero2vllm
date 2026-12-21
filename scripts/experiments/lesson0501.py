"""Trace six cache layouts and account for tail waste."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.paged_layout import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, default=4,
                        help="tokens per page in the first run")
    parser.add_argument("--lengths", type=str, default="3,8,9,14",
                        help="comma-separated request lengths")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-05-kv-cache/01/summary.json")
    args = parser.parse_args()
    try:
        data = run_lab(args.block, args.lengths)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print("wasted bytes", [r["waste_bytes"] for r in data["capacity"]],
          "probe offsets", [r["probe"] for r in data["layouts"]])


if __name__ == "__main__":
    main()
