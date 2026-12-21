"""Replay full-block prefix hits and the last-token boundary."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.prefix_boundaries import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, default=4,
                        help="tokens per complete block (1..64)")
    parser.add_argument("--capacity", type=int, default=4,
                        help="retained completed blocks")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-05-kv-cache/02/summary.json")
    args = parser.parse_args()
    try:
        data = run_lab(args.block, args.capacity)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print([row["skipped"] for row in data["cases"].values()],
          "after pressure", data["pressure"][-1]["skipped"])


if __name__ == "__main__":
    main()
