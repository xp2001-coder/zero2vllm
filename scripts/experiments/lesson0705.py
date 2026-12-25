"""Compare paged split and cascade reductions across lengths and batch sizes."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.decode_partitions import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=int, default=4)
    parser.add_argument("--prefix-pages", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / ".local/runs/part-07-attention/05-decode-and-shared-prefix-attention/summary.json",
    )
    args = parser.parse_args()
    try:
        result = run_lab(args.splits, args.prefix_pages, args.repeats)
        payload = json.dumps(result, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(payload)


if __name__ == "__main__":
    main()
