"""Check tiled softmax probabilities, attention outputs and masks."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.online_attention import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", type=int, default=2)
    parser.add_argument("--shift", type=float, default=0.0)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / ".local/runs/part-07-attention/01-flashattention-principles/summary.json",
    )
    args = parser.parse_args()
    try:
        result = run_lab(args.tile, args.shift)
        payload = json.dumps(result, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(payload)


if __name__ == "__main__":
    main()
