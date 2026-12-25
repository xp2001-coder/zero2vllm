"""Audit quantized layouts, shard shapes and tuning costs."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.kernel_dispatch import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--arch", type=int, default=90)
    parser.add_argument("--quant", default="int4")
    parser.add_argument("--group", type=int, default=128)
    parser.add_argument("--prefer", default="auto")
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--setup", type=int, default=400)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / ".local/runs/part-07-attention/07-kernel-selection-and-tuning/summary.json",
    )
    args = parser.parse_args()
    try:
        result = run_lab(args.tokens, args.width, args.tp, args.arch, args.quant, args.group, args.prefer, args.calls, args.setup)
        payload = json.dumps(result, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(payload)


if __name__ == "__main__":
    main()
