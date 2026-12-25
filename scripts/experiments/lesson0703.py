"""Trace automatic and forced selection against a capability matrix."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.attention_capabilities import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=int, default=128)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--kv", default="plain")
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--force", default="auto")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / ".local/runs/part-07-attention/03-selecting-an-attention-backend/summary.json",
    )
    args = parser.parse_args()
    try:
        result = run_lab(args.head, args.dtype, args.kv, args.block, args.lengths, args.force)
        payload = json.dumps(result, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(payload)


if __name__ == "__main__":
    main()
