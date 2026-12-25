"""Validate variable-length masks and distinguish package, backend and kernel evidence."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.flash_integration import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", nargs="+", type=int, default=[3, 1, 2])
    parser.add_argument("--kv", nargs="+", type=int, default=[3, 5, 4])
    parser.add_argument("--major", type=int, default=9)
    parser.add_argument("--alibi", action="store_true")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / ".local/runs/part-07-attention/02-flashattention-versions-and-integration/summary.json",
    )
    args = parser.parse_args()
    try:
        result = run_lab(args.query, args.kv, args.major, args.alibi, args.dtype)
        payload = json.dumps(result, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(payload)


if __name__ == "__main__":
    main()
