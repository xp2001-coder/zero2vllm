"""Check latent projection equivalence and measure sparse selection error."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.latent_attention import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--visible", type=int, default=5)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / ".local/runs/part-07-attention/04-mla-and-sparse-attention/summary.json",
    )
    args = parser.parse_args()
    try:
        result = run_lab(args.top_k, args.visible)
        payload = json.dumps(result, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8", newline="\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(payload)


if __name__ == "__main__":
    main()
