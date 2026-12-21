"""Replay convolution and recurrent checkpoints after draft rejection."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.state_checkpoints import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=4,
                        help="steps per full checkpoint")
    parser.add_argument("--accepted", type=int, default=2,
                        help="accepted draft prefix length from 0 to 3")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-05-kv-cache/06/summary.json")
    args = parser.parse_args()
    try:
        data = run_lab(args.stride, args.accepted)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print("restore from", data["restore_from"],
          {k: r["next_memory"] for k, r in data["variants"].items()})


if __name__ == "__main__":
    main()
