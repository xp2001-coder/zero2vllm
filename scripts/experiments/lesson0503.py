"""Audit chained keys for media, adapters and isolation salts."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.prefix_identity import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, default=4,
                        help="tokens per key (1..16)")
    parser.add_argument("--offset", type=int, default=5,
                        help="start of a four-token media item (0..12)")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-05-kv-cache/03/summary.json")
    args = parser.parse_args()
    try:
        data = run_lab(args.block, args.offset)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print({name: row["shared_tokens"] for name, row in data["cases"].items()})


if __name__ == "__main__":
    main()
