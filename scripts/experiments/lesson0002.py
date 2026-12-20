"""Compare plain and chat inputs and optionally exercise the in-process ASGI application."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.first_generation import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="春夏")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--serve", action="store_true", help="also send the IDs through the 2.7 ASGI service")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-00-orientation/02-your-first-model-generation/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab(args.text, args.limit, not args.plain, args.serve)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
