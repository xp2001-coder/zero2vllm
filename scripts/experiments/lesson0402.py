"""Inspect the pinned MetaX pairing or explicitly run the C500 baseline."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.maca_baseline import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--mode", choices=("plan", "offline", "stream"), default="plan")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--fault", choices=("none", "cut"), default="none")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-04-backends/02-the-maca-path-and-c500-baseline/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab(args.profile, args.mode, args.tokens, args.requests,
                         args.concurrency, args.fault)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print("mode", args.mode, "status", report["execution"]["status"])
    if args.mode == "plan":
        print("missing", report["configuration"]["missing_or_unlocked"])
        print("synthetic", report["practice"]["summary"])
    elif report["execution"]["status"] != "consistent":
        raise SystemExit("target run failed or differed, inspect the saved report")


if __name__ == "__main__":
    main()
