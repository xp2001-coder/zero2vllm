"""Create or audit a minimal run directory without overwriting a previous run."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.experiment_record import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--create", type=Path, help="new directory for input, raw results and notes")
    parser.add_argument("--check", type=Path, help="verify the recorded inputs, outputs and current implementation")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-00-orientation/03-working-with-experiments-and-source-code/summary.json")
    args = parser.parse_args()
    try:
        if args.create and args.check:
            raise ValueError("choose --create or --check")
        folder = args.create or args.check
        if folder and args.output.resolve().is_relative_to(folder.resolve()):
            raise ValueError("keep the report outside the evidence directory")
        report = run_lab(args.seed, args.create, args.check)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
