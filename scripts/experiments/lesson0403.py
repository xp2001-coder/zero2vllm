"""Compare declared inputs, raw outputs, and windows from two single-device reports."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.baseline_comparison import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", type=Path)
    parser.add_argument("--maca", type=Path)
    parser.add_argument("--atol", type=float, default=0.001)
    parser.add_argument("--rtol", type=float, default=0.01)
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-04-backends/03-the-same-experiment-on-two-platforms/summary.json")
    args = parser.parse_args()
    try:
        if args.output.resolve() in [p.resolve() for p in (args.cuda, args.maca) if p]:
            raise ValueError("keep the output separate from both inputs")
        report = run_lab(args.cuda, args.maca, args.atol, args.rtol)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(report.get("records", report.get("cases")))
    print("synthetic logits", report["logit_example"])


if __name__ == "__main__":
    main()
