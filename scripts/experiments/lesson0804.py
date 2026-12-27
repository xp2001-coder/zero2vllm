"""Compare split and fused RMSNorm + dynamic INT8 contracts with a shared consumer."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.norm_fusion import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eps", type=float, default=1e-5)
    parser.add_argument("--keep", action="store_true", help="an extra consumer reads normalized values")
    parser.add_argument("--fault", choices=("none","tensor","truncate"), default="none")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-08-compilation/04-compute-fusion-passes/summary.json")
    args = parser.parse_args()
    try:
        report = run_lab(args.eps, args.keep, args.fault)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
