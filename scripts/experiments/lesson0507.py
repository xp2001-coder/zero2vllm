"""Compare recomputation, host promotion and remote prefix reads."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.offload_prefix_cost import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-rate", type=int, default=2,
                        help="synthetic remote throughput in MiB/ms")
    parser.add_argument("--hide-us", type=int, default=0,
                        help="independent work available to overlap, in microseconds")
    parser.add_argument("--gpu-mib", type=int, default=20,
                        help="available GPU budget for the target history in MiB")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-05-kv-cache/07/summary.json")
    args = parser.parse_args()
    try:
        data = run_lab(args.remote_rate, args.hide_us, args.gpu_mib)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print("choice", data["choice"], {k: v["total_us"] for k, v in data["plans"].items()})


if __name__ == "__main__":
    main()
