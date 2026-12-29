"""Distribute the same four rows as lesson 12.1 across logical EP ranks."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.moe_placement import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--placement", choices=("linear", "round_robin", "replicate"),
                        default="linear", help="replicate adds two local copies for two ranks")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-12-moe/02-ep/summary.json")
    args = parser.parse_args()
    try:
        report = simulate(args.ranks, args.placement, args.top_k)
    except ValueError as exc:
        parser.error(str(exc))
    for name in ("local_to_logical", "source_to_dest", "jobs_per_rank", "remote_jobs",
                 "remote_token_dest_pairs", "dense_max_error"):
        print(name, report[name])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
