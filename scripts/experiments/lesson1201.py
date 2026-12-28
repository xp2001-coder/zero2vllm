"""Follow four hidden states through routing, expert sorting and weighted combine."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.moe_routing import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=2, help="experts selected per row (1..4)")
    parser.add_argument("--no-renorm", action="store_true", help="keep full softmax probabilities")
    parser.add_argument("--no-shared", action="store_true", help="remove the parallel x/2 branch")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-12-moe/01-routing/summary.json")
    args = parser.parse_args()
    try:
        result = simulate(args.top_k, not args.no_renorm, not args.no_shared)
    except ValueError as exc:
        parser.error(str(exc))
    for key in ("count_by_expert", "packed_to_flat", "output", "dense_max_error",
                "wrong_order_max_error"):
        print(key, result[key])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
