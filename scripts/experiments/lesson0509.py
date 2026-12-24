"""Compare DSA index reuse schedules and sparse output drift."""
import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.sparse_index_reuse import run_lab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency", type=int, default=3,
                        help="positive indexing frequency, layer offset fixed to 2")
    parser.add_argument("--k", type=int, default=2,
                        help="selected positions (1..6)")
    parser.add_argument("--pattern", type=str, default="",
                        help="optional eight-layer F/S string, starting with F")
    parser.add_argument("--output", type=Path,
                        default=ROOT / ".local/runs/part-05-kv-cache/09/summary.json")
    args = parser.parse_args()
    try:
        data = run_lab(args.frequency, args.k, args.pattern)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print([(data[key]["pattern"], data[key]["cost"], data[key]["overlap"],
            data[key]["mean_abs_error"]) for key in ("baseline", "candidate", "stress")])


if __name__ == "__main__":
    main()
