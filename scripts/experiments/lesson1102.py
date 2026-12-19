"""Reproduce one integer TP trace, then vary the degree for a GQA budget."""

import argparse
import json

from scripts.common import ROOT
from zero2vllm.reference.tensor_parallel import gqa, mlp, vocabulary


DEFAULT_OUTPUT = ROOT / ".local/runs/part-11-parallelism/02-tp/summary.json"


def run_lab(tp=2, token=4, context=4096, tokens=1, kv_heads=4):
    trace, vocab = mlp(tp), vocabulary(token, tp)
    budgets = [gqa(p, kv_heads=kv_heads, context=context, tokens=tokens) for p in (1, 2, 4, 8)]
    if trace["output_per_rank"] != [trace["dense"]] * tp:
        raise RuntimeError("TP output differs from dense")
    if any(b["kv_bytes_group"] != budgets[0]["kv_bytes_group"] * b["copies_per_kv_head"]
           for b in budgets):
        raise RuntimeError("inconsistent replication accounting")
    return {
        "schema_version": 1, "scope": "CPU integer forward and logical BF16 bytes only",
        "parameters": dict(tp=tp, token=token, context=context, tokens=tokens, kv_heads=kv_heads),
        "mlp": trace, "vocabulary": vocab, "gqa": budgets,
    }


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4), default=2, help="four-wide MLP and vocab")
    parser.add_argument("--token", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--context", type=int, default=4096, help="cached tokens per sequence")
    parser.add_argument("--tokens", type=int, default=1, help="rows in this collective")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        report = run_lab(args.tp, args.token, args.context, args.tokens, args.kv_heads)
    except ValueError as exc:
        parser.error(str(exc))
    print("MLP:", report["mlp"]["output_per_rank"], "embedding:", report["vocabulary"]["embedding"])
    print("TP   KV/rank(B)  KV/group(B)  send/rank(B)")
    for row in report["gqa"]:
        print(f"{row['tp']:2} {row['kv_bytes_per_rank']:12} {row['kv_bytes_group']:12}"
              f" {row['one_all_reduce']['send_per_rank']:13}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
