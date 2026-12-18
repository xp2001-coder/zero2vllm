"""Audit detailed, untrimmed chain proposals from lesson 10.8, or run a tiny example."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean


EXAMPLE = {"A": [(3, 3), (2, 1)], "B": [(3, 0), (1, 1)]}


def fraction(n, d):
    return n / d if d else None


def summarize(requests):
    """Each pair is (drafted, accepted prefix). Never infer delivered IDs here."""
    steps = []
    ratios = {}
    for name, pairs in requests.items():
        if any(type(d) is not int or type(a) is not int or not 0 <= a <= d for d, a in pairs):
            raise ValueError(f"{name}: invalid draft or prefix length")
        ratios[name] = fraction(sum(a for d, a in pairs), sum(d for d, a in pairs))
        steps.extend(pairs)
    n = len(steps)
    drafted, accepted = sum(d for d, a in steps), sum(a for d, a in steps)
    defined = [rate for rate in ratios.values() if rate is not None]
    positions = []
    for j in range(1, max((d for d, a in steps), default=0) + 1):
        offered = sum(d >= j for d, a in steps)
        reached = sum(d >= j and a >= j - 1 for d, a in steps)
        hits = sum(a >= j for d, a in steps)
        positions.append({
            "position": j, "offered": offered, "reached": reached, "accepted": hits,
            "per_round": fraction(hits, n), "per_offered": fraction(hits, offered),
            "per_reached": fraction(hits, reached),
        })
    return {
        "steps": n, "drafted": drafted, "accepted": accepted,
        "micro": fraction(accepted, drafted), "per_request": ratios,
        "macro": mean(defined) if defined else None,
        "mean_acceptance_length": 1 + accepted / n if n else None,
        "positions": positions,
    }


def from_recovery(report):
    """Only the fixed DSpark profile with adaptive verification disabled in 10.8."""
    if (not isinstance(report, dict) or report.get("mode") not in ("spec", "apc", "graph", "async")
            or report.get("errors") != [] or not isinstance(report.get("completed"), dict)
            or set(report["completed"]) != {"A", "B"}):
        raise ValueError("need a successful 10.8 speculation run with completed A and B")
    requests = {}
    for name, row in report["completed"].items():
        m = row.get("metrics") if isinstance(row, dict) else None
        if not isinstance(m, dict) or m.get("num_spec_tokens") != 7:
            raise ValueError(f"{name}: need the 10.8 seven-candidate profile")
        ds, ac = m.get("per_step_drafted"), m.get("per_step_accepted")
        if (not isinstance(ds, list) or not isinstance(ac, list) or len(ds) != len(ac)
                or any(type(x) is not int or not 0 <= x <= 7 for x in ds + ac)
                or 7 not in ds or any(a > d for d, a in zip(ds, ac))):
            raise ValueError(f"{name}: need aligned, valid detailed steps including a full draft")
        counts = Counter(ac)
        if (len(ds) != m.get("num_spec_steps") or sum(ds) != m.get("num_draft_tokens")
                or sum(ac) != m.get("num_accepted_draft_tokens")
                or [counts[i] for i in range(8)] != m.get("acceptance_histogram")):
            raise ValueError(f"{name}: detailed steps disagree with summary")
        requests[name] = list(zip(ds, ac))
    return requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, help="10.8 check_cache_recovery.py JSON")
    args = parser.parse_args()
    try:
        requests = EXAMPLE if args.report is None else from_recovery(json.loads(args.report.read_bytes()))
        print(json.dumps(summarize(requests), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
