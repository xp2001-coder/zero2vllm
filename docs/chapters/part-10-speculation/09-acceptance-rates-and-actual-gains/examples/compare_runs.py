"""Pair lesson 10.7 A100 runs by offered QPS and repetition, without loading vLLM."""

import argparse
import json
import math
from pathlib import Path
import runpy
from statistics import median


PROBE = runpy.run_path(str(
    Path(__file__).resolve().parents[2]
    / "07-dynamic-speculation-and-adaptive-verification/examples/measure_adaptive.py"
))
MODES = ("target", "fixed", "adaptive")


def ratio(n, d):
    return n / d if d else None


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def token_ids(ids):
    return isinstance(ids, list) and bool(ids) and all(type(i) is int and i >= 0 for i in ids)


def window_metrics(rows, qps, ttft_ms, tpot_ms):
    """Reconstruct the window from planned arrival 0 to the last observed completion."""
    if not isinstance(rows, list) or not rows or not all(
        is_number(v) and v > 0 for v in (qps, ttft_ms, tpot_ms)
    ):
        raise ValueError("need requests, positive QPS and positive SLOs in ms")
    window_ms = 0
    output_tokens = passed = 0
    misses = {"ttft_only": 0, "tpot_only": 0, "both": 0}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not token_ids(row.get("ids")) or len(row["ids"]) < 2:
            raise ValueError(f"request {i}: expected at least two token IDs")
        length = len(row["ids"])
        lag, first, per_token, end = (
            row.get(name) for name in ("lag_ms", "ttft_ms", "tpot_ms", "e2e_ms")
        )
        if (not all(is_number(v) and v >= 0 for v in (lag, first, per_token, end))
                or not 0 <= lag <= first <= end or end == 0
                or not math.isclose(per_token, (end - first) / (length - 1), abs_tol=1e-9)):
            raise ValueError(f"request {i}: inconsistent timing or TPOT")
        window_ms = max(window_ms, i * 1000 / qps + end)
        output_tokens += length
        if first <= ttft_ms and per_token <= tpot_ms:
            passed += 1
        elif first > ttft_ms and per_token > tpot_ms:
            misses["both"] += 1
        else:
            misses["ttft_only" if first > ttft_ms else "tpot_only"] += 1

    metrics = {
        "window_ms": window_ms, "output_tokens": output_tokens,
        "output_tps": 1000 * output_tokens / window_ms,
        "slo_pass": passed, "slo_misses": misses, "goodput_rps": 1000 * passed / window_ms,
    }
    for key in ("lag_ms", "ttft_ms", "tpot_ms", "e2e_ms"):
        values = [row[key] for row in rows]
        for p in (50, 95, 99):
            metrics[f"p{p}_{key}"] = PROBE["percentile"](values, p)
    return metrics


def diagnostic_metrics(mode, diagnostic):
    """Counters come from a separate replay. They have no timed-pass duration."""
    if mode not in ("fixed", "adaptive") or not isinstance(diagnostic, dict):
        raise ValueError("missing DSpark diagnostic")
    steps = diagnostic.get("trace")
    if not isinstance(steps, list) or any(
        not isinstance(step, dict) or not {"batch", "k", "scheduled", "verified"} <= step.keys()
        for step in steps
    ):
        raise ValueError("incomplete runner trace")
    summary = PROBE["summarize_steps"](steps, diagnostic.get("accepted"))
    for name in ("scheduled", "verified", "trimmed"):
        if type(diagnostic.get(name)) is not int or summary[name] != diagnostic[name]:
            raise ValueError(f"trace and summary disagree on {name}")
    if mode == "fixed" and summary["trimmed"]:
        raise ValueError("unexpected trimming in fixed verification")
    return {
        **summary,
        "accepted_per_scheduled": ratio(summary["accepted"], summary["scheduled"]),
        "accepted_per_verified": ratio(summary["accepted"], summary["verified"]),
    }


def paired_effects(stats, base):
    return {
        "output_speedup": stats["output_tps"] / base["output_tps"],
        "goodput_delta_rps": stats["goodput_rps"] - base["goodput_rps"],
        "goodput_ratio": ratio(stats["goodput_rps"], base["goodput_rps"]),
    }


def compare_trial(target, fixed, adaptive, ttft_ms, tpot_ms):
    """Refuse the entire triplet if either replay diverged from the target."""
    if not isinstance(target, dict) or not isinstance(target.get("workload"), dict):
        raise ValueError("missing target workload")
    workload = target["workload"]
    prompts, count = workload.get("prompts"), workload.get("count")
    if (not isinstance(prompts, list) or len(prompts) != 2 or not all(map(token_ids, prompts))
            or not isinstance(workload.get("device"), str) or "A100" not in workload["device"]
            or not isinstance(workload.get("torch"), str) or not workload["torch"]
            or str(workload.get("vllm")).split("+", 1)[0] != "0.34.0"
            or type(count) is not int or count < 1 or workload.get("tokens") != PROBE["TOKENS"]):
        raise ValueError("expected the 10.7 A100 workload with vLLM 0.34.0")

    trial = {}
    for mode, report in zip(MODES, (target, fixed, adaptive)):
        if (not isinstance(report, dict) or report.get("mode") != mode
                or report.get("workload") != workload
                or report.get("cudagraph_mode") != "FULL_DECODE_ONLY"
                or report.get("schedule") is not None):
            raise ValueError(f"{mode}: incompatible workload, mode or graph")
        rows = report.get("requests")
        stats = window_metrics(rows, workload.get("qps"), ttft_ms, tpot_ms)
        if len(rows) != count or any(len(row["ids"]) != workload["tokens"] for row in rows):
            raise ValueError(f"{mode}: incomplete request set or output length")
        stats["diagnostic"] = None
        if mode != "target":
            if (report.get("mismatched_requests") != [] or report.get("trace_mismatch_ids") != {}
                    or any(a["ids"] != b["ids"] for a, b in zip(rows, target["requests"]))):
                raise ValueError(f"{mode}: check timed and diagnostic IDs against target")
            stats["diagnostic"] = diagnostic_metrics(mode, report.get("diagnostic"))
        trial[mode] = stats
        stats.update(paired_effects(stats, trial["target"]))
    trial["adaptive"]["vs_fixed"] = paired_effects(trial["adaptive"], trial["fixed"])
    return trial


def compare_runs(directories, rates, ttft_ms, tpot_ms):
    """Keep per-run values. Take medians of paired effects within each rate only."""
    if (not directories or len({d.resolve() for d in directories}) != len(directories)
            or not rates or len(set(rates)) != len(rates)):
        raise ValueError("supply distinct trial directories and distinct rates")
    common = None
    by_rate = {}
    for qps in rates:
        trials = []
        for directory in directories:
            reports = [
                json.loads((directory / f"{mode}-{qps}.json").read_bytes()) for mode in MODES
            ]
            trial = compare_trial(*reports, ttft_ms, tpot_ms)
            workload = reports[0]["workload"].copy()
            if workload.pop("qps") != qps or (common is not None and workload != common):
                raise ValueError(f"{directory} at {qps} QPS: inconsistent rate or workload")
            common = workload
            trials.append(trial)
        paired = {}
        for mode in ("fixed", "adaptive", "adaptive_vs_fixed"):
            if mode == "adaptive_vs_fixed":
                comparisons = [trial["adaptive"]["vs_fixed"] for trial in trials]
            else:
                comparisons = [trial[mode] for trial in trials]
            paired[mode] = {}
            for metric in ("output_speedup", "goodput_delta_rps", "goodput_ratio"):
                values = [entry[metric] for entry in comparisons]
                paired[mode][metric] = None if None in values else median(values)
        by_rate[str(qps)] = {"trials": trials, "paired_median": paired}
    return {
        "slo_ms": {"ttft": ttft_ms, "tpot": tpot_ms},
        "workload": common, "trial_order": list(map(str, directories)), "by_qps": by_rate,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--rates", type=int, nargs="+", required=True)
    parser.add_argument("--ttft-ms", type=float, required=True)
    parser.add_argument("--tpot-ms", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare_runs(args.directories, args.rates, args.ttft_ms, args.tpot_ms)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for qps, result in report["by_qps"].items():
        print(f"{qps} req/s", json.dumps(result["paired_median"]))


if __name__ == "__main__":
    main()
