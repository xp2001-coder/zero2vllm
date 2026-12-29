"""SLO lookup on one fixed workload slice, using the lesson 13.2 contract."""
from collections import defaultdict
import hashlib
import json

from zero2vllm.reference.benchmark_protocol import audit_phase
from zero2vllm.reference.disaggregation import number, percentiles, positive_int, require


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def synthetic_trial(role, rate, attempt):
    """One teaching replay. A supplied first token is followed by 127 D tokens."""
    prefill = role == "P"
    count = int(rate * 20)
    name = f"{role}-{rate:g}-{attempt}"
    identity = dict(model_revision="toy-v1", tokenizer_revision="toy-tok-v1",
                    runtime_revision="teaching-only", gpu="synthetic", driver="none",
                    precision="bf16", parallel_layout="TP1 PP1", graph_mode="off",
                    prefix_cache="disabled", kv_dtype="bf16", attention_backend="toy",
                    generation_config="greedy-fixed", dataset_revision="fixed-1024")
    rows = []
    for i in range(count):
        start = round(i * 1000 / rate, 6)
        row = dict(id=f"r{i}", input_tokens=1024, actual_input_tokens=1024,
                   requested_output_tokens=1 if prefill else 128, planned_ms=start,
                   sent_ms=start, status="completed")
        if prefill:
            latency = {6: 36, 8: 44, 10: 64, 12: 76, 14: 95}[rate] + attempt - 2
            if rate == 12 and attempt == 3 and i % 10 == 0:
                latency = 95
            times = [start + latency]
        else:
            gap = {1: 1, 1.5: 1.5, 2: 2, 2.5: 2.25, 3: 3}[rate]
            tail = rate == 2.5 and attempt == 3
            if tail and i in (0, 1):
                gap = 3
            times = [start + 1] + [start + 21 + j * gap for j in range(127)]
            if tail and i in (2, 3):
                times[-1] += 4
            row["decode_evidence"] = dict(evidence_ref=f"toy/{name}/{i}", cached_tokens=1024,
                query_position=1024, attention_tokens=1025, allocated_slots=1152,
                supplied_output_tokens=1, new_decode_tokens=127)
        row.update(token_times_ms=times, end_ms=times[-1])
        if not prefill and rate == 3 and i < 3:
            row.update(status=("timeout", "rejected", "error")[i], token_times_ms=[],
                       end_ms=start + 20)
        rows.append(row)
    record = dict(schema_version=1, source_kind="synthetic", clock="client_monotonic_ms",
                  phase="prefill_first_token" if prefill else "decode_fake",
                  provenance=f"toy/{name}", identity=identity,
                  load=dict(request_rate_rps=rate, max_concurrency=8, request_count=count),
                  window=dict(start_ms=0, end_ms=20000, observation_end_ms=21000), requests=rows)
    return dict(attempt_id=name, gpus_per_instance=1, record=record)


def teaching_sweep():
    trials = [synthetic_trial(role, rate, a)
              for role, rates in (("P", [6, 8, 10, 12, 14]), ("D", [1, 1.5, 2, 2.5, 3]))
              for rate in rates for a in (1, 2, 3) if rate != 14 or a == 1]
    return dict(schema_version=1, workload=dict(input_tokens=1024, output_tokens=128,
                arrival="fixed-gap", prefix="cold"), scan_reference_rps={"P": 16, "D": 4},
                trials=trials)


def _score(run, contract, budgets):
    audit = audit_phase(run)
    r = audit["requested_rate_rps"]
    require(r is not None, "saturation scans belong outside the finite sweep")
    p = run["phase"] == "prefill_first_token"
    reasons = sorted({f["code"] for f in audit["findings"]})
    if audit["arrival_window_seconds"] < 20 or audit["offered"] < 20:
        reasons.append("short_sample")
    planned = sorted(row["planned_ms"] for row in run["requests"])
    if any(abs(b - a - 1000 / r) > 0.001 for a, b in zip(planned, planned[1:])):
        reasons.append("plan_gap_mismatch")
    for metric in ("planned_window_rps", "sent_window_rps", "completed_window_rps"):
        if abs(audit[metric] / r - 1) > 0.0200000001:
            reasons.append(metric)
    qualified = 0
    measures = defaultdict(list)
    for row in run["requests"]:
        require(row["input_tokens"] == contract["input_tokens"] and
                row["requested_output_tokens"] == (1 if p else contract["output_tokens"]),
                "length bucket mismatch")
        if row["status"] != "completed":
            continue
        times = row["token_times_ms"]
        if p:
            values = {"first_ms": times[0] - row["planned_ms"]}
        else:
            require(row["decode_evidence"]["supplied_output_tokens"] == 1,
                    "this slice requires the first token from P")
            new = times[1:]
            values = {"step_ms": (new[-1] - new[0]) / (len(new) - 1),
                      "stall_ms": max(b - a for a, b in zip(new, new[1:]))}
        for key, value in values.items():
            measures[key].append(value)
        qualified += int(all(v <= budgets[k] for k, v in values.items()))
    if qualified * 100 < 95 * audit["offered"]:
        reasons.append("joint_below_95pct")
    return dict(qualified=qualified, offered=audit["offered"], statuses=audit["status_counts"],
                sent_rps=audit["sent_window_rps"], completed_rps=audit["completed_window_rps"],
                completed_latency_ms={k: percentiles(v) for k, v in measures.items()},
                reasons=reasons, evidence=run["provenance"], sha256=digest(run))


def lookup(sweep, first_ms=80, step_ms=2.5, stall_ms=5):
    """A stage point needs three attempts, and every recorded attempt must pass."""
    require(sweep["schema_version"] == 1, "unexpected sweep schema")
    buckets = sweep["workload"]
    positive_int(buckets["input_tokens"], "input_tokens")
    require(positive_int(buckets["output_tokens"], "output_tokens") >= 3, "need two D tokens")
    require(buckets["arrival"] == "fixed-gap" and buckets["prefix"] == "cold",
            "only the fixed-gap cold-cache slice is supported")
    limits = dict(first_ms=first_ms, step_ms=step_ms, stall_ms=stall_ms)
    for key, v in limits.items():
        number(v, key)
    groups = {"P": defaultdict(list), "D": defaultdict(list)}
    identities, seen, evidence = {}, set(), set()
    kind = None
    for trial in sweep["trials"]:
        run, name = trial["record"], trial["attempt_id"]
        require(isinstance(name, str) and name and name not in seen, "invalid or duplicate attempt")
        seen.add(name)
        ref = run["provenance"]
        require(isinstance(ref, str) and ref and ref not in evidence, "duplicate or empty provenance")
        evidence.add(ref)
        score = _score(run, buckets, limits)
        role = "P" if run["phase"] == "prefill_first_token" else "D"
        rate = run["load"]["request_rate_rps"]
        key = dict(phase=run["phase"], identity=run["identity"],
                   gpus_per_instance=positive_int(trial["gpus_per_instance"], "gpus_per_instance"),
                   max_concurrency=run["load"]["max_concurrency"])
        require(identities.setdefault(role, key) == key, "mixed identity, mode or concurrency")
        kind = kind or run["source_kind"]
        require(kind == run["source_kind"], "mixed evidence types")
        groups[role][rate].append(dict(attempt_id=name, **score))
    require(kind is not None, "empty sweep")
    if len(identities) == 2:
        for field in ("model_revision", "tokenizer_revision", "dataset_revision", "generation_config",
                      "precision", "kv_dtype", "prefix_cache"):
            require(identities["P"]["identity"][field] == identities["D"]["identity"][field],
                    f"incompatible stages: {field}")
    stages = {}
    for role, group in groups.items():
        points = []
        for rate, rows in sorted(group.items()):
            reasons = {reason for row in rows for reason in row["reasons"]}
            if len(rows) < 3:
                reasons.add("too_few_repeats")
            floor = min(x["completed_rps"] for x in rows)
            points.append(dict(target_rps=rate, trials=rows, reasons=sorted(reasons),
                               usable_rps=None if reasons else min(rate, floor)))
        eligible = [x for x in points if x["usable_rps"] is not None]
        best = max(eligible, key=lambda x: x["usable_rps"], default=None)
        stages[role] = dict(points=points, selected_target_rps=best["target_rps"] if best else None,
                            capacity_rps=best["usable_rps"] if best else None)
    return dict(schema_version=1, source_kind=kind, workload=buckets, stage_contracts=identities,
                limits_ms=limits, input_sha256=digest(sweep), stages=stages,
                scan_reference_rps=sweep.get("scan_reference_rps"),
                scope="Stage screening only. No end-to-end SLO, service or hardware certification.")


def holdout(points, at):
    """Fit the segment between two neighboring knots after removing one observation."""
    xs = sorted(points)
    require(at in xs and xs[0] < at < xs[-1], "need an interior held-out point")
    i = xs.index(at)
    low, high = xs[i - 1], xs[i + 1]
    predicted = points[low] + (at - low) * (points[high] - points[low]) / (high - low)
    return dict(bounds=[low, high], prediction=predicted, actual=points[at],
                residual=points[at] - predicted)
