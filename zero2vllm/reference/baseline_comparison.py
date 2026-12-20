"""Compare only like-for-like, complete runs. No cross-device performance claims."""
from copy import deepcopy
import json
import math

from zero2vllm.reference.single_device import complete, summary, workload as make_workload


def numeric(reference, candidate, atol, rtol):
    if not reference or len(reference) != len(candidate):
        raise ValueError("require equally sized, non-empty arrays")
    if not all(math.isfinite(x) for x in (*reference, *candidate, atol, rtol)) or min(atol, rtol) < 0:
        raise ValueError("expected finite inputs and nonnegative tolerances")
    bounds = [atol + rtol*abs(x) for x in reference]
    diff = [abs(x-y) for x, y in zip(reference, candidate, strict=True)]
    return {"absolute_errors": [round(x, 9) for x in diff],
            "thresholds": [round(x, 9) for x in bounds],
            "outside": [i for i, (err, bound) in enumerate(zip(diff, bounds)) if err > bound],
            "argmax": [max(range(len(row)), key=row.__getitem__) for row in (reference, candidate)]}


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def valid_workload(work):
    try:
        expected = make_workload(work["max_tokens"], work["requests"], work["concurrency"])
    except (ValueError, KeyError, TypeError):
        return False
    return work == expected and all(type(work[k]) is type(v) for k, v in expected.items())


def compare(left, right):
    blockers, failures, mismatches, rates = [], [], [], {}
    for key in ("mode", "workload"):
        if left[key] != right[key]:
            blockers.append(key)
    for path in ("model.id", "model.revision", "model.dtype", "runtime.vllm",
                 "serving.tensor_parallel_size", "serving.enforce_eager",
                 "serving.max_model_len", "serving.max_num_seqs", "serving.gpu_memory_utilization"):
        block, key = path.split(".")
        values = [r["declared"][block][key] for r in (left, right)]
        if (not values[0] or type(values[0]) is not type(values[1])
                or values[0] != values[1] or (isinstance(values[0], str) and not values[0].strip())):
            blockers.append(path)
    for key, report in zip(("cuda", "maca"), (left, right)):
        if report["backend"] != key or report["mode"] not in ("offline", "stream"):
            blockers.append(f"{key}:wrong_target_or_plan")
        run = report["execution"]
        workload = report["workload"]
        if not valid_workload(workload):
            blockers.append(f"{key}:workload")
            continue
        if report.get("configuration", {}).get("configuration_complete") is not True:
            blockers.append(f"{key}:configuration")
        warmup = run.get("warmup") or {}
        if not complete(warmup, workload["max_tokens"]):
            failures.append({"side": key, "error": warmup.get("error", "invalid warmup")})
        rows = run.get("rows", [])
        if run.get("status") != "consistent" or not rows or len(rows) != workload["requests"]:
            failures.append({"side": key, "status": run.get("status"),
                             "error": run.get("error") or run.get("warmup", {}).get("error")})
        for i, row in enumerate(rows):
            if not complete(row, workload["max_tokens"]):
                failures.append({"side": key, "index": i, "error": row.get("error", "incomplete")})
            elif any(row[field] != warmup.get(field) for field in ("prompt_ids", "output_ids")):
                failures.append({"side": key, "index": i, "error": "inconsistent repeated request"})
        ms = run.get("summary", {}).get("window_ms")
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
            blockers.append(f"{key}:window")
        elif all(complete(r, workload["max_tokens"]) for r in rows):
            fresh = summary(rows, ms)
            if fresh != run["summary"]:
                blockers.append(f"{key}:summary")
            rates[key] = fresh["complete_output_tokens_s"]
    if not failures and not blockers:
        for i, (lhs, rhs) in enumerate(zip(left["execution"]["rows"],
                                          right["execution"]["rows"], strict=True)):
            for field in ("prompt_ids", "output_ids"):
                pos = first_difference(lhs[field], rhs[field])
                if pos is not None:
                    mismatches.append({"index": i, "field": field, "first_position": pos})
                    break
    clean = not (blockers or failures or mismatches)
    return {"alignment": "aligned_records" if clean else "review", "blockers": blockers,
            "failures": failures, "mismatches": mismatches,
            "output_tokens_per_second": rates if clean else None}


def example_pair():
    row = {"prompt_ids": [2, 3, 5], "output_ids": [7, 8, 9], "reason": "length"}
    left = {"backend": "cuda", "mode": "stream",
            "declared": {"model": {"id": "fixture", "revision": "toy-v1", "dtype": "float16"},
                         "runtime": {"vllm": "fixture"},
                         "serving": {"tensor_parallel_size": 1, "max_model_len": 1024,
                                     "max_num_seqs": 4, "enforce_eager": True,
                                     "gpu_memory_utilization": 0.7}},
            "configuration": {"configuration_complete": True},
            "workload": make_workload(3, 1, 1),
            "execution": {"status": "consistent", "warmup": deepcopy(row),
                          "rows": [row], "summary": summary([row], 20)}}
    right = deepcopy(left)
    right["backend"] = "maca"
    return left, right


def practice():
    left, right = example_pair()
    cases = {"aligned": compare(left, right)}
    for name, keys, value in [
        ("weight", ("declared", "model", "revision"), "toy-v2"),
        ("dtype", ("declared", "model", "dtype"), "bfloat16"),
        ("prompt", ("execution", "rows", 0, "prompt_ids"), [2, 3]),
        ("output", ("execution", "rows", 0, "output_ids"), [7, 0, 9]),
        ("failed", ("execution", "rows", 0), {"error": "timeout"}),
    ]:
        sample = deepcopy(right)
        target = sample
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
        if name in ("prompt", "output"):
            sample["execution"]["warmup"][keys[-1]] = value
        cases[name] = compare(left, sample)
    return cases


def run_lab(cuda=None, maca=None, atol=0.001, rtol=0.01):
    tolerance = numeric([0, 1.0, 1.0002], [0.0008, 1.0004, 1.0001], atol, rtol)
    if cuda is None and maca is None:
        return {"kind": "synthetic controls, not a device measurement", "cases": practice(),
                "logit_example": tolerance}
    if not cuda or not maca:
        raise ValueError("provide both --cuda and --maca")
    try:
        left, right = (json.loads(p.read_text("utf-8-sig")) for p in (cuda, maca))
        return {"kind": "reported runs, verify physical provenance separately",
                "records": compare(left, right), "logit_example": tolerance}
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("expected two reports from 4.1 and 4.2") from exc
