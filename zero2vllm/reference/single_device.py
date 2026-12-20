"""Single-card evidence collection. Dry runs never import GPU packages or send requests."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
import tomllib

from zero2vllm.environment import collect_environment
from zero2vllm.profiles import inspect_profile

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = {"cuda": "cuda/a100.toml", "maca": "maca/c500.toml"}
PROMPT = "The first three prime numbers are"
ALIAS = "zero2vllm"


def workload(tokens, requests, concurrency):
    for value, high in ((tokens, 64), (requests, 256), (concurrency, 4)):
        if type(value) is not int or not 1 <= value <= high:
            raise ValueError(f"expected a positive integer up to {high}")
    if concurrency > requests:
        raise ValueError("concurrency must not exceed requests")
    return {"prompt": PROMPT, "temperature": 0, "seed": 7, "max_tokens": tokens,
            "ignore_eos": True, "requests": requests, "concurrency": concurrency}


def valid_ids(ids):
    return isinstance(ids, list) and bool(ids) and all(type(i) is int and i >= 0 for i in ids)


def complete(row, expected):
    return ("error" not in row and valid_ids(row.get("prompt_ids"))
            and valid_ids(row.get("output_ids")) and len(row["output_ids"]) == expected
            and row.get("reason") == "length")


def checked_generation(row, expected):
    """Keep the original sequence in the failure report, outside the throughput numerator."""
    if complete(row, expected):
        return row
    return {**row, "error": row.get("error", "missing IDs, unexpected length or termination")}


def stream_result(events, expected):
    """Audit timestamped v0.22 Completions events, not Chat Completions."""
    response_id = prompt = reason = first = usage = None
    done, last, ids, deliveries = False, 0.0, [], []
    for ms, item in events:
        if done or not math.isfinite(ms) or ms < last:
            raise ValueError("late event or nonmonotone timestamp")
        last = ms
        if item == "[DONE]":
            done = True
            continue
        if not isinstance(item, dict) or "error" in item:
            raise ValueError("stream reported an error")
        key = item.get("id")
        if not isinstance(key, str) or not key or response_id not in (None, key):
            raise ValueError("response ID mismatch")
        response_id = key
        choices = item.get("choices")
        if choices == []:
            if reason is None or usage is not None or not isinstance(item.get("usage"), dict):
                raise ValueError("unexpected usage")
            usage = item["usage"]
            continue
        if (not isinstance(choices, list) or len(choices) != 1 or reason is not None
                or not isinstance(choices[0], dict) or choices[0].get("index") != 0):
            raise ValueError("invalid single completion")
        part = choices[0]
        incoming = part.get("prompt_token_ids")
        if incoming is not None:
            if prompt is not None or not isinstance(incoming, list):
                raise ValueError("ambiguous prompt IDs")
            prompt = incoming
        delta = part.get("token_ids")
        if not isinstance(delta, list):
            raise ValueError("expected return_token_ids support")
        if delta:
            if first is None:
                first = ms
            ids.extend(delta)
            deliveries.append({"ms": ms, "ids": delta})
        reason = part.get("finish_reason")
    if not done or not prompt or not usage or reason != "length" or len(ids) != expected:
        raise ValueError("missing completion, prompt, usage, or final marker")
    if any(type(i) is not int or i < 0 for i in prompt + ids):
        raise ValueError("invalid token id")
    if (usage.get("completion_tokens") != len(ids) or usage.get("prompt_tokens") != len(prompt)
            or usage.get("total_tokens") != len(prompt) + len(ids)):
        raise ValueError("token accounting mismatch")
    return {"id": response_id, "prompt_ids": prompt, "output_ids": ids,
            "first_ids_ms": first, "end_ms": last, "deliveries": deliveries, "reason": reason}


def summary(rows, elapsed_ms):
    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
        raise ValueError("invalid observation window")
    good = [r for r in rows if "error" not in r]
    total = sum(len(r["output_ids"]) for r in good)
    return {"attempts": len(rows), "complete": len(good),
            "failed": len(rows)-len(good), "window_ms": elapsed_ms,
            "complete_output_tokens_s": round(1000*total/elapsed_ms, 3),
            "mean_first_ids_ms": round(mean(r["first_ids_ms"] for r in good), 3)
            if good and all("first_ids_ms" in r for r in good) else None}


def synthetic(fault="none"):
    """Two successful fixture streams unless the second stream is truncated."""
    rows = []
    for i, first in enumerate((12, 16)):
        key = f"demo-{i}"
        events = [
            (first, {"id": key, "choices": [{"index": 0, "prompt_token_ids": [2, 3, 5],
                                             "token_ids": [7]}]}),
            (first+6, {"id": key, "choices": [{"index": 0, "token_ids": [8, 9],
                                               "finish_reason": "length"}]}),
            (first+7, {"id": key, "choices": [], "usage": {
                "prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}}),
            (first+8, "[DONE]"),
        ]
        if i and fault == "cut":
            events.pop()
        try:
            rows.append(stream_result(events, 3))
        except ValueError as exc:
            rows.append({"id": key, "error": str(exc)})
    return {"kind": "synthetic protocol fixture, no hardware", "rows": rows,
            "summary": summary(rows, 44)}


def _request(port, work):
    payload = {k: v for k, v in work.items() if k not in ("requests", "concurrency")}
    payload.update(model=ALIAS, stream=True, return_token_ids=True,
                   stream_options={"include_usage": True})
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    events = []
    body = json.dumps(payload).encode()
    started = perf_counter()
    try:
        connection.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
            raise ValueError(f"unexpected HTTP result {response.status}")
        # v0.22 emits one data line per event. Timestamp after the terminating blank line.
        data = []
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))
            elif not line and data:
                ms = round(1000*(perf_counter()-started), 4)
                value = "\n".join(data)
                data.clear()
                events.append((ms, value if value == "[DONE]" else json.loads(value)))
                if value == "[DONE]":
                    break
        return stream_result(events, work["max_tokens"])
    except (ValueError, OSError, http.client.HTTPException) as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "events": events,
                "end_ms": round(1000*(perf_counter()-started), 4)}
    finally:
        connection.close()


def online(profile, work):
    port = profile["serving"]["port"]
    warmup = _request(port, work)
    if "error" in warmup:
        return {"warmup": warmup, "rows": [], "status": "failed"}
    with ThreadPoolExecutor(max_workers=work["concurrency"]) as pool:
        start = perf_counter()
        rows = list(pool.map(lambda _: _request(port, work), range(work["requests"])))
        elapsed_ms = 1000*(perf_counter()-start)
    same = all((r.get("prompt_ids"), r.get("output_ids")) ==
               (warmup["prompt_ids"], warmup["output_ids"]) for r in rows)
    return {"warmup": warmup, "rows": rows, "summary": summary(rows, elapsed_ms),
            "status": "consistent" if same else "failed_or_different"}


def offline(profile, work, backend):
    import torch
    from vllm import LLM, SamplingParams

    if torch.cuda.device_count() != 1:
        raise ValueError("expected one visible accelerator")
    device = torch.cuda.get_device_name(0)
    if ("A100" if backend == "cuda" else "C500") not in device.upper() or "MIG" in device.upper():
        raise ValueError(f"check physical device and partition: {device}")
    model, setup = profile["model"], profile["serving"]
    path = Path(model["path_in_container"])
    if not path.is_dir():
        raise ValueError("supply an existing local checkpoint directory")
    start = perf_counter()
    llm = LLM(model=str(path), dtype=model["dtype"], tensor_parallel_size=1, enforce_eager=True,
              max_model_len=setup["max_model_len"], max_num_seqs=setup["max_num_seqs"],
              gpu_memory_utilization=setup["gpu_memory_utilization"])
    init_ms = 1000*(perf_counter()-start)
    params = SamplingParams(temperature=work["temperature"], max_tokens=work["max_tokens"],
                            ignore_eos=True, seed=work["seed"])

    def batch(size):
        start = perf_counter()
        result = llm.generate([work["prompt"]]*size, params, use_tqdm=False)
        elapsed = 1000*(perf_counter()-start)
        return [checked_generation(
            {"id": r.request_id, "prompt_ids": list(r.prompt_token_ids or []),
             "output_ids": list(r.outputs[0].token_ids) if r.outputs else [],
             "reason": r.outputs[0].finish_reason if r.outputs else None, "batch_ms": elapsed},
            work["max_tokens"]) for r in result]
    warmup, = batch(1)
    if "error" in warmup:
        return {"device": device, "init_ms": init_ms, "warmup": warmup, "rows": [], "status": "failed"}
    rows = []
    start = perf_counter()
    for offset in range(0, work["requests"], work["concurrency"]):
        rows.extend(batch(min(work["requests"]-offset, work["concurrency"])))
    elapsed = 1000*(perf_counter()-start)
    same = len(rows) == work["requests"] and all(
        r["prompt_ids"] == warmup["prompt_ids"] and r["output_ids"] == warmup["output_ids"]
        and "error" not in r
        for r in rows)
    return {"device": device, "init_ms": init_ms, "warmup": warmup, "rows": rows,
            "summary": summary(rows, elapsed), "status": "consistent" if same else "failed_or_different"}


def collect(backend, path=None, mode="plan", tokens=8, requests=4, concurrency=1, fault="none"):
    if backend not in TEMPLATES or mode not in ("plan", "offline", "stream"):
        raise ValueError("unknown target or execution mode")
    if fault not in ("none", "cut") or (mode != "plan" and fault != "none"):
        raise ValueError("fault injection is for plan mode only")
    work = workload(tokens, requests, concurrency)
    path = path or ROOT / "configs/platforms" / TEMPLATES[backend]
    check = inspect_profile(path)
    profile = tomllib.loads(path.read_text(encoding="utf-8"))
    if check["backend"] != backend:
        raise ValueError("wrong backend profile")
    if not profile["serving"]["enforce_eager"]:
        raise ValueError("start with enforce_eager=true")
    if concurrency > profile["serving"]["max_num_seqs"]:
        raise ValueError("client concurrency exceeds this baseline's configured sequence limit")
    report = {"backend": backend, "mode": mode, "workload": work, "declared": profile,
              "configuration": check, "execution": {"status": "not_run"}}
    if mode == "plan":
        report["practice"] = synthetic(fault)
        return report
    if not check["configuration_complete"]:
        raise ValueError("fill the profile before running the target")
    report["environment"] = collect_environment()
    try:
        report["execution"] = online(profile, work) if mode == "stream" else offline(profile, work, backend)
    except Exception as exc:
        report["execution"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    return report
