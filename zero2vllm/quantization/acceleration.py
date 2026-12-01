"""Small quantitative models for comparing offline inference plans."""

import math

from zero2vllm.reference.disaggregation import number, positive_int


def phase_cost(kernel_ms, other_ms, kernel_speedup, *, overhead_ms=0):
    """Apply Amdahl's law to one phase, with explicit candidate-only overhead."""
    number(kernel_ms, "kernel_ms")
    number(other_ms, "other_ms")
    number(overhead_ms, "overhead_ms")
    if number(kernel_speedup, "kernel_speedup") == 0:
        raise ValueError("kernel_speedup must be positive")
    baseline = kernel_ms + other_ms
    candidate = kernel_ms / kernel_speedup + other_ms + overhead_ms
    if not baseline or not candidate:
        raise ValueError("baseline and candidate phase costs must be positive")
    return {
        "baseline_kernel_ms": kernel_ms,
        "shared_other_ms": other_ms,
        "kernel_speedup": kernel_speedup,
        "candidate_overhead_ms": overhead_ms,
        "eligible_fraction": kernel_ms / baseline,
        "baseline_ms": baseline,
        "candidate_ms": candidate,
        "phase_speedup": baseline / candidate,
        "latency_reduction_fraction": (baseline - candidate) / baseline,
    }


def startup_break_even(extra_startup_ms, baseline_request_ms, candidate_request_ms):
    """Compare one startup followed by identical serial requests."""
    number(extra_startup_ms, "extra_startup_ms")
    number(baseline_request_ms, "baseline_request_ms")
    number(candidate_request_ms, "candidate_request_ms")
    saving = baseline_request_ms - candidate_request_ms
    nonworse = faster = None
    if saving > 0:
        crossing = extra_startup_ms / saving
        nonworse = max(1, math.ceil(crossing))
        faster = math.floor(crossing) + 1
    elif saving == 0 and extra_startup_ms == 0:
        nonworse = 1
    return {
        "extra_startup_ms": extra_startup_ms,
        "baseline_request_ms": baseline_request_ms,
        "candidate_request_ms": candidate_request_ms,
        "steady_saving_ms_per_request": saving,
        "min_requests_nonworse": nonworse,
        "min_requests_strictly_faster": faster,
    }


def weight_storage_plan(quantized_params, unquantized_params, *, group_size=128):
    """Model W4 codes plus FP16 scale and direct four-bit zero per full group.

    This is a logical payload tally. Each tensor is assumed group-aligned.
    Packing is byte-rounded per modeled stream; device layout padding is separate.
    """
    positive_int(quantized_params, "quantized_params")
    positive_int(group_size, "group_size")
    if type(unquantized_params) is not int or unquantized_params < 0:
        raise ValueError("unquantized_params must be a nonnegative integer")
    groups, tail = divmod(quantized_params, group_size)
    if tail:
        raise ValueError("the modeled quantized parameter count must fill whole groups")
    codes = (quantized_params + 1) // 2
    scales = groups * 2
    zeros = (groups + 1) // 2
    unquantized = unquantized_params * 2
    baseline = (quantized_params + unquantized_params) * 2
    candidate = codes + scales + zeros + unquantized
    return {
        "quantized_parameters": quantized_params,
        "unquantized_parameters": unquantized_params,
        "group_size": group_size,
        "group_count": groups,
        "code_bytes": codes,
        "scale_bytes": scales,
        "zero_point_bytes": zeros,
        "unquantized_bytes": unquantized,
        "baseline_weight_bytes": baseline,
        "candidate_weight_bytes": candidate,
        "weight_compression_ratio": baseline / candidate,
    }


def capacity_sweep(gpu_budget, prompt_tokens, decode_tokens, prefill_tok_s, decode_tok_s,
                   *, handoff_cap_rps=None):
    """Enumerate whole-card P/D splits using assumed per-card capacities."""
    if positive_int(gpu_budget, "gpu_budget") < 2:
        raise ValueError("separate P and D roles need two cards or more")
    positive_int(prompt_tokens, "prompt_tokens")
    positive_int(decode_tokens, "decode_tokens")
    prefill_rps = number(prefill_tok_s, "prefill_tok_s") / prompt_tokens
    decode_rps = number(decode_tok_s, "decode_tok_s") / decode_tokens
    if min(prefill_rps, decode_rps) <= 0:
        raise ValueError("both role capacities must be positive")
    if handoff_cap_rps is not None:
        number(handoff_cap_rps, "handoff_cap_rps")
    candidates = []
    for p_cards in range(1, gpu_budget):
        d_cards = gpu_budget - p_cards
        limits = {"prefill": p_cards * prefill_rps, "decode": d_cards * decode_rps}
        if handoff_cap_rps is not None:
            limits["handoff"] = handoff_cap_rps
        ceiling = min(limits.values())
        candidates.append({
            "prefill_cards": p_cards,
            "decode_cards": d_cards,
            "role_limits_rps": limits,
            "ceiling_rps": ceiling,
            "bottlenecks": [role for role, limit in limits.items() if math.isclose(limit, ceiling)],
        })
    best = max(candidates, key=lambda row: row["ceiling_rps"])
    return {
        "gpu_budget": gpu_budget,
        "prompt_tokens_per_request": prompt_tokens,
        "decode_work_tokens_per_request": decode_tokens,
        "prefill_input_tok_s_per_card": prefill_tok_s,
        "decode_work_tok_s_per_card": decode_tok_s,
        "prefill_rps_per_card": prefill_rps,
        "decode_rps_per_card": decode_rps,
        "handoff_cap_rps": handoff_cap_rps,
        "tie_break": "Smallest prefill card count among equal ceilings",
        "candidates": candidates,
        "best": best,
    }
