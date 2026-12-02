"""Count draft verification work and model decode cost and residency."""

import math

from zero2vllm.quantization.kv_cache import kv_storage_plan


def summarize_generation(generation):
    """Summarize a trace returned by speculation.generate.

    The reference scores all proposed prefixes and one extra target row per
    round, even when verification stops at the first rejection.
    """
    rounds = generation["rounds"]
    position_counts = []
    round_counts = []
    for result in rounds:
        proposed = len(result["draft_token_ids"])
        reached = len(result["steps"])
        accepted = result["accepted_draft_tokens"]
        rejected_position = result["rejected_position"]
        while len(position_counts) < proposed:
            position_counts.append({
                "position": len(position_counts) + 1, "proposed": 0, "reached": 0, "accepted": 0,
            })
        for index, counts in enumerate(position_counts[:proposed]):
            counts["proposed"] += 1
            counts["reached"] += int(index < reached)
            counts["accepted"] += int(index < accepted)
        round_counts.append({
            "proposed": proposed,
            "reached": reached,
            "accepted": accepted,
            "committed": len(result["new_token_ids"]),
            "target_rows": proposed + 1,
            "rejected_position": rejected_position + 1 if rejected_position is not None else None,
            "fallback": result["fallback_token_id"] is not None,
            "bonus": result["bonus_token_id"] is not None,
        })

    proposed = sum(counts["proposed"] for counts in round_counts)
    reached = sum(counts["reached"] for counts in round_counts)
    accepted = sum(counts["accepted"] for counts in round_counts)
    committed = len(generation["new_token_ids"])
    target_rounds = len(rounds)
    for counts in position_counts:
        counts["accepted_per_proposed"] = counts["accepted"] / counts["proposed"]
        counts["accepted_per_reached"] = (counts["accepted"] / counts["reached"]
                                          if counts["reached"] else None)
    return {
        "target_rounds": target_rounds,
        "target_rows": sum(counts["target_rows"] for counts in round_counts),
        "proposed": proposed,
        "reached": reached,
        "accepted": accepted,
        "rejected": reached - accepted,
        "unchecked": proposed - reached,
        "committed": committed,
        "fallbacks": sum(counts["fallback"] for counts in round_counts),
        "bonuses": sum(counts["bonus"] for counts in round_counts),
        "first_position_rejections": sum(counts["rejected_position"] == 1 for counts in round_counts),
        "accepted_per_proposed": accepted / proposed if proposed else None,
        "accepted_per_reached": accepted / reached if reached else None,
        "committed_per_round": committed / target_rounds if target_rounds else None,
        "positions": position_counts,
        "rounds": round_counts,
    }


def estimate_decode_cost(counts, *, round_ms, draft_token_ms, target_row_ms):
    """Model decode time with a fixed target-call cost and two marginal costs."""
    for name, coefficient in (("round_ms", round_ms), ("draft_token_ms", draft_token_ms),
                              ("target_row_ms", target_row_ms)):
        if type(coefficient) not in (int, float) or coefficient < 0 or not math.isfinite(coefficient):
            raise ValueError(f"{name} must be finite and nonnegative")
    target_calls = counts["target_rounds"] * round_ms
    draft = counts["proposed"] * draft_token_ms
    target_rows = counts["target_rows"] * target_row_ms
    total = target_calls + draft + target_rows
    if not math.isfinite(total):
        raise ValueError("Modeled cost must be finite")
    return {
        "target_calls_ms": target_calls,
        "draft_proposals_ms": draft,
        "target_rows_ms": target_rows,
        "total_ms": total,
        "ms_per_committed_token": total / counts["committed"] if counts["committed"] else None,
    }


def model_residency(*, parameters, weight_element_bytes, layers, kv_heads, head_dim,
                    kv_element_bytes, committed_tokens, lookahead_tokens, block_size, sequences):
    """Model resident weights and page-rounded K/V for one unsharded model.

    Each sequence owns its pages. Weight bytes are static and counted once.
    The lookahead is an input reservation, independent of observed acceptance.
    """
    for name, value in (("parameters", parameters), ("weight_element_bytes", weight_element_bytes),
                        ("layers", layers), ("sequences", sequences)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("committed_tokens", committed_tokens), ("lookahead_tokens", lookahead_tokens)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    kv = kv_storage_plan(committed_tokens + lookahead_tokens, block_size, kv_heads, head_dim,
                         key_dtype="float", value_dtype="float", baseline_element_bytes=kv_element_bytes)
    weights = parameters * weight_element_bytes
    kv_bytes_per_token = layers * kv["bytes_per_token"]
    allocated_kv = sequences * layers * kv["allocated_bytes"]
    return {
        "parameters": parameters,
        "weight_element_bytes": weight_element_bytes,
        "layers": layers,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "kv_element_bytes": kv_element_bytes,
        "sequences": sequences,
        "committed_tokens_per_sequence": committed_tokens,
        "lookahead_tokens_per_sequence": lookahead_tokens,
        "block_size": block_size,
        "pages_per_sequence": kv["pages"],
        "allocated_tokens_per_sequence": kv["allocated_tokens"],
        "rounding_slack_tokens_per_sequence": kv["tail_tokens"],
        "kv_bytes_per_token": kv_bytes_per_token,
        "committed_kv_bytes": sequences * committed_tokens * kv_bytes_per_token,
        "allocated_kv_bytes": allocated_kv,
        "weight_bytes": weights,
        "total_bytes": weights + allocated_kv,
    }
