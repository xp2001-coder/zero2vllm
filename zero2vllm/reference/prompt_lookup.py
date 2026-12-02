"""CPU prompt lookup and verification on known token IDs."""

from collections import Counter
import random

from .speculation import verify_drafts


def _bounds(min_match, max_match, max_proposals):
    if any(type(value) is not int for value in (min_match, max_match, max_proposals)):
        raise ValueError("Match lengths and proposal limit must be integers")
    if not 1 <= min_match <= max_match or max_proposals < 0:
        raise ValueError("Require 1 <= min_match <= max_match and max_proposals >= 0")


def _longest_match(history, min_match, max_match):
    """Return the longest suffix with prior occurrences and a known next ID."""
    limit = len(history)
    for length in range(min(max_match, limit - 1), min_match - 1, -1):
        query_start = limit - length
        suffix = history[query_start:]
        starts = [
            start for start in range(query_start)
            if history[start:start + length] == suffix
        ]
        if starts:
            return length, starts
    return 0, []


def ngram_lookup(history, *, min_match=2, max_match=3, max_proposals=3):
    """Copy the known continuation of the rightmost longest prior match.

    A prior window may overlap the current suffix. All copied tokens come
    from existing history, and the trailing suffix itself is excluded.
    """
    _bounds(min_match, max_match, max_proposals)
    history = tuple(history)
    length, starts = _longest_match(history, min_match, max_match)
    start = starts[-1] if starts else None
    if start is None:
        tokens = []
    else:
        first = start + length
        tokens = list(history[first:first + max_proposals])
    return {"match_length": length, "match_starts": starts,
            "selected_start": start, "draft_token_ids": tokens}


def suffix_lookup(history, *, min_match=2, max_match=3, max_proposals=3,
                  min_support=2, min_confidence=2 / 3):
    """Follow a count-based continuation using only this request's history.

    At each depth, counts only use occurrences still on the chosen path.
    Occurrences that end at the history boundary stay in the denominator.
    This CPU teaching heuristic uses fixed support and confidence gates.
    """
    _bounds(min_match, max_match, max_proposals)
    if type(min_support) is not int or min_support < 1:
        raise ValueError("min_support must be a positive integer")
    if type(min_confidence) not in (int, float) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be a number in [0, 1]")
    history = tuple(history)
    length, starts = _longest_match(history, min_match, max_match)
    active = starts
    tokens, decisions = [], []
    stop = "no_match" if not starts else "proposal_cap"
    for depth in range(max_proposals if starts else 0):
        offset = length + depth
        successors = {start: history[start + offset]
                      for start in active if start + offset < len(history)}
        counts = Counter(successors.values())
        if not counts:
            stop = "no_continuation"
            break
        token = min(counts, key=lambda key: (-counts[key], key))
        count = counts[token]
        confidence = count / len(active)
        passed = count >= min_support and confidence >= min_confidence
        decisions.append({
            "depth": depth + 1, "active_occurrences": len(active),
            "counts": dict(sorted(counts.items())), "best_token_id": token,
            "support": count, "confidence": confidence, "proposed": passed,
        })
        if not passed:
            stop = "insufficient_support_or_confidence"
            break
        tokens.append(token)
        active = [start for start, successor in successors.items() if successor == token]
    return {"match_length": length, "match_starts": starts, "draft_token_ids": tokens,
            "decisions": decisions, "stop_reason": stop}


def replay_lookup(target, prompt, *, vocabulary_size, max_new_tokens, proposer=None,
                  max_proposals=3, eos_token_id=None, seed=2026):
    """Verify proposals against fixed greedy decisions with lesson 10.1's sampler.

    target accepts a tuple of token IDs and returns the greedy next token ID.
    Rows are built sequentially on CPU. Counts describe logical decoding,
    including target score rows for the proposed suffix before verification.
    """
    if type(vocabulary_size) is not int or vocabulary_size < 1:
        raise ValueError("vocabulary_size must be a positive integer")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if type(max_proposals) is not int or max_proposals < 0:
        raise ValueError("max_proposals must be a nonnegative integer")

    def check_id(token):
        if type(token) is not int or not 0 <= token < vocabulary_size:
            raise ValueError("Token ID is outside the shared vocabulary")
        return token

    def one_hot(token):
        token = check_id(token)
        return tuple(float(i == token) for i in range(vocabulary_size))

    prompt = tuple(check_id(token) for token in prompt)
    if eos_token_id is not None:
        check_id(eos_token_id)
    rng = random.Random(seed)
    output, rounds = [], []

    while len(output) < max_new_tokens and (not output or output[-1] != eos_token_id):
        prefix = prompt + tuple(output)
        remaining = max_new_tokens - len(output)
        cap = min(max_proposals, remaining) if proposer is not None else 0
        lookup = proposer(prefix, max_proposals=cap) if cap else None
        proposed = lookup["draft_token_ids"] if lookup is not None else []
        if len(proposed) > cap:
            raise ValueError("Proposer returned more tokens than requested")
        ids = tuple(check_id(token) for token in proposed)
        if eos_token_id in ids:
            ids = ids[:ids.index(eos_token_id) + 1]
        p_rows = [one_hot(target(prefix + ids[:offset])) for offset in range(len(ids) + 1)]
        result = verify_drafts(ids, [one_hot(token) for token in ids], p_rows, rng,
                               max_tokens=remaining, eos_token_id=eos_token_id)
        output.extend(result["new_token_ids"])
        rounds.append({"draft_slots_requested": cap, "lookup": lookup,
                       "target_score_rows": len(p_rows), **result})

    attempts = sum(row["draft_slots_requested"] > 0 for row in rounds)
    hits = sum(bool(row["draft_token_ids"]) for row in rounds)
    drafts = sum(len(row["draft_token_ids"]) for row in rounds)
    accepted = sum(row["accepted_draft_tokens"] for row in rounds)
    return {
        "new_token_ids": output,
        "finish_reason": rounds[-1]["finish_reason"] if rounds else "length",
        "metrics": {
            "rounds": len(rounds),
            "lookup_attempts": attempts,
            "rounds_with_proposal": hits,
            "hit_rate": hits / attempts if attempts else None,
            "draft_slots_requested": sum(row["draft_slots_requested"] for row in rounds),
            "draft_tokens": drafts,
            "verified_draft_positions": sum(len(row["steps"]) for row in rounds),
            "accepted_draft_tokens": accepted,
            "draft_acceptance_rate": accepted / drafts if drafts else None,
            "fallback_tokens": sum(row["fallback_token_id"] is not None for row in rounds),
            "bonus_tokens": sum(row["bonus_token_id"] is not None for row in rounds),
            "committed_tokens": len(output),
            "committed_tokens_per_round": len(output) / len(rounds) if rounds else None,
            "target_score_rows": sum(row["target_score_rows"] for row in rounds),
        },
        "rounds": rounds,
    }
