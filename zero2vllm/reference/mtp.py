"""A five-token MTP toy with a shared readout and a restorable recurrent state."""

import random

from .speculation import verify_drafts


VOCAB_SIZE = 5


def target_step(state, token):
    return (2 * state + token) % VOCAB_SIZE


def draft_step(state, token):
    """Reuse this one imperfect transition at every draft depth."""
    return (2 * state + token + int(state == 4)) % VOCAB_SIZE


def predict(state):
    return (state + 1) % VOCAB_SIZE


def replay(tokens):
    """Recompute the target state from scratch over only the given tokens."""
    state = 0
    for token in tokens:
        if type(token) is not int or not 0 <= token < VOCAB_SIZE:
            raise ValueError("expected token IDs in [0, 4]")
        state = target_step(state, token)
    return state


def draft_chain(state, token, k):
    """Pair the pre-anchor state with the already emitted anchor, then roll forward."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if any(type(x) is not int or not 0 <= x < VOCAB_SIZE for x in (state, token)):
        raise ValueError("expected state and token in [0, 4]")
    steps = []
    for _ in range(k):
        next_state = draft_step(state, token)
        draft_id = predict(next_state)
        steps.append({"input_state": state, "input_id": token,
                      "draft_state": next_state, "draft_id": draft_id})
        state, token = next_state, draft_id
    return steps


def one_hot(token):
    return tuple(float(i == token) for i in range(VOCAB_SIZE))


def mtp_round(state, anchor, k):
    """Verify a full greedy block, leaving the correction or bonus unprocessed."""
    drafts = draft_chain(state, anchor, k)
    if anchor != predict(state):
        raise ValueError("anchor must be the target's greedy choice from state")
    draft_ids = [step["draft_id"] for step in drafts]
    target_inputs = [anchor, *draft_ids]
    snapshots = []
    for token in target_inputs:
        state = target_step(state, token)
        snapshots.append(state)
    choices = [predict(snapshot) for snapshot in snapshots]

    # One-hot p and q make the verifier deterministic, including its correction.
    trace = verify_drafts(
        draft_ids, [one_hot(token) for token in draft_ids],
        [one_hot(token) for token in choices], random.Random(1005),
    )
    accepted = trace["accepted_draft_tokens"]
    # Row 0 already consumed the anchor. Only accepted drafts may advance it.
    return {
        "draft_steps": drafts,
        "target_inputs": target_inputs,
        "target_states": snapshots,
        "target_choices": choices,
        "kept_inputs": target_inputs[:accepted + 1],
        "next_state": snapshots[accepted],
        "next_anchor": trace["new_token_ids"][-1],
        "verification": trace,
    }
