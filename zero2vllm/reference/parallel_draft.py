"""Greedy block proposals from fixed position logits, with optional bigram bias."""

import math
import random

from .speculation import verify_drafts


def _check_token(token, width):
    if type(token) is not int or not 0 <= token < width:
        raise ValueError("expected a token ID in the shared vocabulary")


def _check_row(row, width):
    if len(row) != width or any(type(x) not in (int, float) or not math.isfinite(x) for x in row):
        raise ValueError("each logit row must have one finite score per token")


def propose_block(base_logits, anchor, transition=None):
    """Take the leftmost argmax in each row. Only the bias uses earlier choices."""
    if not base_logits or not base_logits[0]:
        raise ValueError("expected a nonempty block of logits")
    width = len(base_logits[0])
    _check_token(anchor, width)
    if transition is not None:
        if len(transition) != width:
            raise ValueError("expected one bias row per previous token")
        for row in transition:
            _check_row(row, width)

    effective, drafts = [], []
    previous = anchor
    for row in base_logits:
        _check_row(row, width)
        if transition is None:
            scores = list(row)
        else:
            bias = transition[previous]
            scores = [x + b for x, b in zip(row, bias, strict=True)]
            _check_row(scores, width)
        token = max(range(width), key=scores.__getitem__)
        effective.append(scores)
        drafts.append(token)
        previous = token
    return {"effective_logits": effective, "draft_ids": drafts}


def greedy_round(target, prefix, base_logits, transition=None, *, max_tokens=None):
    """Score every proposed prefix, then verify the longest valid prefix.

    target takes a tuple of token IDs and returns its greedy next ID.
    The last token of the supplied prefix is the already committed anchor.
    """
    prefix = tuple(prefix)
    if not prefix:
        raise ValueError("expected a prefix ending in the anchor")
    block = propose_block(base_logits, prefix[-1], transition)
    width = len(base_logits[0])
    for token in prefix:
        _check_token(token, width)
    drafts = block["draft_ids"]
    choices = []
    for i in range(len(drafts) + 1):
        token = target(prefix + tuple(drafts[:i]))
        _check_token(token, width)
        choices.append(token)

    def one_hot(token):
        return tuple(float(i == token) for i in range(width))

    # Both policies are greedy. One-hot distributions make acceptance exactly 0 or 1.
    verified = verify_drafts(
        drafts, [one_hot(x) for x in drafts], [one_hot(x) for x in choices],
        random.Random(1006), max_tokens=max_tokens,
    )
    return {**block, "target_choices": choices, "verification": verified}
