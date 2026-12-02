"""CPU reference for exact speculative sampling on a shared vocabulary."""

import math
import random

from .sampling import draw


def _distribution(values, name, width=None):
    row = tuple(values)
    if not row or (width is not None and len(row) != width):
        raise ValueError(f"{name} must be nonempty and match the vocabulary width")
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in row):
        raise ValueError(f"{name} must contain finite probabilities in [0, 1]")
    total = math.fsum(row)
    if not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{name} must sum to one")
    return tuple(value / total for value in row)


def _residual(target, draft):
    excess = tuple(max(p - q, 0.0) for p, q in zip(target, draft, strict=True))
    mass = math.fsum(excess)
    return mass, tuple(value / mass for value in excess) if mass else None


def one_token_law(target, draft):
    """Compute accepted mass and correction mass without using a random draw."""
    target = _distribution(target, "target")
    draft = _distribution(draft, "draft", len(target))
    accepted = [min(p, q) for p, q in zip(target, draft, strict=True)]
    rejected, residual = _residual(target, draft)
    corrected = [rejected * value for value in residual] if residual is not None else [0.0] * len(target)
    return {
        "accepted_mass": accepted,
        "reject_probability": rejected,
        "residual_probabilities": list(residual) if residual is not None else None,
        "output_probabilities": [a + c for a, c in zip(accepted, corrected, strict=True)],
    }


def _finish_reason(output, max_tokens, eos_token_id):
    if output and output[-1] == eos_token_id:
        return "eos"
    if max_tokens is not None and len(output) >= max_tokens:
        return "length"
    return None


def verify_drafts(draft_ids, draft_probs, target_probs, rng, *, max_tokens=None, eos_token_id=None):
    """Verify one block given k draft rows and k+1 target rows.

    Row i is conditioned on the old prefix followed by draft_ids[:i].
    The caller has sampled draft_ids[i] from draft_probs[i].
    """
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 0):
        raise ValueError("max_tokens must be a nonnegative integer or None")
    draft_ids = tuple(draft_ids)
    target_probs = tuple(target_probs)
    draft_probs = tuple(draft_probs)
    width = len(target_probs[0]) if target_probs else 0
    if len(draft_probs) != len(draft_ids) or len(target_probs) != len(draft_ids) + 1:
        raise ValueError("Expected k draft rows and k+1 target rows")
    if eos_token_id is not None and (type(eos_token_id) is not int or not 0 <= eos_token_id < width):
        raise ValueError("EOS must be a vocabulary ID")
    target_rows = tuple(_distribution(row, "target", width) for row in target_probs)
    draft_rows = tuple(_distribution(row, "draft", width) for row in draft_probs)
    for token, row in zip(draft_ids, draft_rows, strict=True):
        if type(token) is not int or not 0 <= token < width or row[token] == 0:
            raise ValueError("A draft token must be in the support of its draft row")

    output, steps = [], []
    accepted = 0
    rejected_position, fallback_token_id, bonus_token_id = None, None, None
    for position, (token, q, p) in enumerate(zip(draft_ids, draft_rows, target_rows[:-1], strict=True)):
        if _finish_reason(output, max_tokens, eos_token_id):
            break
        alpha = min(1.0, p[token] / q[token])
        u = rng.random()
        accept = u < alpha
        steps.append({"position": position, "draft_id": token, "p": p[token], "q": q[token],
                      "accept_probability": alpha, "u": u, "accepted": accept})
        if accept:
            output.append(token)
            accepted += 1
            continue
        rejected_position = position
        _, residual = _residual(p, q)
        if residual is None:
            raise ValueError("A rejected proposal requires positive residual mass")
        fallback_token_id = draw(residual, rng)
        steps[-1]["residual_probabilities"] = list(residual)
        steps[-1]["fallback_id"] = fallback_token_id
        output.append(fallback_token_id)
        break

    if accepted == len(draft_ids) and not _finish_reason(output, max_tokens, eos_token_id):
        token = draw(target_rows[-1], rng)
        output.append(token)
        if draft_ids:
            bonus_token_id = token
    return {
        "draft_token_ids": list(draft_ids),
        "new_token_ids": output,
        "accepted_draft_tokens": accepted,
        "unchecked_draft_tokens": len(draft_ids) - len(steps),
        "rejected_position": rejected_position,
        "fallback_token_id": fallback_token_id,
        "bonus_token_id": bonus_token_id,
        "finish_reason": _finish_reason(output, max_tokens, eos_token_id),
        "steps": steps,
    }


def generate(target, draft=None, *, prefix=(), max_new_tokens=8, draft_length=2, seed=7,
             eos_token_id=None, greedy=False):
    """Generate using probability callbacks on tuples of token IDs.

    With draft=None, draw one token per target round. The CPU reference
    materializes target rows individually to show the causal alignment.
    """
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if type(draft_length) is not int or draft_length < 1:
        raise ValueError("draft_length must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if eos_token_id is not None and (type(eos_token_id) is not int or eos_token_id < 0):
        raise ValueError("EOS must be a nonnegative token ID")
    prefix = tuple(prefix)
    if any(type(token) is not int or token < 0 for token in prefix):
        raise ValueError("Prefix must contain nonnegative token IDs")
    rng = random.Random(seed)
    output, rounds = [], []
    width = None

    def model_row(model, context):
        nonlocal width
        probabilities = _distribution(model(context), "model output", width)
        width = len(probabilities)
        if not greedy:
            return probabilities
        token = max(range(width), key=probabilities.__getitem__)
        return tuple(float(i == token) for i in range(width))

    while not _finish_reason(output, max_new_tokens, eos_token_id):
        remaining = max_new_tokens - len(output)
        contexts = [prefix + tuple(output)]
        proposals, q_rows = [], []
        if draft is not None:
            for _ in range(min(draft_length, remaining)):
                q = model_row(draft, contexts[-1])
                token = draw(q, rng)
                proposals.append(token)
                q_rows.append(q)
                contexts.append(contexts[-1] + (token,))
                if token == eos_token_id:
                    break
        p_rows = [model_row(target, context) for context in contexts]
        result = verify_drafts(proposals, q_rows, p_rows, rng,
                               max_tokens=remaining, eos_token_id=eos_token_id)
        rounds.append(result)
        output.extend(result["new_token_ids"])
    return {
        "mode": "greedy" if greedy else "sample",
        "new_token_ids": output,
        "finish_reason": _finish_reason(output, max_new_tokens, eos_token_id),
        "rounds": rounds,
    }
