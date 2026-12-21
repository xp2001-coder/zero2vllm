"""Exact integer recurrence with a two-tap convolution and a draft rollback."""
from typing import NamedTuple


class State(NamedTuple):
    last: int = 0
    memory: int = 0


def step(state, x):
    conv = state.last + x
    return State(x, 2 * state.memory + conv)


def advance(inputs, initial=State()):
    state = initial
    for value in inputs:
        state = step(state, value)
    return state


def checkpoints(inputs, stride):
    if stride < 1:
        raise ValueError("stride must be positive")
    state = State()
    saved = {0: state}
    for length, x in enumerate(inputs, start=1):
        state = step(state, x)
        if length % stride == 0:
            saved[length] = state
    return saved


def restore(inputs, saved, target):
    if not 0 <= target <= len(inputs) or 0 not in saved:
        raise ValueError("invalid target or missing initial state")
    start = max(length for length in saved if length <= target)
    return start, advance(inputs[start:target], saved[start])


def run_lab(stride=4, accepted=2):
    prefix, draft, next_x = [1, 2, 3, 4], [5, 6, 7], 9
    if not 0 <= accepted <= len(draft):
        raise ValueError("accepted must be in 0..3")
    inputs = prefix + draft
    target = len(prefix) + accepted
    saved = checkpoints(inputs, stride)
    start, recovered = restore(inputs, saved, target)
    reference = advance(inputs[:target])
    stale = advance(inputs)
    # Two failure injections: retain the full draft, or restore only SSM memory.
    partial = advance(inputs[start:target], State(0, saved[start].memory))
    variants = dict(cold=reference, restored=recovered, stale=stale, missing_conv=partial)
    rows = {k: dict(last=s.last, memory=s.memory, next_memory=step(s, next_x).memory)
            for k, s in variants.items()}
    return dict(inputs=inputs, target=target, next_x=next_x, stride=stride,
                snapshots=[dict(length=k, last=s.last, memory=s.memory)
                           for k, s in saved.items()],
                restore_from=start, replay=inputs[start:target], variants=rows,
                trajectory=[advance(inputs[:i]).memory for i in range(len(inputs)+1)])
