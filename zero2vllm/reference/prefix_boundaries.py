"""Serial, full-attention prefix replay with exact keys and a bounded archive."""
from collections import OrderedDict


class Archive:
    """Keep immutable blocks of past token values, no live allocations."""

    def __init__(self, block, capacity):
        if block < 1 or capacity < 1:
            raise ValueError("block and capacity must be positive")
        self.block = block
        self.capacity = capacity
        self.values = OrderedDict()

    def request(self, tokens, salt="A"):
        if not tokens:
            raise ValueError("empty prompt")
        b = self.block
        keys = [(salt, tuple(tokens[:end])) for end in range(b, len(tokens)+1, b)]
        matched = 0
        for key in keys:
            if key not in self.values:
                break
            matched += b
        skipped = min(matched, ((len(tokens) - 1) // b) * b)
        # Equal attention scores, V_i = token_i. Only the last row is needed.
        history = []
        for key in keys[:skipped // b]:
            history.extend(self.values[key])
        suffix = tokens[skipped:]
        result = (sum(history) + sum(suffix)) / len(tokens)
        removed = []
        # Process completed blocks backwards so the prefix survives pressure.
        for j in reversed(range(len(keys))):
            key = keys[j]
            self.values[key] = tuple(tokens[j*b:(j+1)*b])
            self.values.move_to_end(key)
            if len(self.values) > self.capacity:
                old, _ = self.values.popitem(last=False)
                removed.append(len(old[1]))
        return dict(length=len(tokens), matched=matched, skipped=skipped,
                    computed=len(suffix), pairs_saved=skipped * (skipped+1) // 2,
                    output=result, cold_output=sum(tokens) / len(tokens),
                    evicted_prefix_lengths=removed)


def run_lab(block=4, capacity=4):
    if not 1 <= block <= 64:
        raise ValueError("block must be in 1..64")
    seed = list(range(1, 2 * block + 3))
    rows = {}
    for name, common in (("before", block-1), ("aligned", block), ("after", block+1),
                         ("tail", 2*block+1), ("unrelated", 0)):
        store = Archive(block, capacity)
        store.request(seed)
        query = seed[:common] + [0] * (len(seed)-common)
        rows[name] = dict(common=common, **store.request(query))
    for name, length, salt in (("same_full", 2*block, "A"), ("same_plus_one", 2*block+1, "A"),
                               ("isolated", 2*block+1, "B")):
        store = Archive(block, capacity)
        store.request(seed[:length])
        rows[name] = dict(common=length, **store.request(seed[:length], salt))
    store = Archive(block, capacity)
    pressure = [store.request(prompt) for prompt in (seed, [0]*len(seed), [99]*len(seed), seed)]
    return dict(block=block, capacity=capacity, cases=rows, pressure=pressure)
