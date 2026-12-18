"""A CPU model of visible cache positions, provisional writes and late callbacks.

A slot holds a token ID instead of a K/V pair. There is no GPU or vLLM dependency.
"""

from copy import deepcopy


PREFIX = (1, 2, 3, 4, 3, 1)
DRAFTS = (1, 1, 0)


def predict(ids):
    """Greedy next ID from the complete visible prefix."""
    return (sum(ids) + len(ids)) % 10


def _check_ids(ids):
    if any(type(x) is not int or not 0 <= x < 10 for x in ids):
        raise ValueError("expected token IDs from 0 to 9")


class TargetCache:
    """One reusable workspace. Bind a new owner only after old writes have finished."""

    def __init__(self, block_size=4):
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block size must be a positive integer")
        self.block_size = block_size
        self.slots = []
        self.valid = 0
        self.rows = [None] * 4
        self.generation = 0
        self.active = False

    def reserve(self, length):
        if type(length) is not int or length < 0:
            raise ValueError("invalid reservation")
        blocks = (length + self.block_size - 1) // self.block_size
        if length > len(self.slots):
            self.slots.extend([None] * (blocks * self.block_size - len(self.slots)))

    def bind(self, prefix):
        if self.active:
            raise RuntimeError("release the old owner first")
        _check_ids(prefix)
        self.generation += 1
        self.active = True
        self.reserve(len(prefix))
        self.valid = len(prefix)
        self.slots[:self.valid] = prefix
        return self.generation

    def release(self):
        self.active = False
        self.valid = 0

    def score(self, inputs):
        """Only the real rows overwrite the shared four-row output buffer."""
        if not self.active:
            raise RuntimeError("no active owner")
        if not 1 <= len(inputs) <= len(self.rows):
            raise ValueError("expected 1 to 4 real input rows")
        _check_ids(inputs)
        self.reserve(self.valid + len(inputs))
        for row, token in enumerate(inputs):
            self.slots[self.valid] = token
            self.valid += 1
            self.rows[row] = predict(self.slots[:self.valid])
        return self.rows[:len(inputs)]

    def rewind(self, generation, keep):
        """A stale host callback cannot move another owner's visible boundary."""
        if not self.active or generation != self.generation:
            return False
        if type(keep) is not int or not 0 <= keep <= self.valid:
            raise ValueError("cannot extend the cache by rolling back")
        self.valid = keep
        return True


def run_round(drafts=DRAFTS, *, verified=None, block_size=4, stop_id=None):
    """Verify the admitted prefix, then compare three ways to resume the same request."""
    drafts = list(drafts)
    _check_ids(drafts)
    if stop_id is not None:
        _check_ids([stop_id])
    v = len(drafts) if verified is None else verified
    if type(v) is not int or not 0 <= v <= len(drafts) <= 3:
        raise ValueError("expected 0 <= verified <= scheduled <= 3")

    cache = TargetCache(block_size)
    generation = cache.bind(PREFIX)
    anchor = predict(PREFIX)
    # This simulator reserves the scheduled positions before trimming verification.
    reserved = cache.valid + 1 + len(drafts)
    cache.reserve(reserved)
    choices = cache.score([anchor, *drafts[:v]])
    accepted = next((j for j in range(v) if drafts[j] != choices[j]), v)
    output = drafts[:accepted] + [choices[accepted]]
    before = cache.valid
    written = cache.slots[:]
    stopped = stop_id in output
    if stopped:
        output = output[:output.index(stop_id) + 1]
        cache.release()
        resume = None
    else:
        # Negative control: the wrong path starts after every provisional write.
        wrong = deepcopy(cache)
        cache.rewind(generation, len(PREFIX) + 1 + accepted)
        cleared = deepcopy(cache)
        cleared.slots[cache.valid:] = [None] * (len(cache.slots) - cache.valid)
        pending = output[-1]
        correct = deepcopy(cache)
        resume = {
            "pending": pending,
            "write_at": cache.valid,
            "next_id": correct.score([pending])[0],
            "slots_after_write": correct.slots,
            "cleared_next_id": cleared.score([pending])[0],
            "reference_next_id": predict([*PREFIX, anchor, *output]),
            "wrong_write_at": before,
            "no_rewind_next_id": wrong.score([pending])[0],
        }
    return {
        "drafts": drafts, "verified": v,
        "reserved_length": reserved, "capacity": len(written),
        "target_choices": choices, "written_length": before, "slots_after_score": written,
        "accepted_before_stop": accepted, "output_ids": output,
        "context_length": len(PREFIX) + 1 + len(output),
        "valid_length": cache.valid, "stopped": stopped, "resume": resume,
    }


def cancel_and_reuse(block_size=4):
    """Writes have completed, but the old host-side rollback arrives after reassignment."""
    cache = TargetCache(block_size)
    old = cache.bind(PREFIX)
    old_rows = cache.score([predict(PREFIX), *DRAFTS])
    cache.release()  # Cancel before publishing anything.
    prefix = [0] * 7
    current = cache.bind(prefix)
    anchor = predict(prefix)
    choices = cache.score([anchor, 5])
    assert choices[0] == 5
    stale_applied = cache.rewind(old, 8)
    rows = cache.rows[:]
    valid = cache.valid
    wrong = deepcopy(cache)
    wrong.rewind(current, 8)  # Negative control: deliberately bypass the owner check.
    return {
        "old_rows": old_rows, "new_rows": choices, "buffer_after_reuse": rows,
        "late_rollback_applied": stale_applied, "valid_after_callback": valid,
        "next_id": cache.score([choices[1]])[0],
        "reference_next_id": predict([*prefix, anchor, *choices]),
        "unguarded_next_id": wrong.score([choices[1]])[0],
    }
