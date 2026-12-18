"""Run with torchrun and 2 or 4 CPU workers. No model, weights or GPU needed."""

from datetime import timedelta
import faulthandler
import os

import torch
import torch.distributed as dist


TIMEOUT = timedelta(seconds=60)
# The four-worker fixture keeps global ranks 0, 1, 4, 5 from the lesson.
# The two-worker fixture keeps only the last pair.
PARTIALS = [
    [3, 6, 9, 12],
    [20, 40, 60, 80],
    [1, 2, 3, 4],
    [10, 20, 30, 40],
]


def create_groups(groups, rank):
    """Every worker creates every group in order and keeps its own handle."""
    mine = None
    for members in groups:
        group = dist.new_group(ranks=members, backend="gloo", timeout=TIMEOUT)
        if rank in members:
            mine = group
    if mine is None:
        raise ValueError(f"rank {rank} is missing from {groups}")
    return mine


def check_groups():
    rank = dist.get_rank()
    world = dist.get_world_size()
    rows = PARTIALS[-world:]
    tp = create_groups([[i, i + 1] for i in range(0, world, 2)], rank)
    dp = create_groups([list(range(i, world, 2)) for i in range(2)], rank)

    x = torch.tensor(rows[rank], dtype=torch.int64)
    gathered = [torch.empty_like(x) for _ in range(dist.get_world_size(tp))]
    dist.all_gather(gathered, x, group=tp)

    correct = x.clone()
    dist.all_reduce(correct, op=dist.ReduceOp.SUM, group=tp)

    # All DP peers participate. The call is legal but the sum mixes requests.
    wrong = x.clone()
    dist.all_reduce(wrong, op=dist.ReduceOp.SUM, group=dp)

    # Compare against hand-computed results after all collectives have returned.
    replica, shard = divmod(rank, 2)
    expected_tp = [23, 46, 69, 92] if world == 4 and replica == 0 else [11, 22, 33, 44]
    mixed = [[4, 8, 12, 16], [30, 60, 90, 120]]
    expected_dp = mixed[shard] if world == 4 else rows[rank]
    checks = {
        "tp_rank": (dist.get_rank(tp), shard),
        "dp_rank": (dist.get_rank(dp), replica),
        "all_gather": ([v.tolist() for v in gathered], rows[2 * replica:2 * replica + 2]),
        "tp_sum": (correct.tolist(), expected_tp),
        "dp_sum": (wrong.tolist(), expected_dp),
    }
    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise RuntimeError(f"rank {rank} {name}: got {actual}, expected {expected}")

    result = (
        f"rank={rank} tp_rank={dist.get_rank(tp)} dp_rank={dist.get_rank(dp)} "
        f"tp_sum={correct.tolist()} dp_sum={wrong.tolist()}"
    )
    # Keep all workers alive while each family of overlapping groups closes.
    dist.barrier()
    dist.destroy_process_group(dp)
    del dp
    dist.barrier()
    dist.destroy_process_group(tp)
    del tp
    dist.barrier()
    return result


def main():
    if os.environ.get("WORLD_SIZE") not in {"2", "4"}:
        raise SystemExit("Use torchrun --standalone --nproc-per-node=2 or 4.")
    if not dist.is_available() or not dist.is_gloo_available():
        raise SystemExit("This PyTorch build needs torch.distributed with Gloo support.")
    # A backend shutdown can outlive the per-collective timeout. Show its stack.
    faulthandler.dump_traceback_later(90)
    dist.init_process_group("gloo", timeout=TIMEOUT)
    try:
        result = check_groups()
    finally:
        dist.destroy_process_group()
        faulthandler.cancel_dump_traceback_later()
    print(f"{result} PASS", flush=True)


if __name__ == "__main__":
    main()
