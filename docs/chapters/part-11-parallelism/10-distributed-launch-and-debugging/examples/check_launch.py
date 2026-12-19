"""Four CPU workers: check a TP signature before SUM, then verify PP peers."""

from datetime import timedelta
import os

import torch
import torch.distributed as dist


TIMEOUT = timedelta(seconds=60)


def guarded_sum(group, rank, seq):
    """Return None on disagreement. Every peer exchanges an equal-size descriptor."""
    # Round 1 deliberately gives rank 3 an incompatible element count.
    count = 2 if seq == 1 and rank == 3 else 1
    data = torch.full((count,), rank + 1, dtype=torch.int32)
    # This exercise fixes both SUM and int32. Only sequence and count vary.
    signature = torch.tensor([seq, data.numel()], dtype=torch.int64)
    seen = [torch.empty_like(signature) for _ in range(dist.get_world_size(group))]
    dist.all_gather(seen, signature, group=group)
    if any(not torch.equal(sig, seen[0]) for sig in seen):
        return None
    dist.all_reduce(data, op=dist.ReduceOp.SUM, group=group)
    return data.item()


def check_workers():
    rank = dist.get_rank()
    tp = None
    for members in ([0, 1], [2, 3]):
        handle = dist.new_group(ranks=members, backend="gloo", timeout=TIMEOUT)
        if rank in members:
            tp = handle
    if tp is None:
        raise RuntimeError(f"no TP group for rank {rank}")
    results = [guarded_sum(tp, rank, seq) for seq in range(3)]
    expected = [3, 3, 3] if rank < 2 else [7, None, 7]

    # Address the PP peers by global rank. No PP process group is needed here.
    dist.barrier()
    if rank < 2:
        marker = torch.tensor([100 + rank], dtype=torch.int32)
        dist.send(marker, dst=rank + 2)
    else:
        marker = torch.empty(1, dtype=torch.int32)
        dist.recv(marker, src=rank - 2)
    actual = marker.item()
    dist.barrier()
    dist.destroy_process_group(tp)
    dist.barrier()
    if results != expected or actual != 100 + rank % 2:
        raise RuntimeError(f"rank {rank}: TP={results}, PP marker={actual}")
    return f"rank={rank} sums={results} marker={actual} PASS"


def main():
    if os.environ.get("WORLD_SIZE") != "4":
        raise SystemExit("Launch with torchrun --standalone --nproc-per-node=4.")
    if not dist.is_available() or not dist.is_gloo_available():
        raise SystemExit("A PyTorch build with Gloo is required.")
    dist.init_process_group("gloo", timeout=TIMEOUT)
    try:
        result = check_workers()
    finally:
        dist.destroy_process_group()
    print(result, flush=True)


if __name__ == "__main__":
    main()
