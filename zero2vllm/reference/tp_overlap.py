"""Schedule dependent all-gather and GEMM tiles, then audit the exposed critical path."""
def partition(total, n):
    q, r = divmod(total, n)
    return [q + int(i < r) for i in range(n)]


def run_lab(chunks=4, comm=80, compute=120, tax=2, barrier=False):
    if any(type(x) is not int or not 1 <= x <= 1000000 for x in (chunks,comm,compute)):
        raise ValueError("use positive integer work up to 1000000")
    if chunks > min(64, comm, compute) or type(tax) is not int or not 0 <= tax <= 1000000:
        raise ValueError("require 1..64 nonempty chunks and a bounded nonnegative tax")
    network, math = partition(comm, chunks), partition(compute, chunks)
    ready = end = 0
    rows = []
    for i, (send, gemm) in enumerate(zip(network, math)):
        begin = ready
        ready += send+tax
        start = max(end, comm+chunks*tax if barrier else ready)
        end = start+gemm+tax
        rows.append({"tile": i, "comm": [begin, ready], "gemm": [start, end]})
    overlap = max(0, ready + compute+chunks*tax-end)
    return {"kind": "two independent lanes, synthetic microseconds", "chunks": chunks,
            "barrier": barrier, "tax_per_stage_per_tile": tax, "timeline": rows,
            "bulk_us": comm+compute, "serialized_chunks_us": comm+compute+2*chunks*tax,
            "pipeline_us": end, "overlap_us": overlap,
            "hidden_share_of_chunked_comm": overlap/ready,
            "net_saving_us": comm+compute-end}
