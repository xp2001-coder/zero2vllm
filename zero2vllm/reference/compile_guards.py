"""Contrast graph breaks with guard misses and inspect real FX on demand."""
from time import perf_counter_ns


def replay(sizes, limit, dynamic, split):
    """A toy guard policy. The two regions have independent specialization caches."""
    seen, calls = set(), []
    for n in sizes:
        guard = "range" if dynamic and n <= limit else f"n={n}"
        segments = ("scale", "add") if split else ("scale_add",)
        misses = []
        for op in segments:
            key = (op, guard)
            if key not in seen:
                misses.append(op)
                seen.add(key)
        calls.append({"n": n, "guard": guard, "new_graphs": misses,
                      "graph_calls": len(segments), "breaks": int(split),
                      "checksum": sum(i*2+1 for i in range(n))})
    return {"calls": calls, "specializations": len(seen),
            "break_visits": sum(r["breaks"] for r in calls),
            "graph_calls": sum(r["graph_calls"] for r in calls)}


def probe(sizes, dynamic):
    """Trace with a counting backend. No Inductor compilation or accelerator required."""
    try:
        import torch
    except ImportError as exc:
        raise ValueError("install a matching PyTorch build to use --torch") from exc
    graphs = []

    def backend(gm, _inputs):
        graphs.append([{"op": n.op, "target": str(n.target)} for n in gm.graph.nodes])
        return gm.forward

    def scale_add(x):
        return x * 2 + 1

    compiled = torch.compile(scale_add, backend=backend, dynamic=dynamic, fullgraph=True)
    calls = []
    for n in sizes:
        x = torch.arange(n, dtype=torch.float32)
        before = len(graphs)
        start = perf_counter_ns()
        got = compiled(x)
        elapsed = perf_counter_ns()-start
        torch.testing.assert_close(got, scale_add(x), atol=0, rtol=0)
        calls.append({"n": n, "new_graphs": len(graphs)-before, "wall_ns": elapsed})
    return {"version": str(torch.__version__), "dynamic": dynamic, "graphs": graphs, "calls": calls}


def run_lab(sizes=(2, 5, 2, 9, 5), limit=8, torch_probe=False):
    if not 1 <= len(sizes) <= 32 or any(type(v) is not int or not 1 <= v <= 4096
                                        for v in [limit, *sizes]):
        raise ValueError("use 1..32 sizes, sizes and limit must be integers in 1..4096")
    report = {"kind": "teaching guards, no compiler timing", "limit": limit,
              "static": replay(sizes, limit, False, False),
              "bounded": replay(sizes, limit, True, False),
              "split": replay(sizes, limit, True, True)}
    if torch_probe:
        report["torch_cpu_fx"] = [probe(sizes, d) for d in (False, True)]
    return report
