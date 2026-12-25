"""Evaluate independent operator and graph constraints on synthetic backends."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Capability:
    name: str
    head: tuple[int, ...]
    dtype: tuple[str, ...]
    kv: tuple[str, ...]
    block: tuple[int, ...]
    graph: str


# Fictional rows in decreasing priority. No vendor support is inferred.
MATRIX = (
    Capability("A", (64, 128), ("fp16", "bf16"), ("plain",), (16,), "single"),
    Capability("B", (128, 192), ("bf16",), ("plain", "fp8"), (16, 32), "uniform"),
    Capability("C", (64, 128, 192), ("bf16", "fp32"), ("plain",), (16, 32), "always"),
    Capability("D", (64, 128), ("fp32",), ("plain",), (64,), "never"),
)


def graph_ok(mode, lengths):
    if not lengths or any(type(x) is not int or x < 1 for x in lengths):
        raise ValueError("expected positive query lengths")
    return {"always": True, "never": False, "single": max(lengths) == 1,
            "uniform": len(set(lengths)) == 1}[mode]


def run_lab(head=128, dtype="bf16", kv="plain", block=16, lengths=(1, 3), force="auto"):
    if head < 1 or block < 1 or dtype not in ("fp16", "bf16", "fp32") or kv not in ("plain", "fp8"):
        raise ValueError("invalid head, dtype, kv or block")
    if force not in ["auto", *(row.name for row in MATRIX)]:
        raise ValueError("force must be auto or A through D")
    request = dict(head=head, dtype=dtype, kv=kv, block=block)
    rows, selected = [], None
    for row in MATRIX:
        reasons = [key for key, value in request.items() if value not in getattr(row, key)]
        graph = graph_ok(row.graph, lengths)
        rows.append(dict(capability=asdict(row), rejected_by=reasons,
                         graph_shape_ok=graph, both=not reasons and graph))
        if selected is None and not reasons and force in ("auto", row.name):
            selected = dict(name=row.name, graph_shape_ok=graph)
    return dict(synthetic=True, request=request, query_lengths=list(lengths), force=force,
                rows=rows, selected=selected, status="accepted" if selected else "rejected")
