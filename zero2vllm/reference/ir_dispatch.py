"""Follow an RMSNorm node through default selection, arguments and implementation choice."""
from math import sqrt

DEFAULTS = ("NONE", "PIECEWISE", "FULL_AND_PIECEWISE", "FULL_AND_PIECEWISE")


def choose(priority, width, contiguous, available):
    tried = []
    for name in priority:
        if name not in available:
            raise ValueError(f"provider unavailable: {name}")
        if name == "demo4" and (width % 4 or not contiguous):
            tried.append({"provider": name, "reason": "unaligned_width" if width%4 else "stride"})
            continue
        return {"selected": name, "skipped": tried}
    raise ValueError("no provider covers these arguments")


def evaluate(x, name):
    step = 4 if name == "demo4" else 1
    if len(x)%step:
        raise ValueError("incomplete vector")
    squares = sum(sum(v*v for v in x[i:i+step]) for i in range(0, len(x), step))
    denom = sqrt(squares/len(x)+1e-5)
    return [v/denom for v in x]


def run_lab(width=8, level=2, override=None, native_first=False):
    if type(level) is not int or level not in range(4) or type(width) is not int or not 1 <= width <= 4096:
        raise ValueError("choose level 0..3 and width 1..4096")
    if override not in (None, "NONE", "FULL", "PIECEWISE"):
        raise ValueError("unknown override")
    priority = ["demo4", "native"]
    if native_first:
        priority.reverse()
    nodes = []
    for n, contiguous in [(width,True), (width+1,True), (width,False)]:
        resolution = choose(priority, n, contiguous, {"native","demo4"})
        x = [(i%7)-3 for i in range(n)]
        ref, out = evaluate(x, "native"), evaluate(x, resolution["selected"])
        nodes.append({"width": n, "contiguous": contiguous, **resolution,
                      "max_error": max(abs(x-y) for x, y in zip(ref,out))})
    return {"kind": "toy RMSNorm providers, no device dispatch", "preset": level,
            "graph_default": DEFAULTS[level], "explicit": override,
            "before_platform_checks": override or DEFAULTS[level], "priority": priority, "nodes": nodes}
