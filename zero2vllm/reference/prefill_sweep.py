"""Synthetic chunked-prefill sweep with persistent decode traffic."""
from math import ceil


def effective_cap(budget, threshold, contenders, adaptive):
    if budget < 1 or threshold < 0 or contenders < 1:
        raise ValueError("invalid cap inputs")
    if not threshold or contenders == 1:
        return budget
    floor = budget // contenders if adaptive else 0
    return min(budget, max(threshold, floor))


def simulate(prompts, decode, budget, threshold, partial, adaptive=False):
    """Keep decode requests alive until the last prompt yields its first token."""
    if not prompts or min(prompts) <= 0 or partial < 1 or not 0 < decode < budget:
        raise ValueError("need prompts, positive partial cap and 0 < decode < budget")
    remaining = list(prompts)
    finish = [None] * len(prompts)
    timeline = []
    clock = 0
    while any(remaining):
        room = budget - decode
        active = [i for i, n in enumerate(remaining) if n]
        cap = effective_cap(budget, threshold, len(active) + decode, adaptive)
        chunks = {}
        for index in active[:partial]:
            if room == 0:
                break
            n = min(remaining[index], room, cap)
            remaining[index] -= n
            chunks[str(index)] = n
            room -= n
        cost = 10 + decode + 2 * sum(chunks.values())
        clock += cost
        for index in chunks:
            i = int(index)
            if remaining[i] == 0:
                finish[i] = clock
        timeline.append({"chunks": chunks, "unused": room, "cap": cap,
                         "duration": cost, "end": clock})
    itl = sorted(row["duration"] for row in timeline)
    summary = {"budget": budget, "threshold": threshold, "rounds": len(itl),
               "ttft": finish, "decode_itl_p95": itl[ceil(len(itl) * .95) - 1],
               "decode_itl_max": itl[-1], "idle_tokens": sum(t["unused"] for t in timeline)}
    return {"summary": summary, "timeline": timeline}


def run_lab(prompt=48, decode=2, partial=1, adaptive=False):
    if not 1 <= prompt <= 512 or not 1 <= decode <= 7 or partial not in (1, 2):
        raise ValueError("prompt 1..512, decode 1..7, partial 1 or 2")
    prompts = [prompt, 6]
    cases = [simulate(prompts, decode, b, c, partial, adaptive)
             for b in (8, 16, 32) for c in (4, 12, 0)]
    return {"unit": "synthetic tick", "prompts": prompts, "decode": decode,
            "partial": partial, "adaptive": adaptive, "cases": cases,
            "summary": [case["summary"] for case in cases]}
