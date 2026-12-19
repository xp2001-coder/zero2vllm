"""Two independent paper exercises: MoE rank placement and dense P/D sizing.

The hosts, NUMA affinities, KV layout and request capacities are synthetic.
This module neither discovers hardware nor predicts collective latency.
"""

from dataclasses import asdict

from zero2vllm.reference.parallel_groups import RankGrid


MIB = 1024**2
CARDS_PER_NODE = 8
DOMAIN_SIZE = 4


def _integer(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _ceil_div(n, d):
    return (n + d - 1) // d


def place(grid: RankGrid, layout="packed"):
    """Return one coordinate and one physical slot per model worker."""
    if grid.total > 256:
        raise ValueError("this lab prints at most 256 ranks")
    if layout not in ("packed", "striped"):
        raise ValueError("layout must be packed or striped")
    nodes = _ceil_div(grid.total, CARDS_PER_NODE)
    rows = []
    for rank in range(grid.total):
        if layout == "packed":
            node, gpu = divmod(rank, CARDS_PER_NODE)
        else:
            gpu, node = divmod(rank, nodes)
        # Only in this synthetic inventory does one NVLink domain map to
        # exactly one NUMA node and one preferred NIC.
        domain = gpu // DOMAIN_SIZE
        rows.append({
            "rank": rank, "dp_pp_pcp_tp": list(grid.coordinates(rank)),
            "node": node, "gpu": gpu, "domain": domain, "numa": domain,
            "nic": f"nic{domain}",
        })
    return rows


def _span(rows, ranks):
    if len(ranks) == 1:
        return "singleton"
    if len({rows[r]["node"] for r in ranks}) > 1:
        return "cross_node"
    if len({rows[r]["domain"] for r in ranks}) > 1:
        return "cross_domain"
    return "one_domain"


def audit(grid: RankGrid, layout, probe_rank):
    """Classify each distinct group once, even when every member reports it."""
    rows = place(grid, layout)
    probe = grid.groups(probe_rank)
    counts = {
        axis: dict(singleton=0, one_domain=0, cross_domain=0, cross_node=0)
        for axis in probe
    }
    for rank in range(grid.total):
        for axis, members in grid.groups(rank).items():
            if rank == members[0]:
                counts[axis][_span(rows, members)] += 1
    return {
        "workers": rows, "groups_by_span": counts,
        "probe_span": {axis: _span(rows, members) for axis, members in probe.items()},
    }


def compare_placements(*, dp=2, pp=2, pcp=2, tp=2, dcp=2, probe_rank=5):
    grid = RankGrid(dp=dp, pp=pp, pcp=pcp, tp=tp, dcp=dcp)
    packed = audit(grid, "packed", probe_rank)
    striped = audit(grid, "striped", probe_rank)
    return {
        "degrees": asdict(grid),
        "workers_per_dp": grid.total // dp,
        "total_workers": grid.total,
        "nodes": _ceil_div(grid.total, CARDS_PER_NODE),
        "cards_per_node": CARDS_PER_NODE, "cards_per_domain": DOMAIN_SIZE,
        "probe_rank": probe_rank, "probe_groups": grid.groups(probe_rank),
        "packed": packed, "striped": striped,
    }


def _pool(*, target_x100, q, tp, first_node, active, tokens, base_mib, bytes_per_token):
    """Pack whole instances onto dedicated nodes. A pool has only one role."""
    count = _ceil_div(target_x100, 100 * q)
    per_node = CARDS_PER_NODE // tp
    nodes = _ceil_div(count, per_node)
    kv_mib = _ceil_div(active * tokens * bytes_per_token, tp * MIB)
    placements = []
    for instance in range(count):
        node, offset = divmod(instance, per_node)
        placements.append({
            "instance": instance, "node": first_node + node,
            "gpu_by_tp_rank": list(range(offset * tp, (offset + 1) * tp)),
        })
    return {
        "q_req_s_per_instance": q, "tp": tp, "instances": count, "cards": count * tp,
        "nodes": nodes, "placements": placements, "active_per_instance": active,
        "tokens_reserved_per_request": tokens, "base_mib_per_rank": base_mib,
        "kv_mib_per_rank": kv_mib, "total_mib_per_rank": base_mib + kv_mib,
    }


def pd_budget(*, request_rate=8, headroom_percent=20, q_p=10, q_d=4,
              available_nodes=3, d_active=32, limit_mib=24576, link_mib_s=6144):
    """Screen a fixed GQA TP2 -> TP4 handoff with one shared one-way link.

    All rate comparisons use integer hundredths to preserve ceiling boundaries.
    The full prompt is sent exactly once. No cache sharing or redundancy.
    """
    _integer("headroom_percent", headroom_percent, 0)
    for name, value in (("request_rate", request_rate), ("q_p", q_p), ("q_d", q_d),
                        ("available_nodes", available_nodes), ("d_active", d_active),
                        ("limit_mib", limit_mib), ("link_mib_s", link_mib_s)):
        _integer(name, value)
    target = request_rate * (100 + headroom_percent)
    if _ceil_div(target, 100 * min(q_p, q_d)) > 256:
        raise ValueError("this lab prints at most 256 instances per role")

    layers, kv_heads, head_dim, element_bytes = 32, 8, 128, 2
    prompt = 4096
    per_head = 2 * layers * head_dim * element_bytes
    per_token = kv_heads * per_head
    p = _pool(target_x100=target, q=q_p, tp=2, first_node=0, active=4,
              tokens=prompt, base_mib=19 * 1024, bytes_per_token=per_token)
    d = _pool(target_x100=target, q=q_d, tp=4, first_node=p["nodes"], active=d_active,
              tokens=8192, base_mib=14 * 1024, bytes_per_token=per_token)

    # For one request routed to one D instance, send contiguous KV-head slices.
    shards = []
    width = kv_heads // d["tp"]
    for dst in range(d["tp"]):
        start = dst * width
        shards.append({
            "p_rank": start // (kv_heads // p["tp"]), "d_rank": dst,
            "kv_heads": list(range(start, start + width)),
            "mib": width * prompt * per_head // MIB,
        })
    payload = prompt * per_token // MIB
    nodes = p["nodes"] + d["nodes"]
    cards = p["cards"] + d["cards"]
    issues = []
    if nodes > available_nodes:
        issues.append("insufficient_dedicated_nodes")
    for role, pool in (("p", p), ("d", d)):
        if pool["total_mib_per_rank"] > limit_mib:
            issues.append(f"{role}_rank_memory_exceeded")
    if payload * target >= link_mib_s * 100:
        issues.append("shared_link_at_or_above_capacity")

    return {
        "request_rate": request_rate, "headroom_percent": headroom_percent,
        "target_req_s": target / 100, "p": p, "d": d,
        "cards_per_node": CARDS_PER_NODE, "cards": cards,
        "node_lower_bound": _ceil_div(cards, CARDS_PER_NODE),
        "dedicated_nodes": nodes, "unused_slots": nodes * CARDS_PER_NODE - cards,
        "available_nodes": available_nodes, "limit_mib_per_rank": limit_mib,
        "gqa": {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
                "element_bytes": element_bytes, "kv_bytes_per_token": per_token},
        "one_handoff": shards, "payload_mib": payload,
        "required_mib_s": payload * target / 100, "link_mib_s": link_mib_s,
        "issues": issues, "screen": "blocked" if issues else "candidate",
    }
