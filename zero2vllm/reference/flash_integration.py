"""Validate packed causal boundaries and classify FlashAttention evidence."""

from itertools import accumulate
from statistics import mean


def pack(query, kv):
    if not query or len(query) != len(kv):
        raise ValueError("supply paired query and kv lengths")
    if any(type(x) is not int or not 1 <= x <= 4096 for x in [*query, *kv]):
        raise ValueError("lengths must be integers in 1..4096")
    if sum(kv) > 32768 or any(m > n for m, n in zip(query, kv)):
        raise ValueError("require total kv <= 32768 and q <= kv per request")
    cu_q = list(accumulate(query, initial=0))
    cu_k = list(accumulate(kv, initial=0))
    rows = []
    for i, (m, n) in enumerate(zip(query, kv)):
        for local in range(m):
            count = n - m + local + 1
            start = cu_k[i]
            # Constant logits and distinct packed V indices make leaked keys visible.
            rows.append(dict(request=i, q=cu_q[i] + local, position=count - 1,
                             keys=[start, start + count],
                             output=mean(range(start, start + count)),
                             wrong_top_left=mean(range(start, start + local + 1))))
    return dict(cu_q=cu_q, cu_k=cu_k, max_q=max(query), max_k=max(kv), rows=rows)


def evidence(package, backend, version, observed_call):
    """Only a traced invocation counts as an observed call."""
    if version is not None and (backend != "FLASH_ATTN" or version not in (2, 3, 4)):
        raise ValueError("invalid version for selected backend")
    if observed_call and (backend != "FLASH_ATTN" or version is None):
        raise ValueError("traced FA call requires a resolved FA version")
    return dict(package=package, backend=backend, version=version,
                observed_call=observed_call,
                conclusion=("observed_fa" if observed_call else
                            "resolved_only" if version is not None else
                            "backend_only" if backend else "no_dispatch_evidence"))


def run_lab(query=(3, 1, 2), kv=(3, 5, 4), major=9, alibi=False, dtype="bf16"):
    if major not in (8, 9, 10) or dtype not in ("fp16", "bf16", "fp32"):
        raise ValueError("unsupported fixture")
    # A narrow fixture with all required extensions, head size 128, no sinks.
    candidate = None if dtype == "fp32" else 2 if alibi else {8: 2, 9: 3, 10: 4}[major]
    return dict(packed=pack(query, kv), synthetic=True, major=major, alibi=alibi,
                dtype=dtype, candidate=candidate, evidence=[
                    evidence("installed", None, None, False),
                    evidence("installed", "TRITON_ATTN", None, False),
                    evidence("unknown", "FLASH_ATTN", 2, False),
                    evidence("unknown", "FLASH_ATTN", 2, True),
                ])
