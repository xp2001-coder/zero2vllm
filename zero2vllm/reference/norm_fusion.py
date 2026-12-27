"""Compare split and fused RMSNorm + dynamic INT8 contracts with a shared consumer."""
from math import sqrt, isfinite


def normalize(x, eps):
    inv = 1 / sqrt(sum(v*v for v in x)/len(x)+eps)
    return [v*inv for v in x]


def encode(row, scale, rounding=round):
    return [max(-127, min(127, rounding(x/scale))) for x in row]


def run_lab(eps=1e-5, keep=False, fault="none"):
    if not isfinite(eps) or not 1e-12 <= eps <= 1 or fault not in ("none","tensor","truncate"):
        raise ValueError("use finite epsilon in [1e-12, 1] and a known fault")
    rows = [[0.,0.,0.,0.], [-2.,0.4,1.,3.], [0.001,-0.001,0.001,-0.001]]
    normalized = [normalize(row, eps) for row in rows]
    scales = [max(map(abs, z))/127 or 1.0 for z in normalized]
    reference = [encode(z, s) for z, s in zip(normalized, scales)]
    fused, scale_out, errors = [], [], []
    global_scale = max(abs(v) for z in normalized for v in z)/127
    for x, baseline in zip(rows, normalized):
        z = normalize(x, eps)
        s = global_scale if fault == "tensor" else (max(map(abs, z))/127 or 1.0)
        q = encode(z, s, int if fault == "truncate" else round)
        fused.append(q)
        scale_out.append(s)
        errors.append(max(abs(qi*s-v) for qi, v in zip(q, baseline)))
    count = sum(map(len, rows))
    return {"kind": "CPU numerical contract and ideal FP16 temporary traffic, no GPU timing",
            "input": rows, "eps": eps, "fault": fault, "keep_normalized": keep,
            "split": {"q": reference, "scale": scales, "logical_stages": 2},
            "candidate": {"q": fused, "scale": scale_out, "logical_stages": 1,
                          "max_dq_errors": errors},
            "q_equal": fused == reference, "scale_equal": scale_out == scales,
            "eligible": fused == reference and scale_out == scales,
            "intermediate_bytes_saved": count*2*(1 if keep else 2)}
