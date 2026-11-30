"""Fixed-route MoE reference with quantized experts and logical EP dispatch.

Inputs use [M,K] and each expert is a single bias-free Linear [K,N].
Owners and route counts describe a CPU simulation of dispatch, without device
buffers, collectives, capacity drops, or an optimized grouped GEMM.
"""

import math

from zero2vllm.quantization.algorithms import matrix
from zero2vllm.quantization.tensor_contract import QuantizedTensor, dequantize
from zero2vllm.reference.quantization import matmul


def _checked_workload(inputs, experts, routes):
    x = matrix(inputs)
    if not isinstance(experts, (list, tuple)) or not experts:
        raise ValueError('Expected at least one expert')
    weights = [w if isinstance(w, QuantizedTensor) else matrix(w) for w in experts]
    shapes = [w.shape if isinstance(w, QuantizedTensor) else (len(w), len(w[0]))
              for w in weights]
    if any(shape != shapes[0] for shape in shapes) or shapes[0][0] != len(x[0]):
        raise ValueError('Expert weights must share shape [K,N] and match the inputs')

    if not isinstance(routes, (list, tuple)) or len(routes) != len(x):
        raise ValueError('Expected one route list per input token')
    if not isinstance(routes[0], (list, tuple)) or not routes[0]:
        raise ValueError('Each token must have a nonempty fixed top-k route list')
    top_k = len(routes[0])
    for row in routes:
        if not isinstance(row, (list, tuple)) or len(row) != top_k:
            raise ValueError('Each token must have a nonempty fixed top-k route list')
        seen = set()
        for pair in row:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError('Each route must be an (expert ID, weight) pair')
            expert, weight = pair
            if type(expert) is not int or not 0 <= expert < len(weights):
                raise ValueError('Route expert ID is out of range')
            if expert in seen:
                raise ValueError('A token cannot route twice to the same expert')
            seen.add(expert)
            if type(weight) not in (float, int) or not 0 <= weight <= 1:
                raise ValueError('Route weights must be finite numbers in [0,1]')
        if not math.isclose(math.fsum(weight for _, weight in row), 1.0, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Route weights must sum to one per token')
    return x, weights, shapes[0][1]


def _owners(owners, count, rank_count, name):
    if owners is None:
        return [0] * count
    if (not isinstance(owners, (list, tuple)) or len(owners) != count
            or any(type(rank) is not int or not 0 <= rank < rank_count for rank in owners)):
        raise ValueError(f'{name} must give one valid rank ID per item')
    return owners


def _reconstruct(weight):
    return dequantize(weight) if isinstance(weight, QuantizedTensor) else weight


def dense_moe_reference(inputs, experts, routes):
    """Evaluate each routed token independently against dense expert weights."""
    x, weights, n = _checked_workload(inputs, experts, routes)
    used = {expert for row in routes for expert, _ in row}
    dense = {expert: _reconstruct(weights[expert]) for expert in used}
    result = []
    for token, row in zip(x, routes):
        outputs = [matmul([token], dense[expert])[0] for expert, _ in row]
        result.append([
            math.fsum(weight * output[column] for (_, weight), output in zip(row, outputs))
            for column in range(n)
        ])
    return result


def grouped_expert_linear(inputs, experts, routes, *, expert_owners=None,
                          token_owners=None, rank_count=1):
    """Dispatch by expert, run each used expert once, then combine by route slot.

    Fixed top-k route weights must be nonnegative and sum to one. The matrix
    dispatch_counts[source_rank][expert_rank] counts routes, including local
    routes in its diagonal, independently of their weights.
    """
    x, weights, n = _checked_workload(inputs, experts, routes)
    if type(rank_count) is not int or rank_count <= 0:
        raise ValueError('rank_count must be a positive integer')
    destinations = _owners(expert_owners, len(weights), rank_count, 'expert_owners')
    sources = _owners(token_owners, len(x), rank_count, 'token_owners')
    dispatch_counts = [[0] * rank_count for _ in range(rank_count)]
    by_expert = [[] for _ in weights]
    for token, row in enumerate(routes):
        for slot, (expert, weight) in enumerate(row):
            by_expert[expert].append((token, slot, weight))
            dispatch_counts[sources[token]][destinations[expert]] += 1

    contributions = [[None] * len(row) for row in routes]
    for expert, bucket in enumerate(by_expert):
        if not bucket:
            continue
        dense = _reconstruct(weights[expert])
        outputs = matmul([x[token] for token, _, _ in bucket], dense)
        for (token, slot, weight), output in zip(bucket, outputs):
            contributions[token][slot] = [weight * value for value in output]

    return {
        'output': [[math.fsum(row[column] for row in terms) for column in range(n)]
                   for terms in contributions],
        'expert_loads': [len(bucket) for bucket in by_expert],
        'rank_loads': [sum(column) for column in zip(*dispatch_counts)],
        'dispatch_counts': dispatch_counts,
        'remote_route_count': sum(sum(row) - row[rank] for rank, row in enumerate(dispatch_counts)),
    }
