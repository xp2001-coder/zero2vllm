"""Quantized KV pages and an online softmax CPU reference for one sequence/layer."""

from dataclasses import dataclass
import math
from threading import Lock

from zero2vllm.quantization.tensor_contract import SCALE_BITS, quantize_symmetric


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer')


def _validate_geometry(block_size, kv_heads, head_dim, key_dtype, value_dtype, scale_dtype):
    for name, value in (('block_size', block_size), ('kv_heads', kv_heads), ('head_dim', head_dim)):
        _positive_int(value, name)
    if key_dtype not in ('int8', 'float') or value_dtype not in ('int8', 'float'):
        raise ValueError('K and V each require int8 or float storage')
    if not isinstance(scale_dtype, str) or scale_dtype not in SCALE_BITS:
        raise ValueError('Unsupported scale dtype')


def kv_storage_plan(num_tokens, block_size, kv_heads, head_dim, *,
                    key_dtype='int8', value_dtype='int8', scale_dtype='float32',
                    baseline_element_bytes=2):
    """Model bytes for a single layer/sequence, including page rounding and scales.

    Both roles use one scale per token/head if quantized. The float role and
    baseline use a declared reference width; no Python or GPU allocation is measured.
    """
    _validate_geometry(block_size, kv_heads, head_dim, key_dtype, value_dtype, scale_dtype)
    _positive_int(baseline_element_bytes, 'baseline_element_bytes')
    if type(num_tokens) is not int or num_tokens < 0:
        raise ValueError('num_tokens must be a nonnegative integer')
    pages = (num_tokens + block_size - 1) // block_size
    allocated_tokens = pages * block_size
    int8_roles = (key_dtype, value_dtype).count('int8')
    elements_per_role = kv_heads * head_dim
    code_bytes = int8_roles * elements_per_role
    scale_bytes = int8_roles * kv_heads * (SCALE_BITS[scale_dtype] // 8)
    float_bytes = (2 - int8_roles) * elements_per_role * baseline_element_bytes
    bytes_per_token = code_bytes + scale_bytes + float_bytes
    baseline_bytes_per_token = 2 * elements_per_role * baseline_element_bytes
    return {
        'valid_tokens': num_tokens,
        'pages': pages,
        'allocated_tokens': allocated_tokens,
        'tail_tokens': allocated_tokens - num_tokens,
        'bytes_per_token': bytes_per_token,
        'valid_code_bytes': num_tokens * code_bytes,
        'valid_scale_bytes': num_tokens * scale_bytes,
        'valid_float_bytes': num_tokens * float_bytes,
        'allocated_code_bytes': allocated_tokens * code_bytes,
        'allocated_scale_bytes': allocated_tokens * scale_bytes,
        'allocated_float_bytes': allocated_tokens * float_bytes,
        'valid_bytes': num_tokens * bytes_per_token,
        'allocated_bytes': allocated_tokens * bytes_per_token,
        'baseline_bytes_per_token': baseline_bytes_per_token,
        'baseline_valid_bytes': num_tokens * baseline_bytes_per_token,
        'baseline_allocated_bytes': allocated_tokens * baseline_bytes_per_token,
    }


def _head_rows(rows, head_dim):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError('Expected nonempty head rows')
    if any(not isinstance(row, (list, tuple)) or len(row) != head_dim for row in rows):
        raise ValueError('Each head must match head_dim')
    try:
        if any(type(x) not in (int, float) or not math.isfinite(x) for row in rows for x in row):
            raise ValueError('Head values must be finite numbers')
    except OverflowError as exc:
        raise ValueError('Head values must be finite numbers') from exc
    return tuple(tuple(float(x) for x in row) for row in rows)


@dataclass(frozen=True)
class _Vector:
    data: tuple
    scale: float | None = None

    def reconstruct(self):
        if self.scale is None:
            return list(self.data)
        return [code * self.scale for code in self.data]


def _encode_heads(tokens, kv_heads, head_dim, dtype, scale_dtype):
    rows = []
    for token in tokens:
        heads = _head_rows(token, head_dim)
        if len(heads) != kv_heads:
            raise ValueError('Each token must have kv_heads heads')
        rows.extend(heads)
    if dtype == 'int8':
        encoded = quantize_symmetric(rows, bits=8, axis=1, group_size=None,
                                     scale_dtype=scale_dtype)
        vectors = [_Vector(codes, scale[0]) for codes, scale in zip(encoded.q, encoded.scales)]
    else:
        vectors = [_Vector(row) for row in rows]
    return [tuple(vectors[i:i + kv_heads]) for i in range(0, len(vectors), kv_heads)]


def _reconstruct_page(page):
    keys = [[head.reconstruct() for head in key] for key, _ in page]
    values = [[head.reconstruct() for head in value] for _, value in page]
    return keys, values


def _merge_page(state, scores, values):
    old_max, old_denominator, old_numerator = state
    if any(not math.isfinite(score) for score in scores):
        raise ValueError('Attention scores must stay finite')
    page_max = max(scores)
    new_max = max(old_max, page_max)
    old_factor = math.exp(old_max - new_max)
    weights = [math.exp(score - new_max) for score in scores]
    denominator = old_factor * old_denominator + sum(weights)
    numerator = [
        old_factor * previous + sum(weight * v for weight, v in zip(weights, column))
        for previous, column in zip(old_numerator, zip(*values))
    ]
    return new_max, denominator, numerator


class QuantizedKVCache:
    """Single-sequence append-only K/V cache with independent per-token/head scales.

    The pages are tuples in logical order. This reference has no physical
    allocator, eviction, prefix sharing, or external packed tensor ABI.
    """

    def __init__(self, block_size, *, kv_heads, head_dim, key_dtype='int8',
                 value_dtype='int8', scale_dtype='float32'):
        _validate_geometry(block_size, kv_heads, head_dim, key_dtype, value_dtype, scale_dtype)
        self.block_size = block_size
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.key_dtype = key_dtype
        self.value_dtype = value_dtype
        self.scale_dtype = scale_dtype
        self._pages = ()
        self._write_lock = Lock()

    def _written(self, pages):
        return (len(pages) - 1) * self.block_size + len(pages[-1]) if pages else 0

    def __len__(self):
        return self._written(self._pages)

    def append(self, keys, values):
        """Quantize both roles before publishing any new position; return [start, stop)."""
        if (not isinstance(keys, (list, tuple)) or not isinstance(values, (list, tuple))
                or not keys or len(keys) != len(values)):
            raise ValueError('Expected matching nonempty K/V token sequences')
        keys = _encode_heads(keys, self.kv_heads, self.head_dim, self.key_dtype, self.scale_dtype)
        values = _encode_heads(values, self.kv_heads, self.head_dim, self.value_dtype, self.scale_dtype)
        added = tuple(zip(keys, values))
        with self._write_lock:
            old_pages = self._pages
            start = self._written(old_pages)
            offset = start % self.block_size
            if offset:
                fill = min(len(added), self.block_size - offset)
                old_pages = old_pages[:-1] + (old_pages[-1] + added[:fill],)
                added = added[fill:]
            new_pages = tuple(added[i:i + self.block_size]
                              for i in range(0, len(added), self.block_size))
            self._pages = old_pages + new_pages
            return start, self._written(self._pages)

    def _valid_pages(self, upto):
        pages = self._pages
        written = self._written(pages)
        if upto is None:
            upto = written
        if type(upto) is not int or not 0 <= upto <= written:
            raise ValueError('upto must stay within the written prefix')
        whole, tail = divmod(upto, self.block_size)
        yield from pages[:whole]
        if tail:
            yield pages[whole][:tail]

    def gather(self, upto=None):
        """Return copies of the visible logical prefix reconstructed as floats."""
        keys, values = [], []
        for page in self._valid_pages(upto):
            page_keys, page_values = _reconstruct_page(page)
            keys.extend(page_keys)
            values.extend(page_values)
        return keys, values

    def attention(self, query, *, upto=None):
        """One query position [Hq,D]; read only positions strictly below upto."""
        queries = _head_rows(query, self.head_dim)
        if len(queries) % self.kv_heads:
            raise ValueError('Query head count must be a multiple of KV heads')
        group_size = len(queries) // self.kv_heads
        inverse_sqrt = 1 / math.sqrt(self.head_dim)
        states = [(-math.inf, 0.0, [0.0] * self.head_dim) for _ in queries]
        for page in self._valid_pages(upto):
            keys, values = _reconstruct_page(page)
            for head, q in enumerate(queries):
                kv_head = head // group_size
                scores = [sum(x * y for x, y in zip(q, token[kv_head])) * inverse_sqrt
                          for token in keys]
                states[head] = _merge_page(states[head], scores, [token[kv_head] for token in values])
        if states[0][1] == 0:
            raise ValueError('Attention needs at least one visible key/value token')
        output = [[x / denominator for x in numerator] for _, denominator, numerator in states]
        if any(not math.isfinite(x) for row in output for x in row):
            raise ValueError('Attention outputs must stay finite')
        return output

    def storage_plan(self, *, baseline_element_bytes=2):
        return kv_storage_plan(
            len(self), self.block_size, self.kv_heads, self.head_dim,
            key_dtype=self.key_dtype, value_dtype=self.value_dtype, scale_dtype=self.scale_dtype,
            baseline_element_bytes=baseline_element_bytes,
        )
