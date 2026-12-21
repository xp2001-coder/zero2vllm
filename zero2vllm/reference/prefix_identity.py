"""Compare identity traces using synthetic IDs and a teaching serialization."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json


@dataclass(frozen=True)
class Request:
    tokens: tuple[int, ...] = (1, 2, 3, 4) + (0,) * 8 + (5, 6, 7, 8)
    offset: int = 5
    media: str = "blue"
    adapter: tuple[str, str] = ("catalog", "revision-1")
    salt: str = "demo-A"
    group: int = 0


def trace(request, block):
    if block <= 0 or not 0 <= request.offset <= len(request.tokens) - 4:
        raise ValueError("invalid block or media range")
    if not request.salt or not request.media:
        raise ValueError("fixture needs a domain and a media identifier")
    parent = "demo-seed"
    rows = []
    for end in range(block, len(request.tokens)+1, block):
        start = end - block
        extra = [["lora", *request.adapter]]
        if start < request.offset + 4 and request.offset < end:
            extra.append(["mm", request.media, request.offset-start])
        if start == 0:
            extra.append(["cache_salt", request.salt])
        raw = json.dumps([parent, request.tokens[start:end], extra],
                         separators=(",", ":")).encode("utf-8")
        parent = sha256(raw).hexdigest()
        rows.append(dict(start=start, end=end, extra=extra, digest=parent,
                         group=request.group))
    return rows


def compare(a, b):
    if len(a) != len(b):
        raise ValueError("expected two traces of equal length")
    matches = [(x["digest"], x["group"]) == (y["digest"], y["group"])
               for x, y in zip(a, b)]
    count = matches.index(False) if False in matches else len(matches)
    return dict(keys_equal=matches, shared_tokens=a[count-1]["end"] if count else 0)


def run_lab(block=4, offset=5):
    if not 1 <= block <= 16:
        raise ValueError("block must be in 1..16")
    base = Request(offset=offset)
    reference = trace(base, block)
    cases = {}
    for label, variant in {
        "repeat": base,
        "first_id": replace(base, tokens=(99,) + base.tokens[1:]),
        "last_id": replace(base, tokens=base.tokens[:-1] + (99,)),
        "media_id": replace(base, media="green"),
        "media_shift": replace(base, offset=offset + 1 if offset < 12 else 11),
        "adapter_path": replace(base, adapter=("catalog", "revision-2")),
        "domain": replace(base, salt="demo-B"),
        "group": replace(base, group=1),
    }.items():
        other = trace(variant, block)
        cases[label] = dict(**compare(reference, other),
                            same_digest=[x["digest"] == y["digest"]
                                         for x, y in zip(reference, other)])
    return dict(block=block, offset=offset, trace=reference, cases=cases)
