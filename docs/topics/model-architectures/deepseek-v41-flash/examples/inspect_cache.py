"""Count logical CSA2 cache entries and candidate positions on CPU."""

import argparse
from fractions import Fraction


# Backbone topology from the public checkpoint config. Layer IDs start at 0.
NUM_LAYERS = 40
ENCODER_LAYERS = 20
PURE_SWA_LAYERS = 2
KV_SOURCE_LAYERS = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS = (*KV_SOURCE_LAYERS, 24, 28, 32, 36)
SLIDING_WINDOW = 128
ATTENTION_TOP_K = 512
CANDIDATE_BLOCKS = 2048
CANDIDATE_BLOCK_SIZE = 8

# One stored latent and one shared indexer key per completed global entry.
MAIN_CHANNELS = 512
MAIN_SCALE_GROUP = 16
INDEX_CHANNELS = 128
INDEX_SCALE_GROUP = 32


def layer_schedule():
    """Yield (layer, stack, mode, ratio, KV owner, Top-K owner)."""
    kv_owner = topk_owner = None
    for layer in range(NUM_LAYERS):
        stack = "encoder" if layer < ENCODER_LAYERS else "decoder"
        if layer < PURE_SWA_LAYERS:
            yield layer, stack, "SWA", 0, None, None
            continue
        ratio = 2 if stack == "encoder" else 1
        if layer in KV_SOURCE_LAYERS:
            mode = "Full"
            kv_owner = topk_owner = layer
        elif layer in INDEX_SOURCE_LAYERS:
            mode = "Reindex"
            topk_owner = layer
        else:
            mode = "Reuse"
        yield layer, stack, mode, ratio, kv_owner, topk_owner


def fp4_entry_bytes(channels, scale_group):
    """Count a packed FP4 vector and its one-byte scales for whole groups."""
    return channels // 2 + channels // scale_group


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens", type=positive_int, default=131_072,
        help="sequence tokens for cache accounting (default: 131072)",
    )
    parser.add_argument(
        "--visible-entries", type=positive_int, default=131_072,
        help="causally visible global entries for one decoder query (default: 131072)",
    )
    parser.add_argument("--layers", action="store_true", help="show all 40 backbone layers")
    args = parser.parse_args()

    schedule = list(layer_schedule())
    main_bytes = fp4_entry_bytes(MAIN_CHANNELS, MAIN_SCALE_GROUP)
    index_bytes = fp4_entry_bytes(INDEX_CHANNELS, INDEX_SCALE_GROUP)
    entry_bytes = main_bytes + index_bytes

    total_entries = 0
    nominal_bytes_per_token = Fraction(0)
    print(f"main KV = {main_bytes} B/entry, indexer K = {index_bytes} B/entry")
    for layer, stack, mode, ratio, _, _ in schedule:
        if mode == "Full":
            entries = args.tokens // ratio
            total_entries += entries
            nominal_bytes_per_token += Fraction(entry_bytes, ratio)
            print(f"{stack:7} layer {layer:2}: ratio={ratio}, entries={entries:,}")
    print(f"nominal global KV = {nominal_bytes_per_token} B/token")
    total_bytes = entry_bytes * total_entries
    print(f"{args.tokens:,} tokens: {total_bytes:,} B ({total_bytes / 2**20:.2f} MiB)")

    candidate_limit = CANDIDATE_BLOCKS * CANDIDATE_BLOCK_SIZE
    candidates = min(args.visible_entries, candidate_limit)
    topk = min(ATTENTION_TOP_K, args.visible_entries)
    print(f"decoder Full search domain: {args.visible_entries:,} global entries")
    print(f"decoder Reindex search domain: at most {candidates:,} global entries")
    print(f"global selections per decoder layer: at most {topk:,} entries")
    print(f"local SWA window: at most {SLIDING_WINDOW:,} positions")

    if args.layers:
        print("\nlayer  stack    mode     ratio  KV_owner  Top-K_owner")
        for layer, stack, mode, ratio, kv_owner, topk_owner in schedule:
            kv = "-" if kv_owner is None else str(kv_owner)
            topk = "-" if topk_owner is None else str(topk_owner)
            print(f"{layer:5}  {stack:7}  {mode:7}  {ratio:5}  {kv:>8}  {topk:>11}")


if __name__ == "__main__":
    main()
