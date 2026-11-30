"""Trace logical KV writes and SWA replay ranges for one text request."""

import argparse
from pathlib import Path
import sys

# Embedded Python can omit the script directory from its import path.
example_dir = str(Path(__file__).resolve().parent)
if example_dir not in sys.path:
    sys.path.insert(0, example_dir)

from inspect_cache import SLIDING_WINDOW, layer_schedule


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def span(start, stop):
    """Format a half-open interval of sequence positions."""
    return f"[{start}, {stop})"


def swa_span(position, replay_start):
    """Intersect a causal sliding window with the replayed segment."""
    return span(max(replay_start, position - SLIDING_WINDOW + 1), position + 1)


def show_replay(label, start, stop):
    print(f"{label}: positions {span(start, stop)}")
    if start < stop:
        last = stop - 1
        print(f"  query {start} sees local {swa_span(start, start)}")
        if last != start:
            print(f"  query {last} sees local {swa_span(last, start)}")


def show_global(label, before, after, owners):
    print(label)
    for layer, ratio in owners:
        old_groups = before // ratio
        new_groups = after // ratio
        print(f"  layer {layer:2}, ratio {ratio}: {old_groups} -> {new_groups}"
              f" (+{new_groups - old_groups}, remainder {after % ratio})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=nonnegative, default=8192,
                        help="tokens with a global cache hit and missing encoder SWA")
    parser.add_argument("--suffix", type=nonnegative, default=256,
                        help="uncached prompt tokens")
    parser.add_argument("--decode", type=nonnegative, default=2,
                        help="single-token decode forwards after prompt processing")
    args = parser.parse_args()
    prompt_length = args.prefix + args.suffix
    if prompt_length == 0:
        parser.error("the prompt needs at least one token")

    owners = [
        (layer, ratio)
        for layer, _, mode, ratio, _, _ in layer_schedule()
        if mode == "Full"
    ]
    encoder_start = max(0, args.prefix - SLIDING_WINDOW)
    decoder_start = max(0, prompt_length - SLIDING_WINDOW)
    print(f"Prompt {span(0, prompt_length)}: prefix {span(0, args.prefix)}, "
          f"suffix {span(args.prefix, prompt_length)}")
    if args.prefix:
        show_replay("Encoder replay (SWA state only)", encoder_start, args.prefix)
        show_global("Completed global pairs during encoder replay",
                    args.prefix, args.prefix, owners)
    print(f"Encoder uncached suffix: positions {span(args.prefix, prompt_length)}")
    if args.suffix:
        print(f"  first suffix query {args.prefix} sees local "
              f"{swa_span(args.prefix, encoder_start)}")
    show_global("Completed global pairs after suffix processing",
                args.prefix, prompt_length, owners)
    show_replay("Decoder tail replay (SWA state only)", decoder_start, prompt_length)
    print(f"Prompt position {prompt_length - 1} predicts the first output token.")

    for position in range(prompt_length, prompt_length + args.decode):
        print(f"Decode forward at input position {position}: "
              f"local window {swa_span(position, decoder_start)}")
        show_global("  Completed global pairs after this input",
                    position, position + 1, owners)


if __name__ == "__main__":
    main()
