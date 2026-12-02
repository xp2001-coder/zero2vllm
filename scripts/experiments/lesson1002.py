"""Compare deterministic prompt lookup policies on fixed CPU decoding traces."""

import argparse
from functools import partial
import json
from pathlib import Path
import random

from scripts.common import ROOT
from zero2vllm.reference.prompt_lookup import ngram_lookup, replay_lookup, suffix_lookup
from zero2vllm.reference.speculation import one_token_law, verify_drafts


DEFAULT_OUTPUT = ROOT / ".local/runs/part-10-speculation/02-prompt-lookup/summary.json"
HAND_VOCABULARY = ("A", "B", "C", "D", "X", "Y", "Z")
HAND_HISTORY = (0, 1, 2, 3, 0, 1, 4, 5, 0, 1, 4, 6, 0, 1)
REPLAY_PROMPT = (0, 1, 2, 3) * 3
REPEATED = REPLAY_PROMPT
OPEN = tuple(range(4, 16))
NGRAM_MIN, NGRAM_MAX, DRAFT_CAP = 2, 3, 3
MIN_SUPPORT, MIN_CONFIDENCE = 2, 2 / 3
PROPOSERS = {
    "target_only": None,
    "ngram": partial(ngram_lookup, min_match=NGRAM_MIN, max_match=NGRAM_MAX),
    "suffix_adaptive": partial(suffix_lookup, min_match=NGRAM_MIN, max_match=NGRAM_MAX,
                               min_support=MIN_SUPPORT, min_confidence=MIN_CONFIDENCE),
}


def _trace_target(context, *, prompt, continuation):
    """Teach a fixed greedy path and a deterministic off-path score."""
    suffix = context[len(prompt):]
    if len(suffix) < len(continuation) and suffix == continuation[:len(suffix)]:
        return continuation[len(suffix)]
    return 0


def _paired_replay(continuation):
    target = partial(_trace_target, prompt=REPLAY_PROMPT, continuation=continuation)
    return {
        "target_continuation": list(continuation),
        "runs": {
            name: replay_lookup(target, REPLAY_PROMPT, vocabulary_size=16,
                                max_new_tokens=len(continuation), proposer=proposer,
                                max_proposals=DRAFT_CAP)
            for name, proposer in PROPOSERS.items()
        },
    }


def _hand_case():
    fixed = {"min_match": 2, "max_match": 2}
    target = partial(_trace_target, prompt=HAND_HISTORY, continuation=(4, 5, 0))
    ngram = partial(ngram_lookup, **fixed)
    suffix = partial(suffix_lookup, **fixed, min_support=MIN_SUPPORT,
                     min_confidence=MIN_CONFIDENCE)
    return {
        "vocabulary": HAND_VOCABULARY,
        "history_token_ids": HAND_HISTORY,
        "match_length": 2,
        "proposal_cap": DRAFT_CAP,
        "suffix_min_support": MIN_SUPPORT,
        "suffix_min_confidence": MIN_CONFIDENCE,
        "ngram": ngram(HAND_HISTORY, max_proposals=DRAFT_CAP),
        "suffix_adaptive": suffix(HAND_HISTORY, max_proposals=DRAFT_CAP),
        "greedy_target_continuation": (4, 5, 0),
        "first_round": {
            name: replay_lookup(target, HAND_HISTORY, vocabulary_size=len(HAND_VOCABULARY),
                                max_new_tokens=3, proposer=proposer)["rounds"][0]
            for name, proposer in (("ngram", ngram), ("suffix_adaptive", suffix))
        },
    }


def _one_hot_example():
    target = (0.5, 0.375, 0.125)
    proposal = (1, 0, 0)
    return {
        "proposal_token_id": 0,
        "target_probabilities": target,
        "proposal_probabilities": proposal,
        **one_token_law(target, proposal),
        "accept_example": verify_drafts([0], [proposal], [target, target],
                                        random.Random(1), max_tokens=1),
        "reject_example": verify_drafts([0], [proposal], [target, target],
                                        random.Random(0), max_tokens=1),
    }


def run_lab():
    hand = _hand_case()
    one_hot = _one_hot_example()
    replays = {"repeated": _paired_replay(REPEATED), "open_continuation": _paired_replay(OPEN)}
    verification = {
        "hand_rightmost_match": hand["ngram"]["selected_start"] == 8
        and hand["ngram"]["draft_token_ids"] == [4, 6, 0],
        "hand_adaptive_depth": hand["suffix_adaptive"]["draft_token_ids"] == [4]
        and hand["suffix_adaptive"]["decisions"][-1]["confidence"] == 0.5,
        "hand_equal_committed_prefix": all(
            result["new_token_ids"] == [4, 5] for result in hand["first_round"].values()
        ),
        "one_hot_correction_matches_target": tuple(one_hot["output_probabilities"]) == one_hot["target_probabilities"],
        "all_greedy_replays_match_target": all(
            run["new_token_ids"] == trace["target_continuation"]
            for trace in replays.values() for run in trace["runs"].values()
        ),
    }
    verification["passed"] = all(verification.values())
    return {
        "schema_version": 1,
        "scope": "Deterministic CPU teaching policies and fixed synthetic token traces. "
                 "Target score rows are evaluated sequentially. No device timing or serving claims.",
        "hand_case": hand,
        "one_hot_rejection": one_hot,
        "replay_config": {
            "prompt_token_ids": REPLAY_PROMPT, "input_tokens": len(REPLAY_PROMPT),
            "output_budget": len(REPEATED), "ngram_min": NGRAM_MIN, "ngram_max": NGRAM_MAX,
            "proposal_cap": DRAFT_CAP, "suffix_min_support": MIN_SUPPORT,
            "suffix_min_confidence": MIN_CONFIDENCE,
        },
        "replays": replays,
        "verification": verification,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    print(f"Prompt lookup report: {args.output}")
    return 0 if report["verification"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
