"""Check shifted MTP inputs, greedy acceptance and state restoration on CPU."""

import argparse
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.draft_budget import summarize_generation
from zero2vllm.reference.mtp import (
    VOCAB_SIZE, draft_chain, mtp_round, one_hot, predict, replay, target_step,
)
from zero2vllm.reference.speculation import generate


DEFAULT_OUTPUT = ROOT / ".local/runs/part-10-speculation/05-mtp/summary.json"
PROMPT = [1]
K = 2
ROUNDS = 3


def target(context):
    return one_hot(predict(replay(context)))


def counterexamples(first):
    state = replay(PROMPT)
    correct = first["next_state"]
    stale = first["target_states"][-1]
    correction = first["next_anchor"]
    return {
        "wrong_shift": {
            "correct_first_id": first["draft_steps"][0]["draft_id"],
            "with_last_prompt_id": draft_chain(state, PROMPT[-1], 1)[0]["draft_id"],
        },
        "wrong_tail": {
            "pending_correction": correction,
            "restored_state": correct,
            "unrestored_state": stale,
            "next_id_after_restore": predict(target_step(correct, correction)),
            "next_id_without_restore": predict(target_step(stale, correction)),
        },
    }


def run_lab():
    state = replay(PROMPT)
    anchor = predict(state)
    output = [anchor]
    processed = PROMPT.copy()
    rounds, traces = [], []
    for _ in range(ROUNDS):
        result = mtp_round(state, anchor, K)
        trace = result.pop("verification")
        traces.append(trace)
        output.extend(trace["new_token_ids"])
        processed.extend(result["kept_inputs"])
        state, anchor = result["next_state"], result["next_anchor"]
        rounds.append({
            **result,
            "accepted": trace["accepted_draft_tokens"],
            "committed_ids": trace["new_token_ids"],
            "last_token_kind": "bonus" if trace["bonus_token_id"] is not None else "correction",
            "processed_ids": processed.copy(),
            "matches_replay": processed == PROMPT + output[:-1] and state == replay(processed),
        })

    # Exclude the initial prefill token from the three verification rounds.
    counts = summarize_generation({"rounds": traces, "new_token_ids": output[1:]})
    baseline = generate(target, prefix=PROMPT, max_new_tokens=len(output), greedy=True)
    errors = counterexamples(rounds[0])
    shift, tail = errors["wrong_shift"], errors["wrong_tail"]
    checks = {
        "same_ids_as_target_only": output == baseline["new_token_ids"],
        "states_and_visible_inputs_match_replay": all(row["matches_replay"] for row in rounds),
        "covers_partial_full_and_zero_acceptance": [row["accepted"] for row in rounds] == [1, 2, 0],
        "unreached_second_draft_excluded": counts["positions"][1]["reached"] == 2,
        "wrong_shift_changes_first_draft": shift["correct_first_id"] != shift["with_last_prompt_id"],
        "wrong_tail_changes_next_choice": tail["next_id_after_restore"] != tail["next_id_without_restore"],
    }
    return {
        "schema_version": 1,
        "scope": "Toy greedy MTP with one reused transition and a scalar state. "
                 "No model weights, KV tensors or hardware measurements.",
        "config": {"prompt_ids": PROMPT, "vocab_size": VOCAB_SIZE, "k": K, "rounds": ROUNDS},
        "target_only_ids": baseline["new_token_ids"],
        "mtp_ids": output,
        "rounds": rounds,
        "positions": counts["positions"],
        "counterexamples": errors,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_lab()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    print(f"Target only: {report['target_only_ids']}")
    print(f"MTP:         {report['mtp_ids']}")
    for row in report["positions"]:
        print(f"Position {row['position']}: accepted/proposed={row['accepted']}/{row['proposed']}, "
              f"accepted/reached={row['accepted']}/{row['reached']}")
    print(f"MTP report: {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
