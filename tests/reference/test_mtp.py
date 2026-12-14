import unittest

from scripts.experiments.lesson1005 import run_lab
from zero2vllm.reference.mtp import (
    VOCAB_SIZE, draft_chain, mtp_round, predict, replay, target_step,
)


class MTPTests(unittest.TestCase):
    def test_shifted_token_and_reused_transition(self):
        steps = draft_chain(1, 2, 2)
        self.assertEqual(steps, [
            {"input_state": 1, "input_id": 2, "draft_state": 4, "draft_id": 0},
            {"input_state": 4, "input_id": 0, "draft_state": 4, "draft_id": 0},
        ])
        # The last prompt ID is one token too early for this state.
        self.assertEqual(draft_chain(1, 1, 1)[0]["draft_id"], 4)
        with self.assertRaises(ValueError):
            mtp_round(1, 1, 2)

    def test_rejection_restores_the_row_before_the_bad_input(self):
        result = mtp_round(1, 2, 2)
        self.assertEqual(result["target_inputs"], [2, 0, 0])
        self.assertEqual(result["target_states"], [4, 3, 1])
        self.assertEqual(result["target_choices"], [0, 4, 2])
        self.assertEqual(result["verification"]["new_token_ids"], [0, 4])
        self.assertEqual(result["kept_inputs"], [2, 0])
        self.assertEqual((result["next_state"], result["next_anchor"]), (3, 4))
        self.assertEqual(predict(target_step(3, 4)), 1)
        self.assertEqual(predict(target_step(1, 4)), 2)

    def test_full_acceptance_and_first_rejection(self):
        full = mtp_round(3, 4, 2)
        self.assertEqual(full["verification"]["bonus_token_id"], 0)
        self.assertEqual(full["kept_inputs"], [4, 1, 2])
        self.assertEqual((full["next_state"], full["next_anchor"]), (4, 0))
        rejected = mtp_round(4, 0, 2)
        self.assertEqual(rejected["verification"]["unchecked_draft_tokens"], 1)
        self.assertEqual(rejected["kept_inputs"], [0])
        self.assertEqual((rejected["next_state"], rejected["next_anchor"]), (3, 4))

    def test_three_rounds_match_target_and_separate_rate_denominators(self):
        report = run_lab()
        self.assertTrue(report["passed"])
        self.assertEqual(report["target_only_ids"], [2, 0, 4, 1, 2, 0, 4])
        self.assertEqual(report["mtp_ids"], report["target_only_ids"])
        self.assertEqual([r["accepted"] for r in report["rounds"]], [1, 2, 0])
        self.assertEqual([r["last_token_kind"] for r in report["rounds"]],
                         ["correction", "bonus", "correction"])
        first, second = report["positions"]
        self.assertEqual(first["accepted_per_proposed"], 2 / 3)
        self.assertEqual(second["accepted_per_proposed"], 1 / 3)
        self.assertEqual(second["accepted_per_reached"], 1 / 2)

    def test_every_initial_state_and_several_depths_match_target_replay(self):
        for state in range(VOCAB_SIZE):
            for k in (1, 2, 3, 4, 8):
                with self.subTest(state=state, k=k):
                    anchor = predict(state)
                    result = mtp_round(state, anchor, k)
                    self.assertEqual(len(result["target_states"]), k + 1)
                    trace = result["verification"]
                    prefix = [state, anchor]  # replay([state]) == state
                    for token in trace["new_token_ids"]:
                        self.assertEqual(token, predict(replay(prefix)))
                        prefix.append(token)
                    self.assertEqual([state] + result["kept_inputs"], prefix[:-1])
                    self.assertEqual(result["next_state"], replay(prefix[:-1]))
                    self.assertEqual(result["next_anchor"], prefix[-1])

    def test_reject_bad_ids_and_depths(self):
        for value in (False, -1, 5, 0.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    replay([value])
                with self.assertRaises(ValueError):
                    draft_chain(value, 0, 1)
                with self.assertRaises(ValueError):
                    draft_chain(0, value, 1)
        for depth in (True, 0, -1, 1.5):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                mtp_round(1, 2, depth)


if __name__ == "__main__":
    unittest.main()
