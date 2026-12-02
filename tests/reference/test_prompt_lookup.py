import unittest

from scripts.experiments.lesson1002 import HAND_HISTORY, run_lab
from zero2vllm.reference.prompt_lookup import ngram_lookup, replay_lookup, suffix_lookup


class PromptLookupTests(unittest.TestCase):
    def test_longest_match_then_rightmost_occurrence(self):
        result = ngram_lookup(HAND_HISTORY, min_match=2, max_match=2)
        self.assertEqual(result["match_starts"], [0, 4, 8])
        self.assertEqual(result["selected_start"], 8)
        self.assertEqual(result["draft_token_ids"], [4, 6, 0])

        longest = ngram_lookup([1, 2, 3, 6, 2, 3, 7, 1, 2, 3], max_proposals=1)
        self.assertEqual(longest["match_length"], 3)
        self.assertEqual(longest["selected_start"], 0)
        self.assertEqual(longest["draft_token_ids"], [6])

    def test_overlap_uses_known_tokens_and_excludes_the_query_itself(self):
        result = ngram_lookup([2, 2, 2], min_match=2, max_match=2)
        self.assertEqual(result["selected_start"], 0)
        self.assertEqual(result["draft_token_ids"], [2])
        self.assertEqual(ngram_lookup([1, 2, 3])["draft_token_ids"], [])
        self.assertEqual(ngram_lookup([2, 2, 2], max_proposals=0)["draft_token_ids"], [])

    def test_suffix_counts_reduce_to_the_chosen_branch(self):
        result = suffix_lookup(HAND_HISTORY, min_match=2, max_match=2)
        self.assertEqual(result["draft_token_ids"], [4])
        self.assertEqual(result["decisions"][0]["confidence"], 2 / 3)
        self.assertEqual(result["decisions"][1]["counts"], {5: 1, 6: 1})
        self.assertEqual(result["decisions"][1]["best_token_id"], 5)
        self.assertEqual(result["decisions"][1]["confidence"], 0.5)
        self.assertEqual(result["stop_reason"], "insufficient_support_or_confidence")

    def test_suffix_denominator_includes_occurrences_ending_at_history(self):
        result = suffix_lookup([1, 2, 1, 2, 1, 2], min_match=2, max_match=2, min_support=1)
        self.assertEqual(result["draft_token_ids"], [1, 2])
        self.assertEqual(result["decisions"][2]["active_occurrences"], 2)
        self.assertEqual(result["decisions"][2]["support"], 1)
        self.assertEqual(result["decisions"][2]["confidence"], 0.5)

    def test_lookup_outputs_and_metrics_on_paired_replay(self):
        report = run_lab()
        self.assertTrue(report["verification"]["passed"])
        for name in ("ngram", "suffix_adaptive"):
            repeated = report["replays"]["repeated"]["runs"][name]["metrics"]
            self.assertEqual((repeated["lookup_attempts"], repeated["rounds_with_proposal"]), (3, 3))
            self.assertEqual((repeated["draft_tokens"], repeated["accepted_draft_tokens"]), (9, 9))
            self.assertEqual((repeated["committed_tokens"], repeated["bonus_tokens"]), (12, 3))
            self.assertEqual(repeated["target_score_rows"], 12)

            opened = report["replays"]["open_continuation"]["runs"][name]["metrics"]
            self.assertEqual((opened["lookup_attempts"], opened["rounds_with_proposal"]), (12, 1))
            self.assertEqual((opened["draft_tokens"], opened["accepted_draft_tokens"]), (3, 0))
            self.assertEqual(opened["verified_draft_positions"], 1)
            self.assertEqual(opened["target_score_rows"], 15)
        self.assertEqual(report["one_hot_rejection"]["reject_example"]["new_token_ids"], [2])
        self.assertEqual(report["one_hot_rejection"]["accept_example"]["new_token_ids"], [0])

    def test_eos_and_zero_budget_bound_commits(self):
        result = replay_lookup(lambda context: 1, [0, 1, 2, 0],
                               vocabulary_size=3, max_new_tokens=5, eos_token_id=1,
                               proposer=lambda _, max_proposals: {"draft_token_ids": [1, 2]})
        self.assertEqual(result["new_token_ids"], [1])
        self.assertEqual(result["finish_reason"], "eos")
        self.assertEqual(result["metrics"]["draft_tokens"], 1)
        self.assertEqual(result["metrics"]["bonus_tokens"], 0)

        def unused(_):
            self.fail("zero remaining tokens should not call the target")

        result = replay_lookup(unused, [0], vocabulary_size=3, max_new_tokens=0)
        self.assertEqual(result["rounds"], [])
        self.assertIsNone(result["metrics"]["hit_rate"])

    def test_invalid_constraints_and_out_of_budget_proposals(self):
        with self.assertRaisesRegex(ValueError, "<= max_match"):
            ngram_lookup([0, 1], min_match=3, max_match=2)
        with self.assertRaisesRegex(ValueError, "min_confidence"):
            suffix_lookup([0, 1], min_confidence=float("nan"))
        with self.assertRaisesRegex(ValueError, "more tokens"):
            replay_lookup(lambda _: 0, [1], vocabulary_size=2, max_new_tokens=1,
                          proposer=lambda _, max_proposals: {"draft_token_ids": [0, 1]})


if __name__ == "__main__":
    unittest.main()
