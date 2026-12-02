import unittest
from types import SimpleNamespace

from zero2vllm.reference.speculation import generate, one_token_law, verify_drafts


TARGET = (
    (0.5, 0.375, 0.125),
    (0.125, 0.625, 0.25),
    (0, 0.25, 0.75),
)
DRAFT = (
    (0.75, 0.25, 0),
    (0.125, 0.75, 0.125),
)


def draws(*values):
    return SimpleNamespace(random=iter(values).__next__)


class SpeculationTests(unittest.TestCase):
    def test_one_token_mass_recovers_target_and_handles_support_edges(self):
        law = one_token_law(TARGET[0], DRAFT[0])
        self.assertEqual(law["accepted_mass"], [0.5, 0.25, 0])
        self.assertEqual(law["reject_probability"], 0.25)
        self.assertEqual(law["residual_probabilities"], [0, 0.5, 0.5])
        self.assertEqual(law["output_probabilities"], list(TARGET[0]))
        self.assertIsNone(one_token_law(TARGET[0], TARGET[0])["residual_probabilities"])
        self.assertEqual(one_token_law((1, 0), (0, 1))["reject_probability"], 1)

    def test_first_rejection_is_corrected_and_suffix_not_checked(self):
        rejected = verify_drafts([0, 1], DRAFT, TARGET, draws(0.9, 0.8))
        self.assertEqual(rejected["new_token_ids"], [2])
        self.assertEqual(rejected["rejected_position"], 0)
        self.assertEqual(rejected["unchecked_draft_tokens"], 1)
        self.assertIsNone(rejected["bonus_token_id"])
        self.assertEqual(rejected["steps"][0]["residual_probabilities"], [0, 0.5, 0.5])

        second = verify_drafts([0, 1], DRAFT, TARGET, draws(0.3, 0.95, 0.6))
        self.assertEqual(second["new_token_ids"], [0, 2])
        self.assertEqual(second["rejected_position"], 1)
        self.assertEqual(second["steps"][1]["residual_probabilities"], [0, 0, 1])

    def test_bonus_requires_all_drafts_and_room_after_them(self):
        full = verify_drafts([0, 1], DRAFT, TARGET, draws(0.3, 0.75, 0.8))
        self.assertEqual(full["new_token_ids"], [0, 1, 2])
        self.assertEqual(full["bonus_token_id"], 2)

        stopped = verify_drafts([0, 1], DRAFT, TARGET, draws(0.3, 0.75), eos_token_id=1)
        self.assertEqual(stopped["new_token_ids"], [0, 1])
        self.assertEqual(stopped["finish_reason"], "eos")
        self.assertIsNone(stopped["bonus_token_id"])
        capped = verify_drafts([0, 1], DRAFT, TARGET, draws(0.3), max_tokens=1)
        self.assertEqual(capped["new_token_ids"], [0])
        self.assertEqual(capped["finish_reason"], "length")
        self.assertEqual(capped["unchecked_draft_tokens"], 1)
        at_budget = verify_drafts([0, 1], DRAFT, TARGET, draws(0.3, 0.75), max_tokens=2)
        self.assertEqual(at_budget["new_token_ids"], [0, 1])
        self.assertEqual(at_budget["finish_reason"], "length")
        self.assertIsNone(at_budget["bonus_token_id"])

    def test_next_round_uses_committed_prefix_after_fallback(self):
        def target(context):
            if not context:
                return (0, 1, 0)
            if context == (1,):
                return (1, 0, 0)
            return (0, 0, 1)

        def draft(_context):
            return (1, 0, 0)

        result = generate(target, draft, max_new_tokens=5, draft_length=2, eos_token_id=2, greedy=True)
        baseline = generate(target, max_new_tokens=5, eos_token_id=2, greedy=True)
        self.assertEqual(result["new_token_ids"], baseline["new_token_ids"])
        self.assertEqual(result["new_token_ids"], [1, 0, 2])
        self.assertEqual([round_["rejected_position"] for round_ in result["rounds"]], [0, 1])
        self.assertEqual(result["finish_reason"], "eos")

    def test_empty_budget_and_empty_proposal_are_distinct(self):
        def unused(_context):
            self.fail("zero remaining tokens should not call a model")

        result = generate(unused, unused, max_new_tokens=0)
        self.assertEqual(result["rounds"], [])
        self.assertEqual(result["finish_reason"], "length")
        single = verify_drafts([], [], TARGET[:1], draws(0.8), max_tokens=1)
        self.assertEqual(single["new_token_ids"], [1])
        self.assertIsNone(single["bonus_token_id"])

    def test_invalid_shape_and_proposal_support_fail_before_sampling(self):
        with self.assertRaisesRegex(ValueError, r"k\+1"):
            verify_drafts([0, 1], DRAFT, TARGET[:2], draws())
        with self.assertRaisesRegex(ValueError, "support"):
            verify_drafts([2, 1], DRAFT, TARGET, draws())
        with self.assertRaisesRegex(ValueError, "sum to one"):
            one_token_law((0.5, 0.375, 0.1), DRAFT[0])


if __name__ == "__main__":
    unittest.main()
