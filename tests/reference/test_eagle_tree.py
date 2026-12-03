import unittest

from scripts.experiments.lesson1004 import B, E, F, NODES, PREFIX, next_token, run_lab
from zero2vllm.reference.eagle_tree import DraftNode, tree_layout, verify_tree_greedy


class EagleTreeTests(unittest.TestCase):
    def test_positions_follow_depth_and_mask_hides_siblings(self):
        layout = tree_layout(NODES, len(PREFIX))
        self.assertEqual(layout.paths, ((0,), (1,), (0, 2), (0, 3), (1, 4)))
        self.assertEqual(layout.position_ids, (2, 2, 3, 3, 3))
        self.assertEqual(layout.attention_mask[2], (True, True, True, False, True, False, False))
        self.assertEqual(layout.attention_mask[4], (True, True, False, True, False, False, True))
        for row, path in enumerate(layout.paths):
            draft_columns = layout.attention_mask[row][len(PREFIX):]
            self.assertEqual([i for i, visible in enumerate(draft_columns) if visible], list(path))

    def test_greedy_commit_is_the_target_path(self):
        report = run_lab()
        self.assertTrue(report["passed"])
        baseline = report["target_only"]
        linear = report["linear_one_round"]
        tree = report["tree_one_round"]["trace"]
        self.assertEqual(baseline["output_ids"], [B, E, F])
        self.assertEqual((linear["target_score_rows"], linear["trace"]["new_token_ids"]), (3, [B]))
        self.assertEqual(linear["trace"]["accepted_draft_tokens"], 0)
        self.assertEqual((tree["target_score_rows"], tree["output_ids"]), (6, [B, E, F]))
        self.assertEqual((tree["accepted_rows"], tree["extra_kind"]), ([1, 4], "bonus"))
        counterexample = report["ordinary_causal_counterexample"]
        self.assertEqual(counterexample["tree_context_ids"], PREFIX + (B, E))
        self.assertEqual(counterexample["tree_next_id"], F)
        self.assertNotEqual(counterexample["ordinary_causal_next_id"], F)

    def test_budget_and_eos_do_not_commit_extra_candidates(self):
        limited = verify_tree_greedy(next_token, NODES, prefix=PREFIX, max_tokens=1)
        self.assertEqual((limited["output_ids"], limited["accepted_rows"]), ([B], [1]))
        self.assertEqual(limited["finish_reason"], "length")
        self.assertIsNone(limited["extra_token_id"])
        eos = verify_tree_greedy(next_token, NODES, prefix=PREFIX, eos_token_id=E)
        self.assertEqual((eos["output_ids"], eos["accepted_rows"]), ([B, E], [1, 4]))
        self.assertEqual(eos["finish_reason"], "eos")
        self.assertIsNone(eos["extra_token_id"])
        empty = verify_tree_greedy(lambda _: self.fail("unexpected score"), NODES, max_tokens=0)
        self.assertEqual((empty["target_score_rows"], empty["output_ids"]), (0, []))

    def test_missing_child_corrects_and_leaf_supplies_bonus(self):
        results = verify_tree_greedy(
            lambda ctx: 0 if not ctx else 2, [DraftNode(0, None), DraftNode(1, 0)]
        )
        self.assertEqual((results["output_ids"], results["accepted_rows"]), ([0, 2], [0]))
        self.assertEqual(results["extra_kind"], "correction")
        empty_tree = verify_tree_greedy(lambda _: 2, [])
        self.assertEqual((empty_tree["extra_kind"], empty_tree["output_ids"]), ("target_only", [2]))

    def test_tree_rows_require_topological_parents_and_unique_siblings(self):
        for nodes in (
            [DraftNode(1, 0)],
            [DraftNode(1, -1)],
            [DraftNode(1, None), DraftNode(2, True)],
            [DraftNode(1, None), DraftNode(1, None)],
            [DraftNode(-1, None)],
        ):
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                tree_layout(nodes, 0)
        repeated_token = [DraftNode(1, None), DraftNode(2, None), DraftNode(1, 1)]
        self.assertEqual(tree_layout(repeated_token, 0).paths[-1], (1, 2))
        with self.assertRaises(ValueError):
            tree_layout([], -1)


if __name__ == "__main__":
    unittest.main()
