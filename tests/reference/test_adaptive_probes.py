"""Check the lesson 10.7 budget examples and GPU diagnostics without a GPU."""

from itertools import product
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from zero2vllm.reference.adaptive_verification import prefix_scores


EXAMPLES = (
    Path(__file__).resolve().parents[2]
    / "docs/chapters/part-10-speculation/07-dynamic-speculation-and-adaptive-verification/examples"
)
budget = runpy.run_path(str(EXAMPLES / "budget.py"))
probe = runpy.run_path(str(EXAMPLES / "measure_adaptive.py"))


class BudgetTests(unittest.TestCase):
    def test_step_cost_can_dip_then_recover(self):
        estimates = budget["ESTIMATES"]
        table = budget["budget_table"](estimates, [8, 10, 10, 12, 12, 16, 16])
        self.assertGreater(table[2][-1], table[3][-1])
        self.assertEqual(max(table, key=lambda row: row[-1])[0], 4)
        self.assertAlmostEqual(table[4][1], 4.58)
        slow = budget["budget_table"](estimates, [8, 10, 10, 14, 14, 16, 16])
        self.assertEqual(max(slow, key=lambda row: row[-1])[0], 2)
        self.assertEqual(budget["allocate"](estimates, 4), [3, 1])
        self.assertEqual(budget["allocate"](budget["UPDATED"], 4), [2, 2])

    def test_rank_against_all_feasible_prefix_pairs(self):
        for estimates in [budget["ESTIMATES"], budget["UPDATED"], ((1, 1), (1,)), ((), (0, 1))]:
            left, right = map(prefix_scores, estimates)
            for count in range(len(left) + len(right) + 1):
                a, b = budget["allocate"](estimates, count)
                self.assertEqual(a + b, count)
                optimum = max(
                    sum(left[:i]) + sum(right[:j])
                    for i, j in product(range(len(left) + 1), range(len(right) + 1))
                    if i + j == count
                )
                self.assertAlmostEqual(sum(left[:a]) + sum(right[:b]), optimum)
        self.assertEqual(budget["allocate"](((1,) * 3,) * 2, 4), [3, 1])

    def test_invalid_budget_inputs(self):
        for costs in ([1], [1, 0], [1, float("nan")]):
            with self.assertRaises(ValueError):
                budget["budget_table"](((0.4,),), costs)
        with self.assertRaises(ValueError):
            budget["allocate"](((0.5,),), 2)
        with self.assertRaises(ValueError):
            budget["ranking"](((1.1,),))


class DiagnosticTests(unittest.TestCase):
    def test_dynamic_and_adaptive_are_separate_arms(self):
        config = probe["spec_config"]
        self.assertIsNone(config("target", EXAMPLES))
        for mode in ("fixed", "dynamic", "adaptive"):
            spec = config(mode, EXAMPLES)
            self.assertEqual(spec["num_speculative_tokens"], 7)
            self.assertEqual(spec["enable_adaptive_verification"], mode == "adaptive")
            self.assertEqual(spec.get("num_speculative_tokens_per_batch_size"),
                             [[1, 4, 7], [5, 16, 3], [17, 32, 0]] if mode == "dynamic" else None)

    def test_next_draft_limit_does_not_change_current_admissions(self):
        rows = [
            {"batch": 16, "k": 3, "scheduled": 0, "verified": 0},
            {"batch": 17, "k": 0, "scheduled": 48, "verified": 48},
        ]
        counters = probe["summarize_steps"](rows, accepted=32)
        self.assertEqual(counters["draft_query_rows"], 16 * 7)
        self.assertEqual(counters["retained_slots"], 48)
        self.assertEqual(counters["verified"], 48)
        self.assertEqual(counters["trimmed"], 0)

    def test_observer_reads_total_and_restores_runner_even_on_error(self):
        batch = SimpleNamespace(num_reqs=2, num_tokens=12, num_tokens_after_padding=16,
                                num_draft_tokens=10, num_draft_tokens_per_req=[7, 7])
        scheduled = SimpleNamespace(num_spec_tokens_to_schedule=7,
                                    scheduled_spec_decode_tokens={"A": [1] * 7, "B": [2] * 7})
        prepare, propose = Mock(return_value=batch), Mock(return_value="drafts")
        runner = SimpleNamespace(prepare_inputs=prepare, speculator=SimpleNamespace(propose=propose))
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with probe["trace_steps"](runner) as steps:
                self.assertIs(runner.prepare_inputs(scheduled), batch)
                self.assertEqual(runner.speculator.propose(num_speculative_tokens=7), "drafts")
                raise RuntimeError("interrupted")
        self.assertIs(runner.prepare_inputs, prepare)
        self.assertIs(runner.speculator.propose, propose)
        self.assertEqual(steps[0]["target_rows_padded"], 16)
        self.assertEqual(probe["summarize_steps"](steps, 8)["trimmed"], 4)
        with self.assertRaises(ValueError):
            probe["summarize_steps"](steps, 11)
        with self.assertRaises(ValueError):
            probe["summarize_steps"]([{**steps[0], "verified": 15}], 8)

    def test_percentiles_follow_the_cpu_lab_convention(self):
        self.assertAlmostEqual(probe["percentile"]([8.16, 6.17], 95), 8.0605)
        self.assertEqual(probe["percentile"]([42], 99), 42)
        with self.assertRaises(ValueError):
            probe["percentile"]([], 99)


if __name__ == "__main__":
    unittest.main()
