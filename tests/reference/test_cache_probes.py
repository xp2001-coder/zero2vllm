"""Offline tests for the lesson 10.8 layout exercise and cancellation probe."""

from copy import deepcopy
from itertools import product
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


EXAMPLES = (
    Path(__file__).resolve().parents[2]
    / "docs/chapters/part-10-speculation/08-speculation-caching-and-execution-combinations/examples"
)
slots = runpy.run_path(str(EXAMPLES / "trace_slots.py"))
probe = runpy.run_path(str(EXAMPLES / "check_cache_recovery.py"))


class SlotTests(unittest.TestCase):
    def test_equal_capacity_does_not_preserve_ownership(self):
        left, right = slots["layout"]((4, 2)), slots["layout"]((2, 4))
        self.assertEqual(left["boundaries"], [0, 4, 6])
        self.assertEqual(right["boundaries"], [0, 2, 6])
        self.assertEqual(left["slots"], [10, 11, 36, 37, 30, 31, -1, -1])
        self.assertEqual(right["slots"], [10, 11, 30, 31, 12, 13, -1, -1])
        self.assertEqual(slots["conflicts"](right, left["slots"]), [2, 3, 4, 5])
        self.assertEqual(slots["conflicts"](right, right["slots"]), [])

    def test_padding_and_invalid_pages(self):
        for widths in product(range(1, 5), repeat=2):
            result = slots["layout"](widths)
            self.assertEqual(result["slots"].count(-1), 8 - sum(widths))
        for widths in [(4, 5), (1, 0), (3,)]:
            with self.assertRaises(ValueError):
                slots["layout"](widths)
        with self.assertRaises(ValueError):
            slots["slot"]((4, 0), 4)

    def test_sharded_slots_have_one_owner_and_dense_local_indices(self):
        for ranks, stripe in product((1, 2, 4), (1, 2, 4)):
            counts = [0] * ranks
            for pos in range(32):
                mapped = [slots["local_position"](pos, ranks=ranks, rank=r, interleave=stripe)
                          for r in range(ranks)]
                owner = (pos // stripe) % ranks
                self.assertEqual(mapped.count(None), ranks - 1)
                self.assertEqual(mapped[owner], counts[owner])
                counts[owner] += 1
        with self.assertRaises(ValueError):
            slots["local_position"](8, ranks=2, rank=0, interleave=3)


class RecoveryProbeTests(unittest.TestCase):
    def test_each_arm_enables_one_more_feature(self):
        for i, mode in enumerate(("target", "spec", "apc", "graph", "async")):
            opts = probe["options"](mode, EXAMPLES)
            self.assertEqual(opts["enable_prefix_caching"], i >= 2)
            self.assertEqual(opts["enforce_eager"], i < 3)
            self.assertEqual(opts["async_scheduling"], i == 4)
            self.assertEqual(opts["per_request_spec_decode_metrics"], "detailed" if i else "none")
            if i:
                self.assertFalse(opts["speculative_config"]["enable_adaptive_verification"])
                self.assertEqual(opts["speculative_config"]["num_speculative_tokens"], 7)
            else:
                self.assertIsNone(opts["speculative_config"])

    def test_abort_matches_internal_queue_but_uses_external_id(self):
        engine = Mock()
        engine.add_request.return_value = "internal-A"
        engine.engine_core.engine_core.batch_queue = [
            (None, SimpleNamespace(num_scheduled_tokens={key: 8}), None)
            for key in ("internal-B", "internal-A")
        ]
        engine.has_unfinished_requests.return_value = False
        engine.step.side_effect = [
            [SimpleNamespace(request_id="A-old", outputs=[SimpleNamespace(token_ids=list(range(n)))],
                             finished=False)] for n in (7, 11)
        ]
        row = probe["run_request"](engine, {}, "A-old", [1, 2], cancel=True)
        engine.abort_request.assert_called_once_with(["A-old"])
        self.assertEqual(row["pending_batches"], 1)
        self.assertEqual(row["ids"], list(range(11)))

    def test_report_needs_coverage_as_well_as_matching_ids(self):
        workload = {"prompts": {"A": [0] * 80 + [1], "B": [0] * 80 + [2]}}
        items = {
            key: {"ids": [i] * 96, "cached": 0, "finish": "length", "stop": None, "metrics": {}}
            for i, key in enumerate(("A", "B"))
        }
        target = {"mode": "target", "workload": workload, "completed": items,
                  "errors": [], "graph_rows": []}
        validate = probe["errors_for_run"]
        self.assertEqual(validate("target", target, None), [])
        report = deepcopy(target)
        report.update(mode="async", cancelled={"ids": [0] * 9, "pending_batches": 1},
                      graph_rows=[8, 8])
        for row in report["completed"].values():
            row.update(cached=64, metrics={"per_step_drafted": [7, 7], "per_step_accepted": [2, 7]})
        self.assertEqual(validate("async", report, target), [])
        for case in ("no_pending", "no_replay", "wrong_id", "bad_hit", "no_resume"):
            with self.subTest(case=case):
                bad = deepcopy(report)
                if case == "no_pending":
                    bad["cancelled"]["pending_batches"] = 0
                elif case == "no_replay":
                    bad["graph_rows"] = []
                elif case == "wrong_id":
                    bad["completed"]["A"]["ids"][8] = 42
                elif case == "bad_hit":
                    bad["completed"]["B"]["cached"] = 81
                else:
                    for row in bad["completed"].values():
                        row["metrics"]["per_step_accepted"] = [7, 1]
                self.assertTrue(validate("async", bad, target))

    def test_first_difference_includes_truncation(self):
        self.assertEqual(probe["first_difference"]([1, 2], [1]), 1)
        self.assertEqual(probe["first_difference"]([1, 2], [2, 2]), 0)
        self.assertIsNone(probe["first_difference"]([1, 2], [1, 2]))


if __name__ == "__main__":
    unittest.main()
