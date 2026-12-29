import json
from itertools import permutations, product
import unittest

from scripts.common import ROOT
from scripts.experiments.lesson1205 import run_lab
from zero2vllm.reference.moe_balance import BASE, REPLICAS, migration, plan, replay, slot_screen


class MoeBalanceTests(unittest.TestCase):
    def test_four_tokens_by_hand(self):
        m = migration()
        a, b = m["initial"], m["rearranged"]
        self.assertEqual(a["expert_load"], [4, 1, 3, 0])
        self.assertEqual(b["slot_experts"], [0, 3, 2, 1])
        self.assertEqual(b["slot_load"], [4, 0, 3, 1])
        self.assertEqual((a["rank_load"], b["rank_load"]), ([5, 3], [4, 4]))
        self.assertEqual((a["balancedness"], b["balancedness"]), (0.8, 1))
        self.assertEqual((a["remote_pairs"], b["remote_pairs"]), (3, 4))
        for row in (a, b):
            self.assertEqual(row["output"], [1.5, 3, 7.5, 6])

    def test_peak_and_move_tiebreak_exhaustively(self):
        def score(order):
            loads = [sum(counts[e] for e in order[start:start + 2]) for start in (0, 2)]
            moved = sum(p // 2 != e // 2 for p, e in enumerate(order))
            return max(loads), moved

        for counts in product(range(3), repeat=4):
            left, right = plan(counts)
            self.assertEqual(sorted(left + right), [0, 1, 2, 3])
            self.assertEqual(score(left + right), min(map(score, permutations(range(4)))))
        self.assertEqual(plan([0, 0, 0, 0]), BASE)

    def test_consistent_load_does_not_prove_correct_output(self):
        m = migration()
        bad = m["stale_weights"]
        self.assertEqual(bad["rank_load"], m["rearranged"]["rank_load"])
        self.assertEqual(bad["output"], [1.5, 5, 7.5, 6])
        self.assertFalse(bad["correct"])

    def test_source_local_row_order_changes_replica_selection(self):
        a, b = replay(REPLICAS), replay(REPLICAS, swapped=True)
        self.assertEqual(a["expert_load"], b["expert_load"])
        self.assertEqual(a["slot_load"], [2, 0, 2, 1, 1, 2])
        self.assertEqual(b["slot_load"], [2, 0, 1, 2, 1, 2])
        self.assertEqual(a["output"], b["output"])
        self.assertEqual(b["rank_load"], [3, 5])

    def test_exposed_cost_and_first_strict_win(self):
        m = migration()
        self.assertEqual((m["moved_mib"], m["transfer_us"], m["exposed_us"]), (16, 1000, 400))
        self.assertEqual(m["first_strict_win_if_stable"], 5)
        self.assertEqual(migration(steps=4)["net_saved_us"], 0)
        self.assertEqual(migration(steps=5)["net_saved_us"], 100)
        self.assertEqual(migration(hide_percent=0)["net_saved_us"], -400)
        self.assertEqual(migration(hide_percent=100)["exposed_us"], 200)
        self.assertEqual(migration(transfer_mib_ms=15)["transfer_us"], 1067)

    def test_hotspot_drift(self):
        m = migration(drift_after=3)
        self.assertEqual(m["drift_initial"]["expert_load"], [4, 0, 1, 3])
        self.assertEqual(m["drift_rearranged"]["rank_load"], [7, 1])
        self.assertEqual((m["stay_us"], m["move_us"]), (3500, 5100))
        self.assertEqual(migration(drift_after=0)["net_saved_us"], -2800)

    def test_communication_can_eliminate_gain(self):
        for penalty in (100, 101):
            m = migration(remote_us=penalty)
            self.assertIsNone(m["first_strict_win_if_stable"])
            self.assertEqual(m["net_saved_us"], 8 * (100 - penalty) - 400)

    def test_capacity_only(self):
        self.assertFalse(slot_screen(1)["fits"])
        self.assertEqual(slot_screen(2)["single_layer_mib"], 48)
        self.assertEqual(slot_screen(3)["margin"], 5)
        self.assertTrue(slot_screen(1, slots_per_rank=4)["fits"])

    def test_reject_inconsistent_inputs(self):
        for kw in (dict(steps=False), dict(steps=0), dict(drift_after=9),
                   dict(transfer_mib_ms=0), dict(hide_percent=101), dict(remote_us=-1)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                migration(**kw)
        for layout in (((0, 1), (1, 3)), ((0, 1, 2), (3,)), ((False, 1), (2, 3))):
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                replay(layout)
        with self.assertRaises(ValueError):
            replay(BASE, weights=REPLICAS)
        with self.assertRaises(ValueError):
            plan([1, 2, -1, 2])
        with self.assertRaises(ValueError):
            slot_screen(0)

    def test_saved_report(self):
        lesson = ROOT / "docs/chapters/part-12-moe/05-eplb-and-elastic-expert-parallelism"
        saved = json.loads((lesson / "results/cpu-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, run_lab())
