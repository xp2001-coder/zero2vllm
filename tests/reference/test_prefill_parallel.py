import unittest

from scripts.experiments.lesson1106 import run_lab
from zero2vllm.reference.prefill_parallel import cache_slot, plan


class PrefillParallelTests(unittest.TestCase):
    def test_groups_work_and_restore(self):
        r = run_lab()
        self.assertEqual(r["world_size"], 4)
        self.assertEqual(r["pcp_groups"], [[0, 2], [1, 3]])
        self.assertEqual([a["tp_group"] for a in r["ranks"]], [[0, 1], [2, 3]])
        self.assertEqual([a["causal_pairs"] for a in r["ranks"]], [26, 26])
        self.assertEqual(r["restore_index"], [0, 1, 4, 5, 6, 7, 2, 3])
        self.assertEqual(r["one_gather"]["send_per_rank"], 64)

    def test_replicated_cache(self):
        r = plan()
        for a in r["ranks"]:
            self.assertEqual(a["slots_in_gather_order"], [30, 31, 36, 37, 12, 13, 14, 15])
        self.assertEqual(r["gathered_positions"][-1], 7)
        self.assertEqual(r["restored_positions"][-1], 9)

    def test_sharded_cache(self):
        a, b = run_lab(dcp=2)["ranks"]
        self.assertEqual(a["slots_in_gather_order"], [None, None, 12, 13, 30, 31, None, None])
        self.assertEqual(b["slots_in_gather_order"], [28, 29, None, None, None, None, 30, 31])

    def test_uneven_and_empty_tail(self):
        r = plan(tokens=7, prefix=0)
        self.assertEqual(r["gathered_positions"], [0, 1, 6, None, 2, 3, 4, 5])
        self.assertEqual(r["restore_index"], [0, 1, 4, 5, 6, 7, 2])
        self.assertIsNone(r["ranks"][0]["slots_in_gather_order"][3])
        self.assertEqual(r["one_gather"]["send_per_rank"], 64)
        self.assertFalse(plan(tokens=6)["replicated_prefill"])
        self.assertTrue(plan(tokens=6, dcp=2)["replicated_prefill"])

    def test_short_dcp_request_and_deduplication(self):
        r = run_lab(tokens=3, dcp=2, prefix=0)
        self.assertEqual(r["gathered_positions"], [0, 1, 2] * 2)
        for rank in r["ranks"]:
            self.assertEqual(rank["slots_in_gather_order"][3:], [None] * 3)
        self.assertEqual(r["restore_index"], [0, 1, 2])

    def test_single_rank(self):
        r = run_lab(pcp=1, tp=1, tokens=5)
        self.assertEqual(r["gathered_positions"], list(range(2, 7)))
        self.assertEqual(r["one_gather"]["send_per_rank"], 0)

    def test_sweep_counts_and_exact_writers(self):
        for pcp in (1, 2, 3, 4):
            for dcp in {1, pcp}:
                for n in range(1, 25):
                    r = run_lab(pcp=pcp, dcp=dcp, tokens=n, prefix=3)
                    self.assertEqual(r["restored_positions"], list(range(3, 3 + n)))
                    for j in r["restore_index"]:
                        pos = r["gathered_positions"][j]
                        owners = [i for i, a in enumerate(r["ranks"])
                                  if a["slots_in_gather_order"][j] is not None]
                        self.assertEqual(owners, list(range(pcp)) if dcp == 1 else [(pos // 2) % dcp])

    def test_block_round_trip(self):
        for degree in (1, 2, 3):
            for stripe in (1, 2, 4):
                for pos in range(8 * degree):
                    owner = (pos // stripe) % degree
                    slot = cache_slot(pos, [7, 3], 4, degree, owner, stripe)
                    page, offset = divmod(slot, 4)
                    local = [7, 3].index(page) * 4 + offset
                    restored = (local // stripe * degree + owner) * stripe + local % stripe
                    self.assertEqual(restored, pos)

    def test_invalid_layout(self):
        for kwargs in (dict(tokens=0), dict(prefix=-1), dict(pcp=0), dict(dcp=4),
                       dict(block_size=3), dict(tp=65), dict(tokens=True), dict(row_bytes=0)):
            with self.assertRaises(ValueError):
                plan(**kwargs)
        with self.assertRaises(ValueError):
            cache_slot(4, [7])
