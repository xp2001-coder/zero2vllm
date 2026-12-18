"""Collective identities, group ordering, split counts and modeled payload sizes."""

import unittest

from zero2vllm.reference.collectives import (
    all_gather, all_reduce, all_to_all, demo, exchange_budget, reduce_scatter, wire_budget,
)


OPS = (all_reduce, all_gather, reduce_scatter, all_to_all)


class CollectiveTests(unittest.TestCase):
    def test_two_rank_example(self):
        sample = demo()
        self.assertEqual(sample["group"], [4, 5])
        self.assertEqual(sample["outputs"], {
            "all_reduce": [[11, 22, 33, 44], [11, 22, 33, 44]],
            "all_gather": [[1, 2, 3, 4, 10, 20, 30, 40]] * 2,
            "reduce_scatter": [[11, 22], [33, 44]],
            "all_to_all": [[1, 2, 10, 20], [3, 4, 30, 40]],
        })
        wire = sample["wire_bytes"]
        self.assertEqual([wire[op.__name__]["send_per_rank"] for op in OPS], [8, 8, 4, 4])

    def test_gather_after_scatter_equals_sum_and_two_transposes_undo_each_other(self):
        for p in (1, 2, 3, 4, 8):
            for chunk in (0, 1, 5):
                rows = [[100 * rank - i for i in range(p * chunk)] for rank in range(p)]
                self.assertEqual(all_gather(reduce_scatter(rows)), all_reduce(rows))
                self.assertEqual(all_to_all(all_to_all(rows)), rows)

    def test_group_rank_orders_source_blocks(self):
        rows = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        self.assertEqual(all_to_all(rows)[1], [2, 5, 8])
        self.assertEqual(all_to_all(rows[::-1])[1], [8, 5, 2])
        self.assertEqual(all_gather(rows[::-1])[0][:3], [7, 8, 9])

    def test_results_do_not_alias(self):
        for op in OPS:
            rows = [[1, 2], [3, 4]]
            outputs = op(rows)
            outputs[0][0] = -1
            self.assertGreater(outputs[1][0], 0)
            self.assertEqual(rows, [[1, 2], [3, 4]])

    def test_valid_sum_can_have_no_equal_chunk_budget(self):
        rows = [[1, 2, 3], [10, 20, 30]]
        self.assertEqual(all_reduce(rows), [[11, 22, 33]] * 2)
        self.assertEqual(all_gather(rows)[1], [1, 2, 3, 10, 20, 30])
        for op in (reduce_scatter, all_to_all):
            with self.assertRaises(ValueError):
                op(rows)
        with self.assertRaises(ValueError):
            wire_budget("all_reduce", 3, 2)

    def test_reject_bad_shapes_and_noninteger_values(self):
        for op in OPS:
            for rows in ([], [[1], []], [1, 2], [[1.5]], [[True]]):
                with self.assertRaises(ValueError):
                    op(rows)

    def test_uneven_exchange_preserves_source_order_and_excludes_local_moves(self):
        counts = [[1, 3], [0, 4]]
        rows = demo()["inputs"]
        received = all_to_all(rows, counts)
        self.assertEqual(received, [[1], [2, 3, 4, 10, 20, 30, 40]])
        self.assertEqual(all_to_all(received, list(zip(*counts))), rows)
        self.assertEqual(exchange_budget(counts), {
            "send_per_rank": [6, 0], "recv_per_rank": [0, 6],
            "group_send": 6, "group_recv": 6,
        })
        self.assertEqual(all_to_all([[], [7]], [[0, 0], [1, 0]]), [[7], []])

    def test_bad_split_counts(self):
        for counts in ([[1, 1]], [[1], [0, 1]], [[-1, 3], [1, 1]], [[True, 1], [1, 1]]):
            with self.assertRaises(ValueError):
                exchange_budget(counts)
        for counts in ([[1]], [[1, 1], [0, 1]]):
            with self.assertRaises(ValueError):
                all_to_all([[1, 2], [3, 4]], counts)

    def test_payload_is_one_way_and_agrees_between_models(self):
        self.assertEqual(wire_budget("all_reduce", 4096, 4), {
            "send_per_rank": 12288, "recv_per_rank": 12288,
            "group_send": 49152, "group_recv": 49152,
        })
        for p in (1, 2, 3, 4, 8):
            ar, ag, rs, aa = [wire_budget(op.__name__, 3 * p, p, 4) for op in OPS]
            self.assertEqual(ar["send_per_rank"], ag["send_per_rank"] + rs["send_per_rank"])
            exchange = exchange_budget([[3] * p for _ in range(p)], 4)
            self.assertEqual(aa["group_send"], exchange["group_send"])
            self.assertEqual(exchange["recv_per_rank"], [aa["recv_per_rank"]] * p)

    def test_single_participant(self):
        for op in OPS:
            self.assertEqual(op([[7, 8]]), [[7, 8]])
            self.assertFalse(any(wire_budget(op.__name__, 2, 1).values()))

    def test_invalid_cost_parameters(self):
        for n, p, b in ((-2, 2, 2), (8, 0, 2), (8, True, 2), (8, 2, 0), (8.0, 2, 2)):
            with self.assertRaises(ValueError):
                wire_budget("all_reduce", n, p, b)
        with self.assertRaises(ValueError):
            wire_budget("unknown", 4, 2)
        with self.assertRaises(ValueError):
            exchange_budget([[1]], -1)


if __name__ == "__main__":
    unittest.main()
