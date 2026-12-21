import unittest

from zero2vllm.reference import cache_lifecycle as lab


class CacheLifecycleTests(unittest.TestCase):

    def test_shared_prefix(self):
        events = lab.run_lab()["events"]
        self.assertEqual(events[1]["refs"]["X"], 2)
        self.assertEqual(events[4]["idle"], ["XB"])
        self.assertEqual(events[5]["evicted"], ["XB"])
        self.assertEqual(events[8]["hits"], ["X"])
        self.assertEqual(events[8]["recompute"], ["XB"])

    def test_reset_and_failure_are_atomic(self):
        pool = lab.Pool(2)
        pool.admit("A", ["X", "XA"])
        self.assertFalse(pool.reset())
        self.assertFalse(pool.admit("B", ["X", "XB"]))
        self.assertEqual(pool.refs["X"], 1)
        pool.release("A")
        self.assertEqual(pool.idle, ["XA", "X"])
        self.assertTrue(pool.reset())
        self.assertFalse(pool.refs)

    def test_reserve_hit_before_evicting(self):
        pool = lab.Pool(2)
        pool.admit("A", ["Z", "X"])
        pool.release("A")
        pool.admit("B", ["Y", "X"])
        self.assertEqual(pool.events[-1]["evicted"], ["Z"])

    def test_spare_capacity(self):
        events = lab.run_lab(4)["events"]
        self.assertNotIn("preempt", [r["action"] for r in events])
        self.assertEqual(events[-1]["refs"], {})

    def test_queue(self):
        report = lab.run_lab()["routing"]
        self.assertEqual(report["affinity"]["total_wait"], 15)
        self.assertLess(report["earliest"]["total_wait"], 15)
        self.assertEqual(lab.route("affinity", 2)["total_wait"], 0)
        self.assertEqual(lab.route("earliest", 0)["hits"], 5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            lab.run_lab(2)
        with self.assertRaises(ValueError):
            lab.route("random", 0)
