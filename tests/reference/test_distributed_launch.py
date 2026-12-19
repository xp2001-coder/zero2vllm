import unittest

from scripts.experiments.lesson1110 import run_lab
from zero2vllm.reference.distributed_launch import diagnose, simulate


class DistributedLaunchTests(unittest.TestCase):
    def test_default_cases_and_reproducibility(self):
        result = run_lab()
        self.assertEqual(result, run_lab())
        self.assertEqual(result["tp_groups"], [[0, 1], [2, 3]])
        actual = {k: v["diagnosis"]["finding"] for k, v in result["cases"].items()}
        self.assertEqual(actual, {
            "ok": "passed", "capacity": "insufficient_slots",
            "split": "different_endpoints", "exit": "worker_exited",
            "mismatch": "signature_mismatch", "transport": "link_error_reported",
            "stall": "completion_unconfirmed", "delay": "missing_entry",
        })

    def test_two_rounds_have_exact_members_and_values(self):
        events = simulate("ok", timeout=1)
        joins = [e for e in events if e["event"] == "join"]
        self.assertEqual([(e["rank"], e["node"], e["local_rank"]) for e in joins],
                         [(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)])
        done = [e for e in events if e["event"] == "done"]
        for seq in (0, 1):
            self.assertEqual([(e["rank"], e["result"]) for e in done if e["seq"] == seq],
                             [(0, 3), (1, 3), (2, 7), (3, 7)])
        done[-1]["result"] = 10  # world sum, incorrect in the TP subgroup
        self.assertEqual(diagnose(events), {"finding": "wrong_sum", "group": [2, 3], "seq": 1})

    def test_capacity_is_per_node_and_stops_before_join(self):
        events = simulate("capacity", target=0)
        self.assertEqual([e["available"] for e in events], [1, 3])
        self.assertTrue(all(e["event"] == "inventory" for e in events))
        self.assertEqual(diagnose(events)["nodes"], [0])
        self.assertEqual(diagnose(events[:1])["finding"], "incomplete_inventory")

    def test_split_rendezvous_never_enters_collective(self):
        events = simulate("split")
        self.assertEqual(sum(e["event"] == "join_timeout" for e in events), 4)
        self.assertNotIn("enter", [e["event"] for e in events])
        self.assertEqual(diagnose(events)["endpoints"], ["a:29501", "other:29501"])
        for e in events:
            if e["event"] == "join":
                e["endpoint"] = "a:29501"
        self.assertEqual(diagnose(events)["finding"], "join_incomplete")

    def test_wrong_or_duplicate_rank(self):
        events = simulate()
        joins = [e for e in events if e["event"] == "join"]
        joins[3]["local_rank"] = 0
        self.assertEqual(diagnose(events), {"finding": "mapping_mismatch", "rank": 3})
        joins[3]["rank"] = 2
        self.assertEqual(diagnose(events)["finding"], "rank_inventory_mismatch")

    def test_timeout_reporter_and_exited_worker_differ(self):
        for target in range(4):
            events = simulate("exit", target=target)
            waiters = [e["rank"] for e in events if e["event"] == "timeout"]
            peer = target + 1 if target % 2 == 0 else target - 1
            self.assertEqual(waiters, [peer])
            self.assertEqual(diagnose(events), {
                "finding": "worker_exited", "group": sorted([target, peer]),
                "seq": 1, "ranks": [target],
            })
            censored = [e for e in events if e["event"] != "worker_exit"]
            self.assertEqual(diagnose(censored)["finding"], "missing_entry")
            self.assertEqual(censored, simulate("delay", target=target))

    def test_evidence_differs_when_link_error_is_lost(self):
        events = simulate("transport")
        self.assertEqual(diagnose(events)["ranks"], [3])
        censored = [e for e in events if e["event"] != "link_error"]
        self.assertEqual(diagnose(censored)["finding"], "completion_unconfirmed")

    def test_signature_and_duplicate_entry(self):
        events = simulate("mismatch", target=0)
        self.assertEqual(diagnose(events), {
            "finding": "signature_mismatch", "group": [0, 1], "seq": 1,
        })
        entry = next(e for e in events if e["event"] == "enter" and e["seq"] == 1)
        self.assertEqual(entry["count"], 2)
        self.assertEqual(diagnose(events + [entry])["finding"], "duplicate_entry")
        for field, value in (("op", "max"), ("dtype", "float32")):
            changed = simulate()
            first = next(e for e in changed if e["event"] == "enter")
            first[field] = value
            self.assertEqual(diagnose(changed)["finding"], "signature_mismatch")

    def test_delay_sweep_including_deadline(self):
        for timeout in range(1, 8):
            for delay in range(9):
                events = simulate("delay", timeout=timeout, delay=delay)
                expected = ("passed" if delay < timeout else
                            "completion_unconfirmed" if delay == timeout else "missing_entry")
                self.assertEqual(diagnose(events)["finding"], expected)
                ticks = [e["tick"] for e in events]
                self.assertEqual(ticks, sorted(ticks))

    def test_longer_timeout_does_not_fix_broken_contracts(self):
        for case in ("capacity", "split", "exit", "mismatch", "transport", "stall"):
            self.assertEqual(diagnose(simulate(case)), diagnose(simulate(case, timeout=100)))

    def test_invalid_inputs(self):
        for kwargs in (dict(timeout=0), dict(delay=-1), dict(target=4), dict(case="unknown"),
                       dict(target=True), dict(delay=2.5), dict(timeout=True)):
            with self.assertRaises(ValueError):
                run_lab(**kwargs)
