import unittest

from zero2vllm.reference.admission_budget import Limits, ledger, pages, run_lab


class TestAdmissionBudget(unittest.TestCase):
    def test_base(self):
        rows = ledger(Limits())["rows"]
        self.assertEqual([r["issued"] for r in rows], [1, 1, 4094])
        self.assertEqual([r["new_pages"] for r in rows], [0, 1, 256])
        self.assertEqual([pages(i) for i in (0, 15, 16, 17)], [0, 1, 1, 2])

    def test_failure_is_atomic(self):
        for case in run_lab()["cases"].values():
            for r in case["rows"]:
                if r["rejected"]:
                    self.assertEqual(r["before"], r["after"])
                self.assertGreaterEqual(min(r["after"].values()), 0)

    def test_independent_limits(self):
        result = run_lab()["summary"]
        for k, reason in (("slot", "slot"), ("kv", "kv"), ("encoder", "encoder"),
                          ("length", "length"), ("full", "full_prompt")):
            self.assertEqual(result[k]["prompt_failed"], [reason])
        self.assertEqual(result["lower_issue"]["issued"][-1], 3070)

    def test_spec(self):
        run = ledger(Limits(draft=2, lookahead=2))
        self.assertEqual(run["remaining"]["scheduled"], 6)
        self.assertEqual(run["remaining"]["batched"], 0)
        self.assertEqual(run["rows"][0]["new_pages"], 1)

    def test_equal(self):
        self.assertEqual(ledger(Limits(blocks=257), encoder_cost=64)["remaining"]["blocks"], 0)
        self.assertEqual(ledger(Limits(model_len=6001))["rows"][-1]["issued"], 4094)

    def test_tiny(self):
        self.assertEqual(run_lab(budget=1)["summary"]["base"]["issued"], [1, 0, 0])
        with self.assertRaises(ValueError):
            run_lab(budget=0)
