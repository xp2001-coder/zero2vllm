"""Offline checks for the two lesson 10.9 readers. No vLLM or GPU required."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest


EXAMPLES = (
    Path(__file__).resolve().parents[2]
    / "docs/chapters/part-10-speculation/09-acceptance-rates-and-actual-gains/examples"
)
acceptance = runpy.run_path(str(EXAMPLES / "inspect_acceptance.py"))
runs = runpy.run_path(str(EXAMPLES / "compare_runs.py"))


class AcceptanceTests(unittest.TestCase):
    def test_four_step_example_has_three_different_denominators(self):
        data = acceptance["summarize"](acceptance["EXAMPLE"])
        self.assertEqual(data["micro"], 5 / 9)
        self.assertEqual(data["macro"], 0.525)
        self.assertEqual(data["mean_acceptance_length"], 2.25)
        self.assertEqual([p["accepted"] for p in data["positions"]], [3, 1, 1])
        third = data["positions"][2]
        self.assertEqual((third["per_round"], third["per_offered"], third["per_reached"]),
                         (1 / 4, 1 / 2, 1))

    def test_no_opportunity_differs_from_zero_acceptance(self):
        data = acceptance["summarize"]({"empty": [], "B": [(2, 0)]})
        self.assertEqual(data["per_request"], {"empty": None, "B": 0})
        self.assertIsNone(data["positions"][1]["per_reached"])
        self.assertEqual(data["positions"][1]["per_offered"], 0)
        self.assertIsNone(acceptance["summarize"]({})["mean_acceptance_length"])
        self.assertIsNone(acceptance["summarize"]({"A": [(0, 0)]})["micro"])
        with self.assertRaises(ValueError):
            acceptance["summarize"]({"B": [(1, 2)]})

    def test_recovery_probe_excludes_cancelled_and_requires_aligned_counts(self):
        row = {"metrics": {
            "num_spec_tokens": 7, "num_draft_tokens": 9, "num_accepted_draft_tokens": 3,
            "per_step_drafted": [7, 2], "per_step_accepted": [1, 2],
            "num_spec_steps": 2, "acceptance_histogram": [0, 1, 1, 0, 0, 0, 0, 0],
        }}
        report = {"mode": "async", "errors": [], "cancelled": row,
                  "completed": {"A": row, "B": row}}
        read = acceptance["from_recovery"]
        self.assertEqual(acceptance["summarize"](read(report))["accepted"], 6)
        for broken in ({"mode": "target"}, {"errors": ["mismatch"]}, {"completed": {"A": row}}):
            with self.assertRaises(ValueError):
                read({**report, **broken})
        for key, value in (("num_draft_tokens", 15), ("per_step_drafted", [7]),
                           ("per_step_accepted", [0, 3]), ("acceptance_histogram", [])):
            bad = deepcopy(report)
            bad["completed"]["B"]["metrics"][key] = value
            with self.assertRaises(ValueError):
                read(bad)


def timing(first, per_token, length=3):
    return {"ids": list(range(length)), "lag_ms": 0, "ttft_ms": first, "tpot_ms": per_token,
            "e2e_ms": first + (length - 1) * per_token}


def triplet():
    reports = []
    for mode in ("target", "fixed", "adaptive"):
        report = {
            "mode": mode, "cudagraph_mode": "FULL_DECODE_ONLY", "schedule": None,
            "workload": {"prompts": [[1], [2]], "tokens": 96, "count": 1, "qps": 2,
                         "device": "A100", "torch": "test", "vllm": "0.34.0"},
            "requests": [timing(50, 10, 96)],
        }
        if mode != "target":
            verified = 10 if mode == "adaptive" else 14
            report.update(
                mismatched_requests=[], trace_mismatch_ids={},
                diagnostic={"trace": [{"batch": 2, "k": 7, "scheduled": 14, "verified": verified}],
                            "scheduled": 14, "accepted": 8, "verified": verified,
                            "trimmed": 14 - verified},
            )
        reports.append(report)
    return reports


class PairedTests(unittest.TestCase):
    def test_joint_slo_and_arrival_window(self):
        rows = [timing(80, 15), timing(120, 10), timing(60, 30), timing(100, 20)]
        stats = runs["window_metrics"](rows, 10, 100, 20)
        self.assertEqual(stats["window_ms"], 440)
        self.assertEqual(stats["slo_pass"], 2)
        self.assertEqual(stats["slo_misses"], {"ttft_only": 1, "tpot_only": 1, "both": 0})
        self.assertAlmostEqual(stats["goodput_rps"], 2 / .44)
        self.assertAlmostEqual(stats["output_tps"], 12 / .44)
        rows[-1] = timing(105, 17.5)
        delayed = runs["window_metrics"](rows, 10, 100, 20)
        self.assertEqual(delayed["output_tps"], stats["output_tps"])
        self.assertEqual(delayed["goodput_rps"], stats["goodput_rps"] / 2)
        rows[0] = timing(600, 10)
        self.assertEqual(runs["window_metrics"](rows, 10, 100, 20)["window_ms"], 620)
        rows[0]["tpot_ms"] = 11
        with self.assertRaises(ValueError):
            runs["window_metrics"](rows, 10, 100, 20)

    def test_trimmed_diagnostic_and_zero_baseline(self):
        reports = triplet()
        reports[0]["requests"] = [timing(150, 10, 96)]
        result = runs["compare_trial"](*reports, 100, 20)
        self.assertIsNone(result["fixed"]["goodput_ratio"])
        self.assertEqual(result["fixed"]["goodput_delta_rps"], 1)
        self.assertEqual(result["adaptive"]["diagnostic"]["accepted_per_verified"], 8 / 10)
        self.assertEqual(result["adaptive"]["diagnostic"]["accepted_per_scheduled"], 8 / 14)
        with self.assertRaises(ValueError):
            runs["diagnostic_metrics"]("fixed", reports[2]["diagnostic"])

    def test_bad_id_trace_or_workload_blocks_comparison(self):
        for field in ("ids", "workload", "trace_mismatch_ids", "diagnostic"):
            reports = triplet()
            bad = reports[-1]
            if field == "ids":
                bad["requests"][0]["ids"][7] = 99
            elif field == "workload":
                bad[field]["qps"] = 42
            elif field == "diagnostic":
                bad[field]["verified"] += 1
            else:
                bad[field] = {"0": 4}
            with self.subTest(field=field), self.assertRaises(ValueError):
                runs["compare_trial"](*reports, 100, 20)

    def test_median_of_ratios_keeps_the_pairing(self):
        with TemporaryDirectory() as tmp:
            dirs = []
            for i, (target_time, fixed_time) in enumerate(((1, 1), (2, 1), (10, 5))):
                folder = Path(tmp) / str(i)
                folder.mkdir()
                dirs.append(folder)
                target, fixed, adaptive = triplet()
                for report, factor in ((target, target_time), (fixed, fixed_time), (adaptive, 1)):
                    report["requests"] = [timing(50 * factor, 10 * factor, 96)]
                    (folder / f"{report['mode']}-2.json").write_text(json.dumps(report), encoding="utf8")
            data = runs["compare_runs"](dirs, [2], 100, 20)["by_qps"]["2"]
            self.assertEqual(data["paired_median"]["fixed"]["output_speedup"], 2)
            self.assertEqual(data["paired_median"]["adaptive_vs_fixed"]["output_speedup"], 1)
            self.assertEqual(data["trials"][2]["adaptive"]["vs_fixed"]["output_speedup"], 5)
            self.assertEqual(len(data["trials"]), 3)
            self.assertIsNone(data["paired_median"]["fixed"]["goodput_ratio"])
            with self.assertRaises(ValueError):
                runs["compare_runs"](dirs * 2, [2], 100, 20)
