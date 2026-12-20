from http.client import IncompleteRead
from unittest import TestCase
from unittest.mock import patch
from zero2vllm.reference.cuda_baseline import run_lab
from zero2vllm.reference.single_device import (
    ROOT, _request, checked_generation, online, stream_result, summary, synthetic, workload,
)


class BaselineTests(TestCase):
    def test_early_stops_preserve_raw_ids_but_not_throughput(self):
        row = {"prompt_ids": [5], "output_ids": [1, 2], "reason": "length"}
        for change in ({"output_ids": [1]}, {"reason": "stop"}, {"prompt_ids": []},
                       {"output_ids": [True, 2]}):
            result = checked_generation({**row, **change}, 2)
            self.assertIn("error", result)
            self.assertEqual(result["output_ids"], change.get("output_ids", [1, 2]))
            report = summary([result, checked_generation(row, 2)], 20)
            self.assertEqual(report["complete"], 1)
            self.assertEqual(report["complete_output_tokens_s"], 100)

    def test_no_execution(self):
        with patch("zero2vllm.reference.single_device.online", side_effect=AssertionError):
            row = run_lab()
            self.assertEqual(row["execution"]["status"], "not_run")
            self.assertFalse(row["configuration"]["configuration_complete"])
        with self.assertRaises(ValueError):
            run_lab(mode="stream")

    def test_wrong_backend(self):
        with self.assertRaises(ValueError):
            run_lab(ROOT / "configs/platforms/maca/c500.toml")

    def test_count_ids_instead_of_chunks(self):
        demo = synthetic()
        self.assertEqual(demo["summary"]["mean_first_ids_ms"], 14)
        self.assertEqual(demo["summary"]["complete_output_tokens_s"], 136.364)
        self.assertEqual(len(demo["rows"][0]["deliveries"]), 2)
        self.assertEqual(demo["rows"][0]["output_ids"], [7, 8, 9])

    def test_torn_stream_is_not_success(self):
        result = run_lab(fault="cut")["practice"]
        self.assertEqual(result["summary"]["complete"], 1)
        self.assertEqual(result["summary"]["failed"], 1)
        self.assertIn("error", result["rows"][-1])

    def test_invalid_wire(self):
        for items in [[], [(0, "[DONE]")], [(1, {"error": "bad"})],
                      [(1, {"id": "a", "choices": []})], [(0, None)], [(float("nan"), {})]]:
            with self.assertRaises(ValueError):
                stream_result(items, 1)

    def test_record_failures(self):
        config = {"serving": {"port": 8000}}
        with patch("zero2vllm.reference.single_device.http.client.HTTPConnection") as conn:
            conn.return_value.request.side_effect = IncompleteRead(b"data:")
            self.assertIn("IncompleteRead", _request(8000, workload(3, 1, 1))["error"])
            conn.return_value.close.assert_called_once()
        with patch("zero2vllm.reference.single_device._request", return_value={"error": "x"}):
            self.assertEqual(online(config, workload(1, 1, 1))["status"], "failed")

    def test_timing_scope(self):
        self.assertIsNone(summary([{"output_ids": [1, 2]}], 1)["mean_first_ids_ms"])
        with self.assertRaises(ValueError):
            summary([], 0)

    def test_limits(self):
        for args in [(0, 4, 1), (64, 1, 2), (8, True, 1), (8, 2, 0)]:
            with self.assertRaises(ValueError):
                workload(*args)
