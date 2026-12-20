import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from zero2vllm.reference.experiment_record import audit, run_lab


class RecordTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "trial"
        self.row = run_lab(13, create=self.path)

    def test_independent_replay(self):
        self.assertTrue(self.row["same_tokens"])
        self.assertEqual(self.row["saved_positions"], 12)
        self.assertEqual(run_lab(check=self.path), {
            "python_equal": True, "source_equal": True, "edited": [], "replay_diff": []})

    def test_notes_are_editable(self):
        (self.path / "notes.md").write_text("note", encoding="utf-8")
        self.assertFalse(audit(self.path)["edited"])

    def test_overwrite_rejected(self):
        with self.assertRaises(FileExistsError):
            run_lab(create=self.path)

    def test_result_drift(self):
        (self.path / "observations.jsonl").write_text("{}\n")
        self.assertEqual(audit(self.path)["replay_diff"], ["observations.jsonl"])
        self.assertEqual(audit(self.path)["edited"], ["observations.jsonl"])

    def test_source_drift(self):
        file = self.path / "manifest.json"
        obj = json.loads(file.read_text())
        obj["source_sha256"] = ""
        file.write_text(json.dumps(obj))
        self.assertFalse(audit(self.path)["source_equal"])

    def test_bad_seed(self):
        for seed in (True, -1, 2**32):
            with self.assertRaises(ValueError):
                run_lab(seed)
