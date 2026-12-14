"""Check single-device lesson arguments and metric math without loading a model."""

from pathlib import Path
import ast
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


PART = Path(__file__).resolve().parents[2] / "docs/chapters/part-10-speculation"
EAGLE = PART / "04-eagle-and-eagle3/examples/run_vllm_eagle3.py"
MTP = PART / "05-mtp-and-native-multi-token-prediction/examples/run_vllm_mtp.py"
PARALLEL = PART / "06-other-draft-methods-and-parallel-proposals/examples"


class ProbeTests(unittest.TestCase):
    def test_detailed_metrics_require_speculation(self):
        # vLLM 0.34.0 rejects per-request metrics with speculative_config=None.
        cuda = SimpleNamespace(device_count=lambda: 1, get_device_name=lambda _: "A100")
        engine = Mock(side_effect=StopIteration)
        vllm = SimpleNamespace(__version__="0.34.0", LLM=engine, SamplingParams=dict)
        with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda), vllm=vllm):
            for path, entry, method, depths in (
                (EAGLE, "benchmark", "eagle3", (0, 1, 2)),
                (MTP, "measure", "mtp", (0, 1, 2)),
                (PARALLEL / "run_vllm_dspark.py", "measure", "dspark", (0, 7)),
            ):
                run = runpy.run_path(str(path))[entry]
                for k in depths:
                    with self.subTest(method=method, k=k):
                        engine.reset_mock()
                        with self.assertRaises(StopIteration):
                            run(SimpleNamespace(target=PART, draft=PART, k=k))
                        engine.assert_called_once()
                        options = engine.call_args.kwargs
                        self.assertEqual(options["per_request_spec_decode_metrics"],
                                         "detailed" if k else "none")
                        spec = options["speculative_config"]
                        if k:
                            self.assertEqual(spec["num_speculative_tokens"], k)
                            self.assertEqual(spec["method"], method)
                            if method == "dspark":
                                self.assertFalse(spec["enable_adaptive_verification"])
                                self.assertEqual(spec["draft_sample_method"], "greedy")
                        else:
                            self.assertIsNone(spec)

    def test_checkpoint_converter_and_runner_names_are_independent(self):
        probe = runpy.run_path(str(PARALLEL / "inspect_methods.py"))
        module = ast.parse(
            "Alias = Literal['dspark']\n"
            "SpeculativeMethod = Literal[Alias, 'dflash']\n"
            "_CONFIG_BY_METHOD: dict[str, str] = {'dflash': _builtin('dflash.config', 'Draft')}\n"
            "@register_speculator('dflash2')\n"
            "def convert(config): pass\n"
        )
        self.assertEqual(probe["method_names"](module), ["dflash", "dspark"])
        self.assertEqual(probe["converter_names"](module), ["dflash2"])
        self.assertEqual(probe["runner_configs"](module), {"dflash": "dflash.config.Draft"})
        with self.assertRaises(ValueError):
            probe["method_names"](ast.parse("SpeculativeMethod = Literal[Missing]"))
        with self.assertRaises(ValueError):
            probe["runner_configs"](ast.parse("_CONFIG_BY_METHOD = make_registry()"))

    def test_short_proposal_and_rejected_prefix_have_different_denominators(self):
        positions = runpy.run_path(str(MTP))["positions"]
        counts = {
            "num_spec_steps": 4, "num_spec_tokens": 2,
            "per_step_drafted": [2, 2, 2, 1], "per_step_accepted": [1, 2, 0, 1],
            "num_draft_tokens": 7, "num_accepted_draft_tokens": 4,
        }
        second = positions(counts, 2)[1]
        self.assertEqual((second["proposed"], second["reached"], second["accepted"]), (3, 2, 1))
        self.assertEqual(second["accepted_per_proposed"], 1 / 3)
        self.assertEqual(second["accepted_per_reached"], 1 / 2)
        never = dict(counts, per_step_accepted=[0] * 4, num_accepted_draft_tokens=0)
        self.assertIsNone(positions(never, 2)[1]["accepted_per_reached"])
        with self.assertRaises(ValueError):
            positions(dict(counts, num_draft_tokens=8), 2)
