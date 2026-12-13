"""Interpreter choices at both experiment entry points, without model loads."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import library_voice_fidelity as fidelity
from experiments import voice_drift as drift
from experiments import voice_drift_instrument_check as instrument
import voice_reference


class ExperimentInterpreterTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("ALEXANDRIA_SIBLING_PYTHON", None)

    def run_fidelity(self, *options):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "experiments").mkdir()
            (root / "experiments/voice_compare_view.py").touch()
            (root / "config.json").write_text("{}")
            argv = ["fidelity", "--work", tmp, "--out", str(root / "out.json"), *options]
            with patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path[:]), \
                    patch.object(fidelity, "APP", tmp), patch.object(fidelity, "adapter_sources", return_value=[]), \
                    patch("tts.TTSEngine"), patch("experiments.provenance.provenance", return_value={}), \
                    patch.object(fidelity, "ecapa_pairs", return_value=([], "empty")) as score, \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                fidelity.main()
            self.assertEqual(3, stopped.exception.code)
            return score.call_args.args[1]

    def run_drift(self):
        result = SimpleNamespace(returncode=0, stdout="[0.5]", stderr="")
        with patch.object(drift.subprocess, "run", return_value=result) as run:
            self.assertEqual(([0.5], None), drift.ecapa([("a.wav", "b.wav")]))
            return run.call_args.args[0][0]

    def test_running_interpreter_when_speechbrain_is_available(self):
        with patch("importlib.util.find_spec", return_value=object()):
            self.assertEqual(sys.executable, self.run_fidelity())
            self.assertEqual(sys.executable, self.run_drift())

    def test_configured_interpreter_when_speechbrain_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            configured = Path(tmp) / "configured python"
            configured.touch()
            with patch("importlib.util.find_spec", return_value=None), \
                    patch.object(instrument.core, "_load_voicelab_config",
                                 return_value={"rocm_python": str(configured)}):
                self.assertEqual(str(configured), self.run_fidelity())
                self.assertEqual(str(configured), self.run_drift())

    def test_explicit_choices_override_resolver(self):
        with tempfile.TemporaryDirectory() as tmp:
            override = Path(tmp) / "explicit interpreter"
            override.touch()
            os.environ["ALEXANDRIA_SIBLING_PYTHON"] = str(override)
            self.assertEqual(str(override), self.run_drift())
            self.assertEqual(str(override), self.run_fidelity())
            self.assertEqual("cli", self.run_fidelity("--ecapa-python", "cli"))

    def test_missing_resolver_reports_unavailable(self):
        with patch.object(voice_reference, "get_speaker_model_python", return_value=None):
            self.assertIsNone(self.run_fidelity())
            values, error = drift.ecapa([("a.wav", "b.wav")])
            self.assertIsNone(values)
            self.assertIn("speechbrain", error)

    def test_instrument_names_the_missing_prerequisite(self):
        for interpreter, expected in ((None, "interpreter"), (sys.executable, "ref_sample.wav")):
            with self.subTest(interpreter=interpreter), patch.object(sys, "argv", ["check"]), \
                    patch.object(instrument.core, "_load_voicelab_config", return_value={}), \
                    patch.object(instrument.voice_drift, "get_speaker_model_python", return_value=interpreter), \
                    patch.object(instrument.glob, "glob", return_value=[]), contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(2, instrument.main())
                self.assertIn(expected, text.getvalue())
                self.assertNotIn("sibling", text.getvalue())
