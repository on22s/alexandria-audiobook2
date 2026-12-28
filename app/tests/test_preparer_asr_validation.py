import asyncio
import builtins
from concurrent.futures import CancelledError
from contextlib import contextmanager
import io
import math
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from hypothesis import example, given, strategies as st

import tests.hypothesis_profile  # noqa: F401 - selects the bounded profile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import alexandria_preparer_rocm_compatible as preparer
import zanoba_preparer_runtime
import zanoba_preparer_transcription


# Times are sixteenths of a second: exact as floats, and one step is more than
# the rounding tolerance (0.05 s) and less than the shortest cut word (0.1 s).
_TIME = st.integers(-3, 45) | st.just(math.nan)
# Any lists (mostly refused), and lists in order whose audio ends 0 to 8 steps
# before the last word does.
_AUDIO_AND_WORDS = st.tuples(
    st.integers(1, 40),
    st.lists(st.tuples(st.sampled_from(["w", " "]), _TIME, _TIME), max_size=6),
) | st.tuples(
    st.integers(0, 8),
    st.lists(st.integers(0, 45), min_size=2, max_size=12, unique=True).map(sorted),
).map(lambda drawn: (max(1, drawn[1][-1] - drawn[0]), [
    ("w", *pair) for pair in zip(drawn[1][-2::-2], drawn[1][::-2], strict=False)][::-1]))


class WordSegmentValidationTests(unittest.TestCase):
    def test_clean_segments_are_copied_without_mutating_input(self):
        source = [
            {"word": " hello ", "start": 0.0, "end": 0.4,
             "confidence": 0.9},
            {"word": "world", "start": 0.35, "end": 0.8},
        ]
        validated = preparer.get_validated_word_segments(source, 1.0)

        self.assertEqual("hello", validated[0]["word"])
        self.assertEqual(0.9, validated[0]["confidence"])
        self.assertEqual(" hello ", source[0]["word"])
        self.assertIsNot(source[0], validated[0])

    def test_empty_words_are_safely_discarded(self):
        validated = preparer.get_validated_word_segments([
            {"word": " ", "start": 0.0, "end": 0.1},
            {"word": "kept", "start": 0.1, "end": 0.4},
        ], 1.0)
        self.assertEqual(["kept"], [word["word"] for word in validated])

    def test_tiny_audio_boundary_excursions_are_clamped(self):
        source = [
            {"word": "first", "start": -0.01, "end": 0.2},
            {"word": "last", "start": 0.8, "end": 1.01},
        ]
        validated = preparer.get_validated_word_segments(source, 1.0)
        self.assertEqual(0.0, validated[0]["start"])
        self.assertEqual(1.0, validated[1]["end"])

    def test_zero_duration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-positive duration"):
            preparer.get_validated_word_segments(
                [{"word": "bad", "start": 0.5, "end": 0.5}], 1.0)

    def test_non_finite_timestamp_is_rejected(self):
        for bad in (math.nan, math.inf):
            with self.subTest(timestamp=bad), \
                    self.assertRaisesRegex(ValueError, "non-finite"):
                preparer.get_validated_word_segments(
                    [{"word": "bad", "start": 0.0, "end": bad}], 1.0)

    def test_materially_out_of_range_timestamp_is_rejected(self):
        # Only a last word that starts inside the audio may end after it.
        cases = {
            "last word starts at the end": [(0.1, 0.4), (1.0, 1.2)],
            "last word starts after the end": [(0.1, 0.4), (1.1, 1.2)],
            "middle word ends too late": [(0.1, 0.4), (0.8, 1.2), (0.9, 1.0)],
            "last two words end too late": [(0.1, 0.4), (0.8, 1.2), (0.9, 1.3)],
            "starts before the audio": [(-0.2, 0.4)],
            "covers more than the audio": [(-0.2, 1.2)],
            "ends before the audio": [(-0.4, -0.2)],
        }
        for name, times in cases.items():
            words = [{"word": "bad", "start": start, "end": end}
                     for start, end in times]
            with self.subTest(name), self.assertNoLogs(preparer.logger), \
                    self.assertRaisesRegex(ValueError, "outside the audio bounds"):
                preparer.get_validated_word_segments(words, 1.0)

    def test_audio_that_stops_inside_the_last_word_is_used(self):
        # Issue #3896: one late end refused the whole transcript.
        source = [{"word": "first", "start": 0.1, "end": 0.4},
                  {"word": "secret", "start": 0.7, "end": 1.58, "confidence": 0.9},
                  {"word": " ", "start": 1.6, "end": 1.7}]
        with self.assertLogs(preparer.logger, "WARNING") as logs:
            validated = preparer.get_validated_word_segments(source, 1.0)
        self.assertEqual([
            {"word": "first", "start": 0.1, "end": 0.4},
            {"word": "secret", "start": 0.7, "end": 1.0, "confidence": 0.9},
        ], validated)
        self.assertEqual(1.58, source[1]["end"])
        self.assertEqual(1, len(logs.output))
        self.assertIn("0.58s before the word ends", logs.output[0])
        self.assertIn("kept up to the end of the audio", logs.output[0])
        self.assertNotIn("secret", logs.output[0])

    def test_rest_of_a_cut_word_that_is_too_short_is_left_out(self):
        source = [{"word": "first", "start": 0.1, "end": 0.4},
                  {"word": "cut", "start": 0.95, "end": 1.3}]
        with self.assertLogs(preparer.logger, "WARNING") as logs:
            validated = preparer.get_validated_word_segments(source, 1.0)
        self.assertEqual(source[:1], validated)
        self.assertEqual(1, len(logs.output))
        self.assertIn("left out", logs.output[0])

    def test_cut_last_word_keeps_every_other_refusal(self):
        with self.assertRaisesRegex(ValueError, "no usable word"):
            preparer.get_validated_word_segments(
                [{"word": "cut", "start": 0.95, "end": 1.3}], 1.0)
        with self.assertRaisesRegex(ValueError, "starts before"):
            preparer.get_validated_word_segments([
                {"word": "first", "start": 0.97, "end": 0.99},
                {"word": "cut", "start": 0.95, "end": 1.3}], 1.0)

    @given(_AUDIO_AND_WORDS)
    @example((16, [("w", 1, 4), ("w", 7, 25)]))
    @example((16, [("w", 1, 4), ("w", 15, 25)]))
    def test_kept_words_lie_inside_the_audio_and_nothing_else_changes(
            self, case):
        audio, rows = case
        audio /= 16
        source = [{"word": word, "n": n, "start": start / 16, "end": end / 16}
                  for n, (word, start, end) in enumerate(rows)]
        before = repr(source)
        with patch.object(preparer.logger, "warning") as warning:
            try:
                validated = preparer.get_validated_word_segments(source, audio)
            except ValueError:
                validated = None
        self.assertEqual(before, repr(source))

        expected = [dict(row) for row in source if row["word"].strip()]
        cut = bool(expected) and expected[-1]["end"] > audio
        if cut:
            expected[-1]["end"] = audio
        starts = [row["start"] for row in expected]
        ends = [row["end"] for row in expected]
        accepted = starts == sorted(starts) and ends == sorted(ends) and all(
            0 <= start < end <= audio for start, end in zip(starts, ends, strict=True))
        if accepted and cut and audio - starts[-1] < 0.1:
            expected.pop()
        self.assertEqual(expected if accepted and expected else None, validated)
        self.assertEqual(int(cut and validated is not None), warning.call_count)

    def test_backward_timeline_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "starts before"):
            preparer.get_validated_word_segments([
                {"word": "first", "start": 0.4, "end": 0.8},
                {"word": "second", "start": 0.3, "end": 0.9},
            ], 1.0)

    def test_invalid_primary_result_uses_existing_fallback(self):
        audio = np.zeros(16000, dtype=np.float32)
        invalid = [{"word": "bad", "start": 0.5, "end": 0.5}]
        valid = [{"word": "good", "start": 0.1, "end": 0.4}]

        with patch.object(zanoba_preparer_runtime, "TRANSFORMERS_WHISPER_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPERX_AVAILABLE", True), \
                patch.object(zanoba_preparer_transcription, "transcribe_with_wav2vec2",
                             return_value=(invalid, "en")) as primary, \
                patch.object(zanoba_preparer_transcription, "transcribe_with_whisper_cpp",
                             return_value=(valid, "en")) as fallback, \
                patch.object(zanoba_preparer_transcription, "transcribe_with_whisperx_cpu") as final:
            words, language = preparer.choose_and_transcribe(
                audio, "cuda", "en")

        self.assertEqual(valid, words)
        self.assertEqual("en", language)
        primary.assert_called_once()
        fallback.assert_called_once()
        final.assert_not_called()


@contextmanager
def _broken_transformers(error, message="broken native dependency"):
    """Exercise the real lazy probe even if a previous test has already loaded it."""
    real_import = builtins.__import__
    imports = []

    def broken_import(name, *args, **kwargs):
        if name == "transformers" or name.startswith("transformers."):
            imports.append(name)
            raise error(message)
        return real_import(name, *args, **kwargs)

    with patch.dict(sys.modules), patch.dict(vars(zanoba_preparer_runtime), WHISPERX_AVAILABLE=False), \
            patch.object(builtins, "__import__", broken_import):
        sys.modules.pop("_preparer_transformers_probe", None)
        vars(zanoba_preparer_runtime).pop("TRANSFORMERS_WHISPER_AVAILABLE", None)
        yield imports


class TransformersFallbackTests(unittest.TestCase):
    stop_errors = (KeyboardInterrupt, SystemExit, asyncio.CancelledError, CancelledError, InterruptedError)

    @given(st.sampled_from(("en", "EN-gb", "es", "ja-JP", "fr", "yue-HK")),
           st.sampled_from((RuntimeError, ImportError, ModuleNotFoundError, OSError, AttributeError, ValueError, TypeError)))
    @example("en", RuntimeError)
    @example("en", ImportError)
    @example("en", ModuleNotFoundError)
    @example("en", OSError)
    @example("es", RuntimeError)
    def test_broken_pipeline_leaves_whisper_cpp_usable(self, language, error):
        segment = {"word": "ok", "start": 0.1, "end": 0.4}
        with _broken_transformers(error) as imports, \
                patch.object(zanoba_preparer_transcription, "get_whisper_cpp_model", return_value="model.bin"), \
                patch.object(zanoba_preparer_transcription, "transcribe_with_wav2vec2") as primary, \
                patch.object(zanoba_preparer_transcription, "transcribe_with_whisper_cpp",
                             return_value=([segment], language)) as fallback, \
                self.assertLogs(preparer.logger, "INFO") as logs:
            result = preparer.choose_and_transcribe(np.zeros(16000), "cpu", language)
        self.assertEqual(([segment], language), result)
        primary.assert_not_called()
        fallback.assert_called_once()
        self.assertEqual(language, fallback.call_args.args[1])
        if language in ("en", "EN-gb"):
            self.assertEqual(["transformers"], imports)
            cause = f"{error.__name__}: broken native dependency"
            self.assertTrue(any(r.levelname == "WARNING" and "Transformers" in r.getMessage()
                                and cause in r.getMessage() for r in logs.records), logs.output)
        else:
            self.assertEqual([], imports)

    def test_english_preflight_accepts_whisper_cpp_with_a_broken_pipeline(self):
        with _broken_transformers(RuntimeError) as imports, \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True):
            self.assertIsNone(preparer.get_missing_speech_model_message("en"))
        self.assertEqual([], imports)

    def test_multilingual_preflight_checks_codes_without_importing_transformers(self):
        with _broken_transformers(RuntimeError) as imports, \
                patch.object(zanoba_preparer_transcription, "_get_multilingual_runtime", return_value={"available": True}):
            self.assertIsNone(preparer.get_missing_speech_model_message("es"))
            self.assertIsNone(preparer.get_missing_speech_model_message("ja-JP"))
            self.assertIn("language code 'xx'", preparer.get_missing_speech_model_message("xx"))
        self.assertEqual([], imports)

    def test_broken_pipeline_without_fallback_still_explains_how_to_install_a_model(self):
        with _broken_transformers(RuntimeError) as imports, \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", False):
            with self.assertLogs(preparer.logger, "WARNING") as warnings:
                message = preparer.get_missing_speech_model_message("en")
            self.assertIn("Reinstall", message)
            self.assertIn("RuntimeError", "\n".join(warnings.output))
            self.assertEqual(["transformers"], imports)
            with self.assertLogs(preparer.logger, "CRITICAL") as logs, self.assertRaises(SystemExit) as stopped:
                preparer.choose_and_transcribe(np.zeros(16000), "cpu", "en")
        self.assertEqual(["transformers", "transformers"], imports)
        self.assertEqual(1, stopped.exception.code)
        self.assertIn("Reinstall", "\n".join(logs.output))

    def test_missing_backends_warn_with_the_pipeline_import_cause_even_when_cached(self):
        for error in (ImportError, ModuleNotFoundError):
            with self.subTest(error=error), _broken_transformers(error, "synthetic broken pipeline") as imports, \
                    patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", False):
                with self.assertLogs(preparer.logger, "WARNING") as preflight:
                    self.assertIn("Reinstall", preparer.get_missing_speech_model_message("en"))
                with self.assertLogs(preparer.logger, "WARNING") as selection, self.assertRaises(SystemExit) as stopped:
                    preparer.choose_and_transcribe(np.zeros(16000), "cpu", "en")
                self.assertEqual(1, stopped.exception.code)
                self.assertEqual(["transformers"], imports)
                cause = f"{error.__name__}: synthetic broken pipeline"
                for logs in (preflight, selection):
                    self.assertTrue(any(r.levelname == "WARNING" and "Transformers" in r.getMessage()
                                        and cause in r.getMessage() for r in logs.records), logs.output)

    def test_pipeline_probe_does_not_swallow_interrupts_or_cancellation(self):
        for error in self.stop_errors:
            with self.subTest(error=error), _broken_transformers(error), \
                    patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", False):
                with self.assertRaisesRegex(error, "broken native dependency"):
                    preparer.get_missing_speech_model_message("en")
                with self.assertRaisesRegex(error, "broken native dependency"):
                    preparer.choose_and_transcribe(np.zeros(16000), "cpu", "en")
            # The primary provider checks again on entry, inside the selector's fallback handler.
            with self.subTest(error=error, at="provider"), \
                    patch.object(zanoba_preparer_runtime, "_is_transformers_whisper_available",
                                 side_effect=[True, error("interrupted")]), \
                    patch.object(zanoba_preparer_transcription, "get_whisper_cpp_model", return_value="model.bin"), \
                    patch.object(zanoba_preparer_transcription, "transcribe_with_whisper_cpp") as fallback, \
                    self.assertRaisesRegex(error, "interrupted"):
                preparer.choose_and_transcribe(np.zeros(16000), "cpu", "en")
            fallback.assert_not_called()

    def test_whisper_cpp_stop_does_not_run_whisperx(self):
        words = [{"word": "ok", "start": 0.1, "end": 0.4}]
        for error in self.stop_errors:
            stop = error("stop whisper.cpp")
            with self.subTest(error=error), _broken_transformers(RuntimeError) as imports, \
                    patch.object(zanoba_preparer_runtime, "WHISPERX_AVAILABLE", True), \
                    patch.object(zanoba_preparer_transcription, "get_whisper_cpp_model", return_value="model.bin"), \
                    patch.object(zanoba_preparer_transcription, "transcribe_with_whisper_cpp", side_effect=stop), \
                    patch.object(zanoba_preparer_transcription, "transcribe_with_whisperx_cpu",
                                 return_value=(words, "en")) as final:
                with self.assertRaises(error) as stopped:
                    preparer.choose_and_transcribe(np.zeros(16000), "cpu", "en")
                self.assertIs(stop, stopped.exception)
                self.assertEqual(["transformers"], imports)
                final.assert_not_called()

    def test_whisperx_stop_propagates_instead_of_exiting(self):
        for error in self.stop_errors:
            stop = error("stop WhisperX")
            with self.subTest(error=error), _broken_transformers(RuntimeError) as imports, \
                    patch.object(zanoba_preparer_runtime, "WHISPERX_AVAILABLE", True), \
                    patch.object(zanoba_preparer_transcription, "get_whisper_cpp_model", return_value="model.bin"), \
                    patch.object(zanoba_preparer_transcription, "transcribe_with_whisper_cpp",
                                 side_effect=RuntimeError("model failed")) as fallback, \
                    patch.object(zanoba_preparer_transcription, "transcribe_with_whisperx_cpu", side_effect=stop):
                with self.assertRaises(error) as stopped:
                    preparer.choose_and_transcribe(np.zeros(16000), "cpu", "en")
                self.assertIs(stop, stopped.exception)
                self.assertEqual(["transformers"], imports)
                fallback.assert_called_once()


class WhisperCppTests(unittest.TestCase):
    def test_zero_duration_words_are_coalesced_without_losing_text(self):
        converted = preparer.get_coalesced_whisper_cpp_segments([
            {"text": "Bring", "offsets": {"from": 100, "to": 100},
             "tokens": [{"p": 0.7}]},
            {"text": "it", "offsets": {"from": 100, "to": 400},
             "tokens": [{"p": 0.9}]},
            {"text": "home", "offsets": {"from": 400, "to": 700},
             "tokens": [{"p": 0.8}]},
            {"text": "now", "offsets": {"from": 700, "to": 700},
             "tokens": [{"p": 0.6}]},
        ])

        self.assertEqual(["Bring it", "home now"],
                         [segment["word"] for segment in converted])
        self.assertEqual((0.1, 0.4),
                         (converted[0]["start"], converted[0]["end"]))

    def test_adapter_parses_json_written_by_cli(self):
        payload = {
            "result": {"language": "en"},
            "transcription": [{
                "text": "hello",
                "offsets": {"from": 0, "to": 500},
                "tokens": [{"p": 0.75}],
            }],
        }

        def fake_start(command, **_kwargs):
            output_prefix = command[command.index("--output-file") + 1]
            Path(output_prefix + ".json").write_text(json.dumps(payload))
            return type("FakeProc", (), {
                "pid": 1, "returncode": 0, "stdout": io.StringIO(""),
                "stderr": io.StringIO(""), "poll": lambda self: 0,
                "wait": lambda self, timeout=None: 0})()

        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess",
                             side_effect=fake_start) as run:
            words, language = preparer.transcribe_with_whisper_cpp(
                np.zeros(16000, dtype=np.float32))

        self.assertEqual("en", language)
        self.assertEqual(
            [{"word": "hello", "start": 0.0, "end": 0.5}],
            words)
        command = run.call_args.args[0]
        self.assertIn("--output-json-full", command)
        self.assertIn("--split-on-word", command)

    def test_adapter_reports_cli_failure(self):
        failed = type("FakeProc", (), {
            "pid": 1, "returncode": 9, "stdout": io.StringIO(""),
            "stderr": io.StringIO("GPU failed"), "poll": lambda self: 9,
            "wait": lambda self, timeout=None: 9})()
        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess",
                             return_value=failed), \
                self.assertRaisesRegex(RuntimeError, "GPU failed"):
            preparer.transcribe_with_whisper_cpp(
                np.zeros(16000, dtype=np.float32))

    def test_english_only_model_rejects_other_languages(self):
        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.dict(os.environ, ALEXANDRIA_WHISPER_CPP_MODEL="/models/small"), \
                self.assertRaisesRegex(ValueError, "only supports English"):
            preparer.transcribe_with_whisper_cpp(
                np.zeros(16000, dtype=np.float32), "fr")

    def test_huge_int_offsets_survive_conversion_and_are_rejected_as_non_finite(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            converted = preparer.get_coalesced_whisper_cpp_segments([
                {"text": "huge",
                 "offsets": {"from": 10**400, "to": 10**400 + 1}}])
            preparer.get_validated_word_segments(converted, 1.0)

    def test_validator_rejects_huge_int_timestamps_without_overflow(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            preparer.get_validated_word_segments(
                [{"word": "bad", "start": 10**400, "end": 10**400 + 1}], 1.0)


class WhisperXImportResilienceTests(unittest.TestCase):
    def _import_preparer_with_fake_whisperx(self, asr_source: str, alignment_source: str = ""):
        root = Path(__file__).resolve().parent.parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            fake_site = Path(tmp)
            if asr_source is not None:
                pkg = fake_site / "whisperx"
                pkg.mkdir()
                (pkg / "__init__.py").write_text("", encoding="utf-8")
                (pkg / "asr.py").write_text(asr_source, encoding="utf-8")
                (pkg / "alignment.py").write_text(alignment_source, encoding="utf-8")
            probe = (
                "import io, logging, sys\n"
                f"sys.path.insert(0, {str(fake_site)!r})\n"
                f"sys.path.insert(1, {str(root)!r})\n"
                "buf = io.StringIO()\n"
                "handler = logging.StreamHandler(buf)\n"
                "handler.setLevel(logging.WARNING)\n"
                "logging.getLogger('alexandria').addHandler(handler)\n"
                "import alexandria_preparer_rocm_compatible as p\n"
                "print('AVAIL=' + str(p.WHISPERX_AVAILABLE))\n"
                "print('ASR_NONE=' + str(p.whisperx_asr is None))\n"
                "print('ALIGN_NONE=' + str(p.whisperx_alignment is None))\n"
                "print('WARN=' + buf.getvalue().strip())\n"
            )
            env = {**os.environ, "PYTHONUTF8": "1"}
            return subprocess.run(
                [sys.executable, "-c", probe],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=env, timeout=60, check=False,
            )

    def test_torchaudio_missing_set_audio_backend_marks_whisperx_unavailable_and_logs(self):
        """#4014: whisperx failing with AttributeError on torchaudio.set_audio_backend must not abort startup."""
        result = self._import_preparer_with_fake_whisperx(
            "raise AttributeError(\"module 'torchaudio' has no attribute 'set_audio_backend'\")\n"
        )
        self.assertEqual(0, result.returncode, result.stderr + result.stdout)
        self.assertIn("AVAIL=False", result.stdout)
        self.assertIn("ASR_NONE=True", result.stdout)
        self.assertIn("ALIGN_NONE=True", result.stdout)
        self.assertIn("AttributeError", result.stdout + result.stderr)
        self.assertIn("set_audio_backend", result.stdout + result.stderr)

    def test_alignment_import_runtime_error_marks_whisperx_unavailable_and_logs(self):
        """#4014: non-ImportError failure in whisperx.alignment must mark WhisperX unavailable and reset whisperx_asr."""
        result = self._import_preparer_with_fake_whisperx(
            "OK = True\n",
            "raise RuntimeError('incompatible pyannote runtime')\n",
        )
        self.assertEqual(0, result.returncode, result.stderr + result.stdout)
        self.assertIn("AVAIL=False", result.stdout)
        self.assertIn("ASR_NONE=True", result.stdout)
        self.assertIn("ALIGN_NONE=True", result.stdout)
        self.assertIn("RuntimeError", result.stdout + result.stderr)
        self.assertIn("incompatible pyannote runtime", result.stdout + result.stderr)

    def test_missing_whisperx_stays_quiet_without_warning(self):
        """#4014: simply uninstalled whisperx stays unavailable without warning noise."""
        root = Path(__file__).resolve().parent.parent.parent
        probe = (
            "import builtins, io, logging, sys\n"
            f"sys.path.insert(0, {str(root)!r})\n"
            "real_import = builtins.__import__\n"
            "def block_whisperx(name, *args, **kwargs):\n"
            "    if name == 'whisperx' or name.startswith('whisperx.'):\n"
            "        raise ModuleNotFoundError(\"No module named 'whisperx'\", name='whisperx')\n"
            "    return real_import(name, *args, **kwargs)\n"
            "builtins.__import__ = block_whisperx\n"
            "buf = io.StringIO()\n"
            "handler = logging.StreamHandler(buf)\n"
            "handler.setLevel(logging.WARNING)\n"
            "logging.getLogger('alexandria').addHandler(handler)\n"
            "import alexandria_preparer_rocm_compatible as p\n"
            "print('AVAIL=' + str(p.WHISPERX_AVAILABLE))\n"
            "print('HAS_WHISPERX_WARN=' + str('WhisperX' in buf.getvalue()))\n"
        )
        env = {**os.environ, "PYTHONUTF8": "1"}
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=60, check=False,
        )
        self.assertEqual(0, result.returncode, result.stderr + result.stdout)
        self.assertIn("AVAIL=False", result.stdout)
        self.assertIn("HAS_WHISPERX_WARN=False", result.stdout)


if __name__ == "__main__":
    unittest.main()
