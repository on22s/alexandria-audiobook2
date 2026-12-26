"""Known-answer controls for whisper.cpp persona reference-clip verification."""

import array
import json
import math
import os
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import generate_personas as personas
import persona_ref_check as ref_check
import tts


def write_tone_wav(path, *, leading_ms=0, tone_ms=200, trailing_ms=0, amplitude=8000):
    rate = 16000
    leading = [0] * (rate * leading_ms // 1000)
    tone = [int(amplitude * math.sin(2 * math.pi * 440 * index / rate))
            for index in range(rate * tone_ms // 1000)]
    trailing = [0] * (rate * trailing_ms // 1000)
    frames = array.array("h", leading + tone + trailing)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(frames.tobytes())
    return path


def constant_wav_bytes(path, amplitude):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(array.array("h", [amplitude] * 1600).tobytes())
    return path


class ReferenceClipVerifyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.clip = self.root / "preview.wav"
        constant_wav_bytes(self.clip, 4000)
        self.runtime = {"available": True, "binary": "whisper-cli", "model": "small.bin"}

    def test_clean_take_scores_ok_and_reports_ordered_evidence(self):
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip",
                          return_value="The lantern burns quietly.") as transcribe:
            report = ref_check.verify_reference_clip(
                self.clip, "The lantern burns quietly.", self.root, language="English")
        transcribe.assert_called_once()
        self.assertEqual("ok", report["status"])
        self.assertEqual(1.0, report["score"])
        self.assertEqual(report["expected_words"], report["matched_words"])
        self.assertEqual("The lantern burns quietly.", report["transcript"])
        self.assertEqual(ref_check.REF_MATCH_MIN, report["match_min"])
        self.assertEqual("en", report["language"])
        self.assertFalse(report["transcript_truncated"])

    def test_garbled_take_scores_review(self):
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip",
                          return_value="A wagon rolled away."):
            report = ref_check.verify_reference_clip(
                self.clip, "The lantern burns quietly.", self.root)
        self.assertEqual("review", report["status"])
        self.assertLess(report["score"], ref_check.REF_MATCH_MIN)
        self.assertGreater(report["differences"], 0)
        self.assertEqual("A wagon rolled away.", report["transcript"])

    def test_unavailable_runtime_returns_unavailable_without_transcribing(self):
        with patch.object(ref_check, "get_reference_runtime",
                          return_value=({"available": False, "binary": "x", "model": "y"}, "en")), \
             patch.object(ref_check, "transcribe_reference_clip") as transcribe:
            report = ref_check.verify_reference_clip(
                self.clip, "The lantern burns quietly.", self.root)
        transcribe.assert_not_called()
        self.assertEqual("unavailable", report["status"])
        self.assertIn("unavailable", report["reason"])
        self.assertNotIn("score", report)

    def test_verification_exception_degrades_cleanly_and_keeps_interruptions(self):
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip",
                          side_effect=RuntimeError("fixture whisper failed")):
            report = ref_check.verify_reference_clip(
                self.clip, "The lantern burns quietly.", self.root)
        self.assertEqual("unavailable", report["status"])
        self.assertIn("RuntimeError", report["reason"])
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                ref_check.verify_reference_clip(self.clip, "The lantern burns quietly.", self.root)

    def test_combining_notation_makes_comparison_explicitly_unavailable(self):
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip", return_value="word"):
            report = ref_check.verify_reference_clip(self.clip, "word" + chr(0x301), self.root)
        self.assertEqual("unavailable", report["status"])
        self.assertIn("SpeechComparisonUnavailable", report["reason"])

    def test_language_selects_multilingual_runtime_and_falls_back_for_english(self):
        calls = []

        def lookup(root, multilingual=False):
            calls.append((root, multilingual))
            return {"available": multilingual, "binary": "b", "model": "m"}

        with patch.object(ref_check.whisper_cpp_runtime, "get_whisper_cpp_runtime",
                          side_effect=lookup):
            runtime, code = ref_check.get_reference_runtime(self.root, "Russian")
            self.assertEqual("ru", code)
            self.assertTrue(runtime["available"])
            self.assertEqual([(self.root, True)], calls)
            calls.clear()
            runtime, code = ref_check.get_reference_runtime(self.root, "English")
            self.assertEqual("en", code)
            self.assertEqual([(self.root, False), (self.root, True)], calls)
            calls.clear()
            runtime, code = ref_check.get_reference_runtime(self.root, "auto")
            self.assertEqual("auto", code)
            self.assertEqual([(self.root, True)], calls)
            calls.clear()
            with patch.object(ref_check.whisper_cpp_runtime, "get_whisper_cpp_runtime",
                              side_effect=lambda root, multilingual=False:
                              calls.append((root, multilingual)) or {"available": False}):
                runtime, code = ref_check.get_reference_runtime(self.root, "Russian")
            self.assertEqual("ru", code)
            self.assertFalse(runtime["available"])
            self.assertEqual([(self.root, True)], calls)


class ReferenceClipTrimTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_trim_calls_tts_trim_edge_silence_and_shortens_audio(self):
        clip = write_tone_wav(self.root / "padded.wav", leading_ms=400, tone_ms=800,
                              trailing_ms=400)
        with wave.open(str(clip), "rb") as stream:
            before_frames = stream.getnframes()
        with patch.object(tts, "trim_edge_silence", wraps=tts.trim_edge_silence) as trim:
            changed = ref_check.trim_reference_clip(str(clip))
        self.assertTrue(changed)
        self.assertEqual(1, trim.call_count)
        with wave.open(str(clip), "rb") as stream:
            self.assertLess(stream.getnframes(), before_frames)
            self.assertGreater(stream.getnframes(), 0)

    def test_trim_leaves_unchanged_audio_bytes_identical(self):
        clip = constant_wav_bytes(self.root / "constant.wav", 4000)
        before = clip.read_bytes()
        with patch.object(tts, "trim_edge_silence", wraps=tts.trim_edge_silence) as trim:
            changed = ref_check.trim_reference_clip(str(clip))
        self.assertFalse(changed)
        self.assertEqual(1, trim.call_count)
        self.assertEqual(before, clip.read_bytes())

    def test_trim_skips_invalid_audio_and_trim_errors_without_raising(self):
        invalid = self.root / "not-audio.wav"
        invalid.write_bytes(b"not a wave file")
        with patch.object(tts, "trim_edge_silence") as trim:
            self.assertFalse(ref_check.trim_reference_clip(str(invalid)))
        trim.assert_not_called()
        self.assertEqual(b"not a wave file", invalid.read_bytes())

        valid = constant_wav_bytes(self.root / "valid.wav", 4000)
        before = valid.read_bytes()
        with patch.object(tts, "trim_edge_silence", side_effect=RuntimeError("fixture trim failed")):
            self.assertFalse(ref_check.trim_reference_clip(str(valid)))
        self.assertEqual(before, valid.read_bytes())


class ReferenceClipSelectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.paths = [self.root / f"take_{index}.wav" for index in range(1, 4)]
        for path in self.paths:
            constant_wav_bytes(path, 4000)
        self.runtime = {"available": True, "binary": "whisper-cli", "model": "small.bin"}

    def test_select_best_reference_take_prefers_clean_over_garbled(self):
        transcripts = {
            str(self.paths[0]): "A wagon rolled away.",
            str(self.paths[1]): "The lantern burns quietly.",
            str(self.paths[2]): "The lantern burns.",
        }
        with patch.object(ref_check, "trim_reference_clip", return_value=False), \
             patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip",
                          side_effect=lambda path, runtime, language, cancel: transcripts[str(path)]):
            best_path, best_report, reports = ref_check.trim_and_select_best_reference_take(
                self.paths, "The lantern burns quietly.", self.root)
        self.assertEqual(self.paths[1], best_path)
        self.assertEqual("ok", best_report["status"])
        self.assertEqual(1.0, best_report["score"])
        self.assertEqual(3, len(reports))
        self.assertFalse(reports[0]["trimmed"])

    def test_selection_falls_back_to_first_take_when_whisper_unavailable(self):
        with patch.object(ref_check, "trim_reference_clip", return_value=False), \
             patch.object(ref_check, "get_reference_runtime",
                          return_value=({"available": False, "binary": "x", "model": "y"}, "en")), \
             patch.object(ref_check, "transcribe_reference_clip") as transcribe:
            best_path, best_report, reports = ref_check.trim_and_select_best_reference_take(
                self.paths, "The lantern burns quietly.", self.root)
        transcribe.assert_not_called()
        self.assertEqual(self.paths[0], best_path)
        self.assertEqual("unavailable", best_report["status"])
        self.assertEqual(3, len(reports))

    def test_selection_skips_unavailable_take_and_uses_scored_take(self):
        def transcribe(path, runtime, language, cancel):
            if str(path) == str(self.paths[0]):
                raise RuntimeError("fixture failed take")
            return "The lantern burns quietly."

        with patch.object(ref_check, "trim_reference_clip", return_value=False), \
             patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip", side_effect=transcribe):
            best_path, best_report, reports = ref_check.trim_and_select_best_reference_take(
                self.paths[:2], "The lantern burns quietly.", self.root)
        self.assertEqual(self.paths[1], best_path)
        self.assertEqual("ok", best_report["status"])
        self.assertEqual("unavailable", reports[0]["status"])

    def test_empty_candidates_and_take_count_bounds(self):
        with self.assertRaises(ValueError):
            ref_check.trim_and_select_best_reference_take([], "The lantern burns quietly.", self.root)
        self.assertEqual(1, ref_check.get_reference_take_count())
        self.assertEqual(3, ref_check.get_reference_take_count("3"))
        self.assertEqual(ref_check.REF_TAKES_MAX, ref_check.get_reference_take_count(99))
        self.assertEqual(1, ref_check.get_reference_take_count(0))
        self.assertEqual(1, ref_check.get_reference_take_count("not a number"))
        with patch.dict(os.environ, {"ALEXANDRIA_PERSONA_REF_TAKES": "2"}):
            self.assertEqual(2, ref_check.get_reference_take_count())


class PersonaPreviewReferenceIntegrationTests(unittest.TestCase):
    def test_save_generated_preview_trims_and_records_ref_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = write_tone_wav(root / "source.wav", leading_ms=400, tone_ms=800,
                                    trailing_ms=400)
            with wave.open(str(source), "rb") as stream:
                source_frames = stream.getnframes()
            engine = SimpleNamespace(generate_voice_design=lambda **kwargs: (str(source), None))
            config = {}
            runtime = {"available": True, "binary": "b", "model": "m"}
            with patch.object(ref_check, "get_reference_runtime", return_value=(runtime, "en")), \
                 patch.object(ref_check, "transcribe_reference_clip",
                              return_value="The lantern burns quietly."), \
                 patch.object(tts, "trim_edge_silence", wraps=tts.trim_edge_silence) as trim:
                saved = personas._save_generated_preview(
                    tmp, engine, config, "ALICE", "Warm voice.", "The lantern burns quietly.")
            self.assertTrue(saved)
            preview = root / config["ALICE"]["ref_audio"]
            meta = json.loads((preview.parent / "meta.json").read_text())
            self.assertEqual("ok", meta["ref_check"]["status"])
            self.assertTrue(meta["ref_check"]["trimmed"])
            self.assertEqual("The lantern burns quietly.", meta["ref_check"]["transcript"])
            self.assertGreaterEqual(trim.call_count, 1)
            with wave.open(str(preview), "rb") as stream:
                self.assertLess(stream.getnframes(), source_frames)

    def test_save_generated_preview_survives_unavailable_verifier_byte_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = constant_wav_bytes(root / "source.wav", 4000)
            engine = SimpleNamespace(generate_voice_design=lambda **kwargs: (str(source), None))
            config = {}
            with patch.object(ref_check.whisper_cpp_runtime, "get_whisper_cpp_runtime",
                              return_value={"available": False, "binary": "x", "model": "y"}):
                saved = personas._save_generated_preview(
                    tmp, engine, config, "ALICE", "Warm voice.", "The lantern burns quietly.")
            self.assertTrue(saved)
            preview = root / config["ALICE"]["ref_audio"]
            meta = json.loads((preview.parent / "meta.json").read_text())
            self.assertEqual("unavailable", meta["ref_check"]["status"])
            self.assertEqual(source.read_bytes(), preview.read_bytes())

    def test_save_generated_preview_multi_take_selects_best_and_cleans_losers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = constant_wav_bytes(root / "first.wav", 3000)
            second = constant_wav_bytes(root / "second.wav", 6000)
            paths = iter([str(first), str(second)])
            engine = SimpleNamespace(
                generate_voice_design=lambda **kwargs: (next(paths), None))
            config = {}
            runtime = {"available": True, "binary": "b", "model": "m"}

            def transcribe(path, runtime, language, cancel):
                if str(path).endswith("candidate_1.wav"):
                    return "A wagon rolled away."
                return "The lantern burns quietly."

            with patch.object(ref_check, "get_reference_runtime", return_value=(runtime, "en")), \
                 patch.object(ref_check, "transcribe_reference_clip", side_effect=transcribe):
                saved = personas._save_generated_preview(
                    tmp, engine, config, "ALICE", "Warm voice.", "The lantern burns quietly.",
                    takes=2)
            self.assertTrue(saved)
            preview = root / config["ALICE"]["ref_audio"]
            meta = json.loads((preview.parent / "meta.json").read_text())
            self.assertEqual("ok", meta["ref_check"]["status"])
            self.assertEqual(second.read_bytes(), preview.read_bytes())
            self.assertEqual({"meta.json", "preview.wav"},
                             {path.name for path in preview.parent.iterdir()})

    def test_save_generated_preview_degrades_when_selection_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = constant_wav_bytes(root / "source.wav", 4000)
            engine = SimpleNamespace(generate_voice_design=lambda **kwargs: (str(source), None))
            config = {}
            with patch.object(ref_check, "trim_and_select_best_reference_take",
                              side_effect=RuntimeError("fixture selection failed")):
                saved = personas._save_generated_preview(
                    tmp, engine, config, "ALICE", "Warm voice.", "The lantern burns quietly.")
            self.assertTrue(saved)
            preview = root / config["ALICE"]["ref_audio"]
            meta = json.loads((preview.parent / "meta.json").read_text())
            self.assertEqual("unavailable", meta["ref_check"]["status"])
            self.assertIn("RuntimeError", meta["ref_check"]["reason"])
            self.assertEqual(source.read_bytes(), preview.read_bytes())


if __name__ == "__main__":
    unittest.main()
