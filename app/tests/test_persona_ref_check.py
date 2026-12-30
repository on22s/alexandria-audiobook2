"""Known-answer controls for whisper.cpp persona reference-clip verification."""

import array
import contextlib
import io
import json
import math
import os
import re
import tempfile
import unicodedata
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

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
            self.assertEqual([(self.root, True), (ref_check.APP_ROOT, True)], calls)

    def test_a_separate_data_folder_still_finds_the_runtime_in_the_app_folder(self):
        def lookup(root, multilingual=False):
            return {"available": root == ref_check.APP_ROOT, "binary": str(root), "model": "m"}

        with patch.object(ref_check.whisper_cpp_runtime, "get_whisper_cpp_runtime",
                          side_effect=lookup):
            for language in ("English", "Russian"):
                runtime, _code = ref_check.get_reference_runtime(self.root, language)
                self.assertEqual(str(ref_check.APP_ROOT), runtime["binary"])

    def test_exact_match_min_boundary_and_transcript_truncation(self):
        long_transcript = " ".join(["word"] * 600)
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip",
                          return_value="one two three four"):
            report = ref_check.verify_reference_clip(
                self.clip, "one two three four five six", self.root)
        self.assertEqual(0.8, report["score"])
        self.assertEqual("ok", report["status"])
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip",
                          return_value="one two three"):
            below = ref_check.verify_reference_clip(
                self.clip, "one two three four five", self.root)
        self.assertEqual(0.75, below["score"])
        self.assertEqual("review", below["status"])
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip", return_value=long_transcript):
            capped = ref_check.verify_reference_clip(self.clip, "word", self.root)
        self.assertEqual(ref_check.MAX_REF_TRANSCRIPT_CHARS, len(capped["transcript"]))
        self.assertTrue(capped["transcript_truncated"])

    def test_chinese_and_japanese_are_scored_by_character_not_by_phrase(self):
        for expected, heard, least in (
                ("我们明天早上出发，记得带上雨伞。", "我们明天早上出发记得带上雨伞", 1.0),
                ("今天早上我们一起去海边散步。", "今 天 早 上 我 们 一 起 去 海 边 散 步 。", 1.0),
                ("我们明天早上出发记得带上雨伞。", "我们明天早上出发记得带上雨衣。", 0.9),
                ("明日の朝、出発しますから、傘を忘れないで。",
                 "明日の朝出発しますから傘を忘れないで", 1.0),
                (unicodedata.normalize("NFD", "ガラスの扉がゆっくり開いた。"),
                 "ガラスの扉がゆっくり開いた。", 1.0),
                ("明日の朝、出発しますから、傘を忘れないで。",
                 "明 日 の 朝 出 発 し ま す か ら 傘 を 忘 れ な い で", 1.0),
                ("Мы выходим утром, друг.", "Мы выходим утром друг.", 1.0)):
            with self.subTest(expected=expected):
                self.assertGreaterEqual(
                    ref_check.score_reference_transcript(expected, heard)["score"], least)
        self.assertLess(ref_check.score_reference_transcript(
            "我们明天早上出发，记得带上雨伞。", "他在河边看见一只白鸟")["score"], 0.3)
        nfc_ja = "おはようございます。ありがとうございます。"
        nfd_ja = unicodedata.normalize("NFD", nfc_ja)
        self.assertEqual(1.0, ref_check.score_reference_transcript(nfd_ja, nfc_ja)["score"])
        self.assertEqual(1.0, ref_check.score_reference_transcript(nfc_ja, nfd_ja)["score"])
        with self.assertRaises(ref_check.SpeechComparisonUnavailable):
            ref_check.score_reference_transcript(None, "word")
        with patch.object(ref_check, "MAX_CELLS", 10):
            with self.assertRaises(ref_check.SpeechComparisonUnavailable):
                ref_check.score_reference_transcript("one two three four", "one two three four")

    def test_thai_sara_am_scores_the_same_in_each_spelling(self):
        """SARA AM is one character or NIKHAHIT + SARA AA, and Whisper can write either (#4368)."""
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "th")), \
             patch.object(ref_check, "transcribe_reference_clip", return_value="\u0e19\u0e49\u0e4d\u0e32"):
            report = ref_check.verify_reference_clip(self.clip, "\u0e19\u0e49\u0e33", self.root, language="Thai")
        self.assertEqual(("ok", 1.0, 0), (report["status"], report["score"], report["differences"]))
        # The report keeps what Whisper wrote.
        self.assertEqual("\u0e19\u0e49\u0e4d\u0e32", report["transcript"])
        # Another vowel is another word, and a NIKHAHIT without SARA AA is not a SARA AM.
        for expected, heard in (("\u0e19\u0e33", "\u0e19\u0e32"), ("\u0e19\u0e49\u0e33", "\u0e19\u0e33"),
                                ("\u0e2a\u0e4d", "\u0e2a\u0e33"), ("\u0e2a\u0e4d", "\u0e2a")):
            with self.subTest(expected=expected, heard=heard):
                self.assertEqual(0.0, ref_check.score_reference_transcript(expected, heard)["score"])

    # A syllable is a consonant, then a tone mark or none, then SARA AM, SARA AA or no vowel.
    @given(st.lists(st.from_regex("[\u0e01-\u0e23][\u0e48-\u0e4b]?[\u0e33\u0e32]?", fullmatch=True),
                    min_size=1, max_size=12), st.sampled_from(("", " ")))
    @example([f"\u0e19{tone}\u0e33" for tone in ("", "\u0e48", "\u0e49", "\u0e4a", "\u0e4b")], "")
    def test_the_spelling_of_sara_am_never_changes_a_score(self, syllables, separator):
        text = separator.join(syllables)
        exact = ref_check.score_reference_transcript(text, text)
        # The tone mark can come before the NIKHAHIT (as in NFKC) or after it.
        for spelling in ("\\1\u0e4d\u0e32", "\u0e4d\\1\u0e32"):
            other = re.sub("([\u0e48-\u0e4b]?)\u0e33", spelling, text)
            self.assertEqual(exact, ref_check.score_reference_transcript(text, other))
            self.assertEqual(exact, ref_check.score_reference_transcript(other, text))

    def test_multilingual_options_drop_cjk_word_splits_and_guard_language_flag(self):
        with patch.object(ref_check.word_timing, "get_asr_options",
                          return_value=["--language", "en", "--max-len", "1", "--split-on-word"]):
            for code in ("zh", "ja", "yue", "auto"):
                opts = ref_check._get_multilingual_asr_options(code)
                self.assertNotIn("--max-len", opts)
                self.assertNotIn("--split-on-word", opts)
                self.assertEqual(code, opts[opts.index("--language") + 1])
            ru_opts = ref_check._get_multilingual_asr_options("ru")
            self.assertIn("--max-len", ru_opts)
            self.assertEqual("ru", ru_opts[ru_opts.index("--language") + 1])
        for raw in (["--max-len", "1"], ["--max-len", "1", "--language"]):
            with patch.object(ref_check.word_timing, "get_asr_options", return_value=raw):
                safe = ref_check._get_multilingual_asr_options("ru")
            self.assertEqual("ru", safe[safe.index("--language") + 1])

    def test_multilingual_transcription_checks_available_ram(self):
        model = self.root / "ggml-small.bin"
        model.write_bytes(b"\x00" * 1024)
        runtime = {"binary": "whisper-cli", "model": str(model)}
        fake_scratch = type("FakeScratch", (), {
            "__fspath__": lambda _s: str(self.root),
            "ensure_output_absent": lambda _s, _n: None,
            "run": lambda _s, _c, _k: (_ for _ in ()).throw(AssertionError("must not run")),
        })()
        with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=1)):
            with self.assertRaisesRegex(ValueError, "Insufficient available system RAM"):
                ref_check._transcribe_multilingual(
                    self.clip, runtime, "ru", lambda: False, fake_scratch)

    def test_a_badly_garbled_long_take_is_scored_not_called_unavailable(self):
        words = [f"w{chr(97 + index % 26)}{chr(97 + index // 26)}" for index in range(80)]
        heard = " ".join(word if index % 2 else "zz" for index, word in enumerate(words))
        with patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip", side_effect=[heard, ""]):
            report = ref_check.verify_reference_clip(self.clip, " ".join(words), self.root)
            silent = ref_check.verify_reference_clip(self.clip, " ".join(words), self.root)
        self.assertEqual(("review", 0.5, 40), (report["status"], report["score"], report["differences"]))
        self.assertEqual(("review", 0.0), (silent["status"], silent["score"]))

    def test_transcription_sends_the_clip_language_and_no_shell_string(self):
        class Scratch:
            commands = []

            def __init__(self, folder):
                self.folder = folder

            def __enter__(self):
                return self

            def __exit__(self, *_error):
                return None

            def __fspath__(self):
                return str(self.folder)

            def capture(self, path, cancel_check):
                return path, {}

            def ensure_output_absent(self, name):
                pass

            def run(self, command, cancel_check, *timeout):
                self.commands.append(command)
                if command[0] == "ffmpeg":
                    constant_wav_bytes(command[-1], 4000)
                else:
                    (self.folder / "asr.json").write_text(json.dumps(
                        {"transcription": [{"text": " Мы выходим"}, {"text": " утром."}]}),
                        encoding="utf-8")

        model = self.root / "small.bin"
        model.write_bytes(b"model")
        runtime = {"available": True, "binary": "whisper-cli", "model": str(model)}
        scratch = Scratch(self.root)
        with patch("cpu_asr_scratch.CPUASRScratch", return_value=scratch), \
             patch("psutil.virtual_memory", return_value=SimpleNamespace(available=16 * 1024**3)):
            text = ref_check.transcribe_reference_clip(self.clip, runtime, "ru")
        self.assertEqual("Мы выходим утром.", text)
        whisper_cmd = scratch.commands[-1]
        self.assertIsInstance(whisper_cmd, list)
        self.assertEqual("ru", whisper_cmd[whisper_cmd.index("--language") + 1])

        scratch_zh = Scratch(self.root)
        with patch("cpu_asr_scratch.CPUASRScratch", return_value=scratch_zh), \
             patch("psutil.virtual_memory", return_value=SimpleNamespace(available=16 * 1024**3)):
            ref_check.transcribe_reference_clip(self.clip, runtime, "zh")
        zh_cmd = scratch_zh.commands[-1]
        self.assertEqual("zh", zh_cmd[zh_cmd.index("--language") + 1])
        self.assertNotIn("--max-len", zh_cmd)
        self.assertNotIn("--split-on-word", zh_cmd)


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

        from pydub import AudioSegment
        riff_not_wave = self.root / "riff.webp"
        riff_not_wave.write_bytes(b"RIFF\x10\x00\x00\x00WEBPvp8 ")
        with patch.object(AudioSegment, "from_file") as loader, \
             patch.object(tts, "trim_edge_silence") as trim:
            self.assertFalse(ref_check.trim_reference_clip(str(riff_not_wave)))
        loader.assert_not_called()
        trim.assert_not_called()

        real = write_tone_wav(self.root / "real.wav", leading_ms=200, tone_ms=400, trailing_ms=200)
        link = self.root / "link.wav"
        link.symlink_to(real)
        self.assertFalse(ref_check.trim_reference_clip(str(link)))
        self.assertTrue(link.is_symlink())

        oversized = constant_wav_bytes(self.root / "big.wav", 4000)
        with patch.object(ref_check.word_timing, "MAX_AUDIO_BYTES", 100), \
             patch.object(tts, "trim_edge_silence") as trim:
            self.assertFalse(ref_check.trim_reference_clip(str(oversized)))
        trim.assert_not_called()

        padded = write_tone_wav(self.root / "export-fail.wav", leading_ms=200, tone_ms=400,
                                trailing_ms=200)
        padded_before = padded.read_bytes()
        with patch.object(AudioSegment, "export", side_effect=OSError("disk full")), \
             self.assertLogs("AlexandriaUI", level="WARNING") as logs:
            self.assertFalse(ref_check.trim_reference_clip(str(padded)))
        self.assertTrue(any("Failed to trim persona reference clip" in line for line in logs.output))
        self.assertEqual(padded_before, padded.read_bytes())
        self.assertEqual([], [p.name for p in self.root.iterdir() if ".trim-" in p.name])

        valid = constant_wav_bytes(self.root / "valid.wav", 4000)
        before = valid.read_bytes()
        with patch.object(tts, "trim_edge_silence", side_effect=RuntimeError("fixture trim failed")), \
             self.assertLogs("AlexandriaUI", level="WARNING"):
            self.assertFalse(ref_check.trim_reference_clip(str(valid)))
        self.assertEqual(before, valid.read_bytes())
        with patch.object(tts, "trim_edge_silence", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                ref_check.trim_reference_clip(str(valid))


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

    def test_selection_breaks_equal_score_ties_in_favor_of_first_take(self):
        with patch.object(ref_check, "trim_reference_clip", return_value=False), \
             patch.object(ref_check, "get_reference_runtime", return_value=(self.runtime, "en")), \
             patch.object(ref_check, "transcribe_reference_clip",
                          return_value="The lantern burns quietly."):
            best_path, best_report, _reports = ref_check.trim_and_select_best_reference_take(
                self.paths[:2], "The lantern burns quietly.", self.root)
        self.assertEqual(self.paths[0], best_path)
        self.assertEqual(1.0, best_report["score"])

    def test_language_names_become_whisper_codes(self):
        for name, expected in (("English", "en"), ("en-US", "en"), ("zh_CN", "zh"),
                               ("Klingon", "auto"), ("Auto", "auto"), ("中文", "auto"),
                               ("日本語", "auto"), ("рус", "auto"), (None, "en")):
            with self.subTest(name=name):
                self.assertEqual(expected, ref_check.get_reference_runtime(self.root, name)[1])

    def test_empty_candidates_and_take_count_bounds(self):
        with self.assertRaises(ValueError):
            ref_check.trim_and_select_best_reference_take([], "The lantern burns quietly.", self.root)
        self.assertEqual(1, ref_check.get_reference_take_count())
        self.assertEqual(3, ref_check.get_reference_take_count("3"))
        self.assertEqual(4, ref_check.get_reference_take_count(99))
        self.assertEqual(1, ref_check.get_reference_take_count(0))
        self.assertEqual(1, ref_check.get_reference_take_count(float("inf")))
        self.assertEqual(1, ref_check.get_reference_take_count("not a number"))
        self.assertEqual(1, ref_check.get_reference_take_count("9" * 5000))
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

    def test_a_clip_that_says_other_words_is_named_in_the_task_log(self):
        """With one take the clip is kept, so the log is the only place where the user can see it."""
        words = "The lantern burns quietly."
        for available, heard, told in ((True, "The lantern falls over.", True),
                                       (True, words, False),
                                       (False, words, False)):
            with self.subTest(available=available, heard=heard), tempfile.TemporaryDirectory() as tmp:
                clip = str(constant_wav_bytes(Path(tmp, "source.wav"), 4000))
                engine = SimpleNamespace(
                    generate_voice_design=lambda _clip=clip, **kwargs: (_clip, None))
                config, log = {}, io.StringIO()
                runtime = {"available": available, "binary": "b", "model": "m"}
                with patch.object(ref_check, "get_reference_runtime", return_value=(runtime, "en")), \
                     patch.object(ref_check, "transcribe_reference_clip", return_value=heard), \
                     contextlib.redirect_stdout(log):
                    self.assertTrue(personas._save_generated_preview(
                        tmp, engine, config, "ALICE", "Warm voice.", words))
                self.assertEqual(told, "Check the voice preview for ALICE" in log.getvalue())
                self.assertEqual(told, "matched only 50%" in log.getvalue())
                self.assertNotIn("falls over", log.getvalue())

    def test_review_log_floors_the_decimal_match_percentage(self):
        for score, percent in ((0.29, 29), (0.57, 57), (0.58, 58), (0.79, 79), (0.795, 79),
                               (0.7999, 79), (math.nextafter(0.8, 0), 79), (0.8, 80), (-0.1, 0),
                               (1.1, 100), (math.inf, None), (math.nan, None)):
            with self.subTest(score=score), tempfile.TemporaryDirectory() as tmp:
                clip = str(constant_wav_bytes(Path(tmp, "source.wav"), 4000))
                engine = SimpleNamespace(generate_voice_design=lambda _clip=clip, **kwargs: (_clip, None))
                report = {"version": 1, "status": "review", "score": score}
                log = io.StringIO()
                with patch.object(ref_check, "trim_and_select_best_reference_take",
                                  return_value=(clip, report, [report])), \
                     contextlib.redirect_stdout(log):
                    self.assertTrue(personas._save_generated_preview(
                        tmp, engine, {}, "ALICE", "Warm voice.", "The lantern burns quietly."))
                if percent is None:
                    meta = next(Path(tmp).rglob("meta.json"))
                    self.assertEqual("unavailable", json.loads(meta.read_text())["ref_check"]["status"])
                    self.assertNotIn("matched only", log.getvalue())
                else:
                    self.assertIn(f"matched only {percent}%", log.getvalue())
                    self.assertEqual(percent == 80, "80%" in log.getvalue())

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
            previews = root / "designed_voices" / "previews"
            previews.mkdir(parents=True)
            first = constant_wav_bytes(previews / f"preview_{1:032x}.wav", 3000)
            second = constant_wav_bytes(previews / f"preview_{2:032x}.wav", 6000)
            best_bytes = second.read_bytes()
            paths = iter([str(first), str(second)])
            engine = SimpleNamespace(
                _language="Russian", generate_voice_design=lambda **kwargs: (next(paths), None))
            config = {}
            runtime = {"available": True, "binary": "b", "model": "m"}

            def transcribe(path, runtime, language, cancel):
                if str(path).endswith("candidate_1.wav"):
                    return "A wagon rolled away."
                return "The lantern burns quietly."

            with patch.object(ref_check, "get_reference_runtime", return_value=(runtime, "ru")) as lookup, \
                 patch.object(ref_check, "transcribe_reference_clip", side_effect=transcribe):
                saved = personas._save_generated_preview(
                    tmp, engine, config, "ALICE", "Warm voice.", "The lantern burns quietly.",
                    takes=2)
            self.assertTrue(saved)
            preview = root / config["ALICE"]["ref_audio"]
            meta = json.loads((preview.parent / "meta.json").read_text())
            self.assertEqual("ok", meta["ref_check"]["status"])
            self.assertEqual(best_bytes, preview.read_bytes())
            self.assertEqual({"Russian"}, {call.args[1] for call in lookup.call_args_list})
            self.assertEqual([], list(previews.iterdir()))
            self.assertEqual({"meta.json", "preview.wav"},
                             {path.name for path in preview.parent.iterdir()})

    def test_a_failed_extra_take_keeps_the_finished_one_and_leaves_no_stray_file(self):
        for failing_take, saved_voice in ((2, True), (1, False)):
            with self.subTest(failing_take=failing_take), tempfile.TemporaryDirectory() as tmp:
                previews = Path(tmp) / "designed_voices" / "previews"
                previews.mkdir(parents=True)
                calls = []

                def design(_calls=calls, _failing=failing_take, _previews=previews, **kwargs):
                    _calls.append(1)
                    if len(_calls) == _failing:
                        raise RuntimeError("fixture out of memory")
                    return str(constant_wav_bytes(
                        _previews / f"preview_{len(_calls):032x}.wav", 4000)), 16000

                config = {}
                unavailable = {"available": False, "binary": "x", "model": "y"}
                with patch.object(ref_check.whisper_cpp_runtime, "get_whisper_cpp_runtime",
                                  return_value=unavailable):
                    saved = personas._save_generated_preview(
                        tmp, SimpleNamespace(generate_voice_design=design), config, "ALICE",
                        "Warm voice.", "The lantern burns quietly.", book_id="book", takes=3)
                self.assertEqual(saved_voice, saved)
                self.assertEqual(
                    saved_voice, Path(tmp, config["ALICE"].get("ref_audio", "missing")).is_file())
                self.assertEqual([], list(previews.iterdir()))

        with tempfile.TemporaryDirectory() as tmp:
            previews = Path(tmp) / "designed_voices" / "previews"
            previews.mkdir(parents=True)
            calls = []

            def interrupt(**kwargs):
                calls.append(1)
                if len(calls) == 2:
                    raise KeyboardInterrupt
                return str(constant_wav_bytes(previews / f"preview_{1:032x}.wav", 4000)), 16000

            with self.assertRaises(KeyboardInterrupt):
                personas._save_generated_preview(
                    tmp, SimpleNamespace(generate_voice_design=interrupt), {}, "ALICE",
                    "Warm voice.", "The lantern burns quietly.", book_id="book", takes=3)
            self.assertEqual([], list(previews.iterdir()))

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
