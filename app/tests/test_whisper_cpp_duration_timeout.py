"""Silence-watchdog timeouts and cleanup for whisper.cpp (#4013); no model or multi-hour PCM allocation."""
from contextlib import ExitStack
import io
import json
import math
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
import alexandria_preparer_rocm_compatible as preparer
from tests.test_preparer_asr_limits import (
    _DurationOnlyAudio,
    _ScriptedWhisperProcess,
    _SimulatedClock,
)
import zanoba_preparer_runtime
import zanoba_preparer_transcription


class WhisperCppDurationTimeoutTests(unittest.TestCase):
    def _run_progress_case(self, seconds, total_hours):
        paths = []
        audio = np.zeros(16000, dtype=np.float32) if seconds == 1 else _DurationOnlyAudio(seconds)
        original_write = sf.write

        def write(path, value, samplerate):
            self.assertIs(value, audio)
            original_write(path, value if seconds == 1 else np.zeros(16000), samplerate)

        with ExitStack() as stack:
            if total_hours == 0:
                def start_short(command, **_kwargs):
                    paths.append(Path(command[command.index("--file") + 1]))
                    self.assertEqual(16000, sf.info(paths[-1]).samplerate)
                    Path(command[command.index("--output-file") + 1] + ".json").write_text(json.dumps({
                        "result": {"language": "en"},
                        "transcription": [{"text": "hello", "offsets": {"from": 100, "to": 400}}],
                    }))
                    return type("FakeProc", (), {
                        "pid": 1, "returncode": 0, "stdout": io.StringIO(""),
                        "stderr": io.StringIO(""), "poll": lambda self: 0,
                        "wait": lambda self, timeout=None: 0,
                    })()

                stack.enter_context(patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=start_short))
            else:
                clock = _SimulatedClock()
                steps = [
                    (
                        30 * 60,
                        f"[{(idx * 10) // 60:02d}:{(idx * 10) % 60:02d}:00.000 --> "
                        f"{((idx + 1) * 10) // 60:02d}:{((idx + 1) * 10) % 60:02d}:00.000] word\n".encode(),
                    )
                    for idx in range(total_hours * 2)
                ]

                def start_long(command, **_kwargs):
                    paths.append(Path(command[command.index("--file") + 1]))
                    self.assertEqual(16000, sf.info(paths[-1]).samplerate)
                    output_path = command[command.index("--output-file") + 1] + ".json"
                    return _ScriptedWhisperProcess(clock, steps, output_path)

                stack.enter_context(patch.object(zanoba_preparer_transcription, "threading", clock.threading))
                stack.enter_context(patch.object(zanoba_preparer_transcription, "time", clock.time))
                stack.enter_context(patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=start_long))
                stack.enter_context(
                    patch.object(zanoba_preparer_transcription, "stop_owned_subprocess", side_effect=lambda p, **k: p.stop(p, **k))
                )

            stack.enter_context(patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True))
            stack.enter_context(patch.object(preparer.sf, "write", side_effect=write))
            result = preparer.transcribe_with_whisper_cpp(audio, "en")

        self.assertEqual(([{"word": "hello", "start": 0.1, "end": 0.4}], "en"), result)
        self.assertTrue(paths)
        self.assertTrue(all(not p.parent.exists() for p in paths))

    def test_live_progress_survives_long_audio_past_old_2x_wall_clock_cap_and_short_pcm_is_unchanged(self):
        self.assertTrue(math.isfinite(preparer.WHISPER_CPP_SILENCE_LIMIT_SECONDS))
        self.assertGreaterEqual(preparer.WHISPER_CPP_SILENCE_LIMIT_SECONDS, 3600)
        for seconds, total_hours in ((1, 0), (7200, 6), (27 * 3600, 60)):
            with self.subTest(seconds=seconds, total_hours=total_hours):
                self._run_progress_case(seconds, total_hours)

    def test_timeout_propagates_and_removes_written_pcm_and_partial_output(self):
        paths = []
        clock = _SimulatedClock()

        def start(command, **_kwargs):
            path = Path(command[command.index("--file") + 1])
            paths.append(path)
            self.assertTrue(path.is_file())
            output_path = Path(command[command.index("--output-file") + 1] + ".json")
            output_path.write_text("{partial", encoding="utf-8")
            return _ScriptedWhisperProcess(clock, [(2 * 3600, b"")], output_path, write_output=False)

        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_transcription, "threading", clock.threading), \
                patch.object(zanoba_preparer_transcription, "time", clock.time), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=start), \
                patch.object(zanoba_preparer_transcription, "stop_owned_subprocess", side_effect=lambda p, **k: p.stop(p, **k)):
            with self.assertRaises(subprocess.TimeoutExpired) as error:
                preparer.transcribe_with_whisper_cpp(np.zeros(16000, dtype=np.float32), "en")
        self.assertEqual(preparer.WHISPER_CPP_SILENCE_LIMIT_SECONDS, error.exception.timeout)
        self.assertTrue(paths)
        self.assertTrue(all(not p.parent.exists() for p in paths))
