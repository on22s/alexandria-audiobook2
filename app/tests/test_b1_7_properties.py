"""Hypothesis property tests for Wave B1 Bundle B1-7 (#4124, #4126, #4013).

Kept in its own sibling module so bare-Python unit test files have zero top-level
hypothesis imports.
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from hypothesis import example, given, strategies as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import alexandria_batch_processor as batch
import alexandria_preparer_rocm_compatible as preparer
import alexandria_run_manifest as run_manifest
import alexandria_zip_publication as publication
from tests import hypothesis_profile
from tests.test_preparer_asr_limits import (
    _DurationOnlyAudio,
    _ScriptedWhisperProcess,
    _SimulatedClock,
)
from tests.test_preparer_manifest_zip_safety import _write_dataset_zip
import zanoba_preparer_runtime
import zanoba_preparer_transcription


_SAFE_NAME_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-é語"


def _make_utf8_filename(base: str, ext: str, target_bytes: int) -> str:
    ext_bytes = len(ext.encode("utf-8"))
    budget = max(1, min(255, target_bytes) - ext_bytes)
    repeated = (base or "a") * ((budget // max(1, len(base.encode("utf-8")))) + 2)
    trimmed = run_manifest.truncate_utf8_bytes(repeated, budget)
    if not trimmed or trimmed in (".", "..") or trimmed.startswith("."):
        trimmed = "a" + trimmed[: max(0, len(trimmed) - 1)]
        trimmed = run_manifest.truncate_utf8_bytes(trimmed, budget)
    return trimmed + ext


class B17PropertyTests(unittest.TestCase):
    @given(
        ws_len=st.integers(min_value=0, max_value=131072),
        has_payload=st.booleans(),
        ws_byte=st.sampled_from((b" ", b"\t", b"\n", b"\r")),
    )
    @example(ws_len=0, has_payload=True, ws_byte=b" ")
    @example(ws_len=0, has_payload=False, ws_byte=b" ")
    @example(ws_len=65535, has_payload=True, ws_byte=b" ")
    @example(ws_len=65536, has_payload=True, ws_byte=b" ")
    @example(ws_len=131072, has_payload=True, ws_byte=b"\n")
    def test_metadata_zip_check_is_stream_capped_and_matches_threshold(
        self, ws_len, has_payload, ws_byte
    ):
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "dataset.zip"
            body = (ws_byte * ws_len) + (b'{"text":"ok"}\n' if has_payload else b"")
            _write_dataset_zip(zip_path, body)

            read_calls = []
            first_open_bytes = []
            orig_read = zipfile.ZipFile.read
            orig_open = zipfile.ZipFile.open
            opened_count = 0

            def spy_read(archive, name, *args, **kwargs):
                read_calls.append(name)
                return orig_read(archive, name, *args, **kwargs)

            def spy_open(archive, name, *args, **kwargs):
                nonlocal opened_count
                handle = orig_open(archive, name, *args, **kwargs)
                if name == "metadata.jsonl":
                    opened_count += 1
                    if opened_count == 1:
                        orig_handle_read = handle.read

                        def count_read(n=-1):
                            data = orig_handle_read(n)
                            first_open_bytes.append(len(data))
                            return data

                        handle.read = count_read
                return handle

            with patch.object(zipfile.ZipFile, "read", spy_read), \
                    patch.object(zipfile.ZipFile, "open", spy_open):
                complete = batch._is_complete_dataset_zip_locked(str(zip_path))

            expected = has_payload and ws_len < batch.METADATA_CHECK_MAX_BYTES
            self.assertEqual(expected, complete)
            self.assertNotIn("metadata.jsonl", read_calls)
            self.assertLessEqual(sum(first_open_bytes), batch.METADATA_CHECK_MAX_BYTES)
            if first_open_bytes:
                self.assertLessEqual(max(first_open_bytes), batch.METADATA_CHECK_CHUNK_BYTES)

    @given(
        seed_text=st.text(alphabet=_SAFE_NAME_CHARS, min_size=1, max_size=12),
        target_bytes=st.integers(min_value=8, max_value=255),
        value=st.one_of(
            st.integers(-1000, 1000),
            st.floats(allow_nan=False, allow_infinity=False),
            st.text(max_size=20),
        ),
    )
    @example(seed_text="a", target_bytes=242, value=1)
    @example(seed_text="a", target_bytes=255, value=1.5)
    @example(seed_text="語", target_bytes=254, value="ok")
    def test_write_json_atomic_handles_any_valid_filename_length(
        self, seed_text, target_bytes, value
    ):
        name = _make_utf8_filename(seed_text, ".json", target_bytes)
        self.assertLessEqual(len(os.fsencode(name)), 255)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / name
            run_manifest.write_json_atomic({"v": value}, target)
            loaded = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual({"v": value}, loaded)
            self.assertEqual([], list(root.glob(".*.tmp")))

    @given(
        bad_float=st.sampled_from((math.nan, math.inf, -math.inf)),
        depth=st.integers(min_value=0, max_value=3),
    )
    @example(bad_float=math.nan, depth=0)
    @example(bad_float=math.inf, depth=2)
    def test_write_json_atomic_never_writes_non_finite_floats(self, bad_float, depth):
        payload = bad_float
        for _ in range(depth):
            payload = {"inner": [payload]}
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out.json"
            with self.assertRaises(ValueError):
                run_manifest.write_json_atomic(payload, target)
            self.assertFalse(target.exists())
            self.assertEqual([], list(Path(tmp).glob(".*.tmp")))

    @given(
        seed_text=st.text(alphabet=_SAFE_NAME_CHARS, min_size=1, max_size=12),
        target_bytes=st.integers(min_value=8, max_value=255),
    )
    @example(seed_text="c", target_bytes=232)
    @example(seed_text="c", target_bytes=234)
    @example(seed_text="c", target_bytes=255)
    @example(seed_text="語", target_bytes=233)
    def test_stage_workspace_prefix_is_always_within_255_bytes_and_self_matching(
        self, seed_text, target_bytes
    ):
        name = _make_utf8_filename(seed_text, ".zip", target_bytes)
        output = Path(tempfile.gettempdir()) / name
        prefix = publication._get_stage_workspace_prefix(output)
        stage_name = prefix + "a1b2c3d4"
        self.assertLessEqual(len(os.fsencode(stage_name)), 255)
        self.assertTrue(publication._is_stage_workspace_name(output, stage_name))

    @given(
        pauses_minutes=st.lists(st.integers(min_value=1, max_value=95), min_size=1, max_size=12),
    )
    @example(pauses_minutes=[30] * 12)     # 6 hours total (> 2x 2-hour audio), max pause 30m -> succeeds
    @example(pauses_minutes=[15, 75])      # 75m silence (> 60m limit) -> killed
    def test_whisper_cpp_watchdog_decides_by_longest_silence_not_total_time(self, pauses_minutes):
        clock = _SimulatedClock()
        steps = [
            (
                pause * 60,
                f"[00:{idx:02d}:00.000 --> 00:{idx + 1:02d}:00.000] word\n".encode(),
            )
            for idx, pause in enumerate(pauses_minutes)
        ]
        holder = {}

        def fake_start(command, **_kwargs):
            output_path = command[command.index("--output-file") + 1] + ".json"
            proc = _ScriptedWhisperProcess(clock, steps, output_path)
            holder["proc"] = proc
            return proc

        timed_out = False
        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(preparer.sf, "write"), \
                patch.object(zanoba_preparer_transcription, "threading", clock.threading), \
                patch.object(zanoba_preparer_transcription, "time", clock.time), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=fake_start), \
                patch.object(zanoba_preparer_transcription, "stop_owned_subprocess", side_effect=lambda p, **k: p.stop(p, **k)):
            try:
                words, lang = preparer.transcribe_with_whisper_cpp(_DurationOnlyAudio(2 * 3600), "en")
                self.assertEqual("en", lang)
                self.assertEqual(1, len(words))
            except subprocess.TimeoutExpired:
                timed_out = True

        limit_min = preparer.WHISPER_CPP_SILENCE_LIMIT_SECONDS / 60
        interval_min = preparer.WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS / 60
        if max(pauses_minutes) <= limit_min - interval_min:
            self.assertFalse(timed_out, f"False timeout for pauses={pauses_minutes}")
            self.assertIsNone(holder["proc"].stopped_at)
        elif max(pauses_minutes) >= limit_min + interval_min:
            self.assertTrue(timed_out, f"Missed timeout for pauses={pauses_minutes}")
            self.assertIsNotNone(holder["proc"].stopped_at)

    def test_property_tests_use_the_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
