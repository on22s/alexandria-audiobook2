"""Tests for >24h 51m (>4 GiB) 24 kHz scratch WAV RF64 handling (#3945)."""

import contextlib
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
import librosa
import numpy as np
import soundfile as sf

from tests import hypothesis_profile  # noqa: F401  # registers repo Hypothesis profile

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str, *, import_context=contextlib.nullcontext):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    with import_context(mod):
        spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _close_batch_import_handlers(batch):
    logger = logging.getLogger("alexandria_batch")
    level = logger.level
    with patch.object(sys, "path", sys.path.copy()):
        try:
            yield
        finally:
            logger.setLevel(level)
            # The import can fail after constructing a handler and before attaching it.
            for name in ("fh", "ch"):
                handler = getattr(batch, name, None)
                if handler is not None:
                    logger.removeHandler(handler)
                    handler.close()


def _make_distinct_pcm(seconds: float = 2.0, sr: int = 24000) -> np.ndarray:
    """Two-second signal with distinct head (220 Hz) and tail (880 Hz) tones."""
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float32) / sr
    half = n // 2
    sig = np.empty(n, dtype=np.float32)
    sig[:half] = 0.4 * np.sin(2 * np.pi * 220.0 * t[:half])
    sig[half:] = 0.5 * np.sin(2 * np.pi * 880.0 * t[half:])
    return sig


def _write_wrong_size_riff_wav(path: Path, pcm: np.ndarray, sr: int = 24000, claimed_samples: int = 6000) -> None:
    """Write a small RIFF WAV whose 32-bit RIFF/data sizes claim a truncated length."""
    sf.write(str(path), pcm, sr, format="WAV", subtype="PCM_16")
    raw = bytearray(path.read_bytes())
    data_idx = raw.index(b"data")
    fake_data_bytes = claimed_samples * 2
    fake_riff_size = data_idx + 8 + fake_data_bytes - 8
    raw[4:8] = struct.pack("<I", fake_riff_size)
    raw[data_idx + 4 : data_idx + 8] = struct.pack("<I", fake_data_bytes)
    path.write_bytes(bytes(raw))


class PreparerRF64ScratchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preparer = _load_script("rf64_preparer", "alexandria_preparer_rocm_compatible.py")
        cls.manifest_mod = _load_script("rf64_manifest", "alexandria_run_manifest.py")
        cls.batch_proc = _load_script(
            "rf64_batch_proc", "alexandria_batch_processor.py", import_context=_close_batch_import_handlers,
        )

    def test_batch_import_releases_its_log_handlers(self):
        batch = self.batch_proc
        self.assertNotIn(batch.fh, batch.logger.handlers)
        self.assertNotIn(batch.ch, batch.logger.handlers)
        self.assertIsNone(batch.fh.stream)

    def test_batch_import_closes_file_if_handler_registration_fails(self):
        logger = self.batch_proc.logger
        created = []

        def fail_registration(handler):
            created.append(handler)
            self.addCleanup(handler.close)
            raise RuntimeError("handler registration failed")

        with patch.object(logger, "addHandler", side_effect=fail_registration):
            with self.assertRaisesRegex(RuntimeError, "^handler registration failed$"):
                self.setUpClass()

        self.assertEqual(1, len(created))
        self.assertIsInstance(created[0], logging.FileHandler)
        self.assertIsNone(created[0].stream)

    def test_batch_import_preserves_caller_handler_attached_during_logging(self):
        logger = self.batch_proc.logger
        root = logging.getLogger()
        root_handler = logging.Handler()
        with tempfile.TemporaryDirectory() as temp:
            caller = logging.FileHandler(Path(temp) / "caller.log")

            def attach_caller(record):
                if record.name == logger.name:
                    logger.addHandler(caller)

            with patch.object(root_handler, "emit", side_effect=attach_caller):
                root.addHandler(root_handler)
                try:
                    self.setUpClass()
                    self.assertIn(caller, logger.handlers)
                    self.assertIsNotNone(caller.stream)
                finally:
                    root.removeHandler(root_handler)
                    logger.removeHandler(caller)
                    caller.close()
                    root_handler.close()

    def test_threshold_decision_and_byte_identity_under_limit(self):
        p = self.preparer
        # 24 hours (under 24h 51m): plain RIFF WAV.
        self.assertFalse(p._scratch_wav_needs_rf64(duration_secs=24 * 3600))
        # 24.9 hours (over 24h 51m = 4 GiB at 24 kHz mono PCM_16): RF64.
        self.assertTrue(p._scratch_wav_needs_rf64(duration_secs=24.9 * 3600))
        self.assertTrue(p._scratch_wav_needs_rf64(duration_secs=25.5 * 3600))

        pcm = _make_distinct_pcm(1.0, 24000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.wav"
            sf.write(str(src), pcm, 24000, format="WAV", subtype="PCM_16")

            # sf.write helper stays byte-for-byte identical under the limit.
            ref_sf = root / "ref_sf.wav"
            cand_sf = root / "cand_sf.wav"
            sf.write(str(ref_sf), pcm, 24000, subtype="PCM_16")
            p._write_scratch_wav(str(cand_sf), pcm, 24000)
            self.assertEqual(ref_sf.read_bytes(), cand_sf.read_bytes())
            self.assertEqual("WAV", sf.info(str(cand_sf)).format)

            # ffmpeg decode helper stays byte-for-byte identical under the limit.
            ref_ff = root / "ref_ff.wav"
            cand_ff = root / "cand_ff.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ignore_length", "1", "-i", str(src),
                    "-map", "0:a:0", "-ac", "1", "-ar", "24000",
                    "-c:a", "pcm_s16le", str(ref_ff),
                ],
                check=True,
            )
            p._ffmpeg_decode_to_wav(str(src), str(cand_ff), 24000, mono=True)
            self.assertEqual(ref_ff.read_bytes(), cand_ff.read_bytes())
            self.assertEqual("WAV", sf.info(str(cand_ff)).format)

    @given(
        samples=st.integers(min_value=1000, max_value=24000),
        threshold_bytes=st.integers(min_value=4000, max_value=40000),
    )
    @example(samples=12000, threshold_bytes=16000)
    @example(samples=4000, threshold_bytes=16000)
    def test_property_write_scratch_wav_chooses_rf64_iff_over_threshold(self, samples, threshold_bytes):
        p = self.preparer
        pcm = np.zeros(samples, dtype=np.float32)
        expected_rf64 = samples * 2 > threshold_bytes
        self.assertEqual(expected_rf64, p._scratch_wav_needs_rf64(num_samples=samples, max_bytes=threshold_bytes))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scratch.wav"
            p._write_scratch_wav(str(out), pcm, 24000, max_bytes=threshold_bytes)
            info = sf.info(str(out))
            self.assertEqual("RF64" if expected_rf64 else "WAV", info.format)
            self.assertEqual(samples, info.frames)

    def test_every_reader_reads_full_rf64_scratch_including_tail(self):
        p = self.preparer
        pcm = _make_distinct_pcm(2.0, 24000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.wav"
            sf.write(str(src), pcm, 24000, format="WAV", subtype="PCM_16")
            scratch = root / "audio_24k_scratch.wav"
            asr_f32 = root / "audio_16k.f32"

            # Decode with use_rf64=True (simulating >24h 51m input).
            audio_16k = p.decode_audio_to_asr_streams(str(src), str(scratch), str(asr_f32), use_rf64=True)
            try:
                # 1. soundfile (sf.info, sf.SoundFile, sf.read)
                info = sf.info(str(scratch))
                self.assertEqual("RF64", info.format)
                self.assertEqual(48000, info.frames)
                self.assertAlmostEqual(2.0, info.duration, places=3)
                full_sf, sr_sf = sf.read(str(scratch), dtype="float32")
                self.assertEqual((48000, 24000), (len(full_sf), sr_sf))

                # 2. Preparer tail reader (_read_audio_segment)
                tail = p._read_audio_segment(str(scratch), 1.5, 2.0)
                self.assertEqual(12000, len(tail))
                self.assertGreater(float(np.sqrt(np.mean(tail**2))), 0.30)

                # 3. librosa
                lib_y, lib_sr = librosa.load(str(scratch), sr=None, mono=True)
                self.assertEqual((48000, 24000), (len(lib_y), lib_sr))

                # 4. ffmpeg & ffprobe
                sr_p, dur_p, ch_p = p._probe_audio_with_ffprobe(str(scratch))
                self.assertEqual((24000, 1), (sr_p, ch_p))
                self.assertAlmostEqual(2.0, dur_p, places=2)
                ff_out = root / "ff_check.f32"
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(scratch),
                     "-f", "f32le", "-acodec", "pcm_f32le", str(ff_out)],
                    check=True,
                )
                self.assertEqual(48000, ff_out.stat().st_size // 4)

                # 5. Whisper/ASR stream produced alongside RF64 scratch
                self.assertEqual(32000, len(audio_16k))

                # 6. Diarization reader (get_diarization_audio_input)
                diar = p.get_diarization_audio_input(str(scratch))
                self.assertEqual(24000, diar["sample_rate"])
                self.assertEqual((1, 48000), tuple(diar["waveform"].shape))

                # 7. Resume check (mark_artifact_complete + is_verified_artifact)
                work = root / "work"
                identity = {"audio": {"path": str(src), "sha256": "a" * 64}, "source": None, "options": {}}
                self.manifest_mod.ensure_run_manifest(work, identity, fresh=True)
                self.manifest_mod.mark_artifact_complete(work, identity, "scratch", scratch)
                self.assertTrue(self.manifest_mod.is_verified_artifact(work, identity, "scratch", scratch))

                # 8. Batch processor duration reader on RF64
                bp_dur = self.batch_proc.get_audio_duration_seconds(str(scratch))
                self.assertAlmostEqual(2.0, bp_dur, places=2)
            finally:
                audio_16k._mmap.close()

    def test_wrong_size_riff_wav_upgrades_to_rf64_and_recovers_full_tail(self):
        p = self.preparer
        pcm = _make_distinct_pcm(2.0, 24000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrapped = root / "wrapped_24k.wav"
            _write_wrong_size_riff_wav(wrapped, pcm, sr=24000, claimed_samples=6000)

            # Confirm the bug on the wrapped RIFF file before upgrading:
            self.assertEqual(6000, sf.info(str(wrapped)).frames)
            self.assertEqual(0, len(p._read_audio_segment(str(wrapped), 1.5, 2.0)))

            # Post-write safety net upgrades wrapped RIFF WAV to RF64.
            upgraded = p.ensure_readable_scratch_wav(str(wrapped), max_bytes=32000)
            self.assertTrue(upgraded)

            # Every reader now sees all 48,000 samples (2.0s) including the tail!
            info = sf.info(str(wrapped))
            self.assertEqual("RF64", info.format)
            self.assertEqual(48000, info.frames)
            tail = p._read_audio_segment(str(wrapped), 1.5, 2.0)
            self.assertEqual(12000, len(tail))
            self.assertGreater(float(np.sqrt(np.mean(tail**2))), 0.30)
            lib_y, _ = librosa.load(str(wrapped), sr=None, mono=True)
            self.assertEqual(48000, len(lib_y))
            _sr, dur, _ch = p._probe_audio_with_ffprobe(str(wrapped))
            self.assertAlmostEqual(2.0, dur, places=2)
            bp_dur = self.batch_proc.get_audio_duration_seconds(str(wrapped))
            self.assertAlmostEqual(2.0, bp_dur, places=2)

            # A valid normal WAV under max_bytes is untouched byte-for-byte.
            normal = root / "normal_24k.wav"
            sf.write(str(normal), pcm, 24000, format="WAV", subtype="PCM_16")
            before_sha = hashlib.sha256(normal.read_bytes()).hexdigest()
            self.assertFalse(p.ensure_readable_scratch_wav(str(normal), max_bytes=200000))
            self.assertEqual(before_sha, hashlib.sha256(normal.read_bytes()).hexdigest())

    def test_only_a_header_that_hides_audio_is_repaired(self):
        p = self.preparer
        pcm = (_make_distinct_pcm() * 32767).astype("<i2").tobytes()
        full = len(pcm)
        tag = b"LIST" + struct.pack("<I", 26) + b"INFOISFT" + struct.pack("<I", 14) + b"Lavf61.1.100\0\0"

        def write(path, claimed, riff_size, tail=b""):
            path.write_bytes(b"RIFF" + struct.pack("<I", riff_size & 0xFFFFFFFF) + b"WAVEfmt "
                             + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
                             + b"data" + struct.pack("<I", claimed & 0xFFFFFFFF) + pcm + tail)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scratch.wav"
            for name, claimed, riff_size, tail, is_cut in (
                ("good", full, full + 36, b"", False),
                ("good with ffmpeg's tag", full, full + 36 + len(tag), tag, False),
                ("ffmpeg could not write the size", -1, -1, b"", False),
                ("stopped while writing", 2 * full, 2 * full + 36, b"", False),
                ("wrapped at 4 GiB", full // 4, full // 4 + 36, b"", True),
                ("size never written", 0, 36, b"", True),
            ):
                with self.subTest(name):
                    write(path, claimed, riff_size, tail)
                    before = path.read_bytes()
                    self.assertEqual(is_cut, p.is_scratch_wav_cut(path))
                    self.assertEqual(is_cut, p.ensure_readable_scratch_wav(str(path)))
                    self.assertEqual(not is_cut, before == path.read_bytes())
                    self.assertEqual(48000, sf.info(str(path)).frames)

            # The disk is full while the header is repaired: the old file stays, and no half file is left.
            write(path, full // 4, full // 4 + 36)
            before = path.read_bytes()

            def stop_half_way(command, **_options):
                Path(command[-1]).write_bytes(b"half")
                raise subprocess.CalledProcessError(1, command)

            with patch.object(p.subprocess, "run", side_effect=stop_half_way), \
                 self.assertRaises(subprocess.CalledProcessError):
                p.ensure_readable_scratch_wav(str(path))
            self.assertEqual((before, ["scratch.wav"]), (path.read_bytes(), os.listdir(tmp)))

    def test_a_decoder_that_wrapped_the_size_is_repaired_right_away(self):
        """The source's header can lie about its length, so RF64 is not always chosen before decoding."""
        p = self.preparer
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "src.wav")
            sf.write(str(source), _make_distinct_pcm(), 24000, subtype="PCM_16")
            scratch = Path(tmp, "scratch.wav")
            audio_16k = p.decode_audio_to_asr_streams(str(source), str(scratch), str(Path(tmp, "asr.f32")),
                                                      max_riff_bytes=32000)
            audio_16k._mmap.close()
            self.assertEqual(("RF64", 48000), (sf.info(str(scratch)).format, sf.info(str(scratch)).frames))
            p._ffmpeg_decode_to_wav(str(source), str(scratch), 24000, max_riff_bytes=32000)
            self.assertEqual(("RF64", 48000), (sf.info(str(scratch)).format, sf.info(str(scratch)).frames))


class LongBookPhaseTests(unittest.TestCase):
    """Run the Preparer's two phases on a short file. The size limit is lowered to one second."""

    @classmethod
    def setUpClass(cls):
        cls.preparer = _load_script("rf64_phase_preparer", "alexandria_preparer_rocm_compatible.py")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)
        self.scratch = Path("dataset_temp", "audio_24k_scratch.wav")

    def run_phase(self, phase, audio, *options, long_after=1.0, language="ja"):
        """Return the scratch files annotation got and the languages it and the ZIP writer were told."""
        p = self.preparer
        needs_rf64 = p._scratch_wav_needs_rf64
        seen = []

        def annotate(_words, _model, _chunk, scratch, **settings):
            seen.append((sf.info(str(scratch)).format, sf.info(str(scratch)).frames, settings["language"]))
            return []

        words = [{"word": "はい", "start": 0.0, "end": 0.5, "confidence": 1.0}]
        import zanoba_preparer_audio
        import zanoba_preparer_runtime
        from tests.refactor_patch_helpers import patch_family
        with contextlib.ExitStack() as patches:
            for name, value in {
                "LLAMA_CPP_AVAILABLE": True,
                "ensure_preparer_logging": lambda *_a, **_k: "fixture.log", "clear_vram": lambda *_a, **_k: None,
                "_lazy_import_torch": lambda: None, "log_torch_info": lambda *_a: None,
                "resolve_cuda_device": lambda *_a, **_k: "cpu",
            }.items():
                patches.enter_context(patch.object(zanoba_preparer_runtime, name, value))
            for name, value in {
                "acquire_run_lock": lambda *_a, **_k: 1, "annotate_chunks": annotate,
                "choose_and_transcribe": lambda *_a, **_k: (words, language), "get_missing_speech_model_message": lambda _l: None,
                "_create_zip_dataset": lambda *_a, **settings: seen.append(settings["language"]),
            }.items():
                patches.enter_context(patch.object(p, name, value))
            patches.enter_context(patch_family(
                (zanoba_preparer_audio, p), "_scratch_wav_needs_rf64",
                lambda *a, **k: needs_rf64(*a, **{**k, "max_bytes": long_after * 48000}),
            ))
            Path("model.gguf").write_bytes(b"fixture")
            patches.enter_context(patch.object(sys, "argv", [
                "preparer", "--audio", str(audio), "--model", "model.gguf", "--output", "out.zip", "--phase", phase, *options]))
            self.assertEqual(0, p.main())
        return seen

    def write_audio(self, name):
        sf.write("plain.wav", _make_distinct_pcm(), 24000, subtype="PCM_16")
        if name != "plain.wav":
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "plain.wav", name], check=True)
        return Path(name)

    def test_both_phases_keep_the_end_of_a_long_book_and_pass_its_language_on(self):
        for name in ("plain.wav", "book.m4a"):  # read by librosa, and by ffmpeg
            for long_after, expected in ((1.0, "RF64"), (10.0, "WAV")):
                for scratch_is_lost in (False, True):
                    with self.subTest(name, expected=expected, scratch_is_lost=scratch_is_lost):
                        audio = self.write_audio(name)
                        self.run_phase("asr", audio, "--force", long_after=long_after)
                        self.assertEqual(expected, sf.info(str(self.scratch)).format)
                        if scratch_is_lost:
                            self.scratch.unlink()
                        (container, frames, language), zip_language = self.run_phase(
                            "annotate", audio, "--resume", long_after=long_after)
                        self.assertEqual((expected, "ja", "ja"), (container, language, zip_language))
                        self.assertGreaterEqual(frames, 47000)

    def test_a_run_from_before_the_update_decodes_its_cut_scratch_file_again(self):
        audio = self.write_audio("book.m4a")
        self.run_phase("asr", audio, "--force")
        # What main left behind for a book over 24 h 51 min: a wrapped size, recorded as complete.
        _write_wrong_size_riff_wav(self.scratch, _make_distinct_pcm())
        manifest_path = Path("dataset_temp", ".run_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.preparer.mark_artifact_complete("dataset_temp", manifest["identity"], "scratch", str(self.scratch))
        self.assertEqual(6000, sf.info(str(self.scratch)).frames)
        with self.assertLogs("alexandria", "WARNING") as logs:
            (container, frames, _language), _zip = self.run_phase("annotate", audio, "--resume")
        self.assertIn("loses its end; decoding it again", "\n".join(logs.output))
        self.assertEqual("RF64", container)
        self.assertGreaterEqual(frames, 47000)


if __name__ == "__main__":
    unittest.main()
