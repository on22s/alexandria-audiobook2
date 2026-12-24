"""Tests for >24h 51m (>4 GiB) 24 kHz scratch WAV RF64 handling (#3945)."""

import hashlib
import importlib.util
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from hypothesis import example, given, strategies as st
import librosa
import numpy as np
import soundfile as sf

from tests import hypothesis_profile  # noqa: F401  # registers repo Hypothesis profile

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
        cls.batch_proc = _load_script("rf64_batch_proc", "alexandria_batch_processor.py")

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


if __name__ == "__main__":
    unittest.main()
