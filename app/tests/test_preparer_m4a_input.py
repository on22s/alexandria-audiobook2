"""Tests for M4A and M4B audio input support in the Preparer (#3939)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
import numpy as np
import soundfile as sf

from tests import hypothesis_profile  # noqa: F401
from tests import test_preparer_run_state as support

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import alexandria_batch_processor as batch
from tests.refactor_patch_helpers import patch_family
import zanoba_preparer_annotation
import zanoba_preparer_runtime
import zanoba_preparer_transcription

preparer = support.preparer


def _make_synthetic_m4a(path: Path, *, duration: float = 2.0, with_cover: bool = False) -> None:
    if with_cover:
        cover = path.with_suffix(".png")
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=blue:s=32x32:d=1",
                "-frames:v", "1", str(cover),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
                "-i", str(cover),
                "-map", "0:a:0", "-map", "1:v:0",
                "-c:a", "aac", "-c:v", "png", "-disposition:v:0", "attached_pic",
                "-f", "ipod", str(path),
            ],
            check=True,
        )
        cover.unlink(missing_ok=True)
    else:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
                "-c:a", "aac", "-f", "ipod", str(path),
            ],
            check=True,
        )


class PreparerM4aInputTests(unittest.TestCase):
    @example(data=b"\x00\x00\x00\x20ftypM4A \x00\x00\x00\x00")
    @example(data=b"RIFF\x24\x00\x00\x00WAVEfmt ")
    @example(data=b"RIFF\x24\x00\x00\x00AVI ")
    @given(data=st.binary(max_size=64))
    def test_ffmpeg_input_args_passes_ignore_length_only_for_riff_wav(self, data: bytes):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "input.bin"
            sample.write_bytes(data)
            expected_wav = len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"
            self.assertEqual(expected_wav, preparer._is_riff_wav(str(sample)))
            args = preparer._ffmpeg_input_args(str(sample))
            if expected_wav:
                self.assertEqual(["-ignore_length", "1", "-i", str(sample)], args)
            else:
                self.assertEqual(["-i", str(sample)], args)

    def test_m4a_and_m4b_with_cover_validate_and_decode_real_audio(self):
        for name, with_cover in (("synthetic.m4a", False), ("synthetic.m4b", True), ("日本語_café.m4a", False)):
            with self.subTest(name=name, with_cover=with_cover), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                audio = root / name
                _make_synthetic_m4a(audio, duration=2.0, with_cover=with_cover)
                model = root / "model.gguf"
                model.write_bytes(b"fixture")
                args = SimpleNamespace(
                    audio=str(audio), model=str(model),
                    fallback_model=None, source=None, phase="asr",
                )
                duration = preparer.validate_inputs(args)
                self.assertGreater(duration, 1.5)
                self.assertLess(duration, 2.5)

                scratch = root / "scratch.wav"
                asr_raw = root / "asr.f32"
                samples_16k = preparer.decode_audio_to_asr_streams(
                    str(audio), str(scratch), str(asr_raw),
                )
                try:
                    self.assertGreater(len(samples_16k), 28000)
                    self.assertGreater(float(np.max(np.abs(samples_16k))), 0.05)
                finally:
                    samples_16k._mmap.close()

                info = sf.info(str(scratch))
                self.assertEqual(24000, info.samplerate)
                self.assertEqual(1, info.channels)
                self.assertGreater(info.duration, 1.5)

                direct_wav = root / "direct.wav"
                preparer._ffmpeg_decode_to_wav(str(audio), str(direct_wav), 24000, mono=True)
                self.assertGreater(sf.info(str(direct_wav)).duration, 1.5)

    def test_asr_phase_loads_short_m4a_through_ffmpeg_without_librosa(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = Path.cwd()
            os.chdir(tmp)
            captured = []

            def fake_transcribe(samples, *args, **kwargs):
                captured.append((len(samples), float(np.max(np.abs(samples)))))
                return ([{"word": "hello", "start": 0.0, "end": 0.5, "confidence": 1.0}], "en")

            try:
                audio = Path(tmp) / "short.m4a"
                _make_synthetic_m4a(audio, duration=2.0)
                with patch.object(sys, "argv", ["preparer", "--audio", str(audio), "--phase", "asr"]), \
                     patch.object(preparer, "acquire_run_lock", return_value=1), \
                     patch.object(zanoba_preparer_runtime, "ensure_preparer_logging", return_value="fixture.log"), \
                     patch.object(preparer, "get_run_identity", return_value={"audio": "m4a"}), \
                     patch_family((zanoba_preparer_annotation, preparer), "ensure_run_manifest"), \
                     patch.object(preparer, "validate_scratch_path"), \
                     patch.object(zanoba_preparer_runtime, "_lazy_import_torch"), \
                     patch.object(zanoba_preparer_runtime, "_lazy_import_librosa", side_effect=AssertionError("must not call librosa for m4a")), \
                     patch.object(zanoba_preparer_runtime, "resolve_cuda_device", return_value="cpu"), \
                     patch.object(zanoba_preparer_runtime, "log_torch_info"), \
                     patch.object(preparer, "mark_artifact_complete"), \
                     patch_family((zanoba_preparer_transcription, preparer), "get_missing_speech_model_message", return_value=None), \
                     patch.object(preparer, "choose_and_transcribe", side_effect=fake_transcribe), \
                     patch.object(zanoba_preparer_runtime, "clear_vram"):
                    rc = preparer.main()
                self.assertEqual(0, rc)
                self.assertEqual(1, len(captured))
                self.assertGreater(captured[0][0], 28000)
                self.assertGreater(captured[0][1], 0.05)
                self.assertTrue(Path("dataset_temp/audio_24k_scratch.wav").is_file())
            finally:
                os.chdir(old_cwd)

    def test_annotate_phase_recreates_missing_m4a_scratch_through_ffmpeg_without_librosa(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = Path.cwd()
            os.chdir(tmp)
            recreated = []

            def fake_annotate(word_segments, model_path, chunk_size, scratch_path, **kwargs):
                info = sf.info(scratch_path)
                recreated.append((info.samplerate, info.channels, info.duration))
                return []

            try:
                audio = Path(tmp) / "short.m4a"
                model = Path(tmp) / "model.gguf"
                output = Path(tmp) / "out.zip"
                _make_synthetic_m4a(audio, duration=2.0)
                model.write_bytes(b"fixture")
                temp_dir = Path("dataset_temp")
                temp_dir.mkdir()
                (temp_dir / "asr_segments.json").write_text(
                    '{"detected_lang": "en", "word_segments": [{"word": "hello", "start": 0.0, "end": 0.5}], '
                    '"audio_duration": 15.0, "expected_duration": 30.0}',
                    encoding="utf-8",
                )
                with patch.object(preparer.logger, "warning") as warning, patch.object(sys, "argv", [
                        "preparer", "--audio", str(audio), "--model", str(model),
                        "--output", str(output), "--phase", "annotate", "--resume"]), \
                     patch.object(zanoba_preparer_runtime, "LLAMA_CPP_AVAILABLE", True), \
                     patch.object(preparer, "acquire_run_lock", return_value=1), \
                     patch.object(zanoba_preparer_runtime, "ensure_preparer_logging", return_value="fixture.log"), \
                     patch.object(preparer, "get_run_identity", return_value={"audio": "m4a"}), \
                     patch_family((zanoba_preparer_annotation, preparer), "ensure_run_manifest"), \
                     patch.object(preparer, "is_verified_artifact", side_effect=lambda _d, _i, name, _p: name == "asr"), \
                     patch.object(preparer, "validate_scratch_path"), \
                     patch.object(preparer, "mark_artifact_complete"), \
                     patch.object(zanoba_preparer_runtime, "_lazy_import_librosa",
                                  side_effect=AssertionError("must not call librosa for m4a")), \
                     patch.object(preparer, "annotate_chunks", side_effect=fake_annotate), \
                     patch.object(preparer, "_create_zip_dataset"):
                    rc = preparer.main()
                self.assertEqual(0, rc)
                self.assertEqual(1, len(recreated))
                self.assertEqual((24000, 1), recreated[0][:2])
                self.assertGreater(recreated[0][2], 1.5)
                # The user sees at the end of the log, also after a resume, that audio is missing.
                self.assertIn("Only 15.0s of 30.0s could be read", warning.call_args.args[0])
            finally:
                os.chdir(old_cwd)

    def test_a_cut_m4a_says_how_much_is_missing(self):
        for expected, decoded, warns in ((30.0, 14.8, True), (30.0, 29.0, False), (0.0, 30.0, False),
                                         (36000.0, 35990.0, False), (36000.0, 30000.0, True)):
            with self.subTest(expected=expected, decoded=decoded), \
                 patch.object(preparer.logger, "warning") as warning:
                preparer.warn_if_audio_is_cut(expected, decoded)
                self.assertEqual(warns, warning.called)

    def _get_cut_warnings(self, path, read_seconds):
        args = SimpleNamespace(audio=str(path), model=str(path), fallback_model=None, source=None, phase="asr")
        with patch.object(preparer.logger, "warning") as warning:
            preparer.warn_if_audio_is_cut(preparer.validate_inputs(args), read_seconds, str(path))
        return [call.args[0] for call in warning.call_args_list]

    def test_good_files_without_a_length_and_with_two_tags_do_not_warn_as_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 44100
            t = np.arange(8 * sr) / sr
            noise = np.random.default_rng(7).standard_normal(len(t))
            ref = root / "ref.wav"
            sf.write(str(ref), np.concatenate(
                [np.zeros(2 * sr), 0.2 * np.sin(2 * np.pi * 300 * t) + 0.15 * noise]), sr, subtype="PCM_16")

            def encode(*args):
                return subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(ref), *args, "-"],
                                      check=True, capture_output=True, stdin=subprocess.DEVNULL).stdout

            tag = b"ID3\x03\x00\x00\x00\x00\x02\x00" + bytes(256)
            joined = b"".join(encode("-c:a", codec, "-f", "ogg") for codec in ("libvorbis", "libopus"))
            mp3 = encode("-c:a", "libmp3lame", "-q:a", "4", "-write_xing", "0", "-f", "mp3")
            cases = {"piped.flac": (encode("-f", "flac"), 10.0), "piped.wav": (encode("-f", "wav"), 10.0),
                     "joined.ogg": (joined, 20.0), "two_tags.mp3": (tag + tag + mp3, 10.0)}
            for name, (data, seconds) in cases.items():
                with self.subTest(name=name):
                    path = root / name
                    path.write_bytes(data)
                    self.assertEqual([], self._get_cut_warnings(path, seconds))

    def test_a_cut_wav_says_how_much_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for subtype in ("PCM_16", "PCM_24", "FLOAT"):
                with self.subTest(subtype=subtype):
                    whole, cut = root / "whole.wav", root / "cut.wav"
                    sf.write(str(whole), np.zeros((30 * 8000, 2)), 8000, subtype=subtype)
                    data = whole.read_bytes()
                    cut.write_bytes(data[:len(data) // 2])
                    self.assertEqual([], self._get_cut_warnings(whole, 30.0))
                    warnings = self._get_cut_warnings(cut, sf.info(str(cut)).duration)
                    self.assertEqual(1, len(warnings))
                    self.assertIn("of 30.0s could be read", warnings[0])

    def test_wav_header_length_ignores_only_the_sizes_that_mean_unknown(self):
        info = {"format": "WAV", "subtype": "PCM_16", "samplerate": 44100, "channels": 2}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "book.wav")
            for size, chunk, changed, known in (
                    (0x7FFFEFFF, b"", {}, True), (0x7FFFF000, b"", {}, False), (0x7FFFFFFF, b"", {}, False),
                    (0x80000000, b"", {}, True), (0xC0000000, b"", {}, True), (0xFFFFFEFF, b"", {}, True),
                    (0xFFFFFF00, b"", {}, False), (0xFFFFFFFF, b"", {}, False),
                    (4000, b"LIST\x03\x00\x00\x00abc\x00", {}, True),  # an odd chunk has one byte of padding
                    (4000, b"", {"samplerate": 0}, False), (4000, b"", {"channels": 0}, False),
                    (4000, b"", {"subtype": "MS_ADPCM"}, False), (4000, b"", {"format": "FLAC"}, False)):
                with self.subTest(size=hex(size), chunk=chunk, changed=changed):
                    path.write_bytes(b"RIFF\x24\x00\x00\x00WAVE" + chunk + b"data" + size.to_bytes(4, "little"))
                    seconds = support.preparer.get_declared_wav_duration(str(path), SimpleNamespace(**{**info, **changed}))
                    self.assertEqual(size / (44100 * 4) if known else 0.0, seconds)

    def test_good_vbr_mp3_without_xing_ogg_and_m4a_edit_list_do_not_warn_as_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr = 44100
            quiet = np.zeros(2 * sr, dtype=np.float32)
            t = np.arange(8 * sr) / sr
            rng = np.random.default_rng(7)
            rich = (0.2 * np.sin(2 * np.pi * 300 * t) + 0.15 * rng.standard_normal(len(t))).astype(np.float32)
            ref = root / "ref.wav"
            sf.write(str(ref), np.concatenate([quiet, rich]), sr, subtype="PCM_16")

            vbr_noxing = root / "vbr_noxing.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(ref), "-c:a", "libmp3lame", "-q:a", "4", "-write_xing", "0", str(vbr_noxing)],
                check=True,
            )
            ogg = root / "good.ogg"
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(ref), "-c:a", "libvorbis", "-q:a", "4", str(ogg)],
                check=True,
            )
            m4a_src = root / "good.m4a"
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(ref), "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(m4a_src)],
                check=True,
            )
            m4a_elst = root / "good_elst.m4a"
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(m4a_src), "-ss", "0.5", "-c:a", "copy", "-movflags", "+faststart", str(m4a_elst)],
                check=True,
            )
            self.assertTrue(preparer._is_mp3_without_duration_header(str(vbr_noxing)))
            self.assertFalse(preparer._is_mp3_without_duration_header(str(ogg)))
            # libsndfile stops at its guess of the length, so ffmpeg must read this file.
            for path, expected in ((vbr_noxing, True), (ogg, False), (ref, False)):
                self.assertEqual(expected, preparer.needs_ffmpeg_loader(str(path), False, 10.0, "mix"))
            # Good files that hide their missing length: a stream recorded from inside a frame, text or
            # zeros in front, an empty Xing header, and two joined files, where the header covers only the first.
            subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(ref), "-c:a", "libmp3lame",
                            "-q:a", "4", "-id3v2_version", "0", str(root / "xing.mp3")], check=True)
            with_header, bare = (root / "xing.mp3").read_bytes(), vbr_noxing.read_bytes()
            bare = bare[bare.index(b"\xff\xfb"):]
            count = with_header.index(b"Xing") + 8
            for name, data in {"inside a frame": bare[200:], "text": b"downloaded page\r\n" * 4 + bare, "zeros": bytes(3000) + bare,
                               "empty header": with_header[:count] + bytes(4) + with_header[count + 4:]}.items():
                with self.subTest(name), patch.object(preparer.logger, "warning") as warning:
                    path = root / "odd.mp3"
                    path.write_bytes(data)
                    self.assertTrue(preparer.needs_ffmpeg_loader(str(path), False, 10.0, "mix"))
                    preparer.warn_if_audio_is_cut(1000.0, 10.0, str(path))
                    warning.assert_not_called()
            (root / "joined.mp3").write_bytes(with_header * 2)
            self.assertTrue(preparer.needs_ffmpeg_loader(str(root / "joined.mp3"), False, 10.0, "mix"))
            with patch.object(preparer.shutil, "which", return_value=None):
                self.assertFalse(preparer.needs_ffmpeg_loader(str(root / "xing.mp3"), False, 10.0, "mix"))
            self.assertFalse(preparer._is_mp3_without_duration_header(str(m4a_elst)))

            # Even when libsndfile overestimates the Xing-less VBR MP3, warn_if_audio_is_cut stays silent.
            with patch.object(preparer.logger, "warning") as warning:
                preparer.warn_if_audio_is_cut(sf.info(str(vbr_noxing)).duration, 10.0, str(vbr_noxing))
                preparer.warn_if_audio_is_cut(sf.info(str(ogg)).duration, 10.0, str(ogg))
                preparer.warn_if_audio_is_cut(preparer._probe_audio_with_ffprobe(str(m4a_elst))[1], 9.49, str(m4a_elst))
                warning.assert_not_called()

            # A real MP3 with a Xing header still warns when cut.
            mp3_xing = root / "with_xing.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(ref), "-c:a", "libmp3lame", "-b:a", "96k", str(mp3_xing)],
                check=True,
            )
            cut_mp3 = root / "cut_xing.mp3"
            raw = mp3_xing.read_bytes()
            cut_mp3.write_bytes(raw[: len(raw) // 2])
            self.assertFalse(preparer._is_mp3_without_duration_header(str(cut_mp3)))
            with patch.object(preparer.logger, "warning") as warning:
                preparer.warn_if_audio_is_cut(10.0, 5.0, str(cut_mp3))
                warning.assert_called_once()
                preparer.warn_if_audio_is_cut(1000.0, 991.0, str(cut_mp3))
                warning.assert_called_once()
                preparer.warn_if_audio_is_cut(1000.0, 989.0, str(cut_mp3))
                self.assertEqual(2, warning.call_count)

    def test_cut_m4a_warning_reaches_preparer_tab_log(self):
        import core
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full_m4a = root / "full.m4a"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
                    "-c:a", "aac", "-movflags", "+faststart", "-f", "ipod", str(full_m4a),
                ],
                check=True,
            )
            cut_m4a = root / "cut.m4a"
            raw = full_m4a.read_bytes()
            cut_m4a.write_bytes(raw[: len(raw) // 2])
            runner = root / "run_asr_cut.py"
            runner.write_text(
                "import sys\n"
                "from unittest.mock import patch\n"
                f"sys.path.insert(0, {str(ROOT)!r})\n"
                "import alexandria_preparer_rocm_compatible as p\n"
                "import zanoba_preparer_runtime as rt\n"
                "def fake(samples, *a, **k): return ([{'word':'hi','start':0.0,'end':0.5,'confidence':1.0}], 'en')\n"
                "with patch.object(rt, '_lazy_import_torch'), \\\n"
                "     patch.object(rt, 'resolve_cuda_device', return_value='cpu'), \\\n"
                "     patch.object(rt, 'log_torch_info'), \\\n"
                "     patch.object(p, 'get_missing_speech_model_message', return_value=None), \\\n"
                "     patch.object(p, 'choose_and_transcribe', side_effect=fake), \\\n"
                "     patch.object(rt, 'clear_vram'):\n"
                "    sys.exit(p.main())\n",
                encoding="utf-8",
            )
            state = {"running": True, "logs": [], "status": "running", "cancel": False, "process": None}
            rc, _ = core._stream_subprocess_to_logs(
                [sys.executable, "-u", str(runner), "--audio", str(cut_m4a), "--phase", "asr"],
                str(root), state,
            )
            self.assertEqual(0, rc)
            matched = [line for line in state["logs"] if "could be read" in line]
            self.assertTrue(matched, state["logs"])
            self.assertIn("of 10.0s", matched[0])

    def test_two_audio_streams_use_the_stream_that_was_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "two.m4a"
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                 "-f", "lavfi", "-i", "sine=frequency=880:duration=5",
                 "-map", "0:a", "-map", "1:a", "-c:a", "aac", "-ac:a:1", "2",
                 "-disposition:a:0", "0", "-disposition:a:1", "default", "-f", "ipod", str(audio)], check=True)
            samples = preparer.decode_audio_to_asr_streams(str(audio), str(root / "s.wav"), str(root / "a.f32"))
            try:
                self.assertAlmostEqual(preparer._probe_audio_with_ffprobe(audio)[1], len(samples) / 16000, delta=0.2)
            finally:
                samples._mmap.close()

    def test_missing_ffprobe_is_not_called_a_bad_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "book.m4a"
            _make_synthetic_m4a(audio)
            args = SimpleNamespace(audio=str(audio), model=None, fallback_model=None, source=None, phase="asr")
            with patch.object(preparer.subprocess, "run", side_effect=FileNotFoundError("ffprobe")), \
                 self.assertLogs(preparer.logger, "ERROR") as logs, self.assertRaises(SystemExit):
                preparer.validate_inputs(args)
            self.assertIn("Install ffmpeg and ffprobe", "\n".join(logs.output))
            self.assertNotIn("Invalid audio file", "\n".join(logs.output))

    def test_corrupt_empty_and_video_only_m4a_are_still_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.gguf"
            model.write_bytes(b"fixture")

            corrupt = root / "corrupt.m4a"
            corrupt.write_text("not actually an audio file", encoding="utf-8")

            empty = root / "empty.m4a"
            empty.write_bytes(b"")

            video_only = root / "video_only.m4a"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=32x32:d=1",
                    "-an", "-c:v", "mpeg4", "-f", "mp4", str(video_only),
                ],
                check=True,
            )

            for bad in (corrupt, empty, video_only):
                with self.subTest(bad=bad.name):
                    args = SimpleNamespace(
                        audio=str(bad), model=str(model),
                        fallback_model=None, source=None, phase="asr",
                    )
                    with self.assertRaises(SystemExit) as caught:
                        preparer.validate_inputs(args)
                    self.assertEqual(1, caught.exception.code)

    def test_batch_processor_accepts_m4a_and_m4b_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.gguf"
            model.write_bytes(b"fixture")
            m4a = root / "book1.m4a"
            m4b = root / "book2.m4b"
            _make_synthetic_m4a(m4a, duration=1.5)
            _make_synthetic_m4a(m4b, duration=1.5, with_cover=True)
            processor = batch.BatchProcessor(str(model))
            valid = processor.validate_files([str(m4a), str(m4b)])
            self.assertEqual([str(m4a), str(m4b)], valid)

    def test_ffprobe_falls_back_to_format_duration_when_stream_duration_is_na(self):
        payload = '{"streams":[{"sample_rate":"44100","channels":2,"duration":"N/A"}],"format":{"duration":"12.5"}}'
        fake = subprocess.CompletedProcess(["ffprobe"], 0, stdout=payload, stderr="")
        with patch.object(preparer.subprocess, "run", return_value=fake):
            self.assertEqual((44100, 12.5, 2), preparer._probe_audio_with_ffprobe("fixture.m4b"))


if __name__ == "__main__":
    unittest.main()
