"""The clone-reference gate: normalise, measure, refuse by named rule, record."""
import asyncio
import io
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent))

import voice_reference_import as vri
from routers import voice_design as voice_design_module
from tests.test_support import _Upload


def _tone(seconds, rate=24000, amp=0.5, hz=220.0):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _write(path, samples, rate=24000, subtype="PCM_16"):
    sf.write(path, samples, rate, subtype=subtype)
    return path


def _wav_bytes(samples, rate=24000):
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class MeasureAndCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _measures(self, samples, rate=24000):
        return vri.measure_reference_audio(_write(os.path.join(self.dir, "x.wav"), samples, rate))

    def test_a_clean_sentence_length_clip_passes(self):
        m = self._measures(_tone(5.0))
        self.assertEqual([], vri.check_reference_audio(m))
        self.assertEqual((24000, 5.0), (m["sample_rate"], m["duration_s"]))
        self.assertAlmostEqual(m["peak"], 0.5, places=2)
        self.assertEqual(64, len(m["sha256"]))

    def test_every_violated_rule_is_named(self):
        self.assertIn("too short", vri.check_reference_audio(self._measures(_tone(1.0)))[0])
        self.assertIn("too long", vri.check_reference_audio(self._measures(_tone(40.0)))[0])
        square = np.sign(_tone(5.0)).astype(np.float32)             # +-1.0 everywhere
        self.assertTrue(any("clipped" in p for p in vri.check_reference_audio(self._measures(square))))
        mostly_silent = np.concatenate([_tone(0.5), np.zeros(int(4.5 * 24000), np.float32)])
        self.assertTrue(any("mostly silence" in p for p in vri.check_reference_audio(self._measures(mostly_silent))))
        self.assertTrue(any("near-empty" in p for p in vri.check_reference_audio(self._measures(_tone(5.0, amp=0.01)))))
        # a clip can fail several rules at once; all are reported, not just the first
        short_and_silent = np.zeros(int(1.0 * 24000), np.float32)
        problems = vri.check_reference_audio(self._measures(short_and_silent))
        self.assertEqual(3, len(problems), problems)

    def test_normalisation_yields_24k_mono_pcm16_from_any_input(self):
        stereo = np.stack([_tone(4.0, rate=44100), _tone(4.0, rate=44100, hz=330)], axis=1)
        src = _write(os.path.join(self.dir, "in.flac"), stereo, 44100, subtype="PCM_24")
        dst = vri.normalize_reference_audio(src, os.path.join(self.dir, "out.wav"))
        with wave.open(dst, "rb") as w:
            self.assertEqual((1, 2, 24000), (w.getnchannels(), w.getsampwidth(), w.getframerate()))
        self.assertAlmostEqual(vri.measure_reference_audio(dst)["duration_s"], 4.0, places=1)

    def test_import_refuses_non_audio_and_writes_nothing(self):
        src = os.path.join(self.dir, "not_audio.wav")
        Path(src).write_bytes(b"first")
        dst = os.path.join(self.dir, "out.wav")
        measures, problems = vri.import_reference_audio(src, dst)
        self.assertEqual({}, measures)
        self.assertIn("could not decode", problems[0])
        self.assertFalse(os.path.exists(dst))


class UploadRouteTests(unittest.TestCase):
    def _upload(self, tmp, content, **fields):
        async def go():
            source = _Upload([content])
            source.filename = "Same Voice.wav"
            kwargs = {"ref_text": "Hello there.", "rights_confirmed": True}
            kwargs.update(fields)
            return await voice_design_module.clone_voices_upload(source, **kwargs)
        with patch.object(voice_design_module, "CLONE_VOICES_DIR", tmp), \
             patch.object(voice_design_module, "CLONE_VOICES_MANIFEST", os.path.join(tmp, "manifest.json")):
            return asyncio.run(go())

    def test_a_valid_clip_is_normalised_and_recorded_with_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._upload(tmp, _wav_bytes(_tone(5.0, rate=44100), 44100),
                                  source_title="My recording", source_url="https://example/x",
                                  rights_basis="own recording")
            self.assertEqual("uploaded", result["status"])
            manifest = json.loads(Path(tmp, "manifest.json").read_text(encoding="utf-8"))
            entry = manifest[0]
            self.assertEqual(result["voice_id"], entry["id"])
            self.assertTrue(entry["filename"].endswith(".wav"))
            self.assertEqual(("Hello there.", "My recording", "https://example/x", "own recording", True),
                             (entry["ref_text"], entry["source_title"], entry["source_url"],
                              entry["rights_basis"], entry["rights_confirmed"]))
            self.assertEqual(24000, entry["sample_rate"])
            self.assertAlmostEqual(entry["duration_s"], 5.0, places=1)
            self.assertEqual(entry["sha256"], vri.measure_reference_audio(os.path.join(tmp, entry["filename"]))["sha256"])
            self.assertEqual([entry["filename"], "manifest.json", "manifest.json.lock"],
                             sorted(os.listdir(tmp)))  # Stable kernel lock remains; no temp upload left.

    def test_refusals_leave_no_file_and_no_manifest_entry(self):
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                (_wav_bytes(_tone(1.0)), {}, "too short"),
                (b"first", {}, "could not decode"),
                (_wav_bytes(_tone(5.0)), {"rights_confirmed": False}, "rights_confirmed"),
                (_wav_bytes(_tone(5.0)), {"ref_text": "  "}, "ref_text"),
            ]
            for content, fields, expect in cases:
                with self.assertRaises(HTTPException) as ctx:
                    self._upload(tmp, content, **fields)
                self.assertEqual(400, ctx.exception.status_code)
                self.assertIn(expect, ctx.exception.detail)
            self.assertEqual([], os.listdir(tmp))




class ReferenceImportFailureAndBoundaryTests(unittest.TestCase):
    _upload = UploadRouteTests._upload
    def test_long_compressed_and_pcm_uploads_decode_only_a_bounded_prefix(self):
        import subprocess
        from fastapi import HTTPException
        for extension in ('flac', 'wav'):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp, 'input.' + extension)
                _write(str(src), np.zeros(120 * vri.TARGET_RATE, np.float32))
                before = src.read_bytes()
                sizes = []
                real_run = subprocess.run
                def capture(*args, **kwargs):
                    result = real_run(*args, **kwargs)
                    sizes.append(len(result.stdout))
                    return result
                with patch.object(vri.subprocess, 'run', side_effect=capture):
                    measures, problems = vri.import_reference_audio(str(src), str(Path(tmp, 'out.wav')))
                    with self.assertRaises(HTTPException) as ctx:
                        self._upload(tmp, before)
                self.assertEqual({}, measures)
                self.assertIn('too long: 120.0s', problems[0])
                self.assertIn('too long', ctx.exception.detail)
                self.assertEqual([31 * 24000 * 2] * 2, sizes)
                self.assertEqual([src.name], os.listdir(tmp))
                self.assertEqual(before, src.read_bytes())

    def test_measurement_streams_blocks_and_preserves_all_quality_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = np.concatenate([np.ones(2 * 24000), np.zeros(3 * 24000)])
            src = _write(str(Path(tmp, 'quality.wav')), samples)
            with patch.object(sf, 'read', side_effect=AssertionError('whole-file read')):
                measures = vri.measure_reference_audio(src)
            self.assertEqual(5, measures['duration_s'])
            self.assertEqual(0.6, measures['silence_ratio'])
            self.assertEqual(0.4, measures['clipping_ratio'])
            self.assertTrue(any('clipped' in p for p in vri.check_reference_audio(measures)))
            self.assertTrue(any('mostly silence' in p for p in vri.check_reference_audio(measures)))

    def test_duration_refusal_does_not_trust_container_metadata(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            src = _write(str(Path(tmp, 'long.flac')), np.zeros(120 * 24000))
            dst = str(Path(tmp, 'out.wav'))
            with patch.object(sf, 'info', return_value=SimpleNamespace(duration=1.0)):
                measures, problems = vri.import_reference_audio(src, dst)
            self.assertEqual({}, measures)
            self.assertIn('too long: at least 31.0s', problems[0])
            self.assertFalse(os.path.exists(dst))

    def test_partial_export_failure_is_reported_and_removed(self):
        from pydub import AudioSegment
        for failure in (OSError('disk full'), RuntimeError('export backend failed')):
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp, 'input.wav')
                src.write_bytes(_wav_bytes(_tone(5.0)))
                before = src.read_bytes()
                dst = Path(tmp, 'reference.wav')
                def fail_export(_audio, target, **kwargs):
                    target.write(b'partial WAV')
                    target.flush()
                    raise failure
                with patch.object(AudioSegment, 'export', fail_export):
                    measures, problems = vri.import_reference_audio(str(src), str(dst))
                self.assertEqual({}, measures)
                self.assertTrue(any(str(failure) in problem for problem in problems))
                self.assertFalse(dst.exists())
                self.assertEqual(before, src.read_bytes())

    def test_export_failure_refuses_upload_without_manifest_or_partial_audio(self):
        from fastapi import HTTPException
        from pydub import AudioSegment
        def fail_export(_audio, target, **kwargs):
            target.write(b'partial WAV')
            raise OSError('disk full')
        with tempfile.TemporaryDirectory() as tmp, patch.object(AudioSegment, 'export', fail_export):
            with self.assertRaises(HTTPException) as ctx:
                self._upload(tmp, _wav_bytes(_tone(5.0)))
            self.assertEqual(400, ctx.exception.status_code)
            self.assertIn('disk full', ctx.exception.detail)
            self.assertEqual([], os.listdir(tmp))

    def test_real_pcm_duration_limits_use_exact_frame_count(self):
        rate = vri.TARGET_RATE
        for frames, expected in ((3*rate-1, 'too short'), (3*rate, None),
                                 (30*rate, None), (30*rate+1, 'too long')):
            with self.subTest(frames=frames), tempfile.TemporaryDirectory() as tmp:
                samples = (0.5*np.sin(2*np.pi*220*np.arange(frames)/rate)).astype(np.float32)
                content = _wav_bytes(samples)
                src = Path(tmp, 'input.wav')
                src.write_bytes(content)
                measures = vri.measure_reference_audio(str(src))
                self.assertEqual(frames/rate, measures['duration_s'])
                problems = vri.check_reference_audio(measures)
                if expected:
                    self.assertTrue(any(expected in problem for problem in problems))
                    from fastapi import HTTPException
                    with self.assertRaises(HTTPException) as ctx:
                        self._upload(tmp, content)
                    self.assertIn(expected, ctx.exception.detail)
                    self.assertEqual(['input.wav'], os.listdir(tmp))
                else:
                    self.assertEqual([], problems)
                    result = self._upload(tmp, content)
                    manifest = json.loads(Path(tmp, 'manifest.json').read_text())
                    self.assertEqual(frames/rate, manifest[0]['duration_s'])
                    self.assertEqual(result['measures'], vri.measure_reference_audio(
                        str(Path(tmp, manifest[0]['filename']))))


class ReferenceImportSafetyTests(unittest.TestCase):
    """Safety tests for symlink/hardlink/FIFO/reparse refusal, atomic staging, and cleanup (#4183)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _make_good_src(self, name="good.wav", seconds=4.0):
        src = self.root / name
        _write(str(src), _tone(seconds))
        return src

    @staticmethod
    def _stat_clone(info, **overrides):
        from types import SimpleNamespace
        fields = {
            "st_mode": info.st_mode,
            "st_ino": info.st_ino,
            "st_dev": info.st_dev,
            "st_nlink": info.st_nlink,
            "st_uid": info.st_uid,
            "st_gid": info.st_gid,
            "st_size": info.st_size,
            "st_atime": info.st_atime,
            "st_mtime": info.st_mtime,
            "st_ctime": info.st_ctime,
            "st_atime_ns": info.st_atime_ns,
            "st_mtime_ns": info.st_mtime_ns,
            "st_ctime_ns": info.st_ctime_ns,
            "st_file_attributes": getattr(info, "st_file_attributes", 0),
            "st_reparse_tag": getattr(info, "st_reparse_tag", 0),
        }
        fields.update(overrides)
        return SimpleNamespace(**fields)

    def test_symlink_and_dangling_symlink_destinations_are_refused_without_touching_targets(self):
        import stat
        from tests.test_support import can_symlink

        src = self._make_good_src()
        if can_symlink():
            victim = self.root / "victim.txt"
            victim.write_bytes(b"KEEP_VICTIM")
            link_dst = self.root / "link.wav"
            link_dst.symlink_to(victim)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                vri.normalize_reference_audio(str(src), str(link_dst))
            self.assertEqual(b"KEEP_VICTIM", victim.read_bytes())
            self.assertTrue(link_dst.is_symlink())

            measures, problems = vri.import_reference_audio(str(src), str(link_dst))
            self.assertEqual({}, measures)
            self.assertTrue(any("symbolic link" in p for p in problems), problems)
            self.assertEqual(b"KEEP_VICTIM", victim.read_bytes())
            self.assertTrue(link_dst.is_symlink())

            dangling_target = self.root / "never_created.txt"
            dangling_link = self.root / "dangling.wav"
            dangling_link.symlink_to(dangling_target)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                vri.normalize_reference_audio(str(src), str(dangling_link))
            self.assertFalse(dangling_target.exists())
            self.assertTrue(dangling_link.is_symlink())

            measures, problems = vri.import_reference_audio(str(src), str(dangling_link))
            self.assertEqual({}, measures)
            self.assertTrue(any("symbolic link" in p for p in problems), problems)
            self.assertFalse(dangling_target.exists())
            self.assertTrue(dangling_link.is_symlink())
            self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

        # Portable lstat mock covers environments without symlink privileges.
        fake_dst = self.root / "mock_link.wav"
        real_lstat = os.lstat
        fake_stat = self._stat_clone(real_lstat(src), st_mode=stat.S_IFLNK | 0o777)

        def mock_lstat(path):
            if os.path.abspath(path) == os.path.abspath(fake_dst):
                return fake_stat
            return real_lstat(path)

        with patch.object(vri.os, "lstat", side_effect=mock_lstat):
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                vri.normalize_reference_audio(str(src), str(fake_dst))
            measures, problems = vri.import_reference_audio(str(src), str(fake_dst))
        self.assertEqual({}, measures)
        self.assertTrue(any("symbolic link" in p for p in problems), problems)

    def test_hardlink_destination_is_refused_and_target_stays_intact(self):
        src = self._make_good_src()
        victim = self.root / "hardlink_victim.wav"
        victim.write_bytes(b"KEEP_HARDLINK")
        hl_dst = self.root / "hardlink_dst.wav"
        os.link(victim, hl_dst)

        with self.assertRaisesRegex(ValueError, "hard link"):
            vri.normalize_reference_audio(str(src), str(hl_dst))
        self.assertEqual(b"KEEP_HARDLINK", victim.read_bytes())
        self.assertTrue(hl_dst.exists())

        measures, problems = vri.import_reference_audio(str(src), str(hl_dst))
        self.assertEqual({}, measures)
        self.assertTrue(any("hard link" in p for p in problems), problems)
        self.assertEqual(b"KEEP_HARDLINK", victim.read_bytes())
        self.assertTrue(hl_dst.exists())
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

    def test_fifo_directory_and_reparse_destinations_are_refused(self):
        import stat
        import time

        src = self._make_good_src()

        # Directory at destination.
        dir_dst = self.root / "dest_dir"
        dir_dst.mkdir()
        with self.assertRaisesRegex(ValueError, "directory"):
            vri.normalize_reference_audio(str(src), str(dir_dst))
        measures, problems = vri.import_reference_audio(str(src), str(dir_dst))
        self.assertEqual({}, measures)
        self.assertTrue(any("directory" in p for p in problems), problems)
        self.assertTrue(dir_dst.is_dir())

        # Real FIFO on POSIX must fail immediately without blocking.
        if hasattr(os, "mkfifo"):
            fifo_dst = self.root / "dest_fifo.wav"
            os.mkfifo(fifo_dst)
            started = time.monotonic()
            with self.assertRaisesRegex(ValueError, "regular file"):
                vri.normalize_reference_audio(str(src), str(fifo_dst))
            self.assertLess(time.monotonic() - started, 5.0)
            measures, problems = vri.import_reference_audio(str(src), str(fifo_dst))
            self.assertEqual({}, measures)
            self.assertTrue(any("regular file" in p for p in problems), problems)
            self.assertTrue(stat.S_ISFIFO(os.lstat(fifo_dst).st_mode))

        # Portable mocks for FIFO and Windows reparse points (both attributes and tags).
        real_lstat = os.lstat
        sample = real_lstat(src)
        cases = [
            ("fifo", {"st_mode": stat.S_IFIFO | 0o600}, "regular file"),
            ("reparse_attr", {"st_file_attributes": 0x400}, "reparse point"),
            ("reparse_symlink_tag", {"st_reparse_tag": 0xA0000003}, "reparse point"),
            ("reparse_mount_tag", {"st_reparse_tag": 0xA000000C}, "reparse point"),
        ]
        for label, overrides, expected in cases:
            with self.subTest(case=label):
                target = self.root / f"mock_{label}.wav"
                target_abs = os.path.abspath(target)
                fake_info = self._stat_clone(sample, **overrides)

                def fake_lstat(path, *, expected_abs=target_abs, info=fake_info):
                    if os.path.abspath(path) == expected_abs:
                        return info
                    return real_lstat(path)

                with patch.object(vri.os, "lstat", side_effect=fake_lstat):
                    with self.assertRaisesRegex(ValueError, expected):
                        vri.normalize_reference_audio(str(src), str(target))
                    measures, problems = vri.import_reference_audio(str(src), str(target))
                self.assertEqual({}, measures)
                self.assertTrue(any(expected in p for p in problems), problems)

    def test_invalid_destination_parents_are_refused(self):
        from tests.test_support import can_symlink

        src = self._make_good_src()

        # Missing parent directory.
        with self.assertRaisesRegex(ValueError, "parent directory"):
            vri.normalize_reference_audio(str(src), str(self.root / "missing_dir" / "out.wav"))

        # Regular file as parent.
        not_a_dir = self.root / "file_parent"
        not_a_dir.write_bytes(b"plain")
        with self.assertRaisesRegex(ValueError, "parent must be a directory"):
            vri.normalize_reference_audio(str(src), str(not_a_dir / "out.wav"))

        # Symlinked parent directory on hosts with symlink support.
        if can_symlink():
            real_dir = self.root / "real_dir"
            real_dir.mkdir()
            link_dir = self.root / "link_dir"
            link_dir.symlink_to(real_dir, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "parent directory must not be a symbolic link"):
                vri.normalize_reference_audio(str(src), str(link_dir / "out.wav"))
            self.assertEqual([], list(real_dir.iterdir()))

        # Windows junction / reparse parent directory mock.
        real_dir = self.root / "junction_dir"
        real_dir.mkdir()
        real_lstat = os.lstat
        dir_info = real_lstat(real_dir)
        for label, overrides in (
            ("reparse_attr", {"st_file_attributes": 0x410}),
            ("reparse_tag", {"st_reparse_tag": 0xA000000C}),
        ):
            with self.subTest(parent_case=label):
                fake_parent = self._stat_clone(dir_info, **overrides)
                parent_abs = os.path.abspath(real_dir)

                def fake_lstat(path, *, expected_abs=parent_abs, info=fake_parent):
                    if os.path.abspath(path) == expected_abs:
                        return info
                    return real_lstat(path)

                with patch.object(vri.os, "lstat", side_effect=fake_lstat):
                    with self.assertRaisesRegex(ValueError, "reparse point"):
                        vri.normalize_reference_audio(str(src), str(real_dir / "out.wav"))
                self.assertEqual([], list(real_dir.iterdir()))

    def test_windows_cloud_drive_zero_inode_is_allowed_when_st_dev_matches(self):
        src = self._make_good_src()
        dst = self.root / "cloud_out.wav"
        real_lstat = os.lstat
        real_fstat = os.fstat
        parent_abs = os.path.abspath(self.root)
        parent_calls = {"count": 0}

        def cloud_lstat(path):
            info = real_lstat(path)
            overrides = {"st_dev": 777, "st_ino": 0}
            if os.path.abspath(path) == parent_abs:
                parent_calls["count"] += 1
                # Simulate parent directory mtime advancing when mkstemp creates the temp file.
                overrides["st_mtime_ns"] = info.st_mtime_ns + parent_calls["count"] * 1_000_000
            return self._stat_clone(info, **overrides)

        def cloud_fstat(fd):
            return self._stat_clone(real_fstat(fd), st_dev=777, st_ino=0)

        with patch.object(vri.os, "lstat", side_effect=cloud_lstat), \
             patch.object(vri.os, "fstat", side_effect=cloud_fstat):
            measures, problems = vri.import_reference_audio(str(src), str(dst))

        self.assertEqual([], problems)
        self.assertEqual(24000, measures["sample_rate"])
        self.assertAlmostEqual(4.0, measures["duration_s"], places=1)
        self.assertTrue(dst.is_file())
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

    def test_windows_cloud_drive_zero_inode_refuses_st_dev_and_metadata_changes(self):
        src = self._make_good_src()
        dst = self.root / "cloud_swap.wav"
        real_lstat = os.lstat
        real_fstat = os.fstat
        parent_abs = os.path.abspath(self.root)
        parent_seen = {"count": 0}

        def parent_dev_changes(path):
            info = real_lstat(path)
            dev = 777
            if os.path.abspath(path) == parent_abs:
                parent_seen["count"] += 1
                if parent_seen["count"] >= 2:
                    dev = 888
            return self._stat_clone(info, st_dev=dev, st_ino=0)

        def cloud_fstat(fd):
            return self._stat_clone(real_fstat(fd), st_dev=777, st_ino=0)

        with patch.object(vri.os, "lstat", side_effect=parent_dev_changes), \
             patch.object(vri.os, "fstat", side_effect=cloud_fstat):
            with self.assertRaisesRegex(ValueError, "parent directory changed"):
                vri.normalize_reference_audio(str(src), str(dst))
        self.assertFalse(dst.exists())
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

        # Existing regular file on cloud drive (st_ino == 0) whose mtime changes before replace.
        dst.write_bytes(b"ORIGINAL_CLOUD_FILE")
        dst_abs = os.path.abspath(dst)
        dst_seen = {"count": 0}

        def dst_mtime_changes(path):
            info = real_lstat(path)
            overrides = {"st_dev": 777, "st_ino": 0}
            if os.path.abspath(path) == dst_abs:
                dst_seen["count"] += 1
                if dst_seen["count"] >= 2:
                    overrides["st_mtime_ns"] = info.st_mtime_ns + 5_000_000_000
            return self._stat_clone(info, **overrides)

        with patch.object(vri.os, "lstat", side_effect=dst_mtime_changes), \
             patch.object(vri.os, "fstat", side_effect=cloud_fstat):
            with self.assertRaisesRegex(ValueError, "destination changed"):
                vri.normalize_reference_audio(str(src), str(dst))
        self.assertEqual(b"ORIGINAL_CLOUD_FILE", dst.read_bytes())
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

    def test_atomic_staging_fsyncs_file_and_parent_dir_and_replaces_existing_regular_file(self):
        src = self._make_good_src()
        dst = self.root / "existing.wav"
        dst.write_bytes(b"OLD_CONTENT")
        events = []
        real_mkstemp = tempfile.mkstemp
        real_fsync = os.fsync
        real_replace = os.replace

        def track_mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            events.append(("mkstemp", os.path.dirname(path), os.path.basename(path)))
            return fd, path

        def track_fsync(fd):
            st = os.fstat(fd)
            import stat as stat_mod
            kind = "dir" if stat_mod.S_ISDIR(st.st_mode) else "file"
            events.append(("fsync", kind))
            return real_fsync(fd)

        def track_replace(a, b):
            events.append(("replace", os.path.basename(a), os.path.basename(b)))
            return real_replace(a, b)

        with patch.object(vri.tempfile, "mkstemp", side_effect=track_mkstemp), \
             patch.object(vri.os, "fsync", side_effect=track_fsync), \
             patch.object(vri.os, "replace", side_effect=track_replace):
            returned = vri.normalize_reference_audio(str(src), str(dst))

        self.assertEqual(str(dst), returned)
        self.assertEqual("mkstemp", events[0][0])
        self.assertEqual(os.path.abspath(self.root), os.path.abspath(events[0][1]))
        self.assertTrue(events[0][2].startswith(".ref_import_"))
        self.assertEqual(("fsync", "file"), events[1])
        self.assertEqual("replace", events[2][0])
        self.assertEqual(events[0][2], events[2][1])
        self.assertEqual("existing.wav", events[2][2])
        if os.name != "nt":
            self.assertEqual(("fsync", "dir"), events[3])
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])
        self.assertEqual(24000, vri.measure_reference_audio(str(dst))["sample_rate"])

    def test_staging_cleans_up_temp_file_and_fd_on_base_exception_and_preserves_existing_dst(self):
        from pydub import AudioSegment

        src = self._make_good_src()
        dst = self.root / "keep.wav"
        dst.write_bytes(b"KEEP_EXISTING")

        for exc in (KeyboardInterrupt("stop"), SystemExit(2)):
            with self.subTest(exc=type(exc).__name__):
                def interrupt_export(_audio, target, *, err=exc, **kwargs):
                    target.write(b"partial")
                    target.flush()
                    raise err

                with patch.object(AudioSegment, "export", interrupt_export):
                    with self.assertRaises(type(exc)):
                        vri.normalize_reference_audio(str(src), str(dst))
                self.assertEqual(b"KEEP_EXISTING", dst.read_bytes())
                self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

        # fdopen failure must close raw mkstemp fd and unlink staged file.
        opened_fds = []
        closed_fds = []
        real_mkstemp = tempfile.mkstemp
        real_close = os.close
        real_fdopen = os.fdopen

        def track_mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            opened_fds.append(fd)
            return fd, path

        def track_close(fd):
            if fd in opened_fds:
                closed_fds.append(fd)
            return real_close(fd)

        def fail_write_fdopen(fd, mode="r", *args, **kwargs):
            if "w" in mode:
                raise RuntimeError("fdopen failed")
            return real_fdopen(fd, mode, *args, **kwargs)

        with patch.object(vri.tempfile, "mkstemp", side_effect=track_mkstemp), \
             patch.object(vri.os, "fdopen", side_effect=fail_write_fdopen), \
             patch.object(vri.os, "close", side_effect=track_close):
            with self.assertRaisesRegex(ValueError, "fdopen failed"):
                vri.normalize_reference_audio(str(src), str(dst))
        self.assertTrue(opened_fds)
        self.assertEqual(opened_fds, closed_fds)
        self.assertEqual(b"KEEP_EXISTING", dst.read_bytes())
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

    def test_toctou_changes_before_replace_are_refused(self):
        from pydub import AudioSegment

        src = self._make_good_src()
        real_export = AudioSegment.export

        # 1. dst appears while staging.
        dst_appear = self.root / "appear.wav"

        def create_dst_during_export(audio_obj, target, **kwargs):
            real_export(audio_obj, target, **kwargs)
            dst_appear.write_bytes(b"RACED_FILE")

        with patch.object(AudioSegment, "export", create_dst_during_export):
            with self.assertRaisesRegex(ValueError, "appeared during normalisation"):
                vri.normalize_reference_audio(str(src), str(dst_appear))
        self.assertEqual(b"RACED_FILE", dst_appear.read_bytes())
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

        # 2. Existing dst is swapped to a different inode while staging.
        dst_swap = self.root / "swap.wav"
        dst_swap.write_bytes(b"BEFORE_SWAP")

        def swap_dst_during_export(audio_obj, target, **kwargs):
            real_export(audio_obj, target, **kwargs)
            replacement = self.root / "other_file.wav"
            replacement.write_bytes(b"NEW_OWNER")
            os.replace(replacement, dst_swap)

        with patch.object(AudioSegment, "export", swap_dst_during_export):
            with self.assertRaisesRegex(ValueError, "destination changed"):
                vri.normalize_reference_audio(str(src), str(dst_swap))
        self.assertEqual(b"NEW_OWNER", dst_swap.read_bytes())
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

        # 3. Existing dst disappears while staging.
        dst_gone = self.root / "gone.wav"
        dst_gone.write_bytes(b"TEMPORARY")

        def remove_dst_during_export(audio_obj, target, **kwargs):
            real_export(audio_obj, target, **kwargs)
            dst_gone.unlink()

        with patch.object(AudioSegment, "export", remove_dst_during_export):
            with self.assertRaisesRegex(ValueError, "destination changed"):
                vri.normalize_reference_audio(str(src), str(dst_gone))
        self.assertFalse(dst_gone.exists())
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

        # 4. Staged temp file is replaced by a hard link before os.replace.
        dst_tmp_race = self.root / "tmp_race.wav"
        extra_link = self.root / "extra_link.wav"

        def hardlink_tmp_during_export(audio_obj, target, **kwargs):
            real_export(audio_obj, target, **kwargs)
            tmp_files = [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")]
            self.assertEqual(1, len(tmp_files))
            os.link(tmp_files[0], extra_link)

        with patch.object(AudioSegment, "export", hardlink_tmp_during_export):
            with self.assertRaisesRegex(ValueError, "staged audio file changed"):
                vri.normalize_reference_audio(str(src), str(dst_tmp_race))
        self.assertFalse(dst_tmp_race.exists())
        extra_link.unlink()
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

    def test_import_reference_audio_removes_orphan_dst_on_any_failure_and_reraises_non_valueerror(self):
        src = self._make_good_src()

        # Failures raised by measure_reference_audio after normalization succeeds.
        for failure in (
            RuntimeError("boom"),
            OSError("read error"),
            sf.SoundFileError("corrupt"),
            KeyboardInterrupt("cancel"),
            SystemExit(3),
        ):
            with self.subTest(measure_failure=type(failure).__name__):
                dst = self.root / f"orphan_{type(failure).__name__}.wav"
                with patch.object(vri, "measure_reference_audio", side_effect=failure):
                    with self.assertRaises(type(failure)) as ctx:
                        vri.import_reference_audio(str(src), str(dst))
                self.assertIs(failure, ctx.exception)
                self.assertFalse(dst.exists())
                self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

        # ValueError from measure_reference_audio returns ({}, [reason]) and cleans up dst.
        dst_val = self.root / "orphan_val.wav"
        with patch.object(vri, "measure_reference_audio", side_effect=ValueError("bad measure")):
            measures, problems = vri.import_reference_audio(str(src), str(dst_val))
        self.assertEqual({}, measures)
        self.assertEqual(["bad measure"], problems)
        self.assertFalse(dst_val.exists())

        # Failure raised by check_reference_audio also cleans up dst and re-raises.
        dst_chk = self.root / "orphan_check.wav"
        with patch.object(vri, "check_reference_audio", side_effect=RuntimeError("check boom")):
            with self.assertRaisesRegex(RuntimeError, "check boom"):
                vri.import_reference_audio(str(src), str(dst_chk))
        self.assertFalse(dst_chk.exists())

        # Failure raised by normalize_reference_audio after writing partial dst cleans up dst.
        dst_partial = self.root / "partial_norm.wav"

        def write_and_crash(_src, target, *_args):
            Path(target).write_bytes(b"partial bytes")
            raise RuntimeError("norm crash")

        with patch.object(vri, "normalize_reference_audio", side_effect=write_and_crash):
            with self.assertRaisesRegex(RuntimeError, "norm crash"):
                vri.import_reference_audio(str(src), str(dst_partial))
        self.assertFalse(dst_partial.exists())

        # Pre-existing untouched regular dst is preserved if decode fails before replacement.
        bad_src = self.root / "bad_decode.wav"
        bad_src.write_bytes(b"not audio")
        keep_dst = self.root / "preexisting.wav"
        keep_dst.write_bytes(b"KEEP_PREEXISTING")
        measures, problems = vri.import_reference_audio(str(bad_src), str(keep_dst))
        self.assertEqual({}, measures)
        self.assertTrue(any("could not decode" in p for p in problems), problems)
        self.assertEqual(b"KEEP_PREEXISTING", keep_dst.read_bytes())

        # Post-normalize swap to symlink or hard link must not be unlinked by cleanup.
        from tests.test_support import can_symlink
        if can_symlink():
            victim = self.root / "post_swap_victim.txt"
            victim.write_bytes(b"SAFE")
            dst_swap_link = self.root / "post_swap_link.wav"

            def swap_to_link_then_fail(_path):
                dst_swap_link.unlink()
                dst_swap_link.symlink_to(victim)
                raise RuntimeError("measure after link swap")

            with patch.object(vri, "measure_reference_audio", side_effect=swap_to_link_then_fail):
                with self.assertRaisesRegex(RuntimeError, "measure after link swap"):
                    vri.import_reference_audio(str(src), str(dst_swap_link))
            self.assertTrue(dst_swap_link.is_symlink())
            self.assertEqual(b"SAFE", victim.read_bytes())
            dst_swap_link.unlink()

        hl_target = self.root / "post_swap_hl.wav"
        dst_swap_hl = self.root / "post_swap_hl_dst.wav"

        def add_hardlink_then_fail(_path):
            os.link(dst_swap_hl, hl_target)
            raise RuntimeError("measure after hardlink")

        with patch.object(vri, "measure_reference_audio", side_effect=add_hardlink_then_fail):
            with self.assertRaisesRegex(RuntimeError, "measure after hardlink"):
                vri.import_reference_audio(str(src), str(dst_swap_hl))
        self.assertTrue(dst_swap_hl.exists())
        self.assertTrue(hl_target.exists())
        dst_swap_hl.unlink()
        hl_target.unlink()

    def test_source_and_measure_reject_symlink_fifo_directory_reparse_and_races(self):
        import errno
        import stat
        import time
        from tests.test_support import can_symlink

        good = self._make_good_src()
        dst = self.root / "out_from_bad_src.wav"

        # Directory as src / measure path.
        src_dir = self.root / "src_dir"
        src_dir.mkdir()
        with self.assertRaisesRegex(ValueError, "directory"):
            vri.normalize_reference_audio(str(src_dir), str(dst))
        with self.assertRaisesRegex(ValueError, "directory"):
            vri.measure_reference_audio(str(src_dir))

        # Real symlink as src / measure path.
        if can_symlink():
            src_link = self.root / "src_link.wav"
            src_link.symlink_to(good)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                vri.normalize_reference_audio(str(src_link), str(dst))
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                vri.measure_reference_audio(str(src_link))
            self.assertFalse(dst.exists())

        # Real FIFO as src / measure path must refuse immediately without hanging.
        if hasattr(os, "mkfifo"):
            fifo_src = self.root / "src_fifo.wav"
            os.mkfifo(fifo_src)
            started = time.monotonic()
            with self.assertRaisesRegex(ValueError, "regular file"):
                vri.normalize_reference_audio(str(fifo_src), str(dst))
            with self.assertRaisesRegex(ValueError, "regular file"):
                vri.measure_reference_audio(str(fifo_src))
            self.assertLess(time.monotonic() - started, 5.0)

        # Windows reparse point on src / measure path.
        real_lstat = os.lstat
        reparse_src = self._stat_clone(real_lstat(good), st_file_attributes=0x400)

        def mock_reparse_lstat(path):
            if os.path.abspath(path) == os.path.abspath(good):
                return reparse_src
            return real_lstat(path)

        with patch.object(vri.os, "lstat", side_effect=mock_reparse_lstat):
            with self.assertRaisesRegex(ValueError, "reparse point"):
                vri.normalize_reference_audio(str(good), str(dst))
            with self.assertRaisesRegex(ValueError, "reparse point"):
                vri.measure_reference_audio(str(good))

        # O_NOFOLLOW and O_NONBLOCK flags are passed to os.open and fstat identity mismatch closes fd.
        seen_flags = []
        real_open = os.open

        def spy_open(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            return real_open(path, flags, *args, **kwargs)

        with patch.object(vri.os, "open", side_effect=spy_open):
            vri.measure_reference_audio(str(good))
        self.assertTrue(seen_flags)
        if hasattr(os, "O_NOFOLLOW"):
            self.assertTrue(seen_flags[0] & os.O_NOFOLLOW)
        if hasattr(os, "O_NONBLOCK"):
            self.assertTrue(seen_flags[0] & os.O_NONBLOCK)

        # Open-time lstat/fstat mismatch closes fd and refuses read.
        opened_fds = []
        closed_fds = []
        real_close = os.close

        def track_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            opened_fds.append(fd)
            return fd

        def track_close(fd):
            if fd in opened_fds:
                closed_fds.append(fd)
            return real_close(fd)

        real_fstat = os.fstat

        def mismatched_open_fstat(fd):
            st = real_fstat(fd)
            return self._stat_clone(st, st_ino=st.st_ino + 1)

        with patch.object(vri.os, "open", side_effect=track_open), \
             patch.object(vri.os, "close", side_effect=track_close), \
             patch.object(vri.os, "fstat", side_effect=mismatched_open_fstat):
            with self.assertRaisesRegex(ValueError, "changed while opening"):
                vri.measure_reference_audio(str(good))
        self.assertEqual(opened_fds, closed_fds)

        # fdopen failure inside _open_regular_read_stream closes the raw fd cleanly.
        opened_fds.clear()
        closed_fds.clear()
        with patch.object(vri.os, "open", side_effect=track_open), \
             patch.object(vri.os, "close", side_effect=track_close), \
             patch.object(vri.os, "fdopen", side_effect=RuntimeError("read fdopen failed")):
            with self.assertRaisesRegex(RuntimeError, "read fdopen failed"):
                vri.measure_reference_audio(str(good))
        self.assertTrue(opened_fds)
        self.assertEqual(opened_fds, closed_fds)

        # _fsync_parent_dir uses O_NOFOLLOW and O_DIRECTORY on POSIX.
        if os.name != "nt":
            dir_open_flags = []

            def spy_dir_open(path, flags, *args, **kwargs):
                dir_open_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)

            with patch.object(vri.os, "open", side_effect=spy_dir_open):
                vri._fsync_parent_dir(str(self.root))
            self.assertEqual(1, len(dir_open_flags))
            if hasattr(os, "O_NOFOLLOW"):
                self.assertTrue(dir_open_flags[0] & os.O_NOFOLLOW)
            if hasattr(os, "O_DIRECTORY"):
                self.assertTrue(dir_open_flags[0] & os.O_DIRECTORY)

        # O_NOFOLLOW ELOOP / O_NONBLOCK ENXIO open errors convert to clean ValueError.
        for code in (errno.ELOOP, getattr(errno, "ENXIO", errno.ELOOP)):
            with self.subTest(errno=code), patch.object(
                vri.os, "open", side_effect=OSError(code, "special file", str(good))
            ):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    vri.measure_reference_audio(str(good))

        # Source swapped during decode is rejected.
        real_run = vri.subprocess.run

        def swap_src_during_run(*args, **kwargs):
            result = real_run(*args, **kwargs)
            other = self.root / "replacement_src.wav"
            other.write_bytes(good.read_bytes())
            os.replace(other, good)
            return result

        with patch.object(vri.subprocess, "run", side_effect=swap_src_during_run):
            with self.assertRaisesRegex(ValueError, "changed during decode"):
                vri.normalize_reference_audio(str(good), str(dst))
        self.assertFalse(dst.exists())

        # Post-read fstat mismatch in measure_reference_audio is rejected.
        fstat_calls = {"count": 0}

        def mutated_fstat(fd):
            st = real_fstat(fd)
            fstat_calls["count"] += 1
            if fstat_calls["count"] >= 3:
                return self._stat_clone(st, st_size=st.st_size + 16)
            return st

        with patch.object(vri.os, "fstat", side_effect=mutated_fstat):
            with self.assertRaisesRegex(ValueError, "changed during measurement"):
                vri.measure_reference_audio(str(good))

    def test_error_messages_do_not_leak_host_filesystem_paths(self):
        import errno
        import subprocess

        secret_dir = self.root / "private_host_dir_marker_9182"
        secret_dir.mkdir()
        bad_src = secret_dir / "corrupt_input.wav"
        bad_src.write_bytes(b"definitely not audio")
        dst = secret_dir / "out.wav"

        for channel in ("mix", "left"):
            with self.subTest(channel=channel):
                measures, problems = vri.import_reference_audio(str(bad_src), str(dst), channel=channel)
                self.assertEqual({}, measures)
                self.assertTrue(problems)
                self.assertIn("could not decode audio", problems[0])
                self.assertNotIn("private_host_dir_marker_9182", problems[0])
                self.assertNotIn(str(self.root), problems[0])
                self.assertFalse(dst.exists())

        # TimeoutExpired error must not leak command argv / path.
        good = self._make_good_src()
        with patch.object(
            vri.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(["ffmpeg", "-i", str(secret_dir / "x.wav")], 60),
        ):
            _, problems = vri.import_reference_audio(str(good), str(dst))
        self.assertIn("decoder timed out", problems[0])
        self.assertNotIn("private_host_dir_marker_9182", problems[0])

        # Missing source file must not leak full path.
        missing = secret_dir / "missing.wav"
        _, problems = vri.import_reference_audio(str(missing), str(dst))
        self.assertIn("could not decode audio", problems[0])
        self.assertNotIn("private_host_dir_marker_9182", problems[0])

        # os.replace OSError with filename must not leak full path.
        with patch.object(
            vri.os,
            "replace",
            side_effect=PermissionError(errno.EACCES, "Permission denied", str(dst)),
        ):
            _, problems = vri.import_reference_audio(str(good), str(dst))
        self.assertIn("could not normalise audio", problems[0])
        self.assertNotIn("private_host_dir_marker_9182", problems[0])

    def test_in_place_normalization_and_long_destination_filename_succeed(self):
        # In-place normalize (src == dst, single regular file).
        clip = self._make_good_src("inplace.wav", seconds=4.0)
        measures, problems = vri.import_reference_audio(str(clip), str(clip))
        self.assertEqual([], problems)
        self.assertEqual(24000, measures["sample_rate"])
        self.assertAlmostEqual(4.0, measures["duration_s"], places=1)

        # Long 240-byte filename succeeds because staging temp name does not embed dst basename.
        long_dst = self.root / ("a" * 236 + ".wav")
        measures, problems = vri.import_reference_audio(str(clip), str(long_dst))
        self.assertEqual([], problems)
        self.assertTrue(long_dst.is_file())
        self.assertEqual([], [p for p in self.root.iterdir() if p.name.startswith(".ref_import_")])

    def test_invalid_path_arguments_and_non_finite_duration_metadata_handled_cleanly(self):
        from types import SimpleNamespace

        good = self._make_good_src()
        for bad_path in (None, 123, b"bytes.wav", "", "nul\x00.wav", ".", "..", str(self.root) + os.sep):
            with self.subTest(bad_path=repr(bad_path)):
                with self.assertRaises(ValueError):
                    vri.normalize_reference_audio(good, bad_path)
                with self.assertRaises(ValueError):
                    vri.measure_reference_audio(bad_path)
                measures, problems = vri.import_reference_audio(good, bad_path)
                self.assertEqual({}, measures)
                self.assertTrue(problems)

        # Non-finite sf.info duration on an oversized clip falls back cleanly.
        long_src = _write(str(self.root / "long_inf.wav"), np.zeros(35 * 24000, np.float32))
        dst = self.root / "long_out.wav"
        with patch.object(sf, "info", return_value=SimpleNamespace(duration=float("inf"))):
            measures, problems = vri.import_reference_audio(str(long_src), str(dst))
        self.assertEqual({}, measures)
        self.assertIn("too long: at least 31.0s", problems[0])
        self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
