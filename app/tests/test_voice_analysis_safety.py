"""Regression and property tests for #4049: temp-file cleanup, bounded ZIP reads, and atomic audit writes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import errno
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
import warnings
import zipfile

from hypothesis import example, given, strategies as st
import numpy as np
import soundfile as sf

import tests.hypothesis_profile  # noqa: F401
from voicelab_settings import get_deduped_zip_name


ROOT = Path(__file__).resolve().parents[2]
VOICE_ANALYSIS_PATH = ROOT / "tools" / "voice_lab" / "voice_analysis.py"
AUDIT_DATASETS_PATH = ROOT / "tools" / "voice_lab" / "audit_voice_datasets.py"
STUB_PLOT_MODULES = ("matplotlib", "matplotlib.pyplot", "pandas", "seaborn")


def load_voice_analysis_module(name: str = "voice_analysis_safety_under_test"):
    spec = importlib.util.spec_from_file_location(name, VOICE_ANALYSIS_PATH)
    module = importlib.util.module_from_spec(spec)
    stubs = {mod: MagicMock() for mod in STUB_PLOT_MODULES}
    stubs["matplotlib.pyplot"].subplots.side_effect = lambda *_a, **_kw: (Mock(), Mock())
    stubs["matplotlib"].pyplot = stubs["matplotlib.pyplot"]
    stubs["seaborn"].color_palette.side_effect = lambda _pal, count: ["red"] * count
    # Save and restore only the stubbed plot keys so C extensions (such as
    # torch or numpy) imported during exec_module are never evicted from a
    # shared test shard, and SciPy never sees a fake torch.Tensor.
    saved = {key: sys.modules.get(key) for key in stubs}
    sys.modules.update(stubs)
    try:
        with warnings.catch_warnings():
            spec.loader.exec_module(module)
    finally:
        for key, previous in saved.items():
            if previous is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = previous
    return module


def load_audit_datasets_module(name: str = "audit_voice_datasets_safety_under_test"):
    spec = importlib.util.spec_from_file_location(name, AUDIT_DATASETS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


voice_analysis = load_voice_analysis_module()
audit_datasets = load_audit_datasets_module()


def make_wav_bytes(samples: np.ndarray, sample_rate: int = 16000, subtype: str = "PCM_16") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype=subtype)
    return buf.getvalue()


def make_fixture_model(root: Path) -> SimpleNamespace:
    artifact = root / "embedding.ckpt"
    if not artifact.exists():
        artifact.write_bytes(b"fixture model weights")
    return SimpleNamespace(
        _alexandria_model_id="fixture-ecapa",
        _alexandria_state_sha256="1" * 64,
        _alexandria_model_files={"embedding": artifact},
        _alexandria_dependency_versions={"fixture": "1"},
    )


class ApplyUniqueCopySafetyTests(unittest.TestCase):
    def _setup_single_zip_tree(self, root: Path, narrator_name: str = "narrator", zip_name: str = "book.zip",
                               value: float = 0.25):
        zips = root / "zips"
        narrator = zips / narrator_name
        narrator.mkdir(parents=True, exist_ok=True)
        dedup_out = root / "dedup_out"
        dedup_out.mkdir(exist_ok=True)
        zip_path = narrator / zip_name
        wav_bytes = make_wav_bytes(np.full(160, value, dtype=np.float32))
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("train/one.wav", wav_bytes)
        deduped = zips / "_deduped"
        deduped.mkdir(exist_ok=True)
        dest_path = deduped / get_deduped_zip_name(narrator_name, zip_name)
        return zips, dedup_out, zip_path, deduped, dest_path

    def _assert_failure_mode_cleans_up(self, mode: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zips, dedup_out, _zip_path, deduped, dest_path = self._setup_single_zip_tree(root)
            prior_bytes = b"prior published dataset"
            dest_path.write_bytes(prior_bytes)
            unrelated = deduped / "unrelated.tmp"
            unrelated.write_bytes(b"other tool temp")
            model = make_fixture_model(root)
            created_temps: list[Path] = []
            staged_fds: set[int] = set()
            real_mkstemp = tempfile.mkstemp
            real_fdopen = os.fdopen
            real_copyfileobj = shutil.copyfileobj
            real_fsync = os.fsync
            real_copystat = shutil.copystat
            real_replace = os.replace
            closed_fds: list[int] = []
            real_close = os.close

            def record_mkstemp(*args, **kwargs):
                fd, path = real_mkstemp(*args, **kwargs)
                if Path(path).parent == deduped:
                    created_temps.append(Path(path))
                    staged_fds.add(fd)
                return fd, path

            def failing_fdopen(fd, *args, **kwargs):
                if fd in staged_fds:
                    raise OSError("fdopen failure")
                return real_fdopen(fd, *args, **kwargs)

            def track_close(fd):
                if fd in staged_fds:
                    closed_fds.append(fd)
                return real_close(fd)

            def failing_copy(src, dst, length=0):
                dst.write(b"partial copy")
                raise OSError("disk full during copy")

            def failing_fsync(fd):
                if fd in staged_fds:
                    raise OSError("fsync failure")
                return real_fsync(fd)

            def failing_copystat(src, dst, **kwargs):
                raise OSError("copystat failure")

            def failing_replace(src, dst):
                if Path(dst) == dest_path:
                    if mode == "replace_interrupt":
                        raise KeyboardInterrupt()
                    raise OSError("replace failure")
                return real_replace(src, dst)

            expected_exc = KeyboardInterrupt if mode == "replace_interrupt" else OSError
            with patch.object(voice_analysis, "extract_embedding",
                              side_effect=lambda wav, sr, m, d: np.array([float(wav[0]), float(sr)])), \
                 patch.object(voice_analysis, "tqdm", side_effect=lambda items, **_kw: items), \
                 patch.object(tempfile, "mkstemp", side_effect=record_mkstemp), \
                 patch.object(os, "fdopen",
                              side_effect=failing_fdopen if mode == "fdopen" else real_fdopen), \
                 patch.object(os, "close", side_effect=track_close), \
                 patch.object(shutil, "copyfileobj",
                              side_effect=failing_copy if mode == "copyfileobj" else real_copyfileobj), \
                 patch.object(os, "fsync",
                              side_effect=failing_fsync if mode == "fsync" else real_fsync), \
                 patch.object(shutil, "copystat",
                              side_effect=failing_copystat if mode == "copystat" else real_copystat), \
                 patch.object(os, "replace",
                              side_effect=failing_replace if mode.startswith("replace_") else real_replace), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(expected_exc):
                    voice_analysis.run_dedup(model, "cpu", zips, dedup_out)

            self.assertEqual(1, len(created_temps), "apply_unique_copy must stage via mkstemp")
            if mode == "fdopen":
                self.assertEqual(1, len(closed_fds), "unowned mkstemp fd must be closed before unlink")
            else:
                self.assertEqual([], closed_fds, "owned fdopen descriptor must not be double-closed")
            self.assertFalse(created_temps[0].exists(), "staged temp file leaked on failure")
            self.assertFalse(dest_path.with_suffix(dest_path.suffix + ".tmp").exists())
            self.assertEqual(prior_bytes, dest_path.read_bytes())
            self.assertEqual(b"other tool temp", unrelated.read_bytes())
            self.assertEqual({dest_path.name, unrelated.name}, {p.name for p in deduped.iterdir()})

    def test_apply_unique_copy_cleans_up_temp_on_failures_and_interrupt(self):
        for mode in ("fdopen", "copyfileobj", "fsync", "copystat", "replace_oserror", "replace_interrupt"):
            with self.subTest(mode=mode):
                self._assert_failure_mode_cleans_up(mode)

    def test_apply_unique_copy_uses_short_fixed_prefix_and_fsyncs_before_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            long_narrator = "narrator_" + ("a" * 45)
            long_zip = "volume_" + ("b" * 45) + ".zip"
            zips, dedup_out, zip_path, deduped, dest_path = self._setup_single_zip_tree(
                root, narrator_name=long_narrator, zip_name=long_zip)
            self.assertGreater(len(dest_path.name), 100)
            model = make_fixture_model(root)
            events: list[tuple[str, str]] = []
            mkstemp_calls: list[dict] = []
            real_mkstemp = tempfile.mkstemp
            real_fdopen = os.fdopen
            real_open = os.open
            real_close = os.close
            real_fsync = os.fsync
            real_replace = os.replace
            staged_info: dict[str, object] = {}
            active_dir_fds: set[int] = set()
            dir_closed: list[int] = []
            original_mtime = 1_700_000_123
            os.utime(zip_path, (original_mtime, original_mtime))

            def track_mkstemp(*args, **kwargs):
                fd, path = real_mkstemp(*args, **kwargs)
                if Path(path).parent == deduped:
                    mkstemp_calls.append({"args": args, "kwargs": kwargs, "path": Path(path)})
                    staged_info["fd"] = fd
                    staged_info["path"] = Path(path)
                    staged_info["active"] = True
                return fd, path

            def track_fdopen(fd, *args, **kwargs):
                stream = real_fdopen(fd, *args, **kwargs)
                if staged_info.get("active") and fd == staged_info.get("fd"):
                    real_flush = stream.flush

                    def track_flush():
                        if staged_info.get("active"):
                            events.append(("flush", str(staged_info["path"])))
                        return real_flush()

                    stream.flush = track_flush
                return stream

            def track_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if Path(path) == deduped:
                    active_dir_fds.add(fd)
                return fd

            def track_close(fd):
                if fd in active_dir_fds:
                    active_dir_fds.remove(fd)
                    dir_closed.append(fd)
                    events.append(("dir_close", str(deduped)))
                return real_close(fd)

            def track_fsync(fd):
                if staged_info.get("active") and fd == staged_info.get("fd"):
                    events.append(("fsync", str(staged_info["path"])))
                    staged_info["active"] = False
                elif fd in active_dir_fds:
                    events.append(("dir_fsync", str(deduped)))
                return real_fsync(fd)

            def track_replace(src, dst):
                if Path(dst) == dest_path:
                    staged_info["active"] = False
                    events.append(("replace", str(src)))
                return real_replace(src, dst)

            with patch.object(voice_analysis, "extract_embedding",
                              side_effect=lambda wav, sr, m, d: np.array([float(wav[0]), float(sr)])), \
                 patch.object(voice_analysis, "tqdm", side_effect=lambda items, **_kw: items), \
                 patch.object(tempfile, "mkstemp", side_effect=track_mkstemp), \
                 patch.object(os, "fdopen", side_effect=track_fdopen), \
                 patch.object(os, "open", side_effect=track_open), \
                 patch.object(os, "close", side_effect=track_close), \
                 patch.object(os, "fsync", side_effect=track_fsync), \
                 patch.object(os, "replace", side_effect=track_replace), \
                 redirect_stdout(io.StringIO()):
                voice_analysis.run_dedup(model, "cpu", zips, dedup_out)

            self.assertEqual(1, len(mkstemp_calls))
            call = mkstemp_calls[0]
            temp_path: Path = call["path"]
            prefix = call["kwargs"].get("prefix", "")
            self.assertEqual(deduped, temp_path.parent)
            self.assertTrue(prefix and len(prefix) <= 16, f"expected short fixed prefix, got {prefix!r}")
            self.assertNotIn(dest_path.stem[:20], temp_path.name)
            self.assertLessEqual(len(temp_path.name), 32)
            expected_events = [("flush", str(temp_path)), ("fsync", str(temp_path)), ("replace", str(temp_path))]
            if os.name != "nt":
                expected_events += [("dir_fsync", str(deduped)), ("dir_close", str(deduped))]
                self.assertEqual(1, len(dir_closed))
                self.assertEqual(set(), active_dir_fds)
            self.assertEqual(expected_events, events)
            self.assertEqual(zip_path.read_bytes(), dest_path.read_bytes())
            self.assertAlmostEqual(original_mtime, dest_path.stat().st_mtime, places=2)
            self.assertEqual({dest_path.name}, {p.name for p in deduped.iterdir()})

    def _assert_dir_fsync_case(self, label: str, code: int, should_raise: bool) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zips, dedup_out, zip_path, deduped, dest_path = self._setup_single_zip_tree(root)
            model = make_fixture_model(root)
            real_open, real_close, real_fsync = os.open, os.close, os.fsync
            active_dir_fds: set[int] = set()
            closed_dir_fds: list[int] = []
            dir_open_flags: list[int] = []

            def track_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if Path(path) == deduped:
                    active_dir_fds.add(fd)
                    dir_open_flags.append(flags)
                return fd

            def track_close(fd):
                if fd in active_dir_fds:
                    active_dir_fds.remove(fd)
                    closed_dir_fds.append(fd)
                return real_close(fd)

            def fail_dir_fsync(fd):
                if fd in active_dir_fds:
                    raise OSError(code, label)
                return real_fsync(fd)

            with patch.object(voice_analysis, "extract_embedding",
                              side_effect=lambda wav, sr, m, d: np.array([float(wav[0]), float(sr)])), \
                 patch.object(voice_analysis, "tqdm", side_effect=lambda items, **_kw: items), \
                 patch.object(os, "open", side_effect=track_open), \
                 patch.object(os, "close", side_effect=track_close), \
                 patch.object(os, "fsync", side_effect=fail_dir_fsync), \
                 redirect_stdout(io.StringIO()):
                if should_raise and os.name != "nt":
                    with self.assertRaises(OSError) as ctx:
                        voice_analysis.run_dedup(model, "cpu", zips, dedup_out)
                    self.assertEqual(code, ctx.exception.errno)
                else:
                    voice_analysis.run_dedup(model, "cpu", zips, dedup_out)

            if os.name != "nt":
                self.assertEqual(1, len(closed_dir_fds))
                self.assertEqual(set(), active_dir_fds)
                if hasattr(os, "O_DIRECTORY"):
                    self.assertEqual(1, len(dir_open_flags))
                    self.assertTrue(dir_open_flags[0] & os.O_DIRECTORY)
            self.assertEqual(zip_path.read_bytes(), dest_path.read_bytes())
            self.assertEqual({dest_path.name}, {p.name for p in deduped.iterdir()})

    def test_apply_unique_copy_dir_fsync_ignores_unsupported_and_propagates_eio(self):
        cases = [
            ("einval", errno.EINVAL, False),
            ("eio", errno.EIO, True),
            ("enospc", errno.ENOSPC, True),
        ]
        for label, attr in (("enotsup", "ENOTSUP"), ("enosys", "ENOSYS")):
            code = getattr(errno, attr, None)
            if code is not None:
                cases.append((label, code, False))
        for label, code, should_raise in cases:
            with self.subTest(case=label):
                self._assert_dir_fsync_case(label, code, should_raise)

    def test_apply_unique_copy_unlink_permission_error_retries_after_chmod(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zips, dedup_out, _zip_path, deduped, dest_path = self._setup_single_zip_tree(root)
            model = make_fixture_model(root)
            created: list[Path] = []
            chmod_modes: list[int] = []
            unlink_attempts = [0]
            real_mkstemp = tempfile.mkstemp
            real_replace = os.replace
            real_unlink = Path.unlink
            real_chmod = os.chmod

            def track_mkstemp(*args, **kwargs):
                fd, path = real_mkstemp(*args, **kwargs)
                if Path(path).parent == deduped:
                    created.append(Path(path))
                return fd, path

            def fail_replace(src, dst):
                if Path(dst) == dest_path:
                    raise OSError(errno.EXDEV, "force cleanup")
                return real_replace(src, dst)

            def flaky_unlink(self_path, *args, **kwargs):
                if self_path in created and unlink_attempts[0] == 0:
                    unlink_attempts[0] += 1
                    raise PermissionError(errno.EACCES, "read-only temp")
                return real_unlink(self_path, *args, **kwargs)

            def track_chmod(path, mode, *args, **kwargs):
                if Path(path) in created:
                    chmod_modes.append(mode)
                return real_chmod(path, mode, *args, **kwargs)

            with patch.object(voice_analysis, "extract_embedding",
                              side_effect=lambda wav, sr, m, d: np.array([float(wav[0]), float(sr)])), \
                 patch.object(voice_analysis, "tqdm", side_effect=lambda items, **_kw: items), \
                 patch.object(tempfile, "mkstemp", side_effect=track_mkstemp), \
                 patch.object(os, "replace", side_effect=fail_replace), \
                 patch.object(Path, "unlink", flaky_unlink), \
                 patch.object(os, "chmod", side_effect=track_chmod), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(OSError):
                    voice_analysis.run_dedup(model, "cpu", zips, dedup_out)

            self.assertEqual(1, len(created))
            self.assertEqual(1, unlink_attempts[0])
            self.assertIn(0o600, chmod_modes)
            self.assertFalse(created[0].exists())

    def test_apply_unique_copy_concurrent_writers_use_distinct_temp_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zips_a, out_a, zip_a, _deduped_a, _dest_a = self._setup_single_zip_tree(root / "a", value=0.25)
            zips_b, out_b, zip_b, _deduped_b, _dest_b = self._setup_single_zip_tree(root / "b", value=-0.25)
            shared_deduped = root / "shared_deduped"
            shared_deduped.mkdir()
            shared_target = shared_deduped / "shared_target.zip"
            model = make_fixture_model(root)
            barrier = threading.Barrier(2, timeout=10)
            staged_paths: list[Path] = []
            staged_payloads: list[bytes] = []
            lock = threading.Lock()
            real_mkstemp = tempfile.mkstemp
            real_replace = os.replace
            expected_payloads = {zip_a.read_bytes(), zip_b.read_bytes()}

            def track_mkstemp(*args, **kwargs):
                fd, path = real_mkstemp(*args, **kwargs)
                if Path(path).parent == shared_deduped:
                    with lock:
                        staged_paths.append(Path(path))
                return fd, path

            def synced_replace(src, dst):
                if Path(dst) == shared_target:
                    barrier.wait()
                    with lock:
                        staged_payloads.append(Path(src).read_bytes())
                return real_replace(src, dst)

            def run_one(zips_root: Path, out_dir: Path):
                voice_analysis.run_dedup(model, "cpu", zips_root, out_dir)

            with patch.object(voice_analysis, "extract_embedding",
                              side_effect=lambda wav, sr, m, d: np.array([float(wav[0]), float(sr)])), \
                 patch.object(voice_analysis, "tqdm", side_effect=lambda items, **_kw: items), \
                 patch.object(voice_analysis, "get_deduped_zip_name", return_value=str(shared_target)), \
                 patch.object(tempfile, "mkstemp", side_effect=track_mkstemp), \
                 patch.object(os, "replace", side_effect=synced_replace), \
                 redirect_stdout(io.StringIO()), \
                 ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(run_one, zips_a, out_a)
                f2 = pool.submit(run_one, zips_b, out_b)
                f1.result(timeout=15)
                f2.result(timeout=15)

            self.assertEqual(2, len(staged_paths))
            self.assertEqual(2, len(set(staged_paths)), "concurrent copies collided on the same temp file")
            self.assertEqual(expected_payloads, set(staged_payloads))
            self.assertIn(shared_target.read_bytes(), expected_payloads)
            self.assertEqual({shared_target.name}, {p.name for p in shared_deduped.iterdir()})

    def test_apply_unique_copy_multi_zip_unique_cluster_cleans_up_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zips, dedup_out, zip_one, deduped, dest_one = self._setup_single_zip_tree(
                root, zip_name="alpha.zip", value=0.25)
            zip_two = zips / "narrator" / "beta.zip"
            with zipfile.ZipFile(zip_two, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("train/one.wav", make_wav_bytes(np.full(160, -0.25, dtype=np.float32)))
            dest_two = deduped / get_deduped_zip_name("narrator", "beta.zip")
            model = make_fixture_model(root)
            created: list[Path] = []
            real_mkstemp = tempfile.mkstemp
            real_replace = os.replace

            def track_mkstemp(*args, **kwargs):
                fd, path = real_mkstemp(*args, **kwargs)
                if Path(path).parent == deduped:
                    created.append(Path(path))
                return fd, path

            def fail_second_replace(src, dst):
                if Path(dst) == dest_two:
                    raise OSError("second unique copy failed")
                return real_replace(src, dst)

            with patch.object(voice_analysis, "extract_embedding",
                              side_effect=lambda wav, sr, m, d: np.array([1.0, 0.0]) if wav[0] > 0 else np.array([0.0, 1.0])), \
                 patch.object(voice_analysis, "tqdm", side_effect=lambda items, **_kw: items), \
                 patch.object(voice_analysis, "cluster_voices", return_value=([[0], [1]], [])), \
                 patch.object(tempfile, "mkstemp", side_effect=track_mkstemp), \
                 patch.object(os, "replace", side_effect=fail_second_replace), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(OSError, "second unique copy failed"):
                    voice_analysis.run_dedup(model, "cpu", zips, dedup_out)

            self.assertEqual(2, len(created))
            self.assertTrue(all(not p.exists() for p in created))
            self.assertEqual(zip_one.read_bytes(), dest_one.read_bytes())
            self.assertEqual({dest_one.name}, {p.name for p in deduped.iterdir()})


class BoundedZipReadTests(unittest.TestCase):
    def test_load_wav_from_zip_rejects_oversize_before_decompression(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.zip"
            wav_bytes = make_wav_bytes(np.full(1600, 0.1, dtype=np.float32))
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("train/clip.wav", wav_bytes)
            limit = len(wav_bytes) - 1
            with patch.object(voice_analysis, "MAX_WAV_MEMBER_BYTES", limit), \
                 patch.object(zipfile.ZipFile, "open",
                              side_effect=AssertionError("must reject oversize member before decompression")):
                with self.assertRaisesRegex(ValueError, f"exceeds {limit}-byte limit"):
                    voice_analysis.load_wav_from_zip(str(path), "train/clip.wav")
                with zipfile.ZipFile(path) as archive:
                    with self.assertRaisesRegex(ValueError, f"exceeds {limit}-byte limit"):
                        voice_analysis.load_wav_from_zip(str(path), "train/clip.wav", archive=archive)
            with patch.object(zipfile.ZipFile, "open",
                              side_effect=AssertionError("must reject oversize member before decompression")):
                with self.assertRaisesRegex(ValueError, f"exceeds {limit}-byte limit"):
                    voice_analysis.load_wav_from_zip(str(path), "train/clip.wav", max_bytes=limit)

    def test_load_wav_from_zip_caps_spoofed_header_zip_bomb(self):
        source = io.BytesIO(b"x" * 2048)
        reader = Mock(wraps=source.read)
        source.read = reader
        fake_archive = SimpleNamespace(
            getinfo=lambda _name: SimpleNamespace(file_size=1),
            open=Mock(return_value=source),
        )
        with patch.object(voice_analysis, "MAX_WAV_MEMBER_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "exceeds 64-byte limit"):
                voice_analysis.load_wav_from_zip("unused.zip", "train/bomb.wav", archive=fake_archive)
        reader.assert_called_once_with(65)

    def test_load_wav_from_zip_valid_wavs_preserve_samples_and_borrow_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.zip"
            mono_16k = np.linspace(-0.25, 0.25, 320, dtype=np.float32)
            stereo_16k = np.column_stack((mono_16k + 0.05, mono_16k - 0.05)).astype(np.float32)
            mono_24k = np.sin(np.linspace(0.0, 2.0 * np.pi, 480, dtype=np.float32)).astype(np.float32) * 0.2
            mono_bytes = make_wav_bytes(mono_16k, 16000, subtype="FLOAT")
            stereo_bytes = make_wav_bytes(stereo_16k, 16000, subtype="FLOAT")
            hi_bytes = make_wav_bytes(mono_24k, 24000, subtype="FLOAT")
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("train/mono.wav", mono_bytes)
                zf.writestr("train/stereo.wav", stereo_bytes)
                zf.writestr("train/hi.wav", hi_bytes)

            wav_direct, sr_direct = voice_analysis.load_wav_from_zip(str(path), "train/mono.wav")
            self.assertEqual(16000, sr_direct)
            np.testing.assert_allclose(mono_16k, wav_direct, atol=1e-6)

            with zipfile.ZipFile(path) as archive:
                wav_stereo, sr_stereo = voice_analysis.load_wav_from_zip(
                    str(path), "train/stereo.wav", archive=archive)
                self.assertEqual(16000, sr_stereo)
                np.testing.assert_allclose(stereo_16k.mean(axis=1), wav_stereo, atol=1e-6)

                wav_hi, sr_hi = voice_analysis.load_wav_from_zip(
                    str(path), "train/hi.wav", sr_target=16000, archive=archive)
                self.assertEqual(16000, sr_hi)
                self.assertEqual(320, len(wav_hi))

    def test_run_dedup_and_run_analyze_handle_oversized_member_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zips = root / "zips"
            narrator = zips / "PrivateNarrator"
            narrator.mkdir(parents=True)
            deduped = zips / "_deduped"
            deduped.mkdir()
            prior = deduped / "existing.zip"
            prior.write_bytes(b"keep prior output")
            zip_path = narrator / "book.zip"
            small_wav = make_wav_bytes(np.full(160, 0.2, dtype=np.float32))
            big_wav = make_wav_bytes(np.full(4000, 0.2, dtype=np.float32))
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("train/small.wav", small_wav)
                zf.writestr("train/huge.wav", big_wav)
            limit = len(small_wav) + 16
            self.assertLess(limit, len(big_wav))

            actual_open = zipfile.ZipFile.open
            opened_names: list[str] = []

            def spy_open(zf_obj, member, *args, **kwargs):
                name = member.filename if isinstance(member, zipfile.ZipInfo) else member
                opened_names.append(name)
                return actual_open(zf_obj, member, *args, **kwargs)

            model = make_fixture_model(root)
            dedup_out = root / "dedup_out"
            dedup_logs = io.StringIO()
            quiet_tqdm = Mock(side_effect=lambda items, **_kw: items)
            quiet_tqdm.write = lambda message: dedup_logs.write(message + "\n")
            with patch.object(voice_analysis, "MAX_WAV_MEMBER_BYTES", limit), \
                 patch.object(zipfile.ZipFile, "open", spy_open), \
                 patch.object(voice_analysis, "tqdm", quiet_tqdm), \
                 patch.object(voice_analysis, "extract_embedding",
                              side_effect=lambda wav, sr, m, d: np.array([float(wav[0]), float(sr)])), \
                 redirect_stdout(dedup_logs):
                voice_analysis.run_dedup(model, "cpu", zips, dedup_out)

            self.assertNotIn("train/huge.wav", opened_names)
            self.assertIn("train/small.wav", opened_names)
            self.assertEqual("partial", json.loads((dedup_out / "phase_state.json").read_text(encoding="utf-8"))["status"])
            self.assertEqual(b"keep prior output", prior.read_bytes())
            self.assertIn("ValueError", dedup_logs.getvalue())
            self.assertNotIn(str(root), dedup_logs.getvalue())

            # Same bounded enforcement in run_analyze.
            analyze_zips = root / "analyze_zips"
            analyze_zips.mkdir()
            shutil.copy2(zip_path, analyze_zips / "voice.zip")
            analyze_out = root / "analyze_out"
            opened_names.clear()
            analyze_logs = io.StringIO()
            quiet_tqdm.write = lambda message: analyze_logs.write(message + "\n")
            with patch.object(voice_analysis, "MAX_WAV_MEMBER_BYTES", limit), \
                 patch.object(zipfile.ZipFile, "open", spy_open), \
                 patch.object(voice_analysis, "tqdm", quiet_tqdm), \
                 patch.object(voice_analysis, "extract_embedding",
                              side_effect=lambda wav, sr, m, d: np.array([float(wav[0]), float(sr)])), \
                 patch.object(voice_analysis, "extract_prosody",
                              return_value={metric: 1.0 for metric in voice_analysis.PROSODY_METRICS}), \
                 patch.object(voice_analysis, "get_embedding_projection",
                              return_value=(np.zeros((1, 2)), "Single sample")), \
                 redirect_stdout(analyze_logs):
                voice_analysis.run_analyze(model, "cpu", analyze_zips, analyze_out)

            self.assertNotIn("train/huge.wav", opened_names)
            self.assertIn("train/small.wav", opened_names)
            self.assertEqual("partial", json.loads((analyze_out / "phase_state.json").read_text(encoding="utf-8"))["status"])
            self.assertIn("ValueError", analyze_logs.getvalue())
            self.assertNotIn(str(root), analyze_logs.getvalue())

    def test_audit_zip_rejects_oversize_before_decompression_and_audits_valid_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.zip"
            small_wav = make_wav_bytes(np.full(1600, 0.1, dtype=np.float32))
            big_wav = make_wav_bytes(np.full(8000, 0.1, dtype=np.float32))
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("train/good.wav", small_wav)
                zf.writestr("train/huge.wav", big_wav)
            limit = len(small_wav) + 16
            self.assertLess(limit, len(big_wav))

            actual_open = zipfile.ZipFile.open
            opened_names: list[str] = []

            def spy_open(zf_obj, member, *args, **kwargs):
                name = member.filename if isinstance(member, zipfile.ZipInfo) else member
                opened_names.append(name)
                return actual_open(zf_obj, member, *args, **kwargs)

            fingerprint = audit_datasets.get_file_fingerprint(path)
            with patch.object(audit_datasets, "MAX_WAV_MEMBER_BYTES", limit), \
                 patch.object(zipfile.ZipFile, "open", spy_open):
                report = audit_datasets.audit_zip(path, fingerprint)

            self.assertEqual(["train/good.wav"], opened_names)
            by_path = {clip["path"]: clip for clip in report["clips"]}
            self.assertIn("metrics", by_path["train/good.wav"])
            self.assertEqual(64, len(by_path["train/good.wav"]["pcm_sha256"]))
            self.assertEqual(["unreadable"], by_path["train/huge.wav"]["warnings"])
            self.assertIn(f"exceeds {limit}-byte limit", by_path["train/huge.wav"]["error"])

    def test_audit_zip_caps_spoofed_header_zip_bomb(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bomb.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("train/bomb.wav", b"0" * 4096)
            fingerprint = audit_datasets.get_file_fingerprint(path)
            stream = io.BytesIO(b"0" * 4096)
            reader = Mock(wraps=stream.read)
            stream.read = reader

            class SpoofedZipFile:
                def __init__(self, *_args, **_kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

                def namelist(self):
                    return ["train/bomb.wav"]

                def getinfo(self, _name):
                    return SimpleNamespace(file_size=1)

                def open(self, _member):
                    return stream

            with patch.object(audit_datasets, "MAX_WAV_MEMBER_BYTES", 128), \
                 patch.object(audit_datasets.zipfile, "ZipFile", SpoofedZipFile):
                report = audit_datasets.audit_zip(path, fingerprint)

            reader.assert_called_once_with(129)
            self.assertEqual(1, report["clip_count"])
            self.assertEqual(["unreadable"], report["clips"][0]["warnings"])
            self.assertIn("exceeds 128-byte limit", report["clips"][0]["error"])


class AuditAtomicWriteTests(unittest.TestCase):
    def _make_dataset_root(self, root: Path) -> tuple[Path, Path]:
        narrator = root / "reader"
        narrator.mkdir(parents=True)
        archive = narrator / "dataset.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("train/clip.wav", make_wav_bytes(np.full(16000, 0.1, dtype=np.float32)))
        output = root / "_quality"
        output.mkdir()
        identity = hashlib.sha256(str(Path("reader") / "dataset.zip").encode()).hexdigest()[:16]
        return archive, output / f"{identity}.json"

    def test_audit_main_refuses_exdev_nonatomic_fallback_for_per_zip_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _archive, report_path = self._make_dataset_root(root)
            prior = b'{"version": 1, "stale": true}'
            report_path.write_bytes(prior)
            output_dir = report_path.parent
            exdev = OSError(errno.EXDEV, "Invalid cross-device link")

            with patch.object(sys, "argv", ["audit_voice_datasets.py", "--zips2", str(root)]), \
                 patch("utils.os.replace", side_effect=exdev), \
                 patch("utils.shutil.move", side_effect=AssertionError("nonatomic fallback must not run")), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(OSError) as ctx:
                    audit_datasets.main()

            self.assertEqual(errno.EXDEV, ctx.exception.errno)
            self.assertEqual(prior, report_path.read_bytes())
            self.assertEqual({report_path.name}, {p.name for p in output_dir.iterdir()})

    def test_audit_main_passes_allow_nonatomic_fallback_false_for_every_json_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_dataset_root(root)
            calls: list[dict] = []
            real_write = audit_datasets.atomic_json_write

            def spy_write(data, target_path, *args, **kwargs):
                calls.append({"target": Path(target_path).name, "kwargs": dict(kwargs)})
                return real_write(data, target_path, *args, **kwargs)

            with patch.object(sys, "argv", ["audit_voice_datasets.py", "--zips2", str(root)]), \
                 patch.object(audit_datasets, "atomic_json_write", side_effect=spy_write), \
                 redirect_stdout(io.StringIO()):
                rc = audit_datasets.main()

            self.assertEqual(0, rc)
            self.assertEqual(2, len(calls))
            for call in calls:
                self.assertIs(False, call["kwargs"].get("allow_nonatomic_fallback"), call)

    def test_audit_main_rebuilds_corrupt_non_utf8_cached_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _archive, report_path = self._make_dataset_root(root)
            for payload in (b"\xff\xfe\x00not-utf8", b"{", ("[" * 1500 + "]" * 1500).encode("utf-8")):
                with self.subTest(prefix=payload[:12]):
                    report_path.write_bytes(payload)
                    with patch.object(sys, "argv", ["audit_voice_datasets.py", "--zips2", str(root)]), \
                         redirect_stdout(io.StringIO()):
                        rc = audit_datasets.main()
                    self.assertEqual(0, rc)
                    rebuilt = json.loads(report_path.read_text(encoding="utf-8"))
                    self.assertEqual(audit_datasets.REPORT_VERSION, rebuilt["version"])
                    self.assertEqual(1, rebuilt["clip_count"])

    def test_completed_analysis_phase_ignores_deeply_nested_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase_path = Path(tmp) / "phase_state.json"
            phase_path.write_text("[" * 1500 + "]" * 1500, encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                self.assertEqual({}, voice_analysis.get_completed_analysis_phase(phase_path))


class BoundedWavPropertyTests(unittest.TestCase):
    @given(
        frames=st.integers(min_value=80, max_value=800),
        offset=st.integers(min_value=-32, max_value=32),
    )
    @example(frames=160, offset=-1)
    @example(frames=160, offset=0)
    @example(frames=160, offset=1)
    def test_wav_member_cap_boundary_matches_loader_and_audit(self, frames: int, offset: int):
        samples = np.full(frames, 0.125, dtype=np.float32)
        wav_bytes = make_wav_bytes(samples, sample_rate=16000, subtype="PCM_16")
        limit = max(0, len(wav_bytes) + offset)
        within_cap = len(wav_bytes) <= limit

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prop.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("train/clip.wav", wav_bytes)
            fingerprint = audit_datasets.get_file_fingerprint(path)

            if within_cap:
                with patch.object(voice_analysis, "MAX_WAV_MEMBER_BYTES", limit), \
                     patch.object(audit_datasets, "MAX_WAV_MEMBER_BYTES", limit):
                    decoded, sr = voice_analysis.load_wav_from_zip(str(path), "train/clip.wav")
                    report = audit_datasets.audit_zip(path, fingerprint)
                self.assertEqual(16000, sr)
                self.assertEqual(frames, len(decoded))
                self.assertIn("metrics", report["clips"][0])
                self.assertAlmostEqual(frames / 16000, report["clips"][0]["metrics"]["duration_seconds"], places=6)
            else:
                with patch.object(voice_analysis, "MAX_WAV_MEMBER_BYTES", limit), \
                     patch.object(audit_datasets, "MAX_WAV_MEMBER_BYTES", limit), \
                     patch.object(zipfile.ZipFile, "open",
                                  side_effect=AssertionError("oversize member must fail before decompression")):
                    with self.assertRaisesRegex(ValueError, f"exceeds {limit}-byte limit"):
                        voice_analysis.load_wav_from_zip(str(path), "train/clip.wav")
                    report = audit_datasets.audit_zip(path, fingerprint)
                self.assertEqual(["unreadable"], report["clips"][0]["warnings"])
                self.assertIn(f"exceeds {limit}-byte limit", report["clips"][0]["error"])


if __name__ == "__main__":
    unittest.main()
