"""Safety regressions for read-along export file reads, cancellation, and recovery (#4169).

Exercises bounded no-follow regular-file reads (symlinks, Windows reparse points,
FIFOs, size limits, TOCTOU swaps, and Windows st_ino == 0 cloud/WebDAV drives),
ExportCancelled re-raise in sidecar/helper except blocks, and distinct handling
of ExportRecoveryPending and ExportCommitUncertain in build_sidecar_export and
build_epub_export. All fixtures are synthetic.
"""
import asyncio
from contextlib import contextmanager
import errno
import hashlib
import json
import os
import stat
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import book_state_transaction
import project_scope_exports
import readalong_export as rexp
import talhand_bounded_io
import talhand_export_assembly
import talhand_export_builders
import talhand_retained_source
from audio_generation_owner import AudioGenerationCancelled
from project import ProjectManager
from project_scope_exports import ExportCommitUncertain, ExportRecoveryPending
from tests.hypothesis_profile import ACTIVE_SETTINGS, given_test_settings
from tests.refactor_patch_helpers import patch_family
from tests.test_readalong_r2 import _FixtureMixin as _R2FixtureMixin
from tests.test_readalong_r4 import _setup_book, _setup_epub_book
from tests.test_support import can_symlink
from tts import ExportCancelled
import ghislaine_book_exchange
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import patch_family

_WIN_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


@contextmanager
def _fifo_watchdog(fifo_path, timeout=1.5):
    """Unblock a buggy blocking FIFO reader after timeout and record the block."""
    blocked = [False]

    def unblock():
        blocked[0] = True
        try:
            fd = os.open(fifo_path, os.O_WRONLY | getattr(os, "O_NONBLOCK", 0))
        except OSError:
            return
        try:
            os.write(fd, b"x")
        except OSError:
            pass
        finally:
            os.close(fd)

    timer = threading.Timer(timeout, unblock)
    timer.daemon = True
    timer.start()
    try:
        yield blocked
    finally:
        timer.cancel()


def _zero_ino_stat(info):
    """Simulate a Windows cloud/WebDAV/Sync Center volume returning st_ino == 0."""
    return types.SimpleNamespace(
        st_mode=info.st_mode,
        st_dev=0,
        st_ino=0,
        st_nlink=info.st_nlink,
        st_size=info.st_size,
        st_mtime_ns=info.st_mtime_ns,
        st_ctime_ns=info.st_ctime_ns,
    )


def _with_reparse_attr(info, *, reparse_attr=0, reparse_tag=0):
    return types.SimpleNamespace(
        st_mode=info.st_mode,
        st_dev=info.st_dev,
        st_ino=info.st_ino,
        st_nlink=info.st_nlink,
        st_size=info.st_size,
        st_mtime_ns=info.st_mtime_ns,
        st_ctime_ns=info.st_ctime_ns,
        st_file_attributes=reparse_attr,
        st_reparse_tag=reparse_tag,
    )


class SettingsDigestSafetyTests(_R2FixtureMixin, unittest.TestCase):
    def test_valid_regular_config_matches_sha256_and_missing_returns_none_digest(self):
        from editor_poll_snapshot import get_snapshot_digest

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            missing_mgr = types.SimpleNamespace(config_path=str(cfg))
            self.assertEqual(
                get_snapshot_digest([[150, 75], None]),
                rexp.get_current_settings_digest(missing_mgr, (150, 75)),
            )
            payload = b'{"tts":{"pause_ms":150}}' * 4000
            cfg.write_bytes(payload)
            expected_sha = hashlib.sha256(payload).hexdigest()
            self.assertEqual(
                get_snapshot_digest([[150, 75], expected_sha]),
                rexp.get_current_settings_digest(missing_mgr, (150, 75)),
            )

    def test_symlink_config_is_refused_without_opening_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            target = base / "outside.json"
            target.write_bytes(b'{"secret":"outside"}')
            cfg = base / "config.json"
            mgr = types.SimpleNamespace(config_path=str(cfg))

            if can_symlink():
                cfg.symlink_to(target)
                with patch.object(os, "open", side_effect=AssertionError("must not open symlink")):
                    with self.assertRaises(OSError) as caught:
                        rexp.get_current_settings_digest(mgr, (100, 50))
                self.assertEqual(errno.ELOOP, caught.exception.errno)

                # Broken symlink must also fail closed, not appear absent.
                cfg.unlink()
                cfg.symlink_to(base / "does-not-exist.json")
                with patch.object(os, "open", side_effect=AssertionError("must not open broken symlink")):
                    with self.assertRaises(OSError) as caught:
                        rexp.get_current_settings_digest(mgr, (100, 50))
                self.assertEqual(errno.ELOOP, caught.exception.errno)
            else:
                fake_link = types.SimpleNamespace(
                    st_mode=stat.S_IFLNK | 0o777,
                    st_dev=1,
                    st_ino=2,
                    st_nlink=1,
                    st_size=12,
                    st_mtime_ns=1,
                    st_ctime_ns=1,
                )
                with patch.object(os, "lstat", return_value=fake_link), \
                        patch.object(os, "open", side_effect=AssertionError("must not open symlink")):
                    with self.assertRaises(OSError) as caught:
                        rexp.get_current_settings_digest(mgr, (100, 50))
                self.assertEqual(errno.ELOOP, caught.exception.errno)

    def test_windows_reparse_point_config_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_bytes(b'{"ok":true}')
            real_info = os.lstat(cfg)
            mgr = types.SimpleNamespace(config_path=str(cfg))

            for label, fake in (
                ("file_attribute_reparse", _with_reparse_attr(real_info, reparse_attr=_WIN_REPARSE_ATTR)),
                ("symlink_reparse_tag", _with_reparse_attr(real_info, reparse_tag=0xA000000C)),
                ("mount_point_reparse_tag", _with_reparse_attr(real_info, reparse_tag=0xA0000003)),
            ):
                with self.subTest(label=label):
                    with patch.object(os, "lstat", return_value=fake), \
                            patch.object(os, "open", side_effect=AssertionError("must not open reparse point")):
                        with self.assertRaises(OSError):
                            rexp.get_current_settings_digest(mgr, (100, 50))

    def test_fifo_and_directory_config_are_refused_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg_dir = base / "config_dir"
            cfg_dir.mkdir()
            with patch.object(os, "open", side_effect=AssertionError("must not open directory")):
                with self.assertRaises(OSError):
                    rexp.get_current_settings_digest(types.SimpleNamespace(config_path=str(cfg_dir)), (0, 0))

            fifo = base / "config.fifo"
            if hasattr(os, "mkfifo"):
                os.mkfifo(fifo)
                with patch.object(os, "open", side_effect=AssertionError("must not open FIFO")):
                    with self.assertRaises(OSError):
                        rexp.get_current_settings_digest(types.SimpleNamespace(config_path=str(fifo)), (0, 0))
            else:
                fake_fifo = types.SimpleNamespace(
                    st_mode=stat.S_IFIFO | 0o600,
                    st_dev=1,
                    st_ino=9,
                    st_nlink=1,
                    st_size=0,
                    st_mtime_ns=1,
                    st_ctime_ns=1,
                )
                with patch.object(os, "lstat", return_value=fake_fifo), \
                        patch.object(os, "open", side_effect=AssertionError("must not open FIFO")):
                    with self.assertRaises(OSError):
                        rexp.get_current_settings_digest(types.SimpleNamespace(config_path=str(fifo)), (0, 0))

    def test_toctou_fifo_swap_after_lstat_uses_nonblock_and_fstat_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reg = base / "reg.json"
            reg.write_bytes(b"{}")
            reg_info = os.lstat(reg)

            if hasattr(os, "mkfifo"):
                fifo = base / "swap.fifo"
                os.mkfifo(fifo)
                opened_flags = []
                real_open = os.open

                def spy_open(path, flags, *args, **kwargs):
                    opened_flags.append(flags)
                    return real_open(path, flags, *args, **kwargs)

                with _fifo_watchdog(fifo) as blocked, \
                        patch.object(os, "lstat", return_value=reg_info), \
                        patch.object(os, "open", side_effect=spy_open):
                    with self.assertRaises(OSError):
                        rexp.get_current_settings_digest(types.SimpleNamespace(config_path=str(fifo)), (0, 0))
                self.assertFalse(blocked[0], "get_current_settings_digest blocked on FIFO")
                self.assertTrue(opened_flags)
                if hasattr(os, "O_NONBLOCK"):
                    self.assertTrue(opened_flags[0] & os.O_NONBLOCK)
                if hasattr(os, "O_NOFOLLOW"):
                    self.assertTrue(opened_flags[0] & os.O_NOFOLLOW)
            else:
                fake_fifo = types.SimpleNamespace(
                    st_mode=stat.S_IFIFO | 0o600,
                    st_dev=reg_info.st_dev,
                    st_ino=reg_info.st_ino,
                    st_nlink=1,
                    st_size=reg_info.st_size,
                    st_mtime_ns=reg_info.st_mtime_ns,
                    st_ctime_ns=reg_info.st_ctime_ns,
                )
                with patch.object(os, "lstat", return_value=reg_info), \
                        patch.object(os, "fstat", return_value=fake_fifo):
                    with self.assertRaises(OSError):
                        rexp.get_current_settings_digest(types.SimpleNamespace(config_path=str(reg)), (0, 0))

    def test_oversized_config_and_growth_during_read_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_bytes(b"a" * 65)
            mgr = types.SimpleNamespace(config_path=str(cfg))

            with patch_family((rexp, talhand_bounded_io), "MAX_SETTINGS_CONFIG_BYTES", 64), \
                    patch.object(os, "open", side_effect=AssertionError("must not open oversized file")):
                with self.assertRaises(OSError):
                    rexp.get_current_settings_digest(mgr, (0, 0))

            # Growth during read beyond the bound must also be refused.
            cfg.write_bytes(b"a" * 32)
            real_read = os.read
            grew = {"done": False}

            def grow_on_read(fd, count):
                chunk = real_read(fd, count)
                if chunk and not grew["done"]:
                    grew["done"] = True
                    with cfg.open("ab") as writer:
                        writer.write(b"b" * 64)
                return chunk

            with patch_family((rexp, talhand_bounded_io), "MAX_SETTINGS_CONFIG_BYTES", 64), \
                    patch.object(talhand_bounded_io, "_READ_CHUNK_BYTES", 16), \
                    patch.object(os, "read", side_effect=grow_on_read):
                with self.assertRaises(OSError) as caught:
                    rexp.get_current_settings_digest(mgr, (0, 0))
            self.assertEqual(errno.EFBIG, caught.exception.errno)
            self.assertTrue(grew["done"])

    def test_equal_zero_inode_is_accepted_on_windows_cloud_drive(self):
        from editor_poll_snapshot import get_snapshot_digest

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            payload = b'{"cloud_drive":true}'
            cfg.write_bytes(payload)
            real_lstat = os.lstat
            real_fstat = os.fstat

            def zero_lstat(path, *args, **kwargs):
                return _zero_ino_stat(real_lstat(path, *args, **kwargs))

            def zero_fstat(fd):
                return _zero_ino_stat(real_fstat(fd))

            mgr = types.SimpleNamespace(config_path=str(cfg))
            with patch.object(os, "lstat", side_effect=zero_lstat), \
                    patch.object(os, "fstat", side_effect=zero_fstat):
                got = rexp.get_current_settings_digest(mgr, (100, 50))
            expected = get_snapshot_digest([[100, 50], hashlib.sha256(payload).hexdigest()])
            self.assertEqual(expected, got)

            # A real identity mismatch (0 vs 1) must be refused before reading any bytes.
            def mismatch_fstat(fd):
                info = _zero_ino_stat(real_fstat(fd))
                info.st_ino = 1
                return info

            with patch.object(os, "lstat", side_effect=zero_lstat), \
                    patch.object(os, "fstat", side_effect=mismatch_fstat), \
                    patch.object(os, "read", side_effect=AssertionError("must not read mismatched fd")):
                with self.assertRaises(OSError):
                    rexp.get_current_settings_digest(mgr, (100, 50))

    def test_download_endpoint_returns_409_when_config_is_symlink(self):
        import httpx
        from fastapi import FastAPI

        tmp = self._mkdtmp()
        editor, manager = self._fixture(tmp, epub=False)
        config_path = Path(manager.config_path)
        config_path.write_text("{}", encoding="utf-8")
        self._build_sidecar(tmp, manager)

        app = FastAPI()
        app.include_router(editor.router)

        async def check():
            async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app, raise_app_exceptions=False),
                    base_url="http://fixture") as client:
                ok_resp = await client.get("/api/readalong/sidecar")
                self.assertEqual(200, ok_resp.status_code, ok_resp.text)
                if can_symlink():
                    outside = Path(tmp) / "other_config.json"
                    outside.write_text("{}", encoding="utf-8")
                    config_path.unlink()
                    config_path.symlink_to(outside)
                    bad_resp = await client.get("/api/readalong/sidecar")
                else:
                    fake_link = types.SimpleNamespace(
                        st_mode=stat.S_IFLNK | 0o777,
                        st_dev=1,
                        st_ino=2,
                        st_nlink=1,
                        st_size=2,
                        st_mtime_ns=1,
                        st_ctime_ns=1,
                    )
                    real_lstat = os.lstat

                    def lstat_link(path, *args, **kwargs):
                        if os.fspath(path) == os.fspath(config_path):
                            return fake_link
                        return real_lstat(path, *args, **kwargs)

                    with patch.object(os, "lstat", side_effect=lstat_link):
                        bad_resp = await client.get("/api/readalong/sidecar")
                self.assertEqual(409, bad_resp.status_code, bad_resp.text)
                self.assertIn("settings", bad_resp.json()["detail"].lower())

        asyncio.run(check())


class FreshAudioAndSiblingReadSafetyTests(unittest.TestCase):
    def test_build_epub_export_refuses_symlink_or_oversized_fresh_mp3(self):
        with tempfile.TemporaryDirectory() as tmp:
            texts = [
                "Chapter One",
                "Hello synthetic world.",
                "Second paragraph here.",
                "Quoted line here.",
                "First list item.",
            ]
            _setup_epub_book(tmp, texts)
            manager = ProjectManager(tmp)
            real_assemble = talhand_export_builders._assemble_with_store

            def swap_fresh_with_symlink(mgr, snap, cancel_check, staging_path, sources):
                data, fresh = real_assemble(mgr, snap, cancel_check, staging_path, sources)
                if can_symlink():
                    outside = Path(tmp) / "outside.mp3"
                    outside.write_bytes(Path(fresh["path"]).read_bytes())
                    Path(fresh["path"]).unlink()
                    Path(fresh["path"]).symlink_to(outside)
                return data, fresh

            if can_symlink():
                with patch.object(talhand_export_builders, "_assemble_with_store", side_effect=swap_fresh_with_symlink):
                    ok, msg = rexp.build_epub_export(manager, lambda: False)
                self.assertFalse(ok)
                self.assertIn("regular file", msg.lower())
                self.assertFalse((Path(tmp) / "readaloud.epub").exists())
            else:
                def fake_lstat_for_mp3(orig):
                    def wrapped(path, *args, **kwargs):
                        info = orig(path, *args, **kwargs)
                        if str(path).endswith("cloned_audiobook.mp3"):
                            return _with_reparse_attr(info, reparse_attr=_WIN_REPARSE_ATTR)
                        return info
                    return wrapped

                with patch.object(os, "lstat", side_effect=fake_lstat_for_mp3(os.lstat)):
                    ok, msg = rexp.build_epub_export(manager, lambda: False)
                self.assertFalse(ok)
                self.assertFalse((Path(tmp) / "readaloud.epub").exists())

            # Oversized fresh MP3 must be refused cleanly via MAX_EPUB_AUDIO_BYTES.
            with patch_family((rexp, talhand_bounded_io, talhand_export_builders), "MAX_EPUB_AUDIO_BYTES", 16):
                ok, msg = rexp.build_epub_export(manager, lambda: False)
            self.assertFalse(ok)
            self.assertIn("regular file", msg.lower())
            self.assertFalse((Path(tmp) / "readaloud.epub").exists())

            # Tampered fresh MP3 with same size but wrong sha256 fails closed before packaging.
            def tamper_fresh_bytes(mgr, snap, cancel_check, staging_path, sources):
                data, fresh = real_assemble(mgr, snap, cancel_check, staging_path, sources)
                raw = bytearray(Path(fresh["path"]).read_bytes())
                raw[0] ^= 0xFF
                Path(fresh["path"]).write_bytes(bytes(raw))
                return data, fresh

            with patch.object(talhand_export_builders, "_assemble_with_store", side_effect=tamper_fresh_bytes):
                ok, msg = rexp.build_epub_export(manager, lambda: False)
            self.assertFalse(ok)
            self.assertIn("changed during read", msg.lower())
            self.assertFalse((Path(tmp) / "readaloud.epub").exists())

    def test_build_epub_export_refuses_fifo_fresh_mp3_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            texts = [
                "Chapter One",
                "Hello synthetic world.",
                "Second paragraph here.",
                "Quoted line here.",
                "First list item.",
            ]
            _setup_epub_book(tmp, texts)
            manager = ProjectManager(tmp)
            real_assemble = talhand_export_builders._assemble_with_store

            def swap_fresh_with_fifo(mgr, snap, cancel_check, staging_path, sources):
                data, fresh = real_assemble(mgr, snap, cancel_check, staging_path, sources)
                if hasattr(os, "mkfifo"):
                    Path(fresh["path"]).unlink()
                    os.mkfifo(fresh["path"])
                return data, fresh

            if hasattr(os, "mkfifo"):
                fifo_path = [None]
                real_swap = swap_fresh_with_fifo

                def tracked_swap(mgr, snap, cancel_check, staging_path, sources):
                    data, fresh = real_swap(mgr, snap, cancel_check, staging_path, sources)
                    fifo_path[0] = fresh["path"]
                    return data, fresh

                blocked = [False]

                def swap_with_watchdog(mgr, snap, cancel_check, staging_path, sources):
                    data, fresh = tracked_swap(mgr, snap, cancel_check, staging_path, sources)
                    def unblock():
                        blocked[0] = True
                        try:
                            fd = os.open(fresh["path"], os.O_WRONLY | getattr(os, "O_NONBLOCK", 0))
                        except OSError:
                            return
                        try:
                            os.write(fd, b"x")
                        except OSError:
                            pass
                        finally:
                            os.close(fd)
                    timer = threading.Timer(1.5, unblock)
                    timer.daemon = True
                    timer.start()
                    timers.append(timer)
                    return data, fresh

                timers = []
                try:
                    with patch.object(talhand_export_builders, "_assemble_with_store", side_effect=swap_with_watchdog):
                        ok, msg = rexp.build_epub_export(manager, lambda: False)
                finally:
                    for timer in timers:
                        timer.cancel()
                self.assertFalse(blocked[0], "build_epub_export blocked on FIFO fresh MP3")
            else:
                real_lstat = os.lstat

                def fake_fifo_mp3(path, *args, **kwargs):
                    info = real_lstat(path, *args, **kwargs)
                    if str(path).endswith("cloned_audiobook.mp3") and "epub-readaloud" in str(path):
                        return types.SimpleNamespace(
                            st_mode=stat.S_IFIFO | 0o600,
                            st_dev=info.st_dev,
                            st_ino=info.st_ino,
                            st_nlink=1,
                            st_size=0,
                            st_mtime_ns=info.st_mtime_ns,
                            st_ctime_ns=info.st_ctime_ns,
                        )
                    return info

                with patch.object(os, "lstat", side_effect=fake_fifo_mp3):
                    ok, msg = rexp.build_epub_export(manager, lambda: False)
            self.assertFalse(ok)
            self.assertIn("regular file", msg.lower())
            self.assertFalse((Path(tmp) / "readaloud.epub").exists())

    def test_read_bounded_metadata_refuses_reparse_and_accepts_equal_zero_inode(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = Path(tmp) / "readalong_timing.json"
            payload = b'{"timing_mode":"chunk","timing_device":"cpu","timing_language":null}'
            pref.write_bytes(payload)
            real_lstat = os.lstat
            real_fstat = os.fstat

            # Windows reparse point is refused without opening.
            fake_reparse = _with_reparse_attr(real_lstat(pref), reparse_tag=0xA000000C)
            with patch.object(os, "lstat", return_value=fake_reparse), \
                    patch.object(os, "open", side_effect=AssertionError("must not open reparse point")):
                with self.assertRaisesRegex(ValueError, "not a bounded regular file"):
                    rexp.read_bounded_metadata_bytes(str(pref))

            # Equal st_ino == 0 is accepted cleanly.
            with patch.object(os, "lstat", side_effect=lambda p, *a, **k: _zero_ino_stat(real_lstat(p, *a, **k))), \
                    patch.object(os, "fstat", side_effect=lambda fd: _zero_ino_stat(real_fstat(fd))):
                self.assertEqual(payload, rexp.read_bounded_metadata_bytes(str(pref)))

    def test_collect_aligned_rows_refuses_symlink_or_fifo_pcm_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            real_pcm = base / "real.pcm"
            real_pcm.write_bytes(b"\x00\x00" * 4800)
            target_pcm = base / "pcm_input.pcm"
            if can_symlink():
                target_pcm.symlink_to(real_pcm)
            else:
                target_pcm.write_bytes(b"\x00\x00" * 4800)

            data = {
                "layout": (1, 24000, 2),
                "bounds": [(0, 4800)],
                "timeline": [({"text": "Hello world."}, None, 0)],
                "pcm_path": str(target_pcm),
            }
            capability = {"python": sys.executable, "model_dir": str(base), "device": "cpu", "dtype": "float32"}

            if can_symlink():
                with patch.object(os, "open", side_effect=AssertionError("must not open symlink pcm")):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        rexp.collect_aligned_rows(data, "English", capability, lambda: False, base)
            else:
                fake_link = _with_reparse_attr(os.lstat(target_pcm), reparse_attr=_WIN_REPARSE_ATTR)
                with patch.object(os, "lstat", return_value=fake_link), \
                        patch.object(os, "open", side_effect=AssertionError("must not open reparse pcm")):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        rexp.collect_aligned_rows(data, "English", capability, lambda: False, base)

    def test_locate_retained_epub_state_read_refuses_symlink_state_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outside = base / "outside_state.json"
            outside.write_text(json.dumps({"input_file_path": str(base / "book.txt")}), encoding="utf-8")
            state = base / "state.json"
            manager = types.SimpleNamespace(root_dir=str(base))

            if can_symlink():
                state.symlink_to(outside)
                with self.assertRaisesRegex(ValueError, "Book state"):
                    talhand_retained_source._locate_retained_epub(manager, lambda: False, source_txt=None, uploads_dir=str(base))
            else:
                state.write_text("{}", encoding="utf-8")
                with patch.object(talhand_retained_source, "_read_bounded_json_document", return_value=(None, "cannot be read (ValueError)")):
                    with self.assertRaisesRegex(ValueError, "Book state"):
                        talhand_retained_source._locate_retained_epub(manager, lambda: False, source_txt=None, uploads_dir=str(base))


class CancellationAndRecoveryHandlingTests(unittest.TestCase):
    def test_build_sidecar_export_does_not_swallow_export_cancelled_in_get_trim_bounds_ms(self):
        with tempfile.TemporaryDirectory() as tmp:
            _setup_book(tmp, [(4800, 24000, 1, 2)] * 2)
            manager = ProjectManager(tmp)
            fake_cached = {
                "duration": 0.2,
                "spans": [{"from": 0, "to": 5, "start": 0.0, "end": 0.1}],
            }

            with patch.object(talhand_export_builders, "_resolve_word_runtime", return_value=("a" * 64, {"available": True})), \
                    patch.object(talhand_export_builders, "_get_word_cache_for_row", return_value=(fake_cached, False)), \
                    patch.object(talhand_export_builders, "get_trim_bounds_ms", side_effect=ExportCancelled("Export cancelled")):
                ok, msg = rexp.build_sidecar_export(manager, lambda: False)

            self.assertFalse(ok)
            self.assertEqual("Export cancelled", msg)
            self.assertFalse((Path(tmp) / "readalong.sidecar.json").exists())
            self.assertFalse((Path(tmp) / "cloned_audiobook.mp3").exists())

    def test_helper_except_blocks_propagate_export_cancelled(self):
        manager = types.SimpleNamespace(root_dir="/nonexistent", script_path="/nonexistent/script.json")
        with patch("book_state_transaction.get_book_operation_identity", side_effect=ExportCancelled("Export cancelled")):
            with self.assertRaises(ExportCancelled):
                talhand_export_assembly._resolve_word_runtime(manager)

        with patch("editor_word_timing.get_timing_inputs", side_effect=ExportCancelled("Export cancelled")):
            with self.assertRaises(ExportCancelled):
                talhand_export_assembly._get_word_cache_for_row(manager, 0, {"uid": "u0", "audio_revision": "r0"}, "a" * 64, {}, lambda: False)

        failing_mgr = types.SimpleNamespace(load_chunks=lambda: (_ for _ in ()).throw(ExportCancelled("Export cancelled")))
        with self.assertRaises(ExportCancelled):
            talhand_export_assembly._live_index_map(failing_mgr)

    def test_build_sidecar_export_handles_recovery_pending_and_commit_uncertain_distinctly(self):
        with tempfile.TemporaryDirectory() as tmp:
            _setup_book(tmp, [(4800, 24000, 1, 2)] * 2)
            manager = ProjectManager(tmp)
            ok, msg = rexp.build_sidecar_export(manager, lambda: False)
            self.assertTrue(ok, msg)

            # 1. ExportRecoveryPending (rollback pending after cancel): no generic rebuild wrapper.
            chunks = json.loads((Path(tmp) / "chunks.json").read_text(encoding="utf-8"))
            chunks[0]["pause_after"] = 500
            (Path(tmp) / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
            orig_ensure = talhand_export_assembly.ensure_audio_export_active
            move = ghislaine_book_exchange._move
            published = []

            def flaky_replace(src, dst, **kwargs):
                result = move(src, dst, **kwargs)
                if str(dst) == str(Path(tmp) / "cloned_audiobook.mp3"):
                    published.append(True)
                return result

            def cancel_after_publish(check=None):
                if published:
                    raise ExportCancelled("cancelled between publications")
                return orig_ensure(check)

            import geese_export_journals
            with patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, book_state_transaction), '_move', side_effect=flaky_replace), \
                    patch_family((talhand_bounded_io, talhand_export_assembly, talhand_retained_source, talhand_export_builders), "ensure_audio_export_active", side_effect=cancel_after_publish), \
                    patch_family((geese_export_journals, project_scope_exports),
                                 "recover_failed_export_set", return_value=False):
                ok, msg = rexp.build_sidecar_export(manager, lambda: False)
            self.assertFalse(ok)
            self.assertIn("rollback is pending recovery", msg.lower())
            self.assertNotIn("rebuild the export", msg.lower())
            self.assertFalse(msg.startswith("Read-along sidecar failed:"))

        # 2. Cleanup pending after commit: also no generic rebuild wrapper.
        with tempfile.TemporaryDirectory() as tmp:
            _setup_book(tmp, [(4800, 24000, 1, 2)] * 2)
            manager = ProjectManager(tmp)
            real_write_set_journal = project_scope_exports.write_set_journal

            def cleanup_pending_journal(*args, **kwargs):
                result = real_write_set_journal(*args, **kwargs)
                if kwargs.get("committed"):
                    return False
                return result

            import geese_export_publish
            with patch_family((geese_export_publish, project_scope_exports),
                              "write_set_journal", side_effect=cleanup_pending_journal):
                ok, msg = rexp.build_sidecar_export(manager, lambda: False)
            self.assertFalse(ok)
            self.assertIn("export committed; pending recovery", msg.lower())
            self.assertNotIn("rebuild the export", msg.lower())
            self.assertFalse(msg.startswith("Read-along sidecar failed:"))

        # 3. ExportCommitUncertain: re-raised distinctly, retaining recovery files.
        with tempfile.TemporaryDirectory() as tmp:
            _setup_book(tmp, [(4800, 24000, 1, 2)] * 2)
            manager = ProjectManager(tmp)
            journal = Path(tmp) / project_scope_exports.PUBLICATION_SET_JOURNAL
            real_sync = project_scope_exports.sync_parent_directory

            def fail_commit_sync(root, name=None):
                if (name is None and journal.exists()
                        and json.loads(journal.read_bytes())["phase"] == "committed"):
                    raise OSError(errno.EIO, "commit durability")
                return real_sync(root, name)

            import geese_export_journals
            import geese_export_ledger
            import geese_export_publish
            with patch_family((geese_export_ledger, geese_export_journals, geese_export_publish, project_scope_exports),
                              "sync_parent_directory", side_effect=fail_commit_sync):
                with self.assertRaisesRegex(ExportCommitUncertain, "pending recovery"):
                    rexp.build_sidecar_export(manager, lambda: False)
            self.assertTrue(journal.exists())
            record = project_scope_exports.read_set_journal(tmp)
            self.assertEqual("committed", record["phase"])

    def test_build_epub_export_handles_recovery_pending_and_commit_uncertain_distinctly(self):
        texts = [
            "Chapter One",
            "Hello synthetic world.",
            "Second paragraph here.",
            "Quoted line here.",
            "First list item.",
        ]

        # 1. ExportRecoveryPending (rollback pending after cancel): no generic failed wrapper.
        with tempfile.TemporaryDirectory() as tmp:
            _setup_epub_book(tmp, texts)
            manager = ProjectManager(tmp)
            ok, msg = rexp.build_epub_export(manager, lambda: False)
            self.assertTrue(ok, msg)
            chunks = json.loads((Path(tmp) / "chunks.json").read_text(encoding="utf-8"))
            chunks[0]["pause_after"] = 500
            (Path(tmp) / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
            orig_ensure = talhand_export_assembly.ensure_audio_export_active
            move = ghislaine_book_exchange._move
            published = []

            def flaky_replace(src, dst, **kwargs):
                result = move(src, dst, **kwargs)
                if str(dst) == str(Path(tmp) / "cloned_audiobook.mp3"):
                    published.append(True)
                return result

            def cancel_after_publish(check=None):
                if published:
                    raise ExportCancelled("cancelled between publications")
                return orig_ensure(check)

            import geese_export_journals
            with patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, book_state_transaction), '_move', side_effect=flaky_replace), \
                    patch_family((talhand_bounded_io, talhand_export_assembly, talhand_retained_source, talhand_export_builders), "ensure_audio_export_active", side_effect=cancel_after_publish), \
                    patch_family((geese_export_journals, project_scope_exports),
                                 "recover_failed_export_set", return_value=False):
                ok, msg = rexp.build_epub_export(manager, lambda: False)
            self.assertFalse(ok)
            self.assertIn("rollback is pending recovery", msg.lower())
            self.assertFalse(msg.startswith("EPUB read-aloud failed:"))
            self.assertNotEqual("Export cancelled", msg)

        # 2. ExportCommitUncertain: re-raised distinctly, retaining journal and recovery files,
        # and mapped cleanly by routers.editor._readalong_task_error.
        with tempfile.TemporaryDirectory() as tmp:
            _setup_epub_book(tmp, texts)
            manager = ProjectManager(tmp)
            journal = Path(tmp) / project_scope_exports.PUBLICATION_SET_JOURNAL
            real_sync = project_scope_exports.sync_parent_directory

            def fail_commit_sync(root, name=None):
                if (name is None and journal.exists()
                        and json.loads(journal.read_bytes())["phase"] == "committed"):
                    raise OSError(errno.EIO, "commit durability")
                return real_sync(root, name)

            import geese_export_journals
            import geese_export_ledger
            import geese_export_publish
            with patch_family((geese_export_ledger, geese_export_journals, geese_export_publish, project_scope_exports),
                              "sync_parent_directory", side_effect=fail_commit_sync):
                with self.assertRaisesRegex(ExportCommitUncertain, "pending recovery") as caught:
                    rexp.build_epub_export(manager, lambda: False)
            self.assertTrue(journal.exists())
            from routers.editor import _readalong_task_error
            task_result = _readalong_task_error(caught.exception)
            self.assertEqual(
                {"status": "failed", "message": "Export commit is pending recovery."},
                task_result,
            )

    def test_build_sidecar_export_handles_audio_generation_cancelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            _setup_book(tmp, [(4800, 24000, 1, 2)] * 2)
            manager = ProjectManager(tmp)
            cancelled = [False]

            def cancel_on_publish(*_args, **_kwargs):
                cancelled[0] = True
                raise AudioGenerationCancelled("cancelled")

            with patch.object(talhand_export_builders, "_publish_pair_transaction", side_effect=cancel_on_publish):
                ok, msg = rexp.build_sidecar_export(manager, lambda: cancelled[0])
            self.assertFalse(ok)
            self.assertEqual("Export cancelled", msg)


class ReadalongExportSafetyPropertyTests(unittest.TestCase):
    def test_hypothesis_tests_use_shared_profile(self):
        found = given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(found), 2)
        for name, configured in found.items():
            self.assertIs(ACTIVE_SETTINGS, configured, name)

    @given(
        payload=st.binary(min_size=0, max_size=4096),
        pause_a=st.integers(min_value=0, max_value=5000),
        pause_b=st.integers(min_value=0, max_value=5000),
        zero_ino=st.booleans(),
    )
    @example(payload=b"", pause_a=0, pause_b=0, zero_ino=True)
    @example(payload=b'{"tts":{"pause_ms":250}}', pause_a=250, pause_b=100, zero_ino=False)
    def test_property_settings_digest_matches_sha256_including_zero_inode(
        self, payload, pause_a, pause_b, zero_ino
    ):
        from editor_poll_snapshot import get_snapshot_digest

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_bytes(payload)
            mgr = types.SimpleNamespace(config_path=str(cfg))
            expected = get_snapshot_digest([[pause_a, pause_b], hashlib.sha256(payload).hexdigest()])
            with patch.object(talhand_bounded_io, "_READ_CHUNK_BYTES", 257):
                if zero_ino:
                    real_lstat, real_fstat = os.lstat, os.fstat
                    with patch.object(os, "lstat", side_effect=lambda p, *a, **k: _zero_ino_stat(real_lstat(p, *a, **k))), \
                            patch.object(os, "fstat", side_effect=lambda fd: _zero_ino_stat(real_fstat(fd))):
                        actual = rexp.get_current_settings_digest(mgr, (pause_a, pause_b))
                else:
                    actual = rexp.get_current_settings_digest(mgr, (pause_a, pause_b))
            self.assertEqual(expected, actual)

    @given(
        limit=st.integers(min_value=0, max_value=512),
        extra=st.integers(min_value=1, max_value=128),
    )
    @example(limit=0, extra=1)
    @example(limit=64, extra=1)
    def test_property_settings_digest_refuses_any_file_above_limit(self, limit, extra):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_bytes(b"x" * (limit + extra))
            mgr = types.SimpleNamespace(config_path=str(cfg))
            with patch_family((rexp, talhand_bounded_io), "MAX_SETTINGS_CONFIG_BYTES", limit):
                with self.assertRaises(OSError):
                    rexp.get_current_settings_digest(mgr, (0, 0))


if __name__ == "__main__":
    unittest.main()
