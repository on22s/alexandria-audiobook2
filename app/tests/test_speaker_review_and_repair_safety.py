"""Safety regression tests for speaker_review file reads and speaker_repair inputs (#4186)."""
import copy
import enum
import errno
import json
import os
from pathlib import Path
import socket
import stat
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import generation_checkpoint_deltas as delta_ckpt
import routers.speaker_review as sr_router
import speaker_repair
from tests import test_speaker_review_api as review_api
from tests.test_support import create_test_symlink_or_skip
from tests.test_windows_file_identity import SimulatedWindows


class _IntSubclass(int):
    pass


class _EntryEnum(enum.IntEnum):
    FIRST = 1


def _deep_json_text(depth):
    return "[" * depth + "0" + "]" * depth


def _run_with_timeout(func, timeout=2.0, *, fifo_path=None):
    """Run func in a daemon thread; unblock FIFO reader on cleanup if it hung."""
    slot = {}

    def _target():
        try:
            slot["value"] = func()
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            slot["exc"] = exc

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    worker.join(timeout=timeout)
    hung = worker.is_alive()
    if hung and fifo_path is not None:
        # Unblock a hung POSIX O_RDONLY FIFO open so the daemon thread exits cleanly.
        try:
            unblock_fd = os.open(fifo_path, os.O_WRONLY | getattr(os, "O_NONBLOCK", 0))
            os.close(unblock_fd)
        except OSError:
            pass
        worker.join(timeout=1.0)
    return hung, slot


class SpeakerReviewReadBytesSafetyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_regular_file_and_missing_semantics_and_size_bounds(self):
        sample = self.root / "sample.json"
        sample.write_bytes(b'{"ok": true}')
        self.assertEqual(b'{"ok": true}', sr_router._read_bytes(sample))

        absent = self.root / "absent.json"
        self.assertIsNone(sr_router._read_bytes(absent, missing=True))
        with self.assertRaisesRegex(ValueError, "no longer available"):
            sr_router._read_bytes(absent, missing=False)

        with patch.object(sr_router, "MAX_INPUT_BYTES", 16):
            exact = self.root / "exact.bin"
            exact.write_bytes(b"a" * 16)
            self.assertEqual(b"a" * 16, sr_router._read_bytes(exact))

            too_big = self.root / "too_big.bin"
            too_big.write_bytes(b"a" * 17)
            with self.assertRaisesRegex(ValueError, "128 MiB"):
                sr_router._read_bytes(too_big)

            # Even if lstat/fstat under-report size, reading MAX_INPUT_BYTES + 1 enforces the cap.
            small_stat = exact.lstat()
            fake_stat = os.stat_result((small_stat.st_mode, small_stat.st_ino, small_stat.st_dev,
                                        small_stat.st_nlink, small_stat.st_uid, small_stat.st_gid,
                                        16, small_stat.st_atime, small_stat.st_mtime, small_stat.st_ctime))
            real_lstat = sr_router.os.lstat
            real_fstat = sr_router.os.fstat
            with patch.object(sr_router.os, "lstat",
                              side_effect=lambda p: fake_stat if Path(p) == too_big else real_lstat(p)), \
                 patch.object(sr_router.os, "fstat",
                              side_effect=lambda fd: fake_stat):
                with self.assertRaisesRegex(ValueError, "128 MiB"):
                    sr_router._read_bytes(too_big)
            _ = real_fstat

    def test_open_uses_nofollow_nonblock_and_binary_flags(self):
        sample = self.root / "flags.json"
        sample.write_bytes(b"{}")
        seen_flags = []
        real_open = sr_router.os.open

        def spy_open(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            return real_open(path, flags, *args, **kwargs)

        expected = (os.O_RDONLY | getattr(os, "O_BINARY", 0)
                    | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with patch.object(sr_router.os, "open", side_effect=spy_open):
            self.assertEqual(b"{}", sr_router._read_bytes(sample))
        self.assertEqual([expected], seen_flags)

        # Explicitly verify O_BINARY is OR'd in when the platform defines it (Windows).
        binary_bit = 1 << 30
        seen_binary_flags = []

        def spy_binary_open(path, flags, *args, **kwargs):
            seen_binary_flags.append(flags)
            return real_open(path, flags & ~binary_bit, *args, **kwargs)

        with patch.object(sr_router.os, "O_BINARY", binary_bit, create=True), \
             patch.object(sr_router.os, "open", side_effect=spy_binary_open):
            self.assertEqual(b"{}", sr_router._read_bytes(sample))
        self.assertEqual(1, len(seen_binary_flags))
        self.assertTrue(seen_binary_flags[0] & binary_bit)

    def test_symlinks_and_broken_symlinks_are_rejected(self):
        target = self.root / "outside.json"
        target.write_bytes(b'{"secret": 1}')
        link = self.root / "link.json"
        create_test_symlink_or_skip(link, target)
        for missing in (False, True):
            with self.subTest(kind="existing", missing=missing):
                with self.assertRaisesRegex(ValueError, "symlink"):
                    sr_router._read_bytes(link, missing=missing)

        broken = self.root / "broken.json"
        create_test_symlink_or_skip(broken, self.root / "missing.json")
        for missing in (False, True):
            with self.subTest(kind="broken", missing=missing):
                with self.assertRaisesRegex(ValueError, "symlink"):
                    sr_router._read_bytes(broken, missing=missing)

    def test_windows_reparse_point_and_name_surrogate_rejected_even_if_isreg(self):
        sample = self.root / "reparse.json"
        sample.write_bytes(b"{}")
        real_st = sample.lstat()

        class _FakeStat:
            def __init__(self, base, **extra):
                self.st_mode = base.st_mode
                self.st_ino = base.st_ino
                self.st_dev = base.st_dev
                self.st_nlink = base.st_nlink
                self.st_size = base.st_size
                self.st_mtime_ns = base.st_mtime_ns
                self.st_ctime_ns = base.st_ctime_ns
                for k, v in extra.items():
                    setattr(self, k, v)

        reparse_stat = _FakeStat(real_st, st_file_attributes=0x400)
        with patch.object(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400, create=True), \
             patch.object(sr_router.os, "lstat", return_value=reparse_stat):
            with self.assertRaisesRegex(ValueError, "symlink"):
                sr_router._read_bytes(sample)

        # Also rejected if reparse bit only appears on fstat.
        with patch.object(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400, create=True), \
             patch.object(sr_router.os, "fstat", return_value=reparse_stat):
            with self.assertRaisesRegex(ValueError, "symlink"):
                sr_router._read_bytes(sample)

        surrogate_stat = _FakeStat(real_st, st_reparse_tag=0xA0000003)
        with patch.object(sr_router.os, "lstat", return_value=surrogate_stat):
            with self.assertRaisesRegex(ValueError, "symlink"):
                sr_router._read_bytes(sample)

    def test_directory_and_simulated_and_real_fifo_rejected_without_blocking(self):
        folder = self.root / "as_dir"
        folder.mkdir()
        with self.assertRaisesRegex(ValueError, "regular file"):
            sr_router._read_bytes(folder)

        sample = self.root / "file.json"
        sample.write_bytes(b"{}")
        real_st = sample.lstat()
        fifo_st = os.stat_result((stat.S_IFIFO | 0o600,) + tuple(real_st)[1:])

        with patch.object(sr_router.os, "lstat", return_value=fifo_st):
            with self.assertRaisesRegex(ValueError, "regular file"):
                sr_router._read_bytes(sample)

        with patch.object(sr_router.os, "fstat", return_value=fifo_st):
            with self.assertRaisesRegex(ValueError, "regular file"):
                sr_router._read_bytes(sample)

        if hasattr(os, "mkfifo"):
            fifo = self.root / "pipe.json"
            os.mkfifo(fifo)
            hung, slot = _run_with_timeout(lambda: sr_router._read_bytes(fifo), fifo_path=fifo)
            self.assertFalse(hung, "_read_bytes blocked on a FIFO")
            self.assertIsInstance(slot.get("exc"), ValueError)

            # Simulate TOCTOU swap: lstat saw regular file, open hits real FIFO.
            hung_race, slot_race = _run_with_timeout(
                lambda: self._read_with_swapped_lstat(fifo, real_st),
                fifo_path=fifo,
            )
            self.assertFalse(hung_race, "_read_bytes blocked when FIFO was swapped in after lstat")
            self.assertIsInstance(slot_race.get("exc"), ValueError)

    def _read_with_swapped_lstat(self, fifo, regular_stat):
        with patch.object(sr_router.os, "lstat", return_value=regular_stat):
            return sr_router._read_bytes(fifo)

    def test_open_race_errnos_and_fd_cleanup(self):
        sample = self.root / "race.json"
        sample.write_bytes(b"{}")

        for err_no, pattern in (
            (errno.ELOOP, "symlink"),
            (getattr(errno, "EMLINK", errno.ELOOP), "symlink"),
            (errno.EISDIR, "regular file"),
            (getattr(errno, "ENXIO", errno.EISDIR), "regular file"),
        ):
            with self.subTest(err_no=err_no), \
                 patch.object(sr_router.os, "open", side_effect=OSError(err_no, os.strerror(err_no))):
                with self.assertRaisesRegex(ValueError, pattern):
                    sr_router._read_bytes(sample)

        with patch.object(sr_router.os, "open", side_effect=OSError(errno.ENOENT, "gone")):
            self.assertIsNone(sr_router._read_bytes(sample, missing=True))
            with self.assertRaisesRegex(ValueError, "no longer available"):
                sr_router._read_bytes(sample, missing=False)

        with patch.object(sr_router.os, "open", side_effect=PermissionError(errno.EACCES, "denied")):
            with self.assertRaises(PermissionError):
                sr_router._read_bytes(sample)

        opened_fds, closed_fds = [], []
        real_open = sr_router.os.open
        real_close = sr_router.os.close

        def track_open(path, *args, **kwargs):
            fd = real_open(path, *args, **kwargs)
            opened_fds.append(fd)
            return fd

        def track_close(fd):
            closed_fds.append(fd)
            return real_close(fd)

        with patch.object(sr_router.os, "open", side_effect=track_open), \
             patch.object(sr_router.os, "close", side_effect=track_close), \
             patch.object(sr_router.os, "fdopen", side_effect=RuntimeError("fdopen boom")):
            with self.assertRaises(RuntimeError):
                sr_router._read_bytes(sample)
        self.assertEqual(opened_fds, closed_fds)
        self.assertTrue(opened_fds)

    def test_pre_post_fstat_identity_and_windows_zero_inode_compatibility(self):
        sample = self.root / "id.json"
        sample.write_bytes(b'{"a":1}')
        other = self.root / "other.json"
        other.write_bytes(b'{"b":2}')
        st_sample = sample.lstat()
        st_other = other.lstat()

        # Swapped inode between lstat and fstat is rejected.
        with patch.object(sr_router.os, "fstat", return_value=st_other):
            with self.assertRaisesRegex(ValueError, "changed while opening"):
                sr_router._read_bytes(sample)

        # Windows st_ino == 0 drive: unchanged file succeeds.
        zero_same = os.stat_result(
            (st_sample.st_mode, 0, st_sample.st_dev) + tuple(st_sample)[3:],
            {"st_mtime_ns": st_sample.st_mtime_ns, "st_ctime_ns": st_sample.st_ctime_ns},
        )
        with patch.object(sr_router.os, "lstat", return_value=zero_same), \
             patch.object(sr_router.os, "fstat", return_value=zero_same):
            self.assertEqual(b'{"a":1}', sr_router._read_bytes(sample))

        # Windows lstat fallback (st_dev=0, st_ino=0) paired with handle fstat (vol, ino)
        # or (vol, 0) on st_ino == 0 drives succeeds when metadata matches.
        zero_dev_ino = os.stat_result(
            (st_sample.st_mode, 0, 0) + tuple(st_sample)[3:],
            {"st_mtime_ns": st_sample.st_mtime_ns, "st_ctime_ns": st_sample.st_ctime_ns},
        )
        with patch.object(sr_router.os, "lstat", return_value=zero_dev_ino), \
             patch.object(sr_router.os, "fstat", return_value=st_sample):
            self.assertEqual(b'{"a":1}', sr_router._read_bytes(sample))
        with patch.object(sr_router.os, "lstat", return_value=zero_dev_ino), \
             patch.object(sr_router.os, "fstat", return_value=zero_same):
            self.assertEqual(b'{"a":1}', sr_router._read_bytes(sample))
        # Post-read comparison disables unknown-before allowance so (0, 0) -> (vol, 0) is rejected.
        self.assertFalse(sr_router._same_file_identity(zero_dev_ino, zero_same, allow_unknown_before=False))

        # Windows st_ino == 0 drive with changed mtime_ns is rejected.
        zero_changed = os.stat_result(
            (st_sample.st_mode, 0, st_sample.st_dev) + tuple(st_sample)[3:],
            {"st_mtime_ns": st_sample.st_mtime_ns + 1_000_000_000, "st_ctime_ns": st_sample.st_ctime_ns},
        )
        with patch.object(sr_router.os, "lstat", return_value=zero_same), \
             patch.object(sr_router.os, "fstat", return_value=zero_changed):
            with self.assertRaisesRegex(ValueError, "changed while opening"):
                sr_router._read_bytes(sample)

        # Nonzero lstat inode dropping to zero fstat inode (or (0, 0)) is rejected.
        with patch.object(sr_router.os, "lstat", return_value=st_sample), \
             patch.object(sr_router.os, "fstat", return_value=zero_same):
            with self.assertRaisesRegex(ValueError, "changed while opening"):
                sr_router._read_bytes(sample)
        with patch.object(sr_router.os, "lstat", return_value=st_sample), \
             patch.object(sr_router.os, "fstat", return_value=zero_dev_ino):
            with self.assertRaisesRegex(ValueError, "changed while opening"):
                sr_router._read_bytes(sample)

        # Mixed nonzero st_dev with st_ino == 0 paired with nonzero st_ino is rejected.
        with patch.object(sr_router.os, "lstat", return_value=zero_same), \
             patch.object(sr_router.os, "fstat", return_value=st_sample):
            with self.assertRaisesRegex(ValueError, "changed while opening"):
                sr_router._read_bytes(sample)

        # ctime_ns, size, and S_IFMT mismatches are each rejected even when dev/ino match.
        for label, bad_after in (
            ("ctime_ns", os.stat_result(
                (st_sample.st_mode, st_sample.st_ino, st_sample.st_dev) + tuple(st_sample)[3:],
                {"st_mtime_ns": st_sample.st_mtime_ns, "st_ctime_ns": st_sample.st_ctime_ns + 5},
            )),
            ("size", os.stat_result(
                (st_sample.st_mode, st_sample.st_ino, st_sample.st_dev, st_sample.st_nlink,
                 st_sample.st_uid, st_sample.st_gid, st_sample.st_size + 1) + tuple(st_sample)[7:],
                {"st_mtime_ns": st_sample.st_mtime_ns, "st_ctime_ns": st_sample.st_ctime_ns},
            )),
            ("mode_fmt", os.stat_result(
                (stat.S_IFIFO | 0o600, st_sample.st_ino, st_sample.st_dev) + tuple(st_sample)[3:],
                {"st_mtime_ns": st_sample.st_mtime_ns, "st_ctime_ns": st_sample.st_ctime_ns},
            )),
        ):
            with self.subTest(identity_field=label):
                self.assertFalse(sr_router._same_file_identity(st_sample, bad_after))

        # Without file ids, the volume still has to match.
        no_id = [os.stat_result((st_sample.st_mode, 0, dev) + tuple(st_sample)[3:],
                                {"st_mtime_ns": st_sample.st_mtime_ns, "st_ctime_ns": st_sample.st_ctime_ns})
                 for dev in (5, 5, 6)]
        self.assertTrue(sr_router._same_file_identity(no_id[0], no_id[1]))
        self.assertFalse(sr_router._same_file_identity(no_id[0], no_id[2]))

        # Post-read fstat change or byte-length mismatch against opened.st_size is rejected.
        post_changed = os.stat_result(
            (st_sample.st_mode, st_sample.st_ino, st_sample.st_dev) + tuple(st_sample)[3:],
            {"st_mtime_ns": st_sample.st_mtime_ns + 5, "st_ctime_ns": st_sample.st_ctime_ns},
        )
        fstat_calls = iter([st_sample, post_changed])
        with patch.object(sr_router.os, "fstat", side_effect=lambda _fd: next(fstat_calls)):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                sr_router._read_bytes(sample)

        inflated_stat = os.stat_result(
            (st_sample.st_mode, st_sample.st_ino, st_sample.st_dev, st_sample.st_nlink,
             st_sample.st_uid, st_sample.st_gid, st_sample.st_size + 4) + tuple(st_sample)[7:],
            {"st_mtime_ns": st_sample.st_mtime_ns, "st_ctime_ns": st_sample.st_ctime_ns},
        )
        with patch.object(sr_router.os, "lstat", return_value=inflated_stat), \
             patch.object(sr_router.os, "fstat", return_value=inflated_stat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                sr_router._read_bytes(sample)

        # Simulated Windows Python 3.12+ identity rule keeps _read_bytes passing cleanly.
        with SimulatedWindows():
            self.assertEqual(b'{"a":1}', sr_router._read_bytes(sample))


class SpeakerReviewRouterSiblingSafetyTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(sr_router.router)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        c = sr_router.core
        paths = {
            "DATA_DIR": self.tmp.name,
            "SCRIPTS_DIR": str(Path(self.tmp.name, "scripts")),
            "SCRIPT_PATH": str(Path(self.tmp.name, "annotated_script.json")),
            "CONFIG_PATH": str(Path(self.tmp.name, "config.json")),
            "CHARACTER_ALIASES_PATH": str(Path(self.tmp.name, "character_aliases.json")),
            "CHUNKS_PATH": str(Path(self.tmp.name, "chunks.json")),
            "VOICE_CONFIG_PATH": str(Path(self.tmp.name, "voice_config.json")),
        }
        for key, value in paths.items():
            p = patch.object(c, key, value)
            p.start()
            self.addCleanup(p.stop)
        Path(c.SCRIPTS_DIR).mkdir()
        for target in ((socket.socket, "connect"), (socket, "create_connection")):
            guard = patch.object(*target, side_effect=AssertionError("REAL NETWORK FORBIDDEN"))
            guard.start()
            self.addCleanup(guard.stop)

    def test_deep_json_rejected_cleanly_across_all_review_readers(self):
        c = sr_router.core
        for depth in (150, 1500):
            payload = _deep_json_text(depth)
            with self.subTest(depth=depth, target="state"):
                sel = review_api.fixture("deep_state")
                Path(c.DATA_DIR, "state.json").write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "deeply nested"):
                    sr_router._capture(sel)
                resp = self.client.post("/api/speaker_review/preview", json=sel)
                self.assertEqual(409, resp.status_code, resp.text)

            with self.subTest(depth=depth, target="script_in_options"):
                review_api.fixture("deep_script")
                (Path(c.DATA_DIR) / ".speaker_review" / "latest.json").unlink(missing_ok=True)
                Path(c.SCRIPT_PATH).write_text(payload, encoding="utf-8")
                opts = sr_router._options()
                current_src = next(item for item in opts["sources"] if item["id"] == "current")
                self.assertFalse(current_src["available"])
                self.assertIn("deeply nested", current_src["reason"])

            with self.subTest(depth=depth, target="reference_and_aliases"):
                sel = review_api.fixture("deep_ref")
                Path(c.SCRIPTS_DIR, "reference.json").write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "deeply nested"):
                    sr_router._capture(sel)
                sel = review_api.fixture("deep_aliases")
                Path(c.CHARACTER_ALIASES_PATH).write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "deeply nested"):
                    sr_router._capture(sel)

            with self.subTest(depth=depth, target="checkpoint"):
                sel = review_api.fixture("deep_ckpt", checkpoint=True)
                Path(sr_router._checkpoint_path()).write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "deeply nested"):
                    sr_router._capture(sel)

            with self.subTest(depth=depth, target="run_record_and_latest"):
                review_api.fixture("deep_run")
                run_id = "a" * 64
                run_file = sr_router._runs_dir() / f"{run_id}.json"
                run_file.write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "deeply nested"):
                    sr_router._read_run(run_id)
                latest_file = sr_router._runs_dir() / "latest.json"
                latest_file.write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "deeply nested"):
                    sr_router._is_owned(run_id)
                with self.assertRaisesRegex(ValueError, "deeply nested"):
                    sr_router._options()
                latest_file.unlink(missing_ok=True)
                run_file.unlink(missing_ok=True)

            with self.subTest(depth=depth, target="stale_and_require_current"):
                sel = review_api.fixture("deep_stale")
                captured = sr_router._capture(sel)
                run_id = captured["public"]["snapshot"]
                record = {
                    "schema": sr_router.SCHEMA,
                    **captured["public"],
                    "run_id": run_id,
                    "status": "completed",
                    "attempts": 0,
                    "reviews": [],
                    "cache": {},
                    "applied": [],
                    "provenance": captured["provenance"],
                    "selection": sel,
                }
                sr_router._write_run(record)
                Path(c.SCRIPT_PATH).write_text(payload, encoding="utf-8")
                pub = sr_router._get_run(run_id)
                self.assertTrue(pub["stale"])
                with self.assertRaises(sr_router.ReviewStale):
                    sr_router._require_current(record)
                (sr_router._runs_dir() / f"{run_id}.json").unlink(missing_ok=True)

    def test_checkpoint_symlink_fifo_and_delta_shard_guards(self):
        sel = review_api.fixture("ckpt_guard", checkpoint=True)
        ckpt_path = Path(sr_router._checkpoint_path())

        # Symlink checkpoint refused.
        outside = Path(self.tmp.name) / "outside_ckpt.json"
        outside.write_bytes(ckpt_path.read_bytes())
        ckpt_path.unlink()
        create_test_symlink_or_skip(ckpt_path, outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            sr_router._capture(sel)

        # FIFO checkpoint refused without blocking.
        if hasattr(os, "mkfifo"):
            ckpt_path.unlink()
            os.mkfifo(ckpt_path)
            hung, slot = _run_with_timeout(lambda: sr_router._capture(sel), fifo_path=ckpt_path)
            self.assertFalse(hung, "_capture hung on FIFO checkpoint")
            self.assertIsInstance(slot.get("exc"), ValueError)

        # Valid indexed delta checkpoint works, and deep JSON delta shard is refused.
        ckpt_path.unlink(missing_ok=True)
        sel_delta = review_api.fixture("delta_ckpt", checkpoint=True)
        plain = json.loads(ckpt_path.read_text(encoding="utf-8"))
        ckpt_path.unlink()
        writer = delta_ckpt.GenerationCheckpointDeltas(ckpt_path, reset=True)
        writer.save_checkpoint(plain)
        updated = copy.deepcopy(plain)
        updated["model"] = f"{plain.get('model') or 'model'}-delta"
        writer.save_checkpoint(updated)
        captured = sr_router._capture(sel_delta)
        self.assertEqual("reconciled", captured["public"]["phase"])

        # Corrupt the delta shard with deep JSON -> ValueError, never RecursionError.
        header = json.loads(ckpt_path.read_text(encoding="utf-8"))
        shard0 = ckpt_path.parent / header["directory"] / "00000000.json"
        saved_shard0 = shard0.read_bytes()
        shard0.write_text(_deep_json_text(1500), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "deeply nested"):
            sr_router._capture(sel_delta)

        # Delta shard swapped to symlink or FIFO after _get_shard_versions is rejected via _read_bytes.
        shard0.write_bytes(saved_shard0)
        real_versions = delta_ckpt._get_shard_versions
        seen_versions = real_versions(shard0.parent)
        shard0.unlink()
        create_test_symlink_or_skip(shard0, outside)
        with patch.object(delta_ckpt, "_get_shard_versions", return_value=seen_versions):
            with self.assertRaisesRegex(ValueError, "symlink"):
                sr_router._capture(sel_delta)
        if hasattr(os, "mkfifo"):
            shard0.unlink()
            os.mkfifo(shard0)
            with patch.object(delta_ckpt, "_get_shard_versions", return_value=seen_versions):
                hung, slot = _run_with_timeout(lambda: sr_router._capture(sel_delta), fifo_path=shard0)
            self.assertFalse(hung, "_capture blocked on FIFO delta shard")
            self.assertIsInstance(slot.get("exc"), ValueError)
        shard0.unlink(missing_ok=True)
        shard0.write_bytes(saved_shard0)

        # FIFO, symlink, or deep JSON config.json is refused without blocking under _inputs_locked.
        cfg_path = Path(sr_router.core.CONFIG_PATH)
        cfg_bytes = cfg_path.read_bytes()
        cfg_path.unlink()
        create_test_symlink_or_skip(cfg_path, outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            sr_router._options()
        with self.assertRaisesRegex(ValueError, "symlink"):
            sr_router._capture(sel_delta)
        if hasattr(os, "mkfifo"):
            cfg_path.unlink()
            os.mkfifo(cfg_path)
            hung, slot = _run_with_timeout(sr_router._options, fifo_path=cfg_path)
            self.assertFalse(hung, "_options hung on FIFO config.json")
            self.assertIsInstance(slot.get("exc"), ValueError)
            hung_c, slot_c = _run_with_timeout(lambda: sr_router._capture(sel_delta), fifo_path=cfg_path)
            self.assertFalse(hung_c, "_capture hung on FIFO config.json")
            self.assertIsInstance(slot_c.get("exc"), ValueError)
        cfg_path.unlink(missing_ok=True)
        cfg_path.write_text(_deep_json_text(1500), encoding="utf-8")
        # On Py 3.10 load_app_config hits RecursionError (converted to ValueError -> 409);
        # on Py 3.14 load_app_config falls back to defaults cleanly (never HTTP 500).
        self.assertIn(self.client.get("/api/speaker_review/options").status_code, (200, 409))
        cfg_path.write_bytes(cfg_bytes)

    def test_runs_dir_and_cancel_marker_symlinks_and_non_string_state_fields(self):
        c = sr_router.core
        review_api.fixture("state_types")

        # _options does not create .speaker_review when absent.
        runs_root = Path(c.DATA_DIR) / ".speaker_review"
        self.assertFalse(runs_root.exists())
        opts = sr_router._options()
        self.assertEqual("state_types", opts["book_id"])
        self.assertFalse(runs_root.exists())

        # Symlinked .speaker_review rejected in _options and _runs_dir.
        real_target = Path(self.tmp.name) / "external_runs"
        real_target.mkdir()
        create_test_symlink_or_skip(runs_root, real_target)
        with self.assertRaisesRegex(ValueError, "symlink"):
            sr_router._options()
        with self.assertRaisesRegex(ValueError, "symlink"):
            sr_router._runs_dir()
        runs_root.unlink()

        # Regular file .speaker_review is rejected as non-directory.
        runs_root.write_text("not-a-dir", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "directory"):
            sr_router._runs_dir()
        runs_root.unlink()

        # Post-mkdir reparse/symlink swap on .speaker_review is rejected.
        real_lstat = sr_router.os.lstat
        fake_reparse = type("_FakeStat", (), {
            "st_mode": stat.S_IFDIR | 0o700,
            "st_file_attributes": 0x400,
            "st_reparse_tag": 0,
        })()
        calls = {"n": 0}

        def _swap_on_second_lstat(p):
            if Path(p) == runs_root:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise FileNotFoundError(str(p))
                return fake_reparse
            return real_lstat(p)

        with patch.object(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400, create=True), \
             patch.object(sr_router.os, "lstat", side_effect=_swap_on_second_lstat):
            with self.assertRaisesRegex(ValueError, "symlink"):
                sr_router._runs_dir()
        if runs_root.is_dir():
            runs_root.rmdir()

        # Non-finite JSON and lone surrogates return 409/ValueError across options, preview, and get_run.
        sel_json = review_api.fixture("json_guards")
        cap_json = sr_router._capture(sel_json)
        run_id_json = cap_json["public"]["snapshot"]
        run_file_json = sr_router._runs_dir() / f"{run_id_json}.json"
        latest_json = sr_router._runs_dir() / "latest.json"
        for label, bad_body in (
            ("nan", '{"run_id": "' + run_id_json + '", "book_id": "json_guards", "score": NaN}'),
            ("inf", '{"run_id": "' + run_id_json + '", "book_id": "json_guards", "score": Infinity}'),
            ("overflow_pos", '{"run_id": "' + run_id_json + '", "book_id": "json_guards", "score": 1e400}'),
            ("overflow_neg", '{"run_id": "' + run_id_json + '", "book_id": "json_guards", "score": -1e400}'),
            ("lone_surrogate", '{"run_id": "' + run_id_json + '", "book_id": "\\ud800"}'),
            ("lone_surrogate_key", '{"run_id": "' + run_id_json + '", "book_id": "json_guards", "\\udfff": 1}'),
            ("lone_surrogate_list", '{"run_id": "' + run_id_json + '", "book_id": "json_guards", "items": ["\\ud800"]}'),
        ):
            with self.subTest(latest_json=label):
                latest_json.write_text(bad_body, encoding="utf-8")
                self.assertEqual(409, self.client.get("/api/speaker_review/options").status_code)
        latest_json.unlink(missing_ok=True)
        Path(c.DATA_DIR, "state.json").write_text(
            '{"active_book_id": "\\ud800", "book_generation": "g"}', encoding="utf-8"
        )
        self.assertEqual(409, self.client.get("/api/speaker_review/options").status_code)
        review_api.fixture("json_guards")
        base_run = {
            "schema": sr_router.SCHEMA, **cap_json["public"],
            "run_id": run_id_json, "status": "completed", "attempts": 0,
            "reviews": [], "cache": {}, "applied": [],
            "provenance": cap_json["provenance"], "selection": sel_json,
        }
        for label, bad_record in (
            ("nan", json.dumps({**base_run, "updated_at": 1.0}).replace('"updated_at": 1.0', '"updated_at": NaN')),
            ("overflow_float", json.dumps({**base_run, "updated_at": 1.0}).replace('"updated_at": 1.0', '"updated_at": 1e400')),
            ("lone_surrogate", json.dumps({**base_run, "reviews": [{"mode": "none", "note": "SURR"}]}).replace('"SURR"', '"\\ud800"')),
            ("schema_bool_true", json.dumps({**base_run, "schema": True})),
            ("provenance_null", json.dumps({**base_run, "provenance": None})),
            ("provenance_settings_missing", json.dumps({**base_run, "provenance": {}})),
            ("candidates_not_list_str", json.dumps({**base_run, "candidates": "bad"})),
            ("candidates_not_list_int", json.dumps({**base_run, "candidates": 123})),
            ("candidate_item_not_dict", json.dumps({**base_run, "candidates": ["bad"]})),
            ("candidate_missing_entry_index", json.dumps({
                **base_run,
                "candidates": [{"id": "c1", "prediction_label": "A", "reference_label": "B", "labels": ["A", "B"]}],
            })),
            ("candidate_negative_entry_index", json.dumps({
                **base_run,
                "candidates": [{"id": "c1", "entry_index": -1, "prediction_label": "A", "reference_label": "B", "labels": ["A", "B"]}],
            })),
            ("candidate_bool_entry_index", json.dumps({
                **base_run,
                "candidates": [{"id": "c1", "entry_index": True, "prediction_label": "A", "reference_label": "B", "labels": ["A", "B"]}],
            })),
            ("candidate_labels_not_list", json.dumps({
                **base_run,
                "candidates": [{"id": "c1", "entry_index": 0, "prediction_label": "A", "reference_label": "B", "labels": 123}],
            })),
            ("candidate_label_not_str", json.dumps({
                **base_run,
                "candidates": [{"id": "c1", "entry_index": 0, "prediction_label": "A", "reference_label": "B", "labels": [["A"], "B"]}],
            })),
            ("reviews_item_not_dict", json.dumps({**base_run, "reviews": ["bad"]})),
            ("reviews_mode_not_str", json.dumps({**base_run, "reviews": [{"candidate_id": "c1", "mode": ["x"]}]})),
            ("status_not_str", json.dumps({**base_run, "status": 123})),
            ("book_id_not_str", json.dumps({**base_run, "book_id": 123})),
            ("alias_review_null", json.dumps({**base_run, "alias_identity_review": None})),
            ("alias_review_not_list", json.dumps({**base_run, "alias_identity_review": ["bad"]})),
            ("alias_variant_not_str", json.dumps({**base_run, "alias_identity_review": [{"variants": ["A", 5]}]})),
            ("selection_ref_not_str", json.dumps({**base_run, "selection": {**sel_json, "reference_name": 123}})),
            ("selection_source_invalid", json.dumps({**base_run, "selection": {**sel_json, "source": "other"}})),
            ("selection_max_pairs_bool", json.dumps({**base_run, "selection": {**sel_json, "max_pairs": True}})),
            ("selection_allow_partial_int", json.dumps({**base_run, "selection": {**sel_json, "allow_partial": 1}})),
        ):
            with self.subTest(bad_run=label):
                run_file_json.write_text(bad_record, encoding="utf-8")
                with self.assertRaises(ValueError):
                    sr_router._read_run(run_id_json)
                self.assertEqual(409, self.client.get(f"/api/speaker_review/{run_id_json}").status_code)
        # Legacy run records omitting alias_identity_review remain readable, and RecursionError marks stale.
        legacy_run = dict(base_run)
        legacy_run.pop("alias_identity_review", None)
        run_file_json.write_text(json.dumps(legacy_run), encoding="utf-8")
        self.assertEqual(200, self.client.get(f"/api/speaker_review/{run_id_json}").status_code)
        with patch.object(sr_router, "_capture", side_effect=RecursionError("deep capture")):
            self.assertTrue(sr_router._get_run(run_id_json)["stale"])
        run_file_json.unlink(missing_ok=True)

        # Non-string input_file_path / active_book_id must not crash TypeError (HTTP 500).
        for bad_state in (
            {"active_book_id": None, "input_file_path": 123},
            {"active_book_id": 456, "input_file_path": True},
            {"active_book_id": "", "input_file_path": ["bad"]},
        ):
            with self.subTest(bad_state=bad_state):
                sel = review_api.fixture("bad_state", checkpoint=True)
                Path(c.DATA_DIR, "state.json").write_text(json.dumps(bad_state), encoding="utf-8")
                resp_opt = self.client.get("/api/speaker_review/options")
                self.assertEqual(200, resp_opt.status_code, resp_opt.text)
                self.assertEqual("active_book", resp_opt.json()["book_id"])
                resp_prev = self.client.post("/api/speaker_review/preview", json=sel)
                self.assertEqual(409, resp_prev.status_code, resp_prev.text)

        # Non-dict checkpoint fingerprint is rejected cleanly without AttributeError.
        sel_fp = review_api.fixture("bad_fp", checkpoint=True)
        ckpt_path = Path(sr_router._checkpoint_path())
        ckpt_doc = json.loads(ckpt_path.read_text(encoding="utf-8"))
        ckpt_doc["fingerprint"] = ["not-a-dict"]
        ckpt_path.write_text(json.dumps(ckpt_doc), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different or changed source book"):
            sr_router._capture(sel_fp)
        ckpt_path.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Checkpoint must be an object"):
            sr_router._capture(sel_fp)
        with patch.object(sr_router, "MAX_INPUT_BYTES", 4), self.assertRaisesRegex(ValueError, "128 MiB"):
            sr_router._load_review_config()
        with patch.object(sr_router, "load_app_config", side_effect=RecursionError("deep config")), \
             self.assertRaisesRegex(ValueError, "deeply nested"):
            sr_router._load_review_config()

        # Symlinked, directory, or FIFO cancel marker and symlinked run artifact are rejected cleanly.
        run_id = "b" * 64
        cancel_marker = sr_router._cancel_path(run_id)
        cancel_target = Path(self.tmp.name) / "outside_cancel.json"
        cancel_target.write_text("{}", encoding="utf-8")
        create_test_symlink_or_skip(cancel_marker, cancel_target)
        with self.assertRaisesRegex(ValueError, "symlink"):
            sr_router._has_cancel_marker(run_id)
        cancel_marker.unlink()
        cancel_marker.mkdir()
        with self.assertRaisesRegex(ValueError, "regular files"):
            sr_router._has_cancel_marker(run_id)
        cancel_marker.rmdir()
        run_link = sr_router._run_path(run_id)
        create_test_symlink_or_skip(run_link, cancel_target)
        with self.assertRaisesRegex(ValueError, "symlink"):
            sr_router._run_path(run_id)
        run_link.unlink()

        # Symlinked or FIFO input_file_path in checkpoint mode is rejected cleanly.
        sel_cp = review_api.fixture("cp_sym", checkpoint=True)
        outside = Path(self.tmp.name) / "outside_book.txt"
        outside.write_text("Synthetic sentence 0.", encoding="utf-8")
        sym_book = Path(self.tmp.name) / "sym_book.txt"
        create_test_symlink_or_skip(sym_book, outside)
        state = json.loads(Path(c.DATA_DIR, "state.json").read_text(encoding="utf-8"))
        state["input_file_path"] = str(sym_book)
        Path(c.DATA_DIR, "state.json").write_text(json.dumps(state), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "symlink"):
            sr_router._capture(sel_cp)

        # Symlinked input_file_path must not even enter file_lock on the target.
        locked_paths = []
        real_file_lock = sr_router.file_lock

        def _spy_lock(path, *args, **kwargs):
            locked_paths.append(str(path))
            return real_file_lock(path, *args, **kwargs)

        with patch.object(sr_router, "file_lock", side_effect=_spy_lock):
            with sr_router._inputs_locked():
                pass
        self.assertNotIn(str(sym_book), locked_paths)

        # Oversized or FIFO input_file_path in checkpoint mode is rejected in _source_data before get_prepared_source.
        with patch("three_pass_generate.get_prepared_source", side_effect=AssertionError("should not be called")):
            real_lstat2 = sr_router.os.lstat
            big_stat = type("_BigStat", (), {
                "st_mode": stat.S_IFREG | 0o600,
                "st_size": sr_router.MAX_INPUT_BYTES + 1,
                "st_file_attributes": 0,
                "st_reparse_tag": 0,
            })()
            state["input_file_path"] = str(outside)
            with patch.object(sr_router.os, "lstat", side_effect=lambda p: big_stat if Path(p) == outside else real_lstat2(p)):
                with self.assertRaisesRegex(ValueError, "128 MiB"):
                    sr_router._source_data("checkpoint", state, None, ckpt_doc)
            if hasattr(os, "mkfifo"):
                fifo_direct = Path(self.tmp.name) / "fifo_direct.txt"
                os.mkfifo(fifo_direct)
                state["input_file_path"] = str(fifo_direct)
                with self.assertRaisesRegex(ValueError, "regular file"):
                    sr_router._source_data("checkpoint", state, None, ckpt_doc)

        if hasattr(os, "mkfifo"):
            fifo_book = Path(self.tmp.name) / "fifo_book.txt"
            os.mkfifo(fifo_book)
            state["input_file_path"] = str(fifo_book)
            Path(c.DATA_DIR, "state.json").write_text(json.dumps(state), encoding="utf-8")
            hung, slot = _run_with_timeout(lambda: sr_router._capture(sel_cp), fifo_path=fifo_book)
            self.assertFalse(hung, "_capture blocked on FIFO input_file_path")
            self.assertIsInstance(slot.get("exc"), ValueError)

    def test_options_names_no_host_path_when_the_source_book_cannot_be_read(self):
        c = sr_router.core
        unavailable = "Checkpoint source is unavailable; regenerate or use the active script"
        sel_cp = review_api.fixture("unreadable", checkpoint=True)
        state_path = Path(c.DATA_DIR, "state.json")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        source = state["input_file_path"]

        def get_reasons():
            response = self.client.get("/api/speaker_review/options")
            self.assertEqual(200, response.status_code, response.text)
            self.assertNotIn(Path(self.tmp.name).name, response.text)
            return {item["id"]: item["reason"] for item in response.json()["sources"]}

        self.assertEqual({"current": None, "checkpoint": None}, get_reasons())
        for label, bad_path in (
            ("file used as a folder", source + "/book.txt"),
            ("NUL", source + "\0.txt"),
            ("too long", str(Path(self.tmp.name) / ("x" * 5000 + ".txt"))),
        ):
            with self.subTest(path=label):
                state_path.write_text(json.dumps({**state, "input_file_path": bad_path}), encoding="utf-8")
                self.assertEqual({"current": None, "checkpoint": unavailable}, get_reasons())
                preview = self.client.post("/api/speaker_review/preview", json=sel_cp)
                self.assertEqual(409, preview.status_code, preview.text)
                self.assertEqual(unavailable, preview.json()["detail"])
                self.assertNotIn(Path(self.tmp.name).name, preview.text)
        state_path.write_text(json.dumps(state), encoding="utf-8")

        real_lstat = os.lstat
        for number in (errno.EACCES, errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG):
            def refuse(path, *args, number=number, **kwargs):
                if os.fspath(path) == source:
                    raise OSError(number, os.strerror(number), source)
                return real_lstat(path, *args, **kwargs)
            with self.subTest(lstat=errno.errorcode[number]), patch.object(sr_router.os, "lstat", side_effect=refuse):
                self.assertEqual({"current": None, "checkpoint": unavailable}, get_reasons())
                preview = self.client.post("/api/speaker_review/preview", json=sel_cp)
                self.assertEqual(409, preview.status_code, preview.text)
                self.assertEqual(unavailable, preview.json()["detail"])
                self.assertNotIn(Path(self.tmp.name).name, preview.text)

        # The file can also become unreadable after the lstat check.
        with patch("three_pass_generate.get_prepared_source",
                   side_effect=PermissionError(errno.EACCES, "Permission denied", source)):
            self.assertEqual("Review input is unavailable or invalid", get_reasons()["checkpoint"])
            preview = self.client.post("/api/speaker_review/preview", json=sel_cp)
            self.assertEqual(409, preview.status_code, preview.text)
            self.assertNotIn(Path(self.tmp.name).name, preview.text)
            self.assertNotIn("Permission denied", preview.text)


class SpeakerRepairInputValidationTests(unittest.TestCase):
    def test_apply_rejects_bool_float_and_non_int_entry_numbers_without_mutation(self):
        entries = [
            {"speaker": "Alice", "text": "Alice walked away."},
            {"speaker": "Bob", "text": "Hello."},
        ]
        snapshot = copy.deepcopy(entries)
        bad_numbers = (
            True,
            False,
            1.0,
            1.5,
            float("nan"),
            float("inf"),
            float("-inf"),
            "1",
            None,
            [1],
            {"n": 1},
            _IntSubclass(1),
            _EntryEnum.FIRST,
        )
        for bad_number in bad_numbers:
            with self.subTest(entry_number=repr(bad_number)):
                with self.assertRaises(ValueError):
                    speaker_repair.apply_speaker_selections(
                        entries,
                        [{"entry_number": bad_number, "expected_speaker": "Alice", "new_speaker": "NARRATOR"}],
                    )
                self.assertEqual(snapshot, entries)

        # 0 and -1 must not wrap round to the last rows, and a row is chosen once.
        for number, speaker in ((0, "Bob"), (-1, "Alice")):
            with self.subTest(entry_number=number), self.assertRaisesRegex(ValueError, "does not exist"):
                speaker_repair.apply_speaker_selections(
                    entries, [{"entry_number": number, "expected_speaker": speaker, "new_speaker": "NARRATOR"}])
        with self.assertRaisesRegex(ValueError, "more than once"):
            speaker_repair.apply_speaker_selections(entries, [
                {"entry_number": 1, "expected_speaker": "Alice", "new_speaker": "NARRATOR"},
                {"entry_number": 1, "expected_speaker": "NARRATOR", "new_speaker": "Bob"}])
        self.assertEqual(snapshot, entries)

        # Huge out-of-range integers fail cleanly without hitting int-to-str digit limits.
        huge = 10 ** 5000
        with self.assertRaisesRegex(ValueError, "does not exist"):
            speaker_repair.apply_speaker_selections(
                entries,
                [{"entry_number": huge, "expected_speaker": "Alice", "new_speaker": "NARRATOR"}],
            )
        self.assertEqual(snapshot, entries)

    def test_apply_rejects_malformed_containers_missing_keys_and_non_str_speakers(self):
        valid_entries = [{"speaker": "Alice", "text": "Alice walked away."}]
        valid_sel = [{"entry_number": 1, "expected_speaker": "Alice", "new_speaker": "NARRATOR"}]

        for bad_entries in (None, 123, True, 1.5, "abc", {"0": {"speaker": "Alice"}}):
            with self.subTest(bad_entries=repr(bad_entries)):
                with self.assertRaises(ValueError):
                    speaker_repair.apply_speaker_selections(bad_entries, valid_sel)

        for bad_selections in (None, 123, True, "abc", {"entry_number": 1}):
            with self.subTest(bad_selections=repr(bad_selections)):
                with self.assertRaises(ValueError):
                    speaker_repair.apply_speaker_selections(valid_entries, bad_selections)

        for bad_item in (None, 123, True, "bad", [1, "Alice", "NARRATOR"], {}, {"entry_number": 1}):
            with self.subTest(bad_item=repr(bad_item)):
                with self.assertRaises(ValueError):
                    speaker_repair.apply_speaker_selections(valid_entries, [bad_item])

        for bad_label in (True, False, 123, 1.0, None, ["NARRATOR"], {"name": "NARRATOR"}):
            with self.subTest(field="new_speaker", value=repr(bad_label)):
                with self.assertRaises(ValueError):
                    speaker_repair.apply_speaker_selections(
                        valid_entries,
                        [{"entry_number": 1, "expected_speaker": "Alice", "new_speaker": bad_label}],
                    )
            coerced_entry = [{"speaker": str(bad_label or "").strip(), "text": "Hi."}]
            with self.subTest(field="expected_speaker", value=repr(bad_label)):
                with self.assertRaises(ValueError):
                    speaker_repair.apply_speaker_selections(
                        coerced_entry,
                        [{"entry_number": 1, "expected_speaker": bad_label, "new_speaker": "NARRATOR"}],
                    )

        # Non-string speaker already stored in entry is rejected; None/missing maps to "".
        for bad_stored in (True, False, 123, 1.5, ["Alice"], {"a": 1}):
            with self.subTest(stored_speaker=repr(bad_stored)):
                with self.assertRaises(ValueError):
                    speaker_repair.apply_speaker_selections(
                        [{"speaker": bad_stored, "text": "Hi."}],
                        [{"entry_number": 1, "expected_speaker": "", "new_speaker": "NARRATOR"}],
                    )

        res = speaker_repair.apply_speaker_selections(
            [{"speaker": None, "text": "Hi."}],
            [{"entry_number": 1, "expected_speaker": "", "new_speaker": "NARRATOR"}],
        )
        self.assertEqual("NARRATOR", res["entries"][0]["speaker"])
        self.assertEqual([{"entry_number": 1, "before": "", "after": "NARRATOR"}], res["changes"])

    def test_apply_rejects_deeply_nested_entries_cleanly(self):
        nested = {}
        cur = nested
        for _ in range(sys.getrecursionlimit() + 50):
            nxt = {}
            cur["a"] = nxt
            cur = nxt
        entries = [{"speaker": "Alice", "text": "Hi.", "meta": nested}]
        with self.assertRaises(ValueError):
            speaker_repair.apply_speaker_selections(
                entries,
                [{"entry_number": 1, "expected_speaker": "Alice", "new_speaker": "NARRATOR"}],
            )

    def test_build_speaker_review_and_context_handle_malformed_inputs(self):
        for bad_entries in (None, 123, True, 1.5, "abc", {"speaker": "Alice"}):
            with self.subTest(bad_entries=repr(bad_entries)):
                with self.assertRaises(ValueError):
                    speaker_repair.build_speaker_review(bad_entries)

        # Non-string speaker/text rows are ignored instead of being stringified to "True"/"123".
        mixed = [
            None,
            123,
            {"speaker": True, "text": "True paused before she said hello."},
            {"speaker": 123, "text": "123 paused before he said hello."},
            {"speaker": "Alice", "text": True},
            {"speaker": "Alice", "text": "Alice paused before she said hello."},
            {"speaker": 456, "text": ["bad"]},
        ]
        candidates = speaker_repair.build_speaker_review(mixed)
        self.assertEqual(1, len(candidates))
        self.assertEqual(6, candidates[0]["entry_number"])
        self.assertEqual("Alice", candidates[0]["current_speaker"])
        self.assertEqual("NARRATOR", candidates[0]["suggested_speaker"])
        self.assertEqual({"entry_number": 5, "speaker": "Alice", "text": None}, candidates[0]["previous"])
        self.assertEqual({"entry_number": 7, "speaker": None, "text": None}, candidates[0]["next"])

        # _context rejects bool/float/str indices even when indices 0 and 1 hold valid dicts.
        valid_rows = [
            {"speaker": "Alice", "text": "First."},
            {"speaker": "Bob", "text": "Second."},
        ]
        self.assertIsNone(speaker_repair._context("not-a-list", 0))
        self.assertIsNone(speaker_repair._context(valid_rows, True))
        self.assertIsNone(speaker_repair._context(valid_rows, False))
        self.assertIsNone(speaker_repair._context(valid_rows, 0.0))
        self.assertIsNone(speaker_repair._context(valid_rows, "0"))


if __name__ == "__main__":
    unittest.main()
