"""Symlink safety, bounded streaming, and UTF-8 identity tests for benchmark worktrees."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests.hypothesis_profile import ACTIVE_SETTINGS, given_test_settings
from tests.test_support import (
    can_symlink,
    get_isolated_git_environment,
    isolate_git_environment,
)

import benchmark_environment_identity as identity


def _init_repo(root: Path, *, quotepath: bool | None = None) -> None:
    env = get_isolated_git_environment()
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True, env=env)
    if quotepath is not None:
        subprocess.run(
            ["git", "-C", str(root), "config", "core.quotepath", "true" if quotepath else "false"],
            check=True,
            capture_output=True,
            env=env,
        )
    (root / "app").mkdir(parents=True, exist_ok=True)
    (root / "app" / "tracked.py").write_text("base = 1\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(root), "add", "app/tracked.py"],
        check=True,
        capture_output=True,
        env=env,
    )
    subprocess.run(
        [
            "git", "-C", str(root),
            "-c", "user.name=Fixture",
            "-c", "user.email=fixture@example.invalid",
            "commit", "-qm", "Initial",
        ],
        check=True,
        capture_output=True,
        env=env,
    )


def _mock_untracked_run(relative_paths: list[str] | list[bytes]):
    status_lines = []
    raw_entries = []
    for item in relative_paths:
        raw = item if isinstance(item, bytes) else item.encode("utf-8")
        raw_entries.append(raw)
        status_lines.append("?? " + raw.decode("utf-8", "replace") + "\n")
    status_text = "".join(status_lines)
    ls_bytes = b"".join(entry + b"\x00" for entry in raw_entries)
    ls_text = "".join(entry.decode("utf-8", "replace") + "\n" for entry in raw_entries)

    def fake_run(argv, **kwargs):
        command = argv[3]
        if command == "status":
            return subprocess.CompletedProcess(argv, 0, stdout=status_text, stderr="")
        if command == "diff":
            return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")
        if command == "ls-files":
            stdout = ls_text if kwargs.get("text") else ls_bytes
            stderr = "" if kwargs.get("text") else b""
            return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr=stderr)
        raise AssertionError(f"unexpected git command: {argv}")

    return fake_run


class BenchmarkEnvironmentIdentitySafetyTests(unittest.TestCase):
    @isolate_git_environment()
    def test_untracked_symlink_outside_worktree_never_reads_target_and_distinguishes_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            _init_repo(repo)
            outside_a = base / "outside_a.txt"
            outside_b = base / "outside_b.txt"
            outside_a.write_bytes(b"SYNTHETIC_OUTSIDE_CONTENT_A")
            outside_b.write_bytes(b"SYNTHETIC_OUTSIDE_CONTENT_B")
            link = repo / "app" / "leak.py"

            if can_symlink():
                link.symlink_to(outside_a)
                opened_paths = []
                real_open = os.open

                def spy_open(path, flags, *args, **kwargs):
                    opened_paths.append(path)
                    return real_open(path, flags, *args, **kwargs)

                with patch.object(os, "open", side_effect=spy_open):
                    first = identity._get_local_worktree_identity(str(repo))

                self.assertTrue(first["dirty"])
                self.assertFalse(
                    any(
                        (p.endswith(b"leak.py") if isinstance(p, bytes) else str(p).endswith("leak.py"))
                        for p in opened_paths
                    ),
                    f"symlink entry was opened: {opened_paths!r}",
                )

                # Changing outside target bytes must NEVER affect worktree sha256.
                outside_a.write_bytes(b"TOTALLY_DIFFERENT_OUTSIDE_SECRET_BYTES")
                second = identity._get_local_worktree_identity(str(repo))
                self.assertEqual(first, second)

                # Even pointing at a FIFO must never open it or hang.
                if hasattr(os, "mkfifo"):
                    outside_fifo = base / "outside.fifo"
                    os.mkfifo(outside_fifo)
                    link.unlink()
                    link.symlink_to(outside_fifo)
                    started = time.monotonic()
                    fifo_link_ident = identity._get_local_worktree_identity(str(repo))
                    self.assertLess(time.monotonic() - started, 5.0)
                    self.assertTrue(fifo_link_ident["dirty"])
                    self.assertNotEqual(first["sha256"], fifo_link_ident["sha256"])

                # Different symlink target must produce a different sha256.
                link.unlink()
                link.symlink_to(outside_b)
                third = identity._get_local_worktree_identity(str(repo))
                self.assertTrue(third["dirty"])
                self.assertNotEqual(first["sha256"], third["sha256"])

                # A regular file containing the exact target path bytes must differ from a symlink.
                target_bytes = os.fsencode(str(outside_b))
                link.unlink()
                link.write_bytes(target_bytes)
                regular_ident = identity._get_local_worktree_identity(str(repo))
                self.assertTrue(regular_ident["dirty"])
                self.assertNotEqual(third["sha256"], regular_ident["sha256"])
            else:
                # Unprivileged Windows fallback verification via _stat_no_follow/readlink mocks.
                real_stat_no_follow = identity._stat_no_follow
                fake_link = types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_size=0, st_ino=0, st_dev=0)

                def fake_leaf_link(path, *, dir_fd=None):
                    name = os.fsdecode(path) if isinstance(path, bytes) else str(path)
                    if name.endswith("leak.py"):
                        return fake_link
                    return real_stat_no_follow(path, dir_fd=dir_fd)

                with patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/leak.py"])), \
                     patch.object(identity, "_stat_no_follow", side_effect=fake_leaf_link), \
                     patch.object(os, "readlink", return_value=str(outside_a)), \
                     patch.object(os, "open", side_effect=AssertionError("must not open symlink")):
                    first = identity._get_local_worktree_identity(str(repo))
                with patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/leak.py"])), \
                     patch.object(identity, "_stat_no_follow", side_effect=fake_leaf_link), \
                     patch.object(os, "readlink", return_value=str(outside_b)), \
                     patch.object(os, "open", side_effect=AssertionError("must not open symlink")):
                    second = identity._get_local_worktree_identity(str(repo))
                self.assertTrue(first["dirty"])
                self.assertNotEqual(first["sha256"], second["sha256"])

    @isolate_git_environment()
    def test_dangling_untracked_symlink_hashes_target_without_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            _init_repo(repo)
            link = repo / "app" / "dangling.py"
            if can_symlink():
                link.symlink_to(base / "does-not-exist-one.py")
                first = identity._get_local_worktree_identity(str(repo))
                self.assertTrue(first["dirty"])
                self.assertEqual(first, identity._get_local_worktree_identity(str(repo)))
                link.unlink()
                link.symlink_to(base / "does-not-exist-two.py")
                second = identity._get_local_worktree_identity(str(repo))
                self.assertTrue(second["dirty"])
                self.assertNotEqual(first["sha256"], second["sha256"])

    @isolate_git_environment()
    def test_symlinked_directory_and_intermediate_symlink_are_never_followed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            _init_repo(repo)
            outside_dir = base / "outside_dir"
            outside_dir.mkdir()
            (outside_dir / "inside.py").write_bytes(b"OUTSIDE_DIR_SECRET_1")
            if can_symlink():
                link_dir = repo / "app" / "link_dir"
                link_dir.symlink_to(outside_dir)
                first = identity._get_local_worktree_identity(str(repo))
                self.assertTrue(first["dirty"])
                (outside_dir / "inside.py").write_bytes(b"OUTSIDE_DIR_SECRET_2")
                self.assertEqual(first, identity._get_local_worktree_identity(str(repo)))

                # Even if ls-files reports a child path through the symlinked dir, refuse it.
                with patch.object(
                    identity.subprocess, "run",
                    side_effect=_mock_untracked_run(["app/link_dir/inside.py"]),
                ):
                    with self.assertRaisesRegex(ValueError, "traversed safely"):
                        identity._get_local_worktree_identity(str(repo))

    def test_untracked_fifo_is_refused_without_blocking_on_lstat_and_open_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            (repo / "app").mkdir(parents=True)
            fifo = repo / "app" / "pipe.py"
            fake_run = _mock_untracked_run(["app/pipe.py"])

            if hasattr(os, "mkfifo"):
                os.mkfifo(fifo)
                started = time.monotonic()
                with patch.object(identity.subprocess, "run", side_effect=fake_run):
                    with self.assertRaisesRegex(ValueError, "not a regular file"):
                        identity._get_local_worktree_identity(str(repo))
                self.assertLess(time.monotonic() - started, 5.0)

                # Simulate TOCTOU race where pre-open stat reports a regular file and os.open hits the real FIFO.
                real_stat_no_follow = identity._stat_no_follow
                fake_reg = types.SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=0, st_ino=0, st_dev=0)

                def spoof_pipe_leaf(path, *, dir_fd=None):
                    name = os.fsdecode(path) if isinstance(path, bytes) else str(path)
                    if name.endswith("pipe.py"):
                        return fake_reg
                    return real_stat_no_follow(path, dir_fd=dir_fd)

                opened_flags = []
                closed_fds = []
                real_open = os.open
                real_close = os.close

                def spy_open(path, flags, *args, **kwargs):
                    fd = real_open(path, flags, *args, **kwargs)
                    if path == b"pipe.py" or str(path).endswith("pipe.py"):
                        opened_flags.append(flags)
                    return fd

                def spy_close(fd):
                    closed_fds.append(fd)
                    return real_close(fd)

                started = time.monotonic()
                with patch.object(identity.subprocess, "run", side_effect=fake_run), \
                     patch.object(identity, "_stat_no_follow", side_effect=spoof_pipe_leaf), \
                     patch.object(os, "open", side_effect=spy_open), \
                     patch.object(os, "close", side_effect=spy_close):
                    with self.assertRaisesRegex(ValueError, "not a regular file"):
                        identity._get_local_worktree_identity(str(repo))
                self.assertLess(time.monotonic() - started, 5.0)
                self.assertEqual(1, len(opened_flags))
                self.assertTrue(opened_flags[0] & getattr(os, "O_NONBLOCK", 0))
                self.assertTrue(opened_flags[0] & getattr(os, "O_NOFOLLOW", 0))
                self.assertGreaterEqual(len(closed_fds), 1)

                # Intermediate FIFO segment must fail fast via O_DIRECTORY without blocking.
                fifo_dir = repo / "app" / "pipe_dir"
                os.mkfifo(fifo_dir)
                started = time.monotonic()
                with patch.object(
                    identity.subprocess, "run",
                    side_effect=_mock_untracked_run(["app/pipe_dir/child.py"]),
                ):
                    with self.assertRaisesRegex(ValueError, "traversed safely"):
                        identity._get_local_worktree_identity(str(repo))
                self.assertLess(time.monotonic() - started, 5.0)
                fifo_dir.unlink()
            else:
                real_stat_no_follow = identity._stat_no_follow
                fake_fifo = types.SimpleNamespace(st_mode=stat.S_IFIFO | 0o644, st_size=0, st_ino=0, st_dev=0)

                def spoof_fifo_leaf(path, *, dir_fd=None):
                    name = os.fsdecode(path) if isinstance(path, bytes) else str(path)
                    if name.endswith("pipe.py"):
                        return fake_fifo
                    return real_stat_no_follow(path, dir_fd=dir_fd)

                with patch.object(identity.subprocess, "run", side_effect=fake_run), \
                     patch.object(identity, "_stat_no_follow", side_effect=spoof_fifo_leaf):
                    with self.assertRaisesRegex(ValueError, "not a regular file"):
                        identity._get_local_worktree_identity(str(repo))

    def test_toctou_symlink_swap_between_lstat_and_open_is_refused_by_nofollow(self):
        if not (can_symlink() and hasattr(os, "O_NOFOLLOW")):
            return
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            outside = base / "outside.txt"
            outside.write_bytes(b"SECRET_TARGET")
            (repo / "app" / "swapped.py").symlink_to(outside)
            real_stat_no_follow = identity._stat_no_follow
            fake_reg = types.SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=13, st_ino=0, st_dev=0)

            def spoof_swapped_leaf(path, *, dir_fd=None):
                name = os.fsdecode(path) if isinstance(path, bytes) else str(path)
                if name.endswith("swapped.py"):
                    return fake_reg
                return real_stat_no_follow(path, dir_fd=dir_fd)

            with patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/swapped.py"])), \
                 patch.object(identity, "_stat_no_follow", side_effect=spoof_swapped_leaf):
                with self.assertRaisesRegex(ValueError, "opened safely"):
                    identity._get_local_worktree_identity(str(repo))

    @isolate_git_environment()
    def test_oversized_untracked_file_and_total_cap_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            _init_repo(repo)
            huge = repo / "app" / "huge.bin"
            # Sparse file exceeding default MAX_UNTRACKED_FILE_BYTES without allocating real RAM.
            with open(huge, "wb") as handle:
                handle.truncate(identity.MAX_UNTRACKED_FILE_BYTES + 1)
            opened_huge = []
            real_open = os.open

            def spy_huge_open(path, flags, *args, **kwargs):
                if path == b"huge.bin" or str(path).endswith("huge.bin"):
                    opened_huge.append(path)
                return real_open(path, flags, *args, **kwargs)

            with patch.object(os, "open", side_effect=spy_huge_open):
                with self.assertRaisesRegex(ValueError, "byte limit"):
                    identity._get_local_worktree_identity(str(repo))
            self.assertEqual([], opened_huge)
            huge.unlink()

            # Exact boundary check under a small patched cap.
            bounded = repo / "app" / "bounded.py"
            bounded.write_bytes(b"x" * 1024)
            with patch.object(identity, "MAX_UNTRACKED_FILE_BYTES", 1024):
                exact = identity._get_local_worktree_identity(str(repo))
                self.assertTrue(exact["dirty"])
                bounded.write_bytes(b"x" * 1025)
                with self.assertRaisesRegex(ValueError, "byte limit"):
                    identity._get_local_worktree_identity(str(repo))

                # Lying stat.st_size == 0 must STILL be stopped by the streaming read loop.
                real_stat_no_follow = identity._stat_no_follow
                real_fstat = os.fstat

                def zero_size(st):
                    return types.SimpleNamespace(
                        st_mode=st.st_mode, st_size=0, st_ino=st.st_ino, st_dev=st.st_dev
                    )

                with patch.object(identity, "_stat_no_follow", side_effect=lambda *a, **kw: zero_size(real_stat_no_follow(*a, **kw))), \
                     patch.object(os, "fstat", side_effect=lambda fd: zero_size(real_fstat(fd))):
                    with self.assertRaisesRegex(ValueError, "byte limit"):
                        identity._get_local_worktree_identity(str(repo))

                # File growing between lstat and fstat is stopped by fstat before reading.
                def grown_fstat(fd, size):
                    st = real_fstat(fd)
                    return types.SimpleNamespace(
                        st_mode=st.st_mode, st_size=size, st_ino=st.st_ino, st_dev=st.st_dev
                    )

                with patch.object(identity, "_stat_no_follow", side_effect=lambda *a, **kw: zero_size(real_stat_no_follow(*a, **kw))), \
                     patch.object(os, "fstat", side_effect=lambda fd: grown_fstat(fd, 1025)), \
                     patch.object(os, "fdopen", side_effect=AssertionError("must not read grown file")):
                    with self.assertRaisesRegex(ValueError, "byte limit"):
                        identity._get_local_worktree_identity(str(repo))

            # Cumulative total cap across multiple individually allowed files
            # accepts exact equality, rejects before opening the overflowing file,
            # rejects fstat growth before reading, and catches lying st_size in the read loop.
            bounded.write_bytes(b"a" * 750)
            (repo / "app" / "second.py").write_bytes(b"b" * 750)
            with patch.object(identity, "MAX_UNTRACKED_FILE_BYTES", 1024), \
                 patch.object(identity, "MAX_UNTRACKED_TOTAL_BYTES", 1500):
                self.assertTrue(identity._get_local_worktree_identity(str(repo))["dirty"])

            bounded.write_bytes(b"a" * 900)
            (repo / "app" / "second.py").write_bytes(b"b" * 900)
            opened_second = []
            real_open = os.open

            def spy_open(path, flags, *args, **kwargs):
                if path == b"second.py" or str(path).endswith("second.py"):
                    opened_second.append(path)
                return real_open(path, flags, *args, **kwargs)

            with patch.object(identity, "MAX_UNTRACKED_FILE_BYTES", 1024), \
                 patch.object(identity, "MAX_UNTRACKED_TOTAL_BYTES", 1500), \
                 patch.object(os, "open", side_effect=spy_open):
                with self.assertRaisesRegex(ValueError, "total size limit"):
                    identity._get_local_worktree_identity(str(repo))
            self.assertEqual([], opened_second)

            real_stat_no_follow = identity._stat_no_follow
            real_fstat = os.fstat

            def zero_size_second(st):
                return types.SimpleNamespace(
                    st_mode=st.st_mode, st_size=0, st_ino=st.st_ino, st_dev=st.st_dev
                )

            def grown_total_fstat(fd):
                st = real_fstat(fd)
                return types.SimpleNamespace(
                    st_mode=st.st_mode, st_size=900, st_ino=st.st_ino, st_dev=st.st_dev
                )

            real_fdopen = os.fdopen
            fdopen_count = [0]

            def counting_fdopen(fd, mode="rb", *args, **kwargs):
                fdopen_count[0] += 1
                if fdopen_count[0] > 1:
                    raise AssertionError("must not read overflowing file")
                return real_fdopen(fd, mode, *args, **kwargs)

            with patch.object(identity, "MAX_UNTRACKED_FILE_BYTES", 1024), \
                 patch.object(identity, "MAX_UNTRACKED_TOTAL_BYTES", 1500), \
                 patch.object(identity, "_stat_no_follow", side_effect=lambda *a, **kw: zero_size_second(real_stat_no_follow(*a, **kw))), \
                 patch.object(os, "fstat", side_effect=grown_total_fstat), \
                 patch.object(os, "fdopen", side_effect=counting_fdopen):
                with self.assertRaisesRegex(ValueError, "total size limit"):
                    identity._get_local_worktree_identity(str(repo))
            self.assertEqual(1, fdopen_count[0])

            with patch.object(identity, "MAX_UNTRACKED_FILE_BYTES", 1024), \
                 patch.object(identity, "MAX_UNTRACKED_TOTAL_BYTES", 1500), \
                 patch.object(identity, "_stat_no_follow", side_effect=lambda *a, **kw: zero_size_second(real_stat_no_follow(*a, **kw))), \
                 patch.object(os, "fstat", side_effect=lambda fd: zero_size_second(real_fstat(fd))):
                with self.assertRaisesRegex(ValueError, "total size limit"):
                    identity._get_local_worktree_identity(str(repo))

    @isolate_git_environment()
    def test_chunked_regular_file_hashing_parity_and_bounded_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            _init_repo(repo)
            payload = bytes(range(256)) * 520 + b"tail-marker-1"  # > 133 KiB (> 2 chunks)
            target = repo / "app" / "large.py"
            target.write_bytes(payload)

            read_sizes = []
            real_fdopen = os.fdopen

            class BoundedSpyReader:
                def __init__(self, inner):
                    self._inner = inner

                def read(self, size=-1):
                    read_sizes.append(size)
                    return self._inner.read(size)

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, *args):
                    return self._inner.__exit__(*args)

            with patch.object(os, "fdopen", side_effect=lambda fd, mode="rb", *a, **kw: BoundedSpyReader(real_fdopen(fd, mode, *a, **kw))):
                default_ident = identity._get_local_worktree_identity(str(repo))

            self.assertTrue(default_ident["dirty"])
            self.assertGreaterEqual(len(read_sizes), 3)
            self.assertTrue(all(0 < size <= identity.UNTRACKED_HASH_CHUNK_BYTES for size in read_sizes), read_sizes)

            # Chunk-size invariance: tiny, medium, and single-shot chunk sizes match identically.
            for chunk_size in (17, 4096, len(payload) + 1):
                with self.subTest(chunk_size=chunk_size), \
                     patch.object(identity, "UNTRACKED_HASH_CHUNK_BYTES", chunk_size):
                    self.assertEqual(default_ident, identity._get_local_worktree_identity(str(repo)))

            # Flipping one byte near the tail changes the digest.
            target.write_bytes(payload[:-1] + b"2")
            changed = identity._get_local_worktree_identity(str(repo))
            self.assertNotEqual(default_ident["sha256"], changed["sha256"])

    def test_deleted_file_race_raises_controlled_value_error_without_host_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            (repo / "app").mkdir(parents=True)
            fake_run = _mock_untracked_run(["app/vanished.py"])

            # Missing before lstat.
            with patch.object(identity.subprocess, "run", side_effect=fake_run):
                with self.assertRaises(ValueError) as ctx:
                    identity._get_local_worktree_identity(str(repo))
            self.assertNotIn(str(repo), str(ctx.exception))

            # Deleted between pre-open stat and os.open.
            vanished = repo / "app" / "vanished.py"
            vanished.write_bytes(b"temporary")
            real_stat_no_follow = identity._stat_no_follow

            def unlink_after_stat(path, *, dir_fd=None):
                st = real_stat_no_follow(path, dir_fd=dir_fd)
                if (isinstance(path, bytes) and path.endswith(b"vanished.py")) or str(path).endswith("vanished.py"):
                    vanished.unlink()
                return st

            with patch.object(identity.subprocess, "run", side_effect=fake_run), \
                 patch.object(identity, "_stat_no_follow", side_effect=unlink_after_stat):
                with self.assertRaises(ValueError) as ctx:
                    identity._get_local_worktree_identity(str(repo))
            self.assertNotIn(str(repo), str(ctx.exception))

    @isolate_git_environment()
    def test_locale_independent_utf8_and_non_utf8_paths_under_c_locale(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            _init_repo(repo, quotepath=False)
            utf8_file = repo / "app" / "caf\u00e9.py"
            utf8_file.write_text("# caf\u00e9 v1\n", encoding="utf-8")
            quoted_file = repo / "app" / 'a "b".py'
            quoted_file.write_bytes(b"quoted-1")
            raw_posix_path = None
            if os.name != "nt":
                raw_posix_path = os.fsencode(str(repo / "app")) + b"/nonutf8_\xff.py"
                with open(raw_posix_path, "wb") as handle:
                    handle.write(b"raw-bytes-1")

            # Verify subprocess text=True calls pass encoding="utf-8", errors="replace".
            seen_text_kwargs = []
            real_run = subprocess.run

            def spy_run(argv, **kwargs):
                if kwargs.get("text"):
                    seen_text_kwargs.append((argv[3], kwargs.get("encoding"), kwargs.get("errors")))
                return real_run(argv, **kwargs)

            with patch.object(identity.subprocess, "run", side_effect=spy_run):
                parent_obs = identity.get_benchmark_runtime_observations(str(repo))
            self.assertTrue(parent_obs["worktree"]["dirty"])
            self.assertTrue(seen_text_kwargs)
            for cmd, encoding, errors in seen_text_kwargs:
                self.assertEqual("utf-8", encoding, f"{cmd} missing utf-8 encoding")
                self.assertEqual("replace", errors, f"{cmd} missing errors='replace'")

            # Run in a real LC_ALL=C PYTHONUTF8=0 PYTHONCOERCECLOCALE=0 subprocess.
            child_env = get_isolated_git_environment()
            child_env["LC_ALL"] = "C"
            child_env["LANG"] = "C"
            child_env["PYTHONUTF8"] = "0"
            child_env["PYTHONCOERCECLOCALE"] = "0"
            app_dir = str(Path(__file__).resolve().parents[1])
            script = (
                f"import json, sys; sys.path.insert(0, {app_dir!r}); "
                "import benchmark_environment_identity as bei; "
                f"print(json.dumps(bei.get_benchmark_runtime_observations({str(repo)!r})))"
            )
            child = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=child_env, timeout=20, check=False,
            )
            self.assertEqual(0, child.returncode, child.stderr)
            child_obs = json.loads(child.stdout.strip().splitlines()[-1])
            self.assertEqual(parent_obs["git_commit"], child_obs["git_commit"])
            self.assertEqual(parent_obs["worktree"], child_obs["worktree"])

            # Editing the UTF-8 filename must change the worktree sha256 (proving it was hashed, not skipped).
            utf8_file.write_text("# caf\u00e9 v2\n", encoding="utf-8")
            updated = identity._get_local_worktree_identity(str(repo))
            self.assertNotEqual(parent_obs["worktree"]["sha256"], updated["sha256"])

    @isolate_git_environment()
    def test_clean_dirty_nested_repo_fallback_parity_and_path_traversal_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            _init_repo(repo)

            # Clean worktree preserves exact clean digest and dirty=False.
            clean = identity._get_local_worktree_identity(str(repo))
            expected_clean = hashlib.sha256(b"\x00" * 16).hexdigest()
            self.assertEqual({"dirty": False, "sha256": expected_clean}, clean)

            # POSIX Linux/macOS must enable the dir_fd path (not silently degrade).
            if os.name != "nt" and hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
                self.assertTrue(identity._SUPPORTS_DIR_FD)

            # Untracked directory entry with trailing slash (e.g. nested git repo) is skipped cleanly,
            # while a trailing-slash symlink is hashed by target and never followed.
            subrepo = repo / "app" / "subrepo"
            subrepo.mkdir()
            with patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/subrepo/"])):
                with_sub = identity._get_local_worktree_identity(str(repo))
            self.assertTrue(with_sub["dirty"])
            self.assertNotEqual(clean["sha256"], with_sub["sha256"])

            # Untracked regular file + symlink give identical digest across POSIX dir_fd and fallback path,
            # and follow the exact type-tagged length-prefixed framing.
            (repo / "app" / "extra.py").write_bytes(b"regular-payload")
            if can_symlink():
                (repo / "app" / "sym.py").symlink_to(base / "external.txt")
            posix_ident = identity._get_local_worktree_identity(str(repo))
            with patch.object(identity, "_SUPPORTS_DIR_FD", False):
                fallback_ident = identity._get_local_worktree_identity(str(repo))
            self.assertEqual(posix_ident, fallback_ident)

            def frame(fields):
                digest = hashlib.sha256()
                for field in fields:
                    digest.update(len(field).to_bytes(8, "big"))
                    digest.update(field)
                return digest.hexdigest()

            with patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/extra.py"])):
                reg_only = identity._get_local_worktree_identity(str(repo))
            self.assertEqual(
                frame([
                    b"?? app/extra.py\n",
                    b"",
                    b"file",
                    b"app/extra.py",
                    len(b"regular-payload").to_bytes(8, "big"),
                    hashlib.sha256(b"regular-payload").digest(),
                ]),
                reg_only["sha256"],
            )
            if can_symlink():
                with patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/sym.py"])):
                    sym_only = identity._get_local_worktree_identity(str(repo))
                self.assertEqual(
                    frame([
                        b"?? app/sym.py\n",
                        b"",
                        b"symlink",
                        b"app/sym.py",
                        os.fsencode(str(base / "external.txt")),
                    ]),
                    sym_only["sha256"],
                )

            # Fallback path refuses Windows name-surrogate reparse points (junctions) on intermediate dirs.
            real_stat_no_follow = identity._stat_no_follow
            junction_stat = types.SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o755, st_size=0, st_ino=0, st_dev=0,
                st_reparse_tag=0xA0000003,
            )

            def fake_junction(path, *, dir_fd=None):
                if str(path).endswith("junc"):
                    return junction_stat
                return real_stat_no_follow(path, dir_fd=dir_fd)

            with patch.object(identity, "_SUPPORTS_DIR_FD", False), \
                 patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/junc/inside.py"])), \
                 patch.object(identity, "_stat_no_follow", side_effect=fake_junction):
                with self.assertRaisesRegex(ValueError, "traversed safely"):
                    identity._get_local_worktree_identity(str(repo))

            # Regular file with trailing slash must be refused.
            with patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/extra.py/"])):
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    identity._get_local_worktree_identity(str(repo))

            # Device or inode mismatch between pre-open stat and fstat must be refused.
            real_fstat = os.fstat
            for changed_field in ("st_ino", "st_dev"):
                def mismatched_fstat(fd, field=changed_field):
                    st = real_fstat(fd)
                    return types.SimpleNamespace(
                        st_mode=st.st_mode,
                        st_size=st.st_size,
                        st_ino=st.st_ino + (1 if field == "st_ino" else 0),
                        st_dev=st.st_dev + (1 if field == "st_dev" else 0),
                    )

                with self.subTest(changed_field=changed_field), \
                     patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/extra.py"])), \
                     patch.object(os, "fstat", side_effect=mismatched_fstat):
                    with self.assertRaisesRegex(ValueError, "changed during identity scan"):
                        identity._get_local_worktree_identity(str(repo))

            # Fallback path must refuse replacement between os.open and post-open lstat.
            extra_path = repo / "app" / "extra.py"
            real_open = os.open
            swapped_after_open = [False]

            def replace_after_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if not swapped_after_open[0] and str(path).endswith("extra.py"):
                    swapped_after_open[0] = True
                    replacement = repo / "app" / "extra_new.py"
                    replacement.write_bytes(b"swapped-after-open")
                    os.replace(replacement, extra_path)
                return fd

            with patch.object(identity, "_SUPPORTS_DIR_FD", False), \
                 patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/extra.py"])), \
                 patch.object(os, "open", side_effect=replace_after_open):
                with self.assertRaisesRegex(ValueError, "changed during identity scan"):
                    identity._get_local_worktree_identity(str(repo))

            # Fallback path must refuse a parent directory swapped for a link after the walk.
            if can_symlink():
                outside = base / "outside_parent"
                outside.mkdir()
                (outside / "x.py").write_bytes(b"OUTSIDE_SECRET")
                parent = repo / "app" / "parent"
                real_hash_open_fd = identity._stream_hash_open_fd
                for swap_back in (False, True):
                    parent.mkdir()
                    (parent / "x.py").write_bytes(b"inside")

                    def swap_parent(path, *, dir_fd=None):
                        info = real_stat_no_follow(path, dir_fd=dir_fd)
                        if str(path).endswith("parent") and not (base / "aside").exists():
                            parent.rename(base / "aside")
                            parent.symlink_to(outside)
                        return info

                    def restore_parent(*args, swap_back=swap_back):
                        result = real_hash_open_fd(*args)
                        if swap_back:
                            parent.unlink()
                            (base / "aside").rename(parent)
                            (base / "aside").mkdir()
                        return result

                    with self.subTest(swap_back=swap_back), \
                         patch.object(identity, "_SUPPORTS_DIR_FD", False), \
                         patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run(["app/parent/x.py"])), \
                         patch.object(identity, "_stat_no_follow", side_effect=swap_parent), \
                         patch.object(identity, "_stream_hash_open_fd", side_effect=restore_parent):
                        with self.assertRaisesRegex(ValueError, "traversed safely|changed during identity scan"):
                            identity._get_local_worktree_identity(str(repo))
                    if parent.is_symlink():
                        parent.unlink()
                    else:
                        (parent / "x.py").unlink()
                        parent.rmdir()
                    aside = base / "aside"
                    if (aside / "x.py").exists():
                        (aside / "x.py").unlink()
                    aside.rmdir()

            # Path traversal or absolute paths from ls-files are refused.
            for bad_path in ("../escape.py", "app/../escape.py", "./escape.py", "app/./x.py", "/etc/passwd", "app//dup.py"):
                with self.subTest(bad_path=bad_path), \
                     patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run([bad_path])):
                    with self.assertRaisesRegex(ValueError, "invalid untracked benchmark path"):
                        identity._get_local_worktree_identity(str(repo))

            with patch.object(identity.os, "name", "nt"):
                for nt_bad in (b"app\\x.py", b"C:x.py", b"C:/x.py"):
                    with self.subTest(nt_bad=nt_bad), self.assertRaisesRegex(ValueError, "invalid untracked benchmark path"):
                        identity._split_relative_parts(nt_bad)

    @isolate_git_environment()
    def test_every_scan_closes_its_descriptors_and_a_failed_listing_is_refused(self):
        self.assertEqual((16 * 1024 * 1024, 64 * 1024 * 1024),
                         (identity.MAX_UNTRACKED_FILE_BYTES, identity.MAX_UNTRACKED_TOTAL_BYTES))
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            _init_repo(repo)
            nested = repo / "app" / "one" / "two"
            nested.mkdir(parents=True)
            (nested / "x.py").write_bytes(b"x")
            before_ignored = identity._get_local_worktree_identity(str(repo))
            (repo / ".git" / "info").mkdir(exist_ok=True)
            (repo / ".git" / "info" / "exclude").write_text("*.ignored\n", encoding="utf-8")
            (repo / "app" / "cache.ignored").write_bytes(b"ignored")
            self.assertEqual(before_ignored, identity._get_local_worktree_identity(str(repo)))
            real_run = subprocess.run

            def failed_listing(argv, **kwargs):
                result = real_run(argv, **kwargs)
                if argv[3] == "ls-files":
                    result.returncode = 128
                return result

            with patch.object(identity.subprocess, "run", side_effect=failed_listing):
                with self.assertRaisesRegex(ValueError, "could not be identified"):
                    identity._get_local_worktree_identity(str(repo))

            if not os.path.isdir("/dev/fd"):
                return
            irregular = types.SimpleNamespace(st_mode=stat.S_IFIFO | 0o644, st_size=0, st_ino=0, st_dev=0)
            for path, fstat_result, message in (
                ("app/one/two/x.py", None, None),
                ("app/one/two/gone.py", None, "could not be read"),
                ("app/one/two/gone/x.py", None, "traversed safely"),
                ("app/one/two/x.py", irregular, "not a regular file"),
            ):
                with self.subTest(path=path, message=message), \
                     patch.object(identity.subprocess, "run", side_effect=_mock_untracked_run([path])):
                    before = len(os.listdir("/dev/fd"))
                    with patch.object(os, "fstat", return_value=fstat_result) if fstat_result else patch.object(os, "fstat", os.fstat):
                        if message is None:
                            identity._get_local_worktree_identity(str(repo))
                        else:
                            with self.assertRaisesRegex(ValueError, message):
                                identity._get_local_worktree_identity(str(repo))
                    self.assertEqual(before, len(os.listdir("/dev/fd")))


class BenchmarkEnvironmentIdentityPropertyTests(unittest.TestCase):
    def test_hypothesis_tests_use_shared_profile(self):
        found = given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(found), 2)
        for name, configured in found.items():
            self.assertIs(ACTIVE_SETTINGS, configured, name)

    @given(
        outside_a=st.binary(min_size=0, max_size=256),
        outside_b=st.binary(min_size=0, max_size=256),
        suffix_a=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=12),
        suffix_b=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=12),
    )
    @example(
        outside_a=b"SYNTHETIC_OUTSIDE_CONTENT",
        outside_b=b"MODIFIED_OUTSIDE_CONTENT",
        suffix_a="target_a",
        suffix_b="target_b",
    )
    def test_property_untracked_symlink_ignores_outside_content_and_distinguishes_targets(
        self, outside_a, outside_b, suffix_a, suffix_b
    ):
        if outside_a == outside_b:
            outside_b = outside_a + b"\x01"
        if suffix_a == suffix_b:
            suffix_b = suffix_a + "_other"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            target_a = base / f"out_{suffix_a}.txt"
            target_b = base / f"out_{suffix_b}.txt"
            target_a.write_bytes(outside_a)
            target_b.write_bytes(outside_b)
            fake_run = _mock_untracked_run(["app/link.py"])

            if can_symlink():
                link = repo / "app" / "link.py"
                link.symlink_to(target_a)
                with patch.object(identity.subprocess, "run", side_effect=fake_run):
                    first = identity._get_local_worktree_identity(str(repo))
                    target_a.write_bytes(outside_b)
                    second = identity._get_local_worktree_identity(str(repo))
                    link.unlink()
                    link.symlink_to(target_b)
                    third = identity._get_local_worktree_identity(str(repo))
            else:
                real_stat_no_follow = identity._stat_no_follow
                fake_link = types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_size=0, st_ino=0, st_dev=0)

                def fake_prop_link(path, *, dir_fd=None):
                    name = os.fsdecode(path) if isinstance(path, bytes) else str(path)
                    if name.endswith("link.py"):
                        return fake_link
                    return real_stat_no_follow(path, dir_fd=dir_fd)

                with patch.object(identity.subprocess, "run", side_effect=fake_run), \
                     patch.object(identity, "_stat_no_follow", side_effect=fake_prop_link):
                    with patch.object(os, "readlink", return_value=str(target_a)):
                        first = identity._get_local_worktree_identity(str(repo))
                        target_a.write_bytes(outside_b)
                        second = identity._get_local_worktree_identity(str(repo))
                    with patch.object(os, "readlink", return_value=str(target_b)):
                        third = identity._get_local_worktree_identity(str(repo))

            self.assertTrue(first["dirty"])
            self.assertEqual(first["sha256"], second["sha256"])
            self.assertNotEqual(first["sha256"], third["sha256"])

    @given(
        payload=st.binary(min_size=0, max_size=4096),
        chunk_a=st.integers(min_value=1, max_value=2048),
        chunk_b=st.integers(min_value=1, max_value=2048),
    )
    @example(payload=b"SYNTHETIC_OUTSIDE_CONTENT", chunk_a=7, chunk_b=64)
    @example(payload=b"", chunk_a=1, chunk_b=64)
    def test_property_regular_file_chunk_parity_and_symlink_type_separation(
        self, payload, chunk_a, chunk_b
    ):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            entry = repo / "app" / "entry.py"
            entry.write_bytes(payload)
            fake_run = _mock_untracked_run(["app/entry.py"])

            with patch.object(identity.subprocess, "run", side_effect=fake_run):
                with patch.object(identity, "UNTRACKED_HASH_CHUNK_BYTES", chunk_a, create=True):
                    ident_a = identity._get_local_worktree_identity(str(repo))
                with patch.object(identity, "UNTRACKED_HASH_CHUNK_BYTES", chunk_b, create=True):
                    ident_b = identity._get_local_worktree_identity(str(repo))
                with patch.object(identity, "UNTRACKED_HASH_CHUNK_BYTES", len(payload) + 1, create=True):
                    ident_full = identity._get_local_worktree_identity(str(repo))

            self.assertTrue(ident_a["dirty"])
            self.assertEqual(ident_a["sha256"], ident_b["sha256"])
            self.assertEqual(ident_a["sha256"], ident_full["sha256"])

            # A symlink pointing to an outside file holding the EXACT same payload must NOT collide.
            outside = base / "same_payload.py"
            outside.write_bytes(payload)
            if can_symlink():
                entry.unlink()
                entry.symlink_to(outside)
                with patch.object(identity.subprocess, "run", side_effect=fake_run):
                    symlink_ident = identity._get_local_worktree_identity(str(repo))
                self.assertNotEqual(ident_a["sha256"], symlink_ident["sha256"])


if __name__ == "__main__":
    unittest.main()
