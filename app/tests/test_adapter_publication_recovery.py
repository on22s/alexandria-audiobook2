"""Safe UTF-8 and descriptor-bound checkpoint generation journal reading (#4060)."""
import json
import locale
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import adapter_publication as publication
from tests import hypothesis_profile  # noqa: F401 - installs shared profile
from tests.test_support import can_symlink
from tests.test_windows_file_identity import NTFS, REFS, SimulatedWindows


def _write_journal(root, adapter_name, *, payload_bytes=None):
    journal = publication.get_adapter_checkpoint_generation_journal(root / adapter_name)
    if payload_bytes is None:
        payload_bytes = json.dumps({"adapter": adapter_name}, ensure_ascii=False).encode("utf-8")
    journal.write_bytes(payload_bytes)
    return journal


def _make_padded_valid_journal_bytes(adapter_name, target_size):
    base = json.dumps({"adapter": adapter_name}, ensure_ascii=False).encode("utf-8")
    if target_size < len(base):
        raise ValueError("target_size smaller than base JSON payload")
    return base + (b" " * (target_size - len(base)))


def _assert_path_free_fallback(case, command, root, journal_name, extra_secrets=()):
    case.assertIsNotNone(command)
    case.assertTrue(
        command.startswith("inspect retained checkpoint generation journal "),
        command,
    )
    case.assertIn(shlex.quote(journal_name), command)
    case.assertNotIn("--recover-output", command)
    for forbidden in (str(root), str(root.resolve()), *extra_secrets):
        case.assertNotIn(forbidden, command)


def _valid_adapter_name_strategy():
    safe_chars = st.characters(
        whitelist_categories=("Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Pc", "Pd"),
        min_codepoint=33,
        max_codepoint=0x30FF,
        blacklist_characters="/\\:\x00",
    )
    return st.text(alphabet=safe_chars, min_size=1, max_size=40).filter(
        lambda name: name not in ("", ".", "..") and Path(name).name == name
    )


class CheckpointGenerationRecoveryCommandTests(unittest.TestCase):
    def test_non_ascii_utf8_journal_succeeds_under_non_utf8_locale_and_subprocess(self):
        real_read_text = Path.read_text

        def read_in_ascii(path, encoding=None, errors=None):
            return real_read_text(path, encoding=encoding or "ascii", errors=errors)

        for name in ("caf\u00e9_voice", "Zo\u00eb", "\u65e5\u672c\u8a9e_voice", "O'Brien_caf\u00e9"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_journal(root, name)
                with patch.object(locale, "getpreferredencoding", return_value="cp1252"), \
                        patch.object(Path, "read_text", read_in_ascii):
                    command = publication.get_adapter_checkpoint_generation_recovery_command(root)
                self.assertIsNotNone(command)
                self.assertNotIn("inspect retained", command)
                argv = shlex.split(command)
                self.assertEqual("app/adapter_checkpoint_transaction.py", argv[0])
                self.assertEqual(["--recover-output", str(root.resolve() / name)], argv[1:])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "caf\u00e9_voice"
            _write_journal(root, name)
            env = os.environ.copy()
            env.pop("ARGV0", None)
            env["LC_ALL"] = "C"
            env["PYTHONCOERCECLOCALE"] = "0"
            env["PYTHONUTF8"] = "0"
            env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
            script = (
                "import sys, adapter_publication as ap\n"
                "cmd = ap.get_adapter_checkpoint_generation_recovery_command(sys.argv[1])\n"
                "sys.stdout.buffer.write((cmd or '').encode('utf-8'))\n"
            )
            result = subprocess.run(
                [sys.executable, "-c", script, str(root)],
                capture_output=True,
                env=env,
                timeout=30,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stderr.decode("utf-8", "replace"))
            command = result.stdout.decode("utf-8")
            argv = shlex.split(command)
            self.assertEqual("app/adapter_checkpoint_transaction.py", argv[0], command)
            self.assertEqual(["--recover-output", str(root.resolve() / name)], argv[1:], command)

    def test_open_passes_nofollow_and_nonblock_and_tolerates_missing_windows_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_journal(root, "caf\u00e9_voice")
            real_open = publication.os.open
            sentinel_binary = 1 << 27
            sentinel_nofollow = 1 << 28
            sentinel_nonblock = 1 << 29
            observed = []

            def capture_open(path, flags, *args, **kwargs):
                observed.append(flags)
                clean_flags = flags & ~(sentinel_binary | sentinel_nofollow | sentinel_nonblock)
                return real_open(path, clean_flags, *args, **kwargs)

            with patch.object(publication.os, "O_BINARY", sentinel_binary, create=True), \
                    patch.object(publication.os, "O_NOFOLLOW", sentinel_nofollow, create=True), \
                    patch.object(publication.os, "O_NONBLOCK", sentinel_nonblock, create=True), \
                    patch.object(publication.os, "open", side_effect=capture_open):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            self.assertIn("--recover-output", command)
            self.assertEqual(1, len(observed))
            self.assertTrue(observed[0] & sentinel_binary)
            self.assertTrue(observed[0] & sentinel_nofollow)
            self.assertTrue(observed[0] & sentinel_nonblock)

            for id_high in (NTFS, REFS):
                with self.subTest(windows_id_high=id_high), SimulatedWindows(id_high=id_high):
                    sim_command = publication.get_adapter_checkpoint_generation_recovery_command(root)
                    self.assertIn("--recover-output", sim_command)
                    self.assertEqual(
                        ["--recover-output", str(root.resolve() / "caf\u00e9_voice")],
                        shlex.split(sim_command)[1:],
                    )

            # Simulate Windows where O_NOFOLLOW and O_NONBLOCK do not exist on os.
            win_flags = []

            def windows_open(path, flags, *args, **kwargs):
                win_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)

            win_os = SimpleNamespace(
                name="nt",
                O_RDONLY=os.O_RDONLY,
                O_BINARY=getattr(os, "O_BINARY", 0),
                lstat=os.lstat,
                fstat=os.fstat,
                open=windows_open,
                read=os.read,
                close=os.close,
                path=os.path,
            )
            with patch.object(publication, "os", win_os):
                win_command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            self.assertIn("--recover-output", win_command)
            self.assertEqual([os.O_RDONLY | getattr(os, "O_BINARY", 0)], win_flags)

    def test_symlink_static_and_toctou_swap_fall_back_without_leaking_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "SecretOwnerFolder"
            root.mkdir()
            outside = Path(tmp) / "ExternalTargetSecret.json"
            journal = publication.get_adapter_checkpoint_generation_journal(root / "voice_a")
            outside.write_bytes(json.dumps({"adapter": "voice_a"}).encode("utf-8"))

            if can_symlink():
                # Static symlink to a valid journal outside root.
                journal.symlink_to(outside)
                with patch.object(publication.os, "open", side_effect=AssertionError("must not open symlink")):
                    command = publication.get_adapter_checkpoint_generation_recovery_command(root)
                _assert_path_free_fallback(
                    self, command, root, journal.name, extra_secrets=("SecretOwnerFolder", "ExternalTargetSecret")
                )

                # TOCTOU swap: regular file replaced by real symlink right after lstat -> O_NOFOLLOW refuses.
                journal.unlink()
                journal.write_bytes(json.dumps({"adapter": "voice_a"}).encode("utf-8"))
                real_lstat = publication.os.lstat

                def swap_to_symlink(path, *args, **kwargs):
                    info = real_lstat(path, *args, **kwargs)
                    if Path(path) == journal:
                        journal.unlink()
                        journal.symlink_to(outside)
                    return info

                with patch.object(publication.os, "lstat", side_effect=swap_to_symlink):
                    command = publication.get_adapter_checkpoint_generation_recovery_command(root)
                _assert_path_free_fallback(
                    self, command, root, journal.name, extra_secrets=("SecretOwnerFolder", "ExternalTargetSecret")
                )
                journal.unlink()

            # Platform-independent simulation of Windows (no O_NOFOLLOW) TOCTOU identity swap.
            journal.write_bytes(json.dumps({"adapter": "voice_a"}).encode("utf-8"))
            real_lstat = os.lstat
            real_fstat = os.fstat

            def mismatched_fstat(fd):
                opened = real_fstat(fd)
                return SimpleNamespace(
                    st_mode=opened.st_mode,
                    st_dev=opened.st_dev,
                    st_ino=opened.st_ino + 1,
                    st_size=opened.st_size,
                )

            win_os = SimpleNamespace(
                name="nt",
                O_RDONLY=os.O_RDONLY,
                lstat=real_lstat,
                fstat=mismatched_fstat,
                open=os.open,
                read=os.read,
                close=os.close,
                path=os.path,
            )
            with patch.object(publication, "os", win_os):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("SecretOwnerFolder",))

            def mismatched_dev_fstat(fd):
                opened = real_fstat(fd)
                return SimpleNamespace(
                    st_mode=opened.st_mode,
                    st_dev=opened.st_dev + 1,
                    st_ino=opened.st_ino,
                    st_size=opened.st_size,
                )

            dev_win_os = SimpleNamespace(
                name="nt",
                O_RDONLY=os.O_RDONLY,
                lstat=real_lstat,
                fstat=mismatched_dev_fstat,
                open=os.open,
                read=os.read,
                close=os.close,
                path=os.path,
            )
            with patch.object(publication, "os", dev_win_os):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("SecretOwnerFolder",))

    def test_fifo_and_non_regular_entries_fall_back_without_blocking_or_leaking_fds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "PrivateModelsDir"
            root.mkdir()
            journal = publication.get_adapter_checkpoint_generation_journal(root / "voice_fifo")

            # Directory matching prefix must fall back without crashing or leaking root path.
            journal.mkdir()
            command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("PrivateModelsDir",))
            journal.rmdir()

            # Real POSIX FIFO: run in bounded child processes so a regression
            # or mutation that drops O_NONBLOCK fails fast instead of hanging.
            if hasattr(os, "mkfifo"):
                app_dir = str(Path(__file__).resolve().parent.parent)
                os.mkfifo(journal)
                static_child = (
                    "import sys\n"
                    "sys.path.insert(0, sys.argv[1])\n"
                    "import adapter_publication as ap\n"
                    "def forbid_open(*args, **kwargs):\n"
                    "    raise AssertionError('must not open static FIFO')\n"
                    "ap.os.open = forbid_open\n"
                    "cmd = ap.get_adapter_checkpoint_generation_recovery_command(sys.argv[2])\n"
                    "sys.stdout.buffer.write((cmd or '').encode('utf-8'))\n"
                )
                completed = subprocess.run(
                    [sys.executable, "-c", static_child, app_dir, str(root)],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                self.assertEqual(0, completed.returncode, completed.stderr.decode("utf-8", "replace"))
                _assert_path_free_fallback(
                    self,
                    completed.stdout.decode("utf-8"),
                    root,
                    journal.name,
                    extra_secrets=("PrivateModelsDir",),
                )
                journal.unlink()

                journal.write_bytes(json.dumps({"adapter": "voice_fifo"}).encode("utf-8"))
                toctou_child = (
                    "import os, sys\n"
                    "from pathlib import Path\n"
                    "sys.path.insert(0, sys.argv[1])\n"
                    "import adapter_publication as ap\n"
                    "target = Path(sys.argv[3])\n"
                    "real_lstat, real_open = ap.os.lstat, ap.os.open\n"
                    "opened_fds = []\n"
                    "def swap_to_fifo(path, *args, **kwargs):\n"
                    "    info = real_lstat(path, *args, **kwargs)\n"
                    "    if Path(path) == target:\n"
                    "        target.unlink()\n"
                    "        os.mkfifo(target)\n"
                    "    return info\n"
                    "def track_open(*args, **kwargs):\n"
                    "    fd = real_open(*args, **kwargs)\n"
                    "    opened_fds.append(fd)\n"
                    "    return fd\n"
                    "ap.os.lstat = swap_to_fifo\n"
                    "ap.os.open = track_open\n"
                    "cmd = ap.get_adapter_checkpoint_generation_recovery_command(sys.argv[2])\n"
                    "assert len(opened_fds) == 1, opened_fds\n"
                    "try:\n"
                    "    os.fstat(opened_fds[0])\n"
                    "except OSError:\n"
                    "    pass\n"
                    "else:\n"
                    "    raise AssertionError('descriptor leaked after FIFO refusal')\n"
                    "sys.stdout.buffer.write((cmd or '').encode('utf-8'))\n"
                )
                completed = subprocess.run(
                    [sys.executable, "-c", toctou_child, app_dir, str(root), str(journal)],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                self.assertEqual(0, completed.returncode, completed.stderr.decode("utf-8", "replace"))
                _assert_path_free_fallback(
                    self,
                    completed.stdout.decode("utf-8"),
                    root,
                    journal.name,
                    extra_secrets=("PrivateModelsDir",),
                )
                journal.unlink()

            # Platform-independent non-regular fstat refusal + fd cleanup check
            # (keeps real st_dev/st_ino so only stat.S_ISREG rejects it).
            journal.write_bytes(json.dumps({"adapter": "voice_fifo"}).encode("utf-8"))
            real_info = os.lstat(journal)
            real_open = publication.os.open
            opened_fds = []

            def track_open_sim(*args, **kwargs):
                fd = real_open(*args, **kwargs)
                opened_fds.append(fd)
                return fd

            fake_fifo_stat = SimpleNamespace(
                st_mode=stat.S_IFIFO | 0o600,
                st_dev=real_info.st_dev,
                st_ino=real_info.st_ino,
                st_size=real_info.st_size,
            )
            with patch.object(publication.os, "open", side_effect=track_open_sim), \
                    patch.object(publication.os, "fstat", return_value=fake_fifo_stat), \
                    patch.object(publication.os, "read", side_effect=AssertionError("must not read non-regular fd")):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("PrivateModelsDir",))
            self.assertEqual(1, len(opened_fds))
            with self.assertRaises(OSError):
                os.fstat(opened_fds[0])

    def test_size_bound_accepts_exact_limit_and_refuses_oversized_or_growing_files(self):
        limit = publication.MAX_CHECKPOINT_GENERATION_JOURNAL_BYTES
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "OversizeSecretDir"
            root.mkdir()

            # Exact limit succeeds.
            exact = _make_padded_valid_journal_bytes("exact_voice", limit)
            journal = _write_journal(root, "exact_voice", payload_bytes=exact)
            command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            self.assertIn("--recover-output", command)
            self.assertEqual(["--recover-output", str(root.resolve() / "exact_voice")], shlex.split(command)[1:])
            real_read = publication.os.read
            short_calls = []

            def short_read(fd, count):
                short_calls.append(count)
                return real_read(fd, min(1024, count))

            with patch.object(publication.os, "read", side_effect=short_read):
                short_command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            self.assertEqual(command, short_command)
            self.assertGreater(len(short_calls), 1)
            journal.unlink()

            # One byte past limit refuses statically before os.open.
            too_big = _make_padded_valid_journal_bytes("big_voice", limit + 1)
            journal = _write_journal(root, "big_voice", payload_bytes=too_big)
            with patch.object(publication.os, "open", side_effect=AssertionError("must not open oversized journal")):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("OversizeSecretDir",))

            # If lstat sees a small size but fstat sees > limit (grew between lstat and open),
            # refuse before calling os.read and close the descriptor.
            real_lstat = publication.os.lstat
            real_fstat = publication.os.fstat
            real_read = publication.os.read
            real_open = publication.os.open
            fstat_fds = []

            def track_open_fstat(*args, **kwargs):
                fd = real_open(*args, **kwargs)
                fstat_fds.append(fd)
                return fd

            def spoof_small(info):
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=0,
                )

            with patch.object(publication.os, "lstat", side_effect=lambda p: spoof_small(real_lstat(p))), \
                    patch.object(publication.os, "open", side_effect=track_open_fstat), \
                    patch.object(publication.os, "read", side_effect=AssertionError("must not read oversized fstat")):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("OversizeSecretDir",))
            self.assertEqual(1, len(fstat_fds))
            with self.assertRaises(OSError):
                os.fstat(fstat_fds[0])

            # Even if lstat and fstat both under-report st_size (e.g. concurrent growth),
            # the bounded read loop caps memory at limit + 1 bytes and closes the fd.
            opened_fds = []
            bytes_read = [0]

            def track_open(*args, **kwargs):
                fd = real_open(*args, **kwargs)
                opened_fds.append(fd)
                return fd

            def track_read(fd, count):
                chunk = real_read(fd, count)
                bytes_read[0] += len(chunk)
                return chunk

            with patch.object(publication.os, "lstat", side_effect=lambda p: spoof_small(real_lstat(p))), \
                    patch.object(publication.os, "fstat", side_effect=lambda fd: spoof_small(real_fstat(fd))), \
                    patch.object(publication.os, "open", side_effect=track_open), \
                    patch.object(publication.os, "read", side_effect=track_read):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("OversizeSecretDir",))
            self.assertEqual(limit + 1, bytes_read[0])
            self.assertEqual(1, len(opened_fds))
            with self.assertRaises(OSError):
                os.fstat(opened_fds[0])

    def test_corrupt_utf8_corrupt_json_deep_nesting_and_invalid_identity_fall_back_safely(self):
        bad_payloads = (
            ("invalid_utf8", b"\xff\xfe\xfd"),
            ("trailing_invalid_utf8", b'{"adapter": "voice_bad"} \xff'),
            ("invalid_utf8_in_unused_field", b'{"adapter": "voice_bad", "note": "\xff"}'),
            ("truncated_utf8", b'{"adapter": "caf\xc3"}'),
            ("utf8_bom", b'\xef\xbb\xbf{"adapter": "voice_bad"}'),
            ("empty", b""),
            ("broken_json", b"{broken"),
            ("json_list", b"[]"),
            ("json_null", b"null"),
            ("deep_nesting", (b"[" * 1500) + b"0" + (b"]" * 1500)),
            ("missing_adapter", b"{}"),
            ("non_string_adapter", b'{"adapter": 123}'),
            ("dotdot_adapter", b'{"adapter": ".."}'),
            ("slash_adapter", b'{"adapter": "a/b"}'),
            ("backslash_adapter", b'{"adapter": "a\\\\b"}'),
            ("nul_adapter_matching_hash", None),
            ("mismatched_hash", b'{"adapter": "other_voice"}'),
        )
        for label, payload in bad_payloads:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "PrivateBadPayloadDir"
                root.mkdir()
                if label == "nul_adapter_matching_hash":
                    journal = _write_journal(root, "a\x00b", payload_bytes=b'{"adapter": "a\\u0000b"}')
                else:
                    journal = _write_journal(root, "voice_bad", payload_bytes=payload)
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
                _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("PrivateBadPayloadDir",))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "PrivateBadNameDir"
            root.mkdir()
            meta_journal = root / (publication.CHECKPOINT_GENERATION_PREFIX + "$(id).json")
            meta_journal.write_bytes(b"{broken")
            command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, meta_journal.name, extra_secrets=("PrivateBadNameDir",))

    def test_descriptor_closes_when_read_raises_and_ignore_journal_still_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ReadErrorSecretDir"
            root.mkdir()
            first = _write_journal(root, "voice_one")
            real_open = publication.os.open
            opened_fds = []

            def track_open(*args, **kwargs):
                fd = real_open(*args, **kwargs)
                opened_fds.append(fd)
                return fd

            with patch.object(publication.os, "open", side_effect=track_open), \
                    patch.object(publication.os, "read", side_effect=OSError("simulated read error")):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, first.name, extra_secrets=("ReadErrorSecretDir",))
            self.assertEqual(1, len(opened_fds))
            with self.assertRaises(OSError):
                os.fstat(opened_fds[0])

            # Ignoring the only journal yields None.
            self.assertIsNone(
                publication.get_adapter_checkpoint_generation_recovery_command(root, ignore_journal=first)
            )


class CheckpointGenerationRecoveryPropertyTests(unittest.TestCase):
    @example("caf\u00e9_voice")
    @example("Zo\u00eb")
    @example("\u65e5\u672c\u8a9e_voice")
    @example("O'Brien_caf\u00e9")
    @given(name=_valid_adapter_name_strategy())
    def test_property_valid_utf8_adapter_names_recover_under_non_utf8_locale(self, name):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_journal(root, name)
            with patch.object(locale, "getpreferredencoding", return_value="cp1252"), \
                    patch.object(Path, "read_text", side_effect=AssertionError("must not call Path.read_text")):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            self.assertIsNotNone(command)
            argv = shlex.split(command)
            self.assertEqual("app/adapter_checkpoint_transaction.py", argv[0])
            self.assertEqual(["--recover-output", str(root.resolve() / name)], argv[1:])

    @example(b"")
    @example(b"\xff\xfe")
    @example(b'{"adapter": "caf\xc3"}')
    @example(b"{broken")
    @given(raw=st.binary(max_size=256))
    def test_property_arbitrary_bytes_never_crash_or_leak_local_paths(self, raw):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "PropSecretRoot"
            root.mkdir()
            journal = _write_journal(root, "prop_voice", payload_bytes=raw)
            command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            self.assertIsInstance(command, str)
            self.assertTrue(command)
            if command.startswith("inspect retained checkpoint generation journal "):
                _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("PropSecretRoot",))
            else:
                # Only reachable if random bytes happened to be valid UTF-8 JSON matching prop_voice.
                data = json.loads(raw.decode("utf-8"))
                self.assertIsInstance(data, dict)
                self.assertEqual("prop_voice", data.get("adapter"))

    @given(limit=st.integers(min_value=64, max_value=256), excess=st.integers(min_value=1, max_value=128))
    def test_property_oversized_journals_always_fall_back_without_path_leak(self, limit, excess):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "OversizePropSecret"
            root.mkdir()
            payload = _make_padded_valid_journal_bytes("bounded_voice", limit + excess)
            journal = _write_journal(root, "bounded_voice", payload_bytes=payload)
            with patch.object(publication, "MAX_CHECKPOINT_GENERATION_JOURNAL_BYTES", limit):
                command = publication.get_adapter_checkpoint_generation_recovery_command(root)
            _assert_path_free_fallback(self, command, root, journal.name, extra_secrets=("OversizePropSecret",))


if __name__ == "__main__":
    unittest.main()
