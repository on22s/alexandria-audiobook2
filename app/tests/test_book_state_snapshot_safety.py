"""Regression and property tests for book snapshot and placeholder safety (#4145)."""
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

import book_placeholder
import book_state_transaction as books
import collection_overview
from core import get_active_book_id
from elinalise_failed_previews import FailedPreviews
from utils import secure_filename
from tests.test_support import create_test_symlink_or_skip
import ghislaine_book_path_identity
import ghislaine_book_journal
import ghislaine_book_exchange
from tests.refactor_patch_helpers import patch_family


_SAFE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
    max_size=40,
)
_JSON_NON_STR_IDS = st.one_of(
    st.booleans(),
    st.integers(min_value=-10**6, max_value=10**6),
    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
    st.lists(st.integers(min_value=-10, max_value=10), max_size=3),
    st.dictionaries(st.text(alphabet="abc", min_size=1, max_size=4), st.integers(0, 5), max_size=2),
)
_MALFORMED_PLACEHOLDER_IDENTITIES = st.one_of(
    st.integers(min_value=-10**6, max_value=10**6),
    st.booleans(),
    _SAFE_TEXT,
    st.lists(st.booleans(), min_size=1, max_size=3),
    st.lists(st.integers(min_value=-10, max_value=-1), min_size=2, max_size=2),
    st.lists(st.integers(min_value=0, max_value=10), min_size=0, max_size=1),
    st.lists(st.integers(min_value=0, max_value=10), min_size=3, max_size=4),
    st.dictionaries(st.text(alphabet="ab", min_size=1, max_size=3), st.integers(0, 5), max_size=2),
)


class BookSnapshotSafetyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def _write_valid_book(self, root=None, *, state=None, script=b"[]", voices=None):
        target = self.root if root is None else root
        state_obj = (
            {"active_book_id": "demo-book", "book_generation": "gen-1"}
            if state is None
            else state
        )
        voices_obj = {"NARRATOR": {"type": "custom", "voice": "Serena"}} if voices is None else voices
        (target / "state.json").write_text(json.dumps(state_obj), encoding="utf-8")
        (target / "annotated_script.json").write_bytes(script)
        (target / "voice_config.json").write_text(json.dumps(voices_obj), encoding="utf-8")

    def test_snapshot_refuses_symlinks_for_state_script_and_voices(self):
        outside = self.root / "outside_secret.json"
        outside.write_text('{"active_book_id":"outside_secret"}', encoding="utf-8")
        missing_target = self.root / "does_not_exist.json"

        for target_kind, link_target in (("existing", outside), ("broken", missing_target)):
            for filename in ("state.json", "annotated_script.json", "voice_config.json"):
                for allow_missing in (False, True):
                    with self.subTest(
                        target_kind=target_kind, filename=filename, allow_missing=allow_missing
                    ):
                        book_dir = self.root / f"sym_{target_kind}_{filename}_{allow_missing}"
                        book_dir.mkdir()
                        self._write_valid_book(book_dir)
                        link_path = book_dir / filename
                        link_path.unlink()
                        create_test_symlink_or_skip(link_path, link_target)
                        with self.assertRaises(ValueError):
                            books.get_book_snapshot(book_dir, allow_missing_script=allow_missing)

    def test_snapshot_refuses_symlink_and_inode_swap_races_at_open(self):
        self._write_valid_book()
        real_open = books.os.open

        def eloop_on_state(path, *args, **kwargs):
            if Path(path).name == "state.json":
                raise OSError(errno.ELOOP, "Too many levels of symbolic links")
            return real_open(path, *args, **kwargs)

        with patch.object(books.os, "open", side_effect=eloop_on_state):
            with self.assertRaises(ValueError):
                books.get_book_snapshot(self.root)

        other = self.root / "swapped_state.json"
        other.write_text('{"active_book_id":"swapped"}', encoding="utf-8")
        real_fstat = books.os.fstat
        other_stat = other.lstat()

        def swapped_fstat(fd):
            st_info = real_fstat(fd)
            state_stat = (self.root / "state.json").lstat()
            if (st_info.st_dev, st_info.st_ino) == (state_stat.st_dev, state_stat.st_ino):
                return other_stat
            return st_info

        with patch.object(books.os, "fstat", side_effect=swapped_fstat):
            with self.assertRaises(ValueError):
                books.get_book_snapshot(self.root)

        # Open-time EMLINK/EISDIR/ENXIO become ValueError; optional ENOENT stays missing.
        for err_no in (
            errno.EISDIR,
            getattr(errno, "EMLINK", errno.ELOOP),
            getattr(errno, "ENXIO", errno.ELOOP),
        ):
            def fail_open_err(path, *args, err_no=err_no, **kwargs):
                if Path(path).name == "state.json":
                    raise OSError(err_no, os.strerror(err_no))
                return real_open(path, *args, **kwargs)
            with self.subTest(open_errno=err_no), \
                 patch.object(books.os, "open", side_effect=fail_open_err):
                with self.assertRaisesRegex(ValueError, "must be a regular file"):
                    books.get_book_snapshot(self.root)

        def enoent_on_state(path, *args, **kwargs):
            if Path(path).name == "state.json":
                raise OSError(errno.ENOENT, os.strerror(errno.ENOENT))
            return real_open(path, *args, **kwargs)
        with patch.object(books.os, "open", side_effect=enoent_on_state):
            snap = books.get_book_snapshot(self.root)
            self.assertEqual("active_book", snap["book_id"])

        # Descriptor is closed cleanly when os.fdopen fails.
        opened_fds, closed_fds = [], []
        real_close = books.os.close
        def track_open(path, *args, **kwargs):
            fd = real_open(path, *args, **kwargs)
            opened_fds.append(fd)
            return fd
        def track_close(fd):
            closed_fds.append(fd)
            return real_close(fd)
        with patch.object(books.os, "open", side_effect=track_open), \
             patch.object(books.os, "close", side_effect=track_close), \
             patch.object(books.os, "fdopen", side_effect=RuntimeError("fdopen boom")):
            with self.assertRaises(RuntimeError):
                books.get_book_snapshot(self.root)
        self.assertTrue(opened_fds)
        self.assertEqual(opened_fds, closed_fds)

        # Windows reparse-point attribute is refused even when S_ISREG is true.
        real_info = ghislaine_book_path_identity._get_book_path_info
        class _ReparseStat:
            def __init__(self, st):
                self.st_mode = st.st_mode
                self.st_ino = st.st_ino
                self.st_dev = st.st_dev
                self.st_nlink = st.st_nlink
                self.st_size = st.st_size
                self.st_mtime_ns = st.st_mtime_ns
                self.st_ctime_ns = st.st_ctime_ns
                self.st_file_attributes = 0x400
        def reparse_info(path, *, follow_symlinks=False):
            st = real_info(path, follow_symlinks=follow_symlinks)
            return _ReparseStat(st) if Path(path).name == "state.json" and st is not None else st
        with patch.object(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400, create=True), \
             patch_family((ghislaine_book_path_identity, ghislaine_book_journal, books), '_get_book_path_info', side_effect=reparse_info):
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                books.get_book_snapshot(self.root)

        # Same (dev, 0) inode with different size/mtime/ctime metadata is refused.
        state_path = self.root / "state.json"
        state_st = state_path.lstat()
        zero_ino_before = os.stat_result((state_st.st_mode, 0, state_st.st_dev) + tuple(state_st)[3:])
        zero_ino_after = os.stat_result(
            (state_st.st_mode, 0, state_st.st_dev)
            + tuple(state_st)[3:6]
            + (state_st.st_size,)
            + (state_st.st_atime, state_st.st_mtime + 1, state_st.st_ctime),
            {"st_mtime_ns": state_st.st_mtime_ns + 1_000_000_000, "st_ctime_ns": state_st.st_ctime_ns},
        )
        def zero_ino_info(path, *, follow_symlinks=False):
            return zero_ino_before if Path(path) == state_path else real_info(path, follow_symlinks=follow_symlinks)
        def zero_ino_fstat(fd):
            st = real_fstat(fd)
            return zero_ino_after if (st.st_dev, st.st_ino) == (state_st.st_dev, state_st.st_ino) else st
        with patch_family((ghislaine_book_path_identity, ghislaine_book_journal, books), '_get_book_path_info', side_effect=zero_ino_info), \
             patch.object(books.os, "fstat", side_effect=zero_ino_fstat):
            with self.assertRaisesRegex(ValueError, "changed while opening"):
                books.get_book_snapshot(self.root)

    def test_snapshot_refuses_fifo_without_hanging_and_refuses_directory(self):
        # Directory in place of any snapshot file is refused on every OS.
        for filename in ("state.json", "annotated_script.json", "voice_config.json"):
            with self.subTest(kind="directory", filename=filename):
                book_dir = self.root / f"dir_{filename}"
                book_dir.mkdir()
                self._write_valid_book(book_dir)
                (book_dir / filename).unlink()
                (book_dir / filename).mkdir()
                with self.assertRaises(ValueError):
                    books.get_book_snapshot(book_dir, allow_missing_script=True)

        # Simulated FIFO mode covers non-POSIX platforms too.
        self._write_valid_book()
        real_stat = (self.root / "state.json").lstat()
        fifo_stat = os.stat_result(
            (stat.S_IFIFO | 0o600,) + tuple(real_stat)[1:]
        )
        with patch_family((ghislaine_book_path_identity, ghislaine_book_journal, books), '_get_book_path_info', return_value=fifo_stat):
            with self.assertRaises(ValueError):
                books.get_book_snapshot(self.root)

        # Same dev/ino returning non-regular mode at fstat is refused by S_ISREG.
        real_fstat = books.os.fstat
        def fifo_fstat(fd):
            st_info = real_fstat(fd)
            if (st_info.st_dev, st_info.st_ino) == (real_stat.st_dev, real_stat.st_ino):
                return fifo_stat
            return st_info
        with patch.object(books.os, "fstat", side_effect=fifo_fstat):
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                books.get_book_snapshot(self.root)

        # Real POSIX FIFO must fail immediately without blocking, both at lstat
        # and if swapped in between lstat and os.open (O_NONBLOCK + fstat S_ISREG).
        if hasattr(os, "mkfifo"):
            for filename in ("state.json", "annotated_script.json", "voice_config.json"):
                with self.subTest(kind="real_fifo", filename=filename):
                    book_dir = self.root / f"fifo_{filename}"
                    book_dir.mkdir()
                    self._write_valid_book(book_dir)
                    fifo_path = book_dir / filename
                    fifo_path.unlink()
                    os.mkfifo(fifo_path)
                    outcome = {}

                    def run_call(target_dir=book_dir, slot=outcome):
                        try:
                            books.get_book_snapshot(target_dir, allow_missing_script=True)
                        except (OSError, ValueError) as exc:
                            slot["exc"] = exc

                    worker = threading.Thread(target=run_call, daemon=True)
                    worker.start()
                    worker.join(timeout=3.0)
                    self.assertFalse(worker.is_alive(), f"get_book_snapshot hung on FIFO {filename}")
                    self.assertIsInstance(outcome.get("exc"), ValueError)

            # Race simulation: lstat sees a regular file, then path is replaced
            # with a FIFO before os.open. O_NONBLOCK must prevent hang and fstat
            # S_ISREG must refuse it.
            race_dir = self.root / "fifo_race"
            race_dir.mkdir()
            self._write_valid_book(race_dir)
            state_path = race_dir / "state.json"
            real_open = books.os.open
            seen_flags = []

            def swap_to_fifo_then_open(path, flags, *args, **kwargs):
                if Path(path) == state_path:
                    seen_flags.append(flags)
                    state_path.unlink()
                    os.mkfifo(state_path)
                return real_open(path, flags, *args, **kwargs)

            outcome = {}

            def run_race():
                with patch.object(books.os, "open", side_effect=swap_to_fifo_then_open):
                    try:
                        books.get_book_snapshot(race_dir)
                    except (OSError, ValueError) as exc:
                        outcome["exc"] = exc

            worker = threading.Thread(target=run_race, daemon=True)
            worker.start()
            worker.join(timeout=3.0)
            self.assertFalse(worker.is_alive(), "get_book_snapshot hung on raced FIFO")
            self.assertIsInstance(outcome.get("exc"), ValueError)
            self.assertTrue(seen_flags)
            if hasattr(os, "O_NONBLOCK"):
                self.assertTrue(seen_flags[0] & os.O_NONBLOCK)
            if hasattr(os, "O_NOFOLLOW"):
                self.assertTrue(seen_flags[0] & os.O_NOFOLLOW)

    def test_snapshot_enforces_byte_caps_and_refuses_growth_while_reading(self):
        # Exact cap is allowed; one byte over the cap is refused.
        self._write_valid_book(
            state={"active_book_id": "ok"},
            script=b"[]",
            voices={},
        )
        state_bytes = (self.root / "state.json").read_bytes()
        script_bytes = (self.root / "annotated_script.json").read_bytes()
        voice_bytes = (self.root / "voice_config.json").read_bytes()

        with patch.object(books, "MAX_BOOK_SNAPSHOT_STATE_BYTES", len(state_bytes)), \
             patch.object(books, "MAX_BOOK_SNAPSHOT_SCRIPT_BYTES", len(script_bytes)), \
             patch.object(books, "MAX_BOOK_SNAPSHOT_VOICE_BYTES", len(voice_bytes)):
            snap = books.get_book_snapshot(self.root)
            self.assertEqual("ok", snap["book_id"])

        for attr, size in (
            ("MAX_BOOK_SNAPSHOT_STATE_BYTES", len(state_bytes) - 1),
            ("MAX_BOOK_SNAPSHOT_SCRIPT_BYTES", len(script_bytes) - 1),
            ("MAX_BOOK_SNAPSHOT_VOICE_BYTES", len(voice_bytes) - 1),
        ):
            with self.subTest(cap=attr), patch.object(books, attr, size):
                with self.assertRaises(ValueError):
                    books.get_book_snapshot(self.root)

        # Real oversized state.json (> 4 MiB default cap) is refused.
        over_dir = self.root / "oversized_real"
        over_dir.mkdir()
        self._write_valid_book(over_dir)
        padding = "a" * (books.MAX_BOOK_SNAPSHOT_STATE_BYTES + 16)
        (over_dir / "state.json").write_text(
            '{"active_book_id":"' + padding + '"}', encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            books.get_book_snapshot(over_dir)

        # Growth during read: lstat and fstat report small size, stream yields > limit
        # of raw script bytes (not JSON-parsed here, so only the byte cap can reject it).
        grow_dir = self.root / "grow_read"
        grow_dir.mkdir()
        self._write_valid_book(grow_dir, state={"active_book_id": "ok"}, script=b"[]")
        real_fdopen = books.os.fdopen
        script_stat = (grow_dir / "annotated_script.json").lstat()

        class _GrowingStream:
            def __init__(self, inner, payload):
                self._inner = inner
                self._buf = io.BytesIO(payload)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._inner.close()

            def fileno(self):
                return self._inner.fileno()

            def read(self, n=-1):
                return self._buf.read(n)

        def fake_fdopen(fd, mode="rb"):
            inner = real_fdopen(fd, mode)
            opened = books.os.fstat(inner.fileno())
            if (opened.st_dev, opened.st_ino) == (script_stat.st_dev, script_stat.st_ino):
                return _GrowingStream(inner, b"[]  ")
            return inner

        with patch.object(books, "MAX_BOOK_SNAPSHOT_SCRIPT_BYTES", 2), \
             patch.object(books.os, "fdopen", side_effect=fake_fdopen):
            with self.assertRaisesRegex(ValueError, "exceeds its size limit"):
                books.get_book_snapshot(grow_dir)

        # Pre-open size check rejects before calling os.open.
        with patch.object(books, "MAX_BOOK_SNAPSHOT_STATE_BYTES", len(state_bytes) - 1), \
             patch.object(books.os, "open", side_effect=AssertionError("os.open should not run")):
            with self.assertRaisesRegex(ValueError, "exceeds its size limit"):
                books.get_book_snapshot(self.root)

        # Post-open fstat size jump past limit is rejected even when stream reads short.
        real_fstat = books.os.fstat
        big_stat = os.stat_result(tuple(script_stat)[:6] + (3,) + tuple(script_stat)[7:])
        def big_fstat(fd):
            st_info = real_fstat(fd)
            if (st_info.st_dev, st_info.st_ino) == (script_stat.st_dev, script_stat.st_ino):
                return big_stat
            return st_info
        with patch.object(books, "MAX_BOOK_SNAPSHOT_SCRIPT_BYTES", 2), \
             patch.object(books.os, "fstat", side_effect=big_fstat):
            with self.assertRaisesRegex(ValueError, "exceeds its size limit"):
                books.get_book_snapshot(grow_dir)

        # Mid-read growth within limit or shrink is refused as changed while reading.
        for label, payload in (("grow_within", b"[1,2]"), ("shrink", b"[")):
            def torn_fdopen(fd, mode="rb", payload=payload):
                inner = real_fdopen(fd, mode)
                opened = books.os.fstat(inner.fileno())
                if (opened.st_dev, opened.st_ino) == (script_stat.st_dev, script_stat.st_ino):
                    return _GrowingStream(inner, payload)
                return inner
            with self.subTest(torn=label), \
                 patch.object(books, "MAX_BOOK_SNAPSHOT_SCRIPT_BYTES", 10), \
                 patch.object(books.os, "fdopen", side_effect=torn_fdopen):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    books.get_book_snapshot(grow_dir)

        # Same-size mid-read metadata change is refused by the post-read fstat check.
        script_fstat_calls = [0]
        mutated_after = os.stat_result(
            tuple(script_stat)[:8] + (script_stat.st_mtime + 1, script_stat.st_ctime),
            {"st_mtime_ns": script_stat.st_mtime_ns + 1_000_000_000, "st_ctime_ns": script_stat.st_ctime_ns},
        )
        def post_read_mutated_fstat(fd):
            st_info = real_fstat(fd)
            if (st_info.st_dev, st_info.st_ino) == (script_stat.st_dev, script_stat.st_ino):
                script_fstat_calls[0] += 1
                if script_fstat_calls[0] == 2:
                    return mutated_after
            return st_info
        with patch.object(books.os, "fstat", side_effect=post_read_mutated_fstat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                books.get_book_snapshot(grow_dir)

    def test_snapshot_and_operation_identity_reject_boolean_and_non_string_active_book_id(self):
        bad_states = (
            '{"active_book_id": true}',
            '{"active_book_id": false}',
            '{"active_book_id": 123}',
            '{"active_book_id": ["book"]}',
            '{"active_book_id": {"id": "book"}}',
            '{"active_book_id": "ok", "book_generation": true}',
            '{"active_book_id": "ok", "book_generation": false}',
        )
        for raw_state in bad_states:
            with self.subTest(state=raw_state):
                book_dir = self.root / f"bad_id_{abs(hash(raw_state))}"
                book_dir.mkdir(exist_ok=True)
                self._write_valid_book(book_dir)
                (book_dir / "state.json").write_text(raw_state, encoding="utf-8")
                with self.assertRaises(ValueError):
                    books.get_book_snapshot(book_dir)
                with self.assertRaises(ValueError):
                    books.get_book_operation_identity(book_dir)
                with self.assertRaises(ValueError):
                    books.get_book_operation_identity(book_dir, state=json.loads(raw_state))

        # Non-finite in-memory book_generation and duplicate JSON keys are refused.
        for bad_gen in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(mem_gen=bad_gen), self.assertRaises(ValueError):
                books.get_book_operation_identity(
                    self.root, state={"active_book_id": "ok", "book_generation": bad_gen}
                )
        dup_dir = self.root / "dup_keys"
        dup_dir.mkdir()
        self._write_valid_book(dup_dir)
        (dup_dir / "state.json").write_text(
            '{"active_book_id": true, "active_book_id": "ok"}', encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "duplicate keys"):
            books.get_book_snapshot(dup_dir)
        with self.assertRaisesRegex(ValueError, "duplicate keys"):
            books.get_book_operation_identity(dup_dir)
        (dup_dir / "state.json").write_text('{"active_book_id": "ok"}', encoding="utf-8")
        (dup_dir / "voice_config.json").write_text(
            '{"A": {"voice": "x"}, "A": {"voice": "y"}}', encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "duplicate keys"):
            books.get_book_snapshot(dup_dir)

    def test_snapshot_and_operation_identity_reject_non_finite_json_tokens(self):
        tokens = ("NaN", "Infinity", "-Infinity", "1e309", "-1e309")
        for token in tokens:
            for field_name in ("active_book_id", "book_generation", "extra"):
                with self.subTest(file="state.json", field=field_name, token=token):
                    book_dir = self.root / f"nf_state_{field_name}_{token.replace('-', 'm')}"
                    book_dir.mkdir(exist_ok=True)
                    self._write_valid_book(book_dir)
                    payload = (
                        f'{{"active_book_id": "ok", "{field_name}": {token}}}'
                        if field_name != "active_book_id"
                        else f'{{"active_book_id": {token}}}'
                    )
                    (book_dir / "state.json").write_text(payload, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        books.get_book_snapshot(book_dir)
                    with self.assertRaises(ValueError):
                        books.get_book_operation_identity(book_dir)
            with self.subTest(file="voice_config.json", token=token):
                book_dir = self.root / f"nf_voice_{token.replace('-', 'm')}"
                book_dir.mkdir(exist_ok=True)
                self._write_valid_book(book_dir)
                (book_dir / "voice_config.json").write_text(
                    f'{{"NARRATOR": {{"seed": {token}}}}}', encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    books.get_book_snapshot(book_dir)

    def test_deep_nested_json_raises_value_error_not_recursion_error(self):
        deep_array = ("[" * 2000) + ("]" * 2000)
        deep_object = '{"active_book_id":"ok","extra":' + deep_array + "}"
        for label, payload in (("deep_array", deep_array), ("deep_object", deep_object)):
            with self.subTest(file="state.json", label=label):
                book_dir = self.root / f"deep_state_{label}"
                book_dir.mkdir()
                self._write_valid_book(book_dir)
                (book_dir / "state.json").write_text(payload, encoding="utf-8")
                with self.assertRaises(ValueError):
                    books.get_book_operation_identity(book_dir)
                with self.assertRaises(ValueError):
                    books.get_book_snapshot(book_dir)

        voice_dir = self.root / "deep_voice"
        voice_dir.mkdir()
        self._write_valid_book(voice_dir)
        (voice_dir / "voice_config.json").write_text(
            '{"NARRATOR":' + deep_array + "}", encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            books.get_book_snapshot(voice_dir)

        # Depth 101 must fail even on Python 3.10 where json.loads does not recurse out.
        depth_101 = ("[" * 100) + ("]" * 100)
        d101 = self.root / "depth_101"
        d101.mkdir()
        self._write_valid_book(d101)
        (d101 / "state.json").write_text('{"active_book_id":"ok","x":' + depth_101 + "}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "too deeply nested"):
            books.get_book_snapshot(d101)
        with self.assertRaisesRegex(ValueError, "too deeply nested"):
            books.get_book_operation_identity(d101)
        (d101 / "state.json").write_text('{"active_book_id":"ok"}', encoding="utf-8")
        (d101 / "voice_config.json").write_text('{"NARRATOR":' + depth_101 + "}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "too deeply nested"):
            books.get_book_snapshot(d101)

    def test_read_book_placeholder_and_inspect_recovery_reject_malformed_identity(self):
        nonce = "0" * 32
        target = self.root / "state.json"
        target.write_bytes(book_placeholder.get_book_placeholder_bytes(nonce))
        os.chmod(target, 0o600)
        info = target.lstat()

        # Valid placeholder still proves itself cleanly.
        valid_evidence = {
            "kind": "file",
            "nonce": nonce,
            "identity": [info.st_dev, info.st_ino],
            "generation": None,
        }
        self.assertIsNotNone(ghislaine_book_exchange._read_book_placeholder(valid_evidence, path=target))
        self.assertIsNotNone(
            ghislaine_book_exchange._read_book_placeholder({**valid_evidence, "identity": (info.st_dev, info.st_ino)}, path=target)
        )
        # Boolean inside identity must not match numeric st_dev=1 or st_ino=1.
        one_stat = os.stat_result((info.st_mode, 1, 1) + tuple(info)[3:])
        real_fstat = books.os.fstat
        def one_fstat(fd):
            st = real_fstat(fd)
            return one_stat if (st.st_dev, st.st_ino) == (info.st_dev, info.st_ino) else st
        with patch.object(ghislaine_book_exchange, '_stat_book_placeholder', return_value=one_stat), \
             patch.object(books.os, "fstat", side_effect=one_fstat):
            self.assertIsNotNone(
                ghislaine_book_exchange._read_book_placeholder({**valid_evidence, "identity": [1, 1]}, path=target)
            )
            self.assertIsNone(
                ghislaine_book_exchange._read_book_placeholder({**valid_evidence, "identity": [True, 1]}, path=target)
            )

        # Malformed identity and generation shapes return None cleanly (never TypeError).
        for bad_evidence in (
            {"kind": "file", "nonce": nonce, "identity": 123},
            {"kind": "file", "nonce": nonce, "identity": "ab"},
            {"kind": "file", "nonce": nonce, "identity": [True, info.st_ino]},
            {"kind": "file", "nonce": nonce, "identity": [info.st_dev, False]},
            {"kind": "file", "nonce": nonce, "identity": [-1, info.st_ino]},
            {"kind": "file", "nonce": nonce, "identity": [info.st_dev]},
            {"kind": "file", "nonce": nonce, "identity": [info.st_dev, info.st_ino], "generation": True},
            {"kind": "file", "nonce": nonce, "identity": [info.st_dev, info.st_ino], "generation": "bad"},
        ):
            with self.subTest(evidence=bad_evidence):
                self.assertIsNone(ghislaine_book_exchange._read_book_placeholder(bad_evidence, path=target))

        # Boolean generation=True must not match integer file generation 1.
        bool_gen_evidence = {
            "kind": "file",
            "nonce": nonce,
            "identity": [info.st_dev, info.st_ino],
            "generation": True,
        }
        with patch_family((ghislaine_book_path_identity, ghislaine_book_exchange, books), 'get_book_file_generation', return_value=1):
            self.assertIsNone(ghislaine_book_exchange._read_book_placeholder(bool_gen_evidence, path=target))
            valid_gen = {**bool_gen_evidence, "generation": 1}
            self.assertIsNotNone(ghislaine_book_exchange._read_book_placeholder(valid_gen, path=target))

        # inspect_book_recovery_state handles a malformed placeholder identity without crashing.
        journal = self.root / books.JOURNAL
        journal.write_text(
            json.dumps(
                {
                    "version": 4,
                    "phase": "publishing",
                    "entries": [
                        {
                            "path": "state.json",
                            "existed": True,
                            "placeholder": {
                                "kind": "file",
                                "nonce": nonce,
                                "identity": 123,
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        report = books.inspect_book_recovery_state(self.root)
        self.assertEqual(1, len(report["entries"]))
        self.assertFalse(report["entries"][0]["current"]["placeholder"])

    def test_valid_snapshot_and_operation_identity_parity(self):
        script_raw = b'[{"speaker":"NARRATOR","text":"Synthetic sample line."}]'
        state_obj = {
            "active_book_id": "synthetic-book",
            "input_file_path": "books/synthetic.txt",
            "book_generation": "gen-42",
        }
        voices_obj = {"NARRATOR": {"type": "custom", "voice": "Serena"}}
        self._write_valid_book(state=state_obj, script=script_raw, voices=voices_obj)

        snap = books.get_book_snapshot(self.root)
        self.assertEqual("synthetic-book", snap["book_id"])
        self.assertEqual(state_obj, snap["identity"])
        self.assertEqual(script_raw, snap["script_bytes"])
        self.assertEqual(hashlib.sha256(script_raw).hexdigest(), snap["script_sha256"])
        self.assertEqual(voices_obj, snap["voices"])

        expected_snap_token = hashlib.sha256(
            json.dumps(
                {"identity": state_obj, "script_sha256": snap["script_sha256"]},
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(expected_snap_token, books.get_book_snapshot_token(snap))

        op_ident = books.get_book_operation_identity(self.root)
        self.assertEqual([str(self.root.resolve()), "synthetic-book", "gen-42"], op_ident)
        expected_op_token = hashlib.sha256(
            json.dumps(
                op_ident,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(expected_op_token, books.get_book_operation_token(self.root))

        # Integer book_generation and empty active_book_id fallback stay supported.
        fallback_dir = self.root / "fallback"
        fallback_dir.mkdir()
        self._write_valid_book(
            fallback_dir,
            state={"active_book_id": "", "input_file_path": "chapter_one.txt", "book_generation": 2},
        )
        fb_snap = books.get_book_snapshot(fallback_dir, include_voices=False, include_script=False)
        self.assertEqual("chapter_one", fb_snap["book_id"])
        self.assertIsNone(fb_snap["script_bytes"])
        self.assertEqual({}, fb_snap["voices"])
        self.assertEqual(
            [str(fallback_dir.resolve()), "", 2],
            books.get_book_operation_identity(fallback_dir),
        )

    def test_punctuated_active_book_id_and_fallback_match_secure_filename_normalization(self):
        # Issue #4561: get_book_snapshot must normalize active_book_id and the
        # input_file_path stem with secure_filename so FailedPreviews and
        # collection_overview resolve the exact same book_id key.
        cases = (
            ("Book: 1/2?", "/tmp/ignored.txt", secure_filename("Book: 1/2?")),
            ("", "/tmp/My: Story!.txt", secure_filename("My: Story!")),
            ("...", "/tmp/My: Story!.txt", secure_filename("My: Story!")),
            ("   ", "/tmp/   .txt", "active_book"),
        )
        for index, (active_id, input_path, expected_id) in enumerate(cases):
            with self.subTest(active_id=active_id, input_path=input_path):
                book_dir = self.root / f"punctuated_{index}"
                book_dir.mkdir()
                state = {"active_book_id": active_id, "input_file_path": input_path}
                self._write_valid_book(book_dir, state=state)
                snap = books.get_book_snapshot(book_dir, include_voices=False)
                self.assertEqual(expected_id, snap["book_id"])
                self.assertEqual(get_active_book_id(state=state) or "active_book", snap["book_id"])
                # Raw identity metadata remains intact for snapshot token parity.
                self.assertEqual(active_id, snap["identity"]["active_book_id"])
                self.assertEqual(input_path, snap["identity"]["input_file_path"])

        # Cross-check with collection_overview and FailedPreviews for a punctuated ID.
        raw_id = "Series: Vol. 1/2?"
        meta_raw = json.dumps({"book_id": raw_id}).encode("utf-8")
        overview_id, meta_status = collection_overview._saved_book_identity_from_snapshot(
            {"saved.meta.json": {"exists": True, "sha": "abc", "raw": meta_raw}},
            "saved",
        )
        self.assertEqual("present", meta_status)
        active_dir = self.root / "overview_parity"
        active_dir.mkdir()
        self._write_valid_book(active_dir, state={"active_book_id": raw_id})
        snap = books.get_book_snapshot(active_dir, include_voices=False)
        self.assertEqual(overview_id, snap["book_id"])
        self.assertEqual(
            FailedPreviews(str(active_dir), overview_id).path,
            FailedPreviews(str(active_dir), snap["book_id"]).path,
        )

        # Punctuation-only active_book_id falls through to input_file_path validation.
        bad_fallback_dir = self.root / "bad_fallback"
        bad_fallback_dir.mkdir()
        self._write_valid_book(
            bad_fallback_dir,
            state={"active_book_id": "...", "input_file_path": 123},
        )
        with self.assertRaises(ValueError):
            books.get_book_snapshot(bad_fallback_dir, include_voices=False)


class SnapshotSafetyPropertyTests(unittest.TestCase):
    @given(
        active_book_id=st.one_of(st.none(), _SAFE_TEXT),
        book_generation=st.one_of(
            st.none(), _SAFE_TEXT, st.integers(min_value=-10**6, max_value=10**6)
        ),
        input_file_path=st.one_of(st.none(), _SAFE_TEXT),
        voices=st.dictionaries(
            _SAFE_TEXT,
            st.dictionaries(
                _SAFE_TEXT,
                st.one_of(
                    st.none(),
                    st.booleans(),
                    st.integers(min_value=-10**6, max_value=10**6),
                    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
                    _SAFE_TEXT,
                ),
                max_size=3,
            ),
            max_size=3,
        ),
    )
    @example(active_book_id="book", book_generation="gen-1", input_file_path="a.txt", voices={})
    @example(active_book_id="", book_generation=1, input_file_path="story.txt", voices={})
    def test_valid_snapshot_inputs_round_trip_and_produce_tokens(
        self, active_book_id, book_generation, input_file_path, voices
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = {
                "active_book_id": active_book_id,
                "book_generation": book_generation,
                "input_file_path": input_file_path,
            }
            (root / "state.json").write_text(
                json.dumps(state, allow_nan=False), encoding="utf-8"
            )
            (root / "annotated_script.json").write_bytes(b"[]")
            (root / "voice_config.json").write_text(
                json.dumps(voices, allow_nan=False), encoding="utf-8"
            )
            snap = books.get_book_snapshot(root)
            self.assertIsInstance(snap["book_id"], str)
            self.assertEqual(active_book_id, snap["identity"]["active_book_id"])
            self.assertEqual(book_generation, snap["identity"]["book_generation"])
            self.assertEqual(64, len(books.get_book_snapshot_token(snap)))
            op_identity = books.get_book_operation_identity(root)
            self.assertEqual([str(root.resolve()), active_book_id, book_generation], op_identity)
            self.assertEqual(64, len(books.get_book_operation_token(root)))

    @given(bad_id=_JSON_NON_STR_IDS)
    @example(bad_id=True)
    @example(bad_id=False)
    @example(bad_id=0)
    @example(bad_id=1)
    @example(bad_id=[])
    @example(bad_id={})
    def test_non_string_active_book_id_is_always_refused(self, bad_id):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "state.json").write_text(
                json.dumps({"active_book_id": bad_id}), encoding="utf-8"
            )
            (root / "annotated_script.json").write_bytes(b"[]")
            with self.assertRaises(ValueError):
                books.get_book_snapshot(root)
            with self.assertRaises(ValueError):
                books.get_book_operation_identity(root)

    @given(bad_identity=_MALFORMED_PLACEHOLDER_IDENTITIES)
    @example(bad_identity=123)
    @example(bad_identity=True)
    @example(bad_identity=[True, 1])
    @example(bad_identity="ab")
    @example(bad_identity={"a": 1})
    def test_malformed_placeholder_identity_never_raises_type_error(self, bad_identity):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.json"
            nonce = "0" * 32
            target.write_bytes(book_placeholder.get_book_placeholder_bytes(nonce))
            os.chmod(target, 0o600)
            evidence = {"kind": "file", "nonce": nonce, "identity": bad_identity}
            self.assertIsNone(ghislaine_book_exchange._read_book_placeholder(evidence, path=target))

    @given(
        active_book_id=st.one_of(st.none(), _SAFE_TEXT),
        input_file_path=st.one_of(st.none(), _SAFE_TEXT),
    )
    @example(active_book_id="Book: 1/2?", input_file_path="/tmp/other.txt")
    @example(active_book_id="", input_file_path="/tmp/My: Book!.txt")
    @example(active_book_id="...", input_file_path="/tmp/My: Book!.txt")
    @example(active_book_id="...", input_file_path="...")
    def test_snapshot_book_id_always_matches_active_book_id_normalization(
        self, active_book_id, input_file_path
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = {"active_book_id": active_book_id, "input_file_path": input_file_path}
            (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
            (root / "annotated_script.json").write_bytes(b"[]")
            snap = books.get_book_snapshot(root, include_voices=False)
            self.assertEqual(get_active_book_id(state=state) or "active_book", snap["book_id"])


if __name__ == "__main__":
    unittest.main()
