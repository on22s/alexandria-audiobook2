"""Regression tests for #4114 (_atomic_write_bytes) and #4115 (deep JSON & BOM aliases)."""

import concurrent.futures
import copy
import errno
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import core
import cliff_review_checkpoint
import review_script
import cliff_review_source_order
import cliff_speaker_dedupe
import voice_config_store
from tests.refactor_patch_helpers import patch_family
import tests.hypothesis_profile  # noqa: F401 - activates shared CI profile

DEEP_ARR = "[" * 1500 + "0" + "]" * 1500
DEEP_OBJ = '{"a":' * 1500 + "0" + "}" * 1500
DEEP_ENTRY_ARR = '[{"speaker":"NARRATOR","text":"hi","instruct":"","extra":' + DEEP_OBJ + "}]"
BOM = b"\xef\xbb\xbf"


def _nested_dict(depth):
    node = 0
    for _ in range(depth):
        node = {"a": node}
    return node


def _target_name_for_platform(directory, requested_length):
    """Return a valid filename length up to requested_length on POSIX or Windows."""
    if os.name == "nt":
        budget = max(40, min(requested_length, 250 - len(str(directory)) - 1))
    else:
        budget = requested_length
    stem_len = max(1, budget - len(".json"))
    return ("r" * stem_len) + ".json"


class AtomicWriteBytesDurabilityTests(unittest.TestCase):
    def test_long_filenames_251_and_255_bytes_succeed_with_short_temp_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_replace = os.replace
            seen_temp_names = []

            def spy_replace(src, dst):
                # Another folder can be another filesystem, where a rename fails.
                self.assertEqual(str(root), os.path.dirname(os.fspath(src)))
                seen_temp_names.append(os.path.basename(os.fspath(src)))
                return real_replace(src, dst)

            with patch.object(review_script.os, "replace", side_effect=spy_replace):
                for requested in (251, 255):
                    name = _target_name_for_platform(root, requested)
                    target = root / name
                    payload = f'{{"len": {len(name)}}}'.encode("utf-8")
                    cliff_review_source_order._atomic_write_bytes(str(target), payload)
                    self.assertEqual(payload, target.read_bytes())

            self.assertEqual(2, len(seen_temp_names))
            for temp_name in seen_temp_names:
                self.assertLessEqual(len(temp_name.encode("utf-8")), 32)
                self.assertNotIn("rrrrrr", temp_name)
            leftovers = [p.name for p in root.iterdir() if p.name.startswith(".") or ".tmp" in p.name]
            self.assertEqual([], leftovers)

    def test_concurrent_same_process_writers_do_not_collide(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "shared.json"
            payloads = [f'{{"worker": {idx}, "pad": "{idx:04d}"}}'.encode("utf-8") for idx in range(24)]

            def write_one(data):
                cliff_review_source_order._atomic_write_bytes(str(target), data)

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(write_one, data) for data in payloads]
                for future in futures:
                    future.result()

            self.assertIn(target.read_bytes(), payloads)
            self.assertEqual(["shared.json"], sorted(p.name for p in root.iterdir()))

    def test_temp_file_cleaned_up_on_replace_error_without_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "fail.json"
            target.write_bytes(b"original")
            with patch.object(review_script.os, "replace", side_effect=OSError(errno.ENOSPC, "disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    cliff_review_source_order._atomic_write_bytes(str(target), b"new")
            self.assertEqual(b"original", target.read_bytes())
            self.assertEqual(["fail.json"], [p.name for p in root.iterdir()])

    def test_temp_file_cleaned_up_on_fsync_error_without_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "fsync_fail.json"
            with patch.object(review_script.os, "fsync", side_effect=OSError(errno.EIO, "fsync failed")):
                with self.assertRaisesRegex(OSError, "fsync failed"):
                    cliff_review_source_order._atomic_write_bytes(str(target), b"new")
            self.assertFalse(target.exists())
            self.assertEqual([], list(root.iterdir()))

    def test_temp_file_cleaned_up_on_write_error_without_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "write_fail.json"
            with self.assertRaises(TypeError):
                cliff_review_source_order._atomic_write_bytes(str(target), "not-bytes")
            self.assertFalse(target.exists())
            self.assertEqual([], list(root.iterdir()))

    def test_fd_and_temp_file_cleaned_up_when_fdopen_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "fdopen_fail.json"
            closed = []
            real_close = os.close

            def fail_close(fd):
                closed.append(fd)
                real_close(fd)
                raise OSError(errno.EBADF, "close err")

            with patch.object(review_script.os, "fdopen", side_effect=OSError("fdopen failed")), \
                    patch.object(review_script.os, "close", side_effect=fail_close):
                with self.assertRaisesRegex(OSError, "fdopen failed"):
                    cliff_review_source_order._atomic_write_bytes(str(target), b"data")

            self.assertEqual(1, len(closed))
            self.assertFalse(target.exists())
            self.assertEqual([], list(root.iterdir()))

    def test_unlink_error_in_finally_does_not_mask_primary_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "mask_check.json"
            with patch.object(review_script.os, "replace", side_effect=OSError("primary error")), \
                    patch.object(review_script.os, "unlink", side_effect=OSError("unlink failed")) as mock_unlink:
                with self.assertRaisesRegex(OSError, "primary error"):
                    cliff_review_source_order._atomic_write_bytes(str(target), b"data")
            mock_unlink.assert_called_once()

    def test_parent_directory_fsync_runs_with_o_directory_and_closes_fd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "durable.json"
            opened = []
            synced = []
            closed = []
            events = []
            real_open = os.open
            real_fdopen = os.fdopen
            real_fsync = os.fsync
            real_replace = os.replace
            real_close = os.close

            class SpyStream:
                def __init__(self, inner):
                    self._inner = inner

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, *args):
                    return self._inner.__exit__(*args)

                def write(self, data):
                    events.append("write")
                    return self._inner.write(data)

                def flush(self):
                    events.append("flush")
                    return self._inner.flush()

                def fileno(self):
                    return self._inner.fileno()

            def spy_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                opened.append((os.fspath(path), flags, fd))
                if os.fspath(path) == str(root):
                    events.append("dir_open")
                return fd

            def spy_fdopen(fd, *args, **kwargs):
                return SpyStream(real_fdopen(fd, *args, **kwargs))

            def spy_fsync(fd):
                synced.append(fd)
                events.append("fsync")
                return real_fsync(fd)

            def spy_replace(src, dst):
                events.append("replace")
                return real_replace(src, dst)

            def spy_close(fd):
                closed.append(fd)
                return real_close(fd)

            with patch.object(review_script.os, "open", side_effect=spy_open), \
                    patch.object(review_script.os, "fdopen", side_effect=spy_fdopen), \
                    patch.object(review_script.os, "fsync", side_effect=spy_fsync), \
                    patch.object(review_script.os, "replace", side_effect=spy_replace), \
                    patch.object(review_script.os, "close", side_effect=spy_close), \
                    patch.object(review_script.os, "unlink") as mock_unlink:
                cliff_review_source_order._atomic_write_bytes(str(target), b'{"ok":true}')

            mock_unlink.assert_not_called()
            self.assertEqual(b'{"ok":true}', target.read_bytes())
            self.assertLess(events.index("write"), events.index("flush"))
            self.assertLess(events.index("flush"), events.index("fsync"))
            self.assertLess(events.index("fsync"), events.index("replace"))
            if os.name != "nt":
                expected_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                dir_opens = [entry for entry in opened if entry[0] == str(root)]
                self.assertEqual(1, len(dir_opens))
                _, used_flags, dir_fd = dir_opens[0]
                self.assertEqual(expected_flags, used_flags)
                self.assertEqual(2, len(synced))
                self.assertEqual(dir_fd, synced[-1])
                self.assertIn(dir_fd, closed)
                self.assertLess(events.index("replace"), events.index("dir_open"))

    def test_parent_directory_fsync_closes_fd_and_suppresses_oserror(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "dir_fsync_oserror.json"
            closed = []
            fake_dir_fd = 99991
            real_open = os.open
            real_fsync = os.fsync
            real_close = os.close

            def fake_open(path, flags, *args, **kwargs):
                if os.fspath(path) == str(root):
                    return fake_dir_fd
                return real_open(path, flags, *args, **kwargs)

            def fake_fsync(fd):
                if fd == fake_dir_fd:
                    raise OSError(errno.EINVAL, "fsync unsupported on fs")
                return real_fsync(fd)

            def fake_close(fd):
                if fd == fake_dir_fd:
                    closed.append(fd)
                    return None
                return real_close(fd)

            with patch.object(review_script.os, "name", "posix"), \
                    patch.object(review_script.os, "open", side_effect=fake_open), \
                    patch.object(review_script.os, "fsync", side_effect=fake_fsync), \
                    patch.object(review_script.os, "close", side_effect=fake_close):
                cliff_review_source_order._atomic_write_bytes(str(target), b"payload")

            self.assertEqual(b"payload", target.read_bytes())
            self.assertEqual([fake_dir_fd], closed)

            # Falsy dir_fd == 0 must still be synced and closed.
            zero_synced, zero_closed = [], []
            with patch.object(review_script.os, "name", "posix"), \
                    patch.object(review_script.os, "open", return_value=0), \
                    patch.object(review_script.os, "fsync", side_effect=zero_synced.append), \
                    patch.object(review_script.os, "close", side_effect=zero_closed.append):
                cliff_review_source_order._fsync_directory(str(root))
            self.assertEqual([0], zero_synced)
            self.assertEqual([0], zero_closed)

    def test_parent_directory_fsync_suppresses_open_and_close_oserror(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_open = os.open
            real_fsync = os.fsync
            real_close = os.close

            target1 = root / "open_err.json"
            dir_open_calls = []

            def fail_dir_open(path, flags, *args, **kwargs):
                if os.fspath(path) == str(root):
                    dir_open_calls.append(flags)
                    raise OSError(errno.EACCES, "denied")
                return real_open(path, flags, *args, **kwargs)

            with patch.object(review_script.os, "name", "posix"), \
                    patch.object(review_script.os, "open", side_effect=fail_dir_open):
                cliff_review_source_order._atomic_write_bytes(str(target1), b"one")
            self.assertEqual(1, len(dir_open_calls))
            self.assertEqual(b"one", target1.read_bytes())

            target2 = root / "close_err.json"
            fake_dir_fd = 99992
            dir_close_calls = []

            def open_fake_dir(path, flags, *args, **kwargs):
                if os.fspath(path) == str(root):
                    return fake_dir_fd
                return real_open(path, flags, *args, **kwargs)

            def fake_fsync(fd):
                if fd == fake_dir_fd:
                    return None
                return real_fsync(fd)

            def fail_dir_close(fd):
                if fd == fake_dir_fd:
                    dir_close_calls.append(fd)
                    raise OSError(errno.EIO, "close err")
                return real_close(fd)

            with patch.object(review_script.os, "name", "posix"), \
                    patch.object(review_script.os, "open", side_effect=open_fake_dir), \
                    patch.object(review_script.os, "fsync", side_effect=fake_fsync), \
                    patch.object(review_script.os, "close", side_effect=fail_dir_close):
                cliff_review_source_order._atomic_write_bytes(str(target2), b"two")
            self.assertEqual([fake_dir_fd], dir_close_calls)
            self.assertEqual(b"two", target2.read_bytes())

    def test_parent_directory_fsync_skipped_on_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "win_skip.json"
            real_open = os.open

            def reject_dir_open(path, flags, *args, **kwargs):
                if os.fspath(path) == str(root):
                    raise AssertionError("directory os.open should not run on nt")
                return real_open(path, flags, *args, **kwargs)

            with patch.object(review_script.os, "name", "nt"), \
                    patch.object(review_script.os, "open", side_effect=reject_dir_open):
                cliff_review_source_order._atomic_write_bytes(str(target), b"win")
            self.assertEqual(b"win", target.read_bytes())

    def test_atomic_write_bytes_handles_bare_filename_in_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            opened = []
            synced = []
            real_open = os.open
            real_fsync = os.fsync

            def spy_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                opened.append((os.fspath(path), fd))
                return fd

            def spy_fsync(fd):
                synced.append(fd)
                return real_fsync(fd)

            try:
                os.chdir(tmp)
                with patch.object(review_script.os, "open", side_effect=spy_open), \
                        patch.object(review_script.os, "fsync", side_effect=spy_fsync):
                    cliff_review_source_order._atomic_write_bytes("bare.json", b"bare-payload")
            finally:
                os.chdir(old_cwd)
            self.assertEqual(b"bare-payload", (Path(tmp) / "bare.json").read_bytes())
            self.assertEqual(["bare.json"], [p.name for p in Path(tmp).iterdir()])
            if os.name != "nt":
                self.assertTrue(any(path == "." for path, _ in opened))
                self.assertEqual(2, len(synced))

    @given(
        length=st.integers(min_value=8, max_value=255),
        payload=st.binary(min_size=0, max_size=256),
    )
    @example(length=251, payload=b"{}")
    @example(length=255, payload=b"exact-bytes")
    def test_property_atomic_write_bytes_exact_bytes_and_no_temp_leaks(self, length, payload):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = _target_name_for_platform(root, length)
            target = root / name
            cliff_review_source_order._atomic_write_bytes(str(target), payload)
            self.assertEqual(payload, target.read_bytes())
            self.assertEqual([name], [p.name for p in root.iterdir()])


class ReviewScriptDeepJsonAndBomTests(unittest.TestCase):
    def test_get_coherent_output_snapshot_rejects_deep_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fname, text in (("deep_arr.json", DEEP_ARR), ("deep_entry.json", DEEP_ENTRY_ARR)):
                path = root / fname
                path.write_text(text, encoding="utf-8")
                self.assertIsNone(review_script.get_coherent_output_snapshot(str(path)))

            # Depth boundary: exact limit accepted, limit + 1 rejected (list & dict)
            depth_limit = getattr(review_script, "MAX_REVIEW_JSON_DEPTH", 100)
            at_limit_list = "[" * depth_limit + "0" + "]" * depth_limit
            over_limit_list = "[" * (depth_limit + 1) + "0" + "]" * (depth_limit + 1)
            p_ok = root / "at_limit.json"
            p_ok.write_text(at_limit_list, encoding="utf-8")
            self.assertIsNotNone(review_script.get_coherent_output_snapshot(str(p_ok)))
            p_over = root / "over_limit.json"
            p_over.write_text(over_limit_list, encoding="utf-8")
            self.assertIsNone(review_script.get_coherent_output_snapshot(str(p_over)))

            # RecursionError from fingerprint calculation also degrades to None
            valid = root / "valid.json"
            valid.write_text('[{"speaker":"NARRATOR","text":"hi","instruct":""}]', encoding="utf-8")
            with patch_family((cliff_review_source_order, cliff_review_checkpoint), "get_review_entries_fingerprint", side_effect=RecursionError("fp")):
                self.assertIsNone(review_script.get_coherent_output_snapshot(str(valid)))

    def test_get_coherent_output_snapshot_preserves_bom_rejection_on_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bom_out.json"
            path.write_bytes(BOM + b'[{"speaker":"NARRATOR","text":"hi","instruct":""}]')
            self.assertIsNone(review_script.get_coherent_output_snapshot(str(path)))

    def test_dedupe_speakers_rejects_deep_registry_with_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            deep_reg = Path(tmp) / "character_aliases.json"
            deep_reg.write_text(DEEP_OBJ, encoding="utf-8")
            entries = [
                {"speaker": "ALICE", "text": "Hi.", "instruct": ""},
                {"speaker": "BOB", "text": "Yo.", "instruct": ""},
            ]
            with self.assertRaisesRegex(ValueError, "Invalid alias registry"):
                review_script.dedupe_speakers(None, "m", entries, registry_path=str(deep_reg))

    def test_dedupe_speakers_staging_rejects_deep_captured_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "character_aliases.json"
            reg.write_text('{"AL": "ALICE"}', encoding="utf-8")
            entries = [
                {"speaker": "AL", "text": "Hi.", "instruct": ""},
                {"speaker": "BOB", "text": "Yo.", "instruct": ""},
            ]
            staging = {}
            with patch.object(cliff_speaker_dedupe, "call_llm_for_object", return_value={}), \
                    patch("project_scope_files.capture_scope_file", return_value=({}, DEEP_OBJ.encode("utf-8"))):
                with self.assertRaisesRegex(ValueError, "Invalid alias registry"):
                    review_script.dedupe_speakers(
                        None, "m", entries, registry_path=str(reg), registry_staging=staging
                    )

    def test_dedupe_speakers_accepts_utf8_bom_alias_registry_direct_and_staged(self):
        for use_staging in (False, True):
            with self.subTest(use_staging=use_staging), tempfile.TemporaryDirectory() as tmp:
                reg = Path(tmp) / "character_aliases.json"
                raw = BOM + '{"AL": "ALICE"}'.encode("utf-8")
                reg.write_bytes(raw)
                entries = [
                    {"speaker": "AL", "text": "Hi.", "instruct": ""},
                    {"speaker": "BOB", "text": "Yo.", "instruct": ""},
                ]
                staging = {} if use_staging else None
                with patch.object(cliff_speaker_dedupe, "call_llm_for_object", return_value={}):
                    mapping, renamed, changes = review_script.dedupe_speakers(
                        None, "m", entries, registry_path=str(reg), registry_staging=staging
                    )
                self.assertEqual({"AL": "ALICE"}, mapping)
                self.assertEqual(1, renamed)
                self.assertEqual([(0, "speaker", "ALICE")], changes)
                if use_staging:
                    self.assertEqual(raw, staging["before"])
                    self.assertIsNone(staging["after"])

    @given(
        variant=st.sampled_from(["AL", "BOBBY", "CHRIS", "DAN"]),
        canonical=st.sampled_from(["ALICE", "ROBERT", "CHRISTOPHER", "DANIEL"]),
        with_bom=st.booleans(),
    )
    @example(variant="AL", canonical="ALICE", with_bom=True)
    def test_property_bom_alias_registry_matches_plain_utf8(self, variant, canonical, with_bom):
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "character_aliases.json"
            body = json.dumps({variant: canonical}, ensure_ascii=False).encode("utf-8")
            reg.write_bytes((BOM if with_bom else b"") + body)
            entries = [
                {"speaker": variant, "text": "Hello.", "instruct": ""},
                {"speaker": "OTHER", "text": "Hi.", "instruct": ""},
            ]
            with patch.object(cliff_speaker_dedupe, "call_llm_for_object", return_value={}):
                mapping, renamed, _changes = review_script.dedupe_speakers(
                    None, "m", entries, registry_path=str(reg)
                )
            self.assertEqual({variant: canonical}, mapping)
            self.assertEqual(1, renamed)

    def test_remap_voice_config_rejects_deep_json_strict_and_non_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deep_vc = root / "voice_config.json"
            deep_vc.write_text(DEEP_OBJ, encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, r"Invalid voice configuration at voice_config\.json:.*maximum supported depth"
            ):
                review_script._remap_voice_config(
                    str(deep_vc), {"A": "B"}, strict=True, stage_only=True
                )
            bad_vc = root / "bad_vc.json"
            bad_vc.write_bytes(b"{bad")
            with self.assertRaisesRegex(
                ValueError, r"Invalid voice configuration at bad_vc\.json:.*line 1 column"
            ):
                review_script._remap_voice_config(
                    str(bad_vc), {"A": "B"}, strict=True, stage_only=True
                )
            moved = review_script._remap_voice_config(str(deep_vc), {"A": "B"}, strict=False)
            self.assertEqual(0, moved)

            # Non-dict JSON in non-strict mode returns 0 cleanly
            list_vc = root / "list_vc.json"
            list_vc.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertEqual(0, review_script._remap_voice_config(str(list_vc), {"A": "B"}, strict=False))

            # Exact dict depth boundary: limit accepted, limit + 1 rejected
            depth_limit = voice_config_store._MAX_VOICE_CONFIG_DEPTH
            at_limit = _nested_dict(depth_limit)
            over_limit = _nested_dict(depth_limit + 1)
            ok_vc = root / "at_limit_vc.json"
            ok_vc.write_text(json.dumps(at_limit), encoding="utf-8")
            moved_ok, _, _ = review_script._remap_voice_config(
                str(ok_vc), {"X": "Y"}, strict=True, stage_only=True
            )
            self.assertEqual(0, moved_ok)
            over_vc = root / "over_limit_vc.json"
            over_vc.write_text(json.dumps(over_limit), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid voice configuration"):
                review_script._remap_voice_config(
                    str(over_vc), {"X": "Y"}, strict=True, stage_only=True
                )
            self.assertEqual(0, review_script._remap_voice_config(str(over_vc), {"X": "Y"}, strict=False))

    def test_remap_voice_config_keeps_bom_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            bom_vc = Path(tmp) / "bom_vc.json"
            bom_vc.write_bytes(BOM + b'{"ALICE": {"type": "custom", "voice": "Vivian"}}')
            moved, identity, staged = review_script._remap_voice_config(
                str(bom_vc), {"ALICE": "ALICE2"}, strict=True, stage_only=True
            )
            self.assertEqual(1, moved)
            self.assertIsNotNone(identity)
            self.assertIn("ALICE2", staged)

    def test_remapped_voice_config_rejects_deep_dict_and_deepcopy_recursion(self):
        depth_limit = voice_config_store._MAX_VOICE_CONFIG_DEPTH
        remapped, moved = review_script._remapped_voice_config(_nested_dict(depth_limit), {"X": "Y"})
        self.assertEqual(0, moved)
        self.assertIsInstance(remapped, dict)

        for depth in (depth_limit + 1, 500):
            with self.assertRaisesRegex(ValueError, "nesting exceeds maximum supported depth"):
                review_script._remapped_voice_config(_nested_dict(depth), {"A": "B"})

        nested_tuple = 0
        for _ in range(depth_limit):
            nested_tuple = (nested_tuple,)
        self.assertFalse(voice_config_store._json_nesting_exceeds(nested_tuple, depth_limit))
        self.assertTrue(voice_config_store._json_nesting_exceeds((nested_tuple,), depth_limit))
        self.assertEqual([[0]], review_script._loads_bounded_json("[[0]]", limit=2))
        with self.assertRaisesRegex(ValueError, "maximum supported depth"):
            review_script._loads_bounded_json("[[[0]]]", limit=2)
        with patch.object(review_script.json, "loads", side_effect=RecursionError("deep json")):
            with self.assertRaisesRegex(ValueError, "maximum supported depth"):
                review_script._loads_bounded_json("{}")

        shallow_cfg = {"ALICE": {"type": "custom", "voice": "Vivian"}}
        with patch.object(review_script.copy, "deepcopy", side_effect=RecursionError("stack exhausted")):
            with self.assertRaisesRegex(ValueError, "nesting exceeds maximum supported depth"):
                review_script._remapped_voice_config(shallow_cfg, {"ALICE": "ALICE2"})

    def test_ensure_reused_review_output_key_order_rejects_deep_json_and_keeps_bom_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in.json"
            out = root / "out.json"
            source_rows = [{"speaker": "NARRATOR", "text": "hi", "instruct": ""}]
            inp_bytes = json.dumps(source_rows).encode("utf-8")
            inp.write_bytes(inp_bytes)

            deep_bytes = DEEP_ARR.encode("utf-8")
            out.write_bytes(deep_bytes)
            with self.assertRaisesRegex(ValueError, "reviewed output is unreadable during reuse"):
                review_script.ensure_reused_review_output_key_order(
                    str(inp), str(out), source_rows, inp_bytes, "0" * 64,
                    observed_output_bytes=deep_bytes,
                )

            bom_bytes = BOM + inp_bytes
            out.write_bytes(bom_bytes)
            with self.assertRaisesRegex(ValueError, "reviewed output is unreadable during reuse"):
                review_script.ensure_reused_review_output_key_order(
                    str(inp), str(out), source_rows, inp_bytes, "0" * 64,
                    observed_output_bytes=bom_bytes,
                )

            # Deep checkpoint must also convert to ValueError instead of RecursionError
            out.write_bytes(inp_bytes)
            ckpt = Path(review_script._checkpoint_path(str(out)))
            ckpt.write_text(DEEP_OBJ, encoding="utf-8")
            # Real deep checkpoint document (depth 1500) must be rejected on both
            # Python 3.10 and Python 3.14 (where json.load parses depth 1500).
            with self.assertRaisesRegex(ValueError, "checkpoint changed during completion reuse"):
                review_script.ensure_reused_review_output_key_order(
                    str(inp), str(out), source_rows, inp_bytes, "0" * 64,
                    observed_output_bytes=inp_bytes,
                )
            with patch.object(
                cliff_review_source_order,
                "load_generation_checkpoint_document",
                side_effect=RecursionError("deep ckpt"),
            ):
                with self.assertRaisesRegex(ValueError, "checkpoint changed during completion reuse"):
                    review_script.ensure_reused_review_output_key_order(
                        str(inp), str(out), source_rows, inp_bytes, "0" * 64,
                        observed_output_bytes=inp_bytes,
                    )

    def test_load_checkpoint_and_get_verified_checkpoint_handle_deep_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "book.json"
            rows = [{"speaker": "NARRATOR", "text": "hi", "instruct": ""}]
            out.write_text(DEEP_ARR, encoding="utf-8")
            ckpt = Path(review_script._checkpoint_path(str(out)))
            ckpt.write_text(DEEP_OBJ, encoding="utf-8")

            self.assertIsNone(review_script.load_checkpoint(str(out), 1, 1, 0, rows))
            self.assertIsNone(review_script.get_verified_checkpoint(str(out), "e", "i", "o"))

            # Valid checkpoint header paired with deep (1500 and limit+1) or BOM published output file
            src_sha = review_script._entries_fingerprint(rows)
            ckpt.write_text(json.dumps({
                "batch_size": 1,
                "context_window": 0,
                "source_sha256": src_sha,
                "completed_batches": 1,
                "all_corrected": rows,
                "previous_tail": None,
                "total_stats": {},
                "batch_lengths": [1],
                "failed_batches": [],
            }), encoding="utf-8")
            seen_published = []
            real_validate = review_script.is_review_checkpoint_evidence_valid

            def spy_validate(*args, **kwargs):
                seen_published.append(kwargs.get("published_rows"))
                return real_validate(*args, **kwargs)

            over_limit_arr = "[" * (review_script.MAX_REVIEW_JSON_DEPTH + 1) + "0" + "]" * (review_script.MAX_REVIEW_JSON_DEPTH + 1)
            with patch.object(cliff_review_checkpoint, "is_review_checkpoint_evidence_valid", side_effect=spy_validate):
                for bad_bytes in (
                    DEEP_ARR.encode("utf-8"),
                    over_limit_arr.encode("utf-8"),
                    BOM + json.dumps(rows).encode("utf-8"),
                ):
                    out.write_bytes(bad_bytes)
                    review_script.load_checkpoint(str(out), 1, 1, 0, rows)
            self.assertEqual([None, None, None], seen_published)

            # Deep checkpoint document (1500 levels) must be rejected identically on
            # Python 3.10 and Python 3.14 (where json.load parses depth 1500).
            small_ckpt = root / "small_ckpt.json"
            small_ckpt.write_text('{"a": [1]}', encoding="utf-8")
            self.assertEqual({"a": [1]}, cliff_review_source_order._load_bounded_checkpoint_document(str(small_ckpt), limit=2))
            small_ckpt.write_text('{"a": [[1]]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "maximum supported depth"):
                cliff_review_source_order._load_bounded_checkpoint_document(str(small_ckpt), limit=2)

            # A script at the limit must keep a checkpoint that can be resumed.
            limit = review_script.MAX_REVIEW_JSON_DEPTH
            at_limit = "[" * limit + "0" + "]" * limit
            small_ckpt.write_text('{"all_corrected":' + at_limit + "}", encoding="utf-8")
            self.assertIn("all_corrected", cliff_review_source_order._load_bounded_checkpoint_document(str(small_ckpt)))
            small_ckpt.write_text('{"all_corrected":[' + at_limit + "]}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "maximum supported depth"):
                cliff_review_source_order._load_bounded_checkpoint_document(str(small_ckpt))

            deep_extra = "[" * 1500 + "0" + "]" * 1500
            out.write_text(json.dumps(rows), encoding="utf-8")
            deep_canonical = (
                '[{"extra":' + deep_extra + ',"instruct":"","speaker":"NARRATOR","text":"hi"}]'
            )
            deep_out_sha = hashlib.sha256(deep_canonical.encode("utf-8")).hexdigest()
            deep_ckpt_text = (
                '{"execution_sha256":"e","batch_size":1,"context_window":0,'
                f'"source_sha256":"{src_sha}","output_sha256":"{deep_out_sha}",'
                '"completed_batches":1,"all_corrected":[{"speaker":"NARRATOR","text":"hi",'
                f'"instruct":"","extra":{deep_extra}}}],"previous_tail":null,'
                '"total_stats":{},"batch_lengths":[1],"source_offsets":[1],'
                f'"failed_batches":[],"retained_sha256":"{deep_out_sha}"}}'
            )
            ckpt.write_text(deep_ckpt_text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "maximum supported depth"):
                cliff_review_source_order._load_bounded_checkpoint_document(str(ckpt))
            self.assertIsNone(review_script.get_verified_checkpoint(str(out), "e", src_sha, deep_out_sha))
            self.assertIsNone(review_script.load_checkpoint(str(out), 1, 1, 0, rows, execution_sha256="e"))
            matching_fact = {
                "input_path": str(out),
                "output_path": str(out),
                "fingerprint": "e",
                "settings_fingerprint": None,
                "output_sha256": deep_out_sha,
                "companions": {},
                "summary": {"accounting_unverified": False},
                "entries_before": 1,
                "entries_after": 1,
            }
            with patch.object(cliff_review_checkpoint, "get_durable_review_fact", return_value=matching_fact):
                matched_deep, *_ = review_script.get_reusable_review_completion(
                    str(out), str(out), src_sha, deep_out_sha, "e", (), "forward", {}
                )
            self.assertTrue(matched_deep)

            # get_reusable_review_completion handles RecursionError from checkpoint load
            with patch.object(
                cliff_review_source_order,
                "load_generation_checkpoint_document",
                side_effect=RecursionError("deep ckpt"),
            ):
                matched, _reason, _summary, _unverified, _legacy = review_script.get_reusable_review_completion(
                    str(out), str(out), src_sha, src_sha, "fp", (), "forward", {}
                )
            self.assertFalse(matched)

    def test_main_reports_the_reason_for_malformed_script_json(self):
        for fname, content, reason in (
            ("deep_arr.json", DEEP_ARR.encode("utf-8"), "nesting exceeds maximum supported depth"),
            ("deep_entry.json", DEEP_ENTRY_ARR.encode("utf-8"), "nesting exceeds maximum supported depth"),
            ("bom_script.json", BOM + b'[{"speaker":"NARRATOR","text":"hi","instruct":""}]', "BOM"),
            ("truncated.json", b'[{"speaker":"NARRATOR","text":"hi', "line 1 column"),
            ("missing_comma.json", b'[{"speaker":"NARRATOR","text":"hi" "instruct":""}]', "line 1 column"),
            ("empty.json", b"", "Expecting value"),
            ("latin1.json", b'[{"speaker":"JOS\xc9","text":"hi"}]', "can't decode byte 0xc9"),
        ):
            with self.subTest(fname=fname), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = root / fname
                src.write_bytes(content)
                buf = io.StringIO()
                with patch("sys.argv", ["review_script.py", "--input", str(src), "--output", str(root / "out.json")]), \
                        redirect_stdout(buf):
                    with self.assertRaisesRegex(ValueError, "Invalid script JSON") as raised:
                        review_script.main()
                    review_script.emit_review_failure(raised.exception)
                # What the Script tab shows: the reason, not just an exit code.
                shown = core._extract_review_failure(buf.getvalue().splitlines())["message"]
                self.assertIn("Invalid script JSON", shown)
                self.assertIn(reason, shown)


if __name__ == "__main__":
    unittest.main()
