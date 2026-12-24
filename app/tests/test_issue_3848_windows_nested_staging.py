"""#3848: Windows M4B export staging reclaims abandoned nested stages safely."""
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from export_staging import MARKER, OWNER_LOCK, RECOVERY
from export_staging_directory import StageDirectoryChanged
import windows_export_staging_directory as win_dir
from windows_export_staging_retirement import (DIRECTORY, WindowsRetirement,
                                                reclaim_windows_retired_slots)
from tests import hypothesis_profile  # noqa: F401 - installs shared profile


class FakeWindowsHandle:
    """POSIX-backed stand-in for kernel32 _Handle with delete-by-handle semantics."""

    def __init__(self, api, path, *, delete=False, create=False, protect_rename=False):
        self.api = api
        self.path = Path(path)
        self.delete_mode = delete
        if create:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
        else:
            os.lstat(self.path)
        self.closed = False

    def information(self):
        info = os.lstat(self.path)
        attrs = 0
        if stat.S_ISDIR(info.st_mode):
            attrs |= 0x10
        if stat.S_ISLNK(info.st_mode):
            attrs |= 0x400
        return SimpleNamespace(
            attributes=attrs,
            volume=info.st_dev,
            index_high=info.st_ino >> 32,
            index_low=info.st_ino & 0xFFFFFFFF,
            links=info.st_nlink,
        )

    def delete(self):
        info = os.lstat(self.path)
        if stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode):
            os.rmdir(self.path)
        else:
            os.unlink(self.path)

    def close(self):
        self.closed = True


def _marker_dict(parent, kind, prefix, owner_path):
    st = os.lstat(owner_path)
    return {
        "schema": 1,
        "kind": kind,
        "prefix": prefix,
        "parent": str(Path(parent).resolve()),
        "token": "a" * 32,
        "owner_identity": [st.st_dev, st.st_ino],
        "pid": os.getpid(),
        "created_ns": time.time_ns(),
    }


def _create_outer_stage(root):
    stage = root / DIRECTORY / ("1" * 32) / "stage"
    stage.mkdir(parents=True)
    (stage / "output.wav").write_bytes(b"RIFF" + b"\x00" * 2048)
    (stage / "meta.txt").write_bytes(b";FFMETADATA1\n")
    (stage / "audiobook.m4b").write_bytes(b"partial-m4b")
    owner = stage / (OWNER_LOCK + ".lock")
    owner.write_bytes(b"")
    (stage / MARKER).write_text(
        json.dumps(_marker_dict(root, "m4b", ".m4b-", owner)), encoding="utf-8",
    )
    return stage


def _create_nested_stage(stage, *, name=".m4b-progress-cut1", kind="progress",
                         prefix=".m4b-progress-", parent_override=None,
                         marker_override=None, owner_id_override=None,
                         with_guard=False, with_rollback=False, omit_owner=False,
                         payload_name="progress.txt"):
    nested = stage / name
    nested.mkdir()
    if payload_name is not None:
        (nested / payload_name).write_bytes(b"out_time_us=12000000\n")
    owner = nested / (OWNER_LOCK + ".lock")
    if not omit_owner:
        owner.write_bytes(b"")
    if marker_override is None:
        ref_file = owner if not omit_owner else (nested / (payload_name or "x"))
        data = _marker_dict(parent_override or stage, kind, prefix, ref_file)
        if owner_id_override is not None:
            data["owner_identity"] = owner_id_override
        (nested / MARKER).write_text(json.dumps(data), encoding="utf-8")
    elif marker_override != "OMIT":
        (nested / MARKER).write_bytes(marker_override)
    if with_guard:
        (nested / RECOVERY).write_bytes(b"1")
    if with_rollback:
        (nested / "old").mkdir()
        (nested / "old" / "backup.bin").write_bytes(b"keep-backup")
    return nested


def _run_remove_contents(stage, *, admitted_children=None):
    st = os.lstat(stage)
    with patch.object(win_dir, "_api", return_value=SimpleNamespace()), \
         patch.object(win_dir, "_Handle", FakeWindowsHandle):
        with win_dir.WindowsStageDirectory(stage, (st.st_dev, st.st_ino)) as auth:
            auth.remove_contents(
                frozenset((MARKER, OWNER_LOCK + ".lock", RECOVERY)),
                admitted_children=admitted_children,
            )


class WindowsNestedExportStagingTests(unittest.TestCase):
    def test_abandoned_m4b_progress_nested_stage_is_reclaimed_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "book"
            root.mkdir()
            with WindowsRetirement(root, wait=True, create=True) as retirement:
                stage_path, _, _, owner, _, slot = retirement.initialize_creation("m4b")
            (stage_path / "output.wav").write_bytes(b"RIFF" + b"\x00" * 4096)
            (stage_path / "meta.txt").write_bytes(b";FFMETADATA1\n")
            (stage_path / "audiobook.m4b").write_bytes(b"partial")
            _create_nested_stage(stage_path)
            # Simulate process crash releasing the outer lock.
            owner.__exit__(None, None, None)

            def fake_stage_dir(path, expected):
                return win_dir.WindowsStageDirectory(path, expected)

            with patch.object(win_dir, "_api", return_value=SimpleNamespace()), \
                 patch.object(win_dir, "_Handle", FakeWindowsHandle), \
                 patch("windows_export_staging_retirement.stage_directory", side_effect=fake_stage_dir), \
                 patch("export_staging.os", SimpleNamespace(name="nt", **{
                     k: getattr(os, k) for k in dir(os) if not k.startswith("__") and k != "name"
                 })):
                reclaimed = reclaim_windows_retired_slots(root, max_remove=10)

            self.assertEqual([], reclaimed["errors"])
            self.assertEqual([], reclaimed["preserved"])
            self.assertEqual([str(stage_path)], reclaimed["removed"])
            self.assertFalse((root / DIRECTORY / slot).exists())

    def test_live_nested_owner_preserves_nested_and_outer_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = _create_outer_stage(root)
            nested = _create_nested_stage(stage)
            lock_script = (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from utils import file_lock; "
                "f = open(sys.argv[2], 'r+b'); "
                "cm = file_lock(sys.argv[3], timeout=0, lock_handle=f); cm.__enter__(); "
                "print('LOCKED', flush=True); sys.stdin.readline()"
            )
            holder = subprocess.Popen(
                [sys.executable, "-c", lock_script, str(Path(win_dir.__file__).parent),
                 str(nested / (OWNER_LOCK + ".lock")), str(nested / OWNER_LOCK)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                self.assertEqual("LOCKED", holder.stdout.readline().strip())
                with self.assertRaisesRegex(StageDirectoryChanged, "Nested staging owner"):
                    _run_remove_contents(stage)
                # Both nested and outer payloads must remain untouched.
                self.assertEqual(b"out_time_us=12000000\n", (nested / "progress.txt").read_bytes())
                self.assertTrue((stage / "output.wav").is_file())
                self.assertTrue((stage / "audiobook.m4b").is_file())
            finally:
                holder.communicate("stop\n", timeout=5)
            # Once the live export ends, recovery removes everything cleanly.
            _run_remove_contents(stage)
            self.assertFalse(nested.exists())
            self.assertFalse((stage / "output.wav").exists())

    def test_untrusted_foreign_torn_and_guarded_nested_dirs_fail_closed(self):
        cases = (
            ("user_folder", lambda r, s: _create_nested_stage(s, name="my_notes")),
            ("non_hidden_prefix", lambda r, s: _create_nested_stage(
                s, name="render-user", kind="sound_delivery", prefix="render-")),
            ("foreign_parent", lambda r, s: _create_nested_stage(s, parent_override=r)),
            ("torn_marker", lambda r, s: _create_nested_stage(s, marker_override=b"{bad")),
            ("missing_marker_with_payload", lambda r, s: _create_nested_stage(s, marker_override="OMIT")),
            ("missing_owner_lock", lambda r, s: _create_nested_stage(s, omit_owner=True)),
            ("wrong_owner_identity", lambda r, s: _create_nested_stage(s, owner_id_override=[999999, 999999])),
            ("missing_owner_identity", lambda r, s: _create_nested_stage(
                s, marker_override=json.dumps({
                    "schema": 1, "kind": "progress", "prefix": ".m4b-progress-",
                    "parent": str(s.resolve()), "token": "a" * 32,
                }).encode("utf-8"))),
            ("recovery_guard", lambda r, s: _create_nested_stage(s, with_guard=True)),
            ("rollback_backup", lambda r, s: _create_nested_stage(s, with_rollback=True)),
        )
        for label, build in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                stage = _create_outer_stage(root)
                nested = build(root, stage)
                before_nested = (nested / "progress.txt").read_bytes()
                before_outer = (stage / "output.wav").read_bytes()
                with self.assertRaisesRegex(StageDirectoryChanged, "Nested staging owner"):
                    _run_remove_contents(stage)
                self.assertEqual(before_nested, (nested / "progress.txt").read_bytes())
                self.assertEqual(before_outer, (stage / "output.wav").read_bytes())

    def _check_changed_metadata_is_kept(self, name, change, message):
        with tempfile.TemporaryDirectory() as tmp:
            stage = _create_outer_stage(Path(tmp))
            nested = _create_nested_stage(stage)

            class ChangingHandle(FakeWindowsHandle):
                is_link = False

                def __init__(self, api, path, **options):
                    super().__init__(api, path, **options)
                    if self.delete_mode and self.path == nested / name:
                        change(self)

                def information(self):
                    info = super().information()
                    info.attributes |= 0x400 if self.is_link else 0
                    return info

            with patch(f"{__name__}.FakeWindowsHandle", ChangingHandle), \
                 self.assertRaisesRegex(StageDirectoryChanged, message):
                _run_remove_contents(stage)
            self.assertTrue((nested / name).exists())
            self.assertTrue((stage / "output.wav").exists())

    def test_metadata_that_changed_before_its_removal_is_kept(self):
        def replace_owner(handle):
            handle.path.unlink()
            handle.path.write_bytes(b"another program's file")

        def link_marker(handle):
            handle.is_link = True

        for name, change, message in (
                (OWNER_LOCK + ".lock", replace_owner, "Staging metadata was replaced"),
                (MARKER, link_marker, "Staging metadata is a directory")):
            with self.subTest(name):
                self._check_changed_metadata_is_kept(name, change, message)

    def test_admitted_children_still_refuses_nested_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = _create_outer_stage(root)
            nested = _create_nested_stage(stage)
            st_n = os.lstat(nested)
            st_w = os.lstat(stage / "output.wav")
            st_m = os.lstat(stage / "meta.txt")
            st_a = os.lstat(stage / "audiobook.m4b")
            admitted = {
                (nested.name,): (st_n.st_dev, st_n.st_ino),
                ("output.wav",): (st_w.st_dev, st_w.st_ino),
                ("meta.txt",): (st_m.st_dev, st_m.st_ino),
                ("audiobook.m4b",): (st_a.st_dev, st_a.st_ino),
            }
            with self.assertRaisesRegex(StageDirectoryChanged, "Nested staging owner"):
                _run_remove_contents(stage, admitted_children=admitted)
            self.assertTrue((nested / "progress.txt").is_file())
            self.assertTrue((stage / "output.wav").is_file())

    def test_crash_points_across_nested_retirement_steps(self):
        """Stopping at every deletion boundary leaves a state the next restart finishes."""
        # Crash point 1: interrupted after payload deleted, marker & owner remain.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = _create_outer_stage(root)
            nested = _create_nested_stage(stage, payload_name=None)
            _run_remove_contents(stage)
            self.assertFalse(nested.exists())
            self.assertFalse((stage / "output.wav").exists())

        # Crash point 2: interrupted after marker unlinked, only OWNER_FILE remains.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = _create_outer_stage(root)
            nested = _create_nested_stage(stage, marker_override="OMIT", payload_name=None)
            _run_remove_contents(stage)
            self.assertFalse(nested.exists())
            self.assertFalse((stage / "output.wav").exists())

        # Crash point 3: interrupted after OWNER_FILE unlinked, empty nested dir remains.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = _create_outer_stage(root)
            nested = stage / ".m4b-progress-empty"
            nested.mkdir()
            _run_remove_contents(stage)
            self.assertFalse(nested.exists())
            self.assertFalse((stage / "output.wav").exists())

        # Crash point 4: nested dir removed, outer payloads still remain.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = _create_outer_stage(root)
            _run_remove_contents(stage)
            self.assertFalse((stage / "output.wav").exists())
            self.assertFalse((stage / "meta.txt").exists())
            self.assertFalse((stage / "audiobook.m4b").exists())

    @given(
        abandoned_count=st.integers(min_value=0, max_value=3),
        payload_count=st.integers(min_value=1, max_value=4),
        bad_kind=st.sampled_from((None, "torn", "foreign_parent", "user_name", "guard")),
    )
    @example(abandoned_count=1, payload_count=2, bad_kind=None)
    @example(abandoned_count=1, payload_count=2, bad_kind="torn")
    @example(abandoned_count=0, payload_count=1, bad_kind="user_name")
    def test_property_abandoned_removed_and_any_protected_preserves_outer(
        self, abandoned_count, payload_count, bad_kind
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = _create_outer_stage(root)
            for idx in range(payload_count):
                (stage / f"extra_{idx}.bin").write_bytes(b"data")
            for idx in range(abandoned_count):
                _create_nested_stage(stage, name=f".m4b-progress-ok{idx}")
            bad_nested = None
            if bad_kind == "torn":
                bad_nested = _create_nested_stage(stage, name=".m4b-progress-bad", marker_override=b"{bad")
            elif bad_kind == "foreign_parent":
                bad_nested = _create_nested_stage(stage, name=".m4b-progress-bad", parent_override=root)
            elif bad_kind == "user_name":
                bad_nested = _create_nested_stage(stage, name="user_folder")
            elif bad_kind == "guard":
                bad_nested = _create_nested_stage(stage, name=".m4b-progress-bad", with_guard=True)

            if bad_kind is None:
                _run_remove_contents(stage)
                remaining = {entry.name for entry in stage.iterdir()}
                self.assertEqual({MARKER, OWNER_LOCK + ".lock"}, remaining)
            else:
                with self.assertRaisesRegex(StageDirectoryChanged, "Nested staging owner"):
                    _run_remove_contents(stage)
                self.assertTrue((bad_nested / "progress.txt").is_file())
                # Outer payloads must not be deleted when any nested stage refuses.
                self.assertTrue((stage / "output.wav").is_file())


if __name__ == "__main__":
    unittest.main()
