"""Hypothesis rules for saving, crash recovery, write order, resume, and damaged files.

Covers the saving and resuming rules from ``probe_rules_saving/`` in a
cross-platform form (no POSIX-only skips):
- Stop after save/recovery steps (`BookSaveRecoveryMachine`, `ChunkStatusJournal`,
  `utils.atomic_json_write`, and `#3937` `utils.atomic_json_write_pair`).
- Unflushed write-reordering power-cut checks (`atomic_json_write`,
  `ChunkStatusJournal`, and `#3937` checkpoint mkdir reordering).
- Concurrent writers and readers never corrupt saved JSON or checkpoints.
- Three-pass and single-pass resume produce the exact same book without paying
  for finished parts twice (counted via an external call log).
- Empty, truncated, 1-byte-flipped, and older-version files recover cleanly or
  refuse with a message while preserving evidence (`#3937`, `#3927`).

Bounded and deterministic in CI via ``tests.hypothesis_profile``.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, precondition, rule

import book_state_recovery as bsr
import book_state_transaction as bst
from chunk_status_journal import ChunkStatusJournal
import find_nicknames
import generate_script as gs
from generate_script import LLMGenParams
from generation_checkpoint_deltas import (
    GenerationCheckpointDeltas,
    load_generation_delta_checkpoint,
)
from generation_checkpoint_shards import (
    GenerationCheckpointShards,
    load_generation_shard_checkpoint,
)
from pass_quality import split_outer_quote_regions
import source_upload_publication as sup
import three_pass_generate as tp
import utils
from tests import hypothesis_profile
from tests.property_rules_pools import FIRST_NAMES, REPORTING_VERBS, WORDS, known_bug, stateful_settings
import ghislaine_book_path_identity
import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family

MARKERS = (bst.JOURNAL, bst.COMMIT_INTENT, bst.DISPATCH_INTENT, bst.DISPATCH_PROOF)
BOOK_NAMES = ("state.json", "chunks.json", "cast.json", "sub/a.json")
SPEAKERS_POOL = tuple(n.upper() for n in FIRST_NAMES[:8])
LINES_POOL = (
    "Stay close to the lantern.",
    "The gate locks at dusk.",
    "Check the ledger before dawn.",
    "Leave the satchel on the bench.",
    "Watch the ridge for smoke.",
    "Keep your voice down here.",
    "Bring the brass key tonight.",
    "Wait beside the stone arch.",
)


class _SimulatedAppStop(BaseException):
    """Stops an in-flight call immediately without entering ``except Exception`` handlers."""


def _write_book_files(root: Path, files: dict[str, bytes]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def _read_book_files(root: Path) -> tuple[dict[str, bytes], list[str]]:
    files: dict[str, bytes] = {}
    markers: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel.endswith(".lock"):
            continue
        top = rel.split("/")[0]
        if rel in MARKERS:
            markers.append(rel)
            continue
        if (
            ghislaine_book_path_identity._JOURNAL_TEMPORARY_NAME.fullmatch(top)
            or ghislaine_book_path_identity._STAGING_LEFTOVER_NAME.fullmatch(top)
            or top.startswith(".book-switch-quarantine-")
            or top.startswith(".book-switch-migration-")
        ):
            continue
        if path.is_file():
            files[rel] = path.read_bytes()
    return files, markers


def _snapshot_tree(root: Path) -> dict[str, bytes | None]:
    snap: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel.endswith(".lock"):
            continue
        if path.is_dir():
            snap[rel + "/"] = None
        elif path.is_file():
            snap[rel] = path.read_bytes()
    return snap


def _restore_tree(root: Path, snap: dict[str, bytes | None]) -> None:
    for child in list(root.iterdir()):
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)
    for rel, data in sorted(snap.items()):
        if data is None:
            (root / rel.rstrip("/")).mkdir(parents=True, exist_ok=True)
        else:
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def _dir_for_fd(root: Path, dir_fd: int | None) -> Path | None:
    if dir_fd is None:
        return None
    try:
        info = os.fstat(dir_fd)
    except OSError:
        return None
    for path in (root, *root.rglob("*")):
        try:
            if path.is_dir() and os.path.samestat(info, path.stat()):
                return path
        except OSError:
            continue
    return None


def _rel_if_inside(root: Path, raw_path, *, dir_fd: int | None = None) -> str | None:
    if isinstance(raw_path, int):
        return None
    try:
        path = Path(os.fspath(raw_path))
        if dir_fd is not None and not path.is_absolute():
            base = _dir_for_fd(root, dir_fd)
            if base is None:
                return None
            resolved = (base / path).resolve()
        else:
            resolved = path.resolve()
        return resolved.relative_to(root).as_posix()
    except (OSError, TypeError, ValueError):
        return None


def _record_fs_ops_and_flushes(root: Path, work_fn):
    """Record every replace, rename, mkdir, unlink, rmdir, and fsync inside ``root``."""
    root = root.resolve()
    orig_replace = os.replace
    orig_rename = os.rename
    orig_unlink = os.unlink
    orig_mkdir = os.mkdir
    orig_path_mkdir = Path.mkdir
    orig_rmdir = os.rmdir
    orig_fsync = os.fsync
    orig_move_excl = sup.move_source_upload_exclusively
    orig_exchange = sup.exchange_source_upload_names

    ops: list[dict] = []
    step_snaps: list[dict[str, bytes | None]] = []
    initial_snap = _snapshot_tree(root)

    def _record(kind: str, rel: str, extra: dict | None = None):
        op = {"index": len(ops) + 1, "kind": kind, "path": rel, **(extra or {})}
        ops.append(op)
        step_snaps.append(_snapshot_tree(root))

    def hooked_replace(src, dst, *args, **kwargs):
        src_fd = kwargs.get("src_dir_fd")
        dst_fd = kwargs.get("dst_dir_fd")
        src_rel = _rel_if_inside(root, src, dir_fd=src_fd)
        dst_rel = _rel_if_inside(root, dst, dir_fd=dst_fd)
        res = orig_replace(src, dst, *args, **kwargs)
        if dst_rel is not None:
            _record("replace", dst_rel, {"src": src_rel})
        return res

    def hooked_rename(src, dst, *args, **kwargs):
        src_fd = kwargs.get("src_dir_fd")
        dst_fd = kwargs.get("dst_dir_fd")
        src_rel = _rel_if_inside(root, src, dir_fd=src_fd)
        dst_rel = _rel_if_inside(root, dst, dir_fd=dst_fd)
        res = orig_rename(src, dst, *args, **kwargs)
        if dst_rel is not None:
            _record("rename", dst_rel, {"src": src_rel})
        return res

    def hooked_move_excl(src, dst, *, source_dir_fd=None, destination_dir_fd=None):
        src_rel = _rel_if_inside(root, src, dir_fd=source_dir_fd)
        dst_rel = _rel_if_inside(root, dst, dir_fd=destination_dir_fd)
        res = orig_move_excl(src, dst, source_dir_fd=source_dir_fd, destination_dir_fd=destination_dir_fd)
        if dst_rel is not None:
            _record("replace", dst_rel, {"src": src_rel})
        return res

    def hooked_exchange(src, dst, *, source_dir_fd=None, destination_dir_fd=None):
        src_rel = _rel_if_inside(root, src, dir_fd=source_dir_fd)
        dst_rel = _rel_if_inside(root, dst, dir_fd=destination_dir_fd)
        res = orig_exchange(src, dst, source_dir_fd=source_dir_fd, destination_dir_fd=destination_dir_fd)
        if dst_rel is not None or src_rel is not None:
            _record("exchange", dst_rel or src_rel, {"src": src_rel})
        return res

    def hooked_unlink(path, *args, **kwargs):
        rel = _rel_if_inside(root, path, dir_fd=kwargs.get("dir_fd"))
        res = orig_unlink(path, *args, **kwargs)
        if rel is not None:
            _record("unlink", rel)
        return res

    def hooked_mkdir(path, *args, **kwargs):
        rel = _rel_if_inside(root, path, dir_fd=kwargs.get("dir_fd"))
        res = orig_mkdir(path, *args, **kwargs)
        if rel is not None:
            _record("mkdir", rel)
        return res

    def hooked_path_mkdir(self_path, *args, **kwargs):
        res = orig_path_mkdir(self_path, *args, **kwargs)
        rel = _rel_if_inside(root, self_path)
        if rel is not None:
            _record("mkdir", rel)
        return res

    def hooked_rmdir(path, *args, **kwargs):
        rel = _rel_if_inside(root, path, dir_fd=kwargs.get("dir_fd"))
        res = orig_rmdir(path, *args, **kwargs)
        if rel is not None:
            _record("rmdir", rel)
        return res

    def hooked_fsync(fd):
        res = orig_fsync(fd)
        info = os.fstat(fd)  # a closed descriptor's number is used again, so ask the file itself
        for path in (root, *root.rglob("*")):
            try:
                if os.path.samestat(info, path.stat()):
                    _record("fsync_dir" if path.is_dir() else "fsync_file", path.relative_to(root).as_posix())
                    break
            except OSError:
                continue
        return res

    patched_dir_fd = set(os.supports_dir_fd)
    for orig_fn, hooked_fn in (
        (orig_replace, hooked_replace),
        (orig_rename, hooked_rename),
        (orig_unlink, hooked_unlink),
        (orig_mkdir, hooked_mkdir),
        (orig_rmdir, hooked_rmdir),
    ):
        if orig_fn in patched_dir_fd:
            patched_dir_fd.add(hooked_fn)

    with (
        patch.object(os, "replace", hooked_replace),
        patch.object(os, "rename", hooked_rename),
        patch.object(os, "unlink", hooked_unlink),
        patch.object(os, "mkdir", hooked_mkdir),
        patch.object(Path, "mkdir", hooked_path_mkdir),
        patch.object(os, "rmdir", hooked_rmdir),
        patch.object(os, "fsync", hooked_fsync),
        patch.object(os, "supports_dir_fd", patched_dir_fd),
        patch.object(sup, "move_source_upload_exclusively", hooked_move_excl),
        patch.object(sup, "exchange_source_upload_names", hooked_exchange),
    ):
        work_fn()

    return {"initial_snap": initial_snap, "ops": ops, "step_snaps": step_snaps, "final_snap": _snapshot_tree(root)}


def _find_unflushed_files(trace: dict) -> list[str]:
    """Files whose last bytes a power cut can lose: replaced before their own flush, or never flushed after a write."""
    durable = {rel: data for rel, data in trace["initial_snap"].items() if data is not None}
    bad: list[str] = []
    for op, snap in zip(trace["ops"], trace["step_snaps"], strict=True):
        rel = op["path"]
        if op["kind"] == "fsync_file":
            durable[rel] = snap[rel]
        elif op["kind"] in ("replace", "rename") and rel in snap:
            durable[rel] = durable.pop(op["src"], None)
            if durable[rel] != snap[rel]:
                bad.append(f"{rel} was replaced before the new file was flushed")
        elif op["kind"] == "exchange":
            src = op["src"]
            d_src, d_dst = durable.get(src), durable.get(rel)
            if d_src is None:
                durable.pop(rel, None)
            else:
                durable[rel] = d_src
            if d_dst is None:
                durable.pop(src, None)
            else:
                durable[src] = d_dst
            if rel in snap and snap[rel] is not None and durable.get(rel) != snap[rel]:
                bad.append(f"{rel} was exchanged before the new file was flushed")
            if src in snap and snap[src] is not None and durable.get(src) != snap[src]:
                bad.append(f"{src} was exchanged before the new file was flushed")
        elif op["kind"] == "unlink":
            durable.pop(rel, None)
    return bad + [f"{rel} was not flushed after its last write" for rel, data in trace["final_snap"].items()
                  if data is not None and durable.get(rel) != data]


def _find_unflushed_dir_pairs(ops: list[dict]) -> list[tuple[dict, dict]]:
    """Find (earlier_dir_op, later_dir_op) in the same parent dir with no intervening fsync_dir."""
    dir_mut_kinds = {"mkdir", "replace", "rename", "unlink", "rmdir", "end"}
    unflushed: list[dict] = []
    pairs: list[tuple[dict, dict]] = []
    # A change in a folder that is not flushed when the save returns is lost too.
    ends = [{"kind": "end", "path": f"{folder}/end of the save"} for folder in sorted({Path(op["path"]).parent.as_posix() for op in ops})]
    for op in [*ops, *ends]:
        kind = op["kind"]
        rel = op["path"]
        parent = Path(rel).parent.as_posix()
        if kind == "fsync_dir":
            unflushed = [u for u in unflushed if Path(u["path"]).parent.as_posix() != rel]
        elif kind in dir_mut_kinds:
            for prev in unflushed:
                if Path(prev["path"]).parent.as_posix() == parent:
                    pairs.append((prev, op))
            unflushed.append(op)
    return pairs


def _flip_one_byte(raw: bytes, pos_frac: float, xor_val: int) -> bytes:
    idx = min(len(raw) - 1, int(pos_frac * len(raw)))
    out = bytearray(raw)
    out[idx] ^= xor_val
    return bytes(out)


def _truncate(raw: bytes, pos_frac: float) -> bytes:
    cut = max(1, min(len(raw) - 1, int(pos_frac * len(raw))))
    return raw[:cut]


def _build_synthetic_book(paragraphs: list[tuple[str, str, str]]) -> str:
    parts = []
    for idx, (speaker, verb, line) in enumerate(paragraphs):
        parts.append(f'{speaker.title()} paused near pillar {idx + 1}. "{line}" {verb} {speaker.title()}.')
    return "\n\n".join(parts)


def _make_external_fake_client(call_log_path: Path, *, stop_after_calls: int | None = None):
    def _record_external(pass_kind: str, key: str):
        rec = json.dumps({"pass": pass_kind, "key": key}) + "\n"
        with call_log_path.open("a", encoding="utf-8") as fh:
            fh.write(rec)
            fh.flush()

    def _external_count() -> int:
        if not call_log_path.exists():
            return 0
        return len(call_log_path.read_text(encoding="utf-8").splitlines())

    def _infer_speaker(text: str, prompt_text: str) -> str:
        for sp in SPEAKERS_POOL:
            if sp.title() in text or sp in text:
                return sp
        idx = prompt_text.find(text)
        if idx >= 0:
            window = prompt_text[max(0, idx - 120): idx + len(text) + 120]
            for sp in SPEAKERS_POOL:
                if sp.title() in window or sp in window:
                    return sp
        return SPEAKERS_POOL[0]

    def create(**kwargs):
        messages = kwargs.get("messages", [])
        user = messages[-1]["content"] if messages else ""
        batch_match = re.search(r'\[\{"n":', user)
        if batch_match:
            rows = json.JSONDecoder().raw_decode(user[batch_match.start():])[0]
            is_attribute = "type" in rows[0]
            pass_kind = "attribute" if is_attribute else "instruct"
            part_key = hashlib.sha256(
                json.dumps([(r.get("n"), r.get("text")) for r in rows], sort_keys=True).encode()
            ).hexdigest()[:16]
            if is_attribute:
                payload = [
                    {
                        "n": row["n"],
                        "head": " ".join(row["text"].split()[:3]),
                        "speaker": "NARRATOR" if row["type"] != "SPOKEN" else _infer_speaker(row["text"], user),
                    }
                    for row in rows
                ]
            else:
                payload = [
                    {
                        "n": row["n"],
                        "head": " ".join(row["text"].split()[:3]),
                        "instruct": f"Steady tone for item {row['n']}.",
                    }
                    for row in rows
                ]
        else:
            pass_kind = "segment"
            m = re.search(r"SOURCE TEXT:\s*(.*)", user, re.DOTALL)
            chunk = m.group(1).strip() if m else user.strip()
            if "\n\nReturn " in chunk:
                chunk = chunk.split("\n\nReturn ", 1)[0].strip()
            part_key = hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16]
            regions = [
                {"type": row["type"], "text": row["text"]}
                for row in split_outer_quote_regions(chunk)
                if row.get("text", "").strip()
            ]
            payload = regions if regions else [{"type": "NARRATOR", "text": chunk}]

        _record_external(pass_kind, part_key)
        if stop_after_calls is not None and _external_count() >= stop_after_calls:
            raise _SimulatedAppStop(stop_after_calls)

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), finish_reason="stop")],
            usage=None,
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _run_three_pass_isolated(output_path: str, source: str, call_log: Path, stop_after_calls: int | None):
    client = _make_external_fake_client(call_log, stop_after_calls=stop_after_calls)
    params = LLMGenParams(max_tokens=500, segmentation="llm", structured_output="off")
    # The reply log has a fixed place in the checkout, not in the data folder.
    with (
        contextlib.redirect_stdout(io.StringIO()),
        patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=f"{output_path}.responses.log"),
    ):
        try:
            return True, tp.run_three_pass(
                client, "fixture", source, params, 90,
                output_path=output_path,
                attribute_batch_size=3,
            )
        except _SimulatedAppStop:
            return False, None


def _read_external_calls(call_log: Path) -> list[dict]:
    if not call_log.exists():
        return []
    return [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines() if line.strip()]


class BookSaveRecoveryMachine(RuleBasedStateMachine):
    """If this breaks, a crash during a book save or during recovery leaves mixed files from two books on disk.

    Promise: app/book_state_transaction.py (`ensure_book_state`, `apply_book_state_locked`, `recover_book_state_locked`).
    """

    def __init__(self):
        super().__init__()
        self.tmp = tempfile.TemporaryDirectory(prefix="aa2-rules-booksave-")
        self.root = Path(self.tmp.name).resolve()
        self.expected: dict[str, bytes] = {"state.json": b'{"v":0}', "sub/keep.json": b"1"}
        _write_book_files(self.root, self.expected)
        self.pending_old: dict[str, bytes] | None = None
        self.pending_new: dict[str, bytes] | None = None

    def teardown(self):
        self.tmp.cleanup()

    @precondition(lambda self: self.pending_old is None)
    @rule(
        repl_keys=st.lists(st.sampled_from(BOOK_NAMES), min_size=1, max_size=3, unique=True),
        rem_keys=st.lists(st.sampled_from(BOOK_NAMES), max_size=2, unique=True),
        payload=st.binary(min_size=1, max_size=32),
        fail_step=st.none() | st.integers(min_value=1, max_value=12),
    )
    def save_and_maybe_crash(self, repl_keys, rem_keys, payload, fail_step):
        removals = [k for k in rem_keys if k not in repl_keys]
        replacements = {k: payload + k.encode() for k in repl_keys}
        old_state = dict(self.expected)
        new_state = {k: v for k, v in old_state.items() if k not in removals}
        new_state.update(replacements)

        orig_fsync = os.fsync
        calls = 0

        def crashing_fsync(fd):
            nonlocal calls
            res = orig_fsync(fd)
            calls += 1
            if fail_step is not None and calls == fail_step:
                raise _SimulatedAppStop(calls)
            return res

        stopped = False
        try:
            with patch("os.fsync", side_effect=crashing_fsync):
                with bst.ensure_book_state(self.root):
                    bst.apply_book_state_locked(self.root, replacements, removals)
        except _SimulatedAppStop:
            stopped = True

        if not stopped:
            actual, markers = _read_book_files(self.root)
            assert not markers, f"Markers remained after completed save: {markers}"
            assert actual == new_state, f"Completed save mismatched: {actual} != {new_state}"
            self.expected = actual
        else:
            self.pending_old = old_state
            self.pending_new = new_state

    @precondition(lambda self: self.pending_old is not None)
    @rule(fail_step=st.integers(min_value=1, max_value=4))
    def crash_during_recovery(self, fail_step):
        orig_fsync = os.fsync
        calls = 0

        def crashing_fsync(fd):
            nonlocal calls
            res = orig_fsync(fd)
            calls += 1
            if calls == fail_step:
                raise _SimulatedAppStop(calls)
            return res

        try:
            with patch("os.fsync", side_effect=crashing_fsync):
                with bst.ensure_book_state(self.root):
                    pass
        except _SimulatedAppStop:
            return
        # Recovery completed before fail_step was reached
        actual, markers = _read_book_files(self.root)
        assert not markers, f"Markers left after recovery: {markers}"
        assert actual in (self.pending_old, self.pending_new)
        self.expected = actual
        self.pending_old = None
        self.pending_new = None

    @precondition(lambda self: self.pending_old is not None)
    @rule()
    def finish_recovery(self):
        with bst.ensure_book_state(self.root):
            pass
        actual, markers = _read_book_files(self.root)
        assert not markers, f"Markers left after recovery: {markers}"
        assert actual in (self.pending_old, self.pending_new), (
            f"Mixed book state after crash+recovery: actual={actual}"
        )
        self.expected = actual
        self.pending_old = None
        self.pending_new = None


class TestBookSaveRecoveryMachine(BookSaveRecoveryMachine.TestCase):
    """Stateful Rule 1 & 2 machine exposed directly for CI and nightly discovery."""

    settings = stateful_settings(ci_examples=6, step_count=12)


class SavingAndResumeRuleTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        """Every @given property test in this module stays on the shared CI profile."""
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 10)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(
        old_val=st.integers(1, 500),
        new_val=st.integers(501, 1000),
        step_frac=st.floats(min_value=0.0, max_value=0.999),
    )
    def test_r1_atomic_json_write_every_step_is_old_or_new(self, old_val, new_val, step_frac):
        """If this breaks, stopping mid-save leaves a torn JSON file instead of the old or new saved state.

        Promise: app/utils.py (`atomic_json_write`).
        """
        old = {"v": old_val}
        new = {"v": new_val}
        with tempfile.TemporaryDirectory(prefix="aa2-r1-ajw-") as d:
            root = Path(d).resolve()
            (root / "target.json").write_text(json.dumps(old), encoding="utf-8")
            trace = _record_fs_ops_and_flushes(
                root,
                lambda: utils.atomic_json_write(new, str(root / "target.json"), allow_nonatomic_fallback=False),
            )
            self.assertGreaterEqual(len(trace["step_snaps"]), 1)
            snap_idx = min(len(trace["step_snaps"]) - 1, int(step_frac * len(trace["step_snaps"])))
            _restore_tree(root, trace["step_snaps"][snap_idx])
            got = json.loads((root / "target.json").read_text(encoding="utf-8"))
            self.assertIn(got, (old, new))

    @given(
        status1=st.sampled_from(("done", "error", "generating")),
        status2=st.sampled_from(("done", "error", "pending")),
        step_frac=st.floats(min_value=0.0, max_value=0.999),
    )
    def test_r1_chunk_status_journal_every_step_recovers_cleanly(self, status1, status2, step_frac):
        """If this breaks, stopping during a render status update or compaction corrupts chunk progress.

        Promise: app/chunk_status_journal.py (`ChunkStatusJournal.apply_update`, `ChunkStatusJournal.save_compacted`, `ChunkStatusJournal.get_rows`).
        """
        rows0 = [{"uid": "u1", "text": "alpha", "status": "pending"}]
        rows1 = [{"uid": "u1", "text": "alpha", "status": status1}]
        rows2 = [{"uid": "u1", "text": "alpha", "status": status2}]
        book = {"active_book_id": "b1", "book_generation": "g1"}
        with tempfile.TemporaryDirectory(prefix="aa2-r1-csj-") as d:
            root = Path(d).resolve()
            chunks_path = root / "chunks.json"
            chunks_path.write_text(json.dumps(rows0), encoding="utf-8")

            def work():
                journal = ChunkStatusJournal(chunks_path, book)
                journal.apply_update("u1", {"status": status1})
                journal.save_compacted(rows2)

            trace = _record_fs_ops_and_flushes(root, work)
            self.assertGreaterEqual(len(trace["step_snaps"]), 1)
            snap_idx = min(len(trace["step_snaps"]) - 1, int(step_frac * len(trace["step_snaps"])))
            _restore_tree(root, trace["step_snaps"][snap_idx])
            recovered = ChunkStatusJournal(chunks_path, book)
            self.assertIn(recovered.get_rows(), (rows0, rows1, rows2))
            recovered.ensure_writable()

    @known_bug('not found in')  # Open bug #3937: process death between the two replaces in atomic_json_write_pair leaves mixed pair
    @given(word_a=st.sampled_from(WORDS), word_b=st.sampled_from(WORDS))
    @example("harbor", "lantern")
    def test_r1_atomic_json_write_pair_crash_leaves_consistent_pair_issue_3937(self, word_a, word_b):
        """If this breaks, a crash while applying a cast saves the new voice for the book without updating the cast library (#3937).

        Promise: app/utils.py (`atomic_json_write_pair`).
        """
        old1, old2 = {"voice": f"old_{word_a}"}, {"cast": f"old_{word_b}"}
        new1, new2 = {"voice": f"new_{word_a}"}, {"cast": f"new_{word_b}"}
        with tempfile.TemporaryDirectory(prefix="aa2-r1-pair-") as d:
            root = Path(d).resolve()
            p1, p2 = root / "voice_config.json", root / "voice_library.json"
            p1.write_text(json.dumps(old1), encoding="utf-8")
            p2.write_text(json.dumps(old2), encoding="utf-8")
            trace = _record_fs_ops_and_flushes(
                root,
                lambda: utils.atomic_json_write_pair(new1, str(p1), new2, str(p2)),
            )
            replace_indices = [
                i for i, op in enumerate(trace["ops"])
                if op["kind"] == "replace" and op["path"] in ("voice_config.json", "voice_library.json")
            ]
            self.assertEqual(2, len(replace_indices))
            # Snapshot right after the first os.replace (identical to SIGKILL/os._exit there)
            _restore_tree(root, trace["step_snaps"][replace_indices[0]])
            g1 = json.loads(p1.read_text(encoding="utf-8"))
            g2 = json.loads(p2.read_text(encoding="utf-8"))
            self.assertIn((g1, g2), ((old1, old2), (new1, new2)))

    def test_r3_atomic_json_write_and_chunk_status_journal_flush_in_order(self):
        """If this breaks, a power cut can reorder unflushed directory writes and corrupt chunks or saved JSON.

        Promise: app/utils.py (`atomic_json_write`); app/chunk_status_journal.py (`ChunkStatusJournal.apply_update`, `ChunkStatusJournal.save_compacted`).
        """
        with tempfile.TemporaryDirectory(prefix="aa2-r3-clean-") as d:
            root = Path(d).resolve()
            (root / "f.json").write_text('{"v": 1}', encoding="utf-8")
            trace_ajw = _record_fs_ops_and_flushes(
                root,
                lambda: utils.atomic_json_write({"v": 2}, str(root / "f.json"), allow_nonatomic_fallback=False),
            )
            book = {"active_book_id": "b1", "book_generation": "g1"}
            (root / "chunks.json").write_text(json.dumps([{"uid": "u1", "text": "one", "status": "pending"}]), encoding="utf-8")

            def work():
                journal = ChunkStatusJournal(root / "chunks.json", book)
                journal.apply_update("u1", {"status": "done"})
                journal.save_compacted([{"uid": "u1", "text": "one", "status": "done"}])

            trace_csj = _record_fs_ops_and_flushes(root, work)

            def append_only():
                ChunkStatusJournal(root / "chunks.json", book).apply_update("u1", {"status": "error"})

            for trace in (trace_ajw, trace_csj, _record_fs_ops_and_flushes(root, append_only)):
                self.assertEqual([], _find_unflushed_files(trace))
                if sys.platform != "win32":  # Windows can't flush a folder
                    self.assertEqual([], _find_unflushed_dir_pairs(trace["ops"]))

    def test_r3_book_state_transaction_flushes_journal_and_files(self):
        """If this breaks, a power cut during a book switch can lose an unflushed book journal or staged file.

        Promise: app/book_state_transaction.py (`apply_book_state_locked`, `_write_book_journal`).
        """
        with tempfile.TemporaryDirectory(prefix="aa2-r3-bst-") as d:
            root = Path(d).resolve()
            (root / "state.json").write_bytes(b'{"v": 0}')

            def work():
                with bst.ensure_book_state(root):
                    bst.apply_book_state_locked(root, {"state.json": b'{"v": 1}'}, [])

            trace = _record_fs_ops_and_flushes(root, work)
            self.assertEqual([], _find_unflushed_files(trace))
            published = [i for i, op in enumerate(trace["ops"]) if op["kind"] in ("replace", "rename") and op["path"] == bst.JOURNAL]
            self.assertTrue(published, "Expected journal publication to be traced")
            for i in published if sys.platform != "win32" else ():  # Windows can't flush a folder
                after = trace["ops"][i + 1]
                self.assertEqual(("fsync_dir", "."), (after["kind"], after["path"]), "the journal's name is flushed before the next change")

    @known_bug('Unflushed mkdir before header replace')  # Open bug #3937: GenerationCheckpointDeltas mkdir not fsynced before header os.replace
    @given(word=st.sampled_from(WORDS))
    @example("harbor")
    def test_r3_checkpoint_deltas_syncs_parent_after_mkdir_issue_3937(self, word):
        """If this breaks, a power cut after the first three-pass checkpoint save can lose the shard folder and brick resume (#3937).

        Promise: app/generation_checkpoint_deltas.py (`GenerationCheckpointDeltas.save_checkpoint`).
        """
        s1 = {"stage": "attribute", "named": [{"speaker": "NARRATOR", "text": word}]}
        with tempfile.TemporaryDirectory(prefix="aa2-r3-del-") as d:
            root = Path(d).resolve()
            trace = _record_fs_ops_and_flushes(
                root,
                lambda: GenerationCheckpointDeltas(root / "cp.json").save_checkpoint(s1),
            )
            bad = [
                (a, b) for a, b in _find_unflushed_dir_pairs(trace["ops"])
                if a["kind"] == "mkdir" and b["path"] == "cp.json"
            ]
            self.assertEqual([], bad, f"Unflushed mkdir before header replace: {bad}")

    @known_bug('Unflushed mkdir before header replace')  # Open bug #3937: GenerationCheckpointShards mkdir not fsynced before header os.replace
    @given(word=st.sampled_from(WORDS))
    @example("lantern")
    def test_r3_checkpoint_shards_syncs_parent_after_mkdir_issue_3937(self, word):
        """If this breaks, a power cut after the first single-pass checkpoint save can lose the shard folder and brick resume (#3937).

        Promise: app/generation_checkpoint_shards.py (`GenerationCheckpointShards.save_chunks`).
        """
        fp = {"chunk_sha256": ["h0"]}
        c0 = {"entries": [{"text": word}], "source_sha256": "h0", "quality": {"passed": True}}
        with tempfile.TemporaryDirectory(prefix="aa2-r3-sh-") as d:
            root = Path(d).resolve()
            trace = _record_fs_ops_and_flushes(
                root,
                lambda: GenerationCheckpointShards(root / "cp.json", fp).save_chunks([c0]),
            )
            bad = [
                (a, b) for a, b in _find_unflushed_dir_pairs(trace["ops"])
                if a["kind"] == "mkdir" and b["path"] == "cp.json"
            ]
            self.assertEqual([], bad, f"Unflushed mkdir before header replace: {bad}")

    def test_r4_concurrent_writers_and_readers_never_corrupt(self):
        """If this breaks, two concurrent saves or a background status poll reads torn JSON or drops updates.

        Promise: app/utils.py (`file_lock`, `atomic_json_write`); app/generation_checkpoint_deltas.py (`GenerationCheckpointDeltas`, `load_generation_delta_checkpoint`).
        """
        with tempfile.TemporaryDirectory(prefix="aa2-r4-conc-") as d:
            root = Path(d).resolve()
            target = root / "counter.json"
            target.write_text(json.dumps({"count": 0}), encoding="utf-8")
            errors: list[BaseException] = []

            def bump():
                try:
                    for _ in range(15):
                        with utils.file_lock(str(target)):
                            data = json.loads(target.read_text(encoding="utf-8"))
                            data["count"] += 1
                            utils.atomic_json_write(data, str(target), allow_nonatomic_fallback=False)
                except (OSError, ValueError, AssertionError, RuntimeError) as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=bump)
            t2 = threading.Thread(target=bump)
            t1.start()
            t2.start()
            t1.join(timeout=30)
            t2.join(timeout=30)
            self.assertEqual([], errors)
            self.assertEqual(30, json.loads(target.read_text(encoding="utf-8"))["count"])

            # Concurrent delta checkpoint writer + reader
            cp_path = root / "delta.json"
            writer = GenerationCheckpointDeltas(cp_path)
            writer.save_checkpoint({"stage": "segment", "named": [None, None]})
            stop_reading = threading.Event()

            def reader():
                reads = 0
                while not reads or not stop_reading.is_set():
                    snap = load_generation_delta_checkpoint(cp_path)
                    self.assertIn("stage", snap)
                    reads += 1

            with ThreadPoolExecutor(1) as pool:
                reading = pool.submit(reader)
                try:
                    for step in range(1, 10):
                        writer.save_checkpoint({"stage": "attribute", "step": step, "named": [{"speaker": "A", "step": step}]})
                finally:
                    stop_reading.set()
                reading.result()  # raises whatever stopped the reader

    @given(
        paras=st.lists(
            st.tuples(
                st.sampled_from(SPEAKERS_POOL),
                st.sampled_from(REPORTING_VERBS),
                st.sampled_from(LINES_POOL),
            ),
            min_size=3,
            max_size=4,
        ),
        stop_fraction=st.floats(min_value=0.0, max_value=0.99),
    )
    def test_r5_three_pass_stop_and_resume_gives_same_book_and_no_double_pay(self, paras, stop_fraction):
        """If this breaks, resuming an interrupted script generation produces a different book or pays twice for finished parts.

        Promise: app/three_pass_generate.py (`run_three_pass`).
        """
        source = _build_synthetic_book(paras)
        with tempfile.TemporaryDirectory(prefix="aa2-r5-base-") as d_base:
            out_base = str(Path(d_base) / "book.json")
            log_base = Path(d_base) / "ext_base.jsonl"
            ok, baseline = _run_three_pass_isolated(out_base, source, log_base, None)
            self.assertTrue(ok)
            base_calls = _read_external_calls(log_base)
            self.assertEqual({"segment", "attribute", "instruct"}, {c["pass"] for c in base_calls})

        stop_at = max(1, min(len(base_calls), int(stop_fraction * len(base_calls)) + 1))
        with tempfile.TemporaryDirectory(prefix="aa2-r5-res-") as d_res:
            out_path = str(Path(d_res) / "book.json")
            log_path = Path(d_res) / "ext_res.jsonl"
            ok1, _ = _run_three_pass_isolated(out_path, source, log_path, stop_at)
            self.assertFalse(ok1)
            ok2, resumed = _run_three_pass_isolated(out_path, source, log_path, None)
            self.assertTrue(ok2)
            all_calls = _read_external_calls(log_path)

        self.assertEqual(baseline, resumed)
        self.assertLessEqual(len(all_calls), len(base_calls) + 1)
        extra_calls = Counter((c["pass"], c["key"]) for c in all_calls) - Counter(
            (c["pass"], c["key"]) for c in base_calls
        )
        self.assertLessEqual(sum(extra_calls.values()), 1, extra_calls)

    @given(
        paras=st.lists(
            st.tuples(
                st.sampled_from(SPEAKERS_POOL),
                st.sampled_from(REPORTING_VERBS),
                st.sampled_from(LINES_POOL),
            ),
            min_size=2,
            max_size=3,
        ),
        stop_fraction=st.floats(min_value=0.0, max_value=0.99),
    )
    def test_r5_single_pass_shard_checkpoint_resume_same_book(self, paras, stop_fraction):
        """If this breaks, resuming a single-pass script run loses earlier chunks or pays for finished chunks twice.

        Promise: app/generate_script.py (`main`, `load_generation_checkpoint`, `save_generation_checkpoint`).
        """
        source = _build_synthetic_book(paras)
        chunks = gs.split_into_chunks(source, max_size=90)
        self.assertGreaterEqual(len(chunks), 2)
        stop_chunk = max(1, min(len(chunks), int(stop_fraction * len(chunks)) + 1))

        def _make_single_pass_client(call_log: Path, stop_at: int | None):
            def _infer_speaker(text: str, full_chunk: str) -> str:
                for sp in SPEAKERS_POOL:
                    if sp.title() in text or sp in text:
                        return sp
                for sp in SPEAKERS_POOL:
                    if sp.title() in full_chunk or sp in full_chunk:
                        return sp
                return SPEAKERS_POOL[0]

            def create(**kwargs):
                messages = kwargs.get("messages", [])
                user = messages[-1]["content"] if messages else ""
                chunk_text = user.split("SOURCE:\n", 1)[-1].strip()
                key = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16]
                with call_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"chunk": key}) + "\n")
                    fh.flush()
                count = len(_read_external_calls(call_log))
                if stop_at is not None and count >= stop_at:
                    raise _SimulatedAppStop(stop_at)
                regions = [
                    r for r in split_outer_quote_regions(chunk_text)
                    if r.get("text", "").strip()
                ]
                payload = [
                    {
                        "speaker": "NARRATOR" if r["type"] != "SPOKEN" else _infer_speaker(r["text"], chunk_text),
                        "text": r["text"],
                        "instruct": "Neutral." if r["type"] != "SPOKEN" else "Steady.",
                    }
                    for r in regions
                ] or [{"speaker": "NARRATOR", "text": chunk_text, "instruct": "Neutral."}]
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), finish_reason="stop")],
                    usage=None,
                )

            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        def _run_main(run_dir: Path, output_path: Path, call_log: Path, stop_at: int | None):
            src_path = run_dir / "book.txt"
            src_path.write_text(source, encoding="utf-8")
            cfg = {
                "llm_mode": "local",
                "llm": {"base_url": "http://local", "api_key": "local", "model_name": "fixture", "structured_output": "off"},
                "generation": {"max_tokens": 500},
                "prompts": {"system_prompt": "Fixture.", "user_prompt": "{context}\nSOURCE:\n{chunk}"},
            }
            (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            client = _make_single_pass_client(call_log, stop_at)
            with (
                patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(run_dir)}),
                patch.object(sys, "argv", ["generate_script.py", str(src_path), "--output", str(output_path), "--chunk-size", "90"]),
                patch("attribution_adapter.check_adapter", return_value=(True, "ok")),
                patch.object(gs, "ensure_ideal_settings", return_value=(False, {"context_length": 32768, "parallel": 1}, "ok")),
                patch.object(gs, "make_run_client", return_value=client),
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', side_effect=lambda name="llm_responses.log": str(run_dir / name)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    gs.main()
                    return True, json.loads(output_path.read_text(encoding="utf-8"))
                except _SimulatedAppStop:
                    return False, None

        with tempfile.TemporaryDirectory(prefix="aa2-r5-sp-") as d:
            base_dir = Path(d) / "base"
            res_dir = Path(d) / "res"
            base_dir.mkdir()
            res_dir.mkdir()
            base_log = base_dir / "base.jsonl"
            ok_b, base_book = _run_main(base_dir, base_dir / "book.json", base_log, None)
            self.assertTrue(ok_b)
            base_calls = _read_external_calls(base_log)

            res_out = res_dir / "book.json"
            res_log = res_dir / "res.jsonl"
            ok1, _ = _run_main(res_dir, res_out, res_log, stop_chunk)
            self.assertFalse(ok1)
            ok2, resumed_book = _run_main(res_dir, res_out, res_log, None)
            self.assertTrue(ok2)
            all_calls = _read_external_calls(res_log)
        self.assertEqual(base_book, resumed_book)
        self.assertEqual(len(base_calls) + 1, len(all_calls))

    @given(words=st.lists(st.sampled_from(WORDS), min_size=2, max_size=4))
    def test_r5_checkpoint_shards_appends_in_place_without_new_folder(self, words):
        """If this breaks, incremental single-pass checkpoint saves write a brand-new shard folder on every chunk.

        Promise: app/generation_checkpoint_shards.py (`GenerationCheckpointShards.save_chunks`).
        """
        fp = {"chunk_sha256": [hashlib.sha256(w.encode("utf-8")).hexdigest() for w in words]}
        chunks = [
            {"entries": [{"speaker": "CLARA", "text": f"{w}."}], "source_sha256": h, "quality": {"passed": True}}
            for w, h in zip(words, fp["chunk_sha256"], strict=True)
        ]
        with tempfile.TemporaryDirectory(prefix="aa2-r5-shapp-") as d:
            root = Path(d).resolve()
            cp = root / "cp.json"
            writer = GenerationCheckpointShards(cp, fp)
            writer.save_chunks(chunks[:1])
            first_dir = writer.directory
            self.assertIsNotNone(first_dir)
            for count in range(2, len(chunks) + 1):
                writer.save_chunks(chunks[:count])
                self.assertEqual(first_dir, writer.directory)
            self.assertEqual(1, len(list(root.glob("cp.json.parts-*"))))
            self.assertEqual(chunks, load_generation_shard_checkpoint(cp)["accepted_chunks"])

    @given(
        mode=st.sampled_from(("empty", "truncate", "flip")),
        pos_frac=st.floats(min_value=0.0, max_value=0.999),
        xor_val=st.integers(min_value=1, max_value=255),
    )
    def test_r6_damaged_book_journal_refuses_cleanly_preserving_book(self, mode, pos_frac, xor_val):
        """If this breaks, a damaged book-switch journal wipes the user's saved book or crashes with an unhandled error.

        Promise: app/book_state_transaction.py (`ensure_book_state`); app/book_state_recovery.py (`run`).
        """
        with tempfile.TemporaryDirectory(prefix="aa2-r6-bj-") as d:
            root = Path(d).resolve()
            (root / "state.json").write_bytes(b'{"book":"precious"}')
            valid_journal = json.dumps({
                "version": 4,
                "phase": "publishing",
                "workspace": ".book-switch-0123456789abcdef0123456789abcdef",
                "workspace_identity": [1, 2],
                "entries": [{
                    "name": "state.json",
                    "existed": True,
                    "old_sha256": hashlib.sha256(b'{"book":"precious"}').hexdigest(),
                    "new_sha256": hashlib.sha256(b'{"book":"new"}').hexdigest(),
                }],
            }).encode("utf-8")
            if mode == "empty":
                damaged = b""
            elif mode == "truncate":
                damaged = _truncate(valid_journal, pos_frac)
            else:
                damaged = _flip_one_byte(valid_journal, pos_frac, xor_val)
            jpath = root / bst.JOURNAL
            jpath.write_bytes(damaged)
            try:
                with bst.ensure_book_state(root):
                    pass
                self.assertEqual((root / "state.json").read_bytes(), b'{"book":"precious"}')
            except (ValueError, bst.BookTransactionError, bst.BookJournalMigrationRequired) as exc:
                self.assertTrue(str(exc))
                self.assertEqual(jpath.read_bytes(), damaged)
                self.assertEqual((root / "state.json").read_bytes(), b'{"book":"precious"}')
                args = bsr._get_parser().parse_args(["--data-dir", str(root), "inspect"])
                code, msg, _ = bsr.run(args)
                self.assertIn(code, (bsr.EXIT_REFUSED, bsr.EXIT_MIGRATION, bsr.EXIT_OK))
                self.assertTrue(msg)

    @given(
        target=st.sampled_from(("header", "delta")),
        mode=st.sampled_from(("empty", "truncate", "flip")),
        pos_frac=st.floats(min_value=0.0, max_value=0.999),
        xor_val=st.integers(min_value=1, max_value=255),
    )
    @example(target="header", mode="flip", pos_frac=0.03, xor_val=1)
    def test_r6_damaged_checkpoint_deltas_never_silently_corrupts(self, target, mode, pos_frac, xor_val):
        """If this breaks, a corrupted three-pass checkpoint loads garbled progress instead of refusing on load or resume.

        Promise: app/generation_checkpoint_deltas.py (`load_generation_delta_checkpoint`); app/three_pass_generate.py (`validate_checkpoint_fingerprint`).
        """
        s0 = {"stage": "segment", "segmented": [{"type": "NARRATOR", "text": "Hello world."}], "named": [None]}
        s1 = {
            "stage": "attribute",
            "segmented": [{"type": "NARRATOR", "text": "Hello world."}],
            "named": [{"speaker": "NARRATOR", "text": "Hello world."}],
        }
        with tempfile.TemporaryDirectory(prefix="aa2-r6-del-") as d:
            p = Path(d) / "cp.json"
            w = GenerationCheckpointDeltas(p)
            w.save_checkpoint(s0)
            w.save_checkpoint(s1)
            victim = p if target == "header" else (w.directory / "00000000.json")
            raw = victim.read_bytes()
            if mode == "empty":
                damaged = b""
            elif mode == "truncate":
                damaged = _truncate(raw, pos_frac)
            else:
                damaged = _flip_one_byte(raw, pos_frac, xor_val)
            victim.write_bytes(damaged)
            try:
                got = load_generation_delta_checkpoint(p)
                if target == "header" and got == json.loads(damaged):
                    # Without its storage mark the header reads as an old plain checkpoint. It holds no progress, and
                    # the resume refuses it because it has no run fingerprint.
                    self.assertFalse({"stage", "segmented", "named"} & set(got), got)
                    with self.assertRaises(ValueError):
                        tp.validate_checkpoint_fingerprint(got.get("fingerprint"), str(p))
                else:
                    self.assertEqual(got, s1)
            except ValueError as exc:
                self.assertTrue(str(exc))
                self.assertEqual(victim.read_bytes(), damaged)

    @given(
        mode=st.sampled_from(("empty", "truncate", "flip")),
        pos_frac=st.floats(min_value=0.0, max_value=0.999),
        xor_val=st.integers(min_value=1, max_value=255),
    )
    def test_r6_damaged_checkpoint_shard_body_never_silently_corrupts(self, mode, pos_frac, xor_val):
        """If this breaks, a damaged single-pass shard silently loads altered script lines into the book.

        Promise: app/generation_checkpoint_shards.py (`load_generation_shard_checkpoint`).
        """
        fp = {"chunk_sha256": ["a" * 64]}
        c0 = {"entries": [{"speaker": "CLARA", "text": "Hello."}], "source_sha256": "a" * 64, "quality": {"passed": True}}
        with tempfile.TemporaryDirectory(prefix="aa2-r6-sh-") as d:
            p = Path(d) / "cp.json"
            w = GenerationCheckpointShards(p, fp)
            w.save_chunks([c0])
            victim = w.directory / "00000000.json"
            raw = victim.read_bytes()
            if mode == "empty":
                damaged = b""
            elif mode == "truncate":
                damaged = _truncate(raw, pos_frac)
            else:
                damaged = _flip_one_byte(raw, pos_frac, xor_val)
            victim.write_bytes(damaged)
            try:
                got = load_generation_shard_checkpoint(p)
                self.assertEqual(got["accepted_chunks"], [c0])
            except ValueError as exc:
                self.assertTrue(str(exc))
                self.assertEqual(victim.read_bytes(), damaged)

    @known_bug('ValueError not raised')  # Open bug #3937: 1-byte flip in shard header fingerprint silently drops all saved chunks
    @given(xor_bit=st.sampled_from((1, 2, 4)))
    @example(1)
    def test_r6_shard_header_fingerprint_bitflip_refused_issue_3937(self, xor_bit):
        """If this breaks, one flipped byte in a single-pass checkpoint header silently drops all finished chunks (#3937).

        Promise: app/generation_checkpoint_shards.py (`load_generation_shard_checkpoint`).
        """
        fp = {"chunk_sha256": ["a" * 64]}
        c0 = {"entries": [{"speaker": "CLARA", "text": "Hello."}], "source_sha256": "a" * 64, "quality": {"passed": True}}
        with tempfile.TemporaryDirectory(prefix="aa2-r6-shh-") as d:
            p = Path(d) / "cp.json"
            w = GenerationCheckpointShards(p, fp)
            w.save_chunks([c0])
            raw = bytearray(p.read_bytes())
            pos = raw.index(b"aaaaaaaa")
            raw[pos] ^= xor_bit
            p.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                load_generation_shard_checkpoint(p)

    @given(pos_frac=st.floats(min_value=0.0, max_value=0.999))
    def test_r6_damaged_chunk_status_journal_preserves_committed_prefix(self, pos_frac):
        """If this breaks, a truncated render journal crashes or loses earlier completed lines instead of recovering cleanly.

        Promise: app/chunk_status_journal.py (`ChunkStatusJournal.get_rows`, `ChunkStatusJournal.apply_update`).
        """
        rows0 = [{"uid": "u1", "text": "alpha", "status": "pending"}, {"uid": "u2", "text": "beta", "status": "pending"}]
        rows1 = [{"uid": "u1", "text": "alpha", "status": "done"}, {"uid": "u2", "text": "beta", "status": "pending"}]
        rows2 = [{"uid": "u1", "text": "alpha", "status": "done"}, {"uid": "u2", "text": "beta", "status": "error"}]
        book = {"active_book_id": "b1", "book_generation": "g1"}
        # Truncating the journal keeps every completed update line and stays writable; truncating/emptying snapshot refuses.
        for target in ("snapshot", "journal"):
            with tempfile.TemporaryDirectory(prefix="aa2-r6-csj-") as d:
                p = Path(d) / "chunks.json"
                p.write_text(json.dumps(rows0), encoding="utf-8")
                m = ChunkStatusJournal(p, book)
                m.apply_update("u1", {"status": "done"})
                m.apply_update("u2", {"status": "error"})
                victim = p if target == "snapshot" else m.path
                damaged = b"" if pos_frac < 0.1 else _truncate(victim.read_bytes(), pos_frac)
                victim.write_bytes(damaged)
                if target == "snapshot" or damaged.count(b"\n") == 0:
                    with self.assertRaises(ValueError) as ctx:
                        ChunkStatusJournal(p, book).get_rows()
                    self.assertTrue(str(ctx.exception))
                    self.assertEqual(victim.read_bytes(), damaged)
                else:
                    # The first line names the book. Each whole line after it is one finished update.
                    got = ChunkStatusJournal(p, book).get_rows()
                    self.assertEqual((rows0, rows1, rows2)[damaged.count(b"\n") - 1], got)
                    ChunkStatusJournal(p, book).apply_update("u2", {"status": "generating"})
                    self.assertEqual("generating", ChunkStatusJournal(p, book).get_rows()[1]["status"], "The next update is lost")

    def test_r6_older_versions_load_or_refuse_clearly(self):
        """If this breaks, opening a book saved by an older version of the app silently drops data or crashes.

        Promise: app/book_state_transaction.py (`ensure_book_state`); app/generation_checkpoint_deltas.py (`load_generation_delta_checkpoint`); app/generation_checkpoint_shards.py (`load_generation_shard_checkpoint`); app/chunk_status_journal.py (`ChunkStatusJournal.get_rows`).
        """
        with tempfile.TemporaryDirectory(prefix="aa2-r6-old-") as d:
            root = Path(d)
            # Legacy v1 book journal requires explicit migration
            content = b'{"book":"v1"}'
            (root / "state.json").write_bytes(content)
            ws = root / (".book-switch-" + "a" * 32)
            ws.mkdir()
            (ws / "old-0").write_bytes(b'{"book":"old"}')
            v1 = {
                "version": 1,
                "phase": "committed",
                "workspace": ws.name,
                "entries": [{
                    "path": "state.json",
                    "existed": True,
                    "old_sha256": hashlib.sha256(b'{"book":"old"}').hexdigest(),
                    "new_sha256": hashlib.sha256(content).hexdigest(),
                }],
            }
            (root / bst.JOURNAL).write_text(json.dumps(v1), encoding="utf-8")
            with self.assertRaises(bst.BookJournalMigrationRequired):
                with bst.ensure_book_state(root):
                    pass

            # Legacy flat checkpoints load unchanged
            p_del = root / "del.json"
            legacy_del = {"stage": "attribute", "named": [{"speaker": "A", "text": "hi"}]}
            p_del.write_text(json.dumps(legacy_del), encoding="utf-8")
            self.assertEqual(load_generation_delta_checkpoint(p_del), legacy_del)

            p_sh = root / "sh.json"
            legacy_sh = {"fingerprint": {"chunk_sha256": ["h0"]}, "accepted_chunks": [{"entries": []}]}
            p_sh.write_text(json.dumps(legacy_sh), encoding="utf-8")
            self.assertEqual(load_generation_shard_checkpoint(p_sh), legacy_sh)

            # Unknown chunk status journal versions refuse clearly
            p_ch = root / "chunks.json"
            rows = [{"uid": "u1", "text": "x", "status": "pending"}]
            p_ch.write_text(json.dumps(rows), encoding="utf-8")
            sha = hashlib.sha256(p_ch.read_bytes()).hexdigest()
            book = {"active_book_id": "b1", "book_generation": "g1"}
            for ver in (0, 2):
                jpath = Path(str(p_ch) + ".status.jsonl")
                jpath.write_text(json.dumps({"version": ver, "book_identity": book, "snapshot_sha256": sha}) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    ChunkStatusJournal(p_ch, book).get_rows()

    @given(bad_value=st.one_of(st.integers(1, 999), st.lists(st.sampled_from(WORDS), min_size=1, max_size=2)))
    @example(42)
    def test_r6_find_nicknames_non_string_fields_do_not_crash_issue_3927(self, bad_value):
        """If this breaks, Find Nicknames crashes with AttributeError when a damaged script JSON has a number instead of text (#3927).

        Promise: app/find_nicknames.py (`_entry_speaker`, `_entry_text`).
        """
        sp = find_nicknames._entry_speaker({"speaker": bad_value, "text": "Hello."})
        tx = find_nicknames._entry_text({"speaker": "CLARA", "text": bad_value})
        self.assertIsInstance(sp, str)
        self.assertIsInstance(tx, str)


if __name__ == "__main__":
    unittest.main()
