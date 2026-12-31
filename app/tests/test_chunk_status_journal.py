"""Native durable replay, interruption and identity boundaries for chunk deltas."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

import adapter_publication
import chunk_status_journal as journal
import project_scope_files
from tests import hypothesis_profile  # noqa: F401 - activate the shared CI profile
from utils import file_lock


class ChunkStatusJournalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "chunks.json"
        self.rows = [{"uid": "one", "text": "first", "status": "pending"},
                     {"uid": "two", "text": "second", "status": "pending"}]
        self.path.write_text(json.dumps(self.rows))
        self.book = {"active_book_id": "book", "book_generation": "generation"}

    def manager(self):
        return journal.ChunkStatusJournal(self.path, self.book)

    def test_audio_references_follow_aliases_replay_and_compaction(self):
        manager = self.manager()
        manager.apply_update('one', {'audio_path': 'voicelines/one.wav', 'status': 'done'})
        manager.apply_update('two', {'audio_path': 'voicelines/./one.wav', 'status': 'error'})
        manager.apply_update('one', {'audio_path': None})
        self.assertTrue(manager.is_audio_path_referenced(str(self.path.parent / 'voicelines/one.wav')))
        reloaded = self.manager()
        self.assertTrue(reloaded.is_audio_path_referenced('voicelines/one.wav'))
        reloaded.save_compacted(reloaded.get_rows())
        self.assertTrue(manager.is_audio_path_referenced('voicelines/one.wav'))
        manager.apply_update('two', {'audio_path': None})
        self.assertFalse(manager.is_audio_path_referenced('voicelines/one.wav'))

    def test_a_null_counter_is_dropped_only_when_the_receipt_was_made_without_one(self):
        """#3924: a null of any other origin stays, so an unrelated save keeps that line's evidence."""
        from project import get_chunk_generation_inputs
        from synthesis_recovery_identity import get_recovery_digest
        line = {'uid': 'one', 'text': 'first', 'speaker': 'NARRATOR', 'instruct': '', 'status': 'done'}

        def make_proof(**counter):
            digest = get_recovery_digest(get_chunk_generation_inputs({**line, **counter}))
            return {'dependencies': {'inputs_sha256': digest}}

        without = {**line, 'take': None, 'take_publication': make_proof()}
        before = copy.deepcopy(without)
        saved = journal.ChunkStatusJournal.get_row_for_save(without)
        self.assertEqual(saved, {**line, 'take_publication': make_proof()})
        self.assertEqual(without, before)
        with_prior = {**without, '_prior_done': {'audio_revision': 'a' * 32}}
        self.assertEqual(journal.ChunkStatusJournal.get_row_for_save(with_prior), saved)
        already_absent = {**line, 'take_publication': make_proof()}
        self.assertIs(journal.ChunkStatusJournal.get_row_for_save(already_absent), already_absent)
        for proof in (None, make_proof(take=None), make_proof(take=0), {},
                      {'dependencies': None}, {'dependencies': 'damaged'}, 'damaged'):
            row = {**line, 'take': None, 'take_publication': proof}
            with self.subTest(proof=proof):
                self.assertEqual(journal.ChunkStatusJournal.get_row_for_save(row), row)
        for take in (0, 1, False):
            row = {**line, 'take': take, 'take_publication': make_proof()}
            with self.subTest(take=take):
                self.assertIs(journal.ChunkStatusJournal.get_row_for_save(row), row)
        manager = self.manager()
        self.assertIsNone(manager.apply_update('one', {'take': None})['take'])
        manager.save_compacted(self.manager().get_rows())
        self.assertIn('take', json.loads(self.path.read_text())[0])

    def test_cached_audio_reference_updates_do_not_scan_the_book_or_accumulate_old_keys(self):
        rows = [dict(uid=str(i), audio_path=f'voicelines/{i}.wav') for i in range(2000)]
        self.path.write_text(json.dumps(rows))
        manager = self.manager()
        manager.ensure_writable()
        with patch.object(journal, 'get_chunk_audio_key', wraps=journal.get_chunk_audio_key) as key:
            manager.apply_update('0', {'audio_path': 'voicelines/fresh.wav'})
            self.assertTrue(manager.is_audio_path_referenced('voicelines/fresh.wav'))
            self.assertFalse(manager.is_audio_path_referenced('voicelines/0.wav'))
            self.assertLessEqual(key.call_count, 4)
        for i in range(20):
            manager.apply_update('0', {'audio_path': f'voicelines/retake-{i}.wav'})
        self.assertEqual(len(manager._audio_references), len(rows))

    def test_fsynced_uid_updates_replay_and_returns_are_detached(self):
        manager = self.manager()
        original = self.path.read_bytes()
        changes = {"status": "done", "audio_path": "voicelines/one.wav"}
        expected = copy.deepcopy(changes)
        with patch.object(journal.os, "fsync", wraps=os.fsync) as sync:
            returned = manager.apply_update("one", changes)
            self.assertGreaterEqual(sync.call_count, 1)
        changes["status"] = "corrupted caller"
        returned["status"] = "corrupted return"
        rows = self.manager().get_rows()
        self.assertEqual(rows[0], dict(self.rows[0], **expected))
        rows[0]["text"] = "corrupted reader"
        self.assertEqual(manager.get_row("one")["text"], "first")
        self.assertEqual(self.path.read_bytes(), original)

    def test_warm_uid_updates_do_not_reread_an_aged_snapshot(self):
        rows = [dict(uid=str(i), text="x" * 8192) for i in range(128)]
        self.path.write_bytes(json.dumps(rows).encode())
        manager = self.manager()
        open_regular = project_scope_files._open_regular
        reads = {self.path: 0, manager.path: 0}

        def count_bytes(path, *args, **kwargs):
            stream, before = open_regular(path, *args, **kwargs)
            read = stream.read

            def counted(size):
                block = read(size)
                reads[path] += len(block)
                return block

            stream.read = counted
            return stream, before

        # Simulate an aged file without sleeping or changing the inode's ctime.
        with patch.object(time, "time_ns", return_value=time.time_ns() + 60_000_000_000), \
                patch.object(project_scope_files, "_open_regular", count_bytes):
            manager.ensure_writable()
            self.assertEqual(reads[self.path], self.path.stat().st_size)
            reads[self.path] = 0
            for row in rows:
                manager.apply_update(row["uid"], {"status": "done"})
            self.assertEqual(reads[self.path], 0)
            self.assertEqual(reads[manager.path], 0)
            final = manager.get_rows()
            self.assertEqual(final, [dict(row, status="done") for row in rows])
            journal_size = manager.path.stat().st_size
            reads[self.path] = reads[manager.path] = 0
            manager.save_compacted(final)
            self.assertEqual(reads, {self.path: len(json.dumps(rows).encode()), manager.path: journal_size})
        self.assertFalse(manager.path.exists())
        self.assertEqual(json.loads(self.path.read_bytes()), final)

    @unittest.skipIf(os.name == "nt", "SIGKILL native process test requires POSIX")
    def test_native_process_death_retains_committed_transition(self):
        code = """import os,signal,sys,json
from chunk_status_journal import ChunkStatusJournal
m=ChunkStatusJournal(sys.argv[1],json.loads(sys.argv[2]))
m.apply_update('one',{'status':'done','audio_path':'voicelines/one.wav'})
os.kill(os.getpid(),signal.SIGKILL)
"""
        child = subprocess.run([sys.executable, "-c", code, str(self.path), json.dumps(self.book)],
                               capture_output=True, text=True)
        self.assertEqual(child.returncode, -9, child.stderr)
        self.assertEqual(self.manager().get_row("one")["status"], "done")

    def test_torn_record_recovers_committed_prefix_with_warning_and_backup(self):
        manager = self.manager()
        manager.apply_update("one", {"status": "done"})
        with manager.path.open("ab") as handle:
            handle.write(b'{"type":"update","sequence":2')
        torn = manager.path.read_bytes()
        with self.assertLogs(journal.logger, level="WARNING"):
            self.assertEqual(self.manager().get_row("one")["status"], "done")
        self.assertEqual(manager.path.read_bytes(), torn)
        with self.assertLogs(journal.logger, level="WARNING"):
            manager.apply_update("two", {"status": "error", "error": "failed"})
        backup = list(self.path.parent.glob("*.torn-*"))
        self.assertEqual(len(backup), 1)
        self.assertEqual(backup[0].read_bytes(), torn)
        self.assertEqual(self.manager().get_row("two")["status"], "error")

    def test_complete_malformed_record_or_changed_identity_fail_preserving_files(self):
        manager = self.manager()
        manager.apply_update("one", {"status": "done"})
        original = manager.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "identity"):
            journal.ChunkStatusJournal(self.path, {"active_book_id": "another"}).get_rows()
        self.assertEqual(manager.path.read_bytes(), original)
        self.path.write_text(json.dumps(list(reversed(self.rows))))
        with self.assertRaisesRegex(ValueError, "outside"):
            manager.get_rows()
        self.path.write_text(json.dumps(self.rows))
        with manager.path.open("ab") as handle:
            handle.write(b'{"sequence":2,"type":"update","uid":"missing","changes":{"status":"done"}}\n')
        evidence = manager.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "UID"):
            self.manager().get_rows()
        self.assertEqual(manager.path.read_bytes(), evidence)

    def rewrite_same_tick(self, path, data):
        before = path.stat()
        path.write_bytes(data)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = path.stat()
        self.assertEqual((after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
                         (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns))
        # utime cannot restore ctime. Simulate just that part of a coarse clock.
        get_version = journal.get_chunk_state_file_version

        def same_tick(candidate):
            version = get_version(candidate)
            if candidate == path and version is not None:
                return (*version[:-1], before.st_ctime_ns)
            return version

        return patch.object(journal, "get_chunk_state_file_version", same_tick)

    @given(text=st.text(max_size=64), operation=st.sampled_from(("read", "append", "compact")))
    @example(text="first", operation="read")
    @example(text="first", operation="append")
    @example(text="first", operation="compact")
    def test_same_tick_snapshot_edit_refuses_cached_reads_and_writes(self, text, operation):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunks.json"
            rows = [dict(self.rows[0], text=text), self.rows[1]]
            path.write_bytes(json.dumps(rows).encode())
            manager = journal.ChunkStatusJournal(path, self.book)
            manager.apply_update("one", {"status": "done"})
            evidence = manager.path.read_bytes()
            changed = json.dumps(rows[::-1]).encode()
            with self.rewrite_same_tick(path, changed), self.assertRaisesRegex(ValueError, "outside"):
                if operation == "read":
                    manager.get_rows()
                elif operation == "append":
                    manager.apply_update("two", {"status": "error"})
                else:
                    manager.save_compacted(rows)
            self.assertEqual(path.read_bytes(), changed)
            self.assertEqual(manager.path.read_bytes(), evidence)

    def test_same_size_and_mtime_snapshot_replacement_preserves_files(self):
        manager = self.manager()
        manager.apply_update("one", {"status": "done"})
        evidence = manager.path.read_bytes()
        before = self.path.stat()
        changed = json.dumps(self.rows[::-1]).encode()
        replacement = self.path.with_suffix(".new")
        replacement.write_bytes(changed)
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        replacement.replace(self.path)
        after = self.path.stat()
        self.assertNotEqual(before.st_ino, after.st_ino)
        self.assertEqual((before.st_size, before.st_mtime_ns), (after.st_size, after.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "outside"):
            manager.get_rows()
        self.assertEqual(self.path.read_bytes(), changed)
        self.assertEqual(manager.path.read_bytes(), evidence)

    def test_same_tick_journal_edit_revalidates_cached_updates(self):
        manager = self.manager()
        manager.apply_update("one", {"status": "done"})
        original = manager.path.read_bytes()
        changed = original.replace(b'"uid":"one"', b'"uid":"bad"')
        self.assertNotEqual(original, changed)
        with self.rewrite_same_tick(manager.path, changed), self.assertRaisesRegex(ValueError, "UID"):
            manager.get_row("one")
        self.assertEqual(manager.path.read_bytes(), changed)

    def test_unavailable_watch_rechecks_recent_files_even_after_the_clock_advances(self):
        manager = self.manager()
        with patch.object(journal, "_JournalWatch", side_effect=OSError("unavailable")):
            manager.apply_update("one", {"audio_path": "voicelines/old.wav"})
        original = self.path.read_bytes()
        changed = manager.path.read_bytes().replace(b"old.wav", b"new.wav")
        with self.rewrite_same_tick(manager.path, changed), \
                patch.object(time, "time_ns", return_value=time.time_ns() + 5_000_000_000):
            with self.assertRaisesRegex(ValueError, "outside"):
                manager.apply_update("two", {"status": "done"})
            with self.assertRaisesRegex(ValueError, "outside"):
                manager.save_compacted(self.rows)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(manager.path.read_bytes(), changed)

    @given(name=st.text(alphabet="abcdef", min_size=3, max_size=3),
           operation=st.sampled_from(("read", "append", "compact")))
    @example(name="new", operation="compact")
    @example(name="new", operation="append")
    @example(name="new", operation="read")
    def test_valid_same_tick_journal_edit_cannot_replace_committed_updates(self, name, operation):
        manager = self.manager()
        manager.path.unlink(missing_ok=True)
        self.path.write_bytes(json.dumps(self.rows).encode())
        original = self.path.read_bytes()
        manager.apply_update("one", {"audio_path": "voicelines/old.wav"})
        rows = manager.get_rows()
        changed = manager.path.read_bytes().replace(b"old.wav", f"{name}.wav".encode())
        with self.rewrite_same_tick(manager.path, changed), self.assertRaisesRegex(ValueError, "outside"):
            if operation == "read":
                manager.get_rows()
            elif operation == "append":
                manager.apply_update("two", {"status": "done"})
            else:
                manager.save_compacted(rows)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(manager.path.read_bytes(), changed)

    def test_version_one_journal_without_per_update_digests_can_resume(self):
        manager = self.manager()
        header = {"version": 1, "book_identity": self.book,
                  "snapshot_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}
        update = {"sequence": 1, "type": "update", "uid": "one", "changes": {"status": "done"}}
        original = (json.dumps(header) + "\n" + json.dumps(update) + "\n").encode()
        manager.path.write_bytes(original)
        self.assertEqual(manager.get_row("one")["status"], "done")
        manager.apply_update("two", {"status": "error"})
        self.assertTrue(manager.path.read_bytes().startswith(original))
        self.assertEqual([row["status"] for row in self.manager().get_rows()], ["done", "error"])

    def test_compaction_rechecks_the_pair_after_the_publication_callback(self):
        manager = self.manager()
        manager.apply_update("one", {"audio_path": "voicelines/old.wav"})
        rows = manager.get_rows()
        original = self.path.read_bytes()
        changed = manager.path.read_bytes().replace(b"old.wav", b"new.wav")

        def edit():
            stack.enter_context(self.rewrite_same_tick(manager.path, changed))

        with ExitStack() as stack, self.assertRaisesRegex(ValueError, "outside"):
            manager.save_compacted(rows, before_replace=edit)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(manager.path.read_bytes(), changed)

    def start_compaction(self, identical):
        done = {"status": "done", "audio_path": "voicelines/old.wav"}
        initial = [dict(self.rows[0], **done), self.rows[1]] if identical else self.rows
        self.path.write_bytes(json.dumps(initial, indent=2).encode())
        writer = self.manager()
        writer.path.unlink(missing_ok=True)
        writer.apply_update("one", done)
        return self.manager()  # A fresh reader has no watch on the writer's journal.

    def test_unwatched_identical_snapshot_checks_journal_after_directory_sync(self):
        manager = self.start_compaction(identical=True)
        original = self.path.read_bytes()
        changed = manager.path.read_bytes().replace(b"old.wav", b"new.wav")
        sync = adapter_publication.sync_adapter_directory

        def edit_during_sync(directory):
            self.assertIsNone(manager._journal_watch)
            stack.enter_context(self.rewrite_same_tick(manager.path, changed))
            sync(directory)

        with ExitStack() as stack, patch.object(time, "time_ns", return_value=time.time_ns() + 60_000_000_000), \
                patch.object(adapter_publication, "sync_adapter_directory", edit_during_sync):
            rows = manager.get_rows()
            self.assertEqual(json.dumps(rows, indent=2).encode(), original)
            with self.assertRaisesRegex(ValueError, "outside"):
                manager.save_compacted(rows)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(manager.path.read_bytes(), changed)
        recovered = self.manager()
        self.assertEqual(recovered.get_row("one")["audio_path"], "voicelines/new.wav")
        recovered.save_compacted(recovered.get_rows())
        self.assertFalse(manager.path.exists())
        self.assertEqual(json.loads(self.path.read_bytes())[0]["audio_path"], "voicelines/new.wav")

    def test_direct_compaction_rechecks_files_after_staging_before_replace(self):
        for identical in (False, True):
            for target in ("snapshot", "journal"):
                for guarded in (False, True):
                    with self.subTest(identical=identical, target=target, guarded=guarded):
                        self.check_staging_edit(identical, target, guarded)

    def check_staging_edit(self, identical, target, guarded):
        manager = self.start_compaction(identical)
        before = self.path.stat()
        guard = Mock() if guarded else None
        sync = os.fsync
        edited = None

        def edit_during_staging(fd):
            nonlocal edited
            sync(fd)
            if any(self.path.parent.glob(".publication-*")):
                path = self.path if target == "snapshot" else manager.path
                data = path.read_bytes()
                changed = data.replace(b"first", b"third") if target == "snapshot" else data.replace(b"old.wav", b"new.wav")
                self.assertNotEqual(changed, data)
                stack.enter_context(self.rewrite_same_tick(path, changed))
                edited = self.path.read_bytes(), manager.path.read_bytes()

        # A guard or an unchanged target requires content checks even for
        # aged files. Otherwise simulate writes in the same clock tick.
        now = before.st_mtime_ns + (60_000_000_000 if guarded or identical else 0)
        with ExitStack() as stack, patch.object(time, "time_ns", return_value=now), \
                patch.object(os, "fsync", edit_during_staging):
            with self.assertRaisesRegex(ValueError, "outside"):
                manager.save_compacted(manager.get_rows(), before_replace=guard)
        self.assertIsNotNone(edited)
        self.assertTrue(os.path.samestat(before, self.path.stat()))
        self.assertEqual((self.path.read_bytes(), manager.path.read_bytes()), edited)
        if guard is not None:
            self.assertEqual(guard.call_count, 2)
        if target == "journal":
            self.assertEqual(self.manager().get_row("one")["audio_path"], "voicelines/new.wav")

    def test_compaction_interrupted_before_snapshot_can_retry_without_losing_updates(self):
        manager = self.manager()
        manager.apply_update("one", {"status": "done"})
        rows = manager.get_rows()
        rows[1]["text"] = "edited"
        save = journal.save_adapter_publication_bytes
        def fail_snapshot(path, content, *args, **kwargs):
            if path == str(self.path):
                raise OSError("snapshot write failed")
            return save(path, content, *args, **kwargs)
        with patch.object(journal, "save_adapter_publication_bytes", side_effect=fail_snapshot):
            with self.assertRaisesRegex(OSError, "snapshot write"):
                manager.save_compacted(rows)
        with self.assertLogs(journal.logger, level="WARNING"):
            recovered = self.manager()
            self.assertEqual(recovered.get_row("one")["status"], "done")
            self.assertEqual(recovered.get_row("two")["text"], "second")
        recovered.apply_update("two", {"status": "error"})
        self.assertEqual(self.manager().get_row("two")["status"], "error")
        recovered.save_compacted(recovered.get_rows())
        self.assertFalse(recovered.path.exists())
        self.assertEqual(json.loads(self.path.read_text())[0]["status"], "done")

    def test_compaction_interrupted_after_snapshot_is_not_replayed_twice(self):
        manager = self.manager()
        manager.apply_update("one", {"status": "done"})
        rows = manager.get_rows()
        rows[0]["status"] = "pending"  # a subsequent edit supersedes the old delta
        unlink = Path.unlink
        def fail_journal(path, *args, **kwargs):
            if path == manager.path:
                raise OSError("journal cleanup failed")
            return unlink(path, *args, **kwargs)
        with patch.object(Path, "unlink", fail_journal):
            with self.assertRaisesRegex(OSError, "cleanup"):
                manager.save_compacted(rows)
        recovered = self.manager()
        self.assertEqual(recovered.get_row("one")["status"], "pending")
        recovered.apply_update("two", {"status": "done"})
        self.assertEqual(self.manager().get_row("one")["status"], "pending")
        self.assertEqual(self.manager().get_row("two")["status"], "done")

    def test_failed_fsync_does_not_report_success_or_keep_unverified_cache(self):
        manager = self.manager()
        manager.ensure_writable()
        with patch.object(journal.os, "fsync", side_effect=OSError("disk failure")):
            with self.assertRaisesRegex(OSError, "disk failure"):
                manager.apply_update("one", {"status": "done"})
        self.assertIsNone(manager._versions)
        # A complete record may reach disk despite an fsync failure; re-read it.
        self.assertEqual(manager.get_row("one")["status"], "done")


class SecondManagerTests(unittest.TestCase):
    """#4386: long-lived managers follow each other's locked changes to one book."""
    manager = ChunkStatusJournalTests.manager
    setUp = ChunkStatusJournalTests.setUp

    def start_book(self):
        """Restore the first snapshot, without a journal."""
        self.path.write_bytes(json.dumps(self.rows, indent=2).encode())
        self.manager().path.unlink(missing_ok=True)

    def save_interrupted(self, manager, rows, *, stop):
        """Compact until one step fails: before the snapshot, after it, or at the journal delete."""
        save, unlink = journal.save_adapter_publication_bytes, Path.unlink
        published = False

        def save_bytes(path, *args, **kwargs):
            nonlocal published
            if path == str(self.path) and stop == "before_snapshot":
                raise OSError("interrupted")
            save(path, *args, **kwargs)
            published = published or path == str(self.path)
            if published and stop == "after_snapshot":
                raise OSError("interrupted")

        def delete(path, *args, **kwargs):
            # An earlier delete can still finish the previous compaction.
            if published and path == manager.path and stop == "journal_delete":
                raise OSError("interrupted")
            return unlink(path, *args, **kwargs)

        with patch.object(journal, "save_adapter_publication_bytes", save_bytes), \
                patch.object(Path, "unlink", delete), self.assertRaisesRegex(OSError, "interrupted"):
            manager.save_compacted(rows)

    def tear(self, manager):
        """Leave the start of a record that no manager will ever finish."""
        with manager.path.open("ab") as handle:
            handle.write(b'{"unfinished')

    def get_generation(self, manager):
        return json.loads(manager.path.read_bytes().splitlines()[0])["journal_generation"]

    def get_epoch(self, manager):
        return json.loads(manager.path.read_bytes().splitlines()[0])["journal_epoch"]

    def start_legacy_journal(self, manager):
        """Write the header an older app version would create."""
        header = {"version": 1, "book_identity": self.book,
                  "snapshot_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}
        manager.path.write_bytes(json.dumps(header).encode() + b"\n")

    def restart_changed(self, *, legacy=False):
        first, second = self.manager(), self.manager()
        if legacy:
            self.start_legacy_journal(first)
        first.apply_update("one", {"status": "done"})
        second.save_compacted(second.get_rows())
        if legacy:
            self.start_legacy_journal(second)
        second.apply_update("two", {"status": "error"})
        return first

    def restart_identical(self, *, legacy=False):
        """The saved rows equal the old snapshot, so its digest cannot show the new journal."""
        first, second = self.manager(), self.manager()
        if legacy:
            self.start_legacy_journal(first)
        first.apply_update("one", {"status": "generating"})
        second.apply_update("one", {"status": "pending"})
        before = self.path.read_bytes()
        second.save_compacted(second.get_rows())
        self.assertEqual(self.path.read_bytes(), before)
        second.apply_update("two", {"status": "error"})
        return first

    def repair_torn(self, *, append=True):
        first, second = self.manager(), self.manager()
        second.apply_update("one", {"status": "done"})
        self.tear(second)
        first.get_rows()
        if append:
            second.apply_update("two", {"status": "error"})
        else:
            second.ensure_writable()
        return first

    def repair_unpublished_compaction(self):
        first, second = self.manager(), self.manager()
        second.apply_update("one", {"status": "done"})
        self.save_interrupted(second, second.get_rows(), stop="before_snapshot")
        first.get_rows()
        second.apply_update("two", {"status": "error"})
        return first

    def repair_own_unpublished_compaction(self):
        first, second = self.manager(), self.manager()
        first.apply_update("one", {"status": "done"})
        self.save_interrupted(first, first.get_rows(), stop="before_snapshot")
        second.apply_update("two", {"status": "error"})
        return first

    def publish_and_keep_journal(self, *, reader="earlier"):
        first, second = self.manager(), self.manager()
        first.apply_update("one", {"status": "done"})
        self.save_interrupted(second, second.get_rows(), stop="journal_delete")
        return first if reader == "earlier" else second

    def finish_published_compaction(self):
        self.publish_and_keep_journal()
        first, second = self.manager(), self.manager()
        first.get_rows()
        second.apply_update("two", {"status": "error"})
        return first

    def lose_own_snapshot_reply(self):
        manager = self.manager()
        manager.apply_update("one", {"status": "done"})
        self.save_interrupted(manager, manager.get_rows(), stop="after_snapshot")
        return manager

    def lose_own_journal_reply(self, *, restart):
        """The new journal reaches the disk, but its writer sees an error."""
        if restart:
            manager = self.publish_and_keep_journal(reader="own")
        else:
            manager = self.manager()
            manager.apply_update("one", {"status": "done"})
            self.tear(manager)
        save = journal.save_adapter_publication_bytes

        def save_bytes(path, *args, **kwargs):
            save(path, *args, **kwargs)
            if path == str(manager.path):
                raise OSError("interrupted")

        with patch.object(journal, "save_adapter_publication_bytes", save_bytes), \
                self.assertRaisesRegex(OSError, "interrupted"):
            manager.apply_update("two", {"status": "error"})
        return manager

    def lose_own_journal_check(self):
        """The first journal reaches the disk, its writer cannot check it, and another manager restarts."""
        first, second = self.manager(), self.manager()
        versions = first._get_versions()
        with patch.object(first, "_get_versions", side_effect=[versions, versions, ValueError("interrupted")]), \
                self.assertRaisesRegex(ValueError, "interrupted"):
            first.ensure_writable()
        second.apply_update("one", {"status": "done"})
        second.save_compacted(second.get_rows())
        second.apply_update("two", {"status": "error"})
        return first

    def test_an_earlier_manager_adopts_every_locked_change_of_the_files(self):
        changes = {"restart, changed snapshot": self.restart_changed,
                   "restart, identical snapshot": self.restart_identical,
                   "restart after a journal without an ID": lambda: self.restart_identical(legacy=True),
                   "restart, no journal has an ID": lambda: self.restart_changed(legacy=True),
                   "torn journal repaired": lambda: self.repair_torn(append=False),
                   "torn journal repaired and extended": self.repair_torn,
                   "unpublished compaction repaired": self.repair_unpublished_compaction,
                   "own unpublished compaction repaired": self.repair_own_unpublished_compaction,
                   "published, journal not deleted": self.publish_and_keep_journal,
                   "own journal delete failed": lambda: self.publish_and_keep_journal(reader="own"),
                   "published, then restarted": self.finish_published_compaction,
                   "own snapshot reply lost": self.lose_own_snapshot_reply,
                   "own repair reply lost": lambda: self.lose_own_journal_reply(restart=False),
                   "own restart reply lost": lambda: self.lose_own_journal_reply(restart=True),
                   "own first journal not checked, then restarted": self.lose_own_journal_check}
        for name, change in changes.items():
            for first_use in ("read", "update"):
                with self.subTest(change=name, first_use=first_use), patch.object(journal.logger, "warning"):
                    self.start_book()
                    earlier = change()
                    expected = self.manager().get_rows()
                    self.assertNotEqual(expected, self.rows)
                    if first_use == "read":
                        self.assertEqual(earlier.get_rows(), expected)
                    expected[1]["error"] = "kept"
                    self.assertEqual(earlier.apply_update("two", {"error": "kept"}), expected[1])
                    self.assertEqual(earlier.get_rows(), expected)
                    self.assertEqual(self.manager().get_rows(), expected)
                    earlier.save_compacted(earlier.get_rows())
                    self.assertFalse(earlier.path.exists())
                    self.assertEqual(json.loads(self.path.read_bytes()), expected)
                    expected[0]["text"] = "edited"
                    earlier.save_compacted(expected)  # Again, with no read since the last save.
                    self.assertEqual(json.loads(self.path.read_bytes()), expected)

    def test_a_published_snapshot_cannot_be_rolled_back_under_an_open_manager(self):
        later = []
        for text in ("edited", "modified"):
            with self.subTest(text=text):
                self.start_book()
                before = self.path.read_bytes()
                manager = self.manager()
                manager.apply_update("one", {"status": "done"})
                rows = manager.get_rows()
                rows[0]["text"] = text
                self.save_interrupted(manager, rows, stop="journal_delete")
                self.assertEqual(manager.get_rows(), rows)
                later.append(manager._snapshot_sha256 > hashlib.sha256(before).hexdigest())
                self.path.write_bytes(before)
                with patch.object(journal.logger, "warning"):
                    # A new manager cannot see the loss.
                    self.assertEqual(self.manager().get_row("one")["text"], "first")
                    with self.assertRaisesRegex(ValueError, "outside this journal"):
                        manager.get_rows()
                    with self.assertRaisesRegex(ValueError, "outside this journal"):
                        manager.apply_update("two", {"status": "error"})
                self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(sorted(later), [False, True])  # The digests must cover both orders.

    def test_an_older_journal_put_back_is_refused(self):
        def edit_header(data, **changes):
            header, _, records = data.partition(b"\n")
            header = {key: value for key, value in {**json.loads(header), **changes}.items() if value is not None}
            return json.dumps(header).encode() + b"\n" + records

        restores = ("journal", "journal, snapshot touched", "both files", "both files, other text",
                    "all three files", "journal of an older app version", "journal with same generation",
                    "journal with a damaged generation", "journal with a boolean generation",
                    "journal with zero generation", "journal with an empty ID",
                    "journal with a non-string ID")
        clocks = ("advancing", "same tick", "clock set back")
        for restore, already_seen in itertools.product(restores, (False, True)):
            for clock_mode in (clocks if restore in ("journal", "both files", "all three files") else ("advancing",)):
                with self.subTest(restore=restore, already_seen=already_seen, clock_mode=clock_mode):
                    self.start_book()
                    writer = self.manager()
                    t1 = 1_700_000_000_000_000_000
                    t2 = t1 if clock_mode == "same tick" else t1 + 10_000_000_000
                    t_restore = t2 - 5_000_000_000 if clock_mode == "clock set back" else t2 + 1_000_000_000
                    with file_lock(str(self.path)):
                        with patch.object(time, "time_ns", return_value=t1):
                            writer.apply_update("one", {"status": "generating"})
                        old = self.path.read_bytes()
                        retired = writer.path.read_bytes()
                        old_counter = writer._generation_path.read_bytes()
                        if "older app" in restore:
                            retired = edit_header(retired, journal_id=None, journal_generation=None)
                        elif "same generation" in restore:
                            pass  # Adjusted to current's generation after current is created below.
                        elif "damaged generation" in restore:
                            retired = edit_header(retired, journal_generation="yesterday")
                        elif "boolean generation" in restore:
                            retired = edit_header(retired, journal_generation=True)
                        elif "zero generation" in restore:
                            retired = edit_header(retired, journal_generation=0)
                        elif "empty ID" in restore:
                            retired = edit_header(retired, journal_id="", journal_generation=999)
                        elif "non-string ID" in restore:
                            retired = edit_header(retired, journal_id=123, journal_generation=999)
                        reader = self.manager()
                        if already_seen:
                            with patch.object(time, "time_ns", return_value=t1):
                                self.assertEqual(reader.get_row("one")["status"], "generating")
                        with patch.object(time, "time_ns", return_value=t2):
                            writer.apply_update("one", {"status": "pending"})
                            rows = writer.get_rows()
                            if "other text" in restore:
                                rows[0]["text"] = "edited"
                            writer.save_compacted(rows)
                            writer.apply_update("two", {"status": "done", "audio_path": "kept.wav"})
                            current = writer.path.read_bytes()
                            snapshot = self.path.read_bytes()
                            self.assertEqual(reader.get_rows_from_bytes(snapshot, current)[1]["status"], "done")
                            if "same generation" in restore:
                                current_gen = self.get_generation(writer)
                                retired = edit_header(retired, journal_generation=current_gen)

                        restored = old if ("both files" in restore or "three files" in restore) else snapshot
                        if "both files" in restore or "three files" in restore:
                            replacement = self.path.with_name("replacement")
                            replacement.write_bytes(restored)
                            os.replace(replacement, self.path)
                        elif "touched" in restore:
                            os.utime(self.path)
                        if "three files" in restore:
                            writer._generation_path.write_bytes(old_counter)
                        writer.path.write_bytes(retired)
                        self.manager().get_rows()  # The pair is valid. Only what we read before shows the loss.
                        with patch.object(time, "time_ns", return_value=t_restore):
                            with self.assertRaisesRegex(ValueError, "outside this journal"):
                                reader.get_rows_from_bytes(restored, retired)
                            with self.assertRaisesRegex(ValueError, "outside this journal"):
                                reader.apply_update("one", {"error": "later"})
                        self.assertEqual((self.path.read_bytes(), writer.path.read_bytes()), (restored, retired))

                        self.path.write_bytes(snapshot)
                        writer.path.write_bytes(current)
                        reader.apply_update("one", {"error": "later"})
                        self.assertEqual(self.manager().get_row("two")["audio_path"], "kept.wav")

    def test_a_restart_is_followed_when_clocks_and_file_versions_repeat(self):
        """A coarse clock, clock step and reused inode number never block a lawful restart (#4378, #4386)."""
        get_version, now = journal.get_chunk_state_file_version, time.time_ns()

        def repeat_version(path):
            version = get_version(path)
            return version if path != self.path else (version[0], 1, version[2], 1, 1)

        cases = {
            "one tick": (now, now, now),
            "clock set back, still behind": (now + 3_600_000_000_000, now, now),
            "clock set back, then recovered": (now, now - 500_000_000, now + 1_000_000_000),
        }
        for name, (t_first, t_second, t_retry) in cases.items():
            with self.subTest(clock=name), patch.object(journal, "get_chunk_state_file_version", repeat_version):
                self.start_book()
                first, second = self.manager(), self.manager()
                with patch.object(time, "time_ns", return_value=t_first):
                    first.apply_update("one", {"status": "generating"})
                with patch.object(time, "time_ns", return_value=t_second):
                    second.apply_update("one", {"status": "pending"})
                    second.save_compacted(second.get_rows())
                    # A cold manager that never saw the previous journal still advances the generation.
                    third = self.manager()
                    third.apply_update("two", {"status": "error"})
                with patch.object(time, "time_ns", return_value=t_retry):
                    self.assertEqual(first.get_rows(), self.manager().get_rows())
                    first.apply_update("one", {"status": "done"})
                    self.assertEqual([row["status"] for row in third.get_rows()], ["done", "error"])

    def test_a_missing_counter_is_restored_before_its_journal_is_deleted(self):
        self.start_book()
        first, second = self.manager(), self.manager()
        first.apply_update("one", {"status": "generating"})
        first_gen = self.get_generation(first)
        # Even if the counter file is removed before compaction, compaction heals it before unlink.
        first._generation_path.unlink()
        second.apply_update("one", {"status": "pending"})
        second.save_compacted(second.get_rows())
        self.assertEqual(json.loads(first._generation_path.read_bytes())["generation"], first_gen)
        cold = self.manager()
        cold.apply_update("two", {"status": "done", "audio_path": "kept.wav"})
        second_gen = self.get_generation(cold)
        self.assertGreater(second_gen, first_gen)
        self.assertEqual(first.get_row("two")["audio_path"], "kept.wav")

        # Published-compaction cleanup in ensure_writable also heals a missing counter before unlinking.
        self.start_book()
        first, second = self.manager(), self.manager()
        first.apply_update("one", {"status": "done"})
        gen_before = self.get_generation(first)
        self.save_interrupted(second, second.get_rows(), stop="journal_delete")
        first._generation_path.unlink()
        seen_before_unlink = []
        real_unlink = Path.unlink

        def check_unlink(target, *args, **kwargs):
            if target == first.path:
                seen_before_unlink.append(json.loads(first._generation_path.read_bytes())["generation"])
            return real_unlink(target, *args, **kwargs)

        third = self.manager()
        with patch.object(Path, "unlink", check_unlink):
            third.apply_update("two", {"status": "error"})
        self.assertEqual(seen_before_unlink, [gen_before])
        self.assertGreater(self.get_generation(third), gen_before)
        self.assertEqual(first.get_row("two")["status"], "error")

    def test_a_journal_without_a_generation_refuses_a_damaged_one(self):
        for field, bad_value in (("journal_generation", True), ("journal_generation", False),
                                 ("journal_generation", 0), ("journal_generation", -1),
                                 ("journal_generation", journal._MAX_JOURNAL_GENERATION + 1),
                                 ("journal_epoch", ""), ("journal_epoch", 123),
                                 ("journal_epoch", None), ("journal_epoch", "\ud800")):
            with self.subTest(field=field, bad_legacy_upgrade=bad_value):
                self.start_book()
                legacy_mgr = self.manager()
                self.start_legacy_journal(legacy_mgr)
                legacy_mgr.apply_update("one", {"status": "done"})
                header = {"version": 1, "book_identity": self.book,
                          "snapshot_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                          "journal_id": "forged-id", "journal_epoch": "forged-epoch",
                          "journal_generation": 1}
                if bad_value is None:
                    del header[field]
                else:
                    header[field] = bad_value
                legacy_mgr.path.write_bytes(json.dumps(header).encode() + b"\n")
                with self.assertRaisesRegex(ValueError, "outside this journal"):
                    legacy_mgr.get_rows()

    def test_a_damaged_counter_never_blocks_a_save(self):
        """The counter holds no saved progress. The journal still carries its own epoch and number."""
        get_version = journal.get_chunk_state_file_version
        damage = {"not JSON": b"not json", "empty": b"", "list": b"[7]", "no number": b"{}",
                  "missing epoch": b'{"generation":7}', "empty epoch": b'{"epoch":"","generation":7}',
                  "epoch that cannot be saved again": b'{"epoch":"\\ud800","generation":7}',
                  "boolean": b'{"epoch":"e","generation":true}', "zero": b'{"epoch":"e","generation":0}',
                  "text": b'{"epoch":"e","generation":"7"}',
                  "overflow": json.dumps({"epoch": "e", "generation": journal._MAX_JOURNAL_GENERATION + 1}).encode(),
                  "too deep": b"[" * 3000, "too long": b" " * 4096 + b'{"epoch":"e","generation":7}',
                  "unreadable": b'{"epoch":"e","generation":77}'}
        for name, data in damage.items():
            with self.subTest(damage=name), self.assertLogs(journal.logger, "WARNING") as logs:
                self.start_book()
                first, second = self.manager(), self.manager()
                first.apply_update("one", {"status": "generating"})
                epoch = self.get_epoch(first)
                generation = self.get_generation(first)
                counter = first._generation_path

                def check(path, counter=counter):
                    if path == counter and counter.read_bytes() == damage["unreadable"]:
                        raise PermissionError("denied")
                    return get_version(path)

                with patch.object(journal, "get_chunk_state_file_version", check):
                    counter.write_bytes(data)
                    second.apply_update("one", {"status": "pending"})
                    second.save_compacted(second.get_rows())
                    self.assertEqual(json.loads(counter.read_bytes()),
                                     {"epoch": epoch, "generation": generation})
                    third = self.manager()
                    third.apply_update("two", {"status": "done"})
                    self.assertEqual(self.get_epoch(third), epoch)
                    self.assertEqual(self.get_generation(third), generation + 1)
                    self.assertEqual([row["status"] for row in first.get_rows()], ["pending", "done"])
                    counter.write_bytes(data)
                    self.start_book()  # Without a journal, a fresh epoch starts at 1.
                    self.manager().apply_update("one", {"status": "done"})
                    self.assertEqual(self.get_generation(first), 1)
                    self.assertNotEqual(self.get_epoch(first), epoch)
                self.assertEqual(len(logs.output), 2)

    def test_missing_or_corrupt_counter_between_journals_refuses_older_generation(self):
        """A lost or damaged counter starts a fresh epoch so an older higher generation is refused."""
        cases = (
            "missing",
            b"not json",
            b"",
            b'{"generation":1}',
            b'{"epoch":"e","generation":0}',
            b'{"epoch":"e","generation":true}',
            b'{"epoch":"","generation":9}',
            b"[" * 3000,
            b" " * 4096 + b'{"epoch":"e","generation":9}',
            json.dumps({"epoch": "e", "generation": journal._MAX_JOURNAL_GENERATION + 1}).encode(),
        )
        for case in cases:
            with self.subTest(counter=case):
                self.start_book()
                writer = self.manager()
                with file_lock(str(self.path)):
                    writer.apply_update("one", {"status": "generating"})
                    writer.apply_update("one", {"status": "pending"})
                    writer.save_compacted(writer.get_rows())
                    # Generation 2 snapshot+journal pair where chunk `two` is pending/None.
                    writer.apply_update("one", {"status": "generating"})
                    old_epoch = self.get_epoch(writer)
                    old_gen2 = self.get_generation(writer)
                    old_snap, old_j2 = self.path.read_bytes(), writer.path.read_bytes()
                    writer.apply_update("one", {"status": "pending"})
                    writer.save_compacted(writer.get_rows())
                    self.assertFalse(writer.path.exists())
                    if case == "missing":
                        writer._generation_path.unlink()
                    else:
                        writer._generation_path.write_bytes(case)
                    next_writer = self.manager()
                    next_writer.apply_update("two", {"status": "done", "audio_path": "voicelines/kept.wav"})
                    self.assertEqual(self.path.read_bytes(), old_snap)
                    self.assertEqual(self.get_generation(next_writer), 1)
                    self.assertNotEqual(self.get_epoch(next_writer), old_epoch)
                    self.assertGreater(old_gen2, self.get_generation(next_writer))
                    reader = self.manager()
                    self.assertEqual(reader.get_row("two")["audio_path"], "voicelines/kept.wav")
                    writer.path.write_bytes(old_j2)
                    with self.assertRaisesRegex(ValueError, "outside this journal"):
                        reader.get_rows()
                    with self.assertRaisesRegex(ValueError, "outside this journal"):
                        reader.apply_update("one", {"error": "later"})

        # A wrong-epoch counter while a journal is active heals back to the active journal's epoch.
        self.start_book()
        first, second = self.manager(), self.manager()
        first.apply_update("one", {"status": "generating"})
        active_epoch = self.get_epoch(first)
        active_gen = self.get_generation(first)
        first._generation_path.write_bytes(json.dumps({"epoch": "other-epoch", "generation": 99}).encode())
        with self.assertLogs(journal.logger, "WARNING"):
            second.apply_update("one", {"status": "pending"})
            second.save_compacted(second.get_rows())
        self.assertEqual(json.loads(first._generation_path.read_bytes()),
                         {"epoch": active_epoch, "generation": active_gen})
        third = self.manager()
        third.apply_update("two", {"status": "done"})
        self.assertEqual(self.get_epoch(third), active_epoch)
        self.assertEqual(self.get_generation(third), active_gen + 1)
        self.assertEqual([row["status"] for row in first.get_rows()], ["pending", "done"])

        # A lagging same-epoch counter while a journal is active heals up to the active generation.
        self.start_book()
        lag1, lag2 = self.manager(), self.manager()
        lag1.apply_update("one", {"status": "generating"})
        lag1.apply_update("one", {"status": "pending"})
        lag1.save_compacted(lag1.get_rows())
        lag1.apply_update("one", {"status": "generating"})
        lag_epoch, lag_gen = self.get_epoch(lag1), self.get_generation(lag1)
        self.assertGreaterEqual(lag_gen, 2)
        lag1._generation_path.write_bytes(json.dumps({"epoch": lag_epoch, "generation": lag_gen - 1}).encode())
        lag2.apply_update("one", {"status": "pending"})
        lag2.save_compacted(lag2.get_rows())
        self.assertEqual(json.loads(lag1._generation_path.read_bytes()),
                         {"epoch": lag_epoch, "generation": lag_gen})
        lag3 = self.manager()
        lag3.apply_update("two", {"status": "done"})
        self.assertEqual((self.get_epoch(lag3), self.get_generation(lag3)), (lag_epoch, lag_gen + 1))

        # Reaching the generation ceiling rotates to a fresh epoch without failing saves.
        self.start_book()
        capped = self.manager()
        old_epoch = "capped-epoch"
        capped._generation_path.write_bytes(
            json.dumps({"epoch": old_epoch, "generation": journal._MAX_JOURNAL_GENERATION}).encode())
        self.assertEqual(capped._get_saved_generation(), (old_epoch, journal._MAX_JOURNAL_GENERATION))
        capped.apply_update("one", {"status": "done"})
        self.assertEqual(self.get_generation(capped), 1)
        self.assertNotEqual(self.get_epoch(capped), old_epoch)

    def test_a_counter_that_changes_while_it_is_read_is_damaged(self):
        """Another file can take its name after the first check, or the file can grow."""
        self.start_book()
        manager, saved = self.manager(), b'{"epoch":"e","generation":9}'
        manager._generation_path.write_bytes(saved)
        real_open, real_fstat = os.open, os.fstat
        required, opened = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), []

        def open_checked(path, flags, *args, **kwargs):
            self.assertEqual(flags & required, required)
            opened.append(real_open(path, flags, *args, **kwargs))
            return opened[-1]

        with patch.object(os, "open", open_checked):
            self.assertEqual(manager._get_saved_generation(), ("e", 9))
        self.assertEqual(len(opened), 1)
        with self.assertRaises(OSError):
            real_fstat(opened[0])  # The reader closed it.
        with patch.object(os, "read", side_effect=[saved[:5], saved[5:], b""]):
            self.assertEqual(manager._get_saved_generation(), ("e", 9))

        def assert_damaged(name, **replacement):
            with patch.object(os, name, **replacement), self.assertLogs(journal.logger, "WARNING"):
                self.assertEqual(manager._get_saved_generation(), (None, 0))

        for field, index, change in (("type", 0, stat.S_IFREG ^ stat.S_IFIFO), ("inode", 1, 1), ("device", 2, 1),
                                     ("size", 6, journal._MAX_GENERATION_BYTES)):
            def fstat_changed(fd, index=index, change=change):
                info = list(real_fstat(fd))
                info[index] = info[index] ^ change if index == 0 else info[index] + change
                return os.stat_result(info)
            with self.subTest(changed=field):
                assert_damaged("fstat", new=fstat_changed)
        with self.subTest(changed="contents"):
            # The bytes past the limit would still parse, so only the limit refuses them.
            assert_damaged("read", side_effect=[b" " * journal._MAX_GENERATION_BYTES, saved, b""])

    def test_a_counter_that_cannot_be_saved_leaves_both_files_alone(self):
        self.start_book()
        manager = self.manager()
        manager.apply_update("one", {"status": "done"})
        manager._generation_path.unlink()
        manager._generation_path.mkdir()
        files = self.path.read_bytes(), manager.path.read_bytes()
        with patch.object(journal.logger, "warning"), self.assertRaises(OSError):
            manager.save_compacted(manager.get_rows())
        self.assertEqual((self.path.read_bytes(), manager.path.read_bytes()), files)
        manager._generation_path.rmdir()
        manager.save_compacted(manager.get_rows())
        self.assertEqual(json.loads(self.path.read_bytes())[0]["status"], "done")

    def test_the_counter_is_a_hidden_file(self):
        """It stays after each compaction, and .gitignore covers hidden files."""
        self.assertEqual(self.manager()._generation_path, self.path.with_name(".chunks.json.status.jsonl.generation"))
        ignored = (Path(__file__).parents[2] / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(".*", ignored)
        self.assertNotIn("!.chunks.json.status.jsonl.generation", ignored)

    def test_get_rows_from_bytes_is_filesystem_independent(self):
        self.start_book()
        writer = self.manager()
        writer.apply_update("one", {"status": "done", "audio_path": "kept.wav"})
        snap_bytes, journal_bytes = self.path.read_bytes(), writer.path.read_bytes()
        for kind in ("missing", "dir"):
            with self.subTest(kind=kind):
                offline_dir = self.path.parent / f"offline_{kind}"
                snap_path = offline_dir / "chunks.json"
                offline_mgr = journal.ChunkStatusJournal(snap_path, self.book)
                if kind == "dir":
                    offline_dir.mkdir()
                    snap_path.mkdir()
                    offline_mgr.path.mkdir()
                    offline_mgr._generation_path.mkdir()
                with patch.object(journal, "get_chunk_state_file_version",
                                  side_effect=AssertionError("must not inspect files on disk")), \
                        patch.object(offline_mgr, "_get_saved_generation",
                                     side_effect=AssertionError("must not read counter on disk")):
                    rows = offline_mgr.get_rows_from_bytes(snap_bytes, journal_bytes)
                self.assertEqual(rows[0]["audio_path"], "kept.wav")

    def test_failed_initial_check_still_pins_generation_against_older_restore(self):
        self.start_book()
        early = self.manager()
        early.apply_update("one", {"status": "generating"})
        retired = early.path.read_bytes()
        early.path.unlink()
        manager = self.manager()
        versions = manager._get_versions()
        with patch.object(manager, "_get_versions", side_effect=[versions, versions, ValueError("interrupted")]), \
                self.assertRaisesRegex(ValueError, "interrupted"):
            manager.ensure_writable()
        manager.path.write_bytes(retired)
        with self.assertRaisesRegex(ValueError, "outside this journal"):
            manager.get_rows()

    def test_reused_journal_id_does_not_authorize_a_new_snapshot(self):
        self.start_book()
        manager = self.manager()
        with file_lock(str(self.path)):
            manager.apply_update("one", {"status": "done"})
            header_bytes, _, updates = manager.path.read_bytes().partition(b"\n")
            header = json.loads(header_bytes)
            rows = [dict(self.rows[0], text="changed"), self.rows[1]]
            snapshot = json.dumps(rows).encode()
            header["snapshot_sha256"] = hashlib.sha256(snapshot).hexdigest()
            header["journal_generation"] = header["journal_generation"] + 1
            replaced = json.dumps(header).encode() + b"\n" + updates
            self.path.write_bytes(snapshot)
            manager.path.write_bytes(replaced)

            with self.assertRaisesRegex(ValueError, "outside this journal"):
                manager.get_rows()
            with self.assertRaisesRegex(ValueError, "outside this journal"):
                manager.apply_update("two", {"status": "error"})
            self.assertEqual((self.path.read_bytes(), manager.path.read_bytes()), (snapshot, replaced))

    def test_rows_read_before_another_managers_restart_cannot_be_compacted(self):
        for change in (self.restart_changed, self.restart_identical):
            with self.subTest(change=change.__name__):
                self.start_book()
                earlier = change()
                stale = copy.deepcopy(earlier._rows)
                files = self.path.read_bytes(), earlier.path.read_bytes()
                expected = self.manager().get_rows()
                self.assertNotEqual(stale, expected)
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "outside"):
                        earlier.save_compacted(stale)
                    self.assertEqual((self.path.read_bytes(), earlier.path.read_bytes()), files)
                self.assertEqual(earlier.get_rows(), expected)
                earlier.save_compacted(earlier.get_rows())
                self.assertEqual(json.loads(self.path.read_bytes()), expected)

    def test_changed_committed_records_are_never_adopted_as_a_managers_work(self):
        def edit(data):
            changed = data.replace(b"old.wav", b"new.wav")
            self.assertNotEqual(changed, data)
            return changed

        def respell_header(data):
            header, _, records = data.partition(b"\n")
            return json.dumps(json.loads(header), indent=None).encode() + b"\n" + records

        def add_compaction(data):
            # The record names the snapshot, but the update before it is not ours.
            rows = json.dumps([dict(self.rows[0], text="other"), self.rows[1]]).encode()
            self.path.write_bytes(rows)
            record = {"type": "compact", "snapshot_sha256": hashlib.sha256(rows).hexdigest(), "sequence": 3}
            return data + json.dumps(record).encode() + b"\n"

        changes = {"record edited after a torn read": (True, lambda data: edit(data[:data.rfind(b"\n") + 1])),
                   "last record removed": (False, lambda data: b"".join(data.splitlines(True)[:-1])),
                   "last record removed after a torn read":
                       (True, lambda data: b"".join(data.splitlines(True)[:-2])),
                   "record edited under a respelled header": (False, lambda data: respell_header(edit(data))),
                   "record edited before a compaction": (False, lambda data: add_compaction(edit(data))),
                   "record edited in a journal without an ID": (False, edit)}
        for name, (torn, change) in changes.items():
            for operation in ("read", "update"):
                with self.subTest(change=name, operation=operation), patch.object(journal.logger, "warning"):
                    self.start_book()
                    manager = self.manager()
                    if "without an ID" in name:
                        self.start_legacy_journal(manager)
                    manager.apply_update("one", {"audio_path": "voicelines/old.wav"})
                    manager.apply_update("two", {"status": "done"})
                    if torn:
                        self.tear(manager)
                        manager.get_rows()
                    manager.path.write_bytes(change(manager.path.read_bytes()))
                    files = self.path.read_bytes(), manager.path.read_bytes()
                    self.manager().get_rows()  # The pair is valid. Only our earlier bytes show the change.
                    with self.assertRaisesRegex(ValueError, "outside this journal"):
                        if operation == "read":
                            manager.get_rows()
                        else:
                            manager.apply_update("two", {"status": "error"})
                    self.assertEqual((self.path.read_bytes(), manager.path.read_bytes()), files)

    @given(steps=st.lists(st.tuples(st.integers(0, 2), st.sampled_from(
        ("read", "one", "two", "revert", "save", "edit", "before_snapshot", "after_snapshot", "journal_delete", "tear"))),
        max_size=14))
    @example(steps=[(0, "one"), (1, "save"), (1, "two"), (0, "one")])
    @example(steps=[(0, "one"), (1, "revert"), (1, "save"), (1, "two"), (0, "read")])
    @example(steps=[(0, "one"), (0, "tear"), (1, "read"), (0, "two"), (1, "save")])
    @example(steps=[(0, "one"), (0, "before_snapshot"), (1, "one"), (0, "read")])
    @example(steps=[(0, "one"), (0, "after_snapshot"), (0, "journal_delete"), (1, "two")])
    def test_interleaved_managers_keep_every_acknowledged_change(self, steps):
        self.start_book()
        managers = [self.manager() for _ in range(3)]
        expected = copy.deepcopy(self.rows)
        with patch.object(journal.logger, "warning"):
            for number, (who, step) in enumerate(steps):
                manager = managers[who]
                if step == "read":
                    self.assertEqual(manager.get_rows(), expected)
                elif step in ("one", "two"):
                    changes = {"status": "done", "error": f"change {number}"}
                    manager.apply_update(step, changes)
                    expected[step == "two"].update(changes)
                elif step == "revert":
                    snapshot = json.loads(self.path.read_bytes())
                    for row, saved in zip(expected, snapshot, strict=True):
                        changes = {key: saved.get(key) for key in ("status", "error") if row.get(key) != saved.get(key)}
                        if changes:
                            manager.apply_update(row["uid"], changes)
                            row.update(changes)
                elif step == "tear":
                    if manager.path.exists():
                        self.tear(manager)
                else:
                    rows = manager.get_rows()
                    self.assertEqual(rows, expected)
                    if step != "save":
                        rows[0]["text"] = f"text {number}"
                    if step in ("save", "edit"):
                        manager.save_compacted(rows)
                    elif not manager.path.exists():
                        continue  # Without a journal, only the snapshot rename can fail.
                    else:
                        self.save_interrupted(manager, rows, stop=step)
                    if step != "before_snapshot":
                        expected = rows
            for manager in (*managers, self.manager()):
                self.assertEqual(manager.get_rows(), expected)

    def test_managers_in_threads_share_one_book_without_losing_a_status(self):
        self.rows = [{"uid": str(number), "text": "line", "status": "pending"} for number in range(4)]
        self.start_book()
        turn = threading.Barrier(4)

        def write(uid):
            manager = self.manager()
            try:
                for take in range(8):
                    turn.wait(30)  # Without this, one thread can finish before the next one starts.
                    with file_lock(str(self.path)):
                        manager.apply_update(uid, {"status": "done", "take": take})
                    if take % 4 == int(uid):
                        with file_lock(str(self.path)):
                            manager.save_compacted(manager.get_rows())
            except ValueError:
                turn.abort()  # Release the other threads at once.
                raise

        with ThreadPoolExecutor(4) as pool:
            writers = [pool.submit(write, row["uid"]) for row in self.rows]
            self.assertEqual([writer.exception(60) for writer in writers], [None] * 4)
        self.assertEqual(self.manager().get_rows(), [dict(row, status="done", take=7) for row in self.rows])


if __name__ == "__main__":
    unittest.main()
