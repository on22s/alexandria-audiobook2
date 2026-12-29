"""Native durable replay, interruption and identity boundaries for chunk deltas."""
from contextlib import ExitStack
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

import adapter_publication
import chunk_status_journal as journal
import project_scope_files
from tests import hypothesis_profile  # noqa: F401 - activate the shared CI profile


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


if __name__ == "__main__":
    unittest.main()
