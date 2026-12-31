"""Journal integration preserves live edits, published PCM and book ownership."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import soundfile as sf
from hypothesis import example, given, strategies as st

import chunk_status_journal as journal
from book_state_transaction import ensure_book_state
from project import ProjectManager
from chunk_status_journal import get_chunk_status_journal_path
from take_retention import get_take_history_policy, set_take_history_policy
from tests import hypothesis_profile  # noqa: F401 - activate the shared CI profile
from utils import file_lock


class ProjectStatusJournalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manager = ProjectManager(str(self.root))
        self.rows = [{"id": i, "uid": str(i), "speaker": "Narrator", "text": "line " + str(i),
                      "status": "pending", "audio_path": None} for i in range(2)]
        self.manager.save_chunks(self.rows)
        self.journal = Path(get_chunk_status_journal_path(self.manager.chunks_path))
        def export(source, name):
            relative = "voicelines/" + name + ".wav"
            shutil.copyfile(source, self.root / relative)
            return relative
        self.manager._export_chunk_audio = export

    def run_during_generation(self, edit):
        started, proceed = threading.Event(), threading.Event()
        class Engine:
            def generate_voice(self, text, instruct, speaker, config, output):
                started.set()
                if not proceed.wait(10):
                    raise RuntimeError("test worker release timed out")
                sf.write(output, [.1] * 2400, 24000)
                return True
        self.manager.engine = Engine()
        result, errors = [], []
        def run():
            try:
                result.append(self.manager.generate_chunks_parallel([0], max_workers=1))
            except Exception as error:
                errors.append(error)
        worker = threading.Thread(target=run)
        worker.start()
        try:
            self.assertTrue(started.wait(10))
            self.assertEqual(ProjectManager(str(self.root)).load_chunks()[0]["status"], "generating")
            edit()
        finally:
            proceed.set()
            worker.join(10)
        self.assertFalse(worker.is_alive())
        return result, errors

    def test_second_manager_edit_preserves_deltas_and_same_uid_generation(self):
        self.rows[0]['outlier'] = {'old': 'advisory evidence'}
        self.manager.save_chunks(self.rows)
        result, errors = self.run_during_generation(
            lambda: ProjectManager(str(self.root)).update_chunk(1, {"text": "edited second"}))
        self.assertEqual(errors, [])
        self.assertEqual(result[0]["completed"], [0])
        final = json.loads(Path(self.manager.chunks_path).read_text())
        self.assertEqual(final[0]["status"], "done")
        self.assertIsNone(final[0]['outlier'])
        self.assertEqual(final[1]["text"], "edited second")
        self.assertFalse(self.journal.exists())
        audio, rate = sf.read(self.root / final[0]["audio_path"])
        self.assertEqual((len(audio), rate), (2400, 24000))

    def test_render_finishes_after_a_second_manager_compacts_and_starts_a_new_journal(self):
        """#4386: the finished line was refused, and its audio was lost."""
        def edit():
            second = ProjectManager(str(self.root))
            second.update_chunk(1, {"text": "edited second"})
            self.assertFalse(self.journal.exists())
            with second._chunks_lock, file_lock(second.chunks_path):
                second._get_status_journal_locked().ensure_writable()
            second._update_chunk_fields_by_uid("1", status="error", error="second manager")
            self.manager.load_chunks()  # Pin the new journal, then restart it again.
            second.update_chunk(1, {"text": "edited twice"})
            with second._chunks_lock, file_lock(second.chunks_path):
                second._get_status_journal_locked().ensure_writable()
            second._update_chunk_fields_by_uid("1", status="error", error="second manager")

        result, errors = self.run_during_generation(edit)
        self.assertEqual(errors, [])
        self.assertEqual(result[0]["completed"], [0])
        final = json.loads(Path(self.manager.chunks_path).read_text())
        self.assertEqual(final[0]["status"], "done")
        self.assertEqual((final[1]["text"], final[1]["status"], final[1]["error"]),
                         ("edited twice", "error", "second manager"))
        self.assertFalse(self.journal.exists())
        audio, rate = sf.read(self.root / final[0]["audio_path"])
        self.assertEqual((len(audio), rate), (2400, 24000))

    def test_render_finishes_after_second_manager_restart_during_backward_clock_step(self):
        """#4386: a backward wall-clock step that recovers before completion must not lock out a render."""
        t0 = 1_700_000_000_000_000_000
        clock = [t0]

        def edit():
            clock[0] = t0 - 500_000_000
            second = ProjectManager(str(self.root))
            second.update_chunk(1, {"text": "edited during ntp step"})
            with second._chunks_lock, file_lock(second.chunks_path):
                second._get_status_journal_locked().ensure_writable()
            second._update_chunk_fields_by_uid("1", status="error", error="second manager")
            clock[0] = t0 + 1_500_000_000

        with patch.object(time, "time_ns", side_effect=lambda: clock[0]):
            result, errors = self.run_during_generation(edit)
        self.assertEqual(errors, [])
        self.assertEqual(result[0]["completed"], [0])
        final = json.loads(Path(self.manager.chunks_path).read_text())
        self.assertEqual(final[0]["status"], "done")
        self.assertEqual((final[1]["text"], final[1]["status"], final[1]["error"]),
                         ("edited during ntp step", "error", "second manager"))
        self.assertFalse(self.journal.exists())
        audio, rate = sf.read(self.root / final[0]["audio_path"])
        self.assertEqual((len(audio), rate), (2400, 24000))

    def test_missing_or_corrupt_counter_between_journals_preserves_finished_chunk(self):
        """A lost or damaged counter starts a fresh epoch so an older gen-2 journal cannot overwrite chunk 1."""
        for damage in ("missing", "corrupt"):
            with self.subTest(damage=damage):
                self.manager.save_chunks(self.rows)
                self.journal.unlink(missing_ok=True)
                gen_path = self.root / ".chunks.json.status.jsonl.generation"
                gen_path.unlink(missing_ok=True)

                pm1 = ProjectManager(str(self.root))
                def start_journal(pm):
                    with pm._chunks_lock, file_lock(pm.chunks_path):
                        pm._get_status_journal_locked().ensure_writable()

                start_journal(pm1)
                pm1._update_chunk_fields_by_uid("0", status="generating")
                pm1._update_chunk_fields_by_uid("0", status="pending")
                pm1.save_chunks(pm1.load_chunks())

                start_journal(pm1)
                pm1._update_chunk_fields_by_uid("0", status="generating")
                old_snap = Path(pm1.chunks_path).read_bytes()
                old_j2 = self.journal.read_bytes()
                pm1._update_chunk_fields_by_uid("0", status="pending")
                pm1.save_chunks(pm1.load_chunks())
                self.assertFalse(self.journal.exists())

                if damage == "missing":
                    gen_path.unlink()
                else:
                    gen_path.write_bytes(b"corrupt")

                pm2 = ProjectManager(str(self.root))
                start_journal(pm2)
                pm2._update_chunk_fields_by_uid("1", status="done", audio_path="voicelines/kept.wav")
                self.assertEqual(Path(pm2.chunks_path).read_bytes(), old_snap)

                reader = ProjectManager(str(self.root))
                self.assertEqual(reader.load_chunks()[1]["audio_path"], "voicelines/kept.wav")
                self.journal.write_bytes(old_j2)
                with self.assertRaisesRegex(ValueError, "outside this journal"):
                    reader.load_chunks()
                with self.assertRaisesRegex(ValueError, "outside this journal"):
                    reader._update_chunk_fields_by_uid("0", error="later")

    def test_completion_preserves_valid_external_journal_edits(self):
        snapshot = Path(self.manager.chunks_path)
        original = snapshot.read_bytes()
        save = self.manager._save_chunks_locked

        def edit_journal():
            nonlocal edited
            before = self.journal.stat()
            data = self.journal.read_bytes()
            edited = data.replace(b"voicelines/old.wav", b"voicelines/new.wav")
            self.assertNotEqual(edited, data)
            target = self.journal.with_suffix(".new") if replace else self.journal
            target.write_bytes(edited)
            os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
            if replace:
                target.replace(self.journal)
            self.assertEqual(self.journal.stat().st_mtime_ns, before.st_mtime_ns)
            self.assertEqual(self.journal.stat().st_ino != before.st_ino, replace)

        def render(*args):
            active = self.manager._get_status_journal_locked()
            active.apply_update("0", {"status": "done", "audio_path": "voicelines/old.wav"})
            if before_read:
                edit_journal()

        def save_after_read(rows, **kwargs):
            if not before_read:
                self.assertEqual(rows[0]["audio_path"], "voicelines/old.wav")
                edit_journal()
            save(rows, **kwargs)

        for replace in (False, True):
            for before_read in (False, True):
                with self.subTest(replace=replace, before_read=before_read):
                    snapshot.write_bytes(original)
                    self.journal.unlink(missing_ok=True)
                    edited = None
                    with patch.object(self.manager, "_generate_chunks_parallel_with_status_journal", render), \
                            patch.object(self.manager, "_save_chunks_locked", save_after_read), \
                            self.assertRaisesRegex(ValueError, "outside"):
                        self.manager.generate_chunks_parallel([0], max_workers=1)
                    self.assertEqual(snapshot.read_bytes(), original)
                    self.assertEqual(self.journal.read_bytes(), edited)
                    self.assertEqual(ProjectManager(str(self.root)).load_chunks()[0]["audio_path"],
                                     "voicelines/new.wav")

    def test_editing_target_rejects_old_audio_without_reverting_edit(self):
        result, errors = self.run_during_generation(
            lambda: ProjectManager(str(self.root)).update_chunk(0, {"text": "new input"}))
        self.assertEqual(errors, [])
        self.assertEqual(result[0]["completed"], [])
        self.assertEqual(len(result[0]["failed"]), 1)
        row = self.manager.load_chunks()[0]
        self.assertEqual(row["text"], "new input")
        self.assertEqual(row["status"], "pending")
        self.assertIsNone(row["audio_path"])
        self.assertEqual(list((self.root / "voicelines").iterdir()), [])

    def start_journal(self, root):
        manager = ProjectManager(root)
        manager.save_chunks(self.rows)
        with manager._chunks_lock, file_lock(manager.chunks_path):
            manager._get_status_journal_locked().ensure_writable()
        manager._update_chunk_fields_by_uid("0", status="done", audio_path="voicelines/old.wav")
        return manager

    def test_final_publication_callback_preserves_edited_journal_before_snapshot_rename(self):
        for replace in (False, True):
            with self.subTest(replace=replace), tempfile.TemporaryDirectory() as root:
                self.check_publication_callback(root, replace)

    def check_publication_callback(self, root, replace):
        manager = self.start_journal(root)
        rows = manager.load_chunks()
        snapshot = Path(manager.chunks_path)
        original = snapshot.read_bytes()
        path = Path(get_chunk_status_journal_path(snapshot))
        calls, edited = 0, None

        def guard():
            nonlocal calls, edited
            calls += 1
            if calls == 2:
                data = path.read_bytes()
                self.assertEqual(json.loads(data.splitlines()[-1])["type"], "compact")
                edited = data.replace(b"voicelines/old.wav", b"voicelines/new.wav")
                self.assertNotEqual(edited, data)
                target = path.with_suffix(".new") if replace else path
                target.write_bytes(edited)
                if replace:
                    target.replace(path)

        with self.assertRaisesRegex(ValueError, "outside"):
            manager.save_chunks(rows, before_replace=guard)
        self.assertEqual(calls, 2)
        self.assertEqual(snapshot.read_bytes(), original)
        self.assertEqual(path.read_bytes(), edited)
        with self.assertLogs(journal.logger, level="WARNING"):
            recovered = ProjectManager(root).load_chunks()
        self.assertEqual(recovered[0]["audio_path"], "voicelines/new.wav")

    def test_identical_snapshot_keeps_final_callback_edit_replayable(self):
        for replace in (False, True):
            with self.subTest(replace=replace), tempfile.TemporaryDirectory() as root:
                self.check_identical_snapshot_edit(root, replace)

    def start_identical_journal(self, root):
        manager = ProjectManager(root)
        snapshot = Path(manager.chunks_path)
        path = Path(get_chunk_status_journal_path(snapshot))
        done = {"status": "done", "audio_path": "voicelines/old.wav"}
        # Use the exact compaction encoding, including LF on Windows.
        original = json.dumps([dict(self.rows[0], **done), self.rows[1]], indent=2).encode()
        snapshot.write_bytes(original)
        with manager._chunks_lock, file_lock(manager.chunks_path):
            manager._get_status_journal_locked().ensure_writable()
        manager._update_chunk_fields_by_uid("0", **done)
        return manager, snapshot, path, original

    def check_identical_snapshot_edit(self, root, replace):
        manager, snapshot, path, original = self.start_identical_journal(root)
        rows = manager.load_chunks()
        self.assertEqual(json.dumps(rows, ensure_ascii=False, indent=2).encode(), original)
        before = snapshot.stat()
        calls, edited = 0, None

        def guard():
            nonlocal calls, edited
            calls += 1
            if calls == 2:
                data = path.read_bytes()
                edited = data.replace(b"voicelines/old.wav", b"voicelines/new.wav")
                self.assertNotEqual(edited, data)
                target = path.with_suffix(".new") if replace else path
                target.write_bytes(edited)
                if replace:
                    target.replace(path)

        with self.assertRaisesRegex(ValueError, "outside"):
            manager.save_chunks(rows, before_replace=guard)
        self.assertEqual(calls, 2)
        self.assertTrue(os.path.samestat(before, snapshot.stat()))
        self.assertEqual(snapshot.read_bytes(), original)
        self.assertEqual(path.read_bytes(), edited)
        fresh = ProjectManager(root)
        recovered = fresh.load_chunks()
        self.assertEqual(recovered[0]["audio_path"], "voicelines/new.wav")
        fresh.save_chunks(recovered)
        self.assertFalse(path.exists())
        self.assertEqual(json.loads(snapshot.read_bytes()), recovered)

    def test_refused_first_guard_invalidates_identical_snapshot_for_reads_and_updates(self):
        root = str(self.root)
        _, snapshot, path, original = self.start_identical_journal(root)
        manager = ProjectManager(root)
        version = journal._get_cache_version
        prior = version(path)
        changed = path.read_bytes().replace(b"old.wav", b"new.wav")
        calls = 0

        def same_tick(candidate):
            current = version(candidate)
            if candidate == path and current is not None:
                return (*current[:3], *prior[3:])
            return current

        def edit():
            nonlocal calls
            calls += 1
            path.write_bytes(changed)

        # The cached files are old enough for a metadata-only hit unless
        # refusal of the first guard invalidates the cache.
        with patch.object(time, "time_ns", return_value=time.time_ns() + 60_000_000_000), \
                patch.object(journal, "_get_cache_version", same_tick):
            rows = manager.load_chunks()
            self.assertEqual(rows[0]["audio_path"], "voicelines/old.wav")
            with self.assertRaisesRegex(ValueError, "outside"):
                manager.save_chunks(rows, before_replace=edit)
            self.assertEqual(calls, 1)
            with self.subTest(operation="reload"), self.assertRaisesRegex(ValueError, "outside"):
                manager.load_chunks()
            with self.subTest(operation="update"), self.assertRaisesRegex(ValueError, "outside"):
                manager._update_chunk_fields_by_uid("1", status="done")
        self.assertEqual(snapshot.read_bytes(), original)
        self.assertEqual(path.read_bytes(), changed)
        self.assertEqual(ProjectManager(root).load_chunks()[0]["audio_path"], "voicelines/new.wav")

    def test_append_rechecks_the_committed_prefix_across_watch_and_sync(self):
        phases = ["guard", "fsync"]
        if sys.platform == "linux":
            phases.append("registration")
        for phase in phases:
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as root:
                self.check_append_race(root, phase)

    def check_append_race(self, root, phase):
        manager = self.start_journal(root)
        if phase == "registration":
            manager = ProjectManager(root)  # First append will arm the watch.
        path = Path(get_chunk_status_journal_path(manager.chunks_path))
        original = path.read_bytes()
        version = journal._get_cache_version
        prior = version(path)
        watch, sync = journal._JournalWatch, os.fsync
        guards, edits = 0, 0

        def same_tick(candidate):
            current = version(candidate)
            if candidate == path and current is not None:
                return (*current[:3], *prior[3:])
            return current

        def edit():
            nonlocal edits
            edits += 1
            with path.open("r+b") as stream:
                stream.seek(original.index(b"old.wav"))
                stream.write(b"new.wav")

        def arm(candidate):
            if phase == "registration":
                edit()
            return watch(candidate)

        def guard():
            nonlocal guards
            guards += 1
            if phase == "guard" and guards == 2:
                edit()

        def flush(fd):
            if phase == "fsync" and os.path.samestat(os.fstat(fd), path.stat()):
                edit()
            sync(fd)

        with patch.object(journal, "_get_cache_version", same_tick), \
                patch.object(journal, "_JournalWatch", arm), patch.object(os, "fsync", flush):
            with self.assertRaisesRegex(ValueError, "outside"):
                manager._update_chunk_fields_by_uid("1", status="done", before_update=guard)
            self.assertEqual((guards, edits), (2, 1))
            with self.assertRaisesRegex(ValueError, "outside"):
                manager.load_chunks()
        saved = path.read_bytes()
        changed = original.replace(b"old.wav", b"new.wav")
        if phase == "fsync":
            self.assertTrue(saved.startswith(changed))
            self.assertEqual(json.loads(saved[len(changed):])["uid"], "1")
        else:
            self.assertEqual(saved, changed)
        self.assertEqual(ProjectManager(root).load_chunks()[0]["audio_path"], "voicelines/new.wav")

    def test_failed_append_sync_keeps_the_previous_committed_digest(self):
        manager = self.start_journal(str(self.root))
        original = self.journal.read_bytes()
        with patch.object(os, "fsync", side_effect=OSError("sync failed")), \
                self.assertRaisesRegex(OSError, "sync failed"):
            manager._update_chunk_fields_by_uid("1", status="done")
        data = self.journal.read_bytes()
        self.assertTrue(data.startswith(original))
        self.assertEqual(json.loads(data[len(original):])["uid"], "1")
        changed = data.replace(b"old.wav", b"new.wav")
        self.journal.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "outside"):
            manager.load_chunks()
        self.assertEqual(self.journal.read_bytes(), changed)
        self.assertEqual(ProjectManager(str(self.root)).load_chunks()[0]["audio_path"], "voicelines/new.wav")

    @given(detail=st.text(max_size=32))
    @example(detail="retry")
    def test_second_writer_append_is_adopted_for_update_but_not_stale_compaction(self, detail):
        with tempfile.TemporaryDirectory() as root:
            first = self.start_journal(root)
            stale = ProjectManager(root)
            rows = stale.load_chunks()
            second = ProjectManager(root)
            second._update_chunk_fields_by_uid("1", status="error", error=detail)
            path = Path(get_chunk_status_journal_path(first.chunks_path))
            extended = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "outside"):
                stale.save_chunks(rows)
            self.assertEqual(path.read_bytes(), extended)
            first._update_chunk_fields_by_uid("0", audio_revision="revision")
            self.assertTrue(path.read_bytes().startswith(extended))
            expected = [dict(rows[0], audio_revision="revision"),
                        dict(rows[1], status="error", error=detail)]
            self.assertEqual(first.load_chunks(), expected)
            self.assertEqual(ProjectManager(root).load_chunks(), expected)
            first.save_chunks(expected)
            self.assertFalse(path.exists())
            self.assertEqual(json.loads(Path(first.chunks_path).read_bytes()), expected)

    def test_changed_book_refuses_publication_and_preserves_old_journal(self):
        def change_book():
            (self.root / "state.json").write_text('{"active_book_id":"different"}')
        result, errors = self.run_during_generation(change_book)
        self.assertEqual(result, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("generation inputs changed", str(errors[0]))
        self.assertTrue(self.journal.exists())
        self.assertEqual(list((self.root / "voicelines").iterdir()), [])
        (self.root / "state.json").unlink()
        self.assertEqual(self.manager.load_chunks()[0]["status"], "generating")

    @given(detail=st.text(max_size=32))
    @example(detail="retry")
    def test_take_history_lookup_cannot_authorize_a_stale_save(self, detail):
        with tempfile.TemporaryDirectory() as root:
            first = self.start_journal(root)
            with ensure_book_state(root):
                policy = set_take_history_policy(first, True, get_take_history_policy(root)["revision"])
            self.assertTrue(policy["enabled"])
            stale = first.load_chunks()
            self.assertEqual(stale[1]["status"], "pending")
            second = ProjectManager(root)
            with ensure_book_state(root):
                second._update_chunk_fields_by_uid("1", status="error", error=detail)
            snapshot = Path(first.chunks_path)
            path = Path(get_chunk_status_journal_path(snapshot))
            original, extended = snapshot.read_bytes(), path.read_bytes()
            with self.assertRaisesRegex(ValueError, "outside"):
                first.save_chunks(stale)
            self.assertEqual(snapshot.read_bytes(), original)
            self.assertEqual(path.read_bytes(), extended)
            expected = [stale[0], dict(stale[1], status="error", error=detail)]
            self.assertEqual(ProjectManager(root).load_chunks(), expected)
            current = first.load_chunks()
            self.assertEqual(current, expected)
            first.save_chunks(current)
            self.assertFalse(path.exists())
            self.assertEqual(json.loads(snapshot.read_bytes()), expected)

    @unittest.skipIf(os.name == "nt", "Native SIGKILL test requires POSIX")
    def test_process_death_after_real_pcm_publication_reloads_and_compacts(self):
        code = """import os,signal,sys,shutil
from pathlib import Path
import soundfile as sf
from project import ProjectManager
root=Path(sys.argv[1]);m=ProjectManager(str(root))
class Engine:
 def generate_voice(self,text,instruct,speaker,config,output):
  sf.write(output,[.1]*2400,24000);return True
m.engine=Engine()
def export(source,name):
 relative='voicelines/'+name+'.wav';shutil.copyfile(source,root/relative);return relative
m._export_chunk_audio=export
publish=m._publish_generated_chunk_audio
def kill_after_publication(*args):
 publish(*args);os.kill(os.getpid(),signal.SIGKILL)
m._publish_generated_chunk_audio=kill_after_publication
m.generate_chunks_parallel([0],max_workers=1)
"""
        child = subprocess.run([sys.executable, "-c", code, str(self.root)], capture_output=True, text=True)
        self.assertEqual(child.returncode, -9, child.stderr)
        manager = ProjectManager(str(self.root))
        rows = manager.load_chunks()
        self.assertEqual(rows[0]["status"], "done")
        audio, rate = sf.read(self.root / rows[0]["audio_path"])
        self.assertEqual((len(audio), rate), (2400, 24000))
        manager.update_chunk(1, {"text": "after recovery"})
        self.assertFalse(self.journal.exists())
        saved = json.loads(Path(manager.chunks_path).read_text())
        self.assertEqual(saved[0], rows[0])
        self.assertEqual(saved[1]["text"], "after recovery")

    def test_cancelled_queued_generation_is_counted_without_changing_prior_state(self):
        from concurrent.futures import Future
        for prior_status, stale in (("pending", False), ("done", False),
                                    ("error", False), ("pending", True)):
            with self.subTest(prior_status=prior_status, stale=stale):
                rows = copy.deepcopy(self.rows)
                rows[1]["status"] = prior_status
                if prior_status == "done":
                    rows[1]["audio_path"] = "voicelines/prior.wav"
                    sf.write(self.root / rows[1]["audio_path"], [.2] * 2400, 24000)
                self.manager.save_chunks(rows)
                prior = copy.deepcopy(rows[1])
                prior_bytes = ((self.root / prior["audio_path"]).read_bytes()
                               if prior.get("audio_path") else None)
                generated = []
                class Engine:
                    def generate_voice(self, text, instruct, speaker, config, output):
                        generated.append(text)
                        sf.write(output, [.1] * 2400, 24000)
                        return True
                self.manager.engine = Engine()
                class QueuedFuture(Future):
                    def cancel(self):
                        cancelled = super().cancel()
                        if cancelled:
                            self.set_running_or_notify_cancel()
                        return cancelled
                manager = self.manager
                class OrderedExecutor:
                    def __init__(self, **kwargs):
                        self.submitted = 0
                    def __enter__(self):
                        return self
                    def __exit__(self, *args):
                        pass
                    def submit(self, function, *args):
                        self.submitted += 1
                        if self.submitted == 2:
                            return QueuedFuture()
                        future = Future()
                        future.set_running_or_notify_cancel()
                        future.set_result(function(*args))
                        if stale:
                            manager.update_chunk(1, {"text": "edited queued row"})
                        return future
                with patch("concurrent.futures.ThreadPoolExecutor", OrderedExecutor):
                    result = self.manager.generate_chunks_parallel(
                        [0, 1], max_workers=2, cancel_check=lambda: True)
                self.assertEqual(result["completed"], [0])
                self.assertEqual(generated, ["line 0"])
                if stale:
                    self.assertEqual(result["cancelled"], 0)
                    self.assertEqual(len(result["failed"]), 1)
                    self.assertEqual(self.manager.load_chunks()[1]["text"], "edited queued row")
                else:
                    self.assertEqual(result["failed"], [])
                    self.assertEqual(result["cancelled"], 1)
                    self.assertEqual(self.manager.load_chunks()[1], prior)
                    if prior_bytes is not None:
                        self.assertEqual((self.root / prior["audio_path"]).read_bytes(), prior_bytes)
                self.assertFalse(self.journal.exists())

    def test_oom_retry_steps_down_and_finally_compacts_after_cancel_or_callback_failure(self):
        for mode in ("oom", "cancel", "callback_error"):
            with self.subTest(mode=mode):
                self.manager.save_chunks(copy.deepcopy(self.rows))
                attempts = {}
                class Engine:
                    def generate_voice(self, text, instruct, speaker, config, output):
                        attempts[text] = attempts.get(text, 0) + 1
                        if mode == "oom" and attempts[text] == 1:
                            raise RuntimeError("CUDA out of memory")
                        sf.write(output, [.1] * 2400, 24000)
                        return True
                self.manager.engine = Engine()
                def callback(*args):
                    if mode == "callback_error":
                        raise OSError("progress callback failed")
                with patch("gc.collect", wraps=__import__("gc").collect) as collect:
                    if mode == "callback_error":
                        with self.assertRaisesRegex(OSError, "progress callback"):
                            self.manager.generate_chunks_parallel([0, 1], max_workers=2,
                                                                  progress_callback=callback)
                    else:
                        result = self.manager.generate_chunks_parallel(
                            [0, 1], max_workers=2, cancel_check=lambda: mode == "cancel")
                        self.assertEqual(len(result["completed"]) + len(result["failed"])
                                         + result["cancelled"], 2)
                    if mode == "oom":
                        self.assertEqual(sorted(attempts.values()), [2, 2])
                        self.assertEqual(sorted(result["completed"]), [0, 1])
                        self.assertEqual(result["failed"], [])
                        collect.assert_called_once()
                self.assertFalse(self.journal.exists())
                rows = json.loads(Path(self.manager.chunks_path).read_text())
                self.assertNotIn("generating", [row["status"] for row in rows])
                for row in rows:
                    if row["status"] == "done":
                        audio, rate = sf.read(self.root / row["audio_path"])
                        self.assertEqual((len(audio), rate), (2400, 24000))


if __name__ == "__main__":
    unittest.main()
