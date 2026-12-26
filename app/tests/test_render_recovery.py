"""A stopped render can keep only the finished take it started with."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import app
from chunk_status_journal import get_chunk_status_journal_path
from project import ProjectManager
from tests import hypothesis_profile  # noqa: F401 - install the shared settings
from tests.property_rules_state_harness import write_tiny_wav
from tests.test_issue_3942_stuck_chunk_restore import _HELPER, _publish_proven_row


class RenderRecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manager = ProjectManager(directory.name)
        self.row = dict(id=0, uid="line", speaker="NARRATOR", text="A short line.", instruct="",
                        status="done", audio_path="voicelines/prior.wav", audio_revision="first", error=None)
        self.path = self.root / self.row["audio_path"]
        write_tiny_wav(self.path)
        self.original = self.path.read_bytes()
        Path(self.manager.voice_config_path).write_text(json.dumps({"NARRATOR": {"type": "custom", "voice": "Ryan"}}))
        self.manager.save_chunks([self.row])

    def start(self, journal=False):
        if journal:
            self.manager._get_status_journal_locked().ensure_writable()
        row = self.manager.load_chunks()[0]
        for _ in range(2):  # Batch reserves the row and then starts it again.
            self.manager._update_generation_fields(row, status="generating", error=None)
        return row

    def restart(self):
        fresh = ProjectManager(str(self.root))
        with patch.object(app, "project_manager", fresh):
            self.assertEqual(1, app.reset_stuck_chunks())
            self.assertEqual(0, app.reset_stuck_chunks())
        return fresh.load_chunks()[0]

    @given(prior=st.sampled_from(["done", "pending", "failed", "error"]),
           journal=st.booleans(), change=st.sampled_from(["none", "missing", "replace", "truncate", "text", "revision"]))
    @example(prior="done", journal=True, change="none")
    @example(prior="done", journal=False, change="none")
    def test_only_the_same_finished_take_survives_restart(self, prior, journal, change):
        self.path.write_bytes(self.original)
        self.manager.save_chunks([{**self.row, "status": prior}])
        self.start(journal)
        if change == "missing":
            self.path.unlink()
        elif change == "replace":
            self.path.write_bytes(self.original[:-2] + b"xx")
        elif change == "truncate":
            self.path.write_bytes(self.original[:-8])
        elif change in ("text", "revision"):
            rows = self.manager.load_chunks()
            rows[0]["text" if change == "text" else "audio_revision"] = "another"
            self.manager.save_chunks(rows)
        expected = "done" if (prior, change) == ("done", "none") else "pending"
        after = self.restart()
        self.assertEqual(expected, after["status"])
        self.assertNotIn("_prior_done", after)
        if expected == "done":
            self.assertEqual(self.row, after)
            self.assertEqual(self.original, self.path.read_bytes())

    def test_bad_files_never_prove_a_finished_take_even_on_live_cancel(self):
        other = self.root / "other.wav"
        other.write_bytes(self.original)
        for case in ("intact", "outside", "parent", "directory", "corrupt", "symlink", "missing", "edited"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                manager = ProjectManager(folder)
                path = Path(folder) / self.row["audio_path"]
                rel = self.row["audio_path"]
                if case == "outside":
                    rel = "other.wav"
                    (Path(folder) / rel).write_bytes(self.original)
                elif case == "parent":
                    rel = "voicelines/../other.wav"
                    (Path(folder) / "other.wav").write_bytes(self.original)
                elif case == "directory":
                    path.mkdir()
                elif case == "symlink":
                    try:
                        path.symlink_to(other)
                    except OSError as error:
                        if getattr(error, "winerror", None) != 1314:
                            raise
                        # Windows without link privileges still checks a real file alias.
                        path.hardlink_to(other)
                else:
                    path.write_bytes(b"broken" if case == "corrupt" else self.original)
                row = {**self.row, "audio_path": rel}
                manager.save_chunks([row])
                manager._update_generation_fields(row, status="generating")
                if case == "missing":
                    path.unlink()
                elif case == "edited":
                    path.write_bytes(self.original[:-2] + b"xx")
                manager._restore_cancelled_generation(row)
                after = manager.load_chunks()[0]
                self.assertEqual("done" if case == "intact" else "pending", after["status"])
                self.assertNotIn("_prior_done", after)

    def test_pending_or_failed_line_cannot_reuse_a_real_publication_receipt(self):
        with _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
            published, _ = _publish_proven_row(root, manager)
            for prior in ("pending", "failed", "error", "done"):
                with self.subTest(prior=prior):
                    row = {**published, "status": prior}
                    manager.save_chunks([row])
                    manager._update_generation_fields(row, status="generating", error=None)
                    with patch.object(app, "project_manager", manager):
                        self.assertEqual(1, app.reset_stuck_chunks())
                    self.assertEqual("done" if prior == "done" else "pending", manager.load_chunks()[0]["status"])

    def test_edits_and_settlement_retire_the_marker_in_snapshot_and_journal(self):
        for journal in (True, False):
            for action in ("done", "error", "cancel", "speaker", "text", "take"):
                with self.subTest(journal=journal, action=action):
                    self.manager.save_chunks([self.row])
                    prior = self.start(journal)
                    self.assertTrue(ProjectManager(str(self.root)).load_chunks()[0].get("_prior_done"))
                    if action == "cancel":
                        self.manager._restore_cancelled_generation(prior)
                    elif action in ("done", "error"):
                        self.manager._update_generation_fields(prior, status=action)
                    else:
                        self.manager.update_chunk(0, {action: 1 if action == "take" else "Changed"})
                        self.manager._restore_cancelled_generation(prior)
                    row = ProjectManager(str(self.root)).load_chunks()[0]
                    self.assertNotIn("_prior_done", row)
                    if action in ("speaker", "text", "take"):
                        self.assertEqual(("pending", None), (row["status"], row["audio_path"]))

    def test_restart_from_the_writes_before_each_provider_call(self):
        snapshot = Path(self.manager.chunks_path)
        journal = Path(get_chunk_status_journal_path(snapshot))
        for mode in ("single", "parallel", "batch"):
            with self.subTest(mode=mode):
                at_dispatch = []

                def interrupt(*args, mode=mode, at_dispatch=at_dispatch):
                    at_dispatch.append((snapshot.read_bytes(), journal.read_bytes() if journal.exists() else None))
                    return {"completed": [], "failed": [(0, "interrupted")]} if mode == "batch" else False

                self.manager.engine = SimpleNamespace(generate_voice=interrupt, generate_batch=interrupt)
                if mode == "single":
                    self.manager.generate_chunk_audio(0)
                elif mode == "parallel":
                    self.manager.generate_chunks_parallel([0], max_workers=1)
                else:
                    self.manager.generate_chunks_batch([0])
                failed = self.manager.load_chunks()[0]
                self.assertEqual("error", failed["status"])
                self.assertNotIn("_prior_done", failed)
                # Reopen the exact snapshot and journal a process death would have left.
                [(saved, delta)] = at_dispatch
                self.assertEqual(mode == "parallel", delta is not None)
                snapshot.write_bytes(saved)
                if delta is not None:
                    journal.write_bytes(delta)
                self.assertEqual(self.row, self.restart())
                self.assertEqual(self.original, self.path.read_bytes())

    def test_replacement_during_decode_cannot_be_marked_done(self):
        self.start()
        replacement = self.path.with_name("replacement.wav")
        write_tiny_wav(replacement, frames=1200)
        with patch("project.validate_generated_audio", side_effect=lambda *_: replacement.replace(self.path)) as decode:
            self.assertEqual("pending", self.restart()["status"])
        decode.assert_called_once()

    def test_unowned_worker_cleanup_keeps_the_old_take(self):
        prior = self.start(True)
        self.assertEqual((1, []), self.manager._reset_captured_generations({0: prior}, [0], set()))
        self.assertEqual(self.row, self.manager.load_chunks()[0])
