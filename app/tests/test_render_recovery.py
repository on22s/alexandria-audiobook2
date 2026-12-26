"""A stopped render can keep only the finished take it started with."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import app
import publication_chunks
import take_retention
from chunk_status_journal import get_chunk_status_journal_path
from lora_evidence import GENERATION_FILES
from project import ProjectManager
from tests import hypothesis_profile  # noqa: F401 - install the shared settings
from tests.property_rules_state_harness import IsolatedAppSession, write_tiny_wav
from tests.test_issue_3942_stuck_chunk_restore import _HELPER, _publish_proven_row
from utils import file_lock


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
           journal=st.booleans(), change=st.sampled_from(
               ["none", "missing", "replace", "truncate", "text", "revision", "voice", "unrelated_voice", "reference"]))
    @example(prior="done", journal=True, change="none")
    @example(prior="done", journal=False, change="none")
    @example(prior="done", journal=True, change="voice")
    @example(prior="done", journal=False, change="unrelated_voice")
    @example(prior="done", journal=True, change="reference")
    def test_only_the_same_finished_take_survives_restart(self, prior, journal, change):
        original_voices = {"NARRATOR": {"type": "custom", "voice": "Ryan"}}
        reference = self.root / "reference.wav"
        if change == "reference":
            write_tiny_wav(reference)
            original_voices = {"NARRATOR": {"type": "clone", "ref_audio": str(reference), "ref_text": "A reference."}}
        voice_path = Path(self.manager.voice_config_path)
        voice_path.write_text(json.dumps(original_voices))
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
        elif change == "voice":
            voice_path.write_text(json.dumps({"NARRATOR": {"type": "custom", "voice": "Eric"}}))
        elif change == "unrelated_voice":
            voice_path.write_text(json.dumps({**original_voices, "Other": {"type": "custom", "voice": "Eric"}}))
        elif change == "reference":
            write_tiny_wav(reference, frames=1200)
        expected = "done" if prior == "done" and change in ("none", "unrelated_voice") else "pending"
        after = self.restart()
        self.assertEqual(expected, after["status"])
        self.assertNotIn("_prior_done", after)
        if expected == "done":
            self.assertEqual(self.row, after)
            self.assertEqual(self.original, self.path.read_bytes())

    def test_bad_files_never_prove_a_finished_take_even_on_live_cancel(self):
        other = self.root / "other.wav"
        other.write_bytes(self.original)
        for case in ("intact", "inside", "outside", "parent", "directory", "corrupt", "symlink", "hardlink", "missing",
                     "edited", "voice", "speech_failure"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                manager = ProjectManager(folder)
                path = Path(folder) / self.row["audio_path"]
                rel = self.row["audio_path"]
                if case == "inside":
                    rel = "other.wav"
                    (Path(folder) / rel).write_bytes(self.original)
                elif case == "outside":
                    rel = str(other)
                elif case == "parent":
                    rel = "voicelines/../other.wav"
                    (Path(folder) / "other.wav").write_bytes(self.original)
                elif case == "directory":
                    path.mkdir()
                elif case == "hardlink":
                    path.hardlink_to(other)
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
                voice_path = Path(manager.voice_config_path)
                voice_path.write_text(json.dumps({"NARRATOR": {"type": "custom", "voice": "Ryan"}}))
                if case == "speech_failure":
                    row["speech_verification_failure"] = {"status": "corroborated_content_difference"}
                manager.save_chunks([row])
                manager._update_generation_fields(row, status="generating")
                if case == "missing":
                    path.unlink()
                elif case == "edited":
                    path.write_bytes(self.original[:-2] + b"xx")
                elif case == "voice":
                    voice_path.write_text(json.dumps({"NARRATOR": {"type": "custom", "voice": "Eric"}}))
                manager._restore_cancelled_generation(row)
                after = manager.load_chunks()[0]
                self.assertEqual("done" if case in ("intact", "inside") else "pending", after["status"])
                self.assertNotIn("_prior_done", after)

    def test_active_timeline_voice_follows_uid_on_live_cancel(self):
        first = dict(self.row, uid="anchor", audio_path=None, status="pending")
        second = dict(self.row, id=1)
        card = {"type": "custom", "voice": "Aiden",
                "version_timeline": [{"from_index": 90, "from_uid": "line", "version_id": "current"}]}
        for changed in ("current", "other"):
            with self.subTest(changed=changed):
                versions = {"current": {"voice": "Ryan"}, "other": {"voice": "Vivian"}}
                config = {"NARRATOR": {**card, "versions": versions}}
                path = Path(self.manager.voice_config_path)
                path.write_text(json.dumps(config))
                self.manager.save_chunks([first, second])
                journal = self.manager._get_status_journal_locked()
                journal.ensure_writable()
                with patch.object(journal, "get_rows", side_effect=AssertionError("copied every line")):
                    self.manager._update_generation_fields(second, status="generating")
                    versions[changed]["voice"] = "Eric"
                    path.write_text(json.dumps(config))
                    self.manager._restore_cancelled_generation(second)
                rows = ProjectManager(str(self.root)).load_chunks()
                self.assertEqual(first, rows[0])
                self.assertEqual("pending" if changed == "current" else "done", rows[1]["status"])
                self.assertNotIn("_prior_done", rows[1])

    def test_replacement_of_lora_weights_at_the_same_path_requires_render(self):
        adapter = self.root / "adapter"
        adapter.mkdir()
        for name in GENERATION_FILES:
            (adapter / name).write_bytes(b"original")
        (self.root / "manifest.json").write_text(json.dumps([{"id": "adapter", "previous_ids": ["old"]}]))
        Path(self.manager.voice_config_path).write_text(json.dumps(
            {"NARRATOR": {"type": "lora", "adapter_path": str(self.root / "old")}}))
        self.start()
        self.assertEqual(self.row, self.restart())
        self.start(True)
        replacement = self.root / "replacement"
        replacement.write_bytes(b"modified")
        replacement.replace(adapter / "adapter_model.safetensors")
        self.assertEqual("pending", self.restart()["status"])

    def test_legacy_publication_elsewhere_in_book_and_live_publication_checks(self):
        with _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
            published, _ = _publish_proven_row(root, manager)
            moved = root / "recordings" / "prior.wav"
            moved.parent.mkdir()
            (root / published["audio_path"]).rename(moved)
            prior = {**published, "audio_path": "recordings/prior.wav"}
            manager.save_chunks([{**prior, "status": "generating"}])
            with patch.object(app, "project_manager", manager):
                self.assertEqual(1, app.reset_stuck_chunks())
            self.assertEqual(prior, manager.load_chunks()[0])
            for batch_seed in (42, 7):
                with self.subTest(batch_seed=batch_seed):
                    manager._update_generation_fields(prior, status="generating")
                    settings = Path(manager.config_path)
                    config = json.loads(settings.read_text())
                    config["tts"]["batch_seed"] = batch_seed
                    settings.write_text(json.dumps(config))
                    manager.invalidate_config_cache()
                    manager._restore_cancelled_generation(prior)
                    after = manager.load_chunks()[0]
                    self.assertEqual("done" if batch_seed == 42 else "pending", after["status"])
                    self.assertNotIn("_prior_done", after)

    def test_legacy_publication_must_survive_decoding_unchanged(self):
        with _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
            published, _ = _publish_proven_row(root, manager)
            manager.save_chunks([{**published, "status": "generating"}])
            replacement = root / "replacement.wav"
            write_tiny_wav(replacement)
            with patch.object(app, "project_manager", manager), patch(
                    "publication_chunks.validate_generated_audio",
                    side_effect=lambda *_: replacement.replace(root / published["audio_path"])) as decode:
                self.assertEqual(1, app.reset_stuck_chunks())
            decode.assert_called_once()
            self.assertEqual("pending", manager.load_chunks()[0]["status"])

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
        with patch("publication_chunks.validate_generated_audio", side_effect=lambda *_: replacement.replace(self.path)) as decode:
            self.assertEqual("pending", self.restart()["status"])
        decode.assert_called_once()

    def test_unowned_worker_cleanup_keeps_the_old_take(self):
        prior = self.start(True)
        self.assertEqual((1, []), self.manager._reset_captured_generations({0: prior}, [0], set()))
        self.assertEqual(self.row, self.manager.load_chunks()[0])

    def write_voice(self, kind):
        """Save a voice of this kind. -> the files that it needs."""
        voice, files = {"type": "custom", "voice": "Ryan"}, []
        if kind == "clone":
            files = [self.root / "reference.wav"]
            voice = {"type": "clone", "ref_audio": str(files[0]), "ref_text": "A reference."}
        elif kind == "lora":
            folder = self.root / "models" / "adapter"
            files = [folder / name for name in GENERATION_FILES]
            voice = {"type": "lora", "adapter_path": str(folder)}
        for file in files:
            file.parent.mkdir(parents=True, exist_ok=True)
            write_tiny_wav(file)
        Path(self.manager.voice_config_path).write_text(json.dumps({"NARRATOR": voice}))
        return files

    @staticmethod
    def move_disk(stack):
        """Give every file another device number, as a reboot does on btrfs, NFS and FUSE."""
        def shift(read):
            def moved(*args):
                version = read(*args)
                return None if version is None else (version[0] + 1, *version[1:])
            return moved
        for module, name in ((take_retention, "_version"), (publication_chunks, "get_chunk_state_file_version")):
            stack.enter_context(patch.object(module, name, shift(getattr(module, name))))

    def test_a_reboot_that_renumbers_the_disk_keeps_the_finished_take(self):
        for kind in ("custom", "clone", "lora"):
            with self.subTest(kind=kind), ExitStack() as stack:
                self.write_voice(kind)
                self.start()
                self.move_disk(stack)
                self.assertEqual(self.row, self.restart())
        with _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner(), ExitStack() as stack:
            published, _ = _publish_proven_row(root, manager)
            manager._update_generation_fields(published, status="generating", error=None)
            self.move_disk(stack)
            with patch.object(app, "project_manager", manager):
                self.assertEqual(1, app.reset_stuck_chunks())
            after = manager.load_chunks()[0]
            self.assertEqual(("done", published["audio_path"]), (after["status"], after["audio_path"]))

    def test_touch_or_permission_changes_keep_the_recording(self):
        for change in (lambda: self.path.chmod(0o600), lambda: os.utime(self.path)):
            for live in (False, True):
                with self.subTest(change=change, live=live):
                    prior = self.start()
                    change()
                    if live:
                        self.manager._restore_cancelled_generation(prior)
                    self.assertEqual(self.row, self.manager.load_chunks()[0] if live else self.restart())

        self.start()
        replacement = self.path.with_name("copy.wav")
        replacement.write_bytes(self.original)
        replacement.replace(self.path)
        self.assertEqual("pending", self.restart()["status"])

    def test_a_voice_file_missing_at_both_ends_keeps_the_recording(self):
        for kind in ("clone", "lora"):
            for change in ("none", "appears", "disappears"):
                with self.subTest(kind=kind, change=change):
                    files = self.write_voice(kind)
                    if change != "disappears":
                        files[0].unlink()
                    prior = self.start()
                    if change == "appears":
                        write_tiny_wav(files[0])
                    elif change == "disappears":
                        files[0].unlink()
                    self.manager._restore_cancelled_generation(prior)
                    self.assertEqual("done" if change == "none" else "pending", self.manager.load_chunks()[0]["status"])
                    self.manager.save_chunks([self.row])

    def test_a_busy_adapter_list_does_not_hold_up_the_lines(self):
        files = self.write_voice("lora")
        with file_lock(str(files[0].parents[1] / "manifest.json")):
            begin = time.monotonic()
            self.start()
            self.assertLess(time.monotonic() - begin, 5)
        self.assertEqual(self.row, self.restart())

    def test_a_voice_file_that_cannot_be_read_never_finishes_a_line(self):
        for journal in (False, True):
            with self.subTest(journal=journal):
                prior = self.start(journal)
                saved = Path(self.manager.voice_config_path).read_text()
                Path(self.manager.voice_config_path).write_text("{")
                self.manager._restore_cancelled_generation(prior)
                self.assertEqual("pending", self.manager.load_chunks()[0]["status"])
                Path(self.manager.voice_config_path).write_text(saved)
                self.manager.save_chunks([self.row])

    def test_idle_cancel_leaves_a_line_that_changed_after_its_check(self):
        session = IsolatedAppSession(lambda folder: write_tiny_wav(folder / self.row["audio_path"]))
        self.addCleanup(session.close)
        manager = session.manager
        manager.save_chunks([self.row])
        manager._update_generation_fields(self.row, status="generating", error=None)
        check = publication_chunks.get_interrupted_chunk_statuses

        def change_after_check(*args):
            statuses = check(*args)
            manager._update_chunk_fields_by_uid("line", audio_revision="second")
            return statuses
        with patch.object(publication_chunks, "get_interrupted_chunk_statuses", change_after_check):
            self.assertEqual(0, session.client.post("/api/cancel_audio").json()["reset_chunks"])
        self.assertEqual("generating", manager.load_chunks()[0]["status"])

    def test_live_cancel_does_not_settle_a_newer_revision(self):
        for journal in (False, True):
            with self.subTest(journal=journal):
                self.manager.save_chunks([self.row])
                prior = self.start(journal)
                update = self.manager._update_chunk_fields_by_uid

                def change_before_write(uid, *, update=update, **fields):
                    if fields.get("required_status") == "generating":
                        update(uid, audio_revision="second")
                    return update(uid, **fields)

                with patch.object(self.manager, "_update_chunk_fields_by_uid", change_before_write):
                    self.assertIsNone(self.manager._restore_cancelled_generation(prior))
                row = self.manager.load_chunks()[0]
                self.assertEqual(("generating", "second"), (row["status"], row["audio_revision"]))

    def test_edit_returns_the_settled_row_without_the_marker(self):
        self.start(True)
        edited = self.manager.update_chunk(0, {"text": "Revised."})
        self.assertEqual("pending", edited["status"])
        self.assertNotIn("_prior_done", edited)
        self.assertEqual(self.manager.load_chunks()[0], edited)

    def test_live_cancel_checks_the_voice_after_decoding(self):
        for kind in ("custom", "clone", "lora"):
            with self.subTest(kind=kind):
                self.manager.save_chunks([self.row])
                files = self.write_voice(kind)
                prior = self.start(True)
                decode = publication_chunks.validate_generated_audio

                def change_voice(*args, decode=decode, files=files):
                    result = decode(*args)
                    if files:
                        write_tiny_wav(files[0], frames=1079)
                    else:
                        Path(self.manager.voice_config_path).write_text(json.dumps(
                            {"NARRATOR": {"type": "custom", "voice": "Eric"}}))
                    return result

                with patch.object(publication_chunks, "validate_generated_audio", change_voice):
                    self.manager._restore_cancelled_generation(prior)
                self.assertEqual("pending", self.manager.load_chunks()[0]["status"])

    def test_the_last_decode_can_change_the_first_voice(self):
        reference, = self.write_voice("clone")
        second = dict(self.row, id=1, uid="second", speaker="Other", audio_path="other.wav")
        write_tiny_wav(self.root / second["audio_path"])
        self.manager.save_chunks([self.row, second])
        for row in (self.row, second):
            self.manager._update_generation_fields(row, status="generating")
        decode = publication_chunks.validate_generated_audio

        def change_voice(path, label):
            result = decode(path, label)
            if Path(path).name == "other.wav":
                write_tiny_wav(reference, frames=1149)
            return result

        with patch.object(publication_chunks, "validate_generated_audio", change_voice), \
                patch.object(app, "project_manager", self.manager):
            self.assertEqual(2, app.reset_stuck_chunks())
        self.assertEqual(["pending", "done"], [row["status"] for row in self.manager.load_chunks()])

    def test_clone_uses_the_served_reference_under_an_old_name_or_link(self):
        models = self.root / "models"
        current = models / "current" / "sample.wav"
        current.parent.mkdir(parents=True)
        (models / "manifest.json").write_text(json.dumps([{"id": "current", "previous_ids": ["old"]}]))
        paths = [models / "old" / current.name]
        ordinary_link = self.root / "link.wav"
        try:
            ordinary_link.symlink_to(current)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
        else:
            paths.append(ordinary_link)
        for path in paths:
            with self.subTest(path=path):
                self.manager.save_chunks([self.row])
                write_tiny_wav(current)
                Path(self.manager.voice_config_path).write_text(json.dumps(
                    {"NARRATOR": {"type": "clone", "ref_audio": str(path), "ref_text": "Voice."}}))
                self.start()
                self.assertEqual(self.row, self.restart())
                self.start(True)
                write_tiny_wav(current, frames=1179)
                self.assertEqual("pending", self.restart()["status"])

    def test_permission_changes_and_same_size_voice_edits_are_distinct(self):
        for kind in ("clone", "lora"):
            with self.subTest(kind=kind):
                self.manager.save_chunks([self.row])
                asset = self.write_voice(kind)[0]
                self.start()
                asset.chmod(0o600)
                self.assertEqual(self.row, self.restart())
                self.start()
                before = asset.stat()
                asset.write_bytes(asset.read_bytes()[:-2] + b"zz")
                os.utime(asset, ns=(before.st_atime_ns, before.st_mtime_ns))
                self.assertEqual("pending", self.restart()["status"])

    def test_voice_change_while_the_status_is_staged_prevents_restoration(self):
        import project
        from chunk_status_journal import ChunkStatusJournal
        from routers import editor

        for route in ("restart", "idle", "live"):
            for journal in (False, True):
                with self.subTest(route=route, journal=journal), ExitStack() as stack:
                    self.manager.save_chunks([self.row])
                    self.write_voice("custom")
                    prior = self.start(journal)
                    owner, name = ((ChunkStatusJournal, "_append") if journal and route != "restart"
                                   else (project, "atomic_json_write"))
                    save = getattr(owner, name)

                    def change_and_save(*args, save=save, **kwargs):
                        Path(self.manager.voice_config_path).write_text(json.dumps(
                            {"NARRATOR": {"type": "custom", "voice": "Eric"}}))
                        return save(*args, **kwargs)

                    stack.enter_context(patch.object(owner, name, change_and_save))
                    if route == "live":
                        self.manager._restore_cancelled_generation(prior)
                    elif route == "restart":
                        self.restart()
                    else:
                        for key, value in (("DATA_DIR", str(self.root)), ("project_manager", self.manager),
                                           ("SCRIPT_PATH", str(self.root / "annotated_script.json"))):
                            stack.enter_context(patch.object(editor, key, value))
                        self.assertEqual(1, editor._apply_audio_cancel()["reset_chunks"])
                    self.assertEqual("pending", ProjectManager(str(self.root)).load_chunks()[0]["status"])
