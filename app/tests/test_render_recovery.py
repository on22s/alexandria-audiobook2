"""A stopped render can keep only the finished take it started with."""
from contextlib import ExitStack
from itertools import product
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

import app
import publication_chunks
import take_retention
import utils
from audio_generation_owner import AudioGenerationCancelled
from chunk_status_journal import ChunkStatusJournal, get_chunk_status_journal_path
from lora_evidence import GENERATION_FILES
from project import ProjectManager
from pronunciation import ensure_pronunciation_snapshot
from speech_numbers import STATE_KEY as DATE_ORDER_KEY
from tests import hypothesis_profile  # noqa: F401 - install the shared settings
from tests.property_rules_state_harness import IsolatedAppSession, write_tiny_wav
from tests.test_issue_3942_stuck_chunk_restore import _HELPER, _publish_proven_row
from utils import atomic_json_write, file_lock
from voice_manifest import get_adapter_asset_snapshot
from tests.refactor_patch_helpers import get_editor_family, patch_family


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
               ["none", "missing", "copy", "replace", "truncate", "text", "revision", "voice", "unrelated_voice", "reference"]))
    @example(prior="done", journal=True, change="none")
    @example(prior="done", journal=False, change="none")
    @example(prior="done", journal=True, change="copy")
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
        elif change == "copy":
            copy = self.path.with_name("copy.wav")
            copy.write_bytes(self.original)
            copy.replace(self.path)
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
        expected = "done" if prior == "done" and change in ("none", "copy", "unrelated_voice") else "pending"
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
            audio = root / published["audio_path"]
            original = audio.read_bytes()
            for direct in (True, False):
                audio.write_bytes(original)
                write_tiny_wav(replacement)
                with patch.object(app, "project_manager", manager), patch(
                        "publication_chunks.validate_generated_audio",
                        side_effect=lambda *_: replacement.replace(audio)) as decode:
                    if direct:
                        self.assertEqual("pending", publication_chunks.get_interrupted_chunk_status(
                            manager, manager.load_chunks(), 0))
                    else:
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
        for direct in (True, False):
            self.path.write_bytes(self.original)
            write_tiny_wav(replacement, frames=1200)
            with patch("publication_chunks.validate_generated_audio",
                       side_effect=lambda *_: replacement.replace(self.path)) as decode:
                if direct:
                    self.assertEqual("pending", publication_chunks.get_interrupted_chunk_status(
                        self.manager, self.manager.load_chunks(), 0))
                else:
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

    def test_new_file_numbers_with_the_same_content_keep_the_recording(self):
        """Copy each file to simulate a disk that assigns new numbers on remount."""
        for kind in ("custom", "clone", "lora"):
            for live in (False, True):
                with self.subTest(kind=kind, live=live):
                    files = [self.path, *self.write_voice(kind)]
                    prior = self.start()
                    for file in files:
                        copy = file.with_name("copy.tmp")
                        copy.write_bytes(file.read_bytes())
                        copy.replace(file)
                    if live:
                        self.manager._restore_cancelled_generation(prior)
                    self.assertEqual(self.row, self.manager.load_chunks()[0] if live else self.restart())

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

    def test_a_busy_list_does_not_lose_a_line_whose_adapter_has_its_current_name(self):
        files = self.write_voice("lora")
        manifest = files[0].parents[1] / "manifest.json"
        manifest.write_text(json.dumps([{"id": "adapter", "previous_ids": ["old"]}]))
        for name, expected in (("adapter", "done"), ("old", "done"), ("unknown", "pending")):
            with self.subTest(name=name):
                Path(self.manager.voice_config_path).write_text(json.dumps(
                    {"NARRATOR": {"type": "lora", "adapter_path": str(manifest.parent / name)}}))
                with file_lock(str(manifest)):
                    self.start()
                self.assertEqual(expected, self.restart()["status"])
                self.manager.save_chunks([self.row])

    def test_a_catalog_change_during_the_last_reference_check_vetoes_the_first_line(self):
        folder = self.root / "adapters"
        old_reference, new_reference = (folder / name / "reference.wav" for name in ("old", "new"))
        for reference, frames in ((old_reference, 1301), (new_reference, 1343)):
            reference.parent.mkdir(parents=True)
            write_tiny_wav(reference, frames=frames)
        second_reference = self.root / "second.wav"
        write_tiny_wav(second_reference)
        other = {**self.row, "id": 1, "uid": "other", "speaker": "Other", "audio_path": "other.wav"}
        write_tiny_wav(self.root / other["audio_path"])
        manifest = folder / "manifest.json"
        atomic_json_write({
            "NARRATOR": {"type": "clone", "ref_audio": str(old_reference), "ref_text": "A test."},
            "Other": {"type": "clone", "ref_audio": str(second_reference), "ref_text": "A test."},
        }, self.manager.voice_config_path)
        self.manager.save_chunks([self.row, other])
        for row in (self.row, other):
            self.manager._update_generation_fields(row, status="generating")

        calls = 0
        observe = publication_chunks._get_voice_file_identity

        def add_catalog(path, **options):
            nonlocal calls
            if path == second_reference:
                calls += 1
                if calls == 2:
                    with file_lock(manifest):
                        atomic_json_write([{"id": "new", "previous_ids": ["old"]}], manifest)
                    self.assertEqual(new_reference.read_bytes(), get_adapter_asset_snapshot(str(old_reference))[1])
            return observe(path, **options)

        with patch.object(publication_chunks, "_get_voice_file_identity", add_catalog), \
                patch.object(app, "project_manager", self.manager):
            self.assertEqual(2, app.reset_stuck_chunks())
        self.assertEqual(["pending", "done"], [row["status"] for row in self.manager.load_chunks()])

    def test_receipt_free_recovery_compares_render_settings(self):
        for setting, value in (("language", "Japanese"), ("max_new_tokens", 1024), ("batch_seed", 7),
                               ("reproducible_takes", True), ("unrelated", None)):
            with self.subTest(setting=setting):
                self.manager.save_chunks([self.row])
                config = Path(self.manager.config_path)
                atomic_json_write({"tts": {"language": "English"}}, config)
                self.start()
                tts = {"language": "English"}
                if setting != "unrelated":
                    tts[setting] = value
                atomic_json_write({"tts": tts, "llm_failover": True}, config)
                self.assertEqual("done" if setting == "unrelated" else "pending", self.restart()["status"])

    def test_settings_saved_during_the_final_check_invalidate_the_take(self):
        for journal in (False, True):
            with self.subTest(journal=journal):
                config = Path(self.manager.config_path)
                atomic_json_write({"tts": {"language": "English"}}, config)
                self.manager.save_chunks([self.row])
                self.start(journal)
                check = publication_chunks._InterruptedStatuses._get_stale_indices
                changed = False

                def save_during_check(statuses, indices, *, check=check, config=config):
                    nonlocal changed
                    stale = check(statuses, indices)
                    if not changed:
                        changed = True
                        atomic_json_write({"tts": {"language": "Japanese"}}, config)
                    return stale

                with patch.object(publication_chunks._InterruptedStatuses, "_get_stale_indices", save_during_check):
                    self.assertEqual("pending", self.restart()["status"])
                self.assertTrue(changed)

    def test_words_changed_during_the_render_need_a_new_take(self):
        """A shared pronunciation or date order saved after the start makes the old take say the wrong words."""
        def pronounce(names):
            return lambda root: atomic_json_write({"names": names}, root / "pronunciation.json")

        def order_dates(root):
            atomic_json_write({DATE_ORDER_KEY: "dmy"}, root / "state.json")

        changes = (("no change", lambda root: None, "done"), ("other word", pronounce({"Zqx": "zed"}), "done"),
                   ("this word", pronounce({"line": "lyne"}), "pending"), ("dates", order_dates, "pending"))
        for (change, save, expected), route, journal in product(changes, ("restart", "live"), (False, True)):
            with self.subTest(change=change, route=route, journal=journal), tempfile.TemporaryDirectory() as folder, \
                    patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": folder}):
                self.manager.save_chunks([{**self.row, "text": "A short line on 03/04/2020."}])
                # The batch command keeps the pronunciations of its start.
                with ensure_pronunciation_snapshot():
                    row = self.start(journal)
                    save(Path(folder))
                    if route == "live":
                        self.manager._restore_cancelled_generation(row)
                if route == "restart":
                    self.restart()
                self.assertEqual(expected, self.manager.load_chunks()[0]["status"])

    def test_a_published_take_needs_the_words_it_was_started_with(self):
        for word, expected in (("Zqx", "done"), ("synthetic", "pending")):
            with self.subTest(word=word), tempfile.TemporaryDirectory() as folder, \
                    patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": folder}), \
                    _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
                row, _ = _publish_proven_row(root, manager)
                self.assertIn("synthetic", row["text"])
                manager._update_generation_fields(row, status="generating", error=None)
                atomic_json_write({"names": {word: "changed"}}, Path(folder) / "pronunciation.json")
                with patch.object(app, "project_manager", manager):
                    self.assertEqual(1, app.reset_stuck_chunks())
                self.assertEqual(expected, manager.load_chunks()[0]["status"])

    def test_a_pronunciation_saved_during_the_final_check_invalidates_the_take(self):
        for name, data in (("pronunciation.json", {"names": {"line": "lyne"}}), ("state.json", {DATE_ORDER_KEY: "dmy"})):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder, \
                    patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": folder}):
                self.manager.save_chunks([{**self.row, "text": "A short line on 03/04/2020."}])
                self.start()
                path = Path(folder) / name
                check = publication_chunks._InterruptedStatuses._get_stale_indices

                def save_during_check(statuses, indices, *, check=check, path=path, data=data):
                    stale = check(statuses, indices)
                    if not path.exists():
                        atomic_json_write(data, path)
                    return stale

                with patch.object(publication_chunks._InterruptedStatuses, "_get_stale_indices", save_during_check):
                    self.assertEqual("pending", self.restart()["status"])

    def test_a_large_voice_file_is_not_read_again_for_every_line(self):
        rows = [{**self.row, "id": index, "uid": f"line-{index}"} for index in range(12)]
        files = self.write_voice("lora")
        for file in files:
            os.utime(file, (1_000_000_000, 1_000_000_000))
        self.manager.save_chunks(rows)
        # Windows stat reports creation time. FileBasicInfo also has a change time.
        old = 116444736000000000 + 1_000_000_000 * 10_000_000
        token = (1, 2, files[0].stat().st_size, old, old)
        read = publication_chunks.get_file_sha256
        with patch.object(utils, "sys", SimpleNamespace(platform="win32")), \
                patch.object(utils, "_get_windows_file_cache_token", return_value=token), \
                patch.object(publication_chunks, "get_file_sha256", wraps=read) as reads:
            for row in rows:
                self.manager._update_generation_fields(row, status="generating", error=None)
            for row in rows:
                self.manager._restore_cancelled_generation(row)
            self.assertEqual({"done"}, {row["status"] for row in self.manager.load_chunks()})
            self.assertCountEqual(files, [call.args[0] for call in reads.call_args_list])

    def test_lora_without_change_time_reads_each_file_once_through_the_status_write(self):
        from routers import editor

        opened, wrapped = [], []

        def open_file(name, access, share, security, disposition, flags_and_attributes, template):
            self.assertEqual((0x80000000, 1, 0, 3, 0, 0),
                             (access, share, security, disposition, flags_and_attributes, template))
            handle = os.open(name, os.O_RDONLY)
            opened.append((Path(name), handle))
            return handle

        def open_osfhandle(handle, flags):
            self.assertIsInstance(flags, int)
            wrapped.append(handle)
            return handle

        rows = [{**self.row, "id": i, "uid": f"line-{i}"} for i in range(4)]
        files = self.write_voice("lora")
        read = publication_chunks.get_file_sha256
        hashed = []

        def count(source):
            file = next(file for file in files if os.path.samefile(file, source))
            hashed.append(file)
            digest = read(source)
            self.assertTrue(os.path.samefile(file, source))
            if os.name == "nt":
                with self.assertRaises(PermissionError), open(file, "r+b"):
                    self.fail("Windows allowed a writer during recovery")
            return digest

        for route, token in product(("restart", "idle", "live"), (None, (1, 2, 3, 4, 0))):
            with self.subTest(route=route, token=token), ExitStack() as stack:
                self.manager.save_chunks(rows)
                if route != "restart":
                    self.manager._get_status_journal_locked().ensure_writable()
                for row in rows:
                    self.manager._update_generation_fields(row, status="generating")
                stack.enter_context(patch.object(publication_chunks, "get_file_cache_token", return_value=token))
                opened.clear()
                wrapped.clear()
                if os.name != "nt":
                    api = SimpleNamespace(CreateFile=open_file, CloseHandle=os.close,
                                          GENERIC_READ=0x80000000, NULL=0, OPEN_EXISTING=3)
                    crt = SimpleNamespace(open_osfhandle=open_osfhandle)
                    stack.enter_context(patch.dict("sys.modules", {"_winapi": api, "msvcrt": crt}))
                    stack.enter_context(patch.object(publication_chunks, "sys", SimpleNamespace(platform="win32")))
                hashed.clear()
                stack.enter_context(patch.object(publication_chunks, "get_file_sha256", count))
                if route == "restart":
                    stack.enter_context(patch.object(app, "project_manager", self.manager))
                    self.assertEqual(len(rows), app.reset_stuck_chunks())
                elif route == "idle":
                    for key, value in (("DATA_DIR", str(self.root)), ("project_manager", self.manager),
                                       ("SCRIPT_PATH", str(self.root / "annotated_script.json"))):
                        stack.enter_context(patch_family(get_editor_family(), key, value))
                    self.assertEqual(len(rows), editor._apply_audio_cancel()["reset_chunks"])
                else:
                    self.assertEqual((len(rows), []), self.manager._reset_captured_generations(
                        rows, range(len(rows)), set()))
                self.assertCountEqual(files, hashed)
                if os.name != "nt":
                    self.assertCountEqual([file.resolve() for file in files], [path for path, _ in opened])
                    self.assertEqual([handle for _, handle in opened], wrapped)
                self.assertEqual(rows, ProjectManager(str(self.root)).load_chunks())

    @given(offset=st.integers(0, 1023), replace=st.booleans())
    @example(offset=512, replace=False)
    @example(offset=512, replace=True)
    def test_a_new_scan_rejects_lora_edits_with_the_same_size_and_times(self, offset, replace):
        weights = self.write_voice("lora")[1]
        data = bytes(1024)
        weights.write_bytes(data)
        self.manager.save_chunks([self.row])
        self.start()
        saved = self.manager.load_chunks()
        version = publication_chunks.get_chunk_state_file_version
        initial = version(weights)
        readers = []

        def protect(path):
            reader = open(path, "rb")
            readers.append(reader)
            return reader

        def preserved_dates(path):
            current = version(path)
            return (*current[:4], initial[4]) if path == weights else current

        with patch.object(publication_chunks, "get_file_cache_token", return_value=None), \
                patch.object(publication_chunks, "_open_recovery_reader", protect), \
                patch.object(publication_chunks, "get_chunk_state_file_version", preserved_dates):
            self.assertEqual(self.row, self.restart())
            self.assertTrue(readers and all(reader.closed for reader in readers))
            self.manager.save_chunks(saved)
            target = weights.with_suffix(".new") if replace else weights
            target.write_bytes(data[:offset] + b"x" + data[offset + 1:])
            os.utime(target, ns=(initial[3], initial[3]))
            if replace:
                target.replace(weights)
            self.assertEqual(initial[2:], preserved_dates(weights)[2:])
            self.assertEqual("pending", self.restart()["status"])

    def test_recovery_rejects_a_different_open_file_and_releases_readers_on_abort(self):
        first, other = self.write_voice("lora")[:2]
        # Only the file number should distinguish the two readers.
        os.utime(other, ns=(first.stat().st_atime_ns, first.stat().st_mtime_ns))
        wrong = open(other, "rb")
        right = open(first, "rb")
        with wrong, right, patch.object(publication_chunks, "get_file_cache_token", return_value=None), \
                patch.object(publication_chunks, "_open_recovery_reader", side_effect=[wrong, right]):
            with self.assertRaisesRegex(OSError, "aborted"), ChunkStatusJournal.recovery_scan():
                with self.assertRaises(ValueError):
                    publication_chunks._get_voice_file_identity(first)
                self.assertTrue(wrong.closed)
                digest, _ = publication_chunks._get_voice_file_identity(first)
                self.assertEqual(publication_chunks.get_file_sha256(first), digest)
                self.assertFalse(right.closed)
                raise OSError("aborted")
            self.assertTrue(right.closed)

    def test_busy_lora_reader_rechecks_the_content_at_commit(self):
        weights = self.write_voice("lora")[1]
        self.start()
        version = publication_chunks.get_chunk_state_file_version
        before = version(weights)
        check = publication_chunks._is_current_voice_file

        with patch.object(publication_chunks, "get_file_cache_token", return_value=None), \
                patch.object(publication_chunks, "_open_recovery_reader", side_effect=PermissionError):
            self.assertEqual(self.row, self.restart())

        self.start()

        def edit(path, observed, digest):
            if path == weights:
                weights.write_bytes(weights.read_bytes()[:-2] + b"zz")
                os.utime(weights, ns=(before[3], before[3]))
            return check(path, observed, digest)

        with patch.object(publication_chunks, "get_file_cache_token", return_value=None), \
                patch.object(publication_chunks, "_open_recovery_reader", side_effect=PermissionError), \
                patch.object(publication_chunks, "get_chunk_state_file_version",
                             lambda path: before if path == weights else version(path)), \
                patch.object(publication_chunks, "_is_current_voice_file", edit):
            self.assertEqual("pending", self.restart()["status"])

    def test_failed_descriptor_conversion_closes_the_windows_handle_and_hashes_by_path(self):
        first = self.write_voice("lora")[0]
        expected_first = publication_chunks.get_file_sha256(first)
        api = SimpleNamespace(CreateFile=Mock(return_value=42), CloseHandle=Mock(),
                              GENERIC_READ=0x80000000, NULL=0, OPEN_EXISTING=3)
        crt = SimpleNamespace(open_osfhandle=Mock(side_effect=OSError("busy")))
        with patch.dict("sys.modules", {"_winapi": api, "msvcrt": crt}), \
                patch.object(publication_chunks, "sys", SimpleNamespace(platform="win32")), \
                patch.object(publication_chunks, "get_file_cache_token", return_value=None), \
                ChunkStatusJournal.recovery_scan():
            self.assertEqual(expected_first, publication_chunks._get_voice_file_identity(first)[0])
            self.assertEqual({}, ChunkStatusJournal.recovery_voice_files.get()[1])
        api.CreateFile.assert_called_once_with(str(first.resolve()), 0x80000000, 1, 0, 3, 0, 0)
        crt.open_osfhandle.assert_called_once()
        handle, flags = crt.open_osfhandle.call_args.args
        self.assertEqual(42, handle)
        self.assertIsInstance(flags, int)
        api.CloseHandle.assert_called_once_with(handle)

    def test_no_protected_reader_outside_scans_or_for_missing_file_numbers_and_clones(self):
        first = self.write_voice("lora")[0]
        expected_first = publication_chunks.get_file_sha256(first)
        version = publication_chunks.get_chunk_state_file_version(first)
        zero_ino = (version[0], 0, *version[2:])

        with patch.object(publication_chunks, "get_file_cache_token", return_value=None), \
                patch.object(publication_chunks, "_open_recovery_reader",
                             side_effect=AssertionError("unexpected protected open")):
            self.assertEqual(expected_first, publication_chunks._get_voice_file_identity(first)[0])
            with ChunkStatusJournal.recovery_scan():
                with patch.object(publication_chunks, "get_chunk_state_file_version", return_value=zero_ino):
                    self.assertEqual(expected_first, publication_chunks._get_voice_file_identity(first)[0])
                clone_ref = self.root / "clone.wav"
                write_tiny_wav(clone_ref)
                expected_ref = publication_chunks.get_file_sha256(clone_ref)
                digest, ref_version = publication_chunks._get_voice_file_identity(clone_ref, reference=True)
                self.assertEqual(expected_ref, digest)
                self.assertTrue(publication_chunks._is_current_voice_file(clone_ref, ref_version, digest))

    def test_recovery_scan_hashes_by_path_at_the_reader_limit(self):
        first, other = self.write_voice("lora")[:2]
        other.write_bytes(b"distinct adapter data")
        expected_first = publication_chunks.get_file_sha256(first)
        expected_other = publication_chunks.get_file_sha256(other)
        opened = []

        def open_plain(path):
            reader = open(path, "rb")
            opened.append(reader)
            return reader

        with patch.object(publication_chunks, "get_file_cache_token", return_value=None), \
                patch.object(publication_chunks, "_open_recovery_reader", open_plain):
            with ChunkStatusJournal.recovery_scan():
                _, hashes = ChunkStatusJournal.recovery_voice_files.get()
                for i in range(255):
                    hashes[(f"dummy-{i}", None, None)] = "0"
                self.assertEqual(expected_first, publication_chunks._get_voice_file_identity(first)[0])
                self.assertEqual(1, len(opened))
                self.assertEqual(256, len(hashes))
                for count in (256, 257):
                    if count > 256:
                        hashes[("overflow", None, None)] = "0"
                    self.assertEqual(expected_other, publication_chunks._get_voice_file_identity(other)[0])
                    self.assertEqual(1, len(opened))
                    self.assertEqual(count, len(hashes))
            self.assertTrue(all(reader.closed for reader in opened))

    def test_recovery_rejects_size_or_mtime_changes_before_hashing(self):
        weights = self.write_voice("lora")[1]
        readers = []

        def edit_and_open(path):
            info = path.stat()
            if change == "size":
                path.write_bytes(path.read_bytes() + b"extra")
                os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
            else:
                os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns - 10_000_000_000))
            reader = open(path, "rb")
            readers.append(reader)
            return reader

        for change in ("size", "mtime"):
            readers.clear()
            with self.subTest(change=change), ChunkStatusJournal.recovery_scan(), \
                    patch.object(publication_chunks, "get_file_cache_token", return_value=None), \
                    patch.object(publication_chunks, "_open_recovery_reader", edit_and_open), \
                    patch.object(publication_chunks, "get_file_sha256") as read:
                with self.assertRaisesRegex(ValueError, "Voice changed during recovery"):
                    publication_chunks._get_voice_file_identity(weights)
                read.assert_not_called()
                self.assertEqual(1, len(readers))
                self.assertTrue(readers[0].closed)
                self.assertEqual({}, ChunkStatusJournal.recovery_voice_files.get()[1])

    def test_standalone_recovery_checks_each_share_readers_until_the_check_ends(self):
        files = self.write_voice("lora")
        rows = [{**self.row, "id": i, "uid": f"line-{i}"} for i in range(2)]
        self.manager.save_chunks(rows)
        for row in rows:
            self.manager._update_generation_fields(row, status="generating")
        loaded = self.manager.load_chunks()
        read = publication_chunks.get_file_sha256
        standalone_readers = []

        def track_open(path):
            reader = open(path, "rb")
            standalone_readers.append(reader)
            return reader

        with patch.object(publication_chunks, "get_file_cache_token", return_value=None), \
                patch.object(publication_chunks, "_open_recovery_reader", track_open), \
                patch.object(publication_chunks, "get_file_sha256", wraps=read) as reads:
            decisions = publication_chunks.get_interrupted_chunk_statuses(self.manager, loaded)
            self.assertEqual({0: "done", 1: "done"}, dict(decisions))
            self.assertEqual(len(files), reads.call_count)
            self.assertEqual(len(files), len(standalone_readers))
            self.assertTrue(all(reader.closed for reader in standalone_readers))
            reads.reset_mock()
            standalone_readers.clear()
            decisions.ensure_current()
            self.assertEqual(len(files), reads.call_count)
            self.assertEqual(len(files), len(standalone_readers))
            self.assertTrue(all(reader.closed for reader in standalone_readers))

    def test_only_explicit_reuse_shares_a_nested_recovery_scan(self):
        with ChunkStatusJournal.recovery_scan():
            outer = ChunkStatusJournal.recovery_voice_files.get()
            with ChunkStatusJournal.recovery_scan(reuse=True):
                self.assertIs(outer, ChunkStatusJournal.recovery_voice_files.get())
            with ChunkStatusJournal.recovery_scan():
                self.assertIsNot(outer, ChunkStatusJournal.recovery_voice_files.get())
            self.assertIs(outer, ChunkStatusJournal.recovery_voice_files.get())
        self.assertIsNone(ChunkStatusJournal.recovery_voice_files.get())

    def test_a_same_size_windows_edit_with_preserved_dates_invalidates_a_cached_voice(self):
        asset = self.write_voice("clone")[0]
        get_version = publication_chunks.get_chunk_state_file_version
        os.utime(asset, (1_000_000_000, 1_000_000_000))
        version = get_version(asset)
        old = 116444736000000000 + 1_000_000_000 * 10_000_000
        token = (*version[:3], old, old)

        def creation_time(path):
            return version if path == asset else get_version(path)

        # A recent token could describe either write on a coarse clock.
        now = time.time_ns()
        clock = SimpleNamespace(monotonic=time.monotonic, time_ns=lambda: now)
        recent = (*token[:4], 116444736000000000 + now // 100)
        for initial, changed in ((token, (*token[:4], old + 1)), (None, None), (recent, recent)):
            with self.subTest(changed=changed), patch.object(utils, "sys", SimpleNamespace(platform="win32")), \
                    patch.object(utils, "_get_windows_file_cache_token", return_value=initial) as native, \
                    patch.object(publication_chunks, "time", clock), \
                    patch.object(publication_chunks, "get_chunk_state_file_version", creation_time):
                self.manager.save_chunks([self.row])
                publication_chunks._get_voice_file_sha256.cache_clear()
                self.start()
                data = asset.read_bytes()
                asset.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                native.return_value = changed
                self.assertEqual("pending", self.restart()["status"])

    def test_a_voice_check_that_saves_its_score_does_not_block_live_cancel(self):
        for field in ("drift", "outlier"):
            with self.subTest(field=field):
                self.manager.save_chunks([{**self.row, "drift": None, "outlier": None}])
                prior = self.start()
                update, score = self.manager._update_chunk_fields_by_uid, {"score": 0.9, "flagged": False}

                def save_before_write(uid, *, update=update, field=field, score=score, **fields):
                    if fields.get("required_status") == "generating":
                        update(uid, **{field: score})
                    return update(uid, **fields)

                with patch.object(self.manager, "_update_chunk_fields_by_uid", save_before_write):
                    self.manager._restore_cancelled_generation(prior)
                row = self.manager.load_chunks()[0]
                self.assertEqual(("done", score), (row["status"], row[field]))

    def test_cancel_compares_the_selected_voice_and_settings_at_render_start(self):
        with _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
            row, _ = _publish_proven_row(root, manager)
            config = Path(manager.config_path)
            settings = json.loads(config.read_text(encoding="utf-8"))
            settings["tts"]["language"] = "Japanese"
            atomic_json_write(settings, config)
            atomic_json_write({"NARRATOR": {"type": "custom", "voice": "Eric", "seed": 42}},
                              manager.voice_config_path)
            for changed in (False, True):
                with self.subTest(changed=changed):
                    manager._update_generation_fields(row, status="generating")
                    if changed:
                        settings["tts"]["language"] = "French"
                        atomic_json_write(settings, config)
                    manager._restore_cancelled_generation(row)
                    after = manager.load_chunks()[0]
                    self.assertEqual("pending" if changed else "done", after["status"])
                    self.assertEqual(row["take_publication"], after["take_publication"])

            # A stale receipt still cannot certify a different line.
            damaged = {**row, "text": "Different words."}
            manager.save_chunks([damaged])
            manager._update_generation_fields(damaged, status="generating")
            manager._restore_cancelled_generation(damaged)
            self.assertEqual("pending", manager.load_chunks()[0]["status"])

    def test_served_adapter_links_follow_the_target_contents(self):
        asset = self.write_voice("lora")[0]
        blob = self.root / "weights"
        asset.rename(blob)
        try:
            asset.symlink_to(blob)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            asset.hardlink_to(blob)
        for changed in (False, True):
            with self.subTest(changed=changed):
                prior = self.start()
                if changed:
                    blob.write_bytes(b"new contents")
                self.manager._restore_cancelled_generation(prior)
                self.assertEqual("pending" if changed else "done", self.manager.load_chunks()[0]["status"])

    def test_a_first_builtin_download_is_distinct_from_an_adapter_edit(self):
        folder = self.root / "builtin_lora" / "builtin_test"
        folder.parent.mkdir()
        card = {"type": "builtin_lora", "adapter_id": folder.name, "adapter_path": str(folder)}
        atomic_json_write({"NARRATOR": card}, self.manager.voice_config_path)
        prior = self.start()
        folder.mkdir()
        for name in GENERATION_FILES:
            (folder / name).write_bytes(name.encode())
        self.manager._restore_cancelled_generation(prior)
        self.assertEqual(self.row, self.manager.load_chunks()[0])
        prior = self.start()
        (folder / GENERATION_FILES[0]).write_bytes(b"changed")
        self.manager._restore_cancelled_generation(prior)
        self.assertEqual("pending", self.manager.load_chunks()[0]["status"])

    def test_a_first_download_must_be_complete_and_match_the_pin(self):
        for count in (1, len(GENERATION_FILES)):
            with self.subTest(count=count):
                folder = self.root / f"builtin_voice_{count}"
                card = {"type": "builtin_lora", "adapter_id": folder.name, "adapter_path": str(folder)}
                if count == len(GENERATION_FILES):
                    card["adapter_generation_sha256"] = "0" * 64
                atomic_json_write({"NARRATOR": card}, self.manager.voice_config_path)
                self.manager.save_chunks([self.row])
                self.start(True)
                folder.mkdir()
                for name in GENERATION_FILES[:count]:
                    (folder / name).write_bytes(name.encode())
                self.assertEqual("pending", self.restart()["status"])

    def test_a_voice_card_that_names_no_file_keeps_the_recording(self):
        for card in ({"type": "clone", "ref_text": "A reference."}, {"type": "clone", "ref_audio": "", "ref_text": "A."},
                     {"type": "lora", "adapter_id": "adapter"}):
            with self.subTest(card=card):
                Path(self.manager.voice_config_path).write_text(json.dumps({"NARRATOR": card}))
                self.manager._restore_cancelled_generation(self.start())
                self.assertEqual(self.row, self.manager.load_chunks()[0])

    def test_cancel_or_restart_keeps_a_native_take_only_with_unchanged_inputs(self):
        """A batch seed can already differ from the seed that made the take."""
        def set_tts(manager, **changes):
            path = Path(manager.config_path)
            config = json.loads(path.read_text())
            config["tts"].update(changes)
            path.write_text(json.dumps(config))
            manager.invalidate_config_cache()

        def set_voice_seed(manager, files):
            voices = json.loads(Path(manager.voice_config_path).read_text())
            voices["NARRATOR"]["seed"] = 7
            Path(manager.voice_config_path).write_text(json.dumps(voices))

        changes = {
            "none": lambda manager, files: None,
            "other_file": lambda manager, files: files[-1].write_bytes(b"another voice"),
            "voice_seed": set_voice_seed,
            "batch_seed": lambda manager, files: set_tts(manager, batch_seed=7),
            "language": lambda manager, files: set_tts(manager, language="Japanese"),
        }
        for kind, settings in (("custom", {}), ("clone", {}), ("lora", {}), ("custom", {"batch_seed": 9}),
                               ("custom", {"reproducible_takes": True})):
            for change, apply in changes.items():
                if settings and change not in ("none", "batch_seed"):
                    continue
                if change == "other_file" and kind == "custom":
                    continue
                for route in ("restart", "live"):
                    if route == "restart" and change not in ("none", "other_file"):
                        continue
                    with self.subTest(kind=kind, settings=settings, change=change, route=route), \
                            _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
                        files, voice = [], {"type": "custom", "voice": "Ryan", "seed": 42}
                        if kind == "clone":
                            files = [root / "reference.wav"]
                            voice = {"type": "clone", "ref_audio": str(files[0]), "ref_text": "Hello there.", "seed": 42}
                        elif kind == "lora":
                            files = [root / "adapter" / name for name in GENERATION_FILES]
                            voice = {"type": "lora", "adapter_path": str(root / "adapter"), "seed": 42}
                        for file in files:
                            file.parent.mkdir(exist_ok=True)
                            write_tiny_wav(file)
                        published, _ = _publish_proven_row(root, manager, voice=voice, category=kind, tts_settings=settings)
                        self.assertIsNotNone(published["take_publication"])
                        manager._update_generation_fields(published, status="generating", error=None)
                        apply(manager, files)
                        if route == "live":
                            manager._restore_cancelled_generation(published)
                        else:
                            with patch.object(app, "project_manager", manager):
                                self.assertEqual(1, app.reset_stuck_chunks())
                        after = manager.load_chunks()[0]
                        self.assertEqual("done" if change == "none" else "pending", after["status"])
                        self.assertEqual(published["audio_path"], after["audio_path"])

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
                # Simulate two writes in a single filesystem clock tick, even
                # when the host can distinguish them a nanosecond apart.
                read = publication_chunks.get_chunk_state_file_version
                version = read(asset)

                def same_tick(path, *, read=read, asset=asset, version=version):
                    return version if path == asset else read(path)

                time_ns = max(version[3:]) + 1_000_000_000
                clock = SimpleNamespace(monotonic=time.monotonic, time_ns=lambda now=time_ns: now)
                with patch.object(publication_chunks, "get_chunk_state_file_version", same_tick), \
                        patch.object(publication_chunks, "time", clock):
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
                            stack.enter_context(patch_family(get_editor_family(), key, value))
                        self.assertEqual(1, editor._apply_audio_cancel()["reset_chunks"])
                    self.assertEqual("pending", ProjectManager(str(self.root)).load_chunks()[0]["status"])

    def test_native_clone_and_lora_take_keeps_its_new_reservation_evidence(self):
        for kind in ("clone", "lora"):
            for changed in (False, True):
                with self.subTest(kind=kind, changed=changed), \
                        _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
                    asset = self.write_voice(kind)[0]
                    voice = json.loads(Path(self.manager.voice_config_path).read_text(encoding="utf-8"))["NARRATOR"]
                    published, _ = _publish_proven_row(root, manager, category=kind,
                                                       voice={**voice, "seed": 42, "adapter_id": "owl"})
                    audio = (root / published["audio_path"]).read_bytes()
                    manager._update_generation_fields(published, status="generating", error=None)
                    if changed:
                        asset.write_bytes(asset.read_bytes() + b"changed")
                    manager._restore_cancelled_generation(published)
                    row = manager.load_chunks()[0]
                    self.assertEqual("pending" if changed else "done", row["status"])
                    self.assertEqual(published["audio_revision"], row["audio_revision"])
                    self.assertEqual(audio, (root / row["audio_path"]).read_bytes())

    def test_first_reference_changes_during_second_reference_check_at_commit(self):
        early = self.root / "early.wav"
        late = self.root / "late.wav"
        other = {**self.row, "id": 1, "uid": "other", "speaker": "Other", "audio_path": "other.wav"}
        write_tiny_wav(self.root / other["audio_path"])
        config = {name: {"type": "clone", "ref_audio": str(ref), "ref_text": "A reference."}
                  for name, ref in (("NARRATOR", early), ("Other", late))}
        voice_path = Path(self.manager.voice_config_path)
        for journal, change in product((False, True), ("reference", "card", "recording")):
            with self.subTest(journal=journal, change=change):
                voice_path.write_text(json.dumps(config), encoding="utf-8")
                write_tiny_wav(self.path)
                write_tiny_wav(early, frames=1231)
                write_tiny_wav(late, frames=1233)
                self.manager.save_chunks([self.row, other])
                if journal:
                    self.manager._get_status_journal_locked().ensure_writable()
                for row in (self.row, other):
                    self.manager._update_generation_fields(row, status="generating")

                observe = publication_chunks._get_voice_file_identity
                reads = 0

                def change_earlier_reference(path, *, observe=observe, journal=journal, change=change, **options):
                    nonlocal reads
                    if path == late:
                        reads += 1
                        if reads == (3 if journal else 2):
                            if change == "card":
                                edited = {**config["NARRATOR"], "ref_text": "Changed."}
                                voice_path.write_text(json.dumps({**config, "NARRATOR": edited}), encoding="utf-8")
                            else:
                                write_tiny_wav(early if change == "reference" else self.path, frames=1873)
                    return observe(path, **options)

                with patch.object(publication_chunks, "_get_voice_file_identity", change_earlier_reference), \
                        patch.object(app, "project_manager", self.manager):
                    self.assertEqual(2, app.reset_stuck_chunks())
                self.assertEqual(
                    ["pending", "done"], [row["status"] for row in self.manager.load_chunks()])

    def test_a_busy_adapter_family_has_one_wait_budget_for_an_ensemble(self):
        members = [f"Voice {index}" for index in range(42)]
        voices = {"NARRATOR": {"type": "ensemble", "members": members}}
        family = self.root / "models"
        for index, name in enumerate(members):
            adapter = family / f"adapter-{index}"
            adapter.mkdir(parents=True)
            for filename in GENERATION_FILES:
                (adapter / filename).write_bytes(filename.encode())
            voices[name] = {"type": "lora", "adapter_path": str(adapter)}
        Path(self.manager.voice_config_path).write_text(json.dumps(voices), encoding="utf-8")
        with file_lock(family / "manifest.json"):
            start = time.monotonic()
            self.start()
            elapsed = time.monotonic() - start
        self.assertLess(elapsed, 4)
        self.assertEqual(self.row, self.restart())

    def test_clone_reference_inside_symlinked_adapter_root_keeps_the_take(self):
        real_family = self.root / "real_storage" / "models"
        current = real_family / "current" / "ref_sample.wav"
        current.parent.mkdir(parents=True)
        write_tiny_wav(current, frames=1211)
        atomic_json_write([{"id": "current", "previous_ids": ["historic"]}], real_family / "manifest.json")
        link_family = self.root / "models_link"
        try:
            link_family.symlink_to(real_family, target_is_directory=True)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            return
        for segment in ("current", "historic"):
            with self.subTest(segment=segment):
                ref = link_family / segment / "ref_sample.wav"
                self.assertEqual(current.read_bytes(), get_adapter_asset_snapshot(str(ref))[1])
                atomic_json_write(
                    {"NARRATOR": {"type": "clone", "ref_audio": str(ref), "ref_text": "Voice."}},
                    self.manager.voice_config_path,
                )
                self.manager.save_chunks([self.row])
                prior = self.start(True)
                self.manager._restore_cancelled_generation(prior)
                self.assertEqual(self.row, self.manager.load_chunks()[0])
                self.start(True)
                self.assertEqual(self.row, self.restart())
                self.start(True)
                write_tiny_wav(current, frames=1555)
                self.assertEqual("pending", self.restart()["status"])
                write_tiny_wav(current, frames=1211)

    def test_dotdot_segments_in_clone_and_lora_paths_follow_adapter_catalog(self):
        family = self.root / "models"
        for name, frames in (("current", 1211), ("alternate", 1627)):
            folder = family / name
            folder.mkdir(parents=True)
            for filename in GENERATION_FILES:
                if filename.endswith(".wav"):
                    write_tiny_wav(folder / filename, frames=frames)
                else:
                    (folder / filename).write_text(f"{name}:{filename}", encoding="utf-8")
        (family / "old" / "sub").mkdir(parents=True)
        write_tiny_wav(family / "old" / "ref_sample.wav", frames=999)
        manifest = family / "manifest.json"
        atomic_json_write([{"id": "current", "previous_ids": ["old"]}, {"id": "alternate"}], manifest)

        # Clone path with .. inside an aliased adapter bundle must follow the catalog redirect.
        clone_ref = str(family / "old" / "sub" / ".." / "ref_sample.wav")
        atomic_json_write(
            {"NARRATOR": {"type": "clone", "ref_audio": clone_ref, "ref_text": "Voice."}},
            self.manager.voice_config_path,
        )
        self.manager.save_chunks([self.row])
        self.start(True)
        with file_lock(manifest):
            atomic_json_write([{"id": "alternate", "previous_ids": ["old"]}], manifest)
        self.assertEqual((family / "alternate" / "ref_sample.wav").read_bytes(),
                         get_adapter_asset_snapshot(clone_ref)[1])
        self.assertEqual("pending", self.restart()["status"])

        # LoRA path with .. through a non-existent subdir must still read the family catalog.
        with file_lock(manifest):
            atomic_json_write([{"id": "current", "previous_ids": ["old"]}, {"id": "alternate"}], manifest)
        lora_path = str(family / "missing_sub" / ".." / "old")
        atomic_json_write(
            {"NARRATOR": {"type": "lora", "adapter_id": "old", "adapter_path": lora_path}},
            self.manager.voice_config_path,
        )
        self.manager.save_chunks([self.row])
        self.start(True)
        with file_lock(manifest):
            atomic_json_write([{"id": "alternate", "previous_ids": ["old"]}], manifest)
        self.assertEqual("pending", self.restart()["status"])

    @given(installed=st.lists(st.booleans(), min_size=2, max_size=5), edit=st.booleans())
    @example(installed=[True, False], edit=False)
    @example(installed=[True, False], edit=True)
    @example(installed=[False, True] * 5, edit=False)
    def test_ensemble_with_existing_and_newly_downloaded_builtin_loras(self, installed, edit):
        def download(folder):
            folder.mkdir()
            for name in GENERATION_FILES:
                (folder / name).write_bytes(name.encode())

        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            members = [f"builtin_{i}" for i in range(len(installed))]
            folders = [Path(directory) / member for member in members]
            voices = {"NARRATOR": {"type": "ensemble", "members": members}}
            for folder, present in zip(folders, installed, strict=True):
                if present:
                    download(folder)
                voices[folder.name] = {"type": "builtin_lora", "adapter_id": folder.name, "adapter_path": str(folder)}
            atomic_json_write(voices, self.manager.voice_config_path)
            self.manager.save_chunks([self.row])
            prior = self.start(True)
            for folder, present in zip(folders, installed, strict=True):
                if not present:
                    download(folder)
                elif edit:
                    (folder / GENERATION_FILES[0]).write_bytes(b"edited")
            self.manager._restore_cancelled_generation(prior)
            expected = "pending" if edit and any(installed) else "done"
            self.assertEqual(expected, self.manager.load_chunks()[0]["status"])

    def test_unfinished_adapter_publication_never_proves_a_take(self):
        folder = self.write_voice("lora")[0].parent
        for marker in (folder / ".checkpoint_swap.json", folder.parent / ".naming_transaction.json",
                       folder.parent / ".promotion_transaction.json"):
            with self.subTest(marker=marker.name):
                self.manager.save_chunks([self.row])
                self.start()
                marker.write_text("{}")
                self.assertEqual("pending", self.restart()["status"])

                # Finishing the publication later cannot prove what was in
                # the adapter when the render began.
                self.manager.save_chunks([self.row])
                self.start(True)
                marker.unlink()
                self.assertEqual("pending", self.restart()["status"])

        # Even without a manifest, a promotion journal identifies a clone as a bundle asset.
        ref = folder / "ref_sample.wav"
        atomic_json_write({"NARRATOR": {"type": "clone", "ref_audio": str(ref)}}, self.manager.voice_config_path)
        self.manager.save_chunks([self.row])
        self.start()
        (folder.parent / ".promotion_transaction.json").write_text("{}")
        self.assertEqual("pending", self.restart()["status"])

    def test_an_unstable_catalog_cannot_reserve_a_finished_take(self):
        manifest = self.write_voice("lora")[0].parent.parent / "manifest.json"
        resolve = publication_chunks.get_resolved_adapter_path_locked

        def replace_catalog(path):
            resolved = resolve(path)
            atomic_json_write([{"id": "adapter"}], manifest)
            return resolved

        with patch.object(publication_chunks, "get_resolved_adapter_path_locked", replace_catalog):
            self.start(True)
        self.assertEqual("pending", self.restart()["status"])

    def test_a_clone_reference_must_fit_and_stay_inside_the_bundle(self):
        folder = self.write_voice("lora")[0].parent
        reference = folder / "ref_sample.wav"
        atomic_json_write([{"id": "adapter"}], folder.parent / "manifest.json")
        atomic_json_write({"NARRATOR": {"type": "clone", "ref_audio": str(reference)}}, self.manager.voice_config_path)
        self.start()
        self.assertEqual(self.row, self.restart())
        self.start()
        with patch.object(publication_chunks, "MAX_AUDIO_BYTES", reference.stat().st_size - 1):
            self.assertEqual("pending", self.restart()["status"])
        self.manager.save_chunks([self.row])
        self.start()
        outside = self.root / "outside.wav"
        reference.rename(outside)
        try:
            reference.symlink_to(outside)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            return
        self.assertEqual("pending", self.restart()["status"])

    def test_external_server_and_mlx_model_changes_need_a_new_take(self):
        for mode, change in (("external", {"url": "http://localhost:7862"}),
                             ("mlx", {"mlx_models": {"custom": "other-model"}})):
            with self.subTest(mode=mode):
                config = self.manager.config_path
                self.manager.save_chunks([self.row])
                atomic_json_write({"tts": {"mode": mode}}, config)
                self.start()
                self.assertEqual(self.row, self.restart())
                self.start()
                atomic_json_write({"tts": {"mode": mode, **change}}, config)
                self.assertEqual("pending", self.restart()["status"])

    def test_final_voice_check_rejects_an_edit_in_the_same_clock_tick(self):
        asset = self.write_voice("clone")[0]
        self.start()
        version = publication_chunks.get_chunk_state_file_version
        before = version(asset)
        check = publication_chunks._is_current_voice_file

        def edit(path, observed, digest):
            asset.write_bytes(asset.read_bytes()[:-2] + b"zz")
            return check(path, observed, digest)

        with patch.object(publication_chunks, "_is_current_voice_file", edit), \
                patch.object(publication_chunks, "get_chunk_state_file_version",
                             lambda path: before if path == asset else version(path)):
            self.assertEqual("pending", self.restart()["status"])

    def test_final_check_failure_keeps_the_line_pending(self):
        self.start()
        with patch.object(publication_chunks._InterruptedStatuses, "_get_stale_indices", side_effect=OSError):
            self.assertEqual("pending", self.restart()["status"])

    def test_live_cancel_rechecks_ownership_after_the_last_voice_check(self):
        for journal in (False, True):
            with self.subTest(journal=journal):
                self.manager.save_chunks([self.row])
                prior = self.start(journal)
                with patch("project.ensure_audio_generation_claim_current", side_effect=[None, AudioGenerationCancelled]):
                    self.assertIsNone(self.manager._restore_cancelled_generation(prior))
                self.assertEqual("generating", ProjectManager(str(self.root)).load_chunks()[0]["status"])
