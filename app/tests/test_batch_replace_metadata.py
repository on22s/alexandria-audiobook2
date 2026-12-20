"""Batch replacement must preserve two matching generations of a saved book."""
import contextlib
import errno
import hashlib
import io
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import book_state_transaction as books
import bracket_roles as br
from routers import script, scripts_library
import three_pass_generate as worker
from tests.test_support import write_three_pass_completion_manifest

OLD = b'[{"text":"Old words."}]\r\n'
META = b'{"book_id":"prior", "strip_front_matter":true,"foreign":1}\r\n'
NEW = [{"speaker": "NARRATOR", "text": "New words.", "instruct": "Read."}]


def config():
    return {"llm_mode": "local", "llm_local": {"model_name": "fixture", "base_url": "http://localhost:1234/v1"},
            "generation": {"max_tokens": 4096}}


def run_worker(root, command, entries, *, write_manifest=write_three_pass_completion_manifest):
    """Run the dispatched CLI with synthetic generation and a bound manifest."""
    def generate(*args, **kwargs):
        write_manifest(
            worker.three_pass_manifest_path(kwargs["output_path"]), entries,
            run_id=kwargs["run_id"], source_normalizations=kwargs["source_normalizations"],
            status="publishing" if kwargs.get("defer_final_publication") else "complete")
        return entries

    with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
            patch.object(sys, "argv", command[2:]), \
            patch.object(worker, "load_app_config", return_value=config()), \
            patch.object(worker, "ensure_ideal_settings", return_value=(False, {"context_length": 32768}, "test")), \
            patch.object(worker, "make_run_client", return_value=object()), \
            patch.object(worker, "run_three_pass", side_effect=generate), contextlib.redirect_stdout(io.StringIO()) as log:
        worker.main()
    return log.getvalue()


class BatchReplacementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.library = self.root / "scripts"
        self.library.mkdir()
        self.output = self.library / "my.book.json"
        self.meta = self.library / "my.book.meta.json"
        self.output.write_bytes(OLD)
        self.meta.write_bytes(META)
        self.source = self.root / "my.book.txt"
        self.source.write_text("“New words.”", encoding="utf-8")
        self.manifest = Path(worker.three_pass_manifest_path(str(self.output)))
        self.params = SimpleNamespace(bracket_roles=br.get_bracket_roles({"square": "speech"}), model_system=True)

    def publish(self, guard=lambda: None):
        return worker.publish_batch_replacement(
            self.root, str(self.output), b"[]", b'{"status":"complete"}',
            params=self.params, strip_front_matter=False, source_normalizations=[{"change": "test"}],
            before_replace=guard)

    def dispatch(self, exit_code=0, *, replace=True):
        state = {"logs": [], "tasks": [{}]}
        job = dict(index=0, input_path=str(self.source), output_path=str(self.output),
                   filename=self.source.name, safe_stem=self.output.stem, backup_output=replace,
                   strip_front_matter=False, bracket_roles=self.params.bracket_roles, model_system=True)

        def stream(command, *args, **kwargs):
            if replace:
                self.worker_log = run_worker(self.root, command, NEW)
            return exit_code, []

        with patch.object(script, "_stream_subprocess_to_logs", side_effect=stream), \
                patch.object(script, "_saved_book_meta_path", return_value=str(self.meta)), \
                patch.object(script, "save_batch_bracket_choice", wraps=script.save_batch_bracket_choice) as late:
            script._run_batch_script_from_snapshot(
                job, state, None, {}, str(self.source), hashlib.sha256(self.source.read_bytes()).hexdigest(),
                None, worker.get_batch_config_digest(config()))
            late.assert_not_called()
        return state["tasks"][0]["status"]

    def test_reserve_before_output_lock_only_for_replace_policy(self):
        events = []

        @contextlib.contextmanager
        def reserve(path):
            events.append(("reserve", path))
            yield
            events.append(("release", path))

        @contextlib.contextmanager
        def lock(path):
            events.append(("lock", path))
            yield
            events.append(("unlock", path))

        output = str(self.output)
        job = dict(output_path=output, input_path=str(self.source))
        with patch.object(script, "ensure_saved_book_destination_available", reserve), \
                patch.object(script, "file_lock", lock):
            for policy in json.loads('["replace", "version", "cancel"]'):
                events.clear()
                with script.ensure_batch_script_output(dict(job, collision_policy=policy, index=0),
                                                       {"logs": []}) as prepared:
                    if policy == "cancel":
                        self.assertEqual("skipped", prepared)
                        self.assertEqual([("lock", output)], events)
                        continue
                    self.assertEqual(policy == "replace", prepared["backup_output"])
                    events.append(("generate", prepared["output_path"]))
                if policy == "replace":
                    self.assertEqual([(event, output) for event in ("reserve", "lock", "generate", "unlock", "release")],
                                     events)
                else:
                    self.assertEqual(["lock", "unlock", "lock", "generate", "unlock"], [e for e, _ in events])

    def test_parallel_replacements_hold_distinct_destinations_together(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        import core

        start, claimed = Barrier(4), Barrier(4)

        def reserve(i):
            output = self.library / f"book{i}.json"
            output.write_bytes(OLD)
            job = dict(output_path=str(output), input_path=str(self.source), collision_policy="replace")
            start.wait(timeout=5)
            with script.ensure_batch_script_output(job, {}) as prepared:
                claimed.wait(timeout=5)
                return prepared["backup_output"]

        with patch.object(core, "DATA_DIR", str(self.root)), ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual([True] * 4, list(pool.map(reserve, range(4))))

    def test_dispatched_replacement_uses_only_run_metadata_even_on_late_error(self):
        for rc in (0, 1):
            with self.subTest(rc=rc):
                self.meta.write_bytes(META)
                self.assertEqual("failed" if rc else "done", self.dispatch(rc))
                self.assertEqual(NEW, json.loads(self.output.read_bytes()))
                self.assertEqual({"strip_front_matter": False, br.BRACKET_ROLES_KEY: self.params.bracket_roles,
                                  br.MODEL_SYSTEM_KEY: True}, json.loads(self.meta.read_bytes()))
                manifest = json.loads(self.manifest.read_bytes())
                self.assertNotIn("publication", manifest)
                self.assertEqual("complete", manifest["status"])
                self.assertEqual("complete", manifest["completion"]["status"])
                self.assertEqual(hashlib.sha256(self.output.read_bytes()).hexdigest(),
                                 manifest["completion"]["script_sha256"])

    def test_failed_new_output_never_records_a_bracket_choice(self):
        self.output.unlink()
        self.meta.unlink()
        for rc in (1, -1):
            with self.subTest(rc=rc):
                self.assertEqual("failed", self.dispatch(rc, replace=False))
                self.assertFalse(self.meta.exists())

    def test_dispatch_binds_source_repairs_and_reports_the_actual_backup(self):
        raw = "“" + " ".join(["Hello"] * 20) + "?”"
        self.source.write_text(raw, encoding="utf-8")
        _, prepared = worker.get_preprocessed_source(raw, strip_front_matter=False)
        changes = prepared["source_normalizations"]
        self.assertEqual(1, len(changes))
        self.assertEqual("done", self.dispatch())
        backup, = self.library.glob("my.book.json.bak-*")
        self.assertIn(f"Backed up existing script as '{backup.name}'.", self.worker_log.splitlines())
        metadata = json.loads(self.meta.read_bytes())
        self.assertEqual(changes, metadata.get("source_normalizations"))
        self.assertEqual(hashlib.sha256(self.output.read_bytes()).hexdigest(),
                         metadata.get("source_normalizations_script_sha256"))
        manifest = json.loads(self.manifest.read_bytes())
        self.assertEqual(changes, manifest["source_normalizations"])
        expected = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        self.assertFalse(expected.isascii())
        self.assertEqual(expected, self.manifest.read_bytes())

    def test_nonfinite_metadata_or_manifest_cannot_replace_the_book(self):
        with self.assertRaises(ValueError):
            worker.publish_batch_replacement(
                self.root, str(self.output), b"[]", b"{}", params=self.params, strip_front_matter=True,
                source_normalizations=[{"offset": float("nan")}], before_replace=lambda: None)

        def overflow(path, *args, **kwargs):
            write_three_pass_completion_manifest(path, *args, **kwargs)
            # A valid JSON number can overflow a float when the worker reloads it.
            manifest = Path(path)
            manifest.write_bytes(manifest.read_bytes()[:-1] + b', "seconds": 1e999}')

        command = script.build_generate_script_command(str(self.source), output_path=str(self.output))
        command.extend(["--batch-source-snapshot", str(self.source),
                        hashlib.sha256(self.source.read_bytes()).hexdigest(), "--batch-backup-output"])
        with self.assertRaises(ValueError):
            run_worker(self.root, command, NEW, write_manifest=overflow)
        self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
        self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_script_size_limit_applies_to_backup_and_recheck(self):
        import project_scope_files as scope
        with patch.object(scope, "capture_scope_file", wraps=scope.capture_scope_file) as capture:
            self.publish()
        limits = [call.kwargs.get("limit", scope.MAX_SCOPE_METADATA_BYTES) for call in capture.call_args_list
                  if call.args[1] == self.output.name]
        self.assertEqual([scope.MAX_SCRIPT_BYTES, scope.MAX_SCRIPT_BYTES], limits)

    def test_publication_controls_require_keywords(self):
        signature = inspect.signature(worker.publish_batch_replacement)
        with self.assertRaises(TypeError):
            signature.bind(self.root, str(self.output), b"[]", b"{}", self.params, False, [], lambda: None)

    def test_active_cli_backs_up_only_on_explicit_request(self):
        active = self.root / "annotated_script.json"
        active.write_bytes(OLD)
        command = script.build_generate_script_command(str(self.source), output_path=str(active))
        with patch("script_selection_binding.publish_active_cli_generation",
                   return_value={"pronunciation_rule_losses": []}):
            run_worker(self.root, command, NEW)
            self.assertEqual([], list(self.root.glob("annotated_script.json.bak-*")))
            command.extend(["--batch-source-snapshot", str(self.source),
                            hashlib.sha256(self.source.read_bytes()).hexdigest(), "--batch-backup-output"])
            run_worker(self.root, command, NEW)
            backups = list(self.root.glob("annotated_script.json.bak-*"))
            self.assertEqual([OLD], [path.read_bytes() for path in backups])

    def test_backups_restore_exact_bytes_or_remove_previously_absent_metadata(self):
        for prior in (META, b"", b"damaged", None):
            with self.subTest(prior=prior):
                if prior is None:
                    self.meta.unlink()
                else:
                    self.meta.write_bytes(prior)
                backup = self.publish()
                self.assertTrue(backup.startswith("my.book.json.bak-"))
                suffix = backup[len(self.output.name):]
                companion = self.library / (self.meta.name + suffix)
                absent = Path(str(companion) + ".absent")
                self.assertEqual(prior is None, absent.exists())
                self.assertEqual(prior is not None, companion.exists())
                self.assertTrue((self.library / backup).is_file())
                self.assertEqual(b"[]", self.output.read_bytes())
                self.assertEqual({"strip_front_matter": False, br.BRACKET_ROLES_KEY: self.params.bracket_roles,
                                  br.MODEL_SYSTEM_KEY: True, "source_normalizations": [{"change": "test"}],
                                  "source_normalizations_script_sha256": hashlib.sha256(b"[]").hexdigest()},
                                 json.loads(self.meta.read_bytes()))
                restore = {self.output.name: (self.library / backup).read_bytes()}
                if companion.exists():
                    restore[self.meta.name] = companion.read_bytes()
                else:
                    self.assertEqual(b"", absent.read_bytes())
                self.assertFalse(any(scripts_library._is_saved_book_filename(p.name)
                                     for p in self.library.glob("*.bak-*")))
                with books.ensure_saved_book_state(self.root, self.library):
                    books.apply_book_state_locked(self.library, restore, [self.meta.name] if absent.exists() else [])
                self.assertEqual(OLD, self.output.read_bytes())
                self.assertEqual(prior, self.meta.read_bytes() if self.meta.exists() else None)

    def test_backup_collision_and_disappeared_script_refuse_publication(self):
        for name in ("my.book.json.bak-1", "my.book.meta.json.bak-1", "my.book.meta.json.bak-1.absent"):
            with self.subTest(name=name), patch("utils.get_timestamped_backup_path", return_value="my.book.json.bak-1"):
                collision = self.library / name
                collision.write_bytes(b"existing")
                with self.assertRaisesRegex(ValueError, "^Batch backup already exists$"):
                    self.publish()
                self.assertEqual(b"existing", collision.read_bytes())
                collision.unlink()
                self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
        self.output.unlink()
        with self.assertRaisesRegex(ValueError, "^Saved script disappeared before batch replacement$"):
            self.publish()
        self.assertFalse(self.output.exists())

    def test_changed_backup_inputs_are_preserved(self):
        for path in (self.output, self.meta):
            with self.subTest(name=path.name):
                self.output.write_bytes(OLD)
                self.meta.write_bytes(META)
                with self.assertRaisesRegex(ValueError, "^Saved book changed before batch replacement$"):
                    self.publish(lambda target=path: target.write_bytes(b"edited"))
                self.assertEqual(b"edited", path.read_bytes())
                self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_disk_failure_between_live_writes_rolls_back_backups_and_pair(self):
        def fail():
            if self.output.read_bytes() == b"[]" and self.meta.read_bytes() == META:
                raise OSError(errno.ENOSPC, "full")

        with self.assertRaisesRegex(OSError, "full"):
            self.publish(fail)
        self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
        self.assertFalse(self.manifest.exists())
        self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_interrupted_publication_recovers_on_saved_book_admission_in_either_order(self):
        from tests.test_support import intercept_book_publications
        apply = books.apply_book_state_locked

        def interrupt(target):
            if target == first:
                raise books.BookJournalPublicationUncertain("stopped")

        def reorder(root, replacements, removals, **kwargs):
            rows = dict(replacements)
            rows[second.name] = rows.pop(second.name)
            return apply(root, rows, removals, **kwargs)

        for first, second in ((self.output, self.meta), (self.meta, self.output)):
            with self.subTest(first=first.name), patch.object(books, "apply_book_state_locked", side_effect=reorder), \
                    intercept_book_publications(books, after=interrupt):
                with self.assertRaisesRegex(books.BookJournalPublicationUncertain, "stopped"):
                    self.publish()
                self.assertTrue((self.library / books.JOURNAL).exists())
                self.assertNotEqual(OLD if first == self.output else META, first.read_bytes())
                self.assertEqual(OLD if second == self.output else META, second.read_bytes())
            with books.ensure_saved_book_state(self.root, self.library):
                self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
                self.assertFalse(self.manifest.exists())
                self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_metadata_replace_error_rolls_back(self):
        from tests.test_support import intercept_book_publications
        failed = []

        def deny(target):
            if target == self.meta and not failed:
                failed.append(target)
                raise PermissionError("replace refused")

        with intercept_book_publications(books, before=deny), self.assertRaisesRegex(PermissionError, "replace refused"):
            self.publish()
        self.assertEqual([self.meta], failed)
        self.assertEqual((OLD, META), (self.output.read_bytes(), self.meta.read_bytes()))
        self.assertEqual([], list(self.library.glob("*.bak-*")))

    def test_default_choice_clears_old_roles_under_saved_book_and_metadata_locks(self):
        self.params.bracket_roles = None
        self.params.model_system = False
        self.meta.write_bytes(b'{"model_system":true,"three_pass_bracket_roles":{"square":"system"}}')
        observations = []

        def guard():
            observations.append(books.is_book_state_admitted(self.library))
            with self.assertRaises(TimeoutError), worker.file_lock(self.meta, timeout=0):
                self.fail("metadata was unlocked")

        self.publish(guard)
        self.assertTrue(observations and all(observations))
        self.assertNotIn(br.BRACKET_ROLES_KEY, json.loads(self.meta.read_bytes()))
        self.assertNotIn(br.MODEL_SYSTEM_KEY, json.loads(self.meta.read_bytes()))

    def test_parent_journal_or_invalid_metadata_target_blocks_publication(self):
        journal = self.root / books.JOURNAL
        journal.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Active-book recovery"):
            self.publish()
        journal.unlink()
        self.meta.unlink()
        self.meta.mkdir()
        with self.assertRaises((OSError, ValueError)):
            self.publish()
        self.assertEqual(OLD, self.output.read_bytes())
        self.assertTrue(self.meta.is_dir())
        self.assertEqual([], list(self.library.glob("*.bak-*")))
