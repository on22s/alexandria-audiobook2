import hashlib
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import core
import run_history
from export_file_io import open_export_reader, replace_export_output
from run_history import (finish_run, get_run, list_runs, mark_interrupted_runs,
                         prune_runs, record_artifact, start_run, update_run)


class RunHistoryTests(unittest.TestCase):
    def test_run_lifecycle_is_persisted(self):
        with tempfile.TemporaryDirectory() as history_dir:
            run_id = start_run(history_dir, "batch_review")
            running = get_run(history_dir, run_id)
            finished = finish_run(history_dir, run_id, "completed")

            self.assertEqual("running", running["status"])
            self.assertEqual("completed", finished["status"])
            self.assertIsNotNone(finished["finished_at"])
            self.assertEqual([run_id], [item["id"] for item in list_runs(history_dir)])

    def test_invalid_run_id_cannot_escape_history_directory(self):
        with tempfile.TemporaryDirectory() as history_dir:
            self.assertIsNone(get_run(history_dir, "../state"))

    def test_list_runs_rejects_invalid_limits(self):
        with tempfile.TemporaryDirectory() as history_dir:
            with self.assertRaises(ValueError):
                list_runs(history_dir, "many")
            with self.assertRaises(ValueError):
                list_runs(history_dir, 0)

    def test_artifact_records_output_source_and_config_hashes(self):
        with tempfile.TemporaryDirectory() as data_dir:
            history_dir = os.path.join(data_dir, "run_history")
            output = os.path.join(data_dir, "report.md")
            source = os.path.join(data_dir, "book.json")
            config = os.path.join(data_dir, "config.json")
            for path, content in ((output, b"report"), (source, b"source"),
                                  (config, b"config")):
                with open(path, "wb") as handle:
                    handle.write(content)
            run_id = start_run(history_dir, "batch_review")

            artifact = record_artifact(
                history_dir, run_id, output, "batch_review_report", data_dir,
                source_paths=[source], config_path=config)

            self.assertEqual("report.md", artifact["path"])
            self.assertEqual(64, len(artifact["sha256"]))
            self.assertEqual("book.json", artifact["sources"][0]["path"])
            self.assertEqual("config.json", artifact["config"]["path"])

    def test_artifact_size_and_digest_use_the_same_opened_version(self):
        real_open = open
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "report.txt")
            replacement = os.path.join(root, "replacement.txt")
            original = b"original report"
            with real_open(path, "wb") as handle:
                handle.write(original)
            with real_open(replacement, "wb") as handle:
                handle.write(b"replacement with a different size")
            run_id = start_run(os.path.join(root, "history"), "review")

            def replace_after_open(filename, *args, **kwargs):
                handle = open_export_reader(filename) if filename == path and args == ("rb",) else real_open(filename, *args, **kwargs)
                if filename == path and args == ("rb",):
                    replace_export_output(replacement, path)
                return handle

            with patch("run_history.open", side_effect=replace_after_open):
                artifact = record_artifact(os.path.join(root, "history"), run_id,
                                           path, "report", root)
            self.assertEqual(hashlib.sha256(original).hexdigest(), artifact["sha256"])
            self.assertEqual(len(original), artifact["size_bytes"])
            self.assertEqual(artifact, get_run(os.path.join(root, "history"),
                                             run_id)["artifacts"][0])

    def test_in_place_change_during_hashing_refuses_receipt_publication(self):
        real_open = open
        real_sha256 = hashlib.sha256
        for same_size in (False, True):
            with self.subTest(same_size=same_size), tempfile.TemporaryDirectory() as root:
                path = os.path.join(root, "report.txt")
                original = b"original report"
                with real_open(path, "wb") as handle:
                    handle.write(original)
                run_id = start_run(os.path.join(root, "history"), "review")
                before = get_run(os.path.join(root, "history"), run_id)
                digest = real_sha256()

                def update(block):
                    digest.update(block)
                    with real_open(path, "r+b") as handle:
                        handle.write(b"changed content" if same_size else b"longer changed report")
                        handle.truncate()
                    stat = os.stat(path)
                    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

                proxy = Mock(update=update, hexdigest=digest.hexdigest)
                with patch.object(run_history.hashlib, "sha256", return_value=proxy):
                    with self.assertRaisesRegex(ValueError, "changed while hashing"):
                        record_artifact(os.path.join(root, "history"), run_id,
                                        path, "report", root)
                self.assertEqual(before, get_run(os.path.join(root, "history"), run_id))

    def test_shared_runner_records_failure_and_releases_task(self):
        key = "_test_history_failure"
        core.process_state[key] = {"running": True, "logs": [], "process": None}
        try:
            with tempfile.TemporaryDirectory() as history_dir, \
                 patch.object(core, "RUN_HISTORY_DIR", history_dir):
                core._run_claimed_background_task(
                    key, lambda: (_ for _ in ()).throw(OSError("launch failed")))
                records = list_runs(history_dir)

            self.assertEqual("failed", records[0]["status"])
            self.assertEqual("launch failed", records[0]["error"])
            self.assertFalse(core.process_state[key]["running"])
        finally:
            core.process_state.pop(key, None)

    def test_history_failure_does_not_block_task(self):
        key = "_test_history_unavailable"
        callback = Mock()
        core.process_state[key] = {"running": True, "logs": [], "process": None}
        try:
            with patch.object(core, "start_run", side_effect=OSError("disk unavailable")):
                core._run_claimed_background_task(key, callback)
            callback.assert_called_once_with()
            self.assertFalse(core.process_state[key]["running"])
        finally:
            core.process_state.pop(key, None)

    def test_run_summary_updates_atomically_without_changing_identity(self):
        with tempfile.TemporaryDirectory() as history_dir:
            run_id = start_run(history_dir, "voicelab")
            original = get_run(history_dir, run_id)
            updated = update_run(history_dir, run_id, {
                "stages": [{"name": "train", "status": "completed"}],
                "next_action": "Review adapters.",
            })
        self.assertEqual(run_id, updated["id"])
        self.assertEqual(original["started_at"], updated["started_at"])
        self.assertEqual("completed", updated["stages"][0]["status"])

    def test_run_identity_fields_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as history_dir:
            run_id = start_run(history_dir, "voicelab")
            with self.assertRaises(ValueError):
                update_run(history_dir, run_id, {"id": "run_attacker"})
            self.assertEqual(run_id, get_run(history_dir, run_id)["id"])

    def test_failed_summary_write_preserves_previous_record(self):
        with tempfile.TemporaryDirectory() as history_dir:
            run_id = start_run(history_dir, "voicelab")
            before = get_run(history_dir, run_id)
            with patch("run_history.atomic_json_write", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    update_run(history_dir, run_id, {"stages": [{"status": "failed"}]})
            self.assertEqual(before, get_run(history_dir, run_id))

    def test_a_failed_run_keeps_its_reason_without_a_folder(self):
        key = "test_run_history_path"
        failure = PermissionError(13, "Permission denied", "/srv/PrivateShelf/audiobook.mp3")
        core.process_state[key] = {"running": True, "logs": [], "process": None}
        try:
            with tempfile.TemporaryDirectory() as history_dir, \
                 patch.object(core, "RUN_HISTORY_DIR", history_dir):
                core._run_claimed_background_task(key, Mock(side_effect=failure))
                [run] = list_runs(history_dir)
        finally:
            core.process_state.pop(key, None)
        # Windows has a sentence for the user. Linux and macOS keep the short reason.
        reason = ("The system did not let the app change audiobook.mp3. Check the permissions of the file, "
                  "then try again.") if os.name == "nt" else "PermissionError (Permission denied)"
        self.assertEqual(("failed", reason), (run["status"], run["error"]))

    def test_startup_marks_only_running_records_interrupted(self):
        with tempfile.TemporaryDirectory() as history_dir:
            running_id = start_run(history_dir, "voicelab")
            completed_id = start_run(history_dir, "review")
            finish_run(history_dir, completed_id, "completed")
            changed = mark_interrupted_runs(history_dir)
            self.assertEqual([running_id], [item["id"] for item in changed])
            self.assertEqual("interrupted", get_run(history_dir, running_id)["status"])
            self.assertEqual("completed", get_run(history_dir, completed_id)["status"])

    def test_retention_preserves_active_and_newest_failure(self):
        with tempfile.TemporaryDirectory() as history_dir:
            active = start_run(history_dir, "voicelab")
            old_failed = start_run(history_dir, "voicelab")
            finish_run(history_dir, old_failed, "failed")
            newest_failed = start_run(history_dir, "voicelab")
            finish_run(history_dir, newest_failed, "failed")
            completed = start_run(history_dir, "voicelab")
            finish_run(history_dir, completed, "completed")
            removed = prune_runs(history_dir, max_count=0, max_age_days=0)
            self.assertIsNotNone(get_run(history_dir, active))
            self.assertIsNotNone(get_run(history_dir, newest_failed))
            self.assertIn(old_failed, removed)
            self.assertIn(completed, removed)

    def test_retention_never_deletes_path_for_malformed_record_id(self):
        with tempfile.TemporaryDirectory() as history_dir:
            outside = os.path.join(history_dir, "..", "sentinel.json")
            with open(outside, "w") as handle:
                handle.write("keep")
            record_path = os.path.join(history_dir, "run_bad.json")
            with open(record_path, "w") as handle:
                handle.write('{"id":"../sentinel", "status":"completed",'
                             '"started_at":"2000-01-01T00:00:00+00:00"}')
            prune_runs(history_dir, max_count=0, max_age_days=0)
            self.assertTrue(os.path.exists(outside))




class RunTimestampPruningTests(unittest.TestCase):
    def test_naive_timestamps_follow_invalid_record_policy_and_protected_runs_survive(self):
        import datetime
        import json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = datetime.datetime.now(datetime.timezone.utc)
            records = {
                "run_naive_old": ("completed", "2025-01-01T00:00:00"),
                "run_naive_recent": ("completed", now.replace(tzinfo=None).isoformat()),
                "run_old": ("completed", (now - datetime.timedelta(days=100)).isoformat()),
                "run_recent": ("completed", now.isoformat()),
                "run_active": ("running", "2025-01-01T00:00:00"),
                "run_failed": ("failed", now.replace(tzinfo=None).isoformat()),
            }
            for run_id, (status, timestamp) in records.items():
                (root / f"{run_id}.json").write_text(json.dumps({
                    "id": run_id, "task": "review", "status": status, "started_at": timestamp}))
            preserved = {key: (root / f"{key}.json").read_bytes()
                         for key in ("run_recent", "run_active", "run_failed")}
            self.assertEqual({"run_naive_old", "run_naive_recent", "run_old"}, set(prune_runs(tmp)))
            for key, raw in preserved.items():
                self.assertEqual(raw, (root / f"{key}.json").read_bytes())
            self.assertEqual(set(preserved), {r["id"] for r in list_runs(tmp)})


if __name__ == "__main__":
    unittest.main()
