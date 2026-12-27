"""#3942: Cancel with no render running keeps a line `done` if the same take would be made again."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from routers import editor
from tests.test_issue_3942_stuck_chunk_restore import _HELPER, _publish_proven_row
from tests.refactor_patch_helpers import get_editor_family, patch_family


def _set_voice(**fields):
    def change(root, manager, rows):
        path = Path(manager.voice_config_path)
        voices = json.loads(path.read_text(encoding="utf-8"))
        voices["NARRATOR"].update(fields)
        path.write_text(json.dumps(voices), encoding="utf-8")
    return change


class EditorIdleCancelRestoreTests(unittest.TestCase):
    def test_idle_cancel_keeps_only_a_take_that_would_be_made_again(self):
        for label, change, status in (
                ("nothing changed", lambda root, manager, rows: None, "done"),
                ("another seed", _set_voice(seed=7), "pending"),
                ("a random seed", _set_voice(seed=-1), "pending"),
                ("no proof", lambda root, manager, rows: rows[0].pop("take_publication"), "pending"),
                ("a cut recording", lambda root, manager, rows: (root / rows[0]["audio_path"]).write_bytes(b"RIFF"),
                 "pending"),
                ("another text", lambda root, manager, rows: rows[0].update(text="Different text."), "pending")):
            with self.subTest(label), _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
                published, _ = _publish_proven_row(root, manager)
                rows = manager.load_chunks()
                rows[0]["status"] = "generating"
                change(root, manager, rows)
                manager.save_chunks(rows)
                manager.invalidate_config_cache()
                with patch_family(get_editor_family(), "DATA_DIR", str(root)), \
                     patch_family(get_editor_family(), "SCRIPT_PATH", str(root / "annotated_script.json")), \
                     patch_family(get_editor_family(), "project_manager", manager), \
                     patch_family(get_editor_family(), "is_task_running", return_value=False):
                    self.assertEqual({"status": "not_running", "reset_chunks": 1}, editor._apply_audio_cancel())
                after = manager.load_chunks()[0]
                self.assertEqual(status, after["status"])
                self.assertEqual(published["audio_path"], after["audio_path"])
                self.assertTrue((root / published["audio_path"]).is_file())

    def test_idle_cancel_leaves_a_line_that_another_server_changed_meanwhile(self):
        for change in ({"text": "Edited meanwhile."}, {"status": "done", "audio_path": "voicelines/newer.wav"}):
            with self.subTest(change), _HELPER.fixture(False) as (root, manager, _, _), _HELPER.owner():
                _publish_proven_row(root, manager)
                rows = manager.load_chunks()
                rows[0]["status"] = "generating"
                manager.save_chunks(rows)

                def compare(project, chunks, change=change):
                    live = project.load_chunks()
                    live[0].update(change)
                    project.save_chunks(live)
                    return {0: "pending"}

                with patch_family(get_editor_family(), "DATA_DIR", str(root)), \
                     patch_family(get_editor_family(), "SCRIPT_PATH", str(root / "annotated_script.json")), \
                     patch_family(get_editor_family(), "project_manager", manager), \
                     patch_family(get_editor_family(), "is_task_running", return_value=False), \
                     patch("publication_chunks.get_interrupted_chunk_statuses", compare):
                    self.assertEqual({"status": "not_running", "reset_chunks": 0}, editor._apply_audio_cancel())
                after = manager.load_chunks()[0]
                self.assertEqual({"status": "generating", **change}, {key: after[key] for key in {"status": 0, **change}})


if __name__ == "__main__":
    unittest.main()
