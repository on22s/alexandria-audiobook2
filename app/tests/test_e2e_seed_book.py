"""Tests for tools/e2e/seed_book.py so seeded rows stay rendered on load (#4355)."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from project import ProjectManager
from repair_voice_config import get_unseeded_voice_seed_changes
from routers import editor, voices
from tests.refactor_patch_helpers import get_editor_family, patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED_BOOK_PATH = REPO_ROOT / "tools" / "e2e" / "seed_book.py"


def load_seed_book_module():
    spec = importlib.util.spec_from_file_location("e2e_seed_book", SEED_BOOK_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class E2ESeedBookTests(unittest.TestCase):
    def test_seeded_book_preserves_rendered_lines_on_voice_and_status_snapshots(self):
        seed_book = load_seed_book_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_book.main(tmp)
            manager = ProjectManager(tmp)
            voice_path = root / "voice_config.json"
            script_path = root / "annotated_script.json"
            self.assertTrue(voice_path.is_file())
            voice_config = json.loads(voice_path.read_text(encoding="utf-8"))
            speakers = list(dict.fromkeys(row[0] for row in seed_book.ROWS))
            self.assertEqual(set(voice_config), set(speakers))
            self.assertEqual(get_unseeded_voice_seed_changes(voice_config), [])
            for speaker in speakers:
                validated = voices.VoiceConfigItem.model_validate(voice_config[speaker])
                self.assertEqual(validated.type, "custom")
                self.assertNotIn(str(validated.seed).strip(), ("", "-1"))

            app = FastAPI()
            app.include_router(editor.router)
            app.include_router(voices.router)
            with patch_family(get_editor_family(), "project_manager", manager), \
                    patch_family(get_editor_family(), "SCRIPT_PATH", str(script_path)), \
                    patch_family(VOICE_ROUTE_MODULES, "project_manager", manager), \
                    patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script_path)), \
                    patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(voice_path)), \
                    TestClient(app) as client:
                voice_resp = client.get("/api/voice_config/snapshot")
                self.assertEqual(voice_resp.status_code, 200, voice_resp.text)
                voice_snap = voice_resp.json()
                self.assertEqual(voice_snap["seed_changes"], [])
                self.assertEqual(len(voice_snap["voices"]), len(speakers))
                # app-eris-voice-cards.js auto-saves defaults whenever any voice
                # entry is missing or empty, which resets rendered lines to pending.
                for entry in voice_snap["voices"]:
                    self.assertTrue(entry["config"], f"empty voice config for {entry['name']}")

                status_resp = client.get("/api/chunks/status")
                self.assertEqual(status_resp.status_code, 200, status_resp.text)
                status = status_resp.json()
                self.assertEqual(status["total"], len(seed_book.ROWS))
                self.assertEqual([row["status"] for row in status["chunks"]], ["done"] * len(seed_book.ROWS))
                for row in status["chunks"]:
                    self.assertTrue(row["audio_path"])
                    self.assertTrue((root / row["audio_path"]).is_file())

                # Saving the seeded config again keeps every line rendered.
                same_resp = client.post("/api/voice_config/save", json={
                    "revision": voice_snap["revision"],
                    "book_token": voice_snap["book_token"],
                    "voices": voice_config,
                })
                self.assertEqual(same_resp.status_code, 200, same_resp.text)
                after = client.get("/api/chunks/status").json()
                self.assertEqual([row["status"] for row in after["chunks"]], ["done"] * len(seed_book.ROWS))
                self.assertTrue(all(row["audio_path"] for row in after["chunks"]))

    def test_missing_voice_config_invalidation_regression_control(self):
        seed_book = load_seed_book_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_book.main(tmp)
            voice_path = root / "voice_config.json"
            script_path = root / "annotated_script.json"
            voice_path.unlink()
            manager = ProjectManager(tmp)
            app = FastAPI()
            app.include_router(editor.router)
            app.include_router(voices.router)
            with patch_family(get_editor_family(), "project_manager", manager), \
                    patch_family(get_editor_family(), "SCRIPT_PATH", str(script_path)), \
                    patch_family(VOICE_ROUTE_MODULES, "project_manager", manager), \
                    patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script_path)), \
                    patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(voice_path)), \
                    TestClient(app) as client:
                voice_snap = client.get("/api/voice_config/snapshot").json()
                self.assertTrue(all(not entry["config"] for entry in voice_snap["voices"]))
                defaults = {entry["name"]: {"type": "custom", "voice": "Aiden", "seed": "-1"}
                            for entry in voice_snap["voices"]}
                save_resp = client.post("/api/voice_config/save", json={
                    "revision": voice_snap["revision"],
                    "book_token": voice_snap["book_token"],
                    "voices": defaults,
                })
                self.assertEqual(save_resp.status_code, 200, save_resp.text)
                after = client.get("/api/chunks/status").json()
                self.assertEqual([row["status"] for row in after["chunks"]], ["pending"] * len(seed_book.ROWS))
                self.assertTrue(all(row["audio_path"] is None for row in after["chunks"]))

    def test_seed_book_rejects_nonempty_or_symlinked_directory(self):
        seed_book = load_seed_book_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nonempty = root / "nonempty"
            nonempty.mkdir()
            (nonempty / "marker").write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                seed_book.main(str(nonempty))

            real_empty = root / "empty"
            real_empty.mkdir()
            link = root / "link"
            try:
                os.symlink(real_empty, link, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                if isinstance(exc, OSError) and getattr(exc, "winerror", exc.errno) != 1314:
                    raise
                # Keep testing the guard even without Windows symlink privileges.
                with patch.object(seed_book.os.path, "islink", return_value=True), self.assertRaises(ValueError):
                    seed_book.main(str(real_empty))
            else:
                with self.assertRaises(ValueError):
                    seed_book.main(str(link))


if __name__ == "__main__":
    unittest.main()
