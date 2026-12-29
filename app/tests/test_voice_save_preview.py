"""Voice save and seed repair distinguish book read failures from failed writes (#3822)."""
import errno
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import core
from routers import voices
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES


class VoiceSavePreviewTests(unittest.TestCase):
    def test_failed_backup_or_publication_is_a_server_error(self):
        self._check_write_failures(errno.EIO, 500)

    def test_full_disk_keeps_its_own_error_during_backup_and_publication(self):
        self._check_write_failures(errno.ENOSPC, 507)

    def _check_write_failures(self, code, status):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / "voice_config.json"
            script = root / "annotated_script.json"
            config.write_bytes(b'{"A": {"voice": "Ryan", "seed": "-1"}}')
            script.write_bytes(b'[{"speaker": "A", "text": "Test."}]')
            (root / "state.json").write_bytes(b'{"active_book_id": "book", "book_generation": "one"}')
            before = config.read_bytes()
            app = FastAPI()
            app.include_router(voices.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            with patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(config)), \
                    patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script)), \
                    TestClient(app, raise_server_exceptions=False) as client:
                page = client.get("/api/voice_config/snapshot")
                self.assertEqual(200, page.status_code, page.text)
                guards = {key: page.json()[key] for key in ("revision", "book_token")}
                save = {**guards, "voices": {"A": {"voice": "Aiden"}}}
                for route, payload, step in (
                    ("save", save, "atomic_json_write"),
                    ("seed_unseeded", guards, "shutil.copy2"),
                    ("seed_unseeded", guards, "atomic_json_write"),
                ):
                    error = OSError(code, "Write failed", str(config))
                    with self.subTest(route=route, step=step), patch("voice_config_store." + step, side_effect=error) as write:
                        response = client.post("/api/voice_config/" + route, json=payload)
                        write.assert_called_once()
                        self.assertEqual(status, response.status_code, response.text)
                        self.assertNotIn(str(root), response.text)
                        if status == 507:
                            self.assertEqual("error.voice.disk_full", response.json()["message_key"])
                        self.assertEqual(before, config.read_bytes())
                # Only the failed seed publication gets as far as finishing the backup.
                backup, = root.glob("voice_config.json.bak-*")
                self.assertEqual(before, backup.read_bytes())
