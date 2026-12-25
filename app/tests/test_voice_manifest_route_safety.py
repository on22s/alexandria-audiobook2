"""Regression tests for corrupt voice design and clone manifest route safety (#4076)."""

import asyncio
from contextlib import ExitStack
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient

import core
from routers import voice_design as vd
from tests import test_voice_reference_import as fixtures
from utils import file_lock


def _make_app():
    api = FastAPI()
    api.add_exception_handler(core.AppError, core.handle_app_error)
    api.include_router(vd.router)
    return api


def _deep_nested_json(depth: int) -> bytes:
    return ("[" * depth + "1" + "]" * depth).encode("utf-8")


def _deep_nested_object_list_json(depth: int) -> bytes:
    return ("[" + '{"a":' * depth + "1" + "}" * depth + "]").encode("utf-8")


class VoiceManifestRouteSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.secret_dir = self.root / "private_host_folder_4076"
        self.designs_dir = self.secret_dir / "designed_voices"
        self.previews_dir = self.designs_dir / "previews"
        self.clones_dir = self.secret_dir / "clone_voices"
        self.uploads_dir = self.secret_dir / "uploads"
        for folder in (self.previews_dir, self.clones_dir, self.uploads_dir):
            folder.mkdir(parents=True)
        self.designs_manifest = self.designs_dir / "manifest.json"
        self.clones_manifest = self.clones_dir / "manifest.json"
        self.preview_wav = self.previews_dir / "preview.wav"
        self.preview_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
        self.design_wav = self.designs_dir / "v1.wav"
        self.design_wav.write_bytes(b"RIFFdesign")
        self.clone_wav = self.clones_dir / "v1.wav"
        self.clone_wav.write_bytes(b"RIFFclone")
        self.app = _make_app()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for attr, value in (
            ("DESIGNED_VOICES_DIR", str(self.designs_dir)),
            ("DESIGNED_VOICES_MANIFEST", str(self.designs_manifest)),
            ("CLONE_VOICES_DIR", str(self.clones_dir)),
            ("CLONE_VOICES_MANIFEST", str(self.clones_manifest)),
            ("UPLOADS_DIR", str(self.uploads_dir)),
        ):
            self.stack.enter_context(patch.object(vd, attr, value))
        self.stack.enter_context(patch.object(core, "DATA_DIR", str(self.secret_dir)))

    def _assert_no_path_leak(self, text: str):
        self.assertNotIn(str(self.root), text)
        self.assertNotIn(str(self.secret_dir), text)
        self.assertNotIn("private_host_folder_4076", text)

    def test_delete_routes_handle_missing_id_rows_without_keyerror_500(self):
        with TestClient(self.app, raise_server_exceptions=False) as client:
            for manifest_path, route in (
                (self.designs_manifest, "/api/voice_design/v1"),
                (self.clones_manifest, "/api/clone_voices/v1"),
            ):
                with self.subTest(route=route, case="missing_id_only"):
                    raw = json.dumps([{"name": "noid"}]).encode("utf-8")
                    manifest_path.write_bytes(raw)
                    response = client.delete(route)
                    self.assertEqual(404, response.status_code, response.text)
                    self._assert_no_path_leak(response.text)
                    self.assertEqual(raw, manifest_path.read_bytes())

            for manifest_path, wav_path, route in (
                (self.designs_manifest, self.design_wav, "/api/voice_design/v1"),
                (self.clones_manifest, self.clone_wav, "/api/clone_voices/v1"),
            ):
                with self.subTest(route=route, case="mixed_valid_and_missing_id"):
                    wav_path.write_bytes(b"RIFFkeep")
                    rows = [{"name": "noid"}, {"id": "v1", "filename": "v1.wav"}, {"id": None}]
                    manifest_path.write_text(json.dumps(rows), encoding="utf-8")
                    response = client.delete(route)
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertFalse(wav_path.exists())
                    kept = json.loads(manifest_path.read_text(encoding="utf-8"))
                    self.assertEqual([{"name": "noid"}, {"id": None}], kept)

    def test_corrupt_manifests_return_409_without_path_leak_on_save_and_delete(self):
        corrupt_payloads = (
            ("non_dict_int", b"[123]"),
            ("non_dict_null", b"[null]"),
            ("non_dict_mixed", b'[{"id": "v1", "filename": "v1.wav"}, 123]'),
            ("non_list_object", b'{"id": "v1"}'),
            ("non_list_scalar", b"42"),
            ("malformed_json", b"{not valid json"),
            ("invalid_utf8", b"\xff\xfe\x80\x81"),
            ("deep_nested_list", _deep_nested_json(1500)),
            ("deep_nested_object", _deep_nested_object_list_json(1500)),
            ("deep_nested_object_200", _deep_nested_object_list_json(200)),
        )
        save_payload = {
            "name": "Safe Voice",
            "description": "Warm narrator.",
            "sample_text": "Synthetic sample line.",
            "preview_file": "preview.wav",
        }
        with TestClient(self.app, raise_server_exceptions=False) as client:
            for label, raw in corrupt_payloads:
                with self.subTest(case=label):
                    self.designs_manifest.write_bytes(raw)
                    self.clones_manifest.write_bytes(raw)
                    self.design_wav.write_bytes(b"RIFFdesign")
                    self.clone_wav.write_bytes(b"RIFFclone")

                    save_resp = client.post("/api/voice_design/save", json=save_payload)
                    self.assertEqual(409, save_resp.status_code, f"{label} save: {save_resp.text}")
                    self._assert_no_path_leak(save_resp.text)
                    self.assertEqual(raw, self.designs_manifest.read_bytes())

                    del_design = client.delete("/api/voice_design/v1")
                    self.assertEqual(409, del_design.status_code, f"{label} delete design: {del_design.text}")
                    self._assert_no_path_leak(del_design.text)
                    self.assertEqual(raw, self.designs_manifest.read_bytes())
                    self.assertTrue(self.design_wav.exists())

                    del_clone = client.delete("/api/clone_voices/v1")
                    self.assertEqual(409, del_clone.status_code, f"{label} delete clone: {del_clone.text}")
                    self._assert_no_path_leak(del_clone.text)
                    self.assertEqual(raw, self.clones_manifest.read_bytes())
                    self.assertTrue(self.clone_wav.exists())

                    list_design = client.get("/api/voice_design/list")
                    self.assertEqual(200, list_design.status_code, f"{label} list design: {list_design.text}")
                    self._assert_no_path_leak(list_design.text)
                    if label != "non_dict_mixed":
                        self.assertEqual([], list_design.json())

                    list_clone = client.get("/api/clone_voices/list")
                    self.assertEqual(200, list_clone.status_code, f"{label} list clone: {list_clone.text}")
                    self._assert_no_path_leak(list_clone.text)
                    if label != "non_dict_mixed":
                        self.assertEqual([], list_clone.json())

    def test_load_manifest_for_update_is_path_free_on_corruption_and_oserror(self):
        for label, raw in (
            ("non_dict", b"[123]"),
            ("invalid_utf8", b"\xff\xfe"),
            ("bad_json", b"{"),
            ("deep_json", _deep_nested_json(1500)),
            ("deep_object_200", _deep_nested_object_list_json(200)),
        ):
            with self.subTest(case=label):
                self.designs_manifest.write_bytes(raw)
                with self.assertLogs(core.logger, "WARNING") as logs:
                    with self.assertRaises(ValueError) as raised:
                        core._load_manifest(str(self.designs_manifest), for_update=True)
                self._assert_no_path_leak(str(raised.exception))
                self._assert_no_path_leak("\n".join(logs.output))

        # Directory in place of manifest.json triggers OSError without leaking host path.
        dir_manifest = self.designs_dir / "manifest_dir"
        dir_manifest.mkdir()
        with self.assertLogs(core.logger, "WARNING") as logs:
            with self.assertRaises(ValueError) as raised:
                core._load_manifest(str(dir_manifest), for_update=True)
        self._assert_no_path_leak(str(raised.exception))
        self._assert_no_path_leak("\n".join(logs.output))

    def test_clone_upload_on_corrupt_manifest_returns_409_and_leaves_no_orphan_wav(self):
        payload = fixtures._wav_bytes(fixtures._tone(5.0))
        raw = b"[123]"
        self.clones_manifest.write_bytes(raw)
        before_files = {p.name for p in self.clones_dir.iterdir()}

        async def upload():
            upload_file = UploadFile(filename="NewVoice.wav", file=io.BytesIO(payload))
            return await vd.clone_voices_upload(
                upload_file,
                ref_text="A clean synthetic sentence.",
                rights_confirmed=True,
            )

        with self.assertRaises(vd.HTTPException) as raised:
            asyncio.run(upload())
        self.assertEqual(409, raised.exception.status_code)
        self._assert_no_path_leak(str(raised.exception.detail))
        self.assertEqual(raw, self.clones_manifest.read_bytes())
        after_files = {p.name for p in self.clones_dir.iterdir() if not p.name.endswith(".lock")}
        self.assertEqual(before_files, after_files)

    def test_clone_delete_translates_lock_timeout_and_enospc(self):
        self.clones_manifest.write_text(
            json.dumps([{"id": "v1", "filename": "v1.wav"}]),
            encoding="utf-8",
        )
        with TestClient(self.app, raise_server_exceptions=False) as client:
            with file_lock(str(self.clones_manifest)), \
                    patch.object(vd, "file_lock", side_effect=lambda path: file_lock(path, timeout=0.05)):
                busy = client.delete("/api/clone_voices/v1")
            self.assertEqual(409, busy.status_code, busy.text)
            self.assertEqual("error.voice.design.busy", busy.json().get("message_key"))
            self._assert_no_path_leak(busy.text)
            self.assertTrue(self.clone_wav.exists())

            with patch.object(vd, "_save_manifest", side_effect=OSError(28, "No space left on device")):
                full = client.delete("/api/clone_voices/v1")
            self.assertEqual(507, full.status_code, full.text)
            self.assertEqual("error.voice.disk_full", full.json().get("message_key"))
            self._assert_no_path_leak(full.text)
            self.assertTrue(self.clone_wav.exists())

    def test_finish_interrupted_voice_deletions_survives_corrupt_manifest_and_recovers_sibling(self):
        for label, raw in (
            ("non_dict", b"[123]"),
            ("invalid_utf8", b"\xff\xfe"),
            ("malformed_json", b"{bad"),
            ("deep_json", _deep_nested_json(1500)),
        ):
            with self.subTest(case=label):
                self.designs_manifest.write_bytes(raw)
                design_aside = self.designs_dir / ".del-keepme.wav"
                design_aside.write_bytes(b"RIFFkeepdesign")

                # Sibling clone manifest is healthy and has both a listed and deleted aside file.
                self.clones_manifest.write_text(
                    json.dumps([{"id": "kept", "filename": "kept.wav"}, {"name": "noid"}]),
                    encoding="utf-8",
                )
                clone_kept = self.clones_dir / "kept.wav"
                clone_kept.unlink(missing_ok=True)
                (self.clones_dir / ".del-kept.wav").write_bytes(b"RIFFrestored")
                (self.clones_dir / ".del-gone.wav").write_bytes(b"RIFFremoved")
                (self.clones_dir / ".del-None.wav").write_bytes(b"RIFFnone")

                with self.assertLogs(vd.logger, "WARNING") as logs:
                    vd.finish_interrupted_voice_deletions()

                self._assert_no_path_leak("\n".join(logs.output))
                # Corrupt design manifest left its .del-* file untouched (no data loss).
                self.assertTrue(design_aside.exists())
                self.assertEqual(b"RIFFkeepdesign", design_aside.read_bytes())
                # Healthy sibling clone folder still finished recovery cleanly.
                self.assertEqual(b"RIFFrestored", clone_kept.read_bytes())
                self.assertFalse((self.clones_dir / ".del-kept.wav").exists())
                self.assertFalse((self.clones_dir / ".del-gone.wav").exists())
                self.assertFalse((self.clones_dir / ".del-None.wav").exists())
                design_aside.unlink()

    def test_cleanup_accept_and_design_edit_handle_corrupt_and_missing_id_manifests(self):
        # Design edit flow with missing-"id" row returns clean 404 (not KeyError 500).
        self.designs_manifest.write_text(json.dumps([{"name": "noid"}]), encoding="utf-8")
        with TestClient(self.app, raise_server_exceptions=False) as client:
            edit_resp = client.post(
                "/api/voice_design/save",
                json={
                    "voice_id": "v1",
                    "name": "Updated Voice",
                    "description": "Warm narrator.",
                    "sample_text": "Synthetic sample line.",
                    "preview_file": "preview.wav",
                },
            )
            self.assertEqual(404, edit_resp.status_code, edit_resp.text)
            self._assert_no_path_leak(edit_resp.text)

        # Cleanup publication lookup & accept on corrupt clone manifest returns clean 409 without path leak.
        for label, raw in (("non_dict", b"[123]"), ("invalid_utf8", b"\xff\xfe")):
            with self.subTest(case=label):
                self.clones_manifest.write_bytes(raw)
                with self.assertRaises(vd.HTTPException) as raised:
                    vd._find_cleanup_publication("pub-123")
                self.assertEqual(409, raised.exception.status_code)
                self._assert_no_path_leak(str(raised.exception.detail))
                self.assertEqual(raw, self.clones_manifest.read_bytes())


if __name__ == "__main__":
    unittest.main()
