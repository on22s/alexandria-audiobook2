"""Regression tests for corrupt voice design and clone manifest route safety (#4076)."""

import asyncio
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient

import core
import perugius_manifest
from routers import voice_design as vd
from tests import test_voice_reference_import as fixtures
from tests.test_support import can_symlink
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

    def test_a_manifest_that_another_program_holds_is_not_called_corrupt(self):
        # The rule of #3838. Windows refuses to open a file that another program holds.
        import file_access
        refusal = file_access.FileRefusal("Another program has manifest.json open.", "error.file.in_use", {})
        for manifest_path, call in (
            (self.designs_manifest, lambda: vd._delete_voice_design("v1")),
            (self.clones_manifest, lambda: vd._delete_clone_voice("v1")),
            (self.clones_manifest, lambda: vd._append_manifest_entry(str(self.clones_manifest), {"id": "v2"})),
            (self.clones_manifest, lambda: vd._find_cleanup_publication("pub-1")),
        ):
            raw = json.dumps([{"id": "v1", "filename": "v1.wav"}]).encode("utf-8")
            manifest_path.write_bytes(raw)
            held = PermissionError(13, "Permission denied", str(manifest_path))
            with self.subTest(manifest=manifest_path.parent.name), \
                    patch.object(core, "_open_regular_manifest_bytes", side_effect=held):
                with patch.object(core, "get_file_refusal", return_value=refusal), \
                        self.assertRaises(PermissionError) as raised:
                    call()
                self.assertIs(held, raised.exception)
                # Without a reason for the user it stays the path-free refusal.
                with self.assertRaises((core.ManifestStorageError, vd.HTTPException)) as refused:
                    call()
                self._assert_no_path_leak(str(refused.exception))
            self.assertEqual(raw, manifest_path.read_bytes())

    def test_a_voice_with_a_long_name_from_an_older_version_can_be_deleted(self):
        # Until 2026-10-02 the app capped a name at 150 characters, not bytes.
        name = "\u58f0" * 75 + "_0123456789ab.wav"
        self.assertGreater(len(name.encode("utf-8")), vd._MAX_VOICE_ASSET_FILENAME_BYTES)
        with TestClient(self.app, raise_server_exceptions=False) as client:
            for folder, manifest_path, route in (
                (self.designs_dir, self.designs_manifest, "/api/voice_design/v1"),
                (self.clones_dir, self.clones_manifest, "/api/clone_voices/v1"),
            ):
                with self.subTest(route=route):
                    (folder / name).write_bytes(b"RIFF")
                    manifest_path.write_text(json.dumps([{"id": "v1", "filename": name}]), encoding="utf-8")
                    response = client.delete(route)
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertFalse((folder / name).exists())
                    self.assertEqual([], json.loads(manifest_path.read_text(encoding="utf-8")))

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

                # The start records the skipped step, so the error comes back after both lists.
                with self.assertLogs(vd.logger, "WARNING") as logs, \
                        self.assertRaises(core.ManifestStorageError):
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

        # Cleanup publication lookup & accept on corrupt clone manifest raises ManifestStorageError
        # (a ValueError subclass for strict fail-closed callers) and maps to HTTP 409 without path leak.
        for label, raw in (("non_dict", b"[123]"), ("invalid_utf8", b"\xff\xfe")):
            with self.subTest(case=label):
                self.clones_manifest.write_bytes(raw)
                with self.assertRaises(core.ManifestStorageError) as refused:
                    vd._find_cleanup_publication("pub-123")
                self.assertIsInstance(refused.exception, ValueError)
                with self.assertRaises(vd.HTTPException) as raised:
                    vd._raise_cleanup_error(refused.exception)
                self.assertEqual(409, raised.exception.status_code)
                self._assert_no_path_leak(str(raised.exception.detail))
                self.assertEqual(raw, self.clones_manifest.read_bytes())

    def test_edit_mode_rejects_bad_traversal_or_subdir_filenames_without_500_or_leak(self):
        outside_target = self.secret_dir / "secret.wav"
        outside_target.write_bytes(b"RIFFoutside")
        sub_dir = self.designs_dir / "sub"
        sub_dir.mkdir()
        sub_victim = sub_dir / "victim.wav"
        sub_victim.write_bytes(b"RIFFsub")
        aside_victim = self.designs_dir / ".del-other.wav"
        aside_victim.write_bytes(b"RIFFaside")
        preview_before = self.preview_wav.read_bytes()
        bad_rows = (
            ("non_string_int", [{"id": "v1", "filename": 123}], "v1"),
            ("traversal_filename", [{"id": "v1", "filename": "../secret.wav"}], "v1"),
            ("subdir_previews", [{"id": "v1", "filename": "previews/preview.wav"}], "v1"),
            ("subdir_nested", [{"id": "v1", "filename": "sub/victim.wav"}], "v1"),
            ("directory_previews", [{"id": "v1", "filename": "previews"}], "v1"),
            ("directory_sub", [{"id": "v1", "filename": "sub"}], "v1"),
            ("manifest_overwrite", [{"id": "v1", "filename": "manifest.json"}], "v1"),
            ("manifest_lock_overwrite", [{"id": "v1", "filename": "manifest.json.lock"}], "v1"),
            ("aside_prefix", [{"id": "v1", "filename": ".del-other.wav"}], "v1"),
            ("nul_filename", [{"id": "v1", "filename": "a\x00b.wav"}], "v1"),
            ("nul_voice_id_empty_filename", [{"id": "v1\x00", "filename": ""}], "v1\x00"),
            ("overlong_230_staging", [{"id": "v1", "filename": ("a" * 226) + ".wav"}], "v1"),
            ("overlong_filename", [{"id": "v1", "filename": ("a" * 300) + ".wav"}], "v1"),
            ("overlong_voice_id_empty_filename", [{"id": "a" * 300, "filename": ""}], "a" * 300),
            ("whitespace_filename", [{"id": "v1", "filename": "   "}], "v1"),
            ("padded_filename", [{"id": "v1", "filename": " v1.wav "}], "v1"),
            ("whitespace_voice_id", [{"id": "   ", "filename": "v1.wav"}], "   "),
            ("traversal_voice_id_empty_filename", [{"id": "../secret", "filename": ""}], "../secret"),
            ("file_as_dir_enotdir", [{"id": "v1", "filename": "v1.wav/child.wav"}], "v1"),
        )
        with TestClient(self.app, raise_server_exceptions=False) as client:
            for label, rows, voice_id in bad_rows:
                with self.subTest(case=label):
                    raw = json.dumps(rows).encode("utf-8")
                    self.designs_manifest.write_bytes(raw)
                    resp = client.post(
                        "/api/voice_design/save",
                        json={
                            "voice_id": voice_id,
                            "name": "Updated Voice",
                            "description": "Warm narrator.",
                            "sample_text": "Synthetic sample line.",
                            "preview_file": "preview.wav",
                        },
                    )
                    self.assertEqual(400, resp.status_code, f"{label}: {resp.text}")
                    self._assert_no_path_leak(resp.text)
                    self.assertEqual(raw, self.designs_manifest.read_bytes())
                    self.assertEqual(b"RIFFoutside", outside_target.read_bytes())
                    self.assertEqual(preview_before, self.preview_wav.read_bytes())
                    self.assertEqual(b"RIFFsub", sub_victim.read_bytes())
                    self.assertEqual(b"RIFFaside", aside_victim.read_bytes())

            # Valid edit with omitted filename still falls back safely to <voice_id>.wav.
            self.designs_manifest.write_text(json.dumps([{"id": "v1"}]), encoding="utf-8")
            ok_resp = client.post(
                "/api/voice_design/save",
                json={
                    "voice_id": "v1",
                    "name": "Updated Voice",
                    "description": "Warm narrator.",
                    "sample_text": "Synthetic sample line.",
                    "preview_file": "preview.wav",
                },
            )
            self.assertEqual(200, ok_resp.status_code, ok_resp.text)
            self.assertEqual("v1.wav", json.loads(self.designs_manifest.read_text(encoding="utf-8"))[0]["filename"])

    def test_delete_routes_reject_nul_reserved_previews_overlong_fifo_and_link_filenames(self):
        persona_file = self.designs_dir / "persona" / "book" / "sp" / "preview.wav"
        persona_file.parent.mkdir(parents=True)
        persona_file.write_bytes(b"RIFFpersona")
        preview_before = self.preview_wav.read_bytes()
        outside_dir = self.secret_dir / "outside_dir"
        outside_dir.mkdir()
        outside_victim = outside_dir / "victim.wav"
        outside_victim.write_bytes(b"RIFFoutside")

        with TestClient(self.app, raise_server_exceptions=False) as client:
            for base_dir, manifest_path, route in (
                (self.designs_dir, self.designs_manifest, "/api/voice_design/v1"),
                (self.clones_dir, self.clones_manifest, "/api/clone_voices/v1"),
            ):
                aside_file = base_dir / ".del-other.wav"
                aside_file.write_bytes(b"RIFFaside")
                cases = [
                    ("nul_filename", "v1\x00.wav"),
                    ("manifest_file", "manifest.json"),
                    ("manifest_upper", "MANIFEST.JSON"),
                    ("manifest_lock", "manifest.json.lock"),
                    ("aside_prefix", ".del-other.wav"),
                    ("overlong_300", ("a" * 300) + ".wav"),
                    ("backslash_sep", "sub\\victim.wav"),
                    ("drive_prefix", "C:v1.wav"),
                    ("padded_filename", " v1.wav"),
                    ("file_as_dir_enotdir", "v1.wav/child.wav"),
                ]
                if base_dir == self.designs_dir:
                    cases.extend([
                        ("previews_file", "previews/preview.wav"),
                        ("previews_dir", "previews"),
                        ("persona_file", "persona/book/sp/preview.wav"),
                    ])
                if can_symlink():
                    link_dir = base_dir / "linkdir"
                    if not link_dir.exists() and not link_dir.is_symlink():
                        link_dir.symlink_to(outside_dir, target_is_directory=True)
                    cases.append(("symlinked_parent_dir", "linkdir/victim.wav"))
                if hasattr(os, "mkfifo"):
                    fifo = base_dir / "fifo.wav"
                    if not fifo.exists():
                        os.mkfifo(fifo)
                    cases.append(("fifo_asset", "fifo.wav"))

                for label, bad_name in cases:
                    with self.subTest(route=route, case=label):
                        raw = json.dumps([{"id": "v1", "filename": bad_name}]).encode("utf-8")
                        manifest_path.write_bytes(raw)
                        resp = client.delete(route)
                        self.assertEqual(400, resp.status_code, f"{route} {label}: {resp.text}")
                        self._assert_no_path_leak(resp.text)
                        self.assertEqual(raw, manifest_path.read_bytes())
                        self.assertEqual(b"RIFFaside", aside_file.read_bytes())
                        self.assertEqual(b"RIFFoutside", outside_victim.read_bytes())
                        self.assertEqual(preview_before, self.preview_wav.read_bytes())
                        self.assertEqual(b"RIFFpersona", persona_file.read_bytes())

    def test_cleanup_accept_already_accepted_validates_id_and_filename_before_deleting_session(self):
        import hashlib
        import threading
        import time

        pub_id = "c" * 32
        wav_bytes = fixtures._wav_bytes(fixtures._tone(5.0))
        wav_sha = hashlib.sha256(wav_bytes).hexdigest()
        plan = vd.validate_cleanup_plan(1.0, False)
        provenance = {
            "ref_text": "Synthetic sentence.",
            "source_title": "",
            "source_url": "",
            "rights_basis": "",
            "rights_confirmed": True,
        }
        plan_dig = vd.plan_digest(plan)
        prov_dig = vd.provenance_digest(provenance)
        measures = {
            "duration_s": 5.0,
            "sample_rate": 24000,
            "peak": 0.5,
            "silence_ratio": 0.05,
            "clipping_ratio": 0.0,
            "sha256": wav_sha,
        }
        bad_existing_rows = (
            ("missing_id", {"filename": "v1.wav", "cleanup_receipt": {"publication_id": pub_id}}),
            ("blank_id", {"id": "   ", "filename": "v1.wav", "cleanup_receipt": {"publication_id": pub_id}}),
            ("missing_filename", {"id": "v1", "cleanup_receipt": {"publication_id": pub_id}}),
            ("traversal_filename", {"id": "v1", "filename": "../escape.wav", "cleanup_receipt": {"publication_id": pub_id}}),
            ("subdir_filename", {"id": "v1", "filename": "sub/victim.wav", "cleanup_receipt": {"publication_id": pub_id}}),
            ("manifest_filename", {"id": "v1", "filename": "manifest.json", "cleanup_receipt": {"publication_id": pub_id}}),
            ("nul_filename", {"id": "v1", "filename": "v1\x00.wav", "cleanup_receipt": {"publication_id": pub_id}}),
            ("overlong_filename", {"id": "v1", "filename": ("a" * 300) + ".wav", "cleanup_receipt": {"publication_id": pub_id}}),
        )
        for index, (label, row) in enumerate(bad_existing_rows):
            with self.subTest(case=label):
                token = f"{index:032x}"
                cleanup_dir = self.uploads_dir / ".reference-cleanup" / token
                cleanup_dir.mkdir(parents=True, exist_ok=True)
                for fname in ("source.wav", "original.wav", "candidate.wav"):
                    (cleanup_dir / fname).write_bytes(wav_bytes)
                session = {
                    "token": token,
                    "created": time.time(),
                    "consumed": False,
                    "plan": plan,
                    "plan_digest": plan_dig,
                    "audio_channel": "mix",
                    "publication_id": pub_id,
                    "provenance": provenance,
                    "provenance_digest": prov_dig,
                    "source_filename": "sample.wav",
                    "source_channels": 1,
                    "raw_source_sha256": wav_sha,
                    "normalized_original_sha256": wav_sha,
                    "candidate_sha256": wav_sha,
                    "original_measures": measures,
                    "candidate_measures": measures,
                    "verification": {},
                }
                (cleanup_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
                self.clones_manifest.write_text(json.dumps([row]), encoding="utf-8")
                with self.assertRaises(vd.HTTPException) as raised:
                    vd._accept_cleanup_sync(
                        token,
                        provenance,
                        prov_dig,
                        (wav_sha, wav_sha, wav_sha, plan_dig, prov_dig, "mix"),
                        threading.Event(),
                    )
                self.assertEqual(400, raised.exception.status_code)
                self._assert_no_path_leak(str(raised.exception.detail))
                self.assertTrue(cleanup_dir.is_dir(), "session dir must survive invalid existing manifest row")

        # A valid already-accepted publication returns already_accepted=True and cleans up its session dir.
        valid_token = "d" * 32
        valid_dir = self.uploads_dir / ".reference-cleanup" / valid_token
        valid_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("source.wav", "original.wav", "candidate.wav"):
            (valid_dir / fname).write_bytes(wav_bytes)
        valid_session = {
            "token": valid_token,
            "created": time.time(),
            "consumed": False,
            "plan": plan,
            "plan_digest": plan_dig,
            "audio_channel": "mix",
            "publication_id": pub_id,
            "provenance": provenance,
            "provenance_digest": prov_dig,
            "source_filename": "sample.wav",
            "source_channels": 1,
            "raw_source_sha256": wav_sha,
            "normalized_original_sha256": wav_sha,
            "candidate_sha256": wav_sha,
            "original_measures": measures,
            "candidate_measures": measures,
            "verification": {},
        }
        (valid_dir / "session.json").write_text(json.dumps(valid_session), encoding="utf-8")
        self.clones_manifest.write_text(
            json.dumps([{"id": "v1", "filename": "v1.wav", "cleanup_receipt": {"publication_id": pub_id}}]),
            encoding="utf-8",
        )
        accepted = vd._accept_cleanup_sync(
            valid_token,
            provenance,
            prov_dig,
            (wav_sha, wav_sha, wav_sha, plan_dig, prov_dig, "mix"),
            threading.Event(),
        )
        self.assertTrue(accepted["already_accepted"])
        self.assertEqual("v1", accepted["voice_id"])
        self.assertFalse(valid_dir.exists(), "valid already-accepted cleanup session dir should be removed")

    def test_nonfinite_floats_and_lone_surrogates_in_manifests_never_500(self):
        payloads = (
            ("nan", b'[{"id":"v1","filename":"v1.wav","duration_s":NaN}]'),
            ("nan_in_list", b'[{"id":"v1","filename":"v1.wav","scores":[NaN]}]'),
            ("pos_inf", b'[{"id":"v1","filename":"v1.wav","duration_s":Infinity}]'),
            ("neg_inf", b'[{"id":"v1","filename":"v1.wav","duration_s":-Infinity}]'),
            ("overflow_pos", b'[{"id":"v1","filename":"v1.wav","duration_s":1e400}]'),
            ("overflow_neg", b'[{"id":"v1","filename":"v1.wav","duration_s":-1e400}]'),
            ("surrogate_value", b'[{"id":"v1","filename":"v1.wav","name":"\\ud800"}]'),
            ("surrogate_id", b'[{"id":"\\ud800","filename":"v1.wav"}]'),
            ("surrogate_key", b'[{"\\ud800":"bad","id":"v1","filename":"v1.wav"}]'),
            ("surrogate_nested_list", b'[{"id":"v1","filename":"v1.wav","tags":["\\udfff"]}]'),
        )
        save_payload = {
            "name": "Safe Voice",
            "description": "Warm narrator.",
            "sample_text": "Synthetic sample line.",
            "preview_file": "preview.wav",
        }
        with TestClient(self.app, raise_server_exceptions=False) as client:
            for label, raw in payloads:
                with self.subTest(case=label):
                    self.designs_manifest.write_bytes(raw)
                    self.clones_manifest.write_bytes(raw)

                    for route in ("/api/voice_design/list", "/api/clone_voices/list"):
                        listed = client.get(route)
                        self.assertEqual(200, listed.status_code, f"{label} {route}: {listed.text}")
                        self.assertEqual([], listed.json())
                        self._assert_no_path_leak(listed.text)

                    # One bad row hides only itself on the list routes.
                    healthy = b'[{"id":"ok","filename":"ok.wav"},' + raw[1:]
                    for manifest, route in (
                        (self.designs_manifest, "/api/voice_design/list"),
                        (self.clones_manifest, "/api/clone_voices/list"),
                    ):
                        manifest.write_bytes(healthy)
                        self.assertEqual([{"id": "ok", "filename": "ok.wav"}], client.get(route).json())
                        manifest.write_bytes(raw)

                    saved = client.post("/api/voice_design/save", json=save_payload)
                    self.assertEqual(409, saved.status_code, f"{label} save: {saved.text}")
                    self._assert_no_path_leak(saved.text)
                    self.assertEqual(raw, self.designs_manifest.read_bytes())

                    for route in ("/api/voice_design/v1", "/api/clone_voices/v1"):
                        deleted = client.delete(route)
                        self.assertEqual(409, deleted.status_code, f"{label} delete {route}: {deleted.text}")
                        self._assert_no_path_leak(deleted.text)

    def test_fifo_and_symlink_manifests_are_refused_without_hang_or_escape(self):
        save_payload = {
            "name": "Safe Voice",
            "description": "Warm narrator.",
            "sample_text": "Synthetic sample line.",
            "preview_file": "preview.wav",
        }
        with TestClient(self.app, raise_server_exceptions=False) as client:
            if hasattr(os, "mkfifo"):
                self.designs_manifest.unlink(missing_ok=True)
                os.mkfifo(self.designs_manifest)
                self.assertEqual([], core._get_listable_voice_rows(str(self.designs_manifest)))
                with self.assertRaises(core.ManifestStorageError) as raised:
                    core._load_manifest(str(self.designs_manifest), for_update=True)
                self._assert_no_path_leak(str(raised.exception))
                self.assertEqual([], client.get("/api/voice_design/list").json())
                self.assertEqual(409, client.delete("/api/voice_design/v1").status_code)
                self.assertEqual(409, client.post("/api/voice_design/save", json=save_payload).status_code)
                self.designs_manifest.unlink()

            if can_symlink():
                outside_manifest = self.secret_dir / "outside_manifest.json"
                outside_raw = json.dumps([{"id": "ext", "filename": "ext.wav"}]).encode("utf-8")
                outside_manifest.write_bytes(outside_raw)
                self.designs_manifest.unlink(missing_ok=True)
                self.designs_manifest.symlink_to(outside_manifest)

                listed = client.get("/api/voice_design/list")
                self.assertEqual(200, listed.status_code, listed.text)
                self.assertEqual([], listed.json())
                self.assertNotIn("ext", listed.text)

                del_resp = client.delete("/api/voice_design/ext")
                self.assertEqual(409, del_resp.status_code, del_resp.text)
                self._assert_no_path_leak(del_resp.text)
                self.assertEqual(outside_raw, outside_manifest.read_bytes())

                save_resp = client.post("/api/voice_design/save", json=save_payload)
                self.assertEqual(409, save_resp.status_code, save_resp.text)
                self.assertEqual(outside_raw, outside_manifest.read_bytes())
                self.designs_manifest.unlink()

                # Broken symlink must refuse with 409, not treat as an empty manifest.
                self.designs_manifest.symlink_to(self.secret_dir / "does_not_exist.json")
                self.assertEqual([], client.get("/api/voice_design/list").json())
                self.assertEqual(409, client.delete("/api/voice_design/v1").status_code)
                self.assertEqual(409, client.post("/api/voice_design/save", json=save_payload).status_code)
                self.designs_manifest.unlink()

        # Platform-independent S_ISREG and link refusal checks.
        self.designs_manifest.write_text("[]", encoding="utf-8")
        fake_fifo = os.stat_result((0o010600, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        with patch.object(core.os, "fstat", return_value=fake_fifo):
            with self.assertRaises(core.ManifestStorageError):
                core._load_manifest(str(self.designs_manifest), for_update=True)
            self.assertEqual([], core._get_listable_voice_rows(str(self.designs_manifest)))
        with patch.object(perugius_manifest, "is_link_or_junction", return_value=True):
            with self.assertRaises(core.ManifestStorageError):
                core._load_manifest(str(self.designs_manifest), for_update=True)
            self.assertEqual([], core._get_listable_voice_rows(str(self.designs_manifest)))

    def test_finish_interrupted_voice_deletions_ignores_non_string_and_unhashable_ids(self):
        # Kills P11: non-string and unhashable IDs must neither crash nor match numeric .del-123.
        self.clones_manifest.write_text(
            json.dumps([
                {"id": 123, "filename": "ok.wav"},
                {"id": ["unhashable"], "filename": "ok2.wav"},
                {"id": {"nested": 1}, "filename": "ok3.wav"},
                {"id": "kept", "filename": "kept.wav"},
            ]),
            encoding="utf-8",
        )
        for name in ("ok.wav", "kept.wav"):
            (self.clones_dir / name).unlink(missing_ok=True)
        (self.clones_dir / ".del-ok.wav").write_bytes(b"RIFFok")
        (self.clones_dir / ".del-kept.wav").write_bytes(b"RIFFkept")
        (self.clones_dir / ".del-gone.wav").write_bytes(b"RIFFgone")
        lineage_root = self.uploads_dir / ".reference-cleanup-lineage"
        lineage_root.mkdir(parents=True, exist_ok=True)
        (lineage_root / ".del-123").mkdir()
        (lineage_root / ".del-123" / "source.wav").write_bytes(b"RIFFnum")
        (lineage_root / ".del-kept").mkdir()
        (lineage_root / ".del-kept" / "source.wav").write_bytes(b"RIFFkeptsrc")

        vd.finish_interrupted_voice_deletions()

        self.assertEqual(b"RIFFok", (self.clones_dir / "ok.wav").read_bytes())
        self.assertEqual(b"RIFFkept", (self.clones_dir / "kept.wav").read_bytes())
        self.assertFalse((self.clones_dir / ".del-gone.wav").exists())
        self.assertTrue((lineage_root / "kept" / "source.wav").is_file())
        self.assertFalse((lineage_root / "123").exists())
        self.assertFalse((lineage_root / ".del-123").exists())

    def test_cleanup_accept_rollback_preserves_lineage_when_manifest_corrupts_mid_publish(self):
        # Kills P10: if the manifest becomes unreadable during accept publication after lineage
        # is created, rollback must preserve lineage rather than blindly deleting it.
        import hashlib
        import threading
        import time

        token = "a" * 32
        cleanup_dir = self.uploads_dir / ".reference-cleanup" / token
        cleanup_dir.mkdir(parents=True)
        wav_bytes = fixtures._wav_bytes(fixtures._tone(5.0))
        wav_sha = hashlib.sha256(wav_bytes).hexdigest()
        for fname in ("source.wav", "original.wav", "candidate.wav"):
            (cleanup_dir / fname).write_bytes(wav_bytes)
        plan = vd.validate_cleanup_plan(1.0, False)
        provenance = {
            "ref_text": "Synthetic sentence.",
            "source_title": "",
            "source_url": "",
            "rights_basis": "",
            "rights_confirmed": True,
        }
        plan_dig = vd.plan_digest(plan)
        prov_dig = vd.provenance_digest(provenance)
        measures = {
            "duration_s": 5.0,
            "sample_rate": 24000,
            "peak": 0.5,
            "silence_ratio": 0.05,
            "clipping_ratio": 0.0,
            "sha256": wav_sha,
        }
        session = {
            "token": token,
            "created": time.time(),
            "consumed": False,
            "plan": plan,
            "plan_digest": plan_dig,
            "audio_channel": "mix",
            "publication_id": "b" * 32,
            "provenance": provenance,
            "provenance_digest": prov_dig,
            "source_filename": "sample.wav",
            "source_channels": 1,
            "raw_source_sha256": wav_sha,
            "normalized_original_sha256": wav_sha,
            "candidate_sha256": wav_sha,
            "original_measures": measures,
            "candidate_measures": measures,
            "verification": {},
        }
        (cleanup_dir / "session.json").write_text(json.dumps(session), encoding="utf-8")
        self.clones_manifest.write_text("[]", encoding="utf-8")

        real_loader = vd._load_voice_manifest_for_update

        def corrupt_on_publish(path):
            self.clones_manifest.write_bytes(b"[123]")
            return real_loader(path)

        with patch.object(vd, "_load_voice_manifest_for_update", side_effect=corrupt_on_publish), \
                patch.object(vd, "check_disk_space", return_value=(True, 10.0)), \
                patch.object(vd, "measure_reference_audio", return_value=measures), \
                patch.object(vd, "verify_affine_candidate", return_value=(True, [], {})), \
                patch.object(vd, "check_reference_audio", return_value=[]), \
                patch.object(vd, "get_unique_id", return_value="cleaned_voice_p10"):
            with self.assertRaises(vd.HTTPException) as raised:
                vd._accept_cleanup_sync(
                    token,
                    provenance,
                    prov_dig,
                    (wav_sha, wav_sha, wav_sha, plan_dig, prov_dig, "mix"),
                    threading.Event(),
                )
        self.assertEqual(409, raised.exception.status_code)
        self._assert_no_path_leak(str(raised.exception.detail))
        lineage_root = self.uploads_dir / ".reference-cleanup-lineage" / "cleaned_voice_p10"
        self.assertTrue(lineage_root.is_dir(), "rollback must keep lineage when manifest is unreadable")


if __name__ == "__main__":
    unittest.main()
