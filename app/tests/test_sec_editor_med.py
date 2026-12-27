"""Regression tests for SEC-EDITOR-MED (#3591, #3585, #3586, #3411, #3506)."""
import errno
import io
import json
import os
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
import qwen_runtime
from project import ProjectManager
from routers import editor, scripts_library, system
from tests.test_chunk_lock_journal_safety import editor_http_fixture
from tests.test_readalong_r2 import _FixtureMixin
from tests.refactor_patch_helpers import get_editor_family, patch_family


class _FailingReadStream(io.BytesIO):
    def __init__(self, error):
        super().__init__(b"")
        self._error = error

    def read(self, size=-1):
        raise self._error


class SecEditorMedTests(_FixtureMixin, unittest.TestCase):
    def _editor_app(self):
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(editor.router)
        return app

    def _assert_no_path_leak(self, response, *forbidden_tokens):
        for token in (*forbidden_tokens, "/synthetic/", "[Errno"):
            self.assertNotIn(token, response.text)

    # ------------------------------------------------------------------
    # #3591: POST /api/take_snapshots/action (and sibling take routes)
    # ------------------------------------------------------------------

    def test_3591_take_snapshot_action_after_script_load_with_absent_chunks_does_not_leak_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts_dir = root / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            saved_script = scripts_dir / "synthetic_book.json"
            saved_script.write_text(
                json.dumps([{"speaker": "NARRATOR", "text": "Synthetic opening line."}]),
                encoding="utf-8",
            )
            manager = ProjectManager(tmp)
            app = FastAPI()
            app.add_exception_handler(core.AppError, core.handle_app_error)
            app.include_router(scripts_library.router)
            app.include_router(editor.router)

            with patch.object(core, "DATA_DIR", tmp), \
                    patch.object(scripts_library, "DATA_DIR", tmp), \
                    patch.object(scripts_library, "SCRIPTS_DIR", str(scripts_dir)), \
                    patch.object(scripts_library, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                    patch.object(scripts_library, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                    patch.object(scripts_library, "AUDIOBOOK_PATH", str(root / "cloned_audiobook.mp3")), \
                    patch.object(scripts_library, "M4B_PATH", str(root / "cloned_audiobook.m4b")), \
                    patch.object(scripts_library, "CHUNKS_PATH", str(root / "chunks.json")), \
                    patch.object(core, "project_manager", manager), \
                    patch_family(get_editor_family(), "DATA_DIR", tmp), \
                    patch_family(get_editor_family(), "SCRIPT_PATH", str(root / "annotated_script.json")), \
                    patch_family(get_editor_family(), "project_manager", manager), \
                    TestClient(app, raise_server_exceptions=False) as client:
                loaded = client.post("/api/scripts/load", json={"name": "synthetic_book"})
                self.assertEqual(200, loaded.status_code, loaded.text)
                self.assertFalse((root / "chunks.json").exists())

                token = books.get_book_operation_token(tmp)
                resp = client.post(
                    "/api/take_snapshots/action",
                    json={
                        "expected_book_token": token,
                        "source_book_token": token,
                        "expected_uid": "line-1",
                        "version": "a" * 32,
                        "sha256": "b" * 64,
                        "action": "delete",
                    },
                )
                self.assertEqual(409, resp.status_code, resp.text)
                self._assert_no_path_leak(resp, str(root), "chunks.json")

                save_resp = client.post(
                    "/api/chunks/0/take_snapshots",
                    json={
                        "expected_book_token": token,
                        "expected_uid": "line-1",
                        "expected_audio_revision": "rev-1",
                    },
                )
                self.assertEqual(409, save_resp.status_code, save_resp.text)
                self.assertIn("no longer exists", save_resp.json()["detail"])
                self._assert_no_path_leak(save_resp, str(root), "chunks.json")

    def test_3591_script_load_ignores_real_task_lock_on_checkout_data_dir(self):
        from task_ownership import acquire_task_lease
        with tempfile.TemporaryDirectory() as shared_tmp:
            with patch.object(core, "DATA_DIR", shared_tmp), \
                    patch_family(get_editor_family(), "DATA_DIR", shared_tmp), \
                    patch.object(scripts_library, "DATA_DIR", shared_tmp):
                with acquire_task_lease(core.DATA_DIR, "audio", ["audio"]):
                    self.test_3591_take_snapshot_action_after_script_load_with_absent_chunks_does_not_leak_path()

    def test_3591_take_snapshot_action_succeeds_when_chunks_absent_and_snapshot_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ProjectManager(tmp)
            wav_path = root / "voicelines" / "line.wav"
            with wave.open(str(wav_path), "wb") as audio:
                audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x01\x10" * 1200)
            manager.save_chunks([
                dict(
                    id=0, uid="line-1", speaker="NARRATOR", text="Synthetic words.",
                    instruct="", take=1, status="done", audio_path="voicelines/line.wav",
                    audio_revision="rev-1",
                )
            ])
            app = self._editor_app()
            with patch.object(core, "DATA_DIR", tmp), \
                    patch_family(get_editor_family(), "DATA_DIR", tmp), \
                    patch_family(get_editor_family(), "SCRIPT_PATH", str(root / "annotated_script.json")), \
                    patch_family(get_editor_family(), "project_manager", manager), \
                    TestClient(app, raise_server_exceptions=False) as client:
                token = books.get_book_operation_token(tmp)
                captured = client.post(
                    "/api/chunks/0/take_snapshots",
                    json={
                        "expected_book_token": token,
                        "expected_uid": "line-1",
                        "expected_audio_revision": "rev-1",
                    },
                )
                self.assertEqual(200, captured.status_code, captured.text)
                row = captured.json()
                # Remove chunks.json to simulate a freshly loaded book with no chunks.json yet.
                (root / "chunks.json").unlink()
                resp = client.post(
                    "/api/take_snapshots/action",
                    json={
                        "expected_book_token": token,
                        "source_book_token": row["book_token"],
                        "expected_uid": row["uid"],
                        "version": row["version"],
                        "sha256": row["sha256"],
                        "action": "protect",
                    },
                )
                self.assertEqual(200, resp.status_code, resp.text)

    def test_3591_take_snapshot_routes_oserror_returns_keyed_book_fault_without_leaking_path(self):
        leaked_path = "/synthetic/secret/chunks.json"
        err_msg = "Permission denied"
        perm_error = PermissionError(errno.EACCES, err_msg, leaked_path)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ProjectManager(tmp)
            token = books.get_book_operation_token(tmp)
            app = self._editor_app()

            with patch.object(core, "DATA_DIR", tmp), \
                    patch_family(get_editor_family(), "DATA_DIR", tmp), \
                    patch_family(get_editor_family(), "SCRIPT_PATH", str(root / "annotated_script.json")), \
                    patch_family(get_editor_family(), "project_manager", manager), \
                    TestClient(app, raise_server_exceptions=False) as client:
                # 1. POST /api/take_snapshots/action
                with patch.object(manager, "_get_saved_chunks_locked", side_effect=perm_error), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    resp = client.post(
                        "/api/take_snapshots/action",
                        json={
                            "expected_book_token": token,
                            "source_book_token": token,
                            "expected_uid": "line-1",
                            "version": "a" * 32,
                            "sha256": "b" * 64,
                            "action": "delete",
                        },
                    )
                self.assertEqual(409, resp.status_code, resp.text)
                self.assertEqual("safety.generation.book_recovery_detail", resp.json().get("message_key"))
                self._assert_no_path_leak(resp, leaked_path, err_msg)
                self.assertIn(leaked_path, "\n".join(captured.output))

                # 2. POST /api/chunks/0/take_snapshots
                with patch.object(manager, "_get_saved_chunks_locked", side_effect=perm_error), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    resp = client.post(
                        "/api/chunks/0/take_snapshots",
                        json={
                            "expected_book_token": token,
                            "expected_uid": "line-1",
                            "expected_audio_revision": "rev-1",
                        },
                    )
                self.assertEqual(409, resp.status_code, resp.text)
                self.assertEqual("safety.generation.book_recovery_detail", resp.json().get("message_key"))
                self._assert_no_path_leak(resp, leaked_path, err_msg)
                self.assertIn(leaked_path, "\n".join(captured.output))

                # 3. POST /api/chunks/0/take_restore
                with patch("take_restoration.capture_restore_target", side_effect=perm_error), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    resp = client.post(
                        "/api/chunks/0/take_restore",
                        json={
                            "expected_book_token": token,
                            "source_book_token": token,
                            "expected_uid": "line-1",
                            "expected_audio_revision": "rev-1",
                            "version": "a" * 32,
                            "sha256": "b" * 64,
                            "expected_audio_path": "voicelines/line.wav",
                            "expected_take": 1,
                        },
                    )
                self.assertEqual(409, resp.status_code, resp.text)
                self.assertEqual("safety.generation.book_recovery_detail", resp.json().get("message_key"))
                self._assert_no_path_leak(resp, leaked_path, err_msg)
                self.assertIn(leaked_path, "\n".join(captured.output))

                # 4. POST /api/take_history_policy
                with patch("editor_take_history.change_editor_take_policy", side_effect=perm_error), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    resp = client.post(
                        "/api/take_history_policy",
                        json={
                            "expected_book_token": token,
                            "expected_revision": "c" * 64,
                            "enabled": True,
                        },
                    )
                self.assertEqual(409, resp.status_code, resp.text)
                self.assertEqual("safety.generation.book_recovery_detail", resp.json().get("message_key"))
                self._assert_no_path_leak(resp, leaked_path, err_msg)
                self.assertIn(leaked_path, "\n".join(captured.output))

    # ------------------------------------------------------------------
    # #3585: POST /api/readaloud_epub Phase B OSError / Timeout / ValueError
    # ------------------------------------------------------------------

    def _qwen_ready_capability(self, *, with_runtime=False):
        cap = {
            "available": True,
            "python": "/synthetic/qwen-env/bin/python",
            "model_dir": "/synthetic/qwen-model",
            "devices": [{"device": "cpu", "dtype": "float32"}],
            "device": "cpu",
            "dtype": "float32",
            "languages": ["English"],
            "qwen_asr_version": "0.1.0",
            "torch_version": "2.4.0",
            "cpu_fallback": True,
            "provider_digest": None,
            "runtime_identity": {"python": "/synthetic/qwen-env/bin/python", "runtime_digest": "d" * 64}
            if with_runtime else None,
            "model_digest": "e" * 64,
            "reason": "Ready",
        }
        return cap

    def test_3585_readaloud_epub_phase_b_runtime_identity_errors_return_localized_400(self):
        leaked_path = "/synthetic/qwen-env/bin/python"
        err_msg = "Permission denied"
        wrapped_perm = ValueError("Qwen runtime probe failed.")
        wrapped_perm.__cause__ = PermissionError(errno.EACCES, err_msg, leaked_path)
        runtime_unavail = (
            "EPUB read-aloud timing runtime is unavailable; no build started. "
            "Check the server log and verify the timing settings before retrying."
        )
        runtime_invalid = (
            "EPUB read-aloud timing runtime is invalid; no build started. "
            "Check the server log and verify the timing settings before retrying."
        )
        cases = [
            (
                "direct_oserror",
                PermissionError(errno.EACCES, err_msg, leaked_path),
                "error.epub.timing_runtime_start_unavailable",
                runtime_unavail,
                "EPUB read-aloud timing runtime is unavailable",
                (leaked_path, err_msg),
            ),
            (
                "direct_timeout",
                subprocess.TimeoutExpired([leaked_path, "-c", "pass"], 5),
                "error.epub.timing_runtime_start_unavailable",
                runtime_unavail,
                "EPUB read-aloud timing runtime is unavailable",
                (leaked_path,),
            ),
            (
                "valueerror_from_oserror",
                wrapped_perm,
                "error.epub.timing_runtime_start_unavailable",
                runtime_unavail,
                "EPUB read-aloud timing runtime is unavailable",
                (leaked_path, err_msg),
            ),
            (
                "plain_valueerror",
                ValueError("Runtime identity metadata is malformed."),
                "error.epub.timing_runtime_start_invalid",
                runtime_invalid,
                "EPUB read-aloud timing runtime check failed",
                ("Runtime identity metadata is malformed.",),
            ),
        ]
        with editor_http_fixture() as (root, _, _, _):
            app = self._editor_app()
            cap = self._qwen_ready_capability(with_runtime=False)
            report = {"ok": True, "snapshot": "snap-1"}
            pref = {"timing_mode": "qwen", "timing_device": "cpu", "timing_language": None}
            with patch_family(get_editor_family(), "_ensure_editor_integrity_locked", return_value=(report, [])), \
                    patch_family(get_editor_family(), "is_source_integrity_admitted", return_value=True), \
                    patch_family(get_editor_family(), "_get_readalong_book_token", return_value="a" * 64), \
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference", return_value=pref), \
                    patch.object(core, "is_task_running", return_value=False), \
                    patch.object(qwen_runtime, "get_qwen_capability", return_value=cap), \
                    TestClient(app, raise_server_exceptions=False) as client:
                for label, exc, expected_key, expected_detail, expected_log, forbidden in cases:
                    with self.subTest(case=label):
                        with patch.object(qwen_runtime, "get_qwen_runtime_identity", side_effect=exc), \
                                self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                            resp = client.post(
                                "/api/readaloud_epub",
                                json={"timing_mode": "qwen", "timing_device": "cpu"},
                            )
                        self.assertEqual(400, resp.status_code, resp.text)
                        body = resp.json()
                        self.assertEqual(expected_key, body.get("message_key"), body)
                        self.assertEqual(expected_detail, body.get("detail"), body)
                        self._assert_no_path_leak(resp, str(root), *forbidden)
                        self.assertTrue(
                            any(r.getMessage() == expected_log and r.exc_info for r in captured.records),
                            captured.output,
                        )

    def test_3585_readaloud_epub_phase_b_provider_digest_errors_return_localized_400(self):
        leaked_path = "/synthetic/qwen-model/model.safetensors"
        err_msg = "Permission denied"
        wrapped_perm = ValueError("Qwen provider hash failed.")
        wrapped_perm.__cause__ = PermissionError(errno.EACCES, err_msg, leaked_path)
        provider_unavail = (
            "EPUB read-aloud timing provider could not be verified; no build started. "
            "Check the server log and verify the timing settings before retrying."
        )
        provider_invalid = (
            "EPUB read-aloud timing provider is invalid; no build started. "
            "Check the server log and verify the timing settings before retrying."
        )
        cases = [
            (
                "direct_oserror",
                PermissionError(errno.EACCES, err_msg, leaked_path),
                "error.epub.timing_provider_start_unavailable",
                provider_unavail,
                "EPUB read-aloud timing provider check failed",
                (leaked_path, err_msg),
            ),
            (
                "direct_timeout",
                subprocess.TimeoutExpired([leaked_path], 5),
                "error.epub.timing_provider_start_unavailable",
                provider_unavail,
                "EPUB read-aloud timing provider check failed",
                (leaked_path,),
            ),
            (
                "valueerror_from_oserror",
                wrapped_perm,
                "error.epub.timing_provider_start_unavailable",
                provider_unavail,
                "EPUB read-aloud timing provider check failed",
                (leaked_path, err_msg),
            ),
            (
                "plain_valueerror",
                ValueError("qwen-asr version metadata is unknown."),
                "error.epub.timing_provider_start_invalid",
                provider_invalid,
                "EPUB read-aloud timing provider check rejected",
                ("qwen-asr version metadata is unknown.",),
            ),
        ]
        with editor_http_fixture() as (root, _, _, _):
            app = self._editor_app()
            cap = self._qwen_ready_capability(with_runtime=True)
            report = {"ok": True, "snapshot": "snap-1"}
            pref = {"timing_mode": "qwen", "timing_device": "cpu", "timing_language": None}
            with patch_family(get_editor_family(), "_ensure_editor_integrity_locked", return_value=(report, [])), \
                    patch_family(get_editor_family(), "is_source_integrity_admitted", return_value=True), \
                    patch_family(get_editor_family(), "_get_readalong_book_token", return_value="a" * 64), \
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference", return_value=pref), \
                    patch.object(core, "is_task_running", return_value=False), \
                    patch.object(qwen_runtime, "get_qwen_capability", return_value=cap), \
                    TestClient(app, raise_server_exceptions=False) as client:
                for label, exc, expected_key, expected_detail, expected_log, forbidden in cases:
                    with self.subTest(case=label):
                        with patch.object(qwen_runtime, "get_qwen_provider_digest", side_effect=exc), \
                                self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                            resp = client.post(
                                "/api/readaloud_epub",
                                json={"timing_mode": "qwen", "timing_device": "cpu"},
                            )
                        self.assertEqual(400, resp.status_code, resp.text)
                        body = resp.json()
                        self.assertEqual(expected_key, body.get("message_key"), body)
                        self.assertEqual(expected_detail, body.get("detail"), body)
                        self._assert_no_path_leak(resp, str(root), *forbidden)
                        self.assertTrue(
                            any(r.getMessage() == expected_log and r.exc_info for r in captured.records),
                            captured.output,
                        )

    def test_3585_new_i18n_keys_present_in_all_four_catalogs(self):
        i18n_dir = Path(__file__).resolve().parent.parent / "static" / "i18n"
        keys = (
            "error.epub.timing_runtime_start_unavailable",
            "error.epub.timing_runtime_start_invalid",
            "error.epub.timing_provider_start_unavailable",
            "error.epub.timing_provider_start_invalid",
        )
        for locale in ("en", "es-419", "ja", "zh-CN"):
            catalog = json.loads((i18n_dir / f"ui.{locale}.json").read_text(encoding="utf-8"))
            for key in keys:
                self.assertIn(key, catalog, f"Missing {key} in ui.{locale}.json")
                self.assertTrue(catalog[key].strip(), f"Empty {key} in ui.{locale}.json")

    # ------------------------------------------------------------------
    # #3586: get_model_issues shard-index period & OSError-caused ValueError logging
    # ------------------------------------------------------------------

    def _make_sharded_model_dir(self, root):
        model_dir = root / "models" / "Qwen3-ForcedAligner-0.6B"
        model_dir.mkdir(parents=True, exist_ok=True)
        for name in qwen_runtime._REQUIRED_MODEL_FILES:
            if name == "config.json":
                (model_dir / name).write_text(
                    json.dumps({
                        "model_type": qwen_runtime.EXPECTED_MODEL_TYPE,
                        "thinker_config": {"model_type": "qwen3_forced_aligner"},
                        "support_languages": ["English"],
                    }),
                    encoding="utf-8",
                )
            else:
                (model_dir / name).write_text("{}", encoding="utf-8")
        (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
        index_path = model_dir / "model.safetensors.index.json"
        index_path.write_text(
            json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}),
            encoding="utf-8",
        )
        return model_dir, index_path

    def test_3586_get_model_issues_shard_index_no_double_period_and_logs_oserror_valueerror(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, index_path = self._make_sharded_model_dir(root)
            fake_python = root / "qwen-env" / "bin" / "python"
            fake_python.parent.mkdir(parents=True, exist_ok=True)
            fake_python.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_python.chmod(0o755)

            # 1. stream.read() raises PermissionError -> single period in capability["reason"]
            read_err = PermissionError(errno.EACCES, "Permission denied", "/synthetic/shard/index.json")
            orig_open = qwen_runtime._open_regular_file

            def open_fail_read(path, *, max_bytes=None, what="file"):
                if Path(path).name == "model.safetensors.index.json":
                    return _FailingReadStream(read_err), 16
                return orig_open(path, max_bytes=max_bytes, what=what)

            with patch.object(qwen_runtime, "_open_regular_file", side_effect=open_fail_read), \
                    patch.object(qwen_runtime, "get_qwen_python_candidates", return_value=[str(fake_python)]), \
                    patch.object(qwen_runtime, "get_qwen_model_candidates", return_value=[str(model_dir)]), \
                    self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                cap = qwen_runtime.get_qwen_capability(str(root))
            self.assertFalse(cap["available"])
            self.assertIn("model shard index is unreadable. Download", cap["reason"])
            self.assertNotIn("unreadable..", cap["reason"])
            self.assertNotIn("/synthetic/", cap["reason"])
            self.assertNotIn("[Errno", cap["reason"])
            self.assertTrue(
                any(r.getMessage() == "Qwen model shard index check failed" and r.exc_info
                    for r in captured.records),
                captured.output,
            )

            # 2. chmod 000 on model.safetensors.index.json (POSIX non-root) -> ValueError from PermissionError logged
            if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0:
                index_path.chmod(0o000)
                try:
                    with self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                        issues, _langs = qwen_runtime.get_model_issues(str(model_dir))
                    self.assertTrue(issues)
                    self.assertNotIn(str(index_path), " ".join(issues))
                    self.assertTrue(
                        any(r.getMessage() == "Qwen model shard index check failed" and r.exc_info
                            for r in captured.records),
                        captured.output,
                    )
                finally:
                    index_path.chmod(0o644)

            # 3. Wrapped ValueError from PermissionError (portable across platforms)
            wrapped = ValueError("Qwen model metadata is unavailable; refusing to identify it.")
            wrapped.__cause__ = read_err

            def open_fail_wrapped(path, *, max_bytes=None, what="file"):
                if Path(path).name == "model.safetensors.index.json":
                    raise wrapped
                return orig_open(path, max_bytes=max_bytes, what=what)

            with patch.object(qwen_runtime, "_open_regular_file", side_effect=open_fail_wrapped), \
                    self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                issues, _langs = qwen_runtime.get_model_issues(str(model_dir))
            self.assertIn("Qwen model metadata is unavailable; refusing to identify it.", issues)
            self.assertNotIn("/synthetic/", " ".join(issues))
            self.assertTrue(
                any(r.getMessage() == "Qwen model shard index check failed" and r.exc_info
                    for r in captured.records),
                captured.output,
            )

            # 4. config.json unreadable via ValueError from PermissionError -> logged on AlexandriaUI
            def open_fail_config(path, *, max_bytes=None, what="file"):
                if Path(path).name == "config.json":
                    raise wrapped
                return orig_open(path, max_bytes=max_bytes, what=what)

            with patch.object(qwen_runtime, "_open_regular_file", side_effect=open_fail_config), \
                    self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                issues, _langs = qwen_runtime.get_model_issues(str(model_dir))
            self.assertIn("model config.json is unreadable.", issues)
            self.assertNotIn("/synthetic/", " ".join(issues))
            self.assertTrue(
                any(r.getMessage() == "Qwen model config.json check failed" and r.exc_info
                    for r in captured.records),
                captured.output,
            )

            # 5. Plain ValueError (malformed JSON, no OSError cause) does NOT log IO warning
            index_path.write_text("{not valid json", encoding="utf-8")
            with self.assertNoLogs("AlexandriaUI", level="WARNING"):
                issues, _langs = qwen_runtime.get_model_issues(str(model_dir))
            self.assertTrue(issues)

    # ------------------------------------------------------------------
    # #3411: GET /api/runs validates limit >= 1 -> HTTP 422
    # ------------------------------------------------------------------

    def test_3411_api_runs_rejects_non_positive_limit_with_422(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = FastAPI()
            app.include_router(system.router)
            with patch.object(system, "RUN_HISTORY_DIR", tmp), \
                    TestClient(app, raise_server_exceptions=False) as client:
                with self.assertNoLogs("AlexandriaUI", level="ERROR"):
                    for bad_limit in (0, -1, -5):
                        resp = client.get("/api/runs", params={"limit": bad_limit})
                        self.assertEqual(422, resp.status_code, resp.text)
                for good_limit in (1, 5):
                    resp = client.get("/api/runs", params={"limit": good_limit})
                    self.assertEqual(200, resp.status_code, resp.text)
                    self.assertEqual({"runs": []}, resp.json())
                real_list_runs = system.list_runs
                seen_limits = []

                def spy_list_runs(history_dir, limit=100):
                    seen_limits.append(limit)
                    return real_list_runs(history_dir, limit=limit)

                with patch.object(system, "list_runs", side_effect=spy_list_runs):
                    default_resp = client.get("/api/runs")
                self.assertEqual(200, default_resp.status_code, default_resp.text)
                self.assertEqual({"runs": []}, default_resp.json())
                self.assertEqual([100], seen_limits)

    # ------------------------------------------------------------------
    # #3506: zh-CN setup messages match saved server button label
    # ------------------------------------------------------------------

    def test_3506_zh_cn_setup_messages_match_check_saved_server_button_label(self):
        zh_path = Path(__file__).resolve().parent.parent / "static" / "i18n" / "ui.zh-CN.json"
        catalog = json.loads(zh_path.read_text(encoding="utf-8"))
        button = catalog["setup.tts.tts-external-capabilities-check.button"]
        self.assertEqual("检查已保存的服务器", button)
        for key in (
            "setup.tts.cap.check-cleared",
            "setup.tts.cap.enter-number",
            "setup.tts.cap.no-current-check",
        ):
            self.assertIn(f"“{button}”", catalog[key], key)
            self.assertNotIn("“检查已保存服务器”", catalog[key], key)


if __name__ == "__main__":
    unittest.main()
