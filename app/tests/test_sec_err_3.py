"""Regression tests for #3553, #3554, and #3556 (path-free 409 responses on read-aloud/sidecar OSError)."""
import errno
import hashlib
import json
import os
import subprocess
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
from routers import editor
from tests.refactor_patch_helpers import patch_family
from tests.test_chunk_lock_journal_safety import editor_http_fixture
from tests.test_readalong_r2 import _FixtureMixin
from tests.refactor_patch_helpers import get_editor_family, patch_family


class SecErr3Tests(_FixtureMixin, unittest.TestCase):
    def _app(self):
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(editor.router)
        return app

    def _epub_fixture(self, root):
        import project_scope_exports as exports
        import readalong_export
        epub = Path(readalong_export.get_epub_output_path(root))
        receipt_path = Path(readalong_export.get_epub_receipt_output_path(root))
        mp3 = root / "cloned_audiobook.mp3"
        src = root / "book.txt"
        epub_bytes = b"synthetic epub"
        mp3_bytes = b"synthetic mp3"
        epub.write_bytes(epub_bytes)
        receipt_path.write_bytes(b"{}")
        mp3.write_bytes(mp3_bytes)
        src.write_text("synthetic book", encoding="utf-8")
        (root / "state.json").write_text(
            json.dumps({"active_book_id": "book-1", "input_file_path": str(src)}),
            encoding="utf-8",
        )
        for path in (epub, receipt_path, mp3):
            exports.record_export_publication(root, path)
        receipt = {
            "epub_sha256": hashlib.sha256(epub_bytes).hexdigest(),
            "audio_sha256": hashlib.sha256(mp3_bytes).hexdigest(),
            "retained_epub_sha256": "a" * 64,
            "timing_mode": "chunk",
            "timing_device": "cpu",
            "timing_dtype": "float32",
            "timing_language": "English",
            "timing_provider": "b" * 64,
        }
        return epub, receipt_path, mp3, src, receipt, len(mp3_bytes)

    def _sidecar_fixture(self, root):
        import project_scope_exports as exports
        import readalong_export
        sidecar_path = Path(readalong_export.get_sidecar_output_path(root))
        mp3 = root / "cloned_audiobook.mp3"
        mp3_bytes = b"synthetic mp3"
        sidecar_path.write_bytes(b"{}")
        mp3.write_bytes(mp3_bytes)
        for path in (sidecar_path, mp3):
            exports.record_export_publication(root, path)
        audio_sha = hashlib.sha256(mp3_bytes).hexdigest()
        doc = {"binding": {"audio_sha256": audio_sha}, "source": {"book_token": "tok"}}
        return sidecar_path, mp3, doc, audio_sha, len(mp3_bytes)

    def _assert_keyed_409_no_leak(self, response, captured, *, key, detail, expected_log,
                                  leaked_path, err_msg, root=None, extra_forbidden=()):
        self.assertEqual(409, response.status_code, response.text)
        body = response.json()
        self.assertEqual(key, body.get("message_key"), body)
        self.assertEqual(detail, body.get("detail"), body)
        for forbidden in (leaked_path, "/synthetic/", "[Errno", err_msg, *extra_forbidden):
            self.assertNotIn(forbidden, response.text)
        if root is not None:
            self.assertNotIn(str(root), response.text)
        joined = "\n".join(captured.output)
        self.assertTrue(
            any(record.getMessage() == expected_log and record.exc_info for record in captured.records),
            joined,
        )
        self.assertIn(err_msg, joined)
        self.assertIn(leaked_path, joined)

    def test_3553_retained_source_oserror_logs_without_leaking_and_preserves_valueerror(self):
        import epub_readaloud
        import publication_source
        import readalong_export
        import readalong_sidecar

        with editor_http_fixture() as (root, _, _, _):
            _epub, _receipt_path, mp3, _src, receipt, mp3_len = self._epub_fixture(root)
            leaked_path = "/synthetic/retained/source.epub"
            err_msg = "Permission denied"
            app = self._app()
            pref = {"timing_mode": "chunk", "timing_device": "cpu", "timing_language": None}
            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch_family(get_editor_family(), "_require_readalong_identity_current"), \
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference", return_value=pref), \
                    patch.object(publication_source, "get_publication_source_capture", return_value="pub-1"), \
                    patch.object(readalong_export, "get_validated_epub_receipt", return_value=receipt), \
                    patch.object(epub_readaloud, "validate_epub_readaloud"), \
                    patch.object(readalong_sidecar, "get_audio_file_sha256",
                                 return_value=(receipt["audio_sha256"], mp3_len)), \
                    TestClient(app, raise_server_exceptions=False) as client:
                with patch.object(readalong_export, "get_verified_retained_epub",
                                  side_effect=PermissionError(errno.EACCES, err_msg, leaked_path)), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    response = client.get("/api/readaloud_epub")
                self._assert_keyed_409_no_leak(
                    response, captured,
                    key="error.epub.retained_source_unavailable",
                    detail="EPUB read-aloud retained source is unavailable. Check the server log and rebuild the EPUB read-aloud.",
                    expected_log="EPUB read-aloud retained source is unavailable",
                    leaked_path=leaked_path,
                    err_msg=err_msg,
                    root=root,
                )

                with patch.object(readalong_export, "get_verified_retained_epub",
                                  side_effect=ValueError("No matching retained copy found.")):
                    response = client.get("/api/readaloud_epub")
                self.assertEqual(409, response.status_code, response.text)
                body = response.json()
                self.assertNotIn("message_key", body)
                self.assertEqual(
                    "EPUB read-aloud retained source is unavailable: No matching retained copy found.",
                    body["detail"],
                )

    def test_3554_serve_bound_audio_oserror_logs_without_leaking_for_epub_and_sidecar(self):
        import epub_readaloud
        import geese_export_publish
        import project_scope_exports as exports
        import publication_source
        import readalong_export
        import readalong_sidecar

        with editor_http_fixture() as (root, _, _, _):
            _epub, _receipt_path, mp3, _src, receipt, mp3_len = self._epub_fixture(root)
            _sidecar_path, _mp3, doc, audio_sha, _size = self._sidecar_fixture(root)
            leaked_path = "/synthetic/data/state.json"
            err_msg = "Permission denied"
            real_require = exports.require_scope_export_current
            pref = {"timing_mode": "chunk", "timing_device": "cpu", "timing_language": None}
            app = self._app()

            def fail_on_mp3(data_dir, path, *args, **kwargs):
                if Path(path) == mp3:
                    raise PermissionError(errno.EACCES, err_msg, leaked_path)
                return real_require(data_dir, path, *args, **kwargs)

            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch_family(get_editor_family(), "_require_readalong_identity_current"), \
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference", return_value=pref), \
                    patch.object(publication_source, "get_publication_source_capture", return_value="pub-1"), \
                    patch.object(readalong_export, "get_validated_epub_receipt", return_value=receipt), \
                    patch.object(readalong_export, "get_verified_retained_epub", return_value=(str(mp3), None)), \
                    patch.object(epub_readaloud, "validate_epub_readaloud"), \
                    patch.object(readalong_sidecar, "get_validated_sidecar", return_value=doc), \
                    patch.object(readalong_sidecar, "get_audio_file_sha256",
                                 return_value=(audio_sha, mp3_len)), \
                    patch_family((geese_export_publish, exports),
                                 "require_scope_export_current", side_effect=fail_on_mp3), \
                    TestClient(app, raise_server_exceptions=False) as client:
                with self.subTest(route="/api/readaloud_epub/audio"), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    response = client.get("/api/readaloud_epub/audio")
                self._assert_keyed_409_no_leak(
                    response, captured,
                    key="error.epub.invalid",
                    detail="EPUB read-aloud is invalid. Check the server log and rebuild the EPUB read-aloud.",
                    expected_log="EPUB read-aloud is invalid",
                    leaked_path=leaked_path,
                    err_msg=err_msg,
                    root=root,
                )

                with self.subTest(route="/api/readalong/sidecar/audio"), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    response = client.get("/api/readalong/sidecar/audio")
                self._assert_keyed_409_no_leak(
                    response, captured,
                    key="error.readalong.sidecar_invalid",
                    detail="Read-along sidecar is invalid. Check the server log and rebuild the read-along sidecar.",
                    expected_log="Read-along sidecar is invalid",
                    leaked_path=leaked_path,
                    err_msg=err_msg,
                    root=root,
                )

                # Non-interned equal label and lexicographically greater label pin exact == dispatch.
                dynamic_sidecar_label = "".join(["Read-along", " ", "sidecar"])
                with self.subTest(label="dynamic_sidecar"), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured, \
                        self.assertRaises(core.AppError) as caught:
                    editor._serve_bound_audio(audio_sha, "audiobook.mp3", dynamic_sidecar_label)
                self.assertEqual(409, caught.exception.status_code)
                self.assertEqual("error.readalong.sidecar_invalid", caught.exception.message_key)
                self.assertTrue(
                    any(record.getMessage() == "Read-along sidecar is invalid" and record.exc_info
                        for record in captured.records)
                )

                with self.subTest(label="greater_than_sidecar"), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured, \
                        self.assertRaises(core.AppError) as caught:
                    editor._serve_bound_audio(audio_sha, "audiobook.mp3", "Read-along sidecar extra")
                self.assertEqual(409, caught.exception.status_code)
                self.assertEqual("error.epub.invalid", caught.exception.message_key)
                self.assertTrue(
                    any(record.getMessage() == "EPUB read-aloud is invalid" and record.exc_info
                        for record in captured.records)
                )

    def test_3554_sidecar_validation_oserror_logs_without_leaking_and_preserves_valueerror(self):
        import readalong_sidecar

        with editor_http_fixture() as (root, _, _, _):
            _sidecar_path, mp3, doc, audio_sha, mp3_len = self._sidecar_fixture(root)
            err_msg = "Permission denied"
            app = self._app()
            oserror_cases = (
                ("validate_sidecar", "get_validated_sidecar", "/synthetic/data/readalong.sidecar.json"),
                ("audio_hash", "get_audio_file_sha256", "/synthetic/data/cloned_audiobook.mp3"),
            )
            valueerror_cases = (
                ("validate_sidecar", "get_validated_sidecar", "Sidecar is malformed."),
                ("audio_hash", "get_audio_file_sha256", "Exported audio is empty."),
            )
            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch_family(get_editor_family(), "_require_readalong_identity_current"), \
                    TestClient(app, raise_server_exceptions=False) as client:
                for label, attr, leaked_path in oserror_cases:
                    with patch.object(readalong_sidecar, "get_validated_sidecar", return_value=doc), \
                            patch.object(readalong_sidecar, "get_audio_file_sha256",
                                         return_value=(audio_sha, mp3_len)), \
                            patch.object(readalong_sidecar, attr,
                                         side_effect=PermissionError(errno.EACCES, err_msg, leaked_path)):
                        for route in ("/api/readalong/sidecar", "/api/readalong/sidecar/audio"):
                            with self.subTest(case=label, route=route), \
                                    self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                                response = client.get(route)
                            self._assert_keyed_409_no_leak(
                                response, captured,
                                key="error.readalong.sidecar_invalid",
                                detail="Read-along sidecar is invalid. Check the server log and rebuild the read-along sidecar.",
                                expected_log="Read-along sidecar is invalid",
                                leaked_path=leaked_path,
                                err_msg=err_msg,
                                root=root,
                            )

                for label, attr, msg in valueerror_cases:
                    with patch.object(readalong_sidecar, "get_validated_sidecar", return_value=doc), \
                            patch.object(readalong_sidecar, "get_audio_file_sha256",
                                         return_value=(audio_sha, mp3_len)), \
                            patch.object(readalong_sidecar, attr, side_effect=ValueError(msg)):
                        with self.subTest(case=label, kind="value_error"):
                            response = client.get("/api/readalong/sidecar")
                        self.assertEqual(409, response.status_code, response.text)
                        body = response.json()
                        self.assertNotIn("message_key", body)
                        self.assertEqual(f"Read-along sidecar is invalid: {msg}", body["detail"])

    def test_3554_sidecar_routes_translate_ensure_book_state_faults(self):
        import readalong_sidecar
        from contextlib import contextmanager

        with editor_http_fixture() as (root, _, _, _):
            _sidecar_path, mp3, doc, audio_sha, mp3_len = self._sidecar_fixture(root)
            app = self._app()
            faults = (
                ("damaged", books.BookTransactionError("bad /synthetic/journal"),
                 500, books.BookTransactionError.DETAIL, "safety.generation.book_recovery_detail"),
                ("legacy", books.BookJournalMigrationRequired("legacy /synthetic/journal"),
                 409, books.BOOK_JOURNAL_MIGRATION_DETAIL, "safety.generation.book_recovery_detail"),
            )
            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch.object(readalong_sidecar, "get_validated_sidecar", return_value=doc), \
                    patch.object(readalong_sidecar, "get_audio_file_sha256",
                                 return_value=(audio_sha, mp3_len)), \
                    TestClient(app, raise_server_exceptions=False) as client:
                for label, err, status, detail, key in faults:
                    @contextmanager
                    def failing_state(_dir, _err=err):
                        raise _err
                        yield  # pragma: no cover

                    with patch_family(get_editor_family(), "ensure_book_state", failing_state):
                        for route in ("/api/readalong/sidecar", "/api/readalong/sidecar/audio"):
                            with self.subTest(fault=label, route=route), \
                                    self.assertLogs("AlexandriaUI", level="WARNING"):
                                response = client.get(route)
                            self.assertEqual(status, response.status_code, response.text)
                            body = response.json()
                            self.assertEqual(key, body["message_key"])
                            self.assertEqual(detail, body["detail"])
                            self.assertNotIn("/synthetic/", response.text)
                            self.assertNotIn(str(root), response.text)

    def test_3556_timing_current_sites_log_oserror_without_leaking_and_preserve_valueerror(self):
        import epub_readaloud
        import publication_source
        import qwen_align
        import qwen_runtime
        import readalong_export
        import readalong_sidecar

        with editor_http_fixture() as (root, _, _, _):
            _epub, _receipt_path, mp3, _src, base_receipt, mp3_len = self._epub_fixture(root)
            err_msg = "Permission denied"
            app = self._app()
            receipt = dict(base_receipt, timing_mode="qwen", timing_device="cpu",
                           timing_dtype="float32", timing_language="English")
            capability = {
                "available": True,
                "devices": [{"device": "cpu"}],
                "device": "cuda:0",
                "dtype": "bfloat16",
                "languages": ["English"],
                "python": "/synthetic/qwen/python",
                "qwen_asr_version": "0.0.6",
                "torch_version": "2.6.0",
                "model_digest": "c" * 64,
                "runtime_identity": None,
            }
            policy = {"timing_mode": "qwen", "device": "cpu"}
            pref_no_lang = {"timing_mode": "qwen", "timing_device": "cpu", "timing_language": None}
            pref_with_lang = {"timing_mode": "qwen", "timing_device": "cpu", "timing_language": "English"}

            def _base_patches(pref):
                return (
                    patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)),
                    patch_family(get_editor_family(), "_require_readalong_identity_current"),
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference", return_value=pref),
                    patch.object(publication_source, "get_publication_source_capture", return_value="pub-1"),
                    patch.object(readalong_export, "get_validated_epub_receipt", return_value=receipt),
                    patch.object(epub_readaloud, "validate_epub_readaloud"),
                    patch.object(readalong_sidecar, "get_audio_file_sha256",
                                 return_value=(receipt["audio_sha256"], mp3_len)),
                    patch.object(qwen_runtime, "get_qwen_capability", return_value=capability),
                    patch.object(qwen_runtime, "get_qwen_device_policy", return_value=policy),
                    patch.object(qwen_runtime, "get_qwen_model_candidates", return_value=["/synthetic/model"]),
                    patch.object(qwen_runtime, "get_qwen_runtime_identity", return_value={"ok": True}),
                    patch.object(qwen_runtime, "get_qwen_provider_digest", return_value=receipt["timing_provider"]),
                    patch.object(readalong_export, "get_verified_retained_epub",
                                 return_value=("/synthetic/retained/source.epub", b"epub")),
                    patch.object(epub_readaloud, "get_epub_language_from_path", return_value="en"),
                    patch.object(qwen_align, "get_aligner_language_name", return_value="English"),
                )

            from contextlib import ExitStack
            with TestClient(app, raise_server_exceptions=False) as client:
                # Site 1: timing runtime unavailable (get_qwen_device_policy)
                leaked_1 = "/synthetic/qwen/device.json"
                with ExitStack() as stack:
                    for p in _base_patches(pref_no_lang):
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_device_policy",
                        side_effect=PermissionError(errno.EACCES, err_msg, leaked_1)))
                    with self.subTest(site="runtime_oserror"), \
                            self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                        response = client.get("/api/readaloud_epub")
                    self._assert_keyed_409_no_leak(
                        response, captured,
                        key="error.epub.timing_runtime_unavailable",
                        detail="EPUB read-aloud timing runtime is unavailable. Check the server log and rebuild it with current timing settings.",
                        expected_log="EPUB read-aloud timing runtime is unavailable",
                        leaked_path=leaked_1,
                        err_msg=err_msg,
                        root=root,
                    )
                with ExitStack() as stack:
                    for p in _base_patches(pref_no_lang):
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_device_policy",
                        side_effect=ValueError("Qwen alignment is not ready.")))
                    with self.subTest(site="runtime_valueerror"):
                        response = client.get("/api/readaloud_epub")
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertNotIn("message_key", response.json())
                    self.assertEqual(
                        "EPUB read-aloud timing runtime is unavailable: Qwen alignment is not ready. "
                        "Rebuild it with current timing settings.",
                        response.json()["detail"],
                    )

                # Non-interned "chunk" + auto uses status_only=True; below-"chunk" calls full capability.
                dynamic_chunk = "".join(["chu", "nk"])
                pref_auto = {"timing_mode": "auto", "timing_device": "cpu", "timing_language": "English"}
                with ExitStack() as stack:
                    for p in _base_patches(pref_auto):
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        readalong_export, "get_epub_receipt_timing_mode", return_value=dynamic_chunk))
                    cap_mock = stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_capability",
                        return_value={"available": False, "reason": "not ready"}))
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_device_policy",
                        return_value={"timing_mode": "chunk", "device": "cpu"}))
                    with self.subTest(site="chunk_auto_status_only"):
                        editor._require_readaloud_timing_current(receipt)
                    cap_mock.assert_called_once_with(editor.ROOT_DIR, status_only=True)

                with ExitStack() as stack:
                    for p in _base_patches(pref_auto):
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        readalong_export, "get_epub_receipt_timing_mode", return_value="a"))
                    cap_mock = stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_capability", return_value=capability))
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_device_policy",
                        return_value={"timing_mode": "a", "device": "cpu"}))
                    with self.subTest(site="below_chunk_full_capability"):
                        editor._require_readaloud_timing_current(receipt)
                    cap_mock.assert_called_once_with(editor.ROOT_DIR)

                # Non-dict capability stays a plain 409 (no AttributeError) and passes ROOT_DIR.
                with ExitStack() as stack:
                    for p in _base_patches(pref_no_lang):
                        stack.enter_context(p)
                    cap_mock = stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_capability", return_value=None))
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_device_policy",
                        side_effect=ValueError("Qwen alignment is not ready.")))
                    with self.subTest(site="non_dict_capability"):
                        response = client.get("/api/readaloud_epub")
                    cap_mock.assert_called_once_with(editor.ROOT_DIR)
                self.assertEqual(409, response.status_code, response.text)
                self.assertNotIn("message_key", response.json())
                self.assertIn("Qwen alignment is not ready.", response.json()["detail"])

                # Site 2: verify exact BytesIO payload and empty/"und" language rejection.
                for tag_val in ("", "und"):
                    with ExitStack() as stack:
                        for p in _base_patches(pref_no_lang):
                            stack.enter_context(p)
                        lang_mock = stack.enter_context(patch.object(
                            epub_readaloud, "get_epub_language_from_path", return_value=tag_val))
                        with self.subTest(site="lang_missing_tag", tag=tag_val):
                            response = client.get("/api/readaloud_epub")
                        self.assertEqual(b"epub", lang_mock.call_args.args[0].read())
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertIn("EPUB has no usable dc:language", response.json()["detail"])

                with ExitStack() as stack:
                    for p in _base_patches(pref_no_lang):
                        stack.enter_context(p)
                    lang_mock = stack.enter_context(patch.object(
                        epub_readaloud, "get_epub_language_from_path", return_value="en"))
                    with self.subTest(site="lang_valid_bytesio"):
                        response = client.get("/api/readaloud_epub")
                    self.assertEqual(b"epub", lang_mock.call_args.args[0].read())
                self.assertEqual(200, response.status_code, response.text)

                # Site 2: timing language unavailable (inner and outer OSError + ValueError)
                leaked_2_inner = "/synthetic/retained/lang.epub"
                leaked_2_outer = "/synthetic/retained/source.epub"
                for sub_name, target_mod, target_attr, leaked_path in (
                    ("lang_inner_oserror", epub_readaloud, "get_epub_language_from_path", leaked_2_inner),
                    ("lang_outer_oserror", readalong_export, "get_verified_retained_epub", leaked_2_outer),
                ):
                    with ExitStack() as stack:
                        for p in _base_patches(pref_no_lang):
                            stack.enter_context(p)
                        stack.enter_context(patch.object(
                            target_mod, target_attr,
                            side_effect=PermissionError(errno.EACCES, err_msg, leaked_path)))
                        with self.subTest(site=sub_name), \
                                self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                            response = client.get("/api/readaloud_epub")
                        self._assert_keyed_409_no_leak(
                            response, captured,
                            key="error.epub.timing_language_unavailable",
                            detail="EPUB read-aloud timing language is unavailable. Check the server log and rebuild it.",
                            expected_log="EPUB read-aloud timing language is unavailable",
                            leaked_path=leaked_path,
                            err_msg=err_msg,
                            root=root,
                        )
                for sub_name, target_mod, target_attr, msg, expected in (
                    ("lang_inner_valueerror", epub_readaloud, "get_epub_language_from_path",
                     "EPUB has invalid language tag.",
                     "EPUB read-aloud timing language is unavailable: EPUB has invalid language tag. Rebuild it."),
                    ("lang_outer_valueerror", readalong_export, "get_verified_retained_epub",
                     "No retained EPUB found. Rebuild it.",
                     "EPUB read-aloud timing language is unavailable: No retained EPUB found. Rebuild it."),
                ):
                    with ExitStack() as stack:
                        for p in _base_patches(pref_no_lang):
                            stack.enter_context(p)
                        stack.enter_context(patch.object(
                            target_mod, target_attr, side_effect=ValueError(msg)))
                        with self.subTest(site=sub_name):
                            response = client.get("/api/readaloud_epub")
                        self.assertEqual(409, response.status_code, response.text)
                        self.assertNotIn("message_key", response.json())
                        self.assertEqual(expected, response.json()["detail"])

                # Site 3: timing provider digest check (direct OSError, wrapped OSError cause, plain ValueError)
                leaked_3 = "/synthetic/qwen/model.bin"
                with ExitStack() as stack:
                    for p in _base_patches(pref_with_lang):
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_provider_digest",
                        side_effect=PermissionError(errno.EACCES, err_msg, leaked_3)))
                    with self.subTest(site="provider_oserror"), \
                            self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                        response = client.get("/api/readaloud_epub")
                    self._assert_keyed_409_no_leak(
                        response, captured,
                        key="error.epub.timing_provider_unavailable",
                        detail="EPUB read-aloud timing provider could not be verified. Check the server log and rebuild the EPUB read-aloud.",
                        expected_log="EPUB read-aloud timing provider check failed",
                        leaked_path=leaked_3,
                        err_msg=err_msg,
                        root=root,
                    )

                leaked_3_wrapped = "/synthetic/qwen/python"
                wrapped = ValueError(f"Qwen runtime identity capture failed: [Errno 13] {err_msg}: '{leaked_3_wrapped}'")
                wrapped.__cause__ = PermissionError(errno.EACCES, err_msg, leaked_3_wrapped)
                with ExitStack() as stack:
                    for p in _base_patches(pref_with_lang):
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_runtime_identity", side_effect=wrapped))
                    with self.subTest(site="provider_wrapped_oserror"), \
                            self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                        response = client.get("/api/readaloud_epub")
                    self._assert_keyed_409_no_leak(
                        response, captured,
                        key="error.epub.timing_provider_unavailable",
                        detail="EPUB read-aloud timing provider could not be verified. Check the server log and rebuild the EPUB read-aloud.",
                        expected_log="EPUB read-aloud timing provider check failed",
                        leaked_path=leaked_3_wrapped,
                        err_msg=err_msg,
                        root=root,
                    )

                with ExitStack() as stack:
                    for p in _base_patches(pref_with_lang):
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_provider_digest",
                        side_effect=ValueError("Captured model digest is malformed.")))
                    with self.subTest(site="provider_valueerror"):
                        response = client.get("/api/readaloud_epub")
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertNotIn("message_key", response.json())
                    self.assertEqual("Captured model digest is malformed.", response.json()["detail"])

    def test_3556_start_readaloud_timing_persist_failure_logs_without_leaking(self):
        tmp = self._mkdtmp()
        self._fixture(tmp)
        app = self._app()
        leaked_path = "/synthetic/data/readalong_timing.json"
        cases = (
            ("oserror", PermissionError(errno.EACCES, "Permission denied", leaked_path),
             "Permission denied", ("PermissionError",)),
            ("runtime_error", RuntimeError(f"disk fault at {leaked_path}"),
             "disk fault", ("RuntimeError",)),
            ("value_error", ValueError(f"corrupt state at {leaked_path}"),
             "corrupt state", ("ValueError",)),
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            for label, error, err_msg, extra_forbidden in cases:
                with patch_family(get_editor_family(), "_save_readaloud_timing_preference", side_effect=error), \
                        self.subTest(case=label), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    response = client.post("/api/readaloud_epub", json={"timing_mode": "chunk"})
                self._assert_keyed_409_no_leak(
                    response, captured,
                    key="error.epub.timing_persist_failed",
                    detail="Could not persist timing settings; no build started. Check the server log and verify the timing settings before retrying.",
                    expected_log="Could not persist timing settings",
                    leaked_path=leaked_path,
                    err_msg=err_msg,
                    root=tmp,
                    extra_forbidden=extra_forbidden,
                )
                self.assertNotIn("readaloud_epub", core._task_claims)

    def _real_retained_epub_fixture(self, root):
        epub, receipt_path, mp3, src, base_receipt, mp3_len = self._epub_fixture(root)
        retained = root / "book.source.epub"
        retained_bytes = b"synthetic retained epub"
        retained.write_bytes(retained_bytes)
        receipt = dict(
            base_receipt,
            retained_epub_sha256=hashlib.sha256(retained_bytes).hexdigest(),
        )
        return epub, receipt_path, mp3, src, retained, receipt, mp3_len

    def test_3553_real_open_retained_epub_oserror_logs_without_leaking(self):
        import audio_take_history
        import epub_readaloud
        import publication_source
        import readalong_export
        import readalong_sidecar

        with editor_http_fixture() as (root, _, _, _):
            _epub, _receipt_path, mp3, _src, retained, receipt, mp3_len = self._real_retained_epub_fixture(root)
            leaked_path = "/secret/leak/real_open.source.epub"
            err_msg = "Permission denied"
            pref = {"timing_mode": "chunk", "timing_device": "cpu", "timing_language": None}
            real_open = os.open

            def deny_retained(path, flags, *args, **kwargs):
                if Path(path) == retained:
                    raise PermissionError(errno.EACCES, err_msg, leaked_path)
                return real_open(path, flags, *args, **kwargs)

            with self.subTest(case="wrapper_oserror_and_valueerror"):
                import talhand_bounded_io
                with patch.object(audio_take_history.os, "open", side_effect=deny_retained):
                    with self.assertRaises(ValueError) as raised:
                        with talhand_bounded_io._open_retained_epub(str(retained)):
                            pass
                self.assertEqual(
                    "Retained EPUB is unavailable or outside its regular-file bound.",
                    str(raised.exception),
                )
                self.assertIsInstance(raised.exception.__cause__, PermissionError)

                empty = root / "empty.source.epub"
                empty.write_bytes(b"")
                with self.assertRaises(ValueError) as raised_val:
                    with talhand_bounded_io._open_retained_epub(str(empty)):
                        pass
                self.assertIn(
                    "Retained EPUB is unavailable or outside its regular-file bound: ",
                    str(raised_val.exception),
                )
                self.assertIsInstance(raised_val.exception.__cause__, ValueError)

            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch_family(get_editor_family(), "_require_readalong_identity_current"), \
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference", return_value=pref), \
                    patch.object(publication_source, "get_publication_source_capture", return_value="pub-1"), \
                    patch.object(readalong_export, "get_validated_epub_receipt", return_value=receipt), \
                    patch.object(epub_readaloud, "validate_epub_readaloud"), \
                    patch.object(readalong_sidecar, "get_audio_file_sha256",
                                 return_value=(receipt["audio_sha256"], mp3_len)), \
                    TestClient(self._app(), raise_server_exceptions=False) as client:
                for route in ("/api/readaloud_epub", "/api/readaloud_epub/audio"):
                    with self.subTest(case="os_open_permission_error", route=route), \
                            patch.object(audio_take_history.os, "open", side_effect=deny_retained), \
                            self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                        response = client.get(route)
                    self._assert_keyed_409_no_leak(
                        response, captured,
                        key="error.epub.retained_source_unavailable",
                        detail="EPUB read-aloud retained source is unavailable. Check the server log and rebuild the EPUB read-aloud.",
                        expected_log="EPUB read-aloud retained source is unavailable",
                        leaked_path=leaked_path,
                        err_msg=err_msg,
                        root=root,
                        extra_forbidden=("/secret/",),
                    )

                if hasattr(os, "geteuid") and os.geteuid() != 0:
                    for route in ("/api/readaloud_epub", "/api/readaloud_epub/audio"):
                        os.chmod(retained, 0)
                        try:
                            with self.subTest(case="chmod_000", route=route), \
                                    self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                                response = client.get(route)
                        finally:
                            os.chmod(retained, 0o644)
                        self._assert_keyed_409_no_leak(
                            response, captured,
                            key="error.epub.retained_source_unavailable",
                            detail="EPUB read-aloud retained source is unavailable. Check the server log and rebuild the EPUB read-aloud.",
                            expected_log="EPUB read-aloud retained source is unavailable",
                            leaked_path=str(retained),
                            err_msg=err_msg,
                            root=root,
                        )

    def test_3556_real_retained_epub_timing_language_oserror_logs_without_leaking(self):
        import audio_take_history
        import epub_readaloud
        import publication_source
        import qwen_runtime
        import readalong_export
        import readalong_sidecar

        with editor_http_fixture() as (root, _, _, _):
            _epub, _receipt_path, mp3, _src, retained, base_receipt, mp3_len = self._real_retained_epub_fixture(root)
            receipt = dict(base_receipt, timing_mode="qwen", timing_device="cpu",
                           timing_dtype="float32", timing_language="English")
            capability = {
                "available": True,
                "devices": [{"device": "cpu"}],
                "device": "cpu",
                "dtype": "float32",
                "languages": ["English"],
                "python": "/synthetic/qwen/python",
                "qwen_asr_version": "0.0.6",
                "torch_version": "2.6.0",
                "model_digest": "c" * 64,
                "provider_digest": receipt["timing_provider"],
                "runtime_identity": {"ok": True},
                "cpu_fallback": True,
            }
            pref_no_lang = {"timing_mode": "qwen", "timing_device": "cpu", "timing_language": None}
            leaked_path = "/secret/leak/lang_open.source.epub"
            err_msg = "Permission denied"
            real_open = os.open

            def deny_retained(path, flags, *args, **kwargs):
                if Path(path) == retained:
                    raise PermissionError(errno.EACCES, err_msg, leaked_path)
                return real_open(path, flags, *args, **kwargs)

            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch_family(get_editor_family(), "_require_readalong_identity_current"), \
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference", return_value=pref_no_lang), \
                    patch.object(publication_source, "get_publication_source_capture", return_value="pub-1"), \
                    patch.object(readalong_export, "get_validated_epub_receipt", return_value=receipt), \
                    patch.object(epub_readaloud, "validate_epub_readaloud"), \
                    patch.object(readalong_sidecar, "get_audio_file_sha256",
                                 return_value=(receipt["audio_sha256"], mp3_len)), \
                    patch.object(qwen_runtime, "get_qwen_capability", return_value=capability), \
                    patch.object(qwen_runtime, "get_qwen_model_candidates", return_value=["/synthetic/model"]), \
                    TestClient(self._app(), raise_server_exceptions=False) as client:
                with self.subTest(case="os_open_permission_error"), \
                        patch.object(audio_take_history.os, "open", side_effect=deny_retained), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    response = client.get("/api/readaloud_epub")
                self._assert_keyed_409_no_leak(
                    response, captured,
                    key="error.epub.timing_language_unavailable",
                    detail="EPUB read-aloud timing language is unavailable. Check the server log and rebuild it.",
                    expected_log="EPUB read-aloud timing language is unavailable",
                    leaked_path=leaked_path,
                    err_msg=err_msg,
                    root=root,
                    extra_forbidden=("/secret/",),
                )

                if hasattr(os, "geteuid") and os.geteuid() != 0:
                    os.chmod(retained, 0)
                    try:
                        with self.subTest(case="chmod_000"), \
                                self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                            response = client.get("/api/readaloud_epub")
                    finally:
                        os.chmod(retained, 0o644)
                    self._assert_keyed_409_no_leak(
                        response, captured,
                        key="error.epub.timing_language_unavailable",
                        detail="EPUB read-aloud timing language is unavailable. Check the server log and rebuild it.",
                        expected_log="EPUB read-aloud timing language is unavailable",
                        leaked_path=str(retained),
                        err_msg=err_msg,
                        root=root,
                    )

    def test_3556_real_qwen_capability_oserror_logs_without_leaking(self):
        import epub_readaloud
        import publication_source
        import qwen_runtime
        import readalong_export
        import readalong_sidecar
        from types import SimpleNamespace

        with editor_http_fixture() as (root, _, _, _):
            _epub, _receipt_path, mp3, _src, _retained, base_receipt, mp3_len = self._real_retained_epub_fixture(root)
            receipt = dict(base_receipt, timing_mode="qwen", timing_device="cpu",
                           timing_dtype="float32", timing_language="English")
            pref_with_lang = {"timing_mode": "qwen", "timing_device": "cpu", "timing_language": "English"}
            qwen_dir = root / "qwen_env"
            qwen_dir.mkdir()
            fake_py = qwen_dir / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_model = root / "qwen_model"
            fake_model.mkdir()
            leaked_py = "/secret/leak/qwen_env/python"
            leaked_model = "/secret/leak/qwen_model/config.json"
            leaked_code = "/secret/leak/qwen_align.py"
            err_msg = "Permission denied"
            ok_probe = SimpleNamespace(
                returncode=0,
                stdout=json.dumps({
                    "ready": True,
                    "qwen_asr_version": "0.0.6",
                    "torch_version": "2.6.0",
                    "devices": [],
                    "cpu_fallback": True,
                }).encode("utf-8"),
            )

            def _base_patches():
                return (
                    patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)),
                    patch_family(get_editor_family(), "_require_readalong_identity_current"),
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference", return_value=pref_with_lang),
                    patch.object(publication_source, "get_publication_source_capture", return_value="pub-1"),
                    patch.object(readalong_export, "get_validated_epub_receipt", return_value=receipt),
                    patch.object(epub_readaloud, "validate_epub_readaloud"),
                    patch.object(readalong_sidecar, "get_audio_file_sha256",
                                 return_value=(receipt["audio_sha256"], mp3_len)),
                    patch.object(qwen_runtime, "get_qwen_python_candidates", return_value=[str(fake_py)]),
                    patch.object(qwen_runtime, "get_qwen_model_candidates", return_value=[str(fake_model)]),
                    patch.object(qwen_runtime, "get_model_issues", return_value=([], ["English"])),
                    patch.object(qwen_runtime, "_get_qwen_code_inventory", return_value=[]),
                    patch.object(qwen_runtime, "run_owned_capture", return_value=ok_probe),
                )

            cases = (
                ("probe_oserror", "run_owned_capture",
                 PermissionError(errno.EACCES, err_msg, leaked_py),
                 leaked_py, "Qwen capability probe failed", "Qwen capability probe failed.", err_msg, ()),
                ("model_issues_oserror", "get_model_issues",
                 PermissionError(errno.EACCES, err_msg, leaked_model),
                 leaked_model, "Qwen model installation check failed", "Qwen model installation is incomplete.", err_msg, ()),
                ("code_inventory_oserror", "_get_qwen_code_inventory",
                 PermissionError(errno.EACCES, err_msg, leaked_code),
                 leaked_code, "Qwen worker code check failed", "Qwen worker code is unavailable.", err_msg, ()),
                ("runtime_identity_oserror", "get_qwen_runtime_identity",
                 PermissionError(errno.EACCES, err_msg, leaked_py),
                 leaked_py, "Qwen provider identity capture failed", "Qwen provider identity is unavailable.", err_msg, ()),
                ("runtime_identity_timeout", "get_qwen_runtime_identity",
                 subprocess.TimeoutExpired([leaked_py, "-c", "probe"], 60),
                 leaked_py, "Qwen provider identity capture failed", "Qwen provider identity is unavailable.", "timed out", ("probe",)),
            )
            with TestClient(self._app(), raise_server_exceptions=False) as client:
                for name, target_attr, error, leaked_path, cap_log, expected_reason, log_err, extra_forbidden in cases:
                    with ExitStack() as stack:
                        for p in _base_patches():
                            stack.enter_context(p)
                        stack.enter_context(patch.object(qwen_runtime, target_attr, side_effect=error))
                        with self.subTest(case=name), \
                                self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                            cap = qwen_runtime.get_qwen_capability(str(root))
                            response = client.get("/api/readaloud_epub")
                    self.assertEqual(
                        {
                            "available": False,
                            "python": str(fake_py),
                            "model_dir": str(fake_model),
                            "devices": [],
                            "languages": [],
                            "qwen_asr_version": None,
                            "cpu_fallback": False,
                            "provider_digest": None,
                            "runtime_identity": None,
                            "reason": expected_reason,
                            "runtime_os_error": True,
                        },
                        cap,
                    )
                    self._assert_keyed_409_no_leak(
                        response, captured,
                        key="error.epub.timing_runtime_unavailable",
                        detail="EPUB read-aloud timing runtime is unavailable. Check the server log and rebuild it with current timing settings.",
                        expected_log="EPUB read-aloud timing runtime is unavailable",
                        leaked_path=leaked_path,
                        err_msg=log_err,
                        root=root,
                        extra_forbidden=("/secret/", *extra_forbidden),
                    )
                    self.assertTrue(
                        any(record.getMessage() == cap_log and record.exc_info for record in captured.records),
                        captured.output,
                    )

                wrapped_cause = PermissionError(errno.EACCES, err_msg, leaked_py)
                wrapped_error = ValueError("wrapped identity fault")
                wrapped_error.__cause__ = wrapped_cause
                with ExitStack() as stack:
                    for p in _base_patches():
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_runtime_identity", side_effect=wrapped_error))
                    with self.subTest(case="runtime_identity_wrapped_oserror"), \
                            self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                        response = client.get("/api/readaloud_epub")
                self._assert_keyed_409_no_leak(
                    response, captured,
                    key="error.epub.timing_runtime_unavailable",
                    detail="EPUB read-aloud timing runtime is unavailable. Check the server log and rebuild it with current timing settings.",
                    expected_log="EPUB read-aloud timing runtime is unavailable",
                    leaked_path=leaked_py,
                    err_msg=err_msg,
                    root=root,
                    extra_forbidden=("/secret/",),
                )

                # Direct OSError raised out of get_qwen_capability is also handled.
                with ExitStack() as stack:
                    for p in _base_patches():
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        qwen_runtime, "get_qwen_capability",
                        side_effect=PermissionError(errno.EACCES, err_msg, leaked_py)))
                    with self.subTest(case="capability_direct_oserror"), \
                            self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                        response = client.get("/api/readaloud_epub")
                self._assert_keyed_409_no_leak(
                    response, captured,
                    key="error.epub.timing_runtime_unavailable",
                    detail="EPUB read-aloud timing runtime is unavailable. Check the server log and rebuild it with current timing settings.",
                    expected_log="EPUB read-aloud timing runtime is unavailable",
                    leaked_path=leaked_py,
                    err_msg=err_msg,
                    root=root,
                    extra_forbidden=("/secret/",),
                )

                # Plain ValueError paths preserve detail and do not set runtime_os_error.
                plain_cases = (
                    ("model_issues_valueerror", "get_model_issues", "bad config"),
                    ("code_inventory_valueerror", "_get_qwen_code_inventory", "bad worker code"),
                    ("probe_valueerror", "run_owned_capture", "bad probe arg"),
                    ("provider_valueerror", "get_qwen_runtime_identity", "bad identity payload"),
                )
                for name, target_attr, msg in plain_cases:
                    with ExitStack() as stack:
                        for p in _base_patches():
                            stack.enter_context(p)
                        stack.enter_context(patch.object(
                            qwen_runtime, target_attr, side_effect=ValueError(msg)))
                        with self.subTest(case=name):
                            cap = qwen_runtime.get_qwen_capability(str(root))
                            response = client.get("/api/readaloud_epub")
                    self.assertFalse(cap.get("runtime_os_error"))
                    self.assertIn(msg, cap["reason"])
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertNotIn("message_key", response.json())
                    self.assertIn(msg, response.json()["detail"])

                # Shard index read OSError inside get_model_issues stays path-free and logs.
                shard_model = root / "shard_model"
                shard_model.mkdir()
                for req in qwen_runtime._REQUIRED_MODEL_FILES:
                    (shard_model / req).write_text("{}", encoding="utf-8")
                (shard_model / "model.safetensors.index.json").write_text("{}", encoding="utf-8")

                class _FailingStream:
                    def read(self, _n=-1):
                        raise PermissionError(errno.EACCES, err_msg, leaked_model)

                    def close(self):
                        pass

                real_open_regular = qwen_runtime._open_regular_file

                def fail_index(path, **kwargs):
                    if Path(path).name == "model.safetensors.index.json":
                        return _FailingStream(), 2
                    return real_open_regular(path, **kwargs)

                with self.subTest(case="model_shard_index_oserror"), \
                        patch.object(qwen_runtime, "_open_regular_file", side_effect=fail_index), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    issues, _langs = qwen_runtime.get_model_issues(str(shard_model))
                self.assertIn("model shard index is unreadable", issues)
                self.assertNotIn(leaked_model, " ".join(issues))
                self.assertTrue(any(
                    record.getMessage() == "Qwen model shard index check failed" and record.exc_info
                    for record in captured.records))

                with self.subTest(case="model_shard_index_valueerror"):
                    issues, _langs = qwen_runtime.get_model_issues(str(shard_model))
                self.assertIn("model shard index has no weight map", issues)

                import inspect
                with self.subTest(case="not_ready_signature_and_default"):
                    param = inspect.signature(qwen_runtime._not_ready).parameters["runtime_os_error"]
                    self.assertIs(False, param.default)
                    self.assertIs(inspect.Parameter.KEYWORD_ONLY, param.kind)
                    with self.assertRaises(TypeError):
                        qwen_runtime._not_ready("r", "p", "m", True)
                    self.assertNotIn("runtime_os_error", qwen_runtime._not_ready("r", "p", "m"))

                # Capability endpoint also stays path-free on real OSError.
                with ExitStack() as stack:
                    for p in _base_patches():
                        stack.enter_context(p)
                    stack.enter_context(patch.object(
                        qwen_runtime, "run_owned_capture",
                        side_effect=PermissionError(errno.EACCES, err_msg, leaked_py)))
                    with self.subTest(case="capability_endpoint_no_leak"), \
                            self.assertLogs("AlexandriaUI", level="WARNING"):
                        cap_response = client.get("/api/readaloud_epub/capability")
                self.assertEqual(200, cap_response.status_code, cap_response.text)
                for forbidden in (leaked_py, "/secret/", "[Errno", err_msg, str(root)):
                    self.assertNotIn(forbidden, cap_response.text)

    def test_3556_real_qwen_runtime_identity_timeout_and_oserror_no_leak(self):
        import epub_readaloud
        import publication_source
        import qwen_runtime
        import readalong_export
        import readalong_sidecar

        with editor_http_fixture() as (root, _, _, _):
            _epub, _receipt_path, mp3, _src, _retained, base_receipt, mp3_len = self._real_retained_epub_fixture(root)
            receipt = dict(base_receipt, timing_mode="qwen", timing_device="cpu",
                           timing_dtype="float32", timing_language="English")
            pref_with_lang = {"timing_mode": "qwen", "timing_device": "cpu", "timing_language": "English"}
            qwen_dir = root / "qwen_env"
            qwen_dir.mkdir()
            fake_py = qwen_dir / "python"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_model = root / "qwen_model"
            fake_model.mkdir()
            leaked_py = "/secret/leak/qwen_env/python"
            cap = {
                "available": True,
                "devices": [{"device": "cpu"}],
                "device": "cuda:0",
                "dtype": "bfloat16",
                "languages": ["English"],
                "python": str(fake_py),
                "qwen_asr_version": "0.0.6",
                "torch_version": "2.6.0",
                "model_digest": "c" * 64,
                "runtime_identity": None,
                "cpu_fallback": True,
            }

            with self.subTest(case="direct_timeout_wrapper"), \
                    patch.object(qwen_runtime, "run_owned_capture",
                                 side_effect=subprocess.TimeoutExpired([leaked_py, "-c", "probe"], 60)), \
                    self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                with self.assertRaises(ValueError) as raised:
                    qwen_runtime.get_qwen_runtime_identity(str(fake_py))
            self.assertEqual("Qwen runtime identity capture failed.", str(raised.exception))
            self.assertIsInstance(raised.exception.__cause__, subprocess.TimeoutExpired)
            self.assertIn(leaked_py, "\n".join(captured.output))

            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch_family(get_editor_family(), "_require_readalong_identity_current"), \
                    patch_family(get_editor_family(), "_get_readaloud_timing_preference", return_value=pref_with_lang), \
                    patch.object(publication_source, "get_publication_source_capture", return_value="pub-1"), \
                    patch.object(readalong_export, "get_validated_epub_receipt", return_value=receipt), \
                    patch.object(epub_readaloud, "validate_epub_readaloud"), \
                    patch.object(readalong_sidecar, "get_audio_file_sha256",
                                 return_value=(receipt["audio_sha256"], mp3_len)), \
                    patch.object(qwen_runtime, "get_qwen_capability", return_value=cap), \
                    patch.object(qwen_runtime, "get_qwen_model_candidates", return_value=[str(fake_model)]), \
                    TestClient(self._app(), raise_server_exceptions=False) as client:
                cases = (
                    ("timeout_expired",
                     subprocess.TimeoutExpired([leaked_py, "-c", "probe"], 60),
                     "timed out", ("probe",)),
                    ("permission_error",
                     PermissionError(errno.EACCES, "Permission denied", leaked_py),
                     "Permission denied", ()),
                )
                for name, error, log_err, extra_forbidden in cases:
                    with self.subTest(case=name), \
                            patch.object(qwen_runtime, "run_owned_capture", side_effect=error), \
                            self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                        response = client.get("/api/readaloud_epub")
                    self._assert_keyed_409_no_leak(
                        response, captured,
                        key="error.epub.timing_provider_unavailable",
                        detail="EPUB read-aloud timing provider could not be verified. Check the server log and rebuild the EPUB read-aloud.",
                        expected_log="EPUB read-aloud timing provider check failed",
                        leaked_path=leaked_py,
                        err_msg=log_err,
                        root=root,
                        extra_forbidden=("/secret/", *extra_forbidden),
                    )
                    self.assertTrue(any(
                        record.getMessage() == "Qwen runtime identity capture failed" and record.exc_info
                        for record in captured.records))

                leaked_direct = "/secret/leak/direct_timeout/python"
                wrapped_timeout = ValueError(f"Command failed: {leaked_direct}")
                wrapped_timeout.__cause__ = subprocess.TimeoutExpired([leaked_direct, "-c", "probe"], 60)
                with self.subTest(case="editor_wrapped_timeout_cause"), \
                        patch.object(qwen_runtime, "get_qwen_runtime_identity", side_effect=wrapped_timeout), \
                        self.assertLogs("AlexandriaUI", level="WARNING") as captured:
                    response = client.get("/api/readaloud_epub")
                self._assert_keyed_409_no_leak(
                    response, captured,
                    key="error.epub.timing_provider_unavailable",
                    detail="EPUB read-aloud timing provider could not be verified. Check the server log and rebuild the EPUB read-aloud.",
                    expected_log="EPUB read-aloud timing provider check failed",
                    leaked_path=leaked_direct,
                    err_msg="timed out",
                    root=root,
                    extra_forbidden=("/secret/", "probe"),
                )


if __name__ == "__main__":
    unittest.main()
