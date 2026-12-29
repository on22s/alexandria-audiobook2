"""#3345: Script and Editor readers share the book journal's HTTP contract."""
import errno
import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
import file_access
from routers import editor, script
from tests.test_chunk_lock_journal_safety import editor_http_fixture
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import get_editor_family, patch_family


class BookReadFaultTests(unittest.TestCase):
    def test_unreachable_book_files_refuse_voice_proposal_download_and_review_requests(self):
        from routers import translated_edition, voices
        from tests.voice_route_family import VOICE_ROUTE_MODULES

        with editor_http_fixture() as (root, _, _, _):
            app = FastAPI()
            for module in (editor, translated_edition, voices):
                app.include_router(module.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            script_path = root / "annotated_script.json"
            voice_path = root / "voice_config.json"
            state_path = root / "state.json"
            library = str(root / "voice_library.json")
            with patch.object(translated_edition, "DATA_DIR", str(root)), \
                    patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script_path)), \
                    patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(voice_path)), \
                    patch_family((*VOICE_ROUTE_MODULES, core), "VOICE_LIBRARY_PATH", library), \
                    patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", lambda: core._script_line_counts(script_path)), \
                    patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=[
                        {"adapter_id": "demo", "type": "lora", "name": "Demo"}]), \
                    patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(root / "cloned_audiobook.mp3")), \
                    patch_family(get_editor_family(), "M4B_PATH", str(root / "audiobook.m4b")), \
                    patch_family(get_editor_family(), "SCRIPTS_DIR", str(root / "scripts")), \
                    TestClient(app, raise_server_exceptions=False) as client:
                page = client.get("/api/voice_config/snapshot")
                self.assertEqual(200, page.status_code, page.text)
                guards = {key: page.json()[key] for key in ("revision", "book_token")}
                suggestion = {"book_token": guards["book_token"], "book_id": "synthetic-book",
                              "adapter_id": "demo"}
                writes = {
                    "voice_config/save": {**guards, "voices": {"A": {"voice": "Ryan"}}},
                    "voice_config/seed_unseeded": guards,
                    "suggest_voices/apply": {"character": "A", "suggestion": suggestion},
                    "suggest_voices/apply_bulk": {"suggestions": {"A": suggestion}},
                }
                downloads = ("audiobook", "audiobook_m4b", "chapter_exports/zip", "export_audacity")
                reads = ("translated_edition/latest-proposal", "review/checkpoints", *downloads)
                detail = "Book storage could not be accessed; check the server log and retry."
                routes_by_file = {
                    state_path: (*writes, *reads),
                    script_path: tuple(writes),
                    # Save has its own 409 for the voice file. It reads only state and script in the snapshot.
                    voice_path: ("voice_config/seed_unseeded", "suggest_voices/apply", "suggest_voices/apply_bulk"),
                }
                before = {path: path.read_bytes() for path in routes_by_file}

                def check_refusals(path, *, expected_refusal=None):
                    for route in routes_by_file[path]:
                        with self.subTest(file=path.name, route=route):
                            url = "/api/" + route
                            response = client.post(url, json=writes[route]) if route in writes else client.get(url)
                            # Suggestions wrap a failed voice read in VoiceConfigReadError without a filename.
                            wrapped = path == voice_path and route.startswith("suggest_voices/")
                            if expected_refusal is not None and not wrapped:
                                self._assert_fault(response, root, 409, expected_refusal.message, expected_refusal.key)
                                self.assertEqual(expected_refusal.values, response.json()["message_values"])
                                continue
                            self._assert_fault(response, root, 409, detail, "safety.generation.book_recovery_detail")
                            self.assertEqual({"detail": detail}, response.json()["message_values"])
                    if path == state_path:
                        response = client.head("/api/audiobook")
                        self.assertEqual((409, b""), (response.status_code, response.content))

                real_open = os.open
                for path in before:
                    for code in (errno.EIO, errno.ELOOP, errno.EACCES):
                        error = OSError(code, os.strerror(code), str(path))
                        refusal = file_access.get_file_refusal(error) if code == errno.EACCES else None

                        def blocked_open(file, *args, blocked=path, number=code, **kwargs):
                            if Path(file) == blocked:
                                raise OSError(number, os.strerror(number), str(blocked))
                            return real_open(file, *args, **kwargs)

                        with self.subTest(errno=code), patch.object(os, "open", blocked_open):
                            check_refusals(path, expected_refusal=refusal)
                    if os.name == "posix" and os.geteuid() != 0:
                        with self.subTest(kind="link"), tempfile.TemporaryDirectory() as folder:
                            target = Path(folder) / path.name
                            path.rename(target)
                            try:
                                path.symlink_to(target)
                                target.parent.chmod(0)
                                with self.assertRaises(PermissionError):
                                    path.read_bytes()
                                check_refusals(path)
                            finally:
                                target.parent.chmod(0o700)
                                target.replace(path)
                self.assertEqual(before, {path: path.read_bytes() for path in before})
                for route in downloads:
                    self.assertEqual(404, client.get("/api/" + route).status_code)
                for route in writes:
                    self.assertEqual(422, client.post("/api/" + route, json={}).status_code)
                bad = {"character": "A", "suggestion": {**suggestion, "adapter_id": "missing"}}
                self.assertEqual(400, client.post("/api/suggest_voices/apply", json=bad).status_code)
                for route in writes:
                    error = OSError(errno.EIO, "Lock failed", str(root / books.JOURNAL))
                    with self.subTest(admission_eio=route), patch.object(books, "book_operator_locked", side_effect=error):
                        response = client.post("/api/" + route, json=writes[route])
                        self._assert_fault(response, root, 409, detail, "safety.generation.book_recovery_detail")
                        self.assertEqual({"detail": detail}, response.json()["message_values"])
                self.assertEqual(before, {path: path.read_bytes() for path in before})
                for route in ("voice_config/save", "voice_config/seed_unseeded", "suggest_voices/apply"):
                    response = client.post("/api/" + route, json=writes[route])
                    self.assertEqual(200, response.status_code, response.text)

    def test_snapshot_rejects_an_alias_reported_only_at_open(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            path.write_bytes(b"{}")
            for code in (errno.ELOOP, getattr(errno, "EMLINK", errno.ELOOP)):
                with self.subTest(errno=code), patch.object(os, "open", side_effect=OSError(code, "Alias")):
                    with self.assertRaises(file_access.FileAliasError):
                        books.get_book_snapshot(folder)

    def test_download_reports_state_read_failure_after_the_initial_identity_check(self):
        with editor_http_fixture() as (root, _, _, client):
            mp3 = root / "cloned_audiobook.mp3"
            mp3.write_bytes(b"synthetic audio")
            client.app.add_exception_handler(core.AppError, core.handle_app_error)
            real_open = os.open
            reads = 0

            def fail_recheck(file, *args, **kwargs):
                nonlocal reads
                if Path(file) == root / "state.json":
                    reads += 1
                    if reads == 2:
                        raise OSError(errno.EIO, "Read failed", str(file))
                return real_open(file, *args, **kwargs)

            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)):
                with patch.object(os, "open", fail_recheck):
                    self._assert_fault(client.get("/api/audiobook"), root, 409,
                                       books.BOOK_STORAGE_FAILURE_DETAIL, "safety.generation.book_recovery_detail")
                self.assertEqual(mp3.read_bytes(), client.get("/api/audiobook").content)

    def test_download_refuses_failed_book_admission_before_opening_the_export(self):
        with editor_http_fixture() as (root, _, _, client):
            client.app.add_exception_handler(core.AppError, core.handle_app_error)
            files = {"audiobook": root / "book.mp3", "audiobook_m4b": root / "book.m4b",
                     "export_audacity": root / "audacity_export.zip"}
            for path in files.values():
                path.write_bytes(b"synthetic audio")
            real_ensure = books.ensure_book_state

            def fail_admission(*args, **kwargs):
                nonlocal admissions
                admissions += 1
                if admissions == fail_at:
                    raise OSError(errno.EIO, "Lock read failed", str(root / books.JOURNAL))
                return real_ensure(*args, **kwargs)

            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(files["audiobook"])), \
                    patch_family(get_editor_family(), "M4B_PATH", str(files["audiobook_m4b"])):
                for route in (*files, "chapter_exports/zip"):
                    # Single-file downloads check the export once before admitting the reader.
                    admissions = 0
                    fail_at = 2 if route in files else 1
                    with self.subTest(route=route), patch.object(books, "ensure_book_state", fail_admission):
                        self._assert_fault(client.get("/api/" + route), root, 409,
                                           books.BOOK_STORAGE_FAILURE_DETAIL, "safety.generation.book_recovery_detail")
                        self.assertEqual(fail_at, admissions)
                for route, path in files.items():
                    self.assertEqual(path.read_bytes(), client.get("/api/" + route).content)

    def test_sibling_routes_and_chapter_listing_refuse_unreadable_book_files(self):
        import geese_export_publish
        import project_scope_exports as exports
        import translated_edition as te_mod
        from routers import translated_edition, voices
        from tests.voice_route_family import VOICE_ROUTE_MODULES

        pair = {"from_code": "en", "to_code": "fr", "from_name": "English",
                "to_name": "French", "package_version": "1.0"}
        with editor_http_fixture() as (root, _, _, _):
            app = FastAPI()
            for module in (editor, translated_edition, voices):
                app.include_router(module.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            script_path = root / "annotated_script.json"
            voice_path = root / "voice_config.json"
            state_path = root / "state.json"
            folder = Path(editor._chapter_export_dir())
            folder.mkdir()
            chapter = folder / "one.mp3"
            chapter.write_bytes(b"synthetic audio")
            exports.record_export_publication(root, chapter)
            (folder / "manifest.json").write_text(
                json.dumps({"chapters": [{"file": chapter.name, "index": 0}]}), encoding="utf-8")
            with patch.object(translated_edition, "DATA_DIR", str(root)), \
                    patch.object(te_mod, "get_installed_pairs",
                                 lambda: {"available": True, "reason": "ready", "error": None,
                                          "pairs": [pair], "runtime_version": "1.9.0"}), \
                    patch.object(te_mod, "build_argos_translator",
                                 lambda _f, _t: (lambda text: "FR: " + text)), \
                    patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script_path)), \
                    patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(voice_path)), \
                    patch_family((*VOICE_ROUTE_MODULES, core), "VOICE_LIBRARY_PATH",
                                 str(root / "voice_library.json")), \
                    patch_family(VOICE_ROUTE_MODULES, "_script_line_counts",
                                 lambda: core._script_line_counts(script_path)), \
                    TestClient(app, raise_server_exceptions=False) as client:
                page = client.get("/api/voice_config/snapshot")
                self.assertEqual(200, page.status_code, page.text)
                book_token = page.json()["book_token"]
                created = client.post("/api/translated_edition/proposals",
                                      json={"source_language": "en", "target_language": "fr"})
                self.assertEqual(200, created.status_code, created.text)
                proposal_id = created.json()["proposal_id"]
                detail = books.BOOK_STORAGE_FAILURE_DETAIL
                real_open = os.open

                def io_fail(file, *args, **kwargs):
                    if Path(file) == state_path:
                        raise OSError(errno.EIO, "Read failed", str(state_path))
                    return real_open(file, *args, **kwargs)

                checks = (
                    ("chapter_exports", lambda: client.get("/api/chapter_exports")),
                    ("proposal_get", lambda: client.get(f"/api/translated_edition/proposals/{proposal_id}")),
                    ("proposal_create", lambda: client.post("/api/translated_edition/proposals",
                                                            json={"source_language": "en", "target_language": "fr"})),
                    ("persona_steps_get", lambda: client.get("/api/persona/steps")),
                    ("persona_steps_post", lambda: client.post("/api/persona/steps", json={
                        "speaker": "A", "book_token": book_token, "description": "Calm"})),
                    ("voice_approval", lambda: client.post("/api/voices/A/approval", json={
                        "voice_status": "approved", "book_token": book_token})),
                    ("design_lines", lambda: client.get("/api/voices/A/design_lines", params={
                        "version_id": "state_" + "a" * 24, "book_token": book_token})),
                    ("delivery_preview", lambda: client.post("/api/voices/A/delivery_clips/whisper/preview",
                                                             json={"book_token": book_token})),
                    ("suggest_voices", lambda: client.post("/api/suggest_voices", json={"characters": ["A"]})),
                )
                with patch.object(os, "open", io_fail):
                    for name, call in checks:
                        with self.subTest(route=name):
                            self._assert_fault(call(), root, 409, detail,
                                               "safety.generation.book_recovery_detail")
                listed = client.get("/api/chapter_exports")
                self.assertEqual(200, listed.status_code, listed.text)
                self.assertEqual([(chapter.name, True)],
                                 [(r["file"], r["exists"]) for r in listed.json()["chapters"]])
                # An output failure after admission is not a book read conflict.
                with patch_family(get_editor_family(), "build_zip_download", side_effect=OSError("ZIP output failed")):
                    self.assertEqual(500, client.get("/api/chapter_exports/zip").status_code)
                for reason in ("book", "pending", "scope"):
                    with self.subTest(historical=reason), patch.object(
                            geese_export_publish, "get_historical_export_reason", return_value=reason):
                        listed = client.get("/api/chapter_exports")
                        self.assertEqual(200, listed.status_code, listed.text)
                        row, = listed.json()["chapters"]
                        self.assertEqual((chapter.name, False, 0), (row["file"], row["exists"], row["bytes"]))
                journal = root / books.JOURNAL
                journal.write_bytes(b"{broken")
                for name, call in checks:
                    if name in ("proposal_get", "proposal_create"):
                        with self.subTest(damaged_journal=name):
                            self._assert_fault(call(), root, 500, books.BookTransactionError.DETAIL,
                                               "safety.generation.book_recovery_detail")
                self.assertEqual(b"{broken", journal.read_bytes())

    def test_chapter_listing_distinguishes_missing_files_from_book_faults(self):
        with editor_http_fixture() as (root, _, _, _):
            folder = Path(editor._chapter_export_dir())
            folder.mkdir()
            audio = folder / "one.mp3"
            audio.write_bytes(b"synthetic audio")
            manifest = folder / "manifest.json"
            chapters = [{"file": audio.name, "index": 0}, {"file": "missing.wav", "index": 1}]
            raw = json.dumps({"chapters": chapters}).encode()
            manifest.write_bytes(raw)
            app = FastAPI()
            app.include_router(editor.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            journal = root / books.JOURNAL
            route = "/api/chapter_exports"

            def assert_listing():
                response = client.get(route)
                self.assertEqual(200, response.status_code, response.text)
                self.assertNotIn(str(root), response.text)
                self.assertEqual([(audio.name, True, len(b"synthetic audio")), ("missing.wav", False, 0)],
                                 [(r["file"], r["exists"], r["bytes"]) for r in response.json()["chapters"]])

            with patch.object(books, "recover_book_state_locked", wraps=books.recover_book_state_locked) as recover, \
                    TestClient(app, raise_server_exceptions=False) as client:
                assert_listing()
                with books.book_operator_locked(root):
                    with self.subTest(fault="busy"):
                        self._assert_fault(client.get(route), root, 409,
                                           books.BOOK_STATE_BUSY_DETAIL, books.BOOK_STATE_BUSY_KEY)
                assert_listing()
                journal.write_bytes(b"{synthetic damage")
                with self.subTest(fault="damaged"):
                    self._assert_fault(client.get(route), root, 500, books.BookTransactionError.DETAIL,
                                       "safety.generation.book_recovery_detail")
                self.assertEqual(b"{synthetic damage", journal.read_bytes())
                journal.unlink()
                assert_listing()
                recover.assert_not_called()
                self.assertEqual(raw, manifest.read_bytes())
                self.assertEqual(b"synthetic audio", audio.read_bytes())

    def test_chapter_listing_logs_validation_reason_and_keeps_valid_pending_as_409(self):
        class _InterruptBeforeCommit(RuntimeError):
            pass

        with editor_http_fixture() as (root, _, states, _):
            folder = Path(editor._chapter_export_dir())
            folder.mkdir()
            audio = folder / "one.mp3"
            audio.write_bytes(b"synthetic audio")
            manifest = folder / "manifest.json"
            raw = json.dumps({"chapters": [{"file": audio.name, "index": 0}]}).encode()
            manifest.write_bytes(raw)
            app = FastAPI()
            app.include_router(editor.router)
            app.include_router(script.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            journal = root / books.JOURNAL
            duplicate_journal = b'{"version":3,"version":4}'

            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", editor.SCRIPT_PATH), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", editor.CONFIG_PATH), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "process_state", states), \
                    patch.object(books, "recover_book_state_locked", wraps=books.recover_book_state_locked) as recover, \
                    TestClient(app, raise_server_exceptions=False) as client:
                journal.write_bytes(duplicate_journal)
                with self.assertLogs("AlexandriaUI", level="WARNING") as chapter_logs:
                    chapter_resp = client.get("/api/chapter_exports")
                self._assert_fault(chapter_resp, root, 500, books.BookTransactionError.DETAIL,
                                   "safety.generation.book_recovery_detail")
                self.assertEqual(duplicate_journal, journal.read_bytes())
                recover.assert_not_called()
                self.assertIn("Duplicate active-book transaction field", "\n".join(chapter_logs.output))

                with self.assertLogs("AlexandriaUI", level="WARNING") as script_logs:
                    script_resp = client.get("/api/annotated_script")
                self._assert_fault(script_resp, root, 500, books.BookTransactionError.DETAIL,
                                   "safety.generation.book_recovery_detail")
                self.assertIn("Duplicate active-book transaction field", "\n".join(script_logs.output))
                self.assertEqual(duplicate_journal, journal.read_bytes())

                journal.unlink()
                recover.reset_mock()

                legacy_journal = b'{"version":1}'
                journal.write_bytes(legacy_journal)
                with patch_family((ghislaine_book_transaction_recovery, books), '_validate_recovery_journal_shape',
                    side_effect=books.BookJournalMigrationRequired("legacy v1 journal"),
                ):
                    with self.subTest(fault="legacy"):
                        legacy_resp = client.get("/api/chapter_exports")
                self._assert_fault(legacy_resp, root, 409, books.BOOK_JOURNAL_MIGRATION_DETAIL,
                                   "safety.generation.book_recovery_detail")
                self.assertEqual(legacy_journal, journal.read_bytes())
                recover.assert_not_called()

                journal.unlink()
                recover.reset_mock()

                def interrupt(*_args, **_kwargs):
                    raise _InterruptBeforeCommit()

                with patch.object(books, "_validate_staged_replacement", side_effect=interrupt), \
                        patch.object(books, "_retire_unpublished_journal", side_effect=interrupt), \
                        self.assertRaises(_InterruptBeforeCommit):
                    with books.ensure_book_state(root):
                        books.apply_book_state_locked(root, {"state.json": b'{"active_book_id":"next"}'}, [])
                self.assertEqual("valid", books.get_book_journal_status(root))
                recover.reset_mock()
                pending_bytes = journal.read_bytes()
                pending_resp = client.get("/api/chapter_exports")
                self.assertEqual(409, pending_resp.status_code, pending_resp.text)
                self.assertEqual("error.book.chunk_snapshot_unreadable", pending_resp.json()["message_key"])
                self.assertNotIn(str(root), pending_resp.text)
                self.assertEqual(pending_bytes, journal.read_bytes())
                self.assertEqual(raw, manifest.read_bytes())
                self.assertEqual(b"synthetic audio", audio.read_bytes())
                recover.assert_not_called()

    def test_download_and_export_reads_report_damaged_journal_without_recovery(self):
        import project_scope_exports as exports

        class _InterruptBeforeCommit(RuntimeError):
            pass

        with editor_http_fixture() as (root, _, _, _):
            mp3 = root / "cloned_audiobook.mp3"
            m4b = root / "audiobook.m4b"
            aud = root / "audacity_export.zip"
            ch_dir = Path(editor._chapter_export_dir())
            ch_dir.mkdir()
            ch = ch_dir / "one.mp3"
            epub = root / "readaloud.epub"
            for path in (mp3, m4b, aud, ch, epub):
                path.write_bytes(b"synthetic")
                exports.record_export_publication(root, path)
            (ch_dir / "manifest.json").write_text(
                json.dumps({"chapters": [{"file": "one.mp3", "index": 0}]}), encoding="utf-8")
            token = books.get_book_operation_token(root)
            journal = root / books.JOURNAL
            damaged = b"{malformed"
            app = FastAPI()
            app.add_exception_handler(core.AppError, core.handle_app_error)
            app.include_router(editor.router)

            download_calls = (
                ("HEAD /api/audiobook", lambda c: c.head("/api/audiobook")),
                ("GET /api/audiobook", lambda c: c.get("/api/audiobook")),
                ("GET /api/audiobook_m4b", lambda c: c.get("/api/audiobook_m4b")),
                ("GET /api/export_audacity", lambda c: c.get("/api/export_audacity")),
                ("GET /api/export_zip", lambda c: c.get("/api/export_zip")),
                ("GET /api/chapter_exports/file/one.mp3", lambda c: c.get("/api/chapter_exports/file/one.mp3")),
                ("GET /api/chapter_exports/zip", lambda c: c.get("/api/chapter_exports/zip")),
                ("GET /api/readaloud_epub", lambda c: c.get("/api/readaloud_epub")),
                ("GET /api/readaloud_epub/audio", lambda c: c.get("/api/readaloud_epub/audio")),
            )
            abs_preview = lambda c: c.post("/api/abs/preview", json={
                "expected_book_token": token,
                "base_url": "http://abs.invalid:13378",
                "export_file": "cloned_audiobook.mp3",
                "library_id": "lib1",
                "folder_id": "fol1",
                "title": "T",
            })

            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch_family(get_editor_family(), "M4B_PATH", str(m4b)), \
                    patch.object(books, "recover_book_state_locked", wraps=books.recover_book_state_locked) as recover, \
                    TestClient(app, raise_server_exceptions=False) as client:
                journal.write_bytes(damaged)
                for name, call in download_calls:
                    with self.subTest(route=name, fault="damaged"):
                        response = call(client)
                        if name.startswith("HEAD "):
                            self.assertEqual(500, response.status_code)
                        else:
                            self._assert_fault(response, root, 500, books.BookTransactionError.DETAIL,
                                               "safety.generation.book_recovery_detail")
                        self.assertEqual(damaged, journal.read_bytes())
                recover.assert_not_called()

                with self.subTest(route="POST /api/abs/preview", fault="damaged"):
                    response = abs_preview(client)
                    self._assert_fault(response, root, 500, books.BookTransactionError.DETAIL,
                                       "safety.generation.book_recovery_detail")
                    self.assertEqual(damaged, journal.read_bytes())
                recover.assert_not_called()

                journal.unlink()
                recover.reset_mock()

                def interrupt(*_args, **_kwargs):
                    raise _InterruptBeforeCommit()

                with patch.object(books, "_validate_staged_replacement", side_effect=interrupt), \
                        patch.object(books, "_retire_unpublished_journal", side_effect=interrupt), \
                        self.assertRaises(_InterruptBeforeCommit):
                    with books.ensure_book_state(root):
                        books.apply_book_state_locked(root, {"state.json": b'{"active_book_id":"next"}'}, [])
                self.assertEqual("valid", books.get_book_journal_status(root))
                recover.reset_mock()
                pending_bytes = journal.read_bytes()
                for name, call in download_calls:
                    with self.subTest(route=name, fault="valid_pending"):
                        response = call(client)
                        if name.startswith("HEAD "):
                            self.assertEqual(409, response.status_code)
                        else:
                            self._assert_fault(
                                response, root, 409,
                                "Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.",
                                "error.book.chunk_snapshot_unreadable")
                        self.assertEqual(pending_bytes, journal.read_bytes())
                recover.assert_not_called()

    def test_export_reader_admission_timeout_is_409_and_body_transaction_error_propagates(self):
        import project_scope_exports as exports

        with editor_http_fixture() as (root, _, _, _):
            mp3 = root / "cloned_audiobook.mp3"
            mp3.write_bytes(b"synthetic")
            exports.record_export_publication(root, mp3)
            app = FastAPI()
            app.add_exception_handler(core.AppError, core.handle_app_error)
            app.include_router(editor.router)

            def timed_out(*_args, **_kwargs):
                raise TimeoutError(errno.ETIMEDOUT, "Connection timed out")

            import geese_export_publish
            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch_family((geese_export_publish, exports), "get_historical_export_reason", side_effect=timed_out), \
                    TestClient(app, raise_server_exceptions=False) as client:
                response = client.get("/api/audiobook")
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual("Book metadata is busy; retry the download.", response.json()["detail"])
            self.assertNotIn(str(root), response.text)

            with self.assertRaises(books.BookTransactionError) as caught:
                with exports.export_reader_admission(root):
                    raise books.BookTransactionError("body fault")
            self.assertEqual("body fault", str(caught.exception))

    def test_audiobook_download_returns_409_immediately_under_book_lock_contention(self):
        import project_scope_exports as exports

        with editor_http_fixture() as (root, _, _, _):
            mp3 = root / "cloned_audiobook.mp3"
            mp3.write_bytes(b"synthetic")
            exports.record_export_publication(root, mp3)
            app = FastAPI()
            app.add_exception_handler(core.AppError, core.handle_app_error)
            app.include_router(editor.router)

            held = threading.Event()
            release = threading.Event()
            holder_acquired = False

            def hold_book_lock():
                nonlocal holder_acquired
                try:
                    with books.ensure_book_state(root):
                        holder_acquired = True
                        held.set()
                        release.wait(1.5)
                finally:
                    held.set()

            holder = threading.Thread(target=hold_book_lock, daemon=True)
            holder.start()
            try:
                self.assertTrue(held.wait(2.0), "background thread never reached book lock")
                self.assertTrue(holder_acquired, "background thread never acquired book lock")
                with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                        patch.object(books, "ensure_book_state",
                                     wraps=books.ensure_book_state) as ensure_spy, \
                        TestClient(app, raise_server_exceptions=False) as client:
                    started = time.monotonic()
                    response = client.get("/api/audiobook")
                    elapsed = time.monotonic() - started
                self.assertEqual(409, response.status_code, response.text)
                self.assertEqual("Book metadata is busy; retry the download.",
                                 response.json()["detail"])
                self.assertNotIn(str(root), response.text)
                self.assertLess(elapsed, 0.5, f"download waited {elapsed:.3f}s on contended book lock")
                self.assertGreaterEqual(ensure_spy.call_count, 1)
                for call in ensure_spy.call_args_list:
                    self.assertIs(int, type(call.kwargs.get("timeout")), call)
                    self.assertEqual(0, call.kwargs.get("timeout"), call)
                    self.assertIs(False, call.kwargs.get("recover"), call)
            finally:
                release.set()
                holder.join(timeout=5.0)

    def test_readaloud_epub_routes_translate_mid_download_book_faults(self):
        import epub_readaloud
        import project_scope_exports as exports
        import readalong_export
        import readalong_sidecar

        with editor_http_fixture() as (root, _, _, _):
            epub = Path(readalong_export.get_epub_output_path(root))
            receipt_path = Path(readalong_export.get_epub_receipt_output_path(root))
            mp3 = root / "cloned_audiobook.mp3"
            epub_bytes = b"synthetic epub"
            mp3_bytes = b"synthetic mp3"
            epub.write_bytes(epub_bytes)
            receipt_path.write_bytes(b"{}")
            mp3.write_bytes(mp3_bytes)
            for path in (epub, receipt_path, mp3):
                exports.record_export_publication(root, path)
            receipt = {
                "epub_sha256": hashlib.sha256(epub_bytes).hexdigest(),
                "audio_sha256": hashlib.sha256(mp3_bytes).hexdigest(),
            }
            journal = root / books.JOURNAL
            damaged = b"{malformed"
            app = FastAPI()
            app.add_exception_handler(core.AppError, core.handle_app_error)
            app.include_router(editor.router)

            def damage_after_admission(_path):
                journal.write_bytes(damaged)
                return receipt["audio_sha256"], len(mp3_bytes)

            with patch_family(get_editor_family(), "AUDIOBOOK_PATH", str(mp3)), \
                    patch.object(readalong_export, "get_validated_epub_receipt", return_value=receipt), \
                    patch.object(epub_readaloud, "validate_epub_readaloud"), \
                    patch.object(readalong_sidecar, "get_audio_file_sha256", side_effect=damage_after_admission), \
                    TestClient(app, raise_server_exceptions=False) as client:
                for route in ("/api/readaloud_epub", "/api/readaloud_epub/audio"):
                    if journal.exists():
                        journal.unlink()
                    with self.subTest(route=route):
                        response = client.get(route)
                        self._assert_fault(response, root, 500, books.BookTransactionError.DETAIL,
                                           "safety.generation.book_recovery_detail")
                        self.assertEqual(damaged, journal.read_bytes())

    def test_reads_report_busy_and_damaged_books_and_recover_after_release(self):
        rows = [{"id": i, "uid": f"line-{i}", "speaker": "A", "text": text, "status": "pending"}
                for i, text in enumerate(("Synthetic", "sentence."))]
        with editor_http_fixture(rows) as (root, manager, states, _client):
            app = FastAPI()
            app.include_router(script.router)
            app.include_router(editor.router)
            app.add_exception_handler(core.AppError, core.handle_app_error)
            token = books.get_book_operation_token(root)
            auth = f"expected_book_token={token}"
            audio = f"{auth}&expected_uid=line-0&sha256=" + "b" * 64
            missing_audio = {
                "take_snapshots/" + "a" * 32 + f"/audio?{audio}&source_book_token={token}":
                    "Saved snapshot changed or no longer exists. Refresh history.",
                f"chunks/0/word_timing/audio?{audio}": "Invalid chunk audio path",
            }
            preview = {"expected_book_token": token, "speakers": ["A"],
                       "expected_options_revision": editor.get_snapshot_digest(manager.load_chunks())}
            routes = (
                "generate_script/recovery/detail", "annotated_script", "annotated_script/diff",
                "chunks", "chunks/playback_plan", "chunks/playback_gap?from_id=0&to_id=1",
                "chunks/status", f"chunks/repair_options?expected_book_token={token}",
                f"chunks/quality?expected_book_token={token}", "audio/estimate", "editor/integrity",
                f"export_quality?expected_book_token={token}", f"export_mastering?expected_book_token={token}",
                "annotated_script/delivery_review", "take_history_policy", f"take_snapshots?{auth}",
                *missing_audio, "m4b_publication", f"abs/deliveries?{auth}", "chunks/repair_preview",
            )

            def read(route):
                if route == "chunks/repair_preview":
                    return client.post("/api/" + route, json=preview)
                return client.get("/api/" + route)

            lock = books.book_operator_locked

            def short_wait(folder, timeout=10):
                return lock(folder, timeout=min(0.05, timeout))

            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", editor.SCRIPT_PATH), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", editor.CONFIG_PATH), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "process_state", states), \
                    patch.object(books, "book_operator_locked", short_wait), \
                    TestClient(app, raise_server_exceptions=False) as client:
                with books.book_operator_locked(root):
                    for route in routes:
                        with self.subTest(route=route, fault="busy"):
                            self._assert_fault(read(route), root, 409,
                                               books.BOOK_STATE_BUSY_DETAIL, books.BOOK_STATE_BUSY_KEY)
                for route in routes:
                    with self.subTest(route=route, fault="released"):
                        response = read(route)
                        if route in missing_audio:
                            self.assertEqual(409, response.status_code, response.text)
                            self.assertEqual(missing_audio[route], response.json()["detail"])
                        else:
                            self.assertEqual(200, response.status_code, response.text)
                        self.assertNotIn(str(root), response.text)
                        self.assertIsInstance(response.json(), (list, dict))
                (root / books.JOURNAL).write_text("{broken", encoding="utf-8")
                for route in routes:
                    with self.subTest(route=route, fault="damaged"):
                        response = read(route)
                        if route == "m4b_publication":
                            self.assertEqual(409, response.status_code, response.text)
                            self.assertEqual("Book recovery is required before previewing saved state",
                                             response.json()["detail"])
                            self.assertNotIn(str(root), response.text)
                            self.assertEqual(b"{broken", (root / books.JOURNAL).read_bytes())
                            continue
                        self._assert_fault(response, root, 500,
                                           books.BookTransactionError.DETAIL, "safety.generation.book_recovery_detail")

    def _assert_fault(self, response, root, status, detail, key):
        self.assertEqual(status, response.status_code, response.text)
        self.assertNotIn(str(root), response.text)
        self.assertIn("application/json", response.headers["content-type"])
        self.assertEqual(detail, response.json()["detail"])
        self.assertEqual(key, response.json()["message_key"])
