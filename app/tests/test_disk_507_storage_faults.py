"""Tests for #3442 (HTTP 507 on disk-full book storage faults)."""
import errno
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
import project as project_mod
from routers import editor
from tests.test_chunk_lock_journal_safety import editor_http_fixture
import voice_storage
import ghislaine_book_path_identity


def _make_winerror_oserror(winerror, err=None, message='There is not enough space on the disk'):
    exc = OSError(err, message)
    exc.winerror = winerror
    return exc


class BookDiskFullFaultTests(unittest.TestCase):
    """#3442: ENOSPC / Windows ERROR_DISK_FULL maps to HTTP 507 across book faults."""

    def test_direct_enospc_matches_translate_disk_full(self):
        err = OSError(errno.ENOSPC, 'No space left on device', '/synthetic/book/chunks.json')
        fault = books.get_book_fault_response(err)
        self.assertEqual(
            books.BookFaultResponse(507, books.BOOK_DISK_FULL_DETAIL, books.BOOK_DISK_FULL_KEY),
            fault,
        )
        self.assertEqual('The disk is full. Free up space and try again.', fault.detail)
        self.assertEqual('error.voice.disk_full', fault.key)
        self.assertNotIn('/synthetic/book', fault.detail)

        with self.assertRaises(core.AppError) as raised_book:
            voice_storage.raise_book_fault(err)
        with self.assertRaises(core.AppError) as raised_voice:
            with voice_storage.translate_disk_full():
                raise err

        self.assertEqual(raised_voice.exception.status_code, raised_book.exception.status_code)
        self.assertEqual(raised_voice.exception.detail, raised_book.exception.detail)
        self.assertEqual(raised_voice.exception.message_key, raised_book.exception.message_key)
        self.assertEqual(507, raised_book.exception.status_code)

    def test_winerror_112_maps_to_507_and_other_winerrors_stay_409(self):
        for err_code in (None, errno.EIO, errno.ENOSPC):
            win_full = _make_winerror_oserror(112, err=err_code)
            with self.subTest(err_code=err_code):
                fault = books.get_book_fault_response(win_full)
                self.assertEqual(
                    books.BookFaultResponse(507, books.BOOK_DISK_FULL_DETAIL, books.BOOK_DISK_FULL_KEY),
                    fault,
                )
                with self.assertRaises(core.AppError) as raised:
                    voice_storage.raise_book_fault(win_full)
                self.assertEqual(507, raised.exception.status_code)
                self.assertEqual('error.voice.disk_full', raised.exception.message_key)

        win_denied = _make_winerror_oserror(5, err=errno.EACCES, message='Access is denied')
        self.assertEqual(
            books.BookFaultResponse(409, books.BOOK_STORAGE_FAILURE_DETAIL),
            books.get_book_fault_response(win_denied),
        )

    def test_chained_cause_and_context_disk_full_map_to_507(self):
        # Explicit __cause__ chain (direct and multi-hop)
        try:
            try:
                raise OSError(errno.ENOSPC, 'No space left on device')
            except OSError as cause:
                raise OSError(errno.EIO, 'Book write failed') from cause
        except OSError as wrapped:
            self.assertEqual(
                books.BookFaultResponse(507, books.BOOK_DISK_FULL_DETAIL, books.BOOK_DISK_FULL_KEY),
                books.get_book_fault_response(wrapped),
            )

        try:
            try:
                try:
                    raise _make_winerror_oserror(112, err=None)
                except OSError as cause:
                    raise RuntimeError('intermediate failure') from cause
            except RuntimeError as mid:
                raise OSError(errno.EIO, 'outer storage failure') from mid
        except OSError as multi_hop:
            self.assertEqual(
                books.BookFaultResponse(507, books.BOOK_DISK_FULL_DETAIL, books.BOOK_DISK_FULL_KEY),
                books.get_book_fault_response(multi_hop),
            )

        # Implicit __context__ chain (without explicit __cause__)
        contextual = OSError(errno.EIO, 'Secondary cleanup failure')
        contextual.__context__ = OSError(errno.ENOSPC, 'No space left on device')
        self.assertEqual(
            books.BookFaultResponse(507, books.BOOK_DISK_FULL_DETAIL, books.BOOK_DISK_FULL_KEY),
            books.get_book_fault_response(contextual),
        )

        # Explicitly suppressed context (`from None`) does NOT inherit ENOSPC
        try:
            try:
                raise OSError(errno.ENOSPC, 'No space left on device')
            except OSError:
                raise OSError(errno.EIO, 'Unrelated storage failure') from None
        except OSError as suppressed:
            self.assertEqual(
                books.BookFaultResponse(409, books.BOOK_STORAGE_FAILURE_DETAIL),
                books.get_book_fault_response(suppressed),
            )

    def test_cyclic_cause_chain_terminates_as_409(self):
        first = OSError(errno.EIO, 'first')
        second = OSError(errno.EACCES, 'second')
        first.__cause__ = second
        second.__cause__ = first
        self.assertEqual(
            books.BookFaultResponse(409, books.BOOK_STORAGE_FAILURE_DETAIL),
            books.get_book_fault_response(first),
        )

    def test_is_disk_full_error_returns_strict_bool_and_prefers_cause_over_context(self):
        class _IntCode(int):
            pass

        self.assertIs(True, ghislaine_book_path_identity._is_disk_full_error(OSError(errno.ENOSPC, 'full')))
        self.assertIs(False, ghislaine_book_path_identity._is_disk_full_error(OSError(errno.EIO, 'io')))

        # Explicit __cause__ must take precedence over __context__ even if __suppress_context__ is False
        preferred = OSError(errno.EIO, 'outer')
        preferred.__cause__ = OSError(errno.ENOSPC, 'disk full cause')
        preferred.__context__ = OSError(errno.EACCES, 'unrelated context')
        preferred.__suppress_context__ = False
        self.assertIs(True, ghislaine_book_path_identity._is_disk_full_error(preferred))
        self.assertEqual(
            books.BookFaultResponse(507, books.BOOK_DISK_FULL_DETAIL, books.BOOK_DISK_FULL_KEY),
            books.get_book_fault_response(preferred),
        )

        # Value equality (==) rather than identity (is) for errno and winerror
        eq_errno = OSError(errno.EIO, 'synthetic')
        eq_errno.errno = _IntCode(errno.ENOSPC)
        self.assertIs(True, ghislaine_book_path_identity._is_disk_full_error(eq_errno))

        eq_win = _make_winerror_oserror(_IntCode(112), err=None)
        self.assertIs(True, ghislaine_book_path_identity._is_disk_full_error(eq_win))

    def test_non_enospc_oserrors_and_other_book_faults_unchanged(self):
        for err_code in (errno.EACCES, errno.ENOENT, errno.EIO):
            err = OSError(err_code, 'synthetic storage fault', '/synthetic/book/state.json')
            with self.subTest(err_code=err_code):
                self.assertEqual(
                    books.BookFaultResponse(409, books.BOOK_STORAGE_FAILURE_DETAIL),
                    books.get_book_fault_response(err),
                )
                with self.assertRaises(core.AppError) as raised:
                    voice_storage.raise_book_fault(err)
                self.assertEqual(409, raised.exception.status_code)
                self.assertEqual(books.BOOK_STORAGE_FAILURE_DETAIL, raised.exception.detail)
                self.assertEqual('safety.generation.book_recovery_detail', raised.exception.message_key)

        self.assertEqual(
            books.BookFaultResponse(409, books.BOOK_STORAGE_FAILURE_DETAIL),
            books.get_book_fault_response(RecursionError('synthetic')),
        )
        self.assertEqual(
            books.BookFaultResponse(409, books.BOOK_STATE_BUSY_DETAIL, books.BOOK_STATE_BUSY_KEY),
            books.get_book_fault_response(TimeoutError('busy')),
        )

        # Uncertain publication caused by ENOSPC must stay 409 uncertain, never masked as 507
        uncertain = books.BookJournalPublicationUncertain('uncertain')
        uncertain.__cause__ = OSError(errno.ENOSPC, 'No space left on device')
        self.assertEqual(
            books.BookFaultResponse(409, books.BOOK_JOURNAL_UNCERTAIN_DETAIL),
            books.get_book_fault_response(uncertain),
        )

        # Plain ValueError with ENOSPC cause stays caller-owned refusal (None)
        val_err = ValueError('invalid input')
        val_err.__cause__ = OSError(errno.ENOSPC, 'No space left on device')
        self.assertIsNone(books.get_book_fault_response(val_err))


class EditorDiskFullRouteTests(unittest.TestCase):
    """#3442: FastAPI TestClient routes return HTTP 507 with zero leaked paths on ENOSPC."""

    def _build_client(self):
        app = FastAPI()
        app.include_router(editor.router)
        app.add_exception_handler(core.AppError, core.handle_app_error)
        return TestClient(app, raise_server_exceptions=False)

    def test_post_chunk_update_enospc_and_winerror_112_return_507_without_paths(self):
        with editor_http_fixture() as (root, _, _, _):
            leaked_path = str(root / 'chunks.json')
            enospc = OSError(errno.ENOSPC, 'No space left on device', leaked_path)
            win_full = _make_winerror_oserror(112, err=None, message=f'disk full at {leaked_path}')
            chained = OSError(errno.EIO, f'write failed at {leaked_path}')
            chained.__cause__ = OSError(errno.ENOSPC, 'No space left on device', leaked_path)

            with self._build_client() as client:
                init_resp = client.get('/api/chunks')
                self.assertEqual(200, init_resp.status_code, init_resp.text)
                uid = init_resp.json()[0]['uid']
                book_token = editor.get_book_operation_token(str(root))
                url = f'/api/chunks/0?expected_book_token={book_token}&expected_uid={uid}'

                for label, exc in (('enospc', enospc), ('winerror_112', win_full), ('chained', chained)):
                    with self.subTest(case=label), patch.object(
                            project_mod, 'atomic_json_write', side_effect=exc):
                        response = client.post(url, json={'text': 'Updated synthetic sentence.'})
                    self.assertEqual(507, response.status_code, response.text)
                    self.assertEqual(
                        {'detail': books.BOOK_DISK_FULL_DETAIL, 'message_key': books.BOOK_DISK_FULL_KEY},
                        response.json(),
                    )
                    self.assertNotIn(str(root), response.text)

                for label, exc in (
                        ('eacces', PermissionError(errno.EACCES, 'Permission denied', leaked_path)),
                        ('eio', OSError(errno.EIO, 'I/O error', leaked_path))):
                    with self.subTest(case=label), patch.object(
                            project_mod, 'atomic_json_write', side_effect=exc):
                        response = client.post(url, json={'text': 'Updated synthetic sentence.'})
                    self.assertEqual(409, response.status_code, response.text)
                    body = response.json()
                    self.assertEqual(books.BOOK_STORAGE_FAILURE_DETAIL, body['detail'])
                    self.assertNotIn(str(root), response.text)

    def test_get_chunks_enospc_returns_507_and_eio_returns_409_without_paths(self):
        with editor_http_fixture() as (root, _, _, _):
            chunks_path = root / 'chunks.json'
            leaked_path = str(chunks_path)
            enospc = OSError(errno.ENOSPC, 'No space left on device', leaked_path)
            win_full = _make_winerror_oserror(112, err=None, message=f'disk full at {leaked_path}')
            chained = OSError(errno.EIO, f'write failed at {leaked_path}')
            chained.__cause__ = _make_winerror_oserror(112, err=None, message=leaked_path)

            with self._build_client() as client:
                for label, exc in (
                        ('enospc', enospc),
                        ('winerror_112', win_full),
                        ('chained_win112', chained)):
                    if chunks_path.exists():
                        chunks_path.unlink()
                    with self.subTest(case=label), patch.object(
                            project_mod, 'atomic_json_write', side_effect=exc):
                        response = client.get('/api/chunks')
                    self.assertEqual(507, response.status_code, response.text)
                    self.assertEqual(
                        {'detail': books.BOOK_DISK_FULL_DETAIL, 'message_key': books.BOOK_DISK_FULL_KEY},
                        response.json(),
                    )
                    self.assertNotIn(str(root), response.text)

                for label, exc in (
                        ('eio', OSError(errno.EIO, 'I/O error', leaked_path)),
                        ('eacces', PermissionError(errno.EACCES, 'Permission denied', leaked_path))):
                    if chunks_path.exists():
                        chunks_path.unlink()
                    with self.subTest(case=label), patch.object(
                            project_mod, 'atomic_json_write', side_effect=exc):
                        response = client.get('/api/chunks')
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual(books.BOOK_STORAGE_FAILURE_DETAIL, response.json()['detail'])
                    self.assertNotIn(str(root), response.text)

                with patch.object(
                        editor.project_manager, 'load_chunks',
                        side_effect=ValueError('invalid synthetic chunks payload')):
                    response = client.get('/api/chunks')
                self.assertEqual(409, response.status_code, response.text)
                self.assertEqual({'detail': 'invalid synthetic chunks payload'}, response.json())
