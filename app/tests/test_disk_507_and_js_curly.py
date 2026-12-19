"""Tests for #3442 (HTTP 507 on disk-full book faults) and #3422 (Rule 18 JS braces)."""
import errno
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
import project as project_mod
from routers import editor
from tests.test_chunk_lock_journal_safety import editor_http_fixture
import voice_storage

JS_DIR = Path(__file__).resolve().parent.parent / 'static' / 'js'
INDEX_HTML = Path(__file__).resolve().parent.parent / 'static' / 'index.html'

_REGEX_PREV_KEYWORDS = frozenset({
    'return', 'case', 'throw', 'in', 'typeof', 'void', 'delete',
    'new', 'instanceof', 'yield', 'else', 'do',
})
_REGEX_PREV_PUNCT = frozenset(list('(,=[!&|?{};:+-*/%~^<>') + ['...', '=>'])
_EXPR_PREV_PUNCT = frozenset(list('(,=[!&|?:+-*/%~^<>') + ['...', '=>'])
_EXPR_PREV_KEYWORDS = frozenset({
    'return', 'throw', 'in', 'of', 'typeof', 'void', 'delete',
    'new', 'instanceof', 'yield', 'await',
})
_COND_KEYWORDS = frozenset({'if', 'for', 'while', 'with'})
_MEMBER_MODIFIERS = frozenset({'get', 'set', 'async', 'static'})
_INLINE_SCRIPT_RE = re.compile(r'<script\b[^>]*>(.*?)</script>', re.IGNORECASE | re.DOTALL)


def _scan_template_tail(source, start, line, tokens, template_brace_stack):
    """Continue scanning a template literal after opening ` or interpolation }."""
    n = len(source)
    i = start
    start_line = line
    while i < n:
        c = source[i]
        if c == '\\':
            if i + 1 < n and source[i + 1] == '\n':
                line += 1
            i += 2
            continue
        if c == '\n':
            line += 1
            i += 1
            continue
        if c == '`':
            i += 1
            tokens.append(('literal', '`', start_line, None))
            return i, line, ('literal', '`', False)
        if c == '$' and i + 1 < n and source[i + 1] == '{':
            tokens.append(('punct', '${', line, None))
            template_brace_stack.append(0)
            return i + 2, line, ('punct', '{', False)
        i += 1
    return i, line, ('literal', '`', False)


def _tokenize_js_with_meta(source):
    """Tokenize JS source into (kind, value, line, brace_kind) tuples."""
    tokens = []
    n = len(source)
    i = 0
    line = 1
    template_brace_stack = []
    paren_stack = []
    brace_stack = []
    prev_kind = None
    prev_val = None
    prev_closed_cond = False
    prev_closed_expr_brace = False
    prev_is_prop = False
    pending_brace = None
    pending_async = False
    pending_async_in_expr = False
    in_case_label = False

    def _in_expr_position():
        if prev_kind == 'punct':
            if prev_val == ':':
                if in_case_label:
                    return False
                return bool(brace_stack and brace_stack[-1][0] == 'obj') or any(
                    tok[0] == 'punct' and tok[1] == '?' for tok in tokens[-24:]
                )
            return prev_val in _EXPR_PREV_PUNCT
        if prev_kind == 'word' and not prev_is_prop:
            if prev_val == 'async':
                return pending_async_in_expr
            return prev_val in _EXPR_PREV_KEYWORDS
        return False

    def _can_start_regex():
        if prev_kind is None:
            return True
        if prev_kind == 'word':
            if prev_is_prop:
                return False
            if prev_val == 'of':
                return bool(paren_stack and paren_stack[-1] == 'for')
            if prev_val == 'await':
                return any(is_async for _, is_async in brace_stack)
            return prev_val in _REGEX_PREV_KEYWORDS
        if prev_kind == 'punct':
            if prev_val == ')':
                return prev_closed_cond
            if prev_val == '}':
                return not prev_closed_expr_brace
            if prev_val in ('++', '--'):
                return False
            return prev_val in _REGEX_PREV_PUNCT
        return False

    while i < n:
        ch = source[i]
        if ch == '\n':
            line += 1
            i += 1
            continue
        if ch in ' \t\r\f\v':
            i += 1
            continue
        if ch == '/' and i + 1 < n and source[i + 1] == '/':
            i += 2
            while i < n and source[i] != '\n':
                i += 1
            continue
        if ch == '/' and i + 1 < n and source[i + 1] == '*':
            i += 2
            while i + 1 < n and not (source[i] == '*' and source[i + 1] == '/'):
                if source[i] == '\n':
                    line += 1
                i += 1
            i += 2
            continue
        if ch in ("'", '"'):
            quote = ch
            start_line = line
            i += 1
            while i < n:
                c = source[i]
                if c == '\\':
                    if i + 1 < n and source[i + 1] == '\n':
                        line += 1
                    i += 2
                    continue
                if c == '\n':
                    line += 1
                if c == quote:
                    i += 1
                    break
                i += 1
            tokens.append(('literal', quote, start_line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace, prev_is_prop = (
                'literal', quote, False, False, False,
            )
            continue
        if ch == '`':
            i, line, (prev_kind, prev_val, prev_closed_cond) = _scan_template_tail(
                source, i + 1, line, tokens, template_brace_stack)
            prev_closed_expr_brace = False
            prev_is_prop = False
            continue
        if ch == '/' and _can_start_regex():
            start_line = line
            i += 1
            in_class = False
            while i < n:
                c = source[i]
                if c == '\\':
                    i += 2
                    continue
                if c == '[':
                    in_class = True
                    i += 1
                    continue
                if c == ']' and in_class:
                    in_class = False
                    i += 1
                    continue
                if c == '/' and not in_class:
                    i += 1
                    while i < n and source[i].isalpha():
                        i += 1
                    break
                if c == '\n':
                    line += 1
                    break
                i += 1
            tokens.append(('literal', '/', start_line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace, prev_is_prop = (
                'literal', '/', False, False, False,
            )
            continue
        if ch.isalpha() or ch in ('_', '$'):
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] in ('_', '$')):
                i += 1
            word = source[start:i]
            is_prop = prev_kind == 'punct' and prev_val in ('.', '?.', '#')
            if not is_prop:
                if word == 'case':
                    in_case_label = True
                elif word == 'async':
                    pending_async = True
                    pending_async_in_expr = _in_expr_position()
                elif word == 'function':
                    pending_brace = 'fn_expr' if _in_expr_position() else 'fn_stmt'
                elif word == 'class':
                    pending_brace = 'class_expr' if _in_expr_position() else 'class_stmt'
                    pending_async = False
            tokens.append(('word', word, line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace, prev_is_prop = (
                'word', word, False, False, is_prop,
            )
            continue
        if ch.isdigit():
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] in ('_', '.')):
                i += 1
            tokens.append(('literal', source[start:i], line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace, prev_is_prop = (
                'literal', '0', False, False, False,
            )
            continue
        if ch == '}' and template_brace_stack:
            if template_brace_stack[-1] == 0:
                template_brace_stack.pop()
                tokens.append(('punct', '}$', line, None))
                i, line, (prev_kind, prev_val, prev_closed_cond) = _scan_template_tail(
                    source, i + 1, line, tokens, template_brace_stack)
                prev_closed_expr_brace = False
                prev_is_prop = False
                continue
            template_brace_stack[-1] -= 1
        elif ch == '{' and template_brace_stack:
            template_brace_stack[-1] += 1

        if source[i:i + 3] == '...':
            tokens.append(('punct', '...', line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace, prev_is_prop = (
                'punct', '...', False, False, False,
            )
            i += 3
            continue

        two = source[i:i + 2]
        if two in ('=>', '++', '--') or (
                two == '?.' and (i + 2 >= n or not source[i + 2].isdigit())):
            tokens.append(('punct', two, line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace, prev_is_prop = (
                'punct', two, False, False, False,
            )
            i += 2
            continue

        closed_cond = False
        closed_expr_brace = False
        brace_kind = None
        if ch == '(':
            if prev_kind == 'word' and not prev_is_prop and prev_val == 'for':
                paren_kind = 'for'
            elif (
                prev_kind == 'word' and not prev_is_prop and prev_val == 'await'
                and len(tokens) >= 2 and tokens[-2][:2] == ('word', 'for')
            ):
                paren_kind = 'for'
            elif prev_kind == 'word' and not prev_is_prop and prev_val in _COND_KEYWORDS:
                paren_kind = 'cond'
            else:
                paren_kind = 'expr'
            paren_stack.append(paren_kind)
        elif ch == ')':
            closed = paren_stack.pop() if paren_stack else 'expr'
            closed_cond = closed in ('for', 'cond')
        elif ch == '{':
            if pending_brace is not None:
                brace_kind = pending_brace
                is_async_scope = pending_async and brace_kind in ('fn_expr', 'fn_stmt')
                pending_brace = None
                pending_async = False
            elif prev_kind == 'punct' and prev_val == '=>':
                brace_kind = 'block'
                is_async_scope = pending_async
                pending_async = False
            elif prev_kind == 'punct' and prev_val == ')' and not prev_closed_cond and (
                brace_stack and brace_stack[-1][0] in ('obj', 'class_expr', 'class_stmt')
            ):
                brace_kind = 'block'
                is_async_scope = pending_async
                pending_async = False
            elif _in_expr_position():
                brace_kind = 'obj'
                is_async_scope = False
            else:
                brace_kind = 'block'
                is_async_scope = False
            brace_stack.append((brace_kind, is_async_scope))
            in_case_label = False
        elif ch == '}':
            closed_kind, _ = brace_stack.pop() if brace_stack else ('block', False)
            closed_expr_brace = closed_kind in ('obj', 'fn_expr', 'class_expr')
            pending_brace = None
            pending_async = False
        elif ch == ';':
            pending_brace = None
            pending_async = False
            in_case_label = False
        elif ch == ':':
            in_case_label = False

        tokens.append(('punct', ch, line, brace_kind))
        prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace, prev_is_prop = (
            'punct', ch, closed_cond, closed_expr_brace, False,
        )
        i += 1

    return tokens


def tokenize_js(source):
    """Tokenize JS source into (kind, value, line) tuples, ignoring comments and literal bodies."""
    return [(kind, val, line) for kind, val, line, _ in _tokenize_js_with_meta(source)]


def find_unbraced_control_flow(source):
    """Return [(line, keyword), ...] for unbraced if/else/for/while/do bodies (Rule 18)."""
    tokens = _tokenize_js_with_meta(source)
    violations = []
    n = len(tokens)
    brace_depth = 0
    scope_stack = []
    do_brace_depths = []
    unbraced_do_depths = []
    expect_do_while_after_close = False

    def _skip_paren_group(start_idx):
        j = start_idx
        if j >= n or tokens[j][:2] != ('punct', '('):
            return start_idx
        depth = 1
        j += 1
        while j < n and depth > 0:
            if tokens[j][:2] == ('punct', '('):
                depth += 1
            elif tokens[j][:2] == ('punct', ')'):
                depth -= 1
            j += 1
        return j

    i = 0
    while i < n:
        kind, val, line, brace_kind = tokens[i]
        prev = tokens[i - 1] if i > 0 else None
        nxt = tokens[i + 1] if i + 1 < n else None

        if kind == 'punct' and val == '{':
            brace_depth += 1
            scope_stack.append(brace_kind or 'block')
            expect_do_while_after_close = False
            i += 1
            continue
        if kind == 'punct' and val == '}':
            if do_brace_depths and do_brace_depths[-1] == brace_depth:
                do_brace_depths.pop()
                expect_do_while_after_close = True
            else:
                expect_do_while_after_close = False
            if scope_stack:
                scope_stack.pop()
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue

        is_prop = prev is not None and prev[0] == 'punct' and prev[1] in ('.', '?.', '#')
        is_key = nxt is not None and nxt[0] == 'punct' and nxt[1] == ':'
        in_member_scope = bool(scope_stack and scope_stack[-1] in ('obj', 'class_expr', 'class_stmt'))
        is_method_name = in_member_scope and (
            (nxt is not None and nxt[:2] == ('punct', '('))
            or (prev is not None and prev[0] == 'word' and prev[1] in _MEMBER_MODIFIERS)
        )

        if kind == 'word' and not is_prop and not is_key and not is_method_name:
            if val == 'do':
                if nxt is not None and nxt[:2] == ('punct', '{'):
                    do_brace_depths.append(brace_depth + 1)
                elif nxt is not None:
                    violations.append((line, 'do'))
                    unbraced_do_depths.append(brace_depth)
                expect_do_while_after_close = False
                i += 1
                continue

            if val == 'while' and expect_do_while_after_close:
                expect_do_while_after_close = False
                i = _skip_paren_group(i + 1)
                continue

            if (
                val == 'while'
                and unbraced_do_depths
                and unbraced_do_depths[-1] == brace_depth
                and (prev is None or prev[:2] != ('word', 'do'))
            ):
                unbraced_do_depths.pop()
                expect_do_while_after_close = False
                i = _skip_paren_group(i + 1)
                continue

            expect_do_while_after_close = False

            if val == 'else':
                if nxt is not None and nxt[:2] not in (('punct', '{'), ('word', 'if')):
                    violations.append((line, 'else'))
                i += 1
                continue

            if val in ('if', 'for', 'while'):
                j = i + 1
                if val == 'for' and j < n and tokens[j][:2] == ('word', 'await'):
                    j += 1
                if j < n and tokens[j][:2] == ('punct', '('):
                    after_cond = _skip_paren_group(j)
                    if after_cond < n and tokens[after_cond][:2] != ('punct', '{'):
                        violations.append((line, val))
                i += 1
                continue

        expect_do_while_after_close = False
        i += 1

    return violations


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

        self.assertIs(True, books._is_disk_full_error(OSError(errno.ENOSPC, 'full')))
        self.assertIs(False, books._is_disk_full_error(OSError(errno.EIO, 'io')))

        # Explicit __cause__ must take precedence over __context__ even if __suppress_context__ is False
        preferred = OSError(errno.EIO, 'outer')
        preferred.__cause__ = OSError(errno.ENOSPC, 'disk full cause')
        preferred.__context__ = OSError(errno.EACCES, 'unrelated context')
        preferred.__suppress_context__ = False
        self.assertIs(True, books._is_disk_full_error(preferred))
        self.assertEqual(
            books.BookFaultResponse(507, books.BOOK_DISK_FULL_DETAIL, books.BOOK_DISK_FULL_KEY),
            books.get_book_fault_response(preferred),
        )

        # Value equality (==) rather than identity (is) for errno and winerror
        eq_errno = OSError(errno.EIO, 'synthetic')
        eq_errno.errno = _IntCode(errno.ENOSPC)
        self.assertIs(True, books._is_disk_full_error(eq_errno))

        eq_win = _make_winerror_oserror(_IntCode(112), err=None)
        self.assertIs(True, books._is_disk_full_error(eq_win))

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


class JsRule18CurlyEnforcementTests(unittest.TestCase):
    """#3422: Enforce CLAUDE Rule 18 (braces on if/else/for/while) across app/static/js/*.js."""

    def test_all_frontend_js_files_enforce_rule_18_braces(self):
        js_files = sorted(JS_DIR.glob('*.js'))
        names = {path.name for path in js_files}
        self.assertGreater(len(js_files), 0)
        for required in (
                'app-sound-assets.js',
                'app-translated-edition.js',
                'app-scripts.js',
                'app-reports.js'):
            self.assertIn(required, names)

        violations = []
        for path in js_files:
            source = path.read_text(encoding='utf-8')
            for line, keyword in find_unbraced_control_flow(source):
                violations.append(f'{path.name}:{line} ({keyword})')
        html = INDEX_HTML.read_text(encoding='utf-8')
        for idx, match in enumerate(_INLINE_SCRIPT_RE.finditer(html), start=1):
            body = match.group(1)
            if not body.strip():
                continue
            for line, keyword in find_unbraced_control_flow(body):
                violations.append(f'index.html#<script {idx}>:{line} ({keyword})')
        self.assertEqual(
            [],
            violations,
            'Rule 18 violation: unbraced JS control-flow body:\n' + '\n'.join(violations),
        )

    def test_checker_rejects_unbraced_control_flow_bodies(self):
        bad_cases = [
            ('single_line_if', 'if (x) return;', [(1, 'if')]),
            ('multiline_if', 'if (x)\n  return;', [(1, 'if')]),
            ('unbraced_else', 'if (x) { a(); } else return;', [(1, 'else')]),
            ('unbraced_for', 'for (const a of b) f(a);', [(1, 'for')]),
            ('unbraced_for_await', 'async function g(b) { for await (const a of b) f(a); }', [(1, 'for')]),
            ('unbraced_while', 'while (x) step();', [(1, 'while')]),
            ('while_after_do_while', 'do { step(); } while (a); while (b) step();', [(1, 'while')]),
            ('unbraced_in_template_expr', 'const s = `${(() => { if (x) return 1; })()}`;', [(1, 'if')]),
            ('unbraced_regex_body', 'if (x) /abc/.test(y);', [(1, 'if')]),
            ('unbraced_regex_with_if_inside', 'if (x) /if (y) z/.test(a);', [(1, 'if')]),
            ('unbraced_else_if_tail', 'if (a) { b(); } else if (c) d();', [(1, 'if')]),
            ('unbraced_do_semicolon', 'do step(); while (cond);', [(1, 'do')]),
            ('unbraced_do_at_eof', 'do step(); while (cond)', [(1, 'do')]),
            ('unbraced_do_before_block', 'do foo(); while (cond)\n{ bar(); }', [(1, 'do')]),
            ('nested_unbraced_do', 'do do step(); while (a); while (b);', [(1, 'do'), (1, 'do')]),
            ('unbraced_do_then_while', 'do step(); while (a)\nwhile (b) step();', [(1, 'do'), (2, 'while')]),
            ('same_line_paren_division_then_if', 'const n = (a + b) / 2; if (n > 1) return n;', [(1, 'if')]),
            ('same_line_call_division_then_if', 'const x = fn(a) / 2; if (bad) fail();', [(1, 'if')]),
            ('prop_in_division_then_if', 'const x = obj.in / 2; if (c) d();', [(1, 'if')]),
            ('prop_return_division_then_if', 'const x = obj.return / 2; if (c) d();', [(1, 'if')]),
            ('prop_typeof_division_then_if', 'const x = obj.typeof / 2; if (c) d();', [(1, 'if')]),
            ('optional_prop_in_division_then_if', 'const x = obj?.in / 2; if (c) d();', [(1, 'if')]),
            ('prop_if_call_division_then_if', 'const x = obj.if(a) / 2; if (c) d();', [(1, 'if')]),
            ('private_prop_division_then_if', 'class C { #return = 1; f() { const n = this.#return / 2; if (n) d(); } }', [(1, 'if')]),
            ('object_expr_division_then_for', 'const a = {n: 1} / 2; for (const b of c) d(b);', [(1, 'for')]),
            ('fn_expr_division_then_if', 'const x = function() { return 4; } / 2; if (c) d();', [(1, 'if')]),
            ('class_expr_division_then_if', 'const a = class {} / 2; const s = "a/b";\nif (x) y();\nconst t = "a";', [(2, 'if')]),
            ('contextual_of_division_then_if', 'const of = 10; const x = of / 2; if (c) d();', [(1, 'if')]),
            ('contextual_await_division_then_while', 'const await = 6; const a = await / 2; while (c) d();', [(1, 'while')]),
            (
                'prop_division_no_multiline_quote_desync',
                'const x = obj.in / 2; const s = "a/b";\nif (c) d();\nif (e) f();\nconst t = "ok";',
                [(2, 'if'), (3, 'if')],
            ),
        ]
        for label, snippet, expected in bad_cases:
            with self.subTest(case=label):
                self.assertEqual(expected, find_unbraced_control_flow(snippet))

    def test_checker_allows_valid_braced_and_non_control_flow_syntax(self):
        good_cases = [
            ('braced_if_else_if_else', 'if (a) { x(); } else if (b) { y(); } else { z(); }'),
            ('do_while', 'do { step(); } while (running);'),
            ('nested_do_while', 'do { if (a) { do { b(); } while (c); } } while (d);'),
            ('line_comment', '// if (x) return;\n// for (const a of b) f(a);\n'),
            ('block_comment', '/* if (x) return;\n else return;\n while (y) step(); */'),
            ('single_quoted_string', "const s = 'if (x) return; else return; \\' while (y) step();';"),
            ('double_quoted_string', 'const s = "for (const a of b) f(a); \\" if (x) return;";'),
            ('template_literal', 'const s = `if (x) return; ${a ? 1 : 2} while (y) step();`;'),
            ('nested_template', 'const s = `outer ${`inner if (x) return;`} tail`;'),
            ('regex_literal', 'const r = /if (x) return;/g; const r2 = /[/*]/;'),
            ('regex_after_division_slash', 'const x = 10 / /if (a) b/.source.length;'),
            ('regex_after_arrow', 'const match = value => /if (x) y/.test(value);'),
            ('regex_after_spread', 'const items = [.../if (x) y/.source];'),
            ('regex_in_for_of', 'for (const n of /if (x) y/.source) { f(n); }'),
            ('regex_after_async_await', 'async function f() { return await /if (x) y/.source; }'),
            ('division_not_regex', 'const n = (a + b) / 2;\nif (n > 1) { return n; }'),
            ('property_access', 'obj.if(x); obj?.for(y); obj.while(z); const e = obj.else;'),
            ('object_keys', 'const o = { if: 1, else: 2, for: 3, while: 4, do: 5 };'),
            ('object_and_class_methods', 'const a = { do() { return 1; }, else() { return 2; } }; class C { do() {} else() {} get else() { return 1; } #if(x) {} f() { this.#if(1); } }'),
            ('braced_for_await', 'async function g(b) { for await (const a of b) { f(a); } }'),
        ]
        for label, snippet in good_cases:
            with self.subTest(case=label):
                self.assertEqual([], find_unbraced_control_flow(snippet))


if __name__ == '__main__':
    unittest.main()
