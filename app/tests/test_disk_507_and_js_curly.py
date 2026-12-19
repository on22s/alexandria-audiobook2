"""Tests for #3442 (HTTP 507 on disk-full book faults) and #3422 (Rule 18 JS braces)."""
import errno
from html.parser import HTMLParser
from pathlib import Path
import sys
import tempfile
import unicodedata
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

JS_DIR = Path(__file__).resolve().parent.parent / 'static' / 'js'
INDEX_HTML = Path(__file__).resolve().parent.parent / 'static' / 'index.html'

_REGEX_PREV_KEYWORDS = frozenset({
    'return', 'case', 'throw', 'in', 'typeof', 'void', 'delete',
    'new', 'instanceof', 'else', 'do',
})
_REGEX_PREV_PUNCT = frozenset(list('(,=[!&|?{};:+-*/%~^<>') + ['...', '=>', '??'])
_EXPR_PREV_PUNCT = frozenset(list('(,=[!&|?:+-*/%~^<>') + ['...', '=>', '??'])
_EXPR_PREV_KEYWORDS = frozenset({
    'return', 'throw', 'in', 'typeof', 'void', 'delete',
    'new', 'instanceof',
})
_COND_KEYWORDS = frozenset({'if', 'for', 'while', 'with'})
_MEMBER_SCOPES = frozenset({'obj', 'class_expr', 'class_stmt'})
_JS_SCRIPT_MIME_TYPES = frozenset({
    '',
    'text/javascript',
    'application/javascript',
    'text/ecmascript',
    'application/ecmascript',
    'text/jscript',
    'text/livescript',
    'text/javascript1.0',
    'text/javascript1.1',
    'text/javascript1.2',
    'text/javascript1.3',
    'text/javascript1.4',
    'text/javascript1.5',
    'text/x-javascript',
    'application/x-javascript',
    'text/x-ecmascript',
    'application/x-ecmascript',
})


def _advance_line_terminator(source, i, n):
    """Return index after an ECMAScript LineTerminator at source[i], or None."""
    ch = source[i]
    if ch == '\r':
        return i + 2 if i + 1 < n and source[i + 1] == '\n' else i + 1
    if ch in ('\n', '\u2028', '\u2029'):
        return i + 1
    return None


def _is_js_whitespace(ch):
    """Return True for ECMAScript WhiteSpace (including Zs, NBSP, BOM)."""
    return ch in ' \t\v\f\u00a0\ufeff' or unicodedata.category(ch) == 'Zs'


class _InlineScriptExtractor(HTMLParser):
    """Spec-aware HTMLParser extractor for executable inline <script> blocks."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.scripts = []
        self._active_mode = None
        self._chunks = []
        self._start_line = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() != 'script':
            return
        attr_map = {}
        for key, value in attrs:
            key_lower = key.lower()
            if key_lower not in attr_map:
                attr_map[key_lower] = '' if value is None else value
        if 'src' in attr_map:
            self._active_mode = None
            return
        raw_type = attr_map.get('type', '').strip().lower()
        mime = raw_type.split(';', 1)[0].strip()
        if mime == 'module':
            self._active_mode = 'module'
        elif mime in _JS_SCRIPT_MIME_TYPES:
            self._active_mode = 'script'
        else:
            self._active_mode = None
            return
        self._chunks = []
        self._start_line = None

    def handle_data(self, data):
        if self._active_mode is None:
            return
        if self._start_line is None:
            self._start_line = self.getpos()[0]
        self._chunks.append(data)

    def handle_endtag(self, tag):
        if tag.lower() != 'script':
            return
        if self._active_mode is not None:
            body = ''.join(self._chunks)
            if body.strip():
                start_line = self._start_line if self._start_line is not None else self.getpos()[0]
                self.scripts.append((start_line, body, self._active_mode))
        self._active_mode = None
        self._chunks = []
        self._start_line = None


def extract_inline_scripts(html):
    """Return [(start_line, body, source_type), ...] for executable inline <script> blocks."""
    parser = _InlineScriptExtractor()
    parser.feed(html)
    parser.close()
    return parser.scripts


class _LexFrame:
    """Per-delimiter state for grammar-aware JS lexing."""

    __slots__ = (
        'kind',
        'ternary_depth',
        'has_semi',
        'has_of_or_in',
        'pending_header',
        'pending_async',
        'pending_async_in_expr',
        'pending_gen',
        'fn_scope',
    )

    def __init__(self, kind, fn_scope=False):
        self.kind = kind
        self.ternary_depth = 0
        self.has_semi = False
        self.has_of_or_in = False
        self.pending_header = None
        self.pending_async = False
        self.pending_async_in_expr = False
        self.pending_gen = False
        self.fn_scope = fn_scope


def _scan_template_tail(source, start, line, tokens, frame_stack):
    """Continue scanning a template literal after opening ` or interpolation }."""
    n = len(source)
    i = start
    start_line = line
    while i < n:
        c = source[i]
        if c == '\\':
            if i + 1 < n:
                after_nl = _advance_line_terminator(source, i + 1, n)
                if after_nl is not None:
                    line += 1
                    i = after_nl
                    continue
            i += 2
            continue
        after_nl = _advance_line_terminator(source, i, n)
        if after_nl is not None:
            line += 1
            i = after_nl
            continue
        if c == '`':
            i += 1
            tokens.append(('literal', '`', start_line, None))
            return i, line, ('literal', '`', False)
        if c == '$' and i + 1 < n and source[i + 1] == '{':
            tokens.append(('punct', '${', line, None))
            frame_stack.append(_LexFrame('template'))
            return i + 2, line, ('punct', '{', False)
        i += 1
    return i, line, ('literal', '`', False)


def _tokenize_js_with_meta(source, source_type='script'):
    """Tokenize JS source into (kind, value, line, brace_kind) tuples."""
    if source_type not in ('script', 'module'):
        raise ValueError(f'Unsupported JS source_type: {source_type!r}')

    tokens = []
    n = len(source)
    i = 0
    line = 1
    frame_stack = [_LexFrame('root')]
    fn_scope_stack = [('root', source_type == 'module', False, 0)]
    prev_kind = None
    prev_val = None
    prev_closed_cond = False
    prev_closed_expr_brace = False
    prev_is_prop = False
    prev_is_contextual_op = False
    prev_colon_is_expr = False

    def _pop_concise_arrows(min_depth):
        while len(fn_scope_stack) > 1 and fn_scope_stack[-1][0] == 'arrow_expr' and fn_scope_stack[-1][3] >= min_depth:
            fn_scope_stack.pop()

    def _in_expr_position():
        if prev_kind == 'punct':
            if prev_val == ':':
                return prev_colon_is_expr
            return prev_val in _EXPR_PREV_PUNCT
        if prev_kind == 'word' and not prev_is_prop:
            if prev_val == 'async':
                return frame_stack[-1].pending_async_in_expr
            if prev_is_contextual_op:
                return True
            return prev_val in _EXPR_PREV_KEYWORDS
        return False

    def _can_start_regex():
        if prev_kind is None:
            return True
        if prev_kind == 'word':
            if prev_is_prop:
                return False
            if prev_is_contextual_op:
                return True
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
        after_nl = _advance_line_terminator(source, i, n)
        if after_nl is not None:
            line += 1
            i = after_nl
            continue
        ch = source[i]
        if _is_js_whitespace(ch):
            i += 1
            continue
        if ch == '/' and i + 1 < n and source[i + 1] == '/':
            i += 2
            while i < n and _advance_line_terminator(source, i, n) is None:
                i += 1
            continue
        if ch == '/' and i + 1 < n and source[i + 1] == '*':
            i += 2
            while i + 1 < n and not (source[i] == '*' and source[i + 1] == '/'):
                after_nl = _advance_line_terminator(source, i, n)
                if after_nl is not None:
                    line += 1
                    i = after_nl
                else:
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
                    if i + 1 < n:
                        after_nl = _advance_line_terminator(source, i + 1, n)
                        if after_nl is not None:
                            line += 1
                            i = after_nl
                            continue
                    i += 2
                    continue
                after_nl = _advance_line_terminator(source, i, n)
                if after_nl is not None:
                    line += 1
                    i = after_nl
                    continue
                if c == quote:
                    i += 1
                    break
                i += 1
            tokens.append(('literal', quote, start_line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace = ('literal', quote, False, False)
            prev_is_prop = False
            prev_is_contextual_op = False
            prev_colon_is_expr = False
            continue
        if ch == '`':
            i, line, (prev_kind, prev_val, prev_closed_cond) = _scan_template_tail(
                source, i + 1, line, tokens, frame_stack)
            prev_closed_expr_brace = False
            prev_is_prop = False
            prev_is_contextual_op = False
            prev_colon_is_expr = False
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
                after_nl = _advance_line_terminator(source, i, n)
                if after_nl is not None:
                    line += 1
                    i = after_nl
                    break
                i += 1
            tokens.append(('literal', '/', start_line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace = ('literal', '/', False, False)
            prev_is_prop = False
            prev_is_contextual_op = False
            prev_colon_is_expr = False
            continue
        if ch.isalpha() or ch in ('_', '$') or (ch == '\\' and i + 1 < n and source[i + 1] == 'u'):
            start = i
            if ch == '\\':
                i += 2
            else:
                i += 1
            while i < n:
                c = source[i]
                if c.isalnum() or c in ('_', '$'):
                    i += 1
                elif c == '\\' and i + 1 < n and source[i + 1] == 'u':
                    i += 2
                elif c == '{' and source[start:i].endswith('\\u'):
                    end_brace = source.find('}', i + 1)
                    if end_brace == -1:
                        break
                    i = end_brace + 1
                else:
                    break
            word = source[start:i]
            cur_frame = frame_stack[-1]
            is_prop = prev_kind == 'punct' and prev_val in ('.', '?.', '#')
            is_contextual_op = False
            if not is_prop:
                if word == 'async':
                    cur_frame.pending_async = True
                    cur_frame.pending_async_in_expr = _in_expr_position()
                elif word == 'function':
                    in_expr = _in_expr_position()
                    cur_frame.pending_header = {
                        'kind': 'fn_expr' if in_expr else 'fn_stmt',
                        'is_async': cur_frame.pending_async,
                        'is_gen': False,
                    }
                    cur_frame.pending_async = False
                elif word == 'class':
                    in_expr = _in_expr_position()
                    cur_frame.pending_header = {
                        'kind': 'class_expr' if in_expr else 'class_stmt',
                        'is_async': False,
                        'is_gen': False,
                    }
                    cur_frame.pending_async = False
                elif word == 'await':
                    is_contextual_op = fn_scope_stack[-1][1]
                elif word == 'yield':
                    is_contextual_op = fn_scope_stack[-1][2]
                elif word == 'of':
                    if (
                        cur_frame.kind == 'paren_for'
                        and not cur_frame.has_semi
                        and not cur_frame.has_of_or_in
                        and (
                            (prev_kind == 'word' and (prev_is_prop or prev_val not in ('var', 'let', 'const')))
                            or (prev_kind == 'punct' and prev_val in (']', '}'))
                        )
                    ):
                        is_contextual_op = True
                        cur_frame.has_of_or_in = True
                elif word == 'in' and cur_frame.kind == 'paren_for' and not cur_frame.has_semi:
                    cur_frame.has_of_or_in = True
            tokens.append(('word', word, line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace = ('word', word, False, False)
            prev_is_prop = is_prop
            prev_is_contextual_op = is_contextual_op
            prev_colon_is_expr = False
            continue
        if ch.isdigit():
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] in ('_', '.')):
                i += 1
            tokens.append(('literal', source[start:i], line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace = ('literal', '0', False, False)
            prev_is_prop = False
            prev_is_contextual_op = False
            prev_colon_is_expr = False
            continue
        if ch == '}' and frame_stack[-1].kind == 'template':
            _pop_concise_arrows(len(frame_stack))
            frame_stack.pop()
            tokens.append(('punct', '}$', line, None))
            i, line, (prev_kind, prev_val, prev_closed_cond) = _scan_template_tail(
                source, i + 1, line, tokens, frame_stack)
            prev_closed_expr_brace = False
            prev_is_prop = False
            prev_is_contextual_op = False
            prev_colon_is_expr = False
            continue

        if source[i:i + 3] == '...':
            tokens.append(('punct', '...', line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace = ('punct', '...', False, False)
            prev_is_prop = False
            prev_is_contextual_op = False
            prev_colon_is_expr = False
            i += 3
            continue

        two = source[i:i + 2]
        if two in ('=>', '++', '--', '??') or (
                two == '?.' and (i + 2 >= n or not source[i + 2].isdigit())):
            if two == '=>':
                cur_frame = frame_stack[-1]
                is_async_arrow = cur_frame.pending_async
                cur_frame.pending_async = False
                fn_scope_stack.append(('arrow_expr', is_async_arrow, False, len(frame_stack)))
            tokens.append(('punct', two, line, None))
            prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace = ('punct', two, False, False)
            prev_is_prop = False
            prev_is_contextual_op = False
            prev_colon_is_expr = False
            i += 2
            continue

        cur_frame = frame_stack[-1]
        closed_cond = False
        closed_expr_brace = False
        brace_kind = None
        colon_is_expr = False

        if ch == '(':
            if cur_frame.kind in _MEMBER_SCOPES:
                if prev_kind == 'word' and prev_val == 'async' and not cur_frame.pending_async_in_expr:
                    cur_frame.pending_async = False
                paren_kind = 'paren_expr'
            elif prev_kind == 'word' and not prev_is_prop and prev_val == 'for':
                paren_kind = 'paren_for'
            elif (
                prev_kind == 'word' and not prev_is_prop and prev_val == 'await'
                and len(tokens) >= 2 and tokens[-2][:2] == ('word', 'for')
            ):
                paren_kind = 'paren_for'
            elif prev_kind == 'word' and not prev_is_prop and prev_val in _COND_KEYWORDS:
                paren_kind = 'paren_cond'
            else:
                paren_kind = 'paren_expr'
            frame_stack.append(_LexFrame(paren_kind))
        elif ch == ')':
            _pop_concise_arrows(len(frame_stack))
            closed_frame = frame_stack.pop() if len(frame_stack) > 1 else _LexFrame('paren_expr')
            closed_cond = closed_frame.kind in ('paren_for', 'paren_cond')
        elif ch == '[':
            frame_stack.append(_LexFrame('bracket'))
        elif ch == ']':
            _pop_concise_arrows(len(frame_stack))
            if len(frame_stack) > 1:
                frame_stack.pop()
        elif ch == '{':
            is_fn_scope = False
            is_async_scope = False
            is_gen_scope = False
            if cur_frame.pending_header is not None:
                header = cur_frame.pending_header
                cur_frame.pending_header = None
                brace_kind = header['kind']
                if brace_kind in ('fn_expr', 'fn_stmt'):
                    is_fn_scope = True
                    is_async_scope = header['is_async']
                    is_gen_scope = header['is_gen']
            elif prev_kind == 'punct' and prev_val == '=>':
                brace_kind = 'block'
                is_fn_scope = True
                if len(fn_scope_stack) > 1 and fn_scope_stack[-1][0] == 'arrow_expr':
                    _, is_async_scope, is_gen_scope, _ = fn_scope_stack.pop()
            elif (
                prev_kind == 'punct'
                and prev_val == ')'
                and not prev_closed_cond
                and cur_frame.kind in _MEMBER_SCOPES
            ):
                brace_kind = 'block'
                is_fn_scope = True
                is_async_scope = cur_frame.pending_async
                is_gen_scope = cur_frame.pending_gen
                cur_frame.pending_async = False
                cur_frame.pending_gen = False
            elif _in_expr_position():
                brace_kind = 'obj'
            else:
                brace_kind = 'block'
            new_frame = _LexFrame(brace_kind, fn_scope=is_fn_scope)
            frame_stack.append(new_frame)
            if is_fn_scope:
                fn_scope_stack.append((brace_kind, is_async_scope, is_gen_scope, len(frame_stack)))
        elif ch == '}':
            _pop_concise_arrows(len(frame_stack))
            closed_frame = frame_stack.pop() if len(frame_stack) > 1 else _LexFrame('block')
            if closed_frame.fn_scope and len(fn_scope_stack) > 1:
                fn_scope_stack.pop()
            closed_expr_brace = closed_frame.kind in ('obj', 'fn_expr', 'class_expr')
        elif ch == '?':
            cur_frame.ternary_depth += 1
        elif ch == ':':
            if cur_frame.ternary_depth > 0:
                cur_frame.ternary_depth -= 1
                colon_is_expr = True
            elif cur_frame.kind == 'obj':
                colon_is_expr = True
                cur_frame.pending_async = False
                cur_frame.pending_gen = False
            else:
                colon_is_expr = False
        elif ch == ';':
            _pop_concise_arrows(len(frame_stack))
            cur_frame.ternary_depth = 0
            cur_frame.pending_header = None
            cur_frame.pending_async = False
            cur_frame.pending_gen = False
            if cur_frame.kind == 'paren_for':
                cur_frame.has_semi = True
        elif ch == ',':
            _pop_concise_arrows(len(frame_stack))
            if cur_frame.kind in _MEMBER_SCOPES:
                cur_frame.pending_async = False
                cur_frame.pending_gen = False
        elif ch == '=':
            if cur_frame.kind in _MEMBER_SCOPES:
                cur_frame.pending_async = False
                cur_frame.pending_gen = False
        elif ch == '*':
            if (
                cur_frame.pending_header is not None
                and cur_frame.pending_header['kind'] in ('fn_expr', 'fn_stmt')
            ):
                cur_frame.pending_header['is_gen'] = True
            elif cur_frame.kind in _MEMBER_SCOPES and prev_val not in ('=', ':'):
                cur_frame.pending_gen = True

        tokens.append(('punct', ch, line, brace_kind))
        prev_kind, prev_val, prev_closed_cond, prev_closed_expr_brace = (
            'punct', ch, closed_cond, closed_expr_brace,
        )
        prev_is_prop = False
        prev_is_contextual_op = False
        prev_colon_is_expr = colon_is_expr
        i += 1

    return tokens


def tokenize_js(source, source_type='script'):
    """Tokenize JS source into (kind, value, line) tuples, ignoring comments and literal bodies."""
    return [(kind, val, line) for kind, val, line, _ in _tokenize_js_with_meta(source, source_type=source_type)]


def _skip_balanced(tokens, start_idx, open_val, close_val):
    """Return index immediately after matching close_val starting at open_val."""
    n = len(tokens)
    if start_idx >= n or tokens[start_idx][:2] != ('punct', open_val):
        return start_idx
    depth = 1
    j = start_idx + 1
    while j < n and depth > 0:
        if tokens[j][:2] == ('punct', open_val):
            depth += 1
        elif tokens[j][:2] == ('punct', close_val):
            depth -= 1
        j += 1
    return j


def _skip_statement(tokens, idx):
    """Return index of the first token after the JS statement starting at idx."""
    n = len(tokens)
    if idx >= n:
        return n
    kind, val, start_line, _ = tokens[idx]
    if kind == 'punct':
        if val == ';':
            return idx + 1
        if val == '{':
            return _skip_balanced(tokens, idx, '{', '}')
    elif kind == 'word':
        if idx + 1 < n and tokens[idx + 1][:2] == ('punct', ':'):
            return _skip_statement(tokens, idx + 2)
        if val == 'if':
            j = _skip_balanced(tokens, idx + 1, '(', ')')
            j = _skip_statement(tokens, j)
            if j < n and tokens[j][:2] == ('word', 'else'):
                j = _skip_statement(tokens, j + 1)
            return j
        if val == 'for':
            j = idx + 1
            if j < n and tokens[j][:2] == ('word', 'await'):
                j += 1
            j = _skip_balanced(tokens, j, '(', ')')
            return _skip_statement(tokens, j)
        if val in ('while', 'with'):
            j = _skip_balanced(tokens, idx + 1, '(', ')')
            return _skip_statement(tokens, j)
        if val == 'do':
            j = _skip_statement(tokens, idx + 1)
            if j < n and tokens[j][:2] == ('word', 'while'):
                j = _skip_balanced(tokens, j + 1, '(', ')')
                if j < n and tokens[j][:2] == ('punct', ';'):
                    j += 1
            return j
        if val == 'switch':
            j = _skip_balanced(tokens, idx + 1, '(', ')')
            return _skip_balanced(tokens, j, '{', '}')
        if val == 'try':
            j = _skip_balanced(tokens, idx + 1, '{', '}')
            if j < n and tokens[j][:2] == ('word', 'catch'):
                j += 1
                if j < n and tokens[j][:2] == ('punct', '('):
                    j = _skip_balanced(tokens, j, '(', ')')
                j = _skip_balanced(tokens, j, '{', '}')
            if j < n and tokens[j][:2] == ('word', 'finally'):
                j = _skip_balanced(tokens, j + 1, '{', '}')
            return j
        if val in ('function', 'class') or (
            val == 'async' and idx + 1 < n and tokens[idx + 1][:2] == ('word', 'function')
        ):
            j = idx + 1
            paren_d = 0
            bracket_d = 0
            while j < n:
                tk, tv = tokens[j][:2]
                if tk == 'punct':
                    if tv == '(':
                        paren_d += 1
                    elif tv == ')':
                        paren_d = max(0, paren_d - 1)
                    elif tv == '[':
                        bracket_d += 1
                    elif tv == ']':
                        bracket_d = max(0, bracket_d - 1)
                    elif tv == '{' and paren_d == 0 and bracket_d == 0:
                        return _skip_balanced(tokens, j, '{', '}')
                j += 1
            return j

    # Simple statement terminated by ';', '}', or ASI before 'while'/'else' at depth 0
    j = idx
    paren_d = 0
    bracket_d = 0
    brace_d = 0
    tmpl_d = 0
    while j < n:
        tk, tv, tline, _ = tokens[j]
        at_top = paren_d == 0 and bracket_d == 0 and brace_d == 0 and tmpl_d == 0
        if at_top and j > idx:
            if tk == 'punct' and tv == '}':
                return j
            prev_tok = tokens[j - 1]
            prev_is_member_op = prev_tok[0] == 'punct' and prev_tok[1] in ('.', '?.', '#')
            if tk == 'word' and tv in ('while', 'else') and not prev_is_member_op:
                return j
            if kind == 'word' and val in ('break', 'continue', 'debugger') and tline > start_line:
                return j
        if tk == 'punct':
            if tv == ';' and at_top:
                return j + 1
            if tv == '(':
                paren_d += 1
            elif tv == ')':
                paren_d = max(0, paren_d - 1)
            elif tv == '[':
                bracket_d += 1
            elif tv == ']':
                bracket_d = max(0, bracket_d - 1)
            elif tv == '{':
                brace_d += 1
            elif tv == '}':
                brace_d = max(0, brace_d - 1)
            elif tv == '${':
                tmpl_d += 1
            elif tv == '}$':
                tmpl_d = max(0, tmpl_d - 1)
        j += 1
    return j


def find_unbraced_control_flow(source, source_type='script'):
    """Return [(line, keyword), ...] for unbraced if/else/for/while/do bodies (Rule 18)."""
    tokens = _tokenize_js_with_meta(source, source_type=source_type)
    violations = []
    n = len(tokens)
    scope_stack = []
    do_tail_while_indices = set()

    i = 0
    while i < n:
        kind, val, line, brace_kind = tokens[i]
        prev = tokens[i - 1] if i > 0 else None
        nxt = tokens[i + 1] if i + 1 < n else None

        if kind == 'punct' and val == '{':
            scope_stack.append(brace_kind or 'block')
            i += 1
            continue
        if kind == 'punct' and val == '}':
            if scope_stack:
                scope_stack.pop()
            i += 1
            continue

        is_prop = prev is not None and prev[0] == 'punct' and prev[1] in ('.', '?.', '#')
        in_member_scope = bool(scope_stack and scope_stack[-1] in _MEMBER_SCOPES)

        if kind == 'word' and not is_prop and not in_member_scope:
            if val == 'do':
                if nxt is not None and nxt[:2] != ('punct', '{'):
                    violations.append((line, 'do'))
                after_body = _skip_statement(tokens, i + 1)
                if after_body < n and tokens[after_body][:2] == ('word', 'while'):
                    do_tail_while_indices.add(after_body)
                i += 1
                continue

            if val == 'while' and i in do_tail_while_indices:
                i += 1
                continue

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
                    after_cond = _skip_balanced(tokens, j, '(', ')')
                    if after_cond < n and tokens[after_cond][:2] != ('punct', '{'):
                        violations.append((line, val))
                i += 1
                continue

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
        for idx, (start_line, body, source_type) in enumerate(extract_inline_scripts(html), start=1):
            for line, keyword in find_unbraced_control_flow(body, source_type=source_type):
                html_line = start_line - 1 + line
                violations.append(f'index.html#<script {idx}>:{html_line} ({keyword})')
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
            ('unbraced_for_await_regex_body', 'async function g(b) { for await (const a of b) /if (x) y/.test(a); }', [(1, 'for')]),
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
            ('do_labeled_while_body', 'do tag:\nwhile (a) x();\nwhile (b);', [(1, 'do'), (2, 'while')]),
            ('do_if_while_body', 'do if (a)\nwhile (b) x();\nwhile (c);', [(1, 'do'), (1, 'if'), (2, 'while')]),
            ('do_if_braced_while_body', 'do if (a)\nwhile (b) { x(); }\nwhile (c);', [(1, 'do'), (1, 'if')]),
            ('do_for_while_body', 'do for (;;)\nwhile (a) x();\nwhile (b);', [(1, 'do'), (1, 'for'), (2, 'while')]),
            ('do_condition_nested_if', 'do { f(); } while ((() => {\nif (x) y();\n})());', [(2, 'if')]),
            ('do_dangling_else_nested_do', 'do if (a) do x(); while (b); else y(); while (c);', [(1, 'do'), (1, 'if'), (1, 'do'), (1, 'else')]),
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
            ('fn_default_obj_division_then_if', 'const f = function (x = {}) {} / 2; if (x) y();', [(1, 'if')]),
            ('fn_default_obj_slash_string', 'const f = function (x = {p: "/"}) {} / 2; if (x) y();', [(1, 'if')]),
            ('class_expr_division_then_if', 'const a = class {} / 2; const s = "a/b";\nif (x) y();\nconst t = "a";', [(2, 'if')]),
            ('class_heritage_obj_division_then_if', 'const C = class extends f({}) {} / 2; if (x) y();', [(1, 'if')]),
            ('long_ternary_obj_division_then_if', 'const C = x ? f(a,b,c,d,e,f,g,h,i,j,k,l,m) : {} / 2; if (x) y();', [(1, 'if')]),
            ('contextual_of_division_then_if', 'const of = 10; const x = of / 2; if (c) d();', [(1, 'if')]),
            ('asi_of_outside_for_division', 'const of = 10; let a = b\nof / 2; if (c) d();', [(2, 'if')]),
            ('classic_for_of_identifier_division', 'for (let of = 10; of / 2; of--) x();', [(1, 'for')]),
            ('for_of_identifier_iterable_division', 'for (const x of of / 2) y();', [(1, 'for')]),
            ('contextual_await_division_then_while', 'const await = 6; const a = await / 2; while (c) d();', [(1, 'while')]),
            ('sync_fn_inside_async_await_division', 'const f = async () => { function g(await) { const n = await / 2; if (n) y(); } };', [(1, 'if')]),
            ('contextual_yield_division_then_while', 'const yield = 6; const k = yield / 2; while (k) x();', [(1, 'while')]),
            ('keyword_method_bodies_still_checked', 'const o = { get if() { if (x) y(); return 1; }, async do() { while (x) y(); } };', [(1, 'if'), (1, 'while')]),
            ('class_field_init_and_static_block_checked', 'class X { f = () => { if (a) b(); }; static { while (c) d(); } }', [(1, 'if'), (1, 'while')]),
            ('unicode_line_sep_ends_comment', '// old comment\u2028if (x) y();', [(2, 'if')]),
            ('unicode_para_sep_ends_comment', '// old comment\u2029while (x) y();', [(2, 'while')]),
            ('cr_ends_comment', '// old comment\rif (x) y();', [(2, 'if')]),
            (
                'prop_division_no_multiline_quote_desync',
                'const x = obj.in / 2; const s = "a/b";\nif (c) d();\nif (e) f();\nconst t = "ok";',
                [(2, 'if'), (3, 'if')],
            ),
        ]
        for label, snippet, expected in bad_cases:
            with self.subTest(case=label):
                self.assertEqual(expected, find_unbraced_control_flow(snippet))

        # Inline HTML extraction & full gate enforcement on lowercase, mixed-case, quoted-attr, and spaced end tags
        html_bad_cases = [
            ('plain_inline', '<script>\nif (x) y();\n</script>', [(2, 'if')]),
            ('mixed_case_inline', '<ScRiPt>if (a) {}</ScRiPt><script>while (x) y();</script>', [(1, 'while')]),
            ('quoted_gt_attr', '<script data-note=">">if (x) y();</script>', [(1, 'if')]),
            ('spaced_close_tag', '<div>\n</div>\n<script>\nwhile (x) y();\n</script >', [(4, 'while')]),
        ]
        for label, html_doc, expected in html_bad_cases:
            with self.subTest(html_case=label):
                found = [
                    (start_line - 1 + line, kw)
                    for start_line, body, mode in extract_inline_scripts(html_doc)
                    for line, kw in find_unbraced_control_flow(body, source_type=mode)
                ]
                self.assertEqual(expected, found)

        # Verify the actual file-reading gate catches an inline violation via INDEX_HTML
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_html = Path(tmpdir) / 'index.html'
            bad_html.write_text('<html><body>\n<script>\nif (x) y();\n</script>\n</body></html>', encoding='utf-8')
            with patch.object(sys.modules[__name__], 'INDEX_HTML', bad_html):
                with self.assertRaises(AssertionError) as ctx:
                    self.test_all_frontend_js_files_enforce_rule_18_braces()
            self.assertIn('index.html#<script 1>:3 (if)', str(ctx.exception))

    def test_checker_allows_valid_braced_and_non_control_flow_syntax(self):
        good_cases = [
            ('braced_if_else_if_else', 'if (a) { x(); } else if (b) { y(); } else { z(); }', 'script'),
            ('do_while', 'do { step(); } while (running);', 'script'),
            ('nested_do_while', 'do { if (a) { do { b(); } while (c); } } while (d);', 'script'),
            ('line_comment', '// if (x) return;\n// for (const a of b) f(a);\n', 'script'),
            ('block_comment', '/* if (x) return;\n else return;\n while (y) step(); */', 'script'),
            ('single_quoted_string', "const s = 'if (x) return; else return; \\' while (y) step();';", 'script'),
            ('double_quoted_string', 'const s = "for (const a of b) f(a); \\" if (x) return;";', 'script'),
            ('template_literal', 'const s = `if (x) return; ${a ? 1 : 2} while (y) step();`;', 'script'),
            ('nested_template', 'const s = `outer ${`inner if (x) return;`} tail`;', 'script'),
            ('regex_literal', 'const r = /if (x) return;/g; const r2 = /[/*]/;', 'script'),
            ('regex_after_division_slash', 'const x = 10 / /if (a) b/.source.length;', 'script'),
            ('regex_after_statement_block', 'if (a) { b(); } /if (x) y/.test(s);', 'script'),
            ('regex_after_try_finally_block', 'try {} finally {} /while (x) y/.test(s);', 'script'),
            ('regex_after_labeled_block', 'mark: {} /do if (x) y/.test(s);', 'script'),
            ('regex_after_switch_default_after_ternary', 'const a = x ? 1 : 2; switch (n) { default: {} /if (x) y/.test(s); }', 'script'),
            ('regex_after_arrow', 'const match = value => /if (x) y/.test(value);', 'script'),
            ('regex_after_concise_async_arrow_await', 'const f = async x => await /if (x) y/.test(x);', 'script'),
            ('regex_after_async_keyword_method_await', 'const o = { async if() { await /if (x) y/.test(s); } };', 'script'),
            ('regex_after_static_async_gen_method', 'class A { static async *else() { yield await /if (x) y/.source; } }', 'script'),
            ('regex_after_spread', 'const items = [.../if (x) y/.source];', 'script'),
            ('regex_in_for_of', 'for (const n of /if (x) y/.source) { f(n); }', 'script'),
            ('regex_in_for_of_loop_var_named_of', 'for (let of of /if (x) y/.source) { f(of); }', 'script'),
            ('regex_after_async_await', 'async function f() { return await /if (x) y/.source; }', 'script'),
            ('regex_after_top_level_module_await', 'await /if (x) y/.test(s);', 'module'),
            ('regex_after_export_default_class', 'export default class {} /if (x) y/.test(s);', 'module'),
            ('division_not_regex', 'const n = (a + b) / 2;\nif (n > 1) { return n; }', 'script'),
            ('property_access', 'obj.if(x); obj?.for(y); obj.while(z); const e = obj.else;', 'script'),
            ('object_keys', 'const o = { if: 1, else: 2, for: 3, while: 4, do: 5 };', 'script'),
            ('object_and_class_methods', 'const a = { do() { return 1; }, else() { return 2; } }; class C { do() {} else() {} get else() { return 1; } #if(x) {} f() { this.#if(1); } }', 'script'),
            ('class_public_and_static_fields', 'class X { do = 1; else = 2; if = 3; for; while; static do = 4; static else = 5; }', 'script'),
            ('nbsp_before_block', 'if (x)\u00a0{ y(); }', 'script'),
            ('braced_for_await', 'async function g(b) { for await (const a of b) { f(a); } }', 'script'),
        ]
        for label, snippet, mode in good_cases:
            with self.subTest(case=label):
                self.assertEqual([], find_unbraced_control_flow(snippet, source_type=mode))

        html_good_cases = [
            ('quoted_attr_with_fake_if', '<script data-note=">if (x) y();">if (a) {}</script>'),
            ('commented_out_script', '<!-- <script>if (a) b();</script> --><script>if (a) {}</script>'),
            ('non_js_data_block', '<script type="text/plain">while (x) y();</script>'),
            ('external_src_fallback', '<script src="load.js">if (x) y();</script>'),
            ('module_top_level_await', '<script type="module">await /if (x) y/.test(s);</script>'),
        ]
        for label, html_doc in html_good_cases:
            with self.subTest(html_case=label):
                found = [
                    (start_line - 1 + line, kw)
                    for start_line, body, mode in extract_inline_scripts(html_doc)
                    for line, kw in find_unbraced_control_flow(body, source_type=mode)
                ]
                self.assertEqual([], found)


if __name__ == '__main__':
    unittest.main()
