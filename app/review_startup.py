"""Bounded, content-free lifecycle evidence shared by API and CLI workers."""
from contextvars import ContextVar
from pathlib import Path
import io
import json
import logging
import os
import re
import time
import uuid
import hashlib
import ipaddress
import tokenize
import traceback
import threading
import sys
import functools
from utils import file_lock

from atofe_redaction_patterns import (
    _CONN_CLOSED_BY_RE,
    _COUNT_RESULT,
    _DECADE,
    _LOCK_PREFIX,
    _LOCK_TAIL,
    _LOCK_WAIT,
    _LOG_TOKEN,
    _READABLE_COUNT_NOUNS,
    _TRACEBACK_FILE,
    _WORD_APOSTROPHE,
    _get_host_repeats,
    _get_user_repeats,
)
from atofe_run_info import (
    GIT_TIMEOUT_SECONDS,
    RUN_END_STATES,
    RUN_INFO_SCHEMA,
    RUN_RESUME_STATES,
    _is_credential_free,
    format_run_info,
    format_run_line,
    get_app_version,
    get_provider_mode,
    get_run_info,
    get_safe_model_name,
    get_safe_run_fields,
    get_setup_label,
    get_setup_label_key,
)
from atofe_ssh_redaction import (
    _absorb_escaped_quoted_tails,
    _encode_slot_marker,
    _find_open_curly_quote,
    _get_additive_ssh_and_port_redactions,
    _get_frame_tokens,
    _get_host_status_restorable_slots,
    _get_url_trailing_delimiter,
    _has_odd_trailing_backslashes,
    _is_count_slot,
    _restore_closed_set_words,
    _strip_host_suffix,
)
from atofe_token_folding import (
    redact_known_tokens,
)

__all__ = (
    'CURRENT',
    'ENV_ID',
    'ENV_PATH',
    'GIT_TIMEOUT_SECONDS',
    'MAX_BYTES',
    'RUN_END_STATES',
    'RUN_INFO_SCHEMA',
    'RUN_RESUME_STATES',
    'ReviewStartupTrace',
    'RunRefusal',
    'WORKER_STDIO_ENCODING',
    'bind_current',
    'bind_run_context',
    'emit_diagnostic_log',
    'ensure_stdout_prints_all_text',
    'event',
    'format_run_info',
    'format_run_line',
    'get_app_version',
    'get_exception_evidence',
    'get_exit_code',
    'get_failure_log_path',
    'get_path_free_text',
    'get_path_free_traceback',
    'get_provider_mode',
    'get_refusal_code',
    'get_run_info',
    'get_safe_command_line',
    'get_safe_error',
    'get_safe_file_name',
    'get_safe_load_error',
    'get_safe_model_name',
    'get_safe_run_fields',
    'get_setup_label',
    'get_setup_label_key',
    'install_path_free_excepthook',
    'read_trace',
    'record_failure',
    'record_run_event',
    'record_run_info',
    'record_run_refusal',
    'redact_known_tokens',
    'report_diagnostic_sink_failure',
    'worker_environment',
)

CURRENT: ContextVar['ReviewStartupTrace | None'] = ContextVar('review_startup_trace', default=None)
MAX_BYTES = 256 * 1024
ENV_ID = 'ALEXANDRIA_REVIEW_STARTUP_ID'
ENV_PATH = 'ALEXANDRIA_REVIEW_STARTUP_PATH'
# The codec a child script's stdout pipe speaks. core's launcher passes the
# same constant to Popen, so the writer (worker_environment, below) and the
# reader cannot disagree: a Windows child defaults to the ANSI code page for a
# pipe, and one print() of any other character — U+2770 in a review's diff
# preview, or any CJK text — raised UnicodeEncodeError after the work was
# already done (#2062).
WORKER_STDIO_ENCODING = 'utf-8'
_failure_limits = {}
_failure_limit_lock = threading.Lock()


def report_diagnostic_sink_failure(error):
    try:
        if sys.__stderr__ is not None:
            sys.__stderr__.write('Diagnostic sink failed (' + type(error).__name__[:64] + ')\n')
    except Exception:
        pass


def emit_diagnostic_log(logger, level, message, *args):
    try:
        logging.getLogger(logger).log(level, message, *args)
    except Exception as error:
        report_diagnostic_sink_failure(error)


class ReviewStartupTrace:
    def __init__(self, path, correlation=None):
        self.path = Path(path)
        self.correlation = correlation if correlation and re.fullmatch(r'[a-f0-9]{32}', correlation) else uuid.uuid4().hex
        self.started = time.monotonic()

    def event(self, stage, error=None, **options):
        # Call sites supply static stage labels. Never serialize error messages,
        # paths, commands, configuration, prompt text, names or endpoint URLs.
        if not re.fullmatch(r'[a-z_][a-z0-9_]{0,47}', stage):  # step1_summary (#2729)
            raise ValueError('Invalid review diagnostic stage')
        record = {'id': self.correlation, 'stage': stage, 'time': round(time.time(), 3),
                  'elapsed_ms': round((time.monotonic() - self.started) * 1000), 'pid': os.getpid(), 'parent_pid': os.getppid()}
        if error is not None:
            record['error_type'] = type(error).__name__[:64]
        if options.get('failure'):
            for key in ('task', 'operation', 'expected_type', 'actual_type'):
                value = options.get(key)
                if isinstance(value, str) and re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]{0,63}', value):
                    record[key] = value
            category = options.get('category')
            if isinstance(category, str) and re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_:-]{0,63}', category):
                record['category'] = category
            resource = options.get('resource')
            if resource is not None:
                record['resource_id'] = hashlib.sha256(os.fsencode(resource)).hexdigest()[:16]
            if error is not None:
                include_frames = stage != 'llm_test_failed'
                record.update(get_exception_evidence(error, include_frames=include_frames))
                cause = error if isinstance(error, BaseException) else None
                seen = {id(error)}
                causes = []
                for _index in range(4):
                    if cause is None:
                        break
                    cause = cause.__cause__ or (cause.__context__ if not cause.__suppress_context__ else None)
                    if cause is None or id(cause) in seen:
                        break
                    seen.add(id(cause))
                    causes.append(get_exception_evidence(cause, include_frames=include_frames))
                if causes:
                    record['causes'] = causes
        for key in ('entries', 'batch', 'context_window', 'dedupe', 'force', 'exit_code', 'manual', 'child_pid', 'status_code'):
            if key in options and type(options[key]) in (int, bool):
                record[key] = options[key]
        if isinstance(options.get('run'), dict):
            record['run'] = get_safe_run_fields(options['run'])
        line = json.dumps(record, ensure_ascii=True) + '\n'
        if options.get('failure') and not options.get('mirror'):
            emit_diagnostic_log('AlexandriaDiagnostics', options.get('level', logging.ERROR), '%s', line.rstrip())
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Parent and child both append at launch. Allow for a descheduled writer.
            with file_lock(str(self.path), timeout=2.0):
                if self.path.exists() and self.path.stat().st_size + len(line) > MAX_BYTES:
                    os.replace(self.path, str(self.path) + '.previous')
                with self.path.open('a', encoding='utf-8') as stream:
                    stream.write(line)
        except (OSError, TimeoutError) as persistence_error:
            emit_diagnostic_log(__name__, logging.WARNING, 'Diagnostic trace could not be persisted (%s; %s)',
                                stage, type(persistence_error).__name__)
            if options.get('raise_persistence_error'):
                raise
            return False
        return True

    def call(self, stage, callback, *args, **kwargs):
        token = CURRENT.set(self)
        self.event(stage + '_received')
        try:
            result = callback(*args, **kwargs)
        except BaseException as error:
            self.event(stage + '_failed', error=error)
            raise
        else:
            self.event(stage + '_returned')
            return result
        finally:
            CURRENT.reset(token)


def event(stage, **options):
    trace = CURRENT.get()
    if trace is not None:
        trace.event(stage, **options)


def worker_environment(env):
    """Copy the environment a child script runs with.

    The parent reads the child's stdout pipe as WORKER_STDIO_ENCODING, so the
    child is told to write it in that encoding rather than inheriting the
    console code page (cp1252 on native Windows; #2062). An explicit value in
    `env` is overridden on purpose — agreeing with the reader is the point.

    PYTHONUTF8 does the same for files. Without it, a child on Windows reads our
    UTF-8 files in the ANSI code page when a read names no encoding, and training
    stopped at its first checkpoint (#3806). Processes that the child starts
    inherit both settings; only Python programs act on them.
    """
    trace = CURRENT.get()
    result = dict(os.environ if env is None else env)
    result['PYTHONIOENCODING'] = WORKER_STDIO_ENCODING
    result['PYTHONUTF8'] = '1'
    if trace is not None:
        result.update({ENV_ID: trace.correlation, ENV_PATH: str(trace.path)})
    return result


def ensure_stdout_prints_all_text():
    """Let a command-line tool print any character, also into a file or a pipe.

    A Windows console takes every character, but a redirected stdout has the ANSI
    code page. A print of an arrow or a Japanese name would then stop the work.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors='backslashreplace')


def read_trace(path):
    path = Path(path)
    try:
        with file_lock(str(path), timeout=0.25):
            retained = []
            for candidate in (Path(str(path) + '.previous'), path):
                try:
                    with candidate.open('rb') as stream:
                        stream.seek(0, os.SEEK_END)
                        stream.seek(max(0, stream.tell() - MAX_BYTES))
                        retained.append(stream.read(MAX_BYTES))
                except FileNotFoundError:
                    continue
            return b''.join(retained)
    except FileNotFoundError:
        return b''
    except (OSError, TimeoutError) as error:
        return ('# Review startup trace could not be read (' + type(error).__name__
                + '). Retry the log download.\n').encode('utf-8')


def bind_current(callback):
    """Carry one trace explicitly into executor threads (ContextVars do not)."""
    from functools import partial
    trace = CURRENT.get()
    return partial(trace.call, 'batch', callback) if trace else callback


def get_failure_log_path():
    from utils import get_runtime_data_dir
    return Path(get_runtime_data_dir(str(Path(__file__).resolve().parent.parent)),
                'logs', 'api', 'diagnostics-latest.log')


def get_exception_evidence(error, *, include_frames=True):
    if error is None:
        return {}
    if not isinstance(error, BaseException):
        return {'error_type': type(error).__name__[:64]}
    from collections import deque
    evidence = {'error_type': type(error).__name__[:64]}
    if include_frames:
        frames = deque(({'file': Path(frame.f_code.co_filename).name[:128],
                         'function': frame.f_code.co_name[:64], 'line': line_number}
                        for frame, line_number in traceback.walk_tb(error.__traceback__)), maxlen=12)
        evidence['traceback'] = list(frames)
    for key in ('errno', 'winerror', 'status_code'):
        value = getattr(error, key, None)
        if type(value) is int:
            evidence[key] = value
    return evidence


def record_failure(stage, error=None, *, task, resource=None, level=logging.ERROR,
                   rate_limit_seconds=0, mirror_path=None, **options):
    """Best-effort diagnostics must never replace a caller's failure or result."""
    try:
        return _persist_failure(stage, error, task=task, resource=resource, level=level,
                               rate_limit_seconds=rate_limit_seconds, mirror_path=mirror_path, **options)
    except Exception as sink_error:
        report_diagnostic_sink_failure(sink_error)
        return False


def _persist_failure(stage, error=None, *, task, resource=None, level=logging.ERROR,
                     rate_limit_seconds=0, mirror_path=None, **options):
    if rate_limit_seconds:
        now = time.monotonic()
        resource_id = hashlib.sha256(os.fsencode(resource)).hexdigest() if resource is not None else None
        key = (stage, task, type(error).__name__ if error is not None else None, resource_id)
        with _failure_limit_lock:
            expired = [entry for entry, deadline in _failure_limits.items() if deadline <= now]
            for entry in expired:
                del _failure_limits[entry]
            if key in _failure_limits or len(_failure_limits) >= 512:
                return False
            _failure_limits[key] = now + rate_limit_seconds
    current = CURRENT.get()
    trace = ReviewStartupTrace(get_failure_log_path(), current.correlation if current else None)
    persisted = trace.event(stage, error=error, failure=True, task=task, resource=resource,
                            level=level, **options)
    if mirror_path is not None:
        persisted = ReviewStartupTrace(mirror_path, trace.correlation).event(
            stage, error=error, failure=True, task=task, resource=resource, level=level,
            raise_persistence_error=True, mirror=True, **options)
    return persisted


_COMMAND_FLAG = re.compile(r'--?[A-Za-z][A-Za-z0-9-]{0,63}')
_COMMAND_VALUE = re.compile(r'[0-9]{1,12}(\.[0-9]{1,6})?|[0-9a-f]{32}|[0-9a-f]{64}')
# A source digest identifies the book file, so it is not kept as an id (#2743).
_SOURCE_DIGEST_FLAGS = frozenset({'--active-source-sha256', '--source-sha256'})


def get_safe_command_line(command):
    """A worker command for the task log, with paths, URLs and free text redacted.

    Flags, numbers and hex identifiers stay; an app script keeps its file
    name. Any other value (a path, an endpoint, a character name) does not.
    """
    safe = []
    for arg in command:
        arg = str(arg)
        name = re.split(r'[\\/]', arg)[-1]
        if safe and safe[-1] in _SOURCE_DIGEST_FLAGS:
            safe.append('<redacted>')
        elif _COMMAND_FLAG.fullmatch(arg) or _COMMAND_VALUE.fullmatch(arg):
            safe.append(arg)
        elif name.endswith('.py') and get_safe_file_name(arg) == name:
            safe.append(name)
        else:
            safe.append('<redacted>')
    return ' '.join(safe)


def get_safe_file_name(path):
    """A file path for the task log: its file name only (#2744).

    Directories never reach the log: they name the user's home and folders.
    The file name stays, spaces and non-Latin letters included, because it is
    the user's own name for the file, not book text, and the batch lines
    beside it already print the same book name. A name that is empty, holds
    a control character (which could forge a log line) or looks like a
    credential becomes '<redacted>'.
    """
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    name = re.split(r'[\\/]', str(path))[-1]
    return name if name and name.isprintable() and _is_credential_free(name) else '<redacted>'


def _redact_lock_paths(line):
    """Hide parent folders in file_lock timeout lines in linear time."""
    pieces = []
    start = 0
    for tail in _LOCK_TAIL.finditer(line):
        tail_start, tail_end = tail.span()
        prefix = line.find(_LOCK_PREFIX, start, tail_start)
        if prefix < 0:
            pieces.append(line[start:tail_end])
        else:
            # Keep earlier complete timeouts; a folder can contain "within N"
            # and another lock prefix.
            last = line.rfind(_LOCK_PREFIX, prefix, tail_start)
            search_start = prefix
            for wait in _LOCK_WAIT.finditer(line, prefix + len(_LOCK_PREFIX), last):
                search_start = wait.end()
            prefix = line.find(_LOCK_PREFIX, search_start, tail_start)
            body_start = prefix + len(_LOCK_PREFIX)
            pieces.append(line[start:body_start])
            pieces.append(get_safe_file_name(line[body_start:tail_end]))
        # Advance even for orphan tails so searches never revisit a window.
        start = tail_end
    if not pieces:
        return line
    pieces.append(line[start:])
    return ''.join(pieces)


# Restore OS wording only after the scanner has chosen the private spans.
# Ignoring the first slash earlier can expose a folder between separators.
_IO_ERROR_HEAD = re.compile(r'(\(?(?:Input/output|I/O)) error(?=\)?[.,;:!?]?(?:\s|$))')
_IO_ERROR_TAIL_COUNT = re.compile(r'\)?[.,;:!?]?\s+(?:retrying |\((?:attempt )?)?[0-9]+/[0-9]+\)?[.,;:!?]*')
_IO_SINGLE_QUOTED_PATH = (
    rf"'(?:[^'\\/\r\n]|{_WORD_APOSTROPHE})*[\\/](?:[^'\r\n]|{_WORD_APOSTROPHE})*'(?![^\W\d_]|\d{{2}}s\b)"
)
_IO_DOUBLE_QUOTED_PATH = r'"[^"\\/\r\n]*[\\/][^"\r\n]*"(?!\d{2}s\b)'
_IO_QUOTED_PATH = rf'(?:{_IO_SINGLE_QUOTED_PATH}|{_IO_DOUBLE_QUOTED_PATH})'
_IO_ERROR_BARE_PATH = re.compile(rf"""(:?\s+(?:(?:in|for)\s+)?)(?:[^\s\\/'"]|{_WORD_APOSTROPHE})*[\\/]""")
_IO_ERROR_TWO_FILES = re.compile(rf'(:\s+){_IO_QUOTED_PATH}\s+->\s+({_IO_QUOTED_PATH})')


def _get_io_error_label(path, text, safe_name):
    """Keep the reason and the same safe filename the log would otherwise show."""
    head = _IO_ERROR_HEAD.match(text)
    if head is None:
        return safe_name
    # A separate quoted path leaves only "Input/output" or "I/O" in this cut.
    if path == head[1] or _IO_ERROR_TAIL_COUNT.fullmatch(path, head.end()):
        return path
    bare = _IO_ERROR_BARE_PATH.match(path, head.end())
    if bare:
        return head[0] + bare[1] + safe_name
    pair = _IO_ERROR_TWO_FILES.match(text, head.end())
    if pair and pair.end() == len(path) + 1:
        # The cut ends just before the second filename's closing quote.
        return head[0] + pair[1] + pair[2][0] + safe_name
    return safe_name


def get_path_free_text(text, *, syntax_source=False, frame_source=False):
    """Free text with paths cut to file names and endpoints removed."""
    hosts = set()
    extra_hosts = set()
    slots = []
    ssh_restorable_slots = set()
    text = str(text)
    # Keep input NULs distinct from the marker, including during repeat removal.
    marker = '\0'
    while marker in text:
        marker = '\0' + uuid.uuid4().hex + '\0'
    plain_marker = marker + '\x03' + marker
    slot_re = re.compile(re.escape(marker) + r'([\x01\x02]+|\x03)' + re.escape(marker))

    def new_slot(kind, *, is_bare=False, had_colon=False, suffix='', raw_value='',
                 raw_body='', ssh_prefix='', escaped_quote=''):
        slot_id = len(slots)
        slots.append({
            'kind': kind,
            'is_bare': is_bare,
            'had_colon': had_colon,
            'suffix': suffix,
            'raw_value': raw_value,
            'raw_body': raw_body,
            'ssh_prefix': ssh_prefix,
            'escaped_quote': escaped_quote,
        })
        return _encode_slot_marker(marker, slot_id)

    def clean_line(line, *, comment_start=None):
        # file_lock supplies both boundaries, even for an unquoted relative path.
        if _LOCK_PREFIX in line:
            line = _redact_lock_paths(line)
        # Keep token boundaries so a quoted argument can be cut separately
        # from the bare script that precedes it in a recovery command.
        # A final "got K/L" is a count even after a path in this diagnostic.
        result = _COUNT_RESULT.match(line)
        pieces = []
        paths = []
        quotes = []
        quote = None
        word = end = 0
        host_end = None
        host_is_count = False
        escaped = False
        for match in _LOG_TOKEN.finditer(line):
            if match['punctuation']:
                continue
            gap = line[end:match.start()]
            pieces.append(gap)
            end = match.end()
            token = match[0]
            # A URL or bare host can consume a source literal's closing quote.
            closing = (frame_source and quote and end == len(line) and token.endswith(quote)
                       and (match['url'] or match['bare']))
            if match['url']:
                token = new_slot('url') + _get_url_trailing_delimiter(token)
            elif match['address']:
                parenthesized = line[match.start() - 1] == '('
                between = line[host_end:match.start()].strip() if host_end is not None else ''
                count_paren = (
                    host_is_count
                    and between.endswith('(')
                    and between[:-1].strip().lower() in _READABLE_COUNT_NOUNS
                )
                if (not parenthesized
                        or (host_end is not None
                            and (between == '(' or count_paren))):
                    try:
                        address = match['address'].rstrip('.')
                        ipaddress.ip_address(address)
                    except ValueError:
                        pass
                    else:
                        hosts.add(address)
                        token = new_slot('address') + match['address'][len(address):]
            elif match.lastgroup in ('login', 'endpoint', 'single', 'double', 'csingle', 'cdouble', 'bare'):
                # Only reuse host-shaped values. A separator or a number in
                # a malformed field must never remove one elsewhere.
                value = match[match.lastgroup].strip()
                if closing:
                    value = value[:-1]
                trimmed = value.rstrip('.;!?')
                suffix = value[len(trimmed):] if match['bare'] else ''
                value = trimmed
                colon = match['bare'] and value.endswith(':') and not value.endswith('::')
                if match['bare'] and value.endswith('::') and _CONN_CLOSED_BY_RE.match(match['ssh'] or ''):
                    stem = _strip_host_suffix(value)
                    suffix = value[len(stem):] + suffix
                    value = stem
                elif colon:
                    value = value[:-1]
                if match['user']:
                    if '@' in value:
                        user_part, host_part = value.rsplit('@', 1)
                        extra_hosts.update(_get_user_repeats(user_part))
                        extra_hosts.update(_get_host_repeats(host_part, False))
                    else:
                        extra_hosts.update(_get_user_repeats(value))
                else:
                    if match['login'] and '@' in value:
                        extra_hosts.update(_get_user_repeats(value.rsplit('@', 1)[0]))
                    implicit = match['implicit'] is not None and bool(match['bare'])
                    hosts.update(_get_host_repeats(value.rsplit('@', 1)[-1], implicit))
                    host_end = end
                    host_is_count = _is_count_slot(
                        match['ssh'],
                        value,
                        is_bare=bool(match['bare']),
                        had_colon=bool(colon),
                        suffix=suffix,
                    )
                escaped_quote = ''
                if match['single'] is not None and token.endswith("'") and _has_odd_trailing_backslashes(token[:-1]):
                    escaped_quote = "'"
                elif match['double'] is not None and token.endswith('"') and _has_odd_trailing_backslashes(token[:-1]):
                    escaped_quote = '"'
                if match['ssh']:
                    slot_kind = 'ssh'
                elif match['user']:
                    slot_kind = 'user'
                elif match.lastgroup == 'bare':
                    slot_kind = 'host'
                else:
                    slot_kind = match.lastgroup
                tail_len = len(suffix) + (1 if colon else 0)
                raw_body = token[:-tail_len] if tail_len else token
                slot_token = new_slot(
                    slot_kind,
                    is_bare=bool(match['bare']),
                    had_colon=bool(colon),
                    suffix=suffix,
                    raw_value=value,
                    raw_body=raw_body,
                    ssh_prefix=match['ssh'] or '',
                    escaped_quote=escaped_quote,
                )
                token = (match['ssh'] or '') + slot_token + (':' if colon else '') + suffix
            elif (match['quote'] or (match['prefix'] and not quote)) and not (syntax_source and escaped and not gap):
                decade = quote == token and _DECADE.match(line, end)
                if quote is None or (quote == token and not decade):
                    quotes.append(len(pieces))
                    quote = None if quote else token[-1]
                    word = len(pieces) + 1
            elif match['separator'] or match['count'] or match['format'] or match['ratio']:
                # A trailing space can belong to a folder. Only split
                # division before a path or after a complete string.
                after_string = quotes and paths and paths[-1][1] == quotes[-1]
                division = (syntax_source and token == '/' and not quote and (not paths or after_string)
                            and line[match.start() - 1:match.start()].isspace() and line[end:end + 1].isspace())
                counter = match['count'] and not quote and (not paths or (result and end == len(line)))
                if frame_source and quote and match['format'] and not paths:
                    counter = True
                if (match['ratio'] and comment_start is not None and match.start() >= comment_start
                        and not quote and not paths):
                    counter = True
                if not division and not counter and (not paths or paths[-1][0] != word):
                    paths.append((word, None))
            elif token.isspace() and not quote:
                word = len(pieces) + 1
            if paths and paths[-1][1] is None and word != paths[-1][0]:
                paths[-1] = (paths[-1][0], len(pieces))
            escaped = token == '\\' and (not escaped or bool(gap))
            pieces.append(token)
            if closing and quote is not None:
                pieces.append(quote)
        pieces.append(line[end:])
        if paths:
            # Spaces and quotes are legal inside a folder. Keep everything
            # between separators private unless one complete quoted argument
            # is separate from the bare path at the other end.
            cuts = [(paths[0][0], paths[-1][1])]
            if len(quotes) == 2 and len(paths) > 1:
                quoted = (quotes[0] + 1, quotes[1])
                if paths[-1] == quoted and paths[-2][1] is not None and paths[-2][1] < quotes[0]:
                    cuts = [(paths[0][0], paths[-2][1]), quoted]
                elif paths[0] == quoted and quotes[1] + 1 < paths[1][0]:
                    cuts = [quoted, (paths[1][0], paths[-1][1])]
            # Additive Pass 2b: extend each cut leftward to an enclosing curly quote
            # without ever splitting or shortening origin/main's path spans (#3161, M1).
            for cut_idx in range(len(cuts) - 1, -1, -1):
                start, stop = cuts[cut_idx]
                prev_end = cuts[cut_idx - 1][1] if cut_idx > 0 else 0
                path = ''.join(pieces[start:stop])
                prefix = ''.join(pieces[prev_end:start])
                open_idx = _find_open_curly_quote(prefix, path)
                if open_idx is not None:
                    kept_prefix = prefix[:open_idx + 1]
                    extended_path = prefix[open_idx + 1:] + path
                    safe = get_safe_file_name(extended_path) + (':' if extended_path.endswith(marker + ':') else '')
                    pieces[prev_end:stop] = [kept_prefix + safe]
                else:
                    safe = get_safe_file_name(path) + (':' if path.endswith(marker + ':') else '')
                    if not prefix or prefix[-1].isspace():
                        safe = _get_io_error_label(path, ''.join(pieces[start:]), safe)
                    pieces[start:stop] = [safe]
        return ''.join(pieces)

    def clean_frame_line(line):
        # A frame contains executed Python. Keep operators outside literals
        # intact, and don't let one URL or path swallow the next argument.
        if not line.startswith('    '):
            return clean_line(line)
        pieces = []
        start = 0
        adjacent = []
        comment_start = None
        try:
            for token in _get_frame_tokens(line):
                end = token.end[1]
                if token.type != tokenize.STRING:
                    adjacent.clear()
                if token.type == tokenize.COMMENT:
                    comment_start = token.start[1] - start
                if token.type == tokenize.ERRORTOKEN and token.string.strip() in ('"', "'"):
                    # An unterminated quote: the rest is not code.
                    return clean_line(line)
                if token.type == tokenize.OP and token.string.startswith('/'):
                    stop = token.start[1]
                elif token.string == '\\' and end == len(line):
                    stop = token.start[1]
                elif token.type == tokenize.STRING and not line[end:].lstrip().startswith(':'):
                    # Leave mapping keys with their values for host redaction.
                    # A separator in a concatenated literal makes all earlier
                    # fragments part of the directory. Keep their delimiters.
                    if '/' in token.string or '\\' in token.string:
                        for index, offset, previous in adjacent:
                            opening = re.match(r"""[a-zA-Z]*('''|\"\"\"|'|")""", previous.string)
                            if opening:
                                prefix = clean_line(line[offset:previous.start[1]])
                                pieces[index] = prefix + opening[0] + opening[1]
                        adjacent.clear()
                    adjacent.append((len(pieces), start, token))
                    stop = end
                else:
                    continue
                pieces.extend((clean_line(line[start:stop]), line[stop:end]))
                start = end
        except (tokenize.TokenError, IndentationError, SystemError) as error:
            # A single frame line can be part of a multiline statement. The
            # tail of a multiline string is text, not code. Python 3.12 raises
            # SystemError for some f-strings with brackets that do not match.
            if 'string' in str(error.args[0] if error.args else ''):
                return clean_line(line)
        pieces.append(clean_line(line[start:], comment_start=comment_start))
        return ''.join(pieces)

    clean = clean_frame_line if frame_source else clean_line
    lines = [clean(line) for line in text.split('\n')]
    # Additive Pass 2a + 2c (strictly more redacting than origin/main).
    lines = [_absorb_escaped_quoted_tails(line, marker, slots, slot_re) for line in lines]
    redacted_lines = []
    for line in lines:
        line, new_hosts, restorable_ids = _get_additive_ssh_and_port_redactions(
            line, marker, plain_marker, slots, slot_re,
        )
        extra_hosts.update(new_hosts)
        ssh_restorable_slots.update(restorable_ids)
        redacted_lines.append(line)
    text = '\n'.join(redacted_lines)
    host_status_restorable_slots = _get_host_status_restorable_slots(redacted_lines, slots, slot_re)
    # Pass 2d: SSH and urllib3 can repeat the host (and user repeats) in the failure reason.
    # Hide origin/main's hosts in their own pass first (merging overlaps inside each pass,
    # #3266), then the additive names, so a longer new name can never split a host
    # origin/main hides whole (H1).
    text = redact_known_tokens(text, hosts, replacement=plain_marker)
    text = redact_known_tokens(text, extra_hosts - hosts, replacement=plain_marker)
    # Pass 3: restore only closed-set readable words/counts, then finalize markers.
    return '\n'.join(
        _restore_closed_set_words(
            line, marker, slots, slot_re, ssh_restorable_slots, host_status_restorable_slots,
        )
        for line in text.split('\n')
    )


def get_safe_error(error, *, scrub_text=str):
    """An exception for the task log: its type and reason, without paths.

    An OSError's reason is its `strerror`; the file it names is left out.
    Any other exception keeps its first message line with each path cut to
    its file name, so a lock timeout still says which lock and how long it
    waited (#2744). The callers catch file and JSON errors, whose messages
    hold paths, counts and codes, not book text.
    """
    reason = error.strerror if isinstance(error, OSError) else None
    reason = _get_first_error_line(scrub_text(str(reason or error)))
    return f'{type(error).__name__} ({reason})' if reason else type(error).__name__


def get_path_free_traceback(error, *, scrub_text=None):
    """A traceback for the task log: file names without their directories.

    Each frame keeps its file name, line number, function and source line.
    The exception lines go through `get_path_free_text`, so an OSError's
    path keeps only its file name (#2869). Pass `scrub_text` to mask
    credentials before paths are shortened (#4709).
    """
    def safe_file_name(path):
        if scrub_text is None:
            return get_safe_file_name(path)
        text = os.fsdecode(path) if isinstance(path, bytes) else str(path)
        return get_safe_file_name(scrub_text(text))

    def scrub(text):
        return text if scrub_text is None else scrub_text(text)

    chunks = []
    syntax_source = False
    # Replace each distinct frame path with a unique single-line token before
    # formatting so forged '", line N\n' headers cannot split a frame while
    # Python's stack compaction still distinguishes different directories.
    trace = traceback.TracebackException.from_exception(error)
    tokens = {}
    safe_names = {}
    pending = [trace]
    while pending:
        item = pending.pop()
        for summary in item.stack:
            raw = summary.filename
            token = tokens.get(raw)
            if token is None:
                token = f'\x00{len(tokens)}\x00'
                tokens[raw] = token
                safe_names[token] = safe_file_name(raw)
            summary.filename = token
        if getattr(item, 'filename', None):  # SyntaxError
            item.filename = safe_file_name(item.filename)
        pending.extend(child for child in (item.__cause__, item.__context__) if child is not None)
        pending.extend(getattr(item, 'exceptions', None) or ())
    for chunk in trace.format():
        # SyntaxError emits its source separately, after a frame with no
        # function name. A division operator is not a path separator.
        if syntax_source and chunk.startswith('    '):
            chunks.append(get_path_free_text(scrub(chunk), syntax_source=True))
            syntax_source = False
            continue
        frame = _TRACEBACK_FILE.match(chunk)
        syntax_source = bool(frame and not chunk[frame.end():].strip())
        if frame:
            raw_name = frame.group(2)
            safe_name = safe_names.get(raw_name) or safe_file_name(raw_name)
            raw_tail = chunk[frame.end():]
            scrubbed_tail = scrub(raw_tail)
            # Redacting an unquoted secret inside a Python string literal can eat its
            # closing quote; drop frame_source tokenization when text changed so paths
            # after that point cannot be misread as division operators (#4709).
            tail = (
                get_path_free_text(scrubbed_tail, syntax_source=True, frame_source=True)
                if scrubbed_tail == raw_tail
                else get_path_free_text(scrubbed_tail)
            )
            chunks.append(frame.group(1) + safe_name + frame.group(3) + tail)
        else:
            chunks.append(get_path_free_text(scrub(chunk)))
    return ''.join(chunks)


def install_path_free_excepthook():
    """Keep uncaught worker failures safe for the task log, including import failures."""
    def report_failure(kind, error, tb):
        from diagnostics import get_safe_traceback
        sys.stderr.write(get_safe_traceback(error))

    sys.excepthook = report_failure


def get_safe_load_error(error):
    """Why a file failed to load, for the task log and a parser error.

    A ValueError keeps the first line of the loader's message minus paths.
    Any other error goes through `get_safe_error` (#2744).
    """
    return _get_first_error_line(error) if isinstance(error, ValueError) else get_safe_error(error)


def _get_first_error_line(error):
    lines = str(error).strip().splitlines()
    if not lines:
        return ''
    line = lines[0]
    # A tab in a path can be part of a filename. Do not expose its suffix.
    if '/' not in line and '\\' not in line:
        line = line.replace('\t', ' ')
    return get_path_free_text(line) if line.isprintable() else '<redacted>'


# The worker run this process is executing: what record_run_refusal needs to
# write a record when the run stops before its checkpoint decision.
_run_context = {}


def bind_run_context(task=None, *, config=None, llm=None):
    """Name the task (and, once loaded, its config) this worker process runs."""
    if task is not None:
        _run_context['task'] = task
    if config is not None:
        _run_context['config'] = config
    if llm is not None:
        _run_context['llm'] = llm


class RunRefusal(SystemExit):
    """A worker refusal: a message for the user and a reason code for the run record.

    It exits 1 and prints the message, as `SystemExit(message)` does. The
    message is free text, so only the reason code reaches the record (#2743).
    """

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason

    def __reduce__(self):
        return type(self), (self.reason, self.code)


def get_refusal_code(error):
    """The refusal's reason code; else the error type, or for an exit the error it handled."""
    if isinstance(error, RunRefusal):
        return error.reason
    if isinstance(error, SystemExit):
        cause = error.__cause__ or error.__context__
        return type(cause).__name__ if cause is not None else 'SystemExit'
    return type(error).__name__


def get_exit_code(error):
    """The process status a SystemExit produces: None exits 0 and a message exits 1."""
    if error.code is None:
        return 0
    return int(error.code) if isinstance(error.code, int) else 1


def record_run_refusal(main):
    """Wrap a worker main: a run that stops before it records run_info
    writes one with resume=unknown and the refusal code (#2729)."""
    @functools.wraps(main)
    def run(*args, **kwargs):
        _run_context.clear()
        try:
            return main(*args, **kwargs)
        except BaseException as error:
            stopped = not (isinstance(error, SystemExit) and error.code in (0, None))
            if stopped and _run_context.get('task') and not _run_context.get('recorded'):
                record_run_info(_run_context['task'], 'unknown', config=_run_context.get('config'),
                                llm=_run_context.get('llm'), settings={
                                    'refusal': get_refusal_code(error),
                                    'exit_code': get_exit_code(error)
                                    if isinstance(error, SystemExit) else None})
            raise
        finally:
            _run_context.clear()
    return run


def record_run_info(task, resume, *, config, llm, settings=None, setup_fields=None, report=print):
    """Record one run's version and settings at its start; return the record.

    Writes one diagnostics line (stage run_info) and the task-log header
    block. Best-effort: a failure is reported and never stops the run.
    """
    _run_context['recorded'] = True
    try:
        info = get_run_info(task, resume, config=config, llm=llm, settings=settings)
    except Exception as error:
        report_diagnostic_sink_failure(error)
        return None
    record_run_event('run_info', info, report=report, title='Run info', setup_fields=setup_fields)
    return info


def record_run_event(stage, fields, *, report=print, title=None, setup_fields=None, one_line=False):
    """Write sanitized run fields to the diagnostics log and, via `report`, the task log."""
    try:
        current = CURRENT.get()
        ReviewStartupTrace(get_failure_log_path(), current.correlation if current else None).event(
            stage, run=fields)
    except Exception as error:
        report_diagnostic_sink_failure(error)
    if report is not None:
        try:
            report(format_run_line(stage, fields) if one_line
                   else format_run_info(fields, title or stage, setup_fields))
        except Exception as error:
            report_diagnostic_sink_failure(error)
