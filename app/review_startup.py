"""Bounded, content-free lifecycle evidence shared by API and CLI workers."""
from contextvars import ContextVar
from pathlib import Path
import json
import logging
import os
import re
import time
import uuid
import hashlib
import traceback
import threading
import sys
from utils import file_lock

CURRENT = ContextVar('review_startup_trace', default=None)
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
        self.correlation = correlation if re.fullmatch(r'[a-f0-9]{32}', correlation or '') else uuid.uuid4().hex
        self.started = time.monotonic()

    def event(self, stage, error=None, **options):
        # Call sites supply static stage labels. Never serialize error messages,
        # paths, commands, configuration, prompt text, names or endpoint URLs.
        if not re.fullmatch(r'[a-z_]{1,48}', stage):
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
            with file_lock(str(self.path), timeout=0.25):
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
    """
    trace = CURRENT.get()
    result = dict(os.environ if env is None else env)
    result['PYTHONIOENCODING'] = WORKER_STDIO_ENCODING
    if trace is not None:
        result.update({ENV_ID: trace.correlation, ENV_PATH: str(trace.path)})
    return result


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


RUN_INFO_SCHEMA = 1
# How a run met its checkpoint: none, one it continues, one whose earlier
# attempt left failures it now retries, or a completed result it reuses.
RUN_RESUME_STATES = ('fresh', 'resumed', 'recovered', 'reused')
_RUN_INFO_KEY = re.compile(r'[a-z][a-z0-9_]{0,47}')
# Setting values are short identifiers. A slash, space, '@' or '://' could
# carry a path, a name from the book, an endpoint or a credential.
_RUN_INFO_TEXT = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:;=+-]{0,127}')
_MODEL_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:+-]{0,127}(/[A-Za-z0-9][A-Za-z0-9_.:+-]{0,127})?')
_GIT_COMMIT = re.compile(r'[0-9a-f]{40}|[0-9a-f]{64}')
GIT_TIMEOUT_SECONDS = 10


def get_app_version(root=None):
    """Return the app checkout's commit and dirty flag, or 'unknown'.

    Never raises: a missing checkout or git binary must not stop a run.
    """
    import subprocess
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    unknown = {'app_commit': 'unknown', 'app_dirty': None}
    # Without its own .git, git -C would report an enclosing repository.
    if not (root / '.git').exists():
        return unknown
    env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}

    def run(*command):
        process = subprocess.Popen(('git', '--no-optional-locks', '-C', str(root)) + command,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        # A timer, not communicate(timeout=): on POSIX that polls with
        # time.sleep, which the review worker's watchdog accounting counts.
        timer = threading.Timer(GIT_TIMEOUT_SECONDS, process.kill)
        timer.start()
        try:
            output, _ = process.communicate()
        finally:
            timer.cancel()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        return output

    try:
        commit = run('rev-parse', 'HEAD').strip()
        dirty = bool(run('status', '--porcelain', '--untracked-files=no').strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return unknown
    if not _GIT_COMMIT.fullmatch(commit):
        return unknown
    return {'app_commit': commit, 'app_dirty': dirty}


def get_safe_model_name(name):
    """Return a model id without directories, endpoints or credentials."""
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()
    if '://' in name or '@' in name:
        return 'redacted'
    # A llama.cpp model can be named by its file path; keep the file name.
    if '\\' in name or name.startswith(('/', '~', '.')) or re.match(r'[A-Za-z]:', name) or name.count('/') > 1:
        name = re.split(r'[\\/]', name)[-1]
    return name if _MODEL_NAME.fullmatch(name) and _is_credential_free(name) else 'redacted'


def _is_credential_free(text):
    from diagnostics import get_redacted_credentials
    return get_redacted_credentials(text) == text


def get_safe_run_fields(fields):
    """Keep identifier-shaped keys with scalar values; replace any other text.

    The run record is posted publicly, so free text never reaches it.
    """
    safe = {}
    for key, value in (fields or {}).items():
        if not isinstance(key, str) or not _RUN_INFO_KEY.fullmatch(key):
            continue
        if value is None or type(value) in (bool, int, float):
            safe[key] = value
        elif isinstance(value, str) and _RUN_INFO_TEXT.fullmatch(value) and _is_credential_free(value):
            safe[key] = value
        elif key == 'model' and isinstance(value, str) and value == get_safe_model_name(value):
            safe[key] = value
        else:
            safe[key] = 'redacted'
    return safe


def get_run_info(task, resume, *, config, llm, settings=None):
    """The one run-info record for generation and review runs (#2729).

    `resume` is the checkpoint decision the run took; `settings` holds the
    run's own output-changing values. Paths, endpoints, keys and book text
    are never read into the record.
    """
    from lmstudio_settings import is_remote_llm
    from llm_provider import is_official_openai_endpoint
    if resume not in RUN_RESUME_STATES:
        raise ValueError('Invalid run resume state')
    llm = llm or {}
    base_url = llm.get('base_url')
    if llm.get('transport') == 'manual':
        kind = 'manual'
    else:
        kind = 'openai' if is_official_openai_endpoint(base_url) else 'openai_compatible'
    info = {'schema': RUN_INFO_SCHEMA, 'task': task, 'resume': resume, **get_app_version(),
            'provider_mode': 'remote' if is_remote_llm((config or {}).get('llm_mode', 'local'), base_url)
            else 'local',
            'provider_kind': kind, 'model': get_safe_model_name(llm.get('model_name'))}
    info.update({key: value for key, value in (settings or {}).items() if key not in info})
    return get_safe_run_fields(info)


def format_run_info(info, title='Run info'):
    """The task-log header block: key=value fields, a few to a line."""
    lines, line = ['# ' + title], ''
    for key, value in get_safe_run_fields(info).items():
        field = f'{key}={value if isinstance(value, str) else json.dumps(value)}'
        if line and len(line) + len(field) >= 96:
            lines.append('#   ' + line)
            line = ''
        line = f'{line} {field}' if line else field
    if line:
        lines.append('#   ' + line)
    return '\n'.join(lines)


def record_run_info(task, resume, *, config, llm, settings=None, report=print):
    """Record one run's version and settings at its start; return the record.

    Writes one diagnostics line (stage run_info) and the task-log header
    block. Best-effort: a failure is reported and never stops the run.
    """
    try:
        info = get_run_info(task, resume, config=config, llm=llm, settings=settings)
    except Exception as error:
        report_diagnostic_sink_failure(error)
        return None
    record_run_event('run_info', info, report=report, title='Run info')
    return info


def record_run_event(stage, fields, *, report=print, title=None):
    """Write sanitized run fields to the diagnostics log and, via `report`, the task log."""
    try:
        current = CURRENT.get()
        ReviewStartupTrace(get_failure_log_path(), current.correlation if current else None).event(
            stage, run=fields)
    except Exception as error:
        report_diagnostic_sink_failure(error)
    if report is not None:
        try:
            report(format_run_info(fields, title or stage))
        except Exception as error:
            report_diagnostic_sink_failure(error)
