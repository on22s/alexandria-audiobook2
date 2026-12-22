"""Bounded, content-free lifecycle evidence shared by API and CLI workers."""
from contextvars import ContextVar
from pathlib import Path
import errno
import io
import json
import logging
import os
import re
import time
import unicodedata
import uuid
import hashlib
import ipaddress
import tokenize
import traceback
import threading
import sys
import functools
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


RUN_INFO_SCHEMA = 1
# How a run met its checkpoint: none, one it continues, one whose earlier
# attempt left failures it now retries, or a completed result it reuses.
# 'unknown': the run stopped before it reached that decision.
RUN_RESUME_STATES = ('fresh', 'resumed', 'recovered', 'reused', 'unknown')
# How a run ended, in the run_end record.
RUN_END_STATES = ('finished', 'failed', 'cancelled', 'waiting')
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
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                                   encoding='utf-8', errors='surrogateescape')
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
        # Porcelain v2 reports HEAD and tracked changes together. Headers
        # can arrive in any order and never count as changes.
        lines = run('status', '--porcelain=v2', '--branch', '--no-ahead-behind',
                    '--untracked-files=no').split('\n')
        commit = next((line.removeprefix('# branch.oid ') for line in lines
                       if line.startswith('# branch.oid ')), '')
        dirty = any(line and not line.startswith('# ') for line in lines)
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
    # get_safe_run_fields keeps any one-word string value. Pass only settings
    # and identifiers here, never a name or other book text: a one-word
    # character name would pass it (#2743).
    from llm_provider import is_official_openai_endpoint
    if resume not in RUN_RESUME_STATES:
        raise ValueError('Invalid run resume state')
    info = {'schema': RUN_INFO_SCHEMA, 'task': task, 'resume': resume, **get_app_version(),
            'provider_mode': None, 'provider_kind': None, 'model': None}
    # None: the run stopped before it loaded its LLM profile.
    if llm is not None:
        base_url = llm.get('base_url')
        info.update(provider_mode=get_provider_mode(config, base_url),
                    provider_kind='manual' if llm.get('transport') == 'manual' else 'openai'
                    if is_official_openai_endpoint(base_url) else 'openai_compatible',
                    model=get_safe_model_name(llm.get('model_name')))
    info.update({key: value for key, value in (settings or {}).items() if key not in info})
    return get_safe_run_fields(info)


def get_provider_mode(config, base_url):
    """'local' or 'remote' for the run's endpoint, without naming it."""
    from lmstudio_settings import is_remote_llm
    return 'remote' if is_remote_llm((config or {}).get('llm_mode', 'local'), base_url) else 'local'


def _format_value(value):
    return value if isinstance(value, str) else json.dumps(value)


def format_run_info(info, title='Run info', setup_fields=None):
    """The task-log header block: key=value fields, a few to a line.

    `setup_fields` maps record keys to (config field, Setup element id); each
    one also gets a line under its Setup-tab label and the value's source.
    """
    info = get_safe_run_fields(info)
    lines, line = ['# ' + title], ''
    for key, value in info.items():
        field = f'{key}={_format_value(value)}'
        if line and len(line) + len(field) >= 96:
            lines.append('#   ' + line)
            line = ''
        line = f'{line} {field}' if line else field
    if line:
        lines.append('#   ' + line)
    labelled = [(key, field, element) for key, (field, element) in (setup_fields or {}).items() if key in info]
    if labelled:
        lines.append('# Setup fields (Setup-tab label (config field) = value [source])')
        for key, field, element in labelled:
            label = get_setup_label(element) or element
            lines.append(f'#   {label} ({field}) = {_format_value(info[key])} '
                         f'[{_format_value(info.get(key + "_source", "unknown"))}]')
    return '\n'.join(lines)


# Short names for Setup labels with units, also harvested into the UI catalogs.
_SETUP_SHORT_LABELS = {
    'setup.limits.llm-context-length.short': 'Total context budget',
    'setup.limits.llm-max-input-tokens.short': 'Input ceiling',
    'setup.limits.llm-max-output-tokens.short': 'Output ceiling',
    'setup.prompts.review-target-chars.short': 'Review: text per request',
    'setup.strategy.tp-attribute-context-chars.short': 'Step 2: extra text around each request',
    'setup.strategy.tp-attribute-target-chars.short': 'Step 2: text per request',
    'setup.strategy.tp-chunk-size.short': 'Step 1: text per request',
    'setup.strategy.tp-instruct-context-chars.short': 'Step 3: extra text around each request',
    'setup.strategy.tp-instruct-target-chars.short': 'Step 3: text per request',
}


@functools.lru_cache(maxsize=1)
def _get_setup_labels():
    """-> {element id: (catalog key, English label without its unit)}."""
    path = Path(__file__).resolve().parent / 'static' / 'i18n' / 'ui.en.json'
    catalog = json.loads(path.read_text(encoding='utf-8'))
    labels = {}
    for key, value in catalog.items():
        parts = key.split('.')
        if len(parts) == 4 and parts[0] == 'setup' and parts[3] == 'label' and isinstance(value, str):
            short = key.removesuffix('.label') + '.short'
            if short in _SETUP_SHORT_LABELS:
                key, value = short, _SETUP_SHORT_LABELS[short]
            labels[parts[2]] = (key, value)
    return labels


def get_setup_label(element_id):
    """The Setup tab's English label for a field, from the UI catalog, or None."""
    try:
        return _get_setup_labels().get(element_id, (None, None))[1]
    except (OSError, ValueError, AttributeError):
        return None


def get_setup_label_key(element_id):
    """The UI catalog key of a Setup field's label, or None (#2798)."""
    try:
        return _get_setup_labels().get(element_id, (None, None))[0]
    except (OSError, ValueError, AttributeError):
        return None


def format_run_line(stage, fields):
    """One task-log line: '# stage key=value ...'."""
    return ' '.join(['# ' + stage] + [f'{key}={_format_value(value)}'
                                      for key, value in get_safe_run_fields(fields).items()])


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


# Tokenize the whole diagnostic together. In particular an apostrophe in a
# word must have the same meaning for counters, quoted paths and division.
# _LOG_TOKEN and its helper patterns preserve origin/main's redaction floor
# while extending host/curly-quote matching and avoiding regex backtracking.
_STRING_PREFIX = r"(?:[bruft]|[bft]r|r[bft])"
_WORD_APOSTROPHE = r"(?<=[^\W_])'(?=[^\W\d_])"
_CURLY_WORD_APOSTROPHE = r"(?<=[^\W_])\u2019(?=[^\W\d_])"
_CURLY_CLOSE_END = r"(?=:?[.;!?]*(?:[\s,)}]|$))"
_DECADE = re.compile(r"\d{2}s\b", re.I)
_LOCK_PREFIX = 'Could not acquire file lock on '
_LOCK_WAIT = re.compile(r' within \S+ seconds\.')
_LOCK_TAIL = re.compile(r'\.lock(?= within \S+ seconds\.)')
_LOG_TOKEN = re.compile(
    r"(?P<url>\b[a-z][a-z0-9+.-]{0,63}://\S+)"
    r"|(?:(?P<ssh>\b(?:(?:connect to host|could not resolve hostname|SSH to|The authenticity of host)[ \t]+"
    r"|(?:Connection (?:closed|reset) by(?: remote host)?(?![ \t]+(?:(?:peer|server)(?![\w:@%-]|\.\w)|remote host\b))|Permanently added"
    r"|ssh -p \d+|ssh(?= [\w.-]+ failed\b)|Host key verification failed for"
    r"|getaddrinfo failed for|Name or service not known:|connect failed: Connection refused"
    # These phrases also introduce prose. Require an explicit host, address
    # punctuation, a digit, or an SSH status before hiding a word and its repeats.
    r"|(?:connect(?:ion|ing) to|Failed to resolve|Connection refused by)"
    r"""(?: host|(?P<implicit>(?=[ \t]+(?:['"\[\u2018\u201c]|[\w.-]*(?:[\d:@]|\.\w)"""
    r"|[\w-]+[ \t]+(?:port \d+|closed|failed|refused(?!:)|timed out)\b)))))[ \t]+"
    # Leave paths following "Connection to" to the quote and separator rules.
    r"""(?=['"][\w@.:%\[\],-]+['"]|\u2018[\w@.:%\[\],-]+\u2019(?![\\/])|\u201c[\w@.:%\[\],-]+\u201d(?![\\/])|[\w@.:%\[\]-]+(?:[\s,)};!?]|$))|Connect call failed \())"""
    r"""|(?P<user>\buser|'user'|"user")[ \t]*[:=][ \t]*"""
    r"""|(?:\bhost(?:name)?|'host(?:name)?'|"host(?:name)?")[ \t]*[:=][ \t]*"""
    r"""|\b(?:server_hostname|remote_host|host_name)[ \t]*[:=][ \t]*(?![^'"\s,)}]*[\\/]))"""
    rf"(?:{_STRING_PREFIX}?(?:'(?P<single>[^'\n]*(?:{_WORD_APOSTROPHE}[^'\n]*)*)(?:'|$)"
    rf'''|"(?P<double>[^"\n]*)(?:"|$))|\u2018(?P<csingle>[^\u2019\n]*(?:{_CURLY_WORD_APOSTROPHE}[^\u2019\n]*)*)(?:\u2019{_CURLY_CLOSE_END}|$)|\u201c(?P<cdouble>[^\u201d\n]*)(?:\u201d{_CURLY_CLOSE_END}|$)|(?P<bare>[^\s,)}}]+))'''
    r"|(?P<login>(?<![\w.+-])[\w.+-]+@(?:\[[\w:.%-]+\](?::\d+)?|[\w.:%-]*[\w%-]))"
    # A numeric IPv6 endpoint without :: needs eight groups before the port.
    # Keep shorter numeric sequences such as 01:02:03:04 as timecodes.
    r"|(?P<endpoint>(?<![\w.-])(?:(?!(?:[0-9]{1,4}:){3,7}[0-9]{1,5}\b(?!:))"
    r"(?:[a-f0-9]{0,4}:){2,7}[a-f0-9]{1,4}"
    # Keep worker.py:42 but hide multi-label domains such as api.example.com.py:443.
    r"|(?!\d+:|[\w-]+\.py:\d+\b|[\w.-]+\.(?:json|js|ya?ml):\d+\b)"
    r"(?:\[[\w:.%-]+\]|[\w-][\w.-]*))"
    # A decimal point belongs to the number. A final period ends the sentence.
    r":[0-9]{1,5}\b(?!\.?\d))"
    # Let the endpoint rule above see ports first. A bare address needs
    # context so version numbers and source locations stay readable.
    r"|(?P<address>(?:(?<=\bpeer[ \t])|(?<=\())"
    r"(?:\d+(?:\.\d+){3}\.*|[\da-f]*:[\da-f:.]+(?:%[\w.-]+)?))(?=[\s,;)!?]|$)"
    # A Python prefix can open a string, but inside 'Zq7 R's/a.mp3'
    # the same letters belong to the folder.
    rf"|(?P<prefix>\b{_STRING_PREFIX}'(?=[^\W\d_]))"
    rf"""|(?P<apostrophe>{_WORD_APOSTROPHE}|'"'"')"""
    r"""|(?P<format>(?<=['"\s])(?:%d/%d|\{\w+\}/\{\w+\})(?=['"\s:.,;!?]))"""
    r"|(?P<count>(?<!\S)\(?(?:[0-9]+/[0-9]+|N/A)(?=[.,;:)]?(?:\s|$)))"
    r"|(?P<ratio>(?<!\S)[a-z]/[a-z](?=[.,;:)]?(?:\s|$)))"
    # Consume runs of host suffix punctuation as a single gap.
    r"|(?P<punctuation>\.{2,}|\]{2,})"
    r"""|(?P<quote>['"])|(?P<separator>[\\/])|\s+""", re.I)
_HOST_VALUE = re.compile(r"(?P<name>\w[\w.-]*|\[[\w:.%-]+\])(?::\d+)?|[a-f0-9]*:[a-f0-9:]+(?:%[\w.-]+)?", re.I)
_COUNT_RESULT = re.compile(r"^([^\\/\n]*\bexpected [0-9]+/[0-9]+\b[^\n]*, got [0-9]+)/([0-9]+)$")

# Closed word sets for the post-redaction restore pass (#3157, #3158, #3161).
# The restore pass only ever reveals words from these closed sets (or a small
# decimal count directly before a closed count noun).
_PROSE_COLON_STATUS_WORDS = frozenset((
    'timeout', 'cancel', 'cancelled', 'canceled',
    'request', 'requested', 'interrupt', 'interrupted',
    'abort', 'aborted',
))
_HOST_STATUS_WORDS = frozenset((
    'failed', 'closed', 'refused', 'lost', 'reset', 'dropped',
    'unreachable', 'aborted', 'interrupted', 'terminated',
    'disconnected', 'unavailable',
))
_READABLE_COUNT_SINGULAR = frozenset((
    'worker', 'conflict', 'server', 'host', 'node',
    'speaker', 'peer', 'chunk', 'file',
))
_READABLE_COUNT_PLURAL = frozenset((
    'workers', 'conflicts', 'servers', 'hosts', 'nodes',
    'speakers', 'peers', 'chunks', 'files',
))
_READABLE_COUNT_NOUNS = _READABLE_COUNT_SINGULAR | _READABLE_COUNT_PLURAL
_PROSE_USER_FOLLOWERS = frozenset((
    'during', 'before', 'after', 'while', 'on', 'at',
    'with', 'without', 'request', 'action', 'cancel',
))
_SSH_AUTH_KEYWORDS = frozenset(('authenticating', 'authenticated', 'invalid'))

# Strict H1 boundary: punctuation counts only when followed by whitespace or EOL.
_STRICT_BOUNDARY = r"(?=(?:[ \t]+|$|[,;!?).](?:[ \t]|$)))"
_STRICT_COUNT_BOUNDARY = r"(?=(?:[ \t]+|$|[,;!?).:](?:[ \t]|$)))"
_STRICT_BOUNDARY_RE = re.compile(r"(?:[ \t]+|$|[,;!?).](?:[ \t]|$))")
_STRICT_END_OR_PUNCT = re.compile(r"(?:$|[,;!?).](?:[ \t]|$))")
_HOST_STATUS_FOLLOW = re.compile(r"(?:[ \t]+(?!\s|port\s+\d+\b)|$|[,;!?).](?:[ \t]|$))", re.I)
_TIMED_OUT_FOLLOW = re.compile(r"[ \t]+out(?=(?:[ \t]+(?!\s|port\s+\d+\b)|$|[,;!?).](?:[ \t]|$)))", re.I)
_PROSE_COLON_LEAD = re.compile(r"(?:^|[\s(\[{;,])(?:Connection[ \t]+)?(?:cancell?ed|closed)[ \t]+by[ \t]+$", re.I)
_PROSE_COLON_FIELD = re.compile(r"^(?:user|host)[ \t]*:[ \t]*([a-z]+)$", re.I)
_PROSE_COLON_AFTER_USER = re.compile(rf":[ \t]*([a-z]+){_STRICT_BOUNDARY}", re.I)
_PROSE_USER_FOLLOW_RE = re.compile(rf"[ \t]+([a-z]+){_STRICT_BOUNDARY}", re.I)
_COUNT_PREFIX_RE = re.compile(r"^(?:connect(?:ion|ing) to|Connection refused by|Failed to resolve)[ \t]+$", re.I)
_COUNT_NOUN_FOLLOW = re.compile(rf"[ \t]+([a-z]+){_STRICT_COUNT_BOUNDARY}", re.I)
_HOST_STATUS_PREFIX_RE = re.compile(r"^connect(?:ion|ing)?[ \t]+to[ \t]+host[ \t]+$", re.I)
_CONN_CLOSED_BY_RE = re.compile(r"^Connection (?:closed|reset) by[ \t]+$", re.I)
_USER_WORD_AFTER_RE = re.compile(r"[ \t]+user(?=[ \t]+)", re.I)
_SPACES_RE = re.compile(r"[ \t]+")

# Additive pass helpers (#3157, #3161): strictly more redacting than origin/main.
_SSH_AUTH_NON_HOST_RE = re.compile(
    r"(?:port[ \t]+\d+\b|\[preauth\](?=[\s,;)}!?]|$)"
    r"|(?:in|from|to|then|and|or|during|before|after|while|cannot|open|lock)(?=[ \t]|$)"
    r"|connect(?:ion|ing)?(?=[ \t]|$)|ssh(?=[ \t]|$)|cancell?ed(?=[ \t]|$)|error(?=[ \t]*:)"
    rf"|(?:{'|'.join(sorted(_HOST_STATUS_WORDS))}|timed[ \t]+out)"
    r"(?=(?:[ \t]+(?!\s|port\s+\d+\b)|$|[,;!?).](?:[ \t]|$)))"
    r"|(?:user|host(?:name)?|server_hostname|remote_host|host_name)[ \t]*[:=])",
    re.I,
)
_SSH_QUOTED_SINGLE = rf"(?:\\\\|\\'(?=\w)|\\[^'\n;:=\\/)\]]|{_WORD_APOSTROPHE}|[^'\\\n;:=\\/)\]])*"
_SSH_QUOTED_DOUBLE = r'(?:\\\\|\\"(?=\w)|\\[^"\n;:=\\/)\]]|[^"\\\n;:=\\/)\]])*'
_SSH_AUTH_TAIL_RE = re.compile(
    r"(?P<space>[ \t]+)"
    rf"""(?:(?:'(?P<sq>{_SSH_QUOTED_SINGLE})'|"(?P<dq>{_SSH_QUOTED_DOUBLE})")|(?P<user>[^\s,;)}}]+))""",
    re.I,
)
_SSH_AUTH_HOST_RE = re.compile(
    r"(?:[ \t]+(?:from[ \t]+)?|[,)][ \t]*from[ \t]+)(?P<host>[\w@.:%\[\]-]+)(?=[\s,;)}!?]|$)(?![ \t]*=)",
    re.I,
)
_SSH_CONN_TAIL_RE = re.compile(
    r"(?P<space>[ \t]+)(?!port[ \t]+\d+\b)(?P<user>[^\s,;)}:/\\]+)[ \t]+"
    r"(?P<open>\([ \t]*)?(?P<host>[\w@.:%\[\]-]+)(?(open)[ \t]*\)|(?=[\s,;)}!?]|$))(?![ \t]*=)",
    re.I,
)
_SSH_SINGLE_HOST_RE = re.compile(
    r"(?P<space>[ \t]+)(?P<host>[\w@.:%\[\]-]+)(?=[\s,;)}!?]|$)(?![ \t]*=)",
    re.I,
)
_SSH_LIST_TOKEN_RE = re.compile(r"(?P<host>[\w@.:%\[\]-]+)(?=[\s,;)}!?]|$)(?![ \t]*=)")
_SSH_CLOSE_RE = re.compile(r"[ \t]*\)(?![ \t]*=)")
_SSH_LABEL_VALUE_RE = re.compile(r"[ \t]+(?:[0-9]+|[a-zA-Z-]+(?:[ \t]+[a-zA-Z-]+)*)(?=[ \t]*,)")
_SSH_LIST_STATUS_RE = re.compile(r"(?:timed[ \t]+out|closed)(?=[ \t]*,)", re.I)
_SSH_LIST_SUFFIX_RE = re.compile(r"[.:]+")
_SSH_ERRNOS = frozenset(errno.errorcode.values()) | {'E2BIG', 'ECONNRESET', 'ETIMEDOUT', 'EPIPE'}
_SSH_DIAGNOSTIC_RE = re.compile(
    r"(?:HTTP|TLS|SSL|SSH|OpenSSH|SFTP|SOCKS?)v?\d+(?:\.\d+)*"
    r"|v\d+(?:\.\d+)+|IPv[46]|(?:TCP|UDP|QUIC)\d+"
    r"|(?:err(?:or|no)?|wsa)-?\d+|(?-i:EAI\d+|E\d{2,})",
    re.I,
)
_SHORT_HOST_RE = re.compile(r"[^\W_]+(?:-+[^\W_]+)*")
_ENDPOINT_SLOT_KINDS = frozenset(('login', 'endpoint', 'url', 'address'))
_SSH_ROLE_HOST_RE = re.compile(
    r"\bConnection (?:closed|reset) by[ \t]+"
    r"(?:(?:peer|server|remote)[ \t]+(?P<open>\([ \t]*)?|(?P<bare_open>\([ \t]*))",
    re.I,
)
_COUNT_HOST_RE = re.compile(
    r"[ \t]+(?:[a-z-]+[ \t]+)*(?P<noun>[a-z]+)[ \t]*\((?P<host>[\w@.:%\[\]-]+)\)", re.I,
)
_PORT_FOLLOW_RE = re.compile(r"[ \t]+port[ \t]+\d+\b", re.I)
_BRACKET_HOST_RE = re.compile(r"\[[\w:.%-]+\]", re.I)
# Accept Unicode letters after a dot without treating versions like TLS1.3 as hosts.
_DOT_WORD_RE = re.compile(r"\.[^\W\d_]|^\d+(?:\.\d+){3}\.?$")
_PORT_ADDRESS_RE = re.compile(
    r"(?<![\w.:-])(?:\d+(?:\.\d+){3}|\[[\da-f:.]+(?:%[\w.-]+)?\]|[\da-f]*:[\da-f:.]+(?:%[\w.-]+)?)(?=[ \t]+port[ \t]+\d+\b)",
    re.I,
)


def _get_host_repeats(value, implicit):
    # An unlabelled plain word before "failed" can be prose.
    if implicit and value.isalpha():
        return ()
    name, _, address = value.partition(' (')
    if address.endswith(')') and _HOST_VALUE.fullmatch(name):
        try:
            ipaddress.ip_address(address[:-1])
        except ValueError:
            return ()
        return (name, address[:-1])
    host = _HOST_VALUE.fullmatch(value)
    if host:
        name = host['name'] or value
        if name == 'None' or name.isdecimal():
            return ()
        if name.startswith('[') and ':' in name:
            return (name, name[1:-1])
        return (name,)
    # Reuse a malformed quoted host only as one phrase, never its words.
    if re.fullmatch(r'[\w.-]+(?:[ \t]+[\w.-]+)+', value) and any(c.isdigit() for c in value):
        return (value,)
    return ()


def _get_user_repeats(value):
    """Reuse user values that carry letters plus a digit or dot; skip plain words and bare numbers."""
    if (re.fullmatch(r'[\w.-]+', value) and any(c.isalpha() for c in value)
            and any(c.isdigit() or c == '.' for c in value)):
        return (value,)
    if (re.fullmatch(r'[\w.-]+(?:[ \t]+[\w.-]+)+', value)
            and any(c.isalpha() for c in value) and any(c.isdigit() for c in value)):
        return (value,)
    return ()


def _get_ignorecase_class_key(ch):
    lowered = ch.lower()
    if len(lowered) != 1:
        # U+0130's full lowercase expands to 'i' plus a combining dot. Its simple
        # lowercase is the single-character member matching it under re.I.
        simple_lower = next(
            (part for part in lowered if re.fullmatch(re.escape(ch), part, re.I)),
            None,
        )
        if simple_lower is None:
            raise ValueError(f'no single-character lowercase for {ch!r}')
        lowered = simple_lower
    return lowered.upper()


def _is_token_edge(ch):
    return ch.isalnum() or ch in '_-'


# Code-point ranges that hold every cased character of the listed Unicode
# versions (Python 3.10 to 3.14). Avoids scanning 1.1M code points on cold
# start; falls back to full scan on any other Unicode version.
_CASED_RANGES_UNICODE = ('13.0.0', '14.0.0', '15.0.0', '15.1.0', '16.0.0')
_CASED_RANGES = (
    (65, 670), (837, 1415), (4256, 4351), (5024, 5117), (7296, 7359),
    (7545, 7566), (7680, 8188), (8486, 8580), (9398, 9449), (11264, 11565),
    (42560, 42651), (42786, 42998), (43859, 43967), (64256, 64279),
    (65313, 65370), (66560, 66639), (66736, 66811), (66928, 67004),
    (68736, 68850), (68944, 68965), (68976, 68997), (71840, 71903),
    (93760, 93823), (125184, 125251),
)


def _build_ignorecase_fold_rules():
    """Build the edge-preserving fold table, split patterns and literal search map.

    Public str case mappings define CPython's single-character re.I equivalence:
    simple lowercase, then characters with the same uppercase. Each equivalence
    class folds to one representative per [\\w-] edge value, so folded text keeps
    the original edge test. Surrogates and uncased characters are singletons.
    """
    ranges = (
        _CASED_RANGES
        if unicodedata.unidata_version in _CASED_RANGES_UNICODE
        else ((0, 0x10FFFF),)
    )
    groups = {}
    for start, stop in ranges:
        for ordinal in range(start, stop + 1):
            if 0xD800 <= ordinal <= 0xDFFF:
                continue
            ch = chr(ordinal)
            if (ch.lower() == ch and ch.upper() == ch and ch.title() == ch
                    and ch.casefold() == ch):
                continue
            groups.setdefault(_get_ignorecase_class_key(ch), []).append(ch)
    table = {}
    pattern_chars = {}
    search_table = {}
    for members in groups.values():
        by_edge = {}
        for ch in members:
            by_edge.setdefault(_is_token_edge(ch), []).append(ch)
        folded = []
        for subgroup in by_edge.values():
            candidates = subgroup
            if len(by_edge) > 1:
                # The only class that mixes [\w-] membership is Greek iota:
                # U+0345 is not a word character; U+0399, U+03B9 and U+1FBE are.
                # Keep the lowercase letter as the word-character representative.
                candidates = [ch for ch in subgroup if ch.islower()] or subgroup
            representative = min(candidates)
            folded.append(representative)
            for ch in subgroup:
                if ch != representative:
                    table[ord(ch)] = ord(representative)
        if len(folded) > 1:
            ordered = sorted(folded, key=lambda ch: (not _is_token_edge(ch), ch))
            fragment = '[' + ''.join(re.escape(ch) for ch in ordered) + ']'
            for representative in folded:
                pattern_chars[representative] = fragment
            # Literal searches can merge both edge values. Regex lookarounds
            # still need the two distinct representatives on the folded text.
            search_table[ord(ordered[1])] = ord(ordered[0])
    return table, pattern_chars, search_table


@functools.lru_cache(maxsize=1)
def _get_ignorecase_fold_rules():
    return _build_ignorecase_fold_rules()


def _get_ignorecase_fold_table():
    return _get_ignorecase_fold_rules()[0]


def _get_ignorecase_pattern_chars():
    return _get_ignorecase_fold_rules()[1]


def _find_token_spans(folded_text, search_text, search_tokens):
    """Return sorted, merged (start, end, max_tok_len) spans of whole-token matches."""
    text_len = len(search_text)
    goto = [{}]
    out_len = [0]
    for tok in search_tokens:
        state = 0
        for ch in tok:
            nxt = goto[state].get(ch)
            if nxt is None:
                nxt = len(goto)
                goto[state][ch] = nxt
                goto.append({})
                out_len.append(0)
            state = nxt
        out_len[state] = len(tok)
    num_states = len(goto)
    fail = [0] * num_states
    dict_link = [0] * num_states
    order = [0] * num_states
    head = 0
    tail = 0
    for nxt in goto[0].values():
        order[tail] = nxt
        tail += 1
    while head < tail:
        state = order[head]
        head += 1
        for ch, nxt in goto[state].items():
            f = fail[state]
            while f and ch not in goto[f]:
                f = fail[f]
            f = goto[f].get(ch, 0)
            fail[nxt] = f
            dict_link[nxt] = f if out_len[f] else dict_link[f]
            order[tail] = nxt
            tail += 1
    spans = []
    state = 0
    for end, ch in enumerate(search_text, 1):
        nxt = goto[state].get(ch)
        while nxt is None and state:
            state = fail[state]
            nxt = goto[state].get(ch)
        if nxt is not None:
            state = nxt
        hit = state if out_len[state] else dict_link[state]
        if hit and (end == text_len or not _is_token_edge(folded_text[end])):
            while hit:
                tok_len = out_len[hit]
                start = end - tok_len
                hit = dict_link[hit]
                if start == 0 or not _is_token_edge(folded_text[start - 1]):
                    spans.append((start, end, tok_len))
                    break
    if not spans:
        return []
    spans.sort()
    merged = [spans[0]]
    for start, end, tok_len in spans[1:]:
        prev_start, prev_end, prev_len = merged[-1]
        if start < prev_end:
            merged[-1] = (prev_start, max(prev_end, end), max(prev_len, tok_len))
        else:
            merged.append((start, end, tok_len))
    return merged


def redact_known_tokens(text, tokens, replacement='<redacted>'):
    """Replace whole-token occurrences of known private identifiers, merging overlaps."""
    ordered = sorted({item for item in tokens if item}, key=lambda item: (-len(item), item))
    if not ordered or not text:
        return text
    table, _pattern_chars, search_table = _get_ignorecase_fold_rules()
    folded_text = text.translate(table)
    search_text = folded_text.translate(search_table)
    search_tokens = sorted(
        {item.translate(table).translate(search_table) for item in ordered},
        key=lambda item: (-len(item), item),
    )
    spans = _find_token_spans(folded_text, search_text, search_tokens)
    if not spans:
        return text
    folded_replacement = replacement.translate(table)
    search_replacement = folded_replacement.translate(search_table)
    rep_len = len(search_replacement)
    rep_hits = [tok for tok in search_tokens if len(tok) < rep_len and tok in search_replacement]
    rep_cache = {}

    def _effective_replacement(max_tok_len):
        if not rep_hits:
            return replacement
        cached = rep_cache.get(max_tok_len)
        if cached is not None:
            return cached
        shorter = [tok for tok in search_tokens if len(tok) < max_tok_len]
        if not shorter:
            rep_cache[max_tok_len] = replacement
            return replacement
        cur = replacement
        f_cur = folded_replacement
        s_cur = search_replacement
        for tok in shorter:
            if tok not in s_cur:
                continue
            tok_spans = _find_token_spans(f_cur, s_cur, (tok,))
            if not tok_spans:
                continue
            pieces = []
            f_pieces = []
            s_pieces = []
            pos = 0
            for s, e, _ in tok_spans:
                pieces.append(cur[pos:s])
                pieces.append(replacement)
                f_pieces.append(f_cur[pos:s])
                f_pieces.append(folded_replacement)
                s_pieces.append(s_cur[pos:s])
                s_pieces.append(search_replacement)
                pos = e
            pieces.append(cur[pos:])
            f_pieces.append(f_cur[pos:])
            s_pieces.append(s_cur[pos:])
            cur = ''.join(pieces)
            f_cur = ''.join(f_pieces)
            s_cur = ''.join(s_pieces)
        rep_cache[max_tok_len] = cur
        return cur

    pieces = []
    pos = 0
    for start, end, max_tok_len in spans:
        pieces.append(text[pos:start])
        pieces.append(_effective_replacement(max_tok_len))
        pos = end
    pieces.append(text[pos:])
    return ''.join(pieces)


def _encode_slot_marker(marker, slot_id):
    bits = bin(slot_id)[2:].replace('0', '\x01').replace('1', '\x02')
    return marker + bits + marker


def _decode_slot_id(bits):
    return int(bits.replace('\x01', '0').replace('\x02', '1'), 2)


def _has_odd_trailing_backslashes(text):
    count = 0
    idx = len(text) - 1
    while idx >= 0 and text[idx] == '\\':
        count += 1
        idx -= 1
    return (count % 2) == 1


def _find_open_curly_quote(prefix, rest):
    """Return index of outermost unclosed curly quote in prefix before a path cut, or None."""
    if '\u2018' not in prefix and '\u201c' not in prefix:
        return None
    unmatched_rdquote = rest.count('\u201d') > rest.count('\u201c')
    last_lquote = prefix.rfind('\u2018')
    last_ldquote = prefix.rfind('\u201c')
    stack = []
    for idx, ch in enumerate(prefix):
        if ch in ('\u2018', '\u201c'):
            stack.append((ch, idx))
        elif ch == '\u201d':
            if stack and stack[-1][0] == '\u201c':
                if len(stack) == 1 and unmatched_rdquote and idx > last_ldquote:
                    continue
                stack.pop()
        elif ch == '\u2019':
            if stack and stack[-1][0] == '\u2018':
                if _DECADE.match(prefix, idx + 1):
                    continue
                if idx > 0 and (prefix[idx - 1].isalnum() or prefix[idx - 1] == '_'):
                    if idx + 1 < len(prefix) and prefix[idx + 1].isalpha():
                        continue
                    if idx > last_lquote:
                        continue
                stack.pop()
    return stack[0][1] if stack else None


def _absorb_escaped_quoted_tails(line, marker, slots, slot_re):
    """Absorb escaped-quote fragments up to a real closing quote without crossing any marker."""
    if marker not in line:
        return line
    out = []
    pos = 0
    n = len(line)
    for match in slot_re.finditer(line):
        if match.start() < pos:
            continue
        out.append(line[pos:match.start()])
        out.append(match[0])
        pos = match.end()
        bits = match[1]
        if bits == '\x03':
            continue
        slot = slots[_decode_slot_id(bits)]
        quote_char = slot['escaped_quote']
        if not quote_char or pos >= n:
            continue
        first = line[pos]
        if first.isspace() or first in ',;)]}|&:/' or line.startswith(marker, pos):
            continue
        # Scan linearly for the real closing quote, never crossing a marker.
        limit = line.find(marker, pos)
        if limit < 0:
            limit = n
        idx = pos
        close_end = None
        while idx < limit:
            ch = line[idx]
            if ch == '\\':
                idx += 2
                continue
            if ch == quote_char:
                if (quote_char == "'" and idx > pos and idx + 1 < limit
                        and (line[idx - 1].isalnum() or line[idx - 1] == '_')
                        and line[idx + 1].isalpha()):
                    idx += 1
                    continue
                close_end = idx + 1
                break
            idx += 1
        if close_end is not None:
            pos = close_end
    out.append(line[pos:])
    return ''.join(out)


def _get_url_trailing_delimiter(token):
    """Return trailing list or outer closing-paren delimiters consumed by a URL token."""
    comma = ',' if token.endswith(',') else ''
    body = token[:-1] if comma else token
    tail = len(body.rstrip('.:;'))
    close_start = len(body[:tail].rstrip(')'))
    depth = 0
    for ch in body[:close_start]:
        if ch == '(':
            depth += 1
        elif ch == ')' and depth:
            depth -= 1
    extra = tail - close_start - depth
    return body[tail - extra:] + comma if extra > 0 else comma


def _strip_host_suffix(host):
    start = host.find(']') + 1 if '[' in host else 0
    end = start + len(host[start:].rstrip('.:]'))
    # Keep a compressed IPv6 ending, but register "mx9::" as "mx9".
    if end and host.startswith('::', end):
        try:
            ipaddress.IPv6Address(host[:end + 2].rsplit('@', 1)[-1])
        except ValueError:
            pass
        else:
            end += 2
    return host[:end]


def _has_host_evidence(host, *, allow_digit=True):
    return (
        _BRACKET_HOST_RE.fullmatch(host) is not None
        or _DOT_WORD_RE.search(host) is not None
        or any(c in ':@%' or (allow_digit and c.isdigit()) for c in host)
    )


def _is_ssh_host(line, match, *, allow_digit=True):
    """Require host evidence where a connection message can also be prose."""
    host = _strip_host_suffix(match['host'])
    return bool(host) and (
        _PORT_FOLLOW_RE.match(line, match.end()) is not None
        or _has_host_evidence(host, allow_digit=allow_digit)
    )


def _get_additive_ssh_and_port_redactions(line, marker, plain_marker, slots, slot_re):
    """Apply additive #3157 SSH auth/user-conn and bare IP-before-port redactions on Pass-1 output.

    Returns (line, new_hosts, restorable_slot_ids); inputs are not mutated (Rule 17).
    """
    extra_hosts = set()
    ssh_restorable_slots = set()

    def redact_host(raw_host):
        host = _strip_host_suffix(raw_host)
        extra_hosts.update(_get_host_repeats(host.rsplit('@', 1)[-1], False))
        return plain_marker + raw_host[len(host):]

    def is_diagnostic(host):
        return host in _SSH_ERRNOS or _SSH_DIAGNOSTIC_RE.fullmatch(host) is not None

    def is_colon_label(raw, host):
        return (
            raw.endswith(':')
            and not raw.endswith('::')
            and (is_diagnostic(host) or not _has_host_evidence(host))
        )

    def is_list_item(candidate, end_limit):
        if candidate is None:
            return False
        raw = candidate['host']
        host = _strip_host_suffix(raw)
        if not host or _SSH_AUTH_NON_HOST_RE.match(line, candidate.start('host'), end_limit):
            return False
        return not is_colon_label(raw, host)

    def next_marker(pos):
        limit = line.find(marker, pos)
        return len(line) if limit < 0 else limit

    def match_endpoint_slot(pos, wrapped):
        marked = slot_re.match(line, pos)
        if marked is None or marked[0] == plain_marker:
            return None
        if slots[_decode_slot_id(marked[1])]['kind'] not in _ENDPOINT_SLOT_KINDS:
            return None
        after = marked.end()
        if suffix := _SSH_LIST_SUFFIX_RE.match(line, after):
            after = suffix.end()
        if wrapped and _SSH_CLOSE_RE.match(line, after) is None:
            return None
        return after, next_marker(after)

    def scan_continuations(pos, end_limit):
        # A quoted host or user can leave punctuation outside its slot.
        if suffix := _SSH_LIST_SUFFIX_RE.match(line, pos):
            pos = suffix.end()
        # Move over separators and ports without rewriting them. A closing
        # parenthesis can itself introduce the next item, even without a comma.
        while pos < end_limit:
            separated = False
            while pos < end_limit:
                port = _PORT_FOLLOW_RE.match(line, pos, end_limit)
                if port:
                    pos = port.end()
                elif line[pos] in ',)':
                    pos += 1
                elif spaces := _SPACES_RE.match(line, pos, end_limit):
                    pos = spaces.end()
                    continue
                else:
                    break
                separated = True
            wrapped = line.startswith('(', pos, end_limit)
            if not (separated or wrapped):
                break
            if wrapped:
                pos += 1
                if spaces := _SPACES_RE.match(line, pos, end_limit):
                    pos = spaces.end()
            # Cross only endpoint slots. A field or a new SSH message ends the list.
            if slot_hit := match_endpoint_slot(pos, wrapped):
                pos, end_limit = slot_hit
                yield None, None, True
                continue
            if status := _SSH_LIST_STATUS_RE.match(line, pos):
                pos = status.end()
                continue
            item = _SSH_LIST_TOKEN_RE.match(line, pos, end_limit)
            if item is None:
                break
            pos = item.end()
            close = _SSH_CLOSE_RE.match(line, pos, end_limit) if wrapped else None
            if wrapped and not close:
                break
            raw = item['host']
            host = _strip_host_suffix(raw)
            if not host:
                continue
            # Skip the status value independently of whether its label is a host.
            if raw.endswith(':') and not raw.endswith('::') and (status := _SSH_LABEL_VALUE_RE.match(line, pos)):
                pos = status.end()
            if not is_list_item(item, end_limit):
                if not raw.endswith(':'):
                    break
                continue
            if is_diagnostic(host):
                continue
            has_port = close is not None and _PORT_FOLLOW_RE.match(line, close.end(), end_limit) is not None
            yield item, host, has_port or line[item.start() - 1] in ',)'

    def append_continuations(start, end_limit, host_count):
        candidates = []
        for item, host, explicit in scan_continuations(start, end_limit):
            if item is None:  # Already masked in Pass 1.
                host_count += 1
            elif explicit or _is_ssh_host(line, item, allow_digit=False):
                host_count += 1
                candidates.append((item, True))
            elif (_SHORT_HOST_RE.fullmatch(host) and any(c.isalpha() for c in host)
                  and any(c.isdigit() for c in host)):
                candidates.append((item, False))

        # A later endpoint can establish the list for an earlier short name.
        for item, definite in candidates:
            if definite or host_count >= 2:
                out.append(line[start:item.start()])
                out.append(redact_host(item['host']))
                start = item.end()
        return start

    def append_hosts(first, end_limit):
        out.append(redact_host(first['host']))
        return append_continuations(first.end('host'), end_limit, 1)

    # Plain roles like "peer" stay visible in Pass 1, so they have no slot.
    if 'connection ' in line.lower():
        out = []
        pos = 0
        line_len = len(line)
        for role in _SSH_ROLE_HOST_RE.finditer(line):
            start = role.end()
            wrapped = bool(role['open'] or role['bare_open'])
            if slot_hit := match_endpoint_slot(start, wrapped):
                after, end_limit = slot_hit
                out.append(line[pos:after])
                pos = append_continuations(after, end_limit, 1)
                continue
            item = _SSH_LIST_TOKEN_RE.match(line, start)
            if item is None:
                continue
            close = _SSH_CLOSE_RE.match(line, item.end()) if wrapped else None
            if wrapped and close is None:
                continue
            host = _strip_host_suffix(item['host'])
            if not host or is_diagnostic(host):
                out.append(line[pos:item.end('host')])
                pos = append_continuations(item.end('host'), line_len, 0)
                continue
            has_port = close is not None and _PORT_FOLLOW_RE.match(line, close.end()) is not None
            if (not is_list_item(item, line_len)
                    or (not has_port and not _is_ssh_host(line, item, allow_digit=False))):
                continue
            out.append(line[pos:item.start('host')])
            pos = append_hosts(item, line_len)
        if pos:
            out.append(line[pos:])
            line = ''.join(out)

    if marker in line:
        out = []
        pos = 0
        line_len = len(line)

        for match in slot_re.finditer(line):
            bits = match[1]
            if bits == '\x03':
                continue
            slot_id = _decode_slot_id(bits)
            slot = slots[slot_id]
            if slot['kind'] != 'ssh':
                continue
            after = match.end()
            if _is_count_slot(
                slot['ssh_prefix'],
                slot['raw_value'],
                is_bare=slot['is_bare'],
                had_colon=slot['had_colon'],
                suffix=slot['suffix'],
            ):
                counted = _COUNT_HOST_RE.match(line, after)
                if (counted and counted['noun'].lower() in _READABLE_COUNT_NOUNS
                        and _is_ssh_host(line, counted)):
                    out.append(line[pos:counted.start('host')])
                    out.append(redact_host(counted['host']))
                    pos = counted.end('host')
                continue
            if not _CONN_CLOSED_BY_RE.match(slot['ssh_prefix']):
                continue
            keyword = slot['raw_value'].lower()
            end_limit = next_marker(after)
            out.append(line[pos:after])
            pos = append_continuations(after, end_limit, 1)
            if pos != after or not slot['is_bare']:
                continue
            # Shape A: Connection closed/reset by <authenticating|authenticated|invalid> user ...
            if keyword in _SSH_AUTH_KEYWORDS:
                user_word = _USER_WORD_AFTER_RE.match(line, after)
                if user_word is None:
                    continue
                tail_start = user_word.end()
                space_match = _SPACES_RE.match(line, tail_start)
                if space_match is None:
                    continue
                after_space = space_match.end()
                if line.startswith(marker, after_space):
                    # origin/main already redacted what followed `user ` (e.g. `host: ...`).
                    ssh_restorable_slots.add(slot_id)
                    continue
                # Match the user token without crossing any marker.
                user_match = _SSH_AUTH_TAIL_RE.match(line, tail_start, end_limit)
                if user_match is None:
                    continue
                out.append(user_word[0])
                out.append(user_match['space'])
                quoted = user_match['sq'] is not None or user_match['dq'] is not None
                raw_user = (user_match['sq'] if user_match['sq'] is not None
                            else user_match['dq'] if user_match['dq'] is not None
                            else user_match['user'])
                abs_user_end = user_match.end()
                host_match = _SSH_AUTH_HOST_RE.match(line, abs_user_end, end_limit)
                if is_list_item(host_match, end_limit):
                    extra_hosts.update(_get_user_repeats(raw_user))
                    out.append(plain_marker + line[abs_user_end:host_match.start('host')])
                    pos = append_hosts(host_match, end_limit)
                else:
                    trimmed_user = raw_user if quoted else raw_user.rstrip('.;!?')
                    user_suffix = '' if quoted else raw_user[len(trimmed_user):]
                    extra_hosts.update(_get_user_repeats(trimmed_user))
                    if not quoted:
                        extra_hosts.update(_get_host_repeats(trimmed_user.rsplit('@', 1)[-1], False))
                    out.append(plain_marker + user_suffix)
                    pos = append_continuations(abs_user_end, end_limit, 0)
                ssh_restorable_slots.add(slot_id)
            # Shape B: a username and host, or just a host, after "by user".
            elif keyword == 'user':
                for pattern in (_SSH_CONN_TAIL_RE, _SSH_SINGLE_HOST_RE):
                    candidate = pattern.match(line, after, end_limit)
                    if (not is_list_item(candidate, end_limit)
                            or is_diagnostic(_strip_host_suffix(candidate['host']))
                            or not _is_ssh_host(line, candidate)):
                        continue
                    # An alphanumeric name before an already hidden field
                    # is a username, not a standalone endpoint.
                    if (pattern is _SSH_SINGLE_HOST_RE and candidate['host'].isalnum()
                            and end_limit < line_len and not line[candidate.end():end_limit].strip()):
                        continue
                    if pattern is _SSH_CONN_TAIL_RE:
                        extra_hosts.update(_get_user_repeats(candidate['user']))
                        out.append(candidate['space'] + plain_marker + line[candidate.end('user'):candidate.start('host')])
                    else:
                        out.append(candidate['space'])
                    pos = append_hosts(candidate, end_limit)
                    ssh_restorable_slots.add(slot_id)
                    break
            elif keyword == 'remote':
                candidate = _SSH_SINGLE_HOST_RE.match(line, after, end_limit)
                if (is_list_item(candidate, end_limit)
                        and not is_diagnostic(_strip_host_suffix(candidate['host']))
                        and _is_ssh_host(line, candidate, allow_digit=False)):
                    out.append(candidate['space'])
                    pos = append_hosts(candidate, end_limit)
        if pos:
            out.append(line[pos:])
            line = ''.join(out)

    # Shape C: bare IPv4 or bare/bracketed IPv6 before `port N` anywhere on the line (#3157, L3).
    if 'port' in line.lower():
        def _replace_port_address(match):
            raw = match[0]
            unbracketed = raw[1:-1] if raw.startswith('[') and raw.endswith(']') else raw
            try:
                ipaddress.ip_address(unbracketed)
            except ValueError:
                return raw
            extra_hosts.add(raw)
            if unbracketed != raw:
                extra_hosts.add(unbracketed)
            return plain_marker

        line = _PORT_ADDRESS_RE.sub(_replace_port_address, line)
    # Keep `port` out of Pass 2d host names so the `port` field label stays
    # readable when a user is named `port`. The port guard is already decided
    # before Pass 2d.
    extra_hosts = {name for name in extra_hosts if name.lower() != 'port'}
    return line, extra_hosts, ssh_restorable_slots


def _get_host_status_restorable_slots(lines, slots, slot_re):
    """Decide Shape 2 and timed-out restores on text before Pass 2d can hide a port."""
    restorable = set()
    for line in lines:
        for match in slot_re.finditer(line):
            bits = match[1]
            if bits == '\x03':
                continue
            slot_id = _decode_slot_id(bits)
            slot = slots[slot_id]
            val_lower = slot['raw_value'].lower()
            after_pos = match.end()
            if (val_lower in _HOST_STATUS_WORDS
                    and _HOST_STATUS_FOLLOW.match(line, after_pos) is not None):
                restorable.add(slot_id)
            if val_lower == 'timed' and _TIMED_OUT_FOLLOW.match(line, after_pos) is not None:
                restorable.add(slot_id)
    return restorable


def _is_count_slot(ssh_prefix, value, *, is_bare, had_colon, suffix):
    """Return True if a token is a bare small decimal count after a count prefix."""
    return (
        is_bare
        and not had_colon
        and not suffix
        and bool(ssh_prefix)
        and _COUNT_PREFIX_RE.match(ssh_prefix) is not None
        and value.isascii()
        and value.isdecimal()
        and len(value) <= 6
    )


def _restore_closed_set_words(line, marker, slots, slot_re, ssh_restorable_slots,
                              host_status_restorable_slots):
    """Restore only closed-set readable words or counts in anchored readable shapes."""
    if marker not in line:
        return line

    def _replace_slot(match):
        bits = match[1]
        if bits == '\x03':
            return '<redacted>'
        slot_id = _decode_slot_id(bits)
        slot = slots[slot_id]
        if not slot['is_bare']:
            return '<redacted>'
        after_pos = match.end()
        kind = slot['kind']

        # Shape 5 (and 4b): SSH auth/user-conn keyword verified by additive Pass 2c.
        if slot_id in ssh_restorable_slots:
            return slot['raw_value']

        # Shape 1: Cancelled/Closed by user:/host: <closed status word> (#3161).
        if kind in ('user', 'host') and not slot['had_colon']:
            lead_start = max(0, match.start() - 48)
            if _PROSE_COLON_LEAD.search(line, lead_start, match.start()):
                field_match = _PROSE_COLON_FIELD.match(slot['raw_body'])
                if (field_match is not None
                        and field_match[1].lower() in _PROSE_COLON_STATUS_WORDS
                        and _STRICT_BOUNDARY_RE.match(line, after_pos) is not None):
                    return slot['raw_body']
            return '<redacted>'

        if kind != 'ssh':
            return '<redacted>'

        ssh_prefix = slot['ssh_prefix']
        val_lower = slot['raw_value'].lower()

        # Shape 2: connect(ion|ing) to host <closed status word> (#3158, N3).
        if _HOST_STATUS_PREFIX_RE.match(ssh_prefix):
            if slot_id in host_status_restorable_slots:
                return slot['raw_value']
            return '<redacted>'

        # Shape 3: Connecting/Connection to / Connection refused by / Failed to resolve <N> <noun> (#3158, H3).
        if _is_count_slot(
            ssh_prefix,
            slot['raw_value'],
            is_bare=slot['is_bare'],
            had_colon=slot['had_colon'],
            suffix=slot['suffix'],
        ):
            noun_match = _COUNT_NOUN_FOLLOW.match(line, after_pos)
            if noun_match is not None:
                noun = noun_match[1].lower()
                if (slot['raw_value'] == '1' and noun in _READABLE_COUNT_SINGULAR) or (
                        slot['raw_value'] != '1' and noun in _READABLE_COUNT_PLURAL):
                    return slot['raw_value']
            return '<redacted>'

        # Shape 4: Connection closed/reset by user (+ EOL/punct, closed prose word, or : <status>) (#3157).
        if _CONN_CLOSED_BY_RE.match(ssh_prefix) and val_lower == 'user':
            if slot['had_colon']:
                colon_match = _PROSE_COLON_AFTER_USER.match(line, after_pos)
                if colon_match is not None and colon_match[1].lower() in _PROSE_COLON_STATUS_WORDS:
                    return slot['raw_value']
                return '<redacted>'
            if _STRICT_END_OR_PUNCT.match(line, after_pos) is not None:
                return slot['raw_value']
            follow_match = _PROSE_USER_FOLLOW_RE.match(line, after_pos)
            if follow_match is not None and follow_match[1].lower() in _PROSE_USER_FOLLOWERS:
                return slot['raw_value']
            return '<redacted>'

        return '<redacted>'

    return slot_re.sub(_replace_slot, line)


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


_JOINED_STRING_STARTS = {getattr(tokenize, name, None) for name in ('FSTRING_START', 'TSTRING_START')}
_JOINED_STRING_ENDS = {getattr(tokenize, name, None) for name in ('FSTRING_END', 'TSTRING_END')}


def _get_frame_tokens(line):
    """Yield the tokens of one source line in the shape Python 3.10 gives them.

    Python 3.12 splits an f-string into parts, reports a line continuation as
    an error, and rejects a line that holds a NUL or a lone surrogate.
    """
    depth = 0
    end = 0
    try:
        for token in tokenize.generate_tokens(iter([re.sub('[\0\ud800-\udfff]', '?', line)]).__next__):
            end = token.end[1]
            if token.type in _JOINED_STRING_STARTS:
                if not depth:
                    opening = token
                depth += 1
            elif token.type in _JOINED_STRING_ENDS:
                depth -= 1
                if not depth:
                    yield opening._replace(type=tokenize.STRING, end=token.end,
                                           string=line[opening.start[1]:end])
            elif not depth:
                yield token
    except tokenize.TokenError as error:
        if line[end:].strip() == '\\' and line.endswith('\\') and 'string' not in str(error.args[0]):
            yield tokenize.TokenInfo(tokenize.ERRORTOKEN, '\\', (1, len(line) - 1), (1, len(line)), line)
        raise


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
            if closing:
                pieces.append(quote)
        pieces.append(line[end:])
        if paths:
            # Spaces and quotes are legal inside a folder. Keep everything
            # between separators private unless one complete quoted argument
            # is separate from the bare path at the other end.
            cuts = [(paths[0][0], paths[-1][1])]
            if len(quotes) == 2 and len(paths) > 1:
                quoted = (quotes[0] + 1, quotes[1])
                if paths[-1] == quoted and paths[-2][1] < quotes[0]:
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
                    pieces[start:stop] = [get_safe_file_name(path) + (':' if path.endswith(marker + ':') else '')]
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


def get_safe_error(error):
    """An exception for the task log: its type and reason, without paths.

    An OSError's reason is its `strerror`; the file it names is left out.
    Any other exception keeps its first message line with each path cut to
    its file name, so a lock timeout still says which lock and how long it
    waited (#2744). The callers catch file and JSON errors, whose messages
    hold paths, counts and codes, not book text.
    """
    reason = error.strerror if isinstance(error, OSError) else None
    reason = _get_first_error_line(reason or error)
    return f'{type(error).__name__} ({reason})' if reason else type(error).__name__


# A traceback frame's first line: `  File "<path>", line N, in <function>`.
# Exception groups indent frames with vertical bars. Match only at the start
# of a chunk, allowing literal newlines inside the quoted path (#3262).
_TRACEBACK_FILE = re.compile(r'([ \t|]*File ")([\s\S]*?)(", line \d+(?=(?:, in [^\n]*)?(?:\n|$)))')


def get_path_free_traceback(error):
    """A traceback for the task log: file names without their directories.

    Each frame keeps its file name, line number, function and source line.
    The exception lines go through `get_path_free_text`, so an OSError's
    path keeps only its file name (#2869).
    """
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
                safe_names[token] = get_safe_file_name(raw)
            summary.filename = token
        if getattr(item, 'filename', None):  # SyntaxError
            item.filename = get_safe_file_name(item.filename)
        pending.extend(child for child in (item.__cause__, item.__context__) if child is not None)
        pending.extend(getattr(item, 'exceptions', None) or ())
    for chunk in trace.format():
        # SyntaxError emits its source separately, after a frame with no
        # function name. A division operator is not a path separator.
        if syntax_source and chunk.startswith('    '):
            chunks.append(get_path_free_text(chunk, syntax_source=True))
            syntax_source = False
            continue
        frame = _TRACEBACK_FILE.match(chunk)
        syntax_source = bool(frame and not chunk[frame.end():].strip())
        if frame:
            raw_name = frame.group(2)
            safe_name = safe_names.get(raw_name) or get_safe_file_name(raw_name)
            chunks.append(frame.group(1) + safe_name + frame.group(3)
                          + get_path_free_text(chunk[frame.end():], syntax_source=True, frame_source=True))
        else:
            chunks.append(get_path_free_text(chunk))
    return ''.join(chunks)


def install_path_free_excepthook():
    """Keep uncaught worker failures safe for the task log, including import failures."""
    def report_failure(kind, error, tb):
        sys.stderr.write(get_path_free_traceback(error))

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
