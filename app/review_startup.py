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
            if isinstance(category, str) and re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_:]{0,63}', category):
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
_STRING_PREFIX = r"(?:[bruft]|[bft]r|r[bft])"
_STRAIGHT_APOSTROPHE = r"(?<=[^\W_])'(?=[^\W\d_])"
_WORD_APOSTROPHE = r"(?<=[^\W_])['\u2019](?=[^\W\d_])"
_QUOTE_CLOSER = {"'": "'", '"': '"', '\u2018': '\u2019', '\u201c': '\u201d'}
_DECADE = re.compile(r"\d{2}s\b", re.I)
_LOCK_PATH = re.compile(r"(Could not acquire file lock on )((?:(?! within ).)+\.lock)(?= within \S+ seconds\.)")
# Exact, anchored readable phrases kept unredacted (#3157, #3158, #3161).
# Anything that does not match one of these closed shapes falls through to the
# default redaction rules below (matching origin/main plus additive SSH/IP rules).
_HOST_STATUS_WORD = (
    r"(?:failed|closed|refused|lost|reset|dropped|unreachable|aborted|interrupted|"
    r"terminated|disconnected|unavailable|timed[ \t]+out)"
)
_READABLE_COUNT_NOUN = (
    r"(?:workers?|conflicts?|servers?|hosts?|nodes?|speakers?|peers?|"
    r"chunks?|items?|entries|entry|tasks?|jobs?|requests?|attempts?|"
    r"errors?|warnings?|failures?|retries|retry|endpoints?|models?|"
    r"connections?|clients?|threads?|processes?|files?)"
)
_PROSE_COLON_STATUS = (
    r"(?:timeout|cancell?(?:ed)?|request(?:ed)?|interrupt(?:ed)?|abort(?:ed)?)"
)
_READABLE_BOUNDARY = r"(?=(?:[ \t]+|$|[,;!?)]|\.(?!\w)))"
_READABLE_PHRASE = (
    rf"(?:^|(?<=[\s(\[{{;,]))(?:Connection[ \t]+)?(?:cancell?ed|closed)[ \t]+by[ \t]+(?:user|host)[ \t]*:[ \t]*{_PROSE_COLON_STATUS}{_READABLE_BOUNDARY}"
    rf"|\bconnect(?:ion|ing)?[ \t]+to[ \t]+host[ \t]+{_HOST_STATUS_WORD}"
    r"(?=(?:[ \t]+(?!port[ \t]+\d+\b)|$|[,;!?)]|\.(?!\w)))"
    rf"|\b(?:connect(?:ion|ing) to|Connection refused by|Failed to resolve)[ \t]+\d+[ \t]+{_READABLE_COUNT_NOUN}"
    r"(?=(?:[ \t]+|$|[,;!?)]|[.:](?!\w)))"
    r"|\bConnection (?:closed|reset) by[ \t]+user"
    r"(?=(?:$|[,;!?)]|\.(?!\w)|[ \t]+(?:during|before|after|while|on|at|with|without|request|action|cancel)\b))"
)
_FIELD_LABEL_START = r"(?:user|host(?:name)?|server_hostname|remote_host|host_name)[ \t]*[:=]"
_QUOTED_SINGLE = rf"(?:\\\\|\\'(?=\w)(?!{_FIELD_LABEL_START})|\\[^'\n]|{_STRAIGHT_APOSTROPHE}|[^'\\\n])*\\?"
_QUOTED_DOUBLE = rf'(?:\\\\|\\"(?=\w)(?!{_FIELD_LABEL_START})|\\[^"\n]|[^"\\\n])*\\?'
_SSH_AUTH_NON_HOST = (
    rf"(?:port[ \t]+\d+\b|\[preauth\](?=[\s,;)}}!?]|$)"
    rf"|(?:in|from|to|then|and|or|during|before|after|while|cannot|open|lock)(?=[ \t]|$)"
    rf"|connect(?:ion|ing)?(?=[ \t]|$)|ssh(?=[ \t]|$)|cancell?ed(?=[ \t]|$)|error(?=[ \t]*:)"
    rf"|{_HOST_STATUS_WORD}(?![ \t]+port[ \t]+\d+\b)(?=[\s,;)}}!?]|$)"
    rf"|{_FIELD_LABEL_START}|[\w.-]+:(?!:)(?=[\s'\"\u2018\u2019\u201c\u201d]|$))"
)
_SSH_QUOTED_SINGLE = rf"(?:\\\\|\\'(?=\w)(?!{_FIELD_LABEL_START})|\\[^'\n;:=\\/)\]]|{_STRAIGHT_APOSTROPHE}|[^'\\\n;:=\\/)\]])*"
_SSH_QUOTED_DOUBLE = rf'(?:\\\\|\\"(?=\w)(?!{_FIELD_LABEL_START})|\\[^"\n;:=\\/)\]]|[^"\\\n;:=\\/)\]])*'
_LOG_TOKEN = re.compile(
    r"(?P<url>\b[a-z][a-z0-9+.-]*://\S+)"
    r"|(?P<ssh_auth>\bConnection (?:closed|reset) by[ \t]+(?:authenticating|authenticated|invalid)[ \t]+user[ \t]+)"
    rf"""(?:(?:'(?P<ssh_auth_user_sq>{_SSH_QUOTED_SINGLE})'|"(?P<ssh_auth_user_dq>{_SSH_QUOTED_DOUBLE})")|(?P<ssh_auth_user>[^\s,;)}}]+))"""
    rf"(?:[ \t]+(?P<ssh_auth_from>from[ \t]+)?(?!{_SSH_AUTH_NON_HOST})(?P<ssh_auth_host>[\w@.:%\[\]-]+)(?=[\s,;)}}!?]|$))?"
    r"|(?P<ssh_user_conn>\bConnection (?:closed|reset) by[ \t]+user[ \t]+)"
    r"(?!port[ \t]+\d+\b)(?P<ssh_conn_user>[^\s,;)}:;/\\]+)[ \t]+"
    rf"(?!{_SSH_AUTH_NON_HOST})(?P<ssh_conn_host>(?:[\w@.:%\[\]-]+(?=[ \t]+port[ \t]+\d+\b)|\[[\w:.%-]+\]|[\w.-]*(?:[\d:@%]|\.\w)[\w.:%-]*))(?=[\s,;)}}!?]|$)"
    rf"|(?P<readable>{_READABLE_PHRASE})"
    r"|(?:(?P<ssh>\b(?:(?:connect to host|could not resolve hostname|SSH to|The authenticity of host)[ \t]+"
    r"|(?:Connection (?:closed|reset) by(?: remote host)?(?![ \t]+(?:peer|server|remote host)\b)|Permanently added"
    r"|ssh -p \d+|ssh(?= [\w.-]+ failed\b)|Host key verification failed for"
    r"|getaddrinfo failed for|Name or service not known:|connect failed: Connection refused"
    # These phrases also introduce prose. Require an explicit host, address
    # punctuation, a digit, or an SSH status before hiding a word and its repeats.
    r"|(?:connect(?:ion|ing) to|Failed to resolve|Connection refused by)"
    r"""(?: host|(?P<implicit>(?=[ \t]+(?:['"\[]|[\w.-]*(?:[\d:@]|\.\w)"""
    r"|[\w-]+[ \t]+(?:port \d+|closed|failed|refused(?!:)|timed out)\b)))))[ \t]+"
    # Leave paths following "Connection to" to the quote and separator rules.
    r"""(?=['"][\w@.:%\[\],-]+['"]|[\w@.:%\[\]-]+(?:[\s,)};!?]|$))|Connect call failed \())"""
    r"""|(?P<user>\buser|'user'|"user")[ \t]*[:=][ \t]*"""
    r"""|(?:\bhost(?:name)?|'host(?:name)?'|"host(?:name)?")[ \t]*[:=][ \t]*"""
    r"""|\b(?:server_hostname|remote_host|host_name)[ \t]*[:=][ \t]*(?![^'"\s,)}]*[\\/]))"""
    rf"""(?:{_STRING_PREFIX}?(?:'(?P<single>{_QUOTED_SINGLE})(?:'|$)|"(?P<double>{_QUOTED_DOUBLE})(?:"|$))|(?P<bare>[^\s,)}}]+))"""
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
    r"|(?P<port_address>(?<![\w.:-])(?:\d+(?:\.\d+){3}|\[[\da-f:.]+(?:%[\w.-]+)?\]|[\da-f]*:[\da-f:.]+(?:%[\w.-]+)?))(?=[ \t]+port[ \t]+\d+\b)"
    # A Python prefix can open a string, but inside 'Zq7 R's/a.mp3'
    # the same letters belong to the folder.
    rf"|(?P<prefix>\b{_STRING_PREFIX}'(?=[^\W\d_]))"
    rf"""|(?P<apostrophe>{_WORD_APOSTROPHE}|'"'"')"""
    r"""|(?P<format>(?<=['"\s])(?:%d/%d|\{\w+\}/\{\w+\})(?=['"\s:.,;!?]))"""
    r"|(?P<count>(?<!\S)\(?(?:[0-9]+/[0-9]+|N/A)(?=[.,;:)]?(?:\s|$)))"
    r"|(?P<ratio>(?<!\S)[a-z]/[a-z](?=[.,;:)]?(?:\s|$)))"
    r"""|(?P<quote>['"\u2018\u2019\u201c\u201d])|(?P<separator>[\\/])|\s+""", re.I)
_HOST_VALUE = re.compile(r"(?P<name>\w[\w.-]*|\[[\w:.%-]+\])(?::\d+)?|[a-f0-9]*:[a-f0-9:]+(?:%[\w.-]+)?", re.I)
_COUNT_RESULT = re.compile(r"^([^\\/\n]*\bexpected [0-9]+/[0-9]+\b[^\n]*, got [0-9]+)/([0-9]+)$")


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


def redact_known_tokens(text, tokens, replacement='<redacted>'):
    """Replace whole-token occurrences of known private identifiers, longest first."""
    for token in sorted({item for item in tokens if item}, key=len, reverse=True):
        text = re.sub(r'(?<![\w-])' + re.escape(token) + r'(?![\w-])',
                      lambda _match: replacement, text, flags=re.I)
    return text


def get_path_free_text(text, *, syntax_source=False, frame_source=False):
    """Free text with paths cut to file names and endpoints removed."""
    hosts = set()
    text = str(text)
    # Keep input NULs distinct from the marker, including during repeat removal.
    marker = '\0'
    while marker in text:
        marker = '\0' + uuid.uuid4().hex + '\0'

    def clean_line(line, *, comment_start=None):
        # file_lock supplies both boundaries, even for an unquoted relative path.
        if 'Could not acquire file lock on ' in line:
            line = _LOCK_PATH.sub(lambda m: m[1] + get_safe_file_name(m[2]), line)
        # Keep token boundaries so a quoted argument can be cut separately
        # from the bare script that precedes it in a recovery command.
        # A final "got K/L" is a count even after a path in this diagnostic.
        result = _COUNT_RESULT.match(line)
        pieces = []
        paths = []
        quotes = []
        quote = None
        quote_opener = None
        quote_depth = 0
        word = end = pos = 0
        host_end = None
        escaped = False
        next_lquote = next_rquote = next_slash = next_bslash = -1
        while True:
            match = _LOG_TOKEN.search(line, pos)
            if match is None:
                break
            gap = line[end:match.start()]
            pieces.append(gap)
            end = pos = match.end()
            token = match[0]
            # A URL or bare host can consume a source literal's closing quote.
            closing = (frame_source and quote and end == len(line) and token.endswith(quote)
                       and (match['url'] or match['bare']))
            if match['url']:
                token = marker
            elif match['readable']:
                # Exact readable phrase: keep text intact, still allow a following
                # parenthesized IP address to redact as on origin/main.
                host_end = end
            elif match['ssh_auth'] or match['ssh_user_conn']:
                prefix = match['ssh_auth'] or match['ssh_user_conn']
                ssh_quoted_user = (match['ssh_auth_user_sq'] is not None
                                   or match['ssh_auth_user_dq'] is not None)
                ssh_user = (match['ssh_auth_user'] or match['ssh_auth_user_sq']
                            or match['ssh_auth_user_dq'] or match['ssh_conn_user'] or '')
                ssh_from = match['ssh_auth_from'] or ''
                ssh_host = match['ssh_auth_host'] or match['ssh_conn_host']
                if ssh_host is not None:
                    trimmed_host = ssh_host.rstrip('.;!?')
                    suffix = ssh_host[len(trimmed_host):]
                    hosts.update(_get_user_repeats(ssh_user))
                    hosts.update(_get_host_repeats(trimmed_host.rsplit('@', 1)[-1], False))
                    host_end = end
                    token = prefix + marker + ' ' + ssh_from + marker + suffix
                else:
                    trimmed_user = ssh_user if ssh_quoted_user else ssh_user.rstrip('.;!?')
                    suffix = '' if ssh_quoted_user else ssh_user[len(trimmed_user):]
                    hosts.update(_get_user_repeats(trimmed_user))
                    if not ssh_quoted_user:
                        hosts.update(_get_host_repeats(trimmed_user.rsplit('@', 1)[-1], False))
                    host_end = end
                    token = prefix + marker + suffix
            elif match['address'] or match['port_address']:
                raw_token = match['address'] or match['port_address']
                parenthesized = (match['address'] is not None
                                 and match.start() > 0 and line[match.start() - 1] == '(')
                if not parenthesized or (host_end is not None and line[host_end:match.start()].strip() == '('):
                    try:
                        address = raw_token.rstrip('.')
                        unbracketed = address[1:-1] if address.startswith('[') and address.endswith(']') else address
                        ipaddress.ip_address(unbracketed)
                    except ValueError:
                        pass
                    else:
                        hosts.add(address)
                        if unbracketed != address:
                            hosts.add(unbracketed)
                        token = marker + raw_token[len(address):]
            elif match.lastgroup in ('login', 'endpoint', 'single', 'double', 'bare'):
                # Only reuse host-shaped values. A separator or a number in
                # a malformed field must never remove one elsewhere.
                value = match[match.lastgroup].strip()
                if closing:
                    value = value[:-1]
                trimmed = value.rstrip('.;!?')
                suffix = value[len(trimmed):] if match['bare'] else ''
                value = trimmed
                colon = match['bare'] and value.endswith(':') and not value.endswith('::')
                if colon:
                    value = value[:-1]
                if match['user']:
                    if '@' in value:
                        user_part, host_part = value.rsplit('@', 1)
                        hosts.update(_get_user_repeats(user_part))
                        hosts.update(_get_host_repeats(host_part, False))
                    else:
                        hosts.update(_get_user_repeats(value))
                else:
                    if match['login'] and '@' in value:
                        hosts.update(_get_user_repeats(value.rsplit('@', 1)[0]))
                    implicit = match['implicit'] is not None and bool(match['bare'])
                    hosts.update(_get_host_repeats(value.rsplit('@', 1)[-1], implicit))
                    host_end = end
                token = (match['ssh'] or '') + marker + (':' if colon else '') + suffix
            elif (match['quote'] or (match['prefix'] and not quote)) and not (syntax_source and escaped and not gap):
                if quote is None:
                    closer = _QUOTE_CLOSER.get(token[-1])
                    if closer is not None:
                        quotes.append(len(pieces))
                        quote = closer
                        quote_opener = token[-1] if token[-1] != closer else None
                        quote_depth = 1
                        word = len(pieces) + 1
                    elif (quotes and _QUOTE_CLOSER.get(pieces[quotes[0]][-1]) == token
                          and not _DECADE.match(line, end)):
                        quotes.append(len(pieces))
                elif quote_opener is not None and token == quote_opener:
                    quote_depth += 1
                elif quote == token and not _DECADE.match(line, end):
                    possessive = False
                    if (quote == '\u2019' and quote_depth == 1
                            and match.start() > 0
                            and (line[match.start() - 1].isalnum() or line[match.start() - 1] == '_')):
                        if end < len(line) and line[end].isalpha():
                            possessive = True
                        else:
                            if next_lquote < end:
                                found = line.find('\u2018', end)
                                next_lquote = len(line) if found < 0 else found
                            if next_rquote < end:
                                found = line.find('\u2019', end)
                                next_rquote = len(line) if found < 0 else found
                            if next_rquote < next_lquote:
                                possessive = True
                            else:
                                if next_slash < end:
                                    found = line.find('/', end)
                                    next_slash = len(line) if found < 0 else found
                                if next_bslash < end:
                                    found = line.find('\\', end)
                                    next_bslash = len(line) if found < 0 else found
                                if min(next_slash, next_bslash) < next_lquote:
                                    possessive = True
                    if not possessive:
                        quote_depth -= 1
                        if quote_depth == 0:
                            quotes.append(len(pieces))
                            quote = None
                            quote_opener = None
                            if end >= len(line) or line[end] not in ('/', '\\'):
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
                curly_opener = pieces[quotes[0]][-1]
                if paths[-1] == quoted and paths[-2][1] < quotes[0]:
                    cuts = [(paths[0][0], paths[-2][1]), quoted]
                elif paths[0] == quoted and quotes[1] + 1 < paths[1][0]:
                    second_start = ''.join(pieces[paths[1][0]:paths[1][0] + 2])
                    if curly_opener not in ('\u2018', '\u201c') or (
                        curly_opener == '\u201c'
                        and any(piece.strip() for piece in pieces[quotes[1] + 1:paths[1][0]])
                        and (second_start.startswith(('/', '\\')) or bool(re.match(r'[A-Za-z]:', second_start)))
                    ):
                        cuts = [quoted, (paths[1][0], paths[-1][1])]
            for start, stop in reversed(cuts):
                path = ''.join(pieces[start:stop])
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
            for token in tokenize.generate_tokens(iter([line]).__next__):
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
        except (tokenize.TokenError, IndentationError) as error:
            # A single frame line can be part of a multiline statement. The
            # tail of a multiline string is text, not code.
            if 'string' in str(error.args[0] if error.args else ''):
                return clean_line(line)
        pieces.append(clean_line(line[start:], comment_start=comment_start))
        return ''.join(pieces)

    clean = clean_frame_line if frame_source else clean_line
    text = '\n'.join(clean(line) for line in text.split('\n'))
    # SSH and urllib3 can repeat the host in the failure reason.
    text = redact_known_tokens(text, hosts, replacement=marker)
    return text.replace(marker, '<redacted>')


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
_TRACEBACK_FILE = re.compile(r'(\s*File ")([^\n]*)(", line \d+)')


def get_path_free_traceback(error):
    """A traceback for the task log: file names without their directories.

    Each frame keeps its file name, line number, function and source line.
    The exception lines go through `get_path_free_text`, so an OSError's
    path keeps only its file name (#2869).
    """
    chunks = []
    syntax_source = False
    for chunk in traceback.TracebackException.from_exception(error).format():
        # SyntaxError emits its source separately, after a frame with no
        # function name. A division operator is not a path separator.
        if syntax_source and chunk.startswith('    '):
            chunks.append(get_path_free_text(chunk, syntax_source=True))
            syntax_source = False
            continue
        frame = _TRACEBACK_FILE.match(chunk)
        syntax_source = bool(frame and not chunk[frame.end():].strip())
        if frame:
            chunks.append(frame.group(1) + get_safe_file_name(frame.group(2)) + frame.group(3)
                          + get_path_free_text(chunk[frame.end():], syntax_source=True, frame_source=True))
        else:
            chunks.extend(get_path_free_text(line) for line in chunk.splitlines(keepends=True))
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
