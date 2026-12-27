"""Run-info metadata, version detection, and Setup-tab label lookup helpers."""
import functools
import json
import os
from pathlib import Path
import re
import threading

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
