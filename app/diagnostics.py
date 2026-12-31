"""Sanitized, bounded diagnostics bundles for support without leaking secrets.

The caller (routers/voicelab.py) gathers raw sections and hands them to
:func:`build_diagnostics`, which recursively redacts secrets and local paths
and enforces per-value / list / total size limits before returning.

Full logs are intentionally NOT embedded — only their identifiers. Point users at
Pinokio's native Get Help / session bundle for complete logs.
"""

import datetime
import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

SCHEMA_VERSION = 1

REDACTED = "[REDACTED]"

# Per-value and structural bounds keep the bundle small, deterministic, and safe
# to copy/paste into an issue. Tunable but must stay conservative.
MAX_STRING_CHARS = 2000
MAX_LIST_ITEMS = 50
MAX_TOTAL_BYTES = 65536
STRING_TRUNCATION_MARKER = "…[truncated]"
LIST_TRUNCATION_MARKER = "…[truncated]"

# A dict value is fully redacted when its key name contains any of these tokens.
# Substring match on the lowercased key so "llm_api_key", "X-Auth-Token",
# "client_secret", "sessionCookie" etc. are all caught.
_SENSITIVE_KEY_TOKENS = (
    "password", "passwd", "secret", "token", "api_key", "apikey",
    "authorization", "auth_password", "cookie", "credential", "private_key",
    "access_key", "client_secret", "bearer", "passphrase",
)

# scheme://userinfo@host  ->  scheme://[REDACTED]@host
_URL_SCHEME_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+.-"
)
_URL_SCHEME_LEAD = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
)
_URL_USERINFO = re.compile(r"[^/\s@?#]+@")
# A color code, also when its ESC is written out or a log viewer removed it.
_COLOR_CODE = (
    r"(?:\x1b|\\(?:x1[bB]|u001[bB]|033|e)|\^\[)\[[0-9;:?]*[A-Za-z]|\[[0-9;:]+m")
# Where a credential can start. An escape sequence ends in a letter or digit, so
# `\b` alone misses a key right after a written-out "\n" or a color code (#4709).
_START = (
    rf"(?:(?<![A-Za-z0-9_])|{_COLOR_CODE}"
    r"|\\(?:[nrtbfv]|x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4})|%[0-3][0-9A-Fa-f])")
# Credential names can follow a prefix, as in OPENAI_API_KEY or client_secret.
# `token` needs a credential word or a variable name in capitals before it: the
# app's own book_token and a model's eos_token are not secrets.
_CREDENTIAL_NAME = (
    rf"(?:{_START}(?:token|authorization|bearer)|(?-i:(?<=[A-Z0-9]_)TOKEN)"
    rf"|(?:{_START}|(?<=_)|(?-i:(?=[A-Z])))"
    r"(?:(?:access|api|auth|bearer|hf|refresh|session)[_-]?token"
    r"|(?:access|api|private|secret)[_-]?key|passw(?:or)?d|passphrase|secret))")
_LABEL_END = rf"(?:\\?[\"'])?(?:\s|{_COLOR_CODE})*"
_ASSIGNMENT = rf"{_LABEL_END}[=:](?:\s|{_COLOR_CODE})*"
# A quote opens a value unless the text after it shows that it ended one.
_OPENS = r"(?![,;:.)\]}]*(?:[\s\"\\]|$))"
# A value ends where the next label starts. Without this, a quote that is never
# closed runs to the next label's quote and leaves the next secret in the text.
# The label needs an opening quote, because a value can itself end in "secret=".
_LABEL_NAME = rf"(?:{_CREDENTIAL_NAME}|{_START}(?:set-)?cookie)"
_NEXT_LABEL = rf"(?i:{_LABEL_NAME}{_ASSIGNMENT})"
_NEXT_QUOTED_LABEL = rf"{_NEXT_LABEL}\\?[\"']{_OPENS}"
# So does a label on the next line, when the line break or color is written out.
_LINE_START = rf"(?:\\(?:[nrt]|(?:x|u00)0[9ad])|%0[9ad]|{_COLOR_CODE})"
_NEXT_LINE_LABEL = rf"(?:(?={_LINE_START})|{_LINE_START}(?:\\?[\"'])?[A-Za-z0-9_-]*){_NEXT_LABEL}"
# A colon or opening quote starts a separate field after a token. An equals
# sign alone can be part of the credential, including Bearer padding.
_NEXT_TOKEN_LABEL = rf"(?<![A-Za-z0-9_])(?:{_NEXT_QUOTED_LABEL}|(?i:{_LABEL_NAME}{_LABEL_END}:))"
_QUOTED_CREDENTIAL_VALUE = (
    rf"\\\"(?:\\\\.|\\(?!\")|[^\\])*?(?:\\\"|$|(?={_NEXT_LABEL}\\\"{_OPENS}))"
    rf"|\"(?:(?!{_NEXT_LABEL}\"{_OPENS})(?:\\.|[^\"\\]))*(?:\"|$|(?={_NEXT_LABEL}\"{_OPENS}))"
    rf"|'(?:(?!{_NEXT_LABEL}'{_OPENS})(?:\\.|[^'\\]))*(?:'|$|(?={_NEXT_LABEL}'{_OPENS}))")
# Preserve closing punctuation/delimiters after an already-masked token so
# re-scrubbing wrapped errors like `OSError (client_secret=[REDACTED]): x`
# stays idempotent without letting `[REDACTED]tail` bypass masking (#4709).
_ALREADY_REDACTED_INLINE = rf"{re.escape(REDACTED)}(?=[)\]}}.,;:!?\"']*(?:[\s,;]|$))"
_ALREADY_REDACTED_QUERY = rf"{re.escape(REDACTED)}(?=[)\]}}.,;:!?]*(?:[\s,;&#\"'<>\\]|$))"
# key=secret / key: secret in free text (e.g. inside a log line)
_INLINE_CREDENTIAL = re.compile(
    rf"(?i)({_CREDENTIAL_NAME}{_ASSIGNMENT})"
    rf"({_ALREADY_REDACTED_INLINE}|{_QUOTED_CREDENTIAL_VALUE}|(?:(?!{_NEXT_QUOTED_LABEL}|{_NEXT_LINE_LABEL})[^\s,;])+)")
# `key` is a credential only as a URL parameter. The rest of the URL stays, and
# so does the quote that ends a quoted URL. A URL can contain an apostrophe.
_QUERY_KEY_PREFIX = r"(?:[?&](?:amp;)?|\\u0026)key="
_QUERY_KEY = re.compile(
    rf"(?i)({_QUERY_KEY_PREFIX})(?:{_ALREADY_REDACTED_QUERY}|(?:(?!{_NEXT_LINE_LABEL})(?:[^\s&#\"'<>\\]|'{_OPENS}))+)")
# Unquoted headers occupy the rest of their line: cookie separators and an
# authentication scheme must not leave the actual credential tail visible.
_HEADER_NAME = rf"(?:{_START}|(?<=_))(?:proxy-authorization|authorization|set-cookie|cookie)"
_HEADER_CREDENTIAL = re.compile(
    rf"(?i)({_HEADER_NAME}(?:\\?[\"'])?(?:[ \t]|{_COLOR_CODE})*[=:](?:\s|{_COLOR_CODE})*)"
    r"(" + _QUOTED_CREDENTIAL_VALUE + r"|\S[^\r\n]*)")
# A line that ends with a credential label and no value yet, so a streamed
# worker log can mask an opaque secret printed on the next line (#4709).
_TRAILING_CREDENTIAL_LABEL = re.compile(
    rf"(?i)(?:(?:{_CREDENTIAL_NAME}|{_HEADER_NAME}){_ASSIGNMENT}|{_QUERY_KEY_PREFIX}(?:\s|{_COLOR_CODE})*)\Z")
# Bare secret tokens by their well-known *shape*, so a credential stored as a
# plain string value under an innocent key name is still scrubbed. Deliberately
# format-based (not "any long string"): the bundle intentionally surfaces git
# revisions and sha256 evidence hashes, which are pure hex and must NOT be
# mistaken for secrets. Residual limitation: an unformatted opaque secret with no
# recognizable prefix under an innocent key can still pass — the config summary
# is whitelisted precisely so real credentials never reach this text path.
# Token characters are ASCII; adjacent Unicode text is a boundary.
_SECRET_TOKENS = re.compile(
    rf"({_START})(?:"
    r"(?:(?<=/)sk-[A-Za-z0-9_-]{16,}"                     # OpenAI / Anthropic, as a folder name
    r"|(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{16,}"       # GitHub PATs
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"                     # Slack
    r"|AKIA[0-9A-Z]{16}"                                 # AWS access key id
    r"|eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}"  # JWT
    r")\b"
    # Other providers put "/" or "+" in a key like this. Mask it to its end.
    rf"|sk-[A-Za-z0-9_-]{{16,}}\b(?:[/+=-](?:(?!{_NEXT_TOKEN_LABEL})[A-Za-z0-9._~+/=-])*(?<!\.))?"
    r")", re.ASCII)
_BEARER_TOKEN = re.compile(
    rf"(?i)({_START})Bearer(?:\s|{_COLOR_CODE})+(?=[A-Za-z0-9._~+/=-]{{16}})"
    rf"(?:(?!{_NEXT_TOKEN_LABEL})[A-Za-z0-9._~+/=-])+")
# Common home-directory shapes across platforms.
_HOME_PATTERNS = (
    re.compile(r"/home/[^/\s]+"),
    re.compile(r"[A-Za-z]:/Users/[^/\s]+"),
    re.compile(r"/Users/[^/\s]+"),
    re.compile(r"[A-Za-z]:\\{1,2}Users\\{1,2}[^\\\s]+"),
)
# Route formatted OS errors, file:// URIs, and UNC paths through the log path
# scrubber while keeping home-collapsed paths, routes, dates, and model IDs.
_OS_ERROR_CODE = r"\[(?:Errno|WinError) \d+\]"
_IO_REASON = r"(?<!\S)\(?(?:Input/output|I/O) error\b"
_OS_ERROR_DETAIL = re.compile(
    rf"{_OS_ERROR_CODE}"
    rf"""|{_IO_REASON}[^\r\n]*(?:\\|(?<!\d)/|/(?!\d)|['"][^\\/'"\r\n]*/)"""
    rf"""|[\\/][^\\/\r\n]*['"]:\s+(?:Remote )?{_IO_REASON}"""
    r"|\b(?i:file)://\S+"
    r"""|^['"]?\\\\[^\\/\s]+[\\/][^\\/\s]+""")
# Upload errors show the path relative to home. Only accept a complete
# single-file error whose reason and path stay inside home without traversal,
# UNC or double-separator prefixes, second paths, or endpoints.
_HOME_IO_REASON = r"(?:Input/output|(?:Remote )?I/O) error"
_HOME_FILE_ERROR = re.compile(
    rf"""{_OS_ERROR_CODE} ([^\\/'":\r\n\x00]+|{_HOME_IO_REASON}): (['"])(~[\\/][^'":\r\n\x00]+)\2"""
)
_SECOND_HOME_ROOT = re.compile(r"(?:^|[\s\\/])~[\\/]")
# The log scanner needs network context to distinguish addresses from versions.
# A directory can consist of an address alone. Colons already exclude IPv6 here.
_IPV4_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_HOME_IPV4 = re.compile(rf"(?<![0-9])(?:{_IPV4_OCTET}\.){{3}}{_IPV4_OCTET}(?![0-9])")


def _is_safe_home_file_error(match, get_path_free_text):
    """Return True only for a clean single-file OS error inside home."""
    reason, home_path = match.group(1), match.group(3)
    tail = home_path[2:]
    if " -> " in tail or _SECOND_HOME_ROOT.search(tail):
        return False
    # repr() of a Windows path doubles every backslash (e.g. '~\\books\\x.epub').
    normalized = (
        home_path.replace("\\\\", "/")
        if home_path.startswith("~\\\\")
        else home_path.replace("\\", "/")
    )
    if "//" in normalized or "\\" in normalized:
        return False
    segments = normalized.split("/")[1:]
    if not any(segments) or any(segment == ".." for segment in segments):
        return False
    probe = "\n".join((reason, *segments))
    return get_path_free_text(probe) == probe


def _key_is_sensitive(key):
    lowered = str(key).lower().replace("-", "_")
    return any(token in lowered for token in _SENSITIVE_KEY_TOKENS)


def _redact_url_credentials(value):
    """Scrub ``scheme://userinfo@`` in linear time without scheme backtracking (#3926)."""
    if "://" not in value or "@" not in value:
        return value
    parts = []
    cursor = 0
    search_from = 0
    while True:
        sep = value.find("://", search_from)
        if sep < 0:
            break
        start = sep
        while start > cursor and value[start - 1] in _URL_SCHEME_CHARS:
            start -= 1
        while start < sep and value[start] not in _URL_SCHEME_LEAD:
            start += 1
        if start < sep:
            match = _URL_USERINFO.match(value, sep + 3)
            if match is not None:
                parts.append(value[cursor:sep + 3])
                parts.append(REDACTED)
                parts.append("@")
                cursor = match.end()
                search_from = cursor
                continue
        search_from = sep + 3
    if not parts:
        return value
    parts.append(value[cursor:])
    return "".join(parts)


def get_redacted_credentials(value):
    """Return credential-scrubbed text without path rewriting or truncation."""
    result = _redact_url_credentials(value)
    result = _BEARER_TOKEN.sub(r"\1Bearer " + REDACTED, result)
    result = _SECRET_TOKENS.sub(r"\1" + REDACTED, result)
    result = _QUERY_KEY.sub(r"\1" + REDACTED, result)
    def replace_credential(match):
        value = match.group(2)
        delimiter = ('\\"' if value.startswith('\\"') else
                     value[0] if value[0] in "\"'" else "")
        return match.group(1) + delimiter + REDACTED + delimiter
    result = _HEADER_CREDENTIAL.sub(replace_credential, result)
    return _INLINE_CREDENTIAL.sub(replace_credential, result)


def is_pending_credential_label(value):
    """Return True when a scrubbed line ends with a credential label awaiting its value (#4709)."""
    if not isinstance(value, str) or (":" not in value and "=" not in value):
        return False
    return _TRAILING_CREDENTIAL_LABEL.search(value) is not None


def get_redacted_credentials_data(value):
    """Recursively mask credential keys and values in JSON-like data without path or size changes (#4709)."""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            safe_key = get_redacted_credentials(key) if isinstance(key, str) else key
            cleaned[safe_key] = REDACTED if _key_is_sensitive(key) else get_redacted_credentials_data(item)
        return cleaned
    if isinstance(value, list):
        return [get_redacted_credentials_data(item) for item in value]
    if isinstance(value, str):
        return get_redacted_credentials(value)
    return value


def get_safe_traceback(error):
    """Return `review_startup.get_path_free_traceback` with credentials masked before path shortening (#4709)."""
    import traceback
    from review_startup import _TRACEBACK_FILE, get_path_free_text, get_safe_file_name

    chunks = []
    syntax_source = False
    trace = traceback.TracebackException.from_exception(error)
    tokens = {}
    safe_names = {}
    pending = [trace]
    visited = set()
    while pending:
        item = pending.pop()
        if id(item) in visited:
            continue
        visited.add(id(item))
        for summary in item.stack:
            raw = summary.filename
            token = tokens.get(raw)
            if token is None:
                token = f"\x00{len(tokens)}\x00"
                tokens[raw] = token
                safe_names[token] = get_safe_file_name(get_redacted_credentials(str(raw)))
            summary.filename = token
        if getattr(item, "filename", None):  # SyntaxError
            item.filename = get_safe_file_name(get_redacted_credentials(str(item.filename)))
        pending.extend(child for child in (item.__cause__, item.__context__) if child is not None)
        pending.extend(getattr(item, "exceptions", None) or ())
    for chunk in trace.format():
        if syntax_source and chunk.startswith("    "):
            chunks.append(get_path_free_text(get_redacted_credentials(chunk), syntax_source=True))
            syntax_source = False
            continue
        frame = _TRACEBACK_FILE.match(chunk)
        syntax_source = bool(frame and not chunk[frame.end():].strip())
        if frame:
            raw_name = frame.group(2)
            safe_name = safe_names.get(raw_name) or get_safe_file_name(get_redacted_credentials(raw_name))
            raw_tail = chunk[frame.end():]
            scrubbed_tail = get_redacted_credentials(raw_tail)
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
            chunks.append(get_path_free_text(get_redacted_credentials(chunk)))
    return "".join(chunks)


def get_shareable_text(value):
    """Return error or worker text for a log or status, without credentials or folders.

    Credentials go first: shortening a path can cut the label off a key that
    contains a slash, and then nothing marks the rest as a key (#4709).
    """
    from review_startup import get_path_free_text
    return get_path_free_text(get_redacted_credentials(str(value)))


def get_safe_error(error):
    """Return `review_startup.get_safe_error` without credentials."""
    from review_startup import get_safe_error as get_unmasked_error
    return get_unmasked_error(error, scrub_text=get_redacted_credentials)


def get_safe_load_error(error):
    """Return `review_startup.get_safe_load_error` without credentials."""
    from review_startup import get_safe_load_error as get_unmasked_load_error
    if isinstance(error, ValueError):
        return get_unmasked_load_error(ValueError(get_redacted_credentials(str(error))))
    return get_safe_error(error)


def get_task_failure_text(error):
    """Return `file_access.get_task_failure_text` without credentials."""
    from file_access import get_task_failure_text as get_unmasked_failure_text
    return get_unmasked_failure_text(error, scrub_text=get_redacted_credentials)


def redact_text(value, home_dir=None):
    """Scrub credentials and show file errors relative to home or by filename."""
    if not isinstance(value, str):
        return value
    result = value
    if home_dir:
        # Replace the exact resolved home first, then generic /home/<user> shapes.
        result = result.replace(home_dir, "~")
    for pattern in _HOME_PATTERNS:
        result = pattern.sub("~", result)
    # Bearer/token-shape scrubbing runs BEFORE the inline key=value rule: for
    # "Authorization: Bearer <tok>" the inline rule would otherwise treat "Bearer"
    # as the value and leave the real token exposed after it.
    result = get_redacted_credentials(result)
    if _OS_ERROR_DETAIL.search(value):
        from review_startup import get_path_free_text
        home = _HOME_FILE_ERROR.fullmatch(result)
        if home and _HOME_IPV4.search(result):
            result = _HOME_IPV4.sub("<redacted>", get_path_free_text(result))
        elif not home or not _is_safe_home_file_error(home, get_path_free_text):
            result = get_path_free_text(result)
    if len(result) > MAX_STRING_CHARS:
        result = result[:MAX_STRING_CHARS] + STRING_TRUNCATION_MARKER
    return result


def sanitize_url_for_display(value):
    """Display-only URL: no userinfo, query credentials or fragment.

    Network dispatch must keep using the original URL; only artifacts, messages
    and logs may use this form. Ordinary query parameters are preserved so a
    redacted URL still explains which endpoint was configured.
    """
    if not isinstance(value, str) or "://" not in value:
        return REDACTED
    try:
        parts = urlsplit(value)
        if not parts.scheme or not parts.netloc:
            return REDACTED
        netloc = parts.netloc
        if "@" in netloc:
            netloc = REDACTED + "@" + netloc.rsplit("@", 1)[1]
        # Match secret shapes on decoded keys and values before rendering
        # them back to a query string. Encoded values can hide the prefix.
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        scrubbed = [(get_redacted_credentials(key),
                     REDACTED if key.lower() == "key" or _key_is_sensitive(key)
                     else get_redacted_credentials(val))
                    for key, val in pairs]
        query = urlencode(scrubbed, safe="[]") if scrubbed != pairs else parts.query
        endpoint = get_redacted_credentials(urlunsplit((parts.scheme, netloc, parts.path, "", "")))
    except (ValueError, TypeError):
        return REDACTED
    return f"{endpoint}?{query}" if query else endpoint


def redact(obj, home_dir=None):
    """Recursively redact secrets and bound sizes in an arbitrary JSON-like value."""
    if isinstance(obj, dict):
        cleaned = {}
        for key, value in obj.items():
            if _key_is_sensitive(key):
                cleaned[key] = REDACTED
            else:
                cleaned[key] = redact(value, home_dir)
        return cleaned
    if isinstance(obj, (list, tuple)):
        items = [redact(item, home_dir) for item in obj[:MAX_LIST_ITEMS]]
        if len(obj) > MAX_LIST_ITEMS:
            items.append(LIST_TRUNCATION_MARKER)
        return items
    if isinstance(obj, str):
        return redact_text(obj, home_dir)
    # int / float / bool / None pass through unchanged.
    return obj


def _get_json_size(value):
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def build_diagnostics(sections, home_dir=None, schema_version=SCHEMA_VERSION, note=None):
    """Assemble a redacted, bounded diagnostics bundle from named raw sections.

    ``sections`` is an ordered dict of section-name -> raw JSON-like value. Each
    is independently redacted. If the whole bundle still exceeds the total byte
    budget, the largest optional sections are dropped (replaced with an explicit
    marker) from largest to smallest until it fits, so the result is always
    bounded and valid.
    """
    bundle = {
        "schema_version": schema_version,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "note": note if note is not None else ("Secrets and home paths are redacted; logs are referenced by "
                 "identifier only. For full logs use Pinokio's Get Help / "
                 "session bundle."),
        "sections": {name: redact(value, home_dir) for name, value in sections.items()},
    }

    total_bytes = _get_json_size(bundle)
    if total_bytes > MAX_TOTAL_BYTES:
        # Drop largest sections first; keep dropping until within budget.
        sized = sorted(
            ((name, _get_json_size(value)) for name, value in bundle["sections"].items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        marker = f"[omitted: exceeded {MAX_TOTAL_BYTES}-byte bundle budget]"
        marker_bytes = _get_json_size(marker)
        for name, value_bytes in sized:
            bundle["sections"][name] = marker
            total_bytes += marker_bytes - value_bytes
            if total_bytes <= MAX_TOTAL_BYTES:
                break
    return bundle
