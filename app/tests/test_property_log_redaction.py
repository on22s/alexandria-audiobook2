"""Hypothesis differential properties for log redaction against origin/main.

Every generated line is passed through both a frozen copy of ``origin/main``'s
``get_path_free_text`` (commit ``83de7dcb9``) and the current implementation.
Two invariants hold on every generated line:
1. Every secret token hidden by ``origin/main`` stays hidden on head (no secret
   appears more times on head than on ``origin/main``).
2. Every word token whose count on head exceeds its count on ``origin/main`` is
   in the closed restore word lists (or is a small decimal count directly
   followed by a closed singular/plural count noun).

Deterministic and bounded for CI via ``tests.hypothesis_profile`` (fixed seed,
derandomized, no database, no deadline). Run locally with a larger budget via::

    HYPOTHESIS_PROFILE=thorough python -m unittest tests.test_property_log_redaction

All generated data is synthetic; no real user, machine, or book names appear.
"""
from collections import Counter
import ipaddress
import posixpath
import re
import sys
import tokenize
import unittest
import uuid

from hypothesis import given, strategies as st

from tests import hypothesis_profile
from review_startup import get_path_free_text, get_safe_file_name


# ---------------------------------------------------------------------------
# Frozen fixture: verbatim copy of origin/main's get_path_free_text (83de7dcb9)
# ---------------------------------------------------------------------------
_ORIGIN_MAIN_STRING_PREFIX = r"(?:[bruft]|[bft]r|r[bft])"
_ORIGIN_MAIN_WORD_APOSTROPHE = r"(?<=[^\W_])'(?=[^\W\d_])"
_ORIGIN_MAIN_DECADE = re.compile(r"\d{2}s\b", re.I)
_ORIGIN_MAIN_LOCK_PATH = re.compile(
    r"(Could not acquire file lock on )((?:(?! within ).)+\.lock)(?= within \S+ seconds\.)"
)
_ORIGIN_MAIN_LOG_TOKEN = re.compile(
    r"(?P<url>\b[a-z][a-z0-9+.-]*://\S+)"
    r"|(?:(?P<ssh>\b(?:(?:connect to host|could not resolve hostname|SSH to|The authenticity of host)[ \t]+"
    r"|(?:Connection (?:closed|reset) by(?: remote host)?(?![ \t]+(?:peer|server|remote host)\b)|Permanently added"
    r"|ssh -p \d+|ssh(?= [\w.-]+ failed\b)|Host key verification failed for"
    r"|getaddrinfo failed for|Name or service not known:|connect failed: Connection refused"
    r"|(?:connect(?:ion|ing) to|Failed to resolve|Connection refused by)"
    r"""(?: host|(?P<implicit>(?=[ \t]+(?:['"\[]|[\w.-]*(?:[\d:@]|\.\w)"""
    r"|[\w-]+[ \t]+(?:port \d+|closed|failed|refused(?!:)|timed out)\b)))))[ \t]+"
    r"""(?=['"][\w@.:%\[\],-]+['"]|[\w@.:%\[\]-]+(?:[\s,)};!?]|$))|Connect call failed \())"""
    r"""|(?P<user>\buser|'user'|"user")[ \t]*[:=][ \t]*"""
    r"""|(?:\bhost(?:name)?|'host(?:name)?'|"host(?:name)?")[ \t]*[:=][ \t]*"""
    r"""|\b(?:server_hostname|remote_host|host_name)[ \t]*[:=][ \t]*(?![^'"\s,)}]*[\\/]))"""
    rf"(?:{_ORIGIN_MAIN_STRING_PREFIX}?(?:'(?P<single>[^'\n]*(?:{_ORIGIN_MAIN_WORD_APOSTROPHE}[^'\n]*)*)(?:'|$)"
    r'''|"(?P<double>[^"\n]*)(?:"|$))|(?P<bare>[^\s,)}]+))'''
    r"|(?P<login>(?<![\w.+-])[\w.+-]+@(?:\[[\w:.%-]+\](?::\d+)?|[\w.:%-]*[\w%-]))"
    r"|(?P<endpoint>(?<![\w.-])(?:(?!(?:[0-9]{1,4}:){3,7}[0-9]{1,5}\b(?!:))"
    r"(?:[a-f0-9]{0,4}:){2,7}[a-f0-9]{1,4}"
    r"|(?!\d+:|[\w-]+\.py:\d+\b|[\w.-]+\.(?:json|js|ya?ml):\d+\b)"
    r"(?:\[[\w:.%-]+\]|[\w-][\w.-]*))"
    r":[0-9]{1,5}\b(?!\.?\d))"
    r"|(?P<address>(?:(?<=\bpeer[ \t])|(?<=\())"
    r"(?:\d+(?:\.\d+){3}\.*|[\da-f]*:[\da-f:.]+(?:%[\w.-]+)?))(?=[\s,;)!?]|$)"
    rf"|(?P<prefix>\b{_ORIGIN_MAIN_STRING_PREFIX}'(?=[^\W\d_]))"
    rf"""|(?P<apostrophe>{_ORIGIN_MAIN_WORD_APOSTROPHE}|'"'"')"""
    r"""|(?P<format>(?<=['"\s])(?:%d/%d|\{\w+\}/\{\w+\})(?=['"\s:.,;!?]))"""
    r"|(?P<count>(?<!\S)\(?(?:[0-9]+/[0-9]+|N/A)(?=[.,;:)]?(?:\s|$)))"
    r"|(?P<ratio>(?<!\S)[a-z]/[a-z](?=[.,;:)]?(?:\s|$)))"
    r"""|(?P<quote>['"])|(?P<separator>[\\/])|\s+""",
    re.I,
)
_ORIGIN_MAIN_HOST_VALUE = re.compile(
    r"(?P<name>\w[\w.-]*|\[[\w:.%-]+\])(?::\d+)?|[a-f0-9]*:[a-f0-9:]+(?:%[\w.-]+)?",
    re.I,
)
_ORIGIN_MAIN_COUNT_RESULT = re.compile(
    r"^([^\\/\n]*\bexpected [0-9]+/[0-9]+\b[^\n]*, got [0-9]+)/([0-9]+)$"
)


def _origin_main_get_host_repeats(value, implicit):
    if implicit and value.isalpha():
        return ()
    name, _, address = value.partition(' (')
    if address.endswith(')') and _ORIGIN_MAIN_HOST_VALUE.fullmatch(name):
        try:
            ipaddress.ip_address(address[:-1])
        except ValueError:
            return ()
        return (name, address[:-1])
    host = _ORIGIN_MAIN_HOST_VALUE.fullmatch(value)
    if host:
        name = host['name'] or value
        if name == 'None' or name.isdecimal():
            return ()
        if name.startswith('[') and ':' in name:
            return (name, name[1:-1])
        return (name,)
    if re.fullmatch(r'[\w.-]+(?:[ \t]+[\w.-]+)+', value) and any(c.isdigit() for c in value):
        return (value,)
    return ()


def frozen_origin_main_get_path_free_text(text, *, syntax_source=False, frame_source=False):
    """Frozen copy of origin/main (83de7dcb9) ``get_path_free_text`` as regression oracle."""
    hosts = set()
    text = str(text)
    marker = '\0'
    while marker in text:
        marker = '\0' + uuid.uuid4().hex + '\0'

    def clean_line(line, *, comment_start=None):
        if 'Could not acquire file lock on ' in line:
            line = _ORIGIN_MAIN_LOCK_PATH.sub(lambda m: m[1] + get_safe_file_name(m[2]), line)
        result = _ORIGIN_MAIN_COUNT_RESULT.match(line)
        pieces = []
        paths = []
        quotes = []
        quote = None
        word = end = 0
        host_end = None
        escaped = False
        for match in _ORIGIN_MAIN_LOG_TOKEN.finditer(line):
            gap = line[end:match.start()]
            pieces.append(gap)
            end = match.end()
            token = match[0]
            closing = (frame_source and quote and end == len(line) and token.endswith(quote)
                       and (match['url'] or match['bare']))
            if match['url']:
                token = marker
            elif match['address']:
                parenthesized = line[match.start() - 1] == '('
                if not parenthesized or (host_end is not None and line[host_end:match.start()].strip() == '('):
                    try:
                        address = match['address'].rstrip('.')
                        ipaddress.ip_address(address)
                    except ValueError:
                        pass
                    else:
                        hosts.add(address)
                        token = marker + match['address'][len(address):]
            elif match.lastgroup in ('login', 'endpoint', 'single', 'double', 'bare'):
                value = match[match.lastgroup].strip()
                if closing:
                    value = value[:-1]
                trimmed = value.rstrip('.;!?')
                suffix = value[len(trimmed):] if match['bare'] else ''
                value = trimmed
                colon = match['bare'] and value.endswith(':') and not value.endswith('::')
                if colon:
                    value = value[:-1]
                if not match['user']:
                    implicit = match['implicit'] is not None and bool(match['bare'])
                    hosts.update(_origin_main_get_host_repeats(value.rsplit('@', 1)[-1], implicit))
                    host_end = end
                token = (match['ssh'] or '') + marker + (':' if colon else '') + suffix
            elif (match['quote'] or (match['prefix'] and not quote)) and not (syntax_source and escaped and not gap):
                decade = quote == token and _ORIGIN_MAIN_DECADE.match(line, end)
                if quote is None or (quote == token and not decade):
                    quotes.append(len(pieces))
                    quote = None if quote else token[-1]
                    word = len(pieces) + 1
            elif match['separator'] or match['count'] or match['format'] or match['ratio']:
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
            cuts = [(paths[0][0], paths[-1][1])]
            if len(quotes) == 2 and len(paths) > 1:
                quoted = (quotes[0] + 1, quotes[1])
                if paths[-1] == quoted and paths[-2][1] < quotes[0]:
                    cuts = [(paths[0][0], paths[-2][1]), quoted]
                elif paths[0] == quoted and quotes[1] + 1 < paths[1][0]:
                    cuts = [quoted, (paths[1][0], paths[-1][1])]
            for start, stop in reversed(cuts):
                path = ''.join(pieces[start:stop])
                pieces[start:stop] = [get_safe_file_name(path) + (':' if path.endswith(marker + ':') else '')]
        return ''.join(pieces)

    def clean_frame_line(line):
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
                    return clean_line(line)
                if token.type == tokenize.OP and token.string.startswith('/'):
                    stop = token.start[1]
                elif token.string == '\\' and end == len(line):
                    stop = token.start[1]
                elif token.type == tokenize.STRING and not line[end:].lstrip().startswith(':'):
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
            if 'string' in str(error.args[0] if error.args else ''):
                return clean_line(line)
        pieces.append(clean_line(line[start:], comment_start=comment_start))
        return ''.join(pieces)

    clean = clean_frame_line if frame_source else clean_line
    text = '\n'.join(clean(line) for line in text.split('\n'))
    for host in sorted(hosts, key=len, reverse=True):
        text = re.sub(r'(?<![\w-])' + re.escape(host) + r'(?![\w-])', marker, text, flags=re.I)
    return text.replace(marker, '<redacted>')


# ---------------------------------------------------------------------------
# Strategies covering all prefixes, secret token shapes, quotes, paths, suffixes
# ---------------------------------------------------------------------------
_CONN_PREFIXES = (
    'Connection closed by ',
    'Connection reset by ',
    'Connection closed by remote host ',
    'Connection to ',
    'Connecting to ',
    'connect to host ',
    'Connection to host ',
    'Failed to resolve ',
    'Connection refused by ',
)
_FIELD_PREFIXES = (
    'user: ',
    'host: ',
    'user=',
    'host=',
    'hostname: ',
    'Authentication failed for user: ',
    'Cannot reach remote host: ',
    'Cancelled by user: ',
    'Closed by host: ',
)
_SSH_AUTH_PREFIXES = (
    'Connection closed by invalid user ',
    'Connection closed by authenticating user ',
    'Connection closed by authenticated user ',
    'Connection reset by invalid user ',
    'Connection closed by user ',
)
_PATH_PREFIXES = (
    'Cannot read ',
    'open ',
    'lock on ',
)

_STATUS_WORDS = (
    'failed', 'closed', 'refused', 'lost', 'reset', 'dropped',
    'unreachable', 'aborted', 'interrupted', 'terminated',
    'disconnected', 'unavailable', 'timeout', 'request', 'cancel', 'abort',
)
_HOST_STATUS_WORDS_SET = frozenset((
    'failed', 'closed', 'refused', 'lost', 'reset', 'dropped',
    'unreachable', 'aborted', 'interrupted', 'terminated',
    'disconnected', 'unavailable',
))
_PROSE_STATUS_WORDS_SET = frozenset((
    'timeout', 'cancel', 'cancelled', 'canceled',
    'request', 'requested', 'interrupt', 'interrupted', 'abort', 'aborted',
))
_CLOSED_COUNT_SINGULAR = frozenset((
    'worker', 'conflict', 'server', 'host', 'node',
    'speaker', 'peer', 'chunk', 'file',
))
_CLOSED_COUNT_PLURAL = frozenset((
    'workers', 'conflicts', 'servers', 'hosts', 'nodes',
    'speakers', 'peers', 'chunks', 'files',
))
# Complete closed set of words the post-redaction restore pass may ever reveal
# beyond origin/main (excluding small decimal counts before closed count nouns).
_CLOSED_RESTORE_WORDS = (
    _HOST_STATUS_WORDS_SET
    | _PROSE_STATUS_WORDS_SET
    | frozenset(('user', 'host', 'timed', 'authenticating', 'authenticated', 'invalid'))
)
_WORD_TOKEN_RE = re.compile(r'\w+')
_SUFFIXES = (
    '',
    ' port 22',
    ' failed',
    ' closed',
    ' reset',
    ' dropped',
    ' unreachable',
    ' lost',
    ' timed out',
    ' refused: x',
    ' now',
    ' again',
    ' error: refused',
    ' retry',
    ' request timed out',
    ';',
    ']',
    '|',
    '&',
    ':',
    '.',
    '/',
    '!atlas7',
    '?user-pc',
    ';zq7box',
    '..atlas7',
)
_FIELD_SEPARATORS = (';', ' ', '] ', '|', '&', ':', '.', '/', '; ', ', ', '?', '!')

_PLAIN_SECRETS = (
    'atlas', 'gpubox', 'deploy', 'zq7user', 'zq7host', 'tnr-0', 'node2',
    'gpu_box2', 'atlas.lan', 'zq7.svc', 'zq7-box.internal',
    'n\u00f6de2', '\u00fcber-9', 'h\u00f6st.lan', 'r\u00e9sum\u00e97',
    'user-pc', 'user.example.lan', 'user9',
    'invalid-host', 'invalid.zq7.lan',
    'authenticated-gw', 'authenticating.zq7',
    '42', '7', '123',
    '10.0.7.7', '192.0.2.7', '2001:db8::7', '[2001:db8::7]', 'fe80::1%eth0',
    *_STATUS_WORDS,
)

_HOME_ROOT = posixpath.join('/', 'home')


@st.composite
def _connection_line(draw):
    prefix = draw(st.sampled_from(_CONN_PREFIXES))
    raw_secret = draw(st.sampled_from(_PLAIN_SECRETS))
    quote_kind = draw(st.sampled_from(('none', 'single', 'double', 'curly_s', 'curly_d')))
    suffix = draw(st.sampled_from(_SUFFIXES))

    if quote_kind == 'single':
        token = f"'{raw_secret}'"
    elif quote_kind == 'double':
        token = f'"{raw_secret}"'
    elif quote_kind == 'curly_s':
        token = f"\u2018{raw_secret}\u2019"
    elif quote_kind == 'curly_d':
        token = f"\u201c{raw_secret}\u201d"
    else:
        token = raw_secret

    line = prefix + token + suffix
    # Intentional readability phrase: "connect/Connection to host <status>" with strict H1 boundary.
    is_intentional_host_status = (
        quote_kind == 'none'
        and prefix in ('connect to host ', 'Connection to host ')
        and raw_secret.lower() in _HOST_STATUS_WORDS_SET
        and suffix in (
            '', ' failed', ' closed', ' reset', ' dropped', ' unreachable',
            ' lost', ' timed out', ' refused: x', ' now', ' again',
            ' error: refused', ' retry', ' request timed out', ';', '.',
        )
    )
    secrets = [] if is_intentional_host_status else [raw_secret]
    if suffix in ('!atlas7', '?user-pc', ';zq7box', '..atlas7'):
        secrets.append(suffix.lstrip('!?;.'))
    return line, secrets


@st.composite
def _field_and_escape_line(draw):
    prefix = draw(st.sampled_from(_FIELD_PREFIXES))
    first = draw(st.sampled_from(('zq7', 'CORP', 'deploy', 'atlas', 'n\u00f6de2', 'user-pc', 'timeout', 'abort')))
    second = draw(st.sampled_from(('atlas', 'zq7host', 'gpubox', 'tnr-0', '10.0.7.7', 'n\u00f6de2')))
    mode = draw(st.sampled_from((
        'bare', 'single', 'double', 'single_trail_bs', 'double_trail_bs',
        'single_escape', 'double_escape', 'single_unclosed_escape', 'double_unclosed_escape',
        'json_pair', 'bracket_pair',
    )))
    sep = draw(st.sampled_from(_FIELD_SEPARATORS))
    second_field = draw(st.sampled_from((
        f"host='{second}'", f'host="{second}"', f'host: {second}', f'user={second}',
        f'"host": "{second}"', f'"host"={second}',
    )))

    if mode == 'bare':
        line = f'{prefix}{first}{sep}{second_field}'
        is_intentional_prose = (
            prefix in ('Cancelled by user: ', 'Closed by host: ')
            and first.lower() in _PROSE_STATUS_WORDS_SET
            and sep in ('; ', ' ', ', ')
        )
        secrets = [second] if is_intentional_prose else [first, second]
    elif mode == 'single':
        line = f"{prefix}'{first}'{sep}{second_field}"
        secrets = [first, second]
    elif mode == 'double':
        line = f'{prefix}"{first}"{sep}{second_field}'
        secrets = [first, second]
    elif mode == 'single_trail_bs':
        line = f"{prefix}'{first}\\'{sep}{second_field}"
        secrets = [first, second]
    elif mode == 'double_trail_bs':
        line = f'{prefix}"{first}\\"{sep}{second_field}'
        secrets = [first, second]
    elif mode == 'single_escape':
        line = f"{prefix}'{first}\\'x'{sep}{second_field}"
        secrets = [first, second]
    elif mode == 'double_escape':
        line = f'{prefix}"{first}\\"x"{sep}{second_field}'
        secrets = [first, second]
    elif mode == 'single_unclosed_escape':
        line = f"{prefix}'{first}\\'s{sep}{second_field}"
        secrets = [first, second]
    elif mode == 'double_unclosed_escape':
        line = f'{prefix}"{first}\\"s{sep}{second_field}'
        secrets = [first, second]
    elif mode == 'json_pair':
        escaped_kind = draw(st.sampled_from(('\\"', '\\\\', '\\\\\\"')))
        line = f'{{"user":"{first}{escaped_kind}u","host":"{second}"}}'
        secrets = [first, second]
    else:
        line = f"[user='{first}\\'] [host='{second}']"
        secrets = [first, second]
    return line, secrets


@st.composite
def _ssh_auth_line(draw):
    prefix = draw(st.sampled_from(_SSH_AUTH_PREFIXES))
    user = draw(st.sampled_from((
        'zq7user', 'deploy', 'user-pc', 'invalid-u', 'n\u00f6de2', 'zq7 x',
        'CORP\\zq7u', 'zq7/v', 'host:',
    )))
    quoted_user = draw(st.sampled_from(('none', 'single', 'double')))
    if ' ' in user and quoted_user == 'none':
        quoted_user = 'single'
    user_text = f"'{user}'" if quoted_user == 'single' else f'"{user}"' if quoted_user == 'double' else user

    tail_kind = draw(st.sampled_from(('host', 'from_host', 'comma_ip', 'field_after', 'glued_after', 'user_only')))
    host = draw(st.sampled_from(('10.0.7.7', '2001:db8::7', '[2001:db8::7]', 'atlas', 'tnr-0', 'atlas.lan', 'user-pc')))
    suffix = draw(st.sampled_from(('', ' port 22', ' port 22 [preauth]', '; retry', '.', ' /srv/Zq7p/f.mp3')))

    if tail_kind == 'host':
        line = f'{prefix}{user_text} {host}{suffix}'
        secrets = [user, host]
    elif tail_kind == 'from_host':
        line = f'{prefix}{user_text} from {host}{suffix}'
        secrets = [user, host]
    elif tail_kind == 'comma_ip':
        ip = draw(st.sampled_from(('10.0.7.7', '192.0.2.7')))
        line = f'{prefix}{user_text},{ip} port 22'
        secrets = [user, ip]
    elif tail_kind == 'field_after':
        line = f'{prefix}{user_text} host: {host}'
        secrets = [user, host]
    elif tail_kind == 'glued_after':
        line = f'{prefix}host: aborted?{host}'
        secrets = [host]
    else:
        line = f'{prefix}{user_text}{suffix}'
        secrets = [user]
    if 'Zq7p' in suffix:
        secrets.append('Zq7p')
    return line, [s for s in secrets if s not in ('host:',)]


@st.composite
def _scorer_style_mixed_line(draw):
    """Mixed line combining prefixes, counts/nouns, glued punctuation, quotes, and paths."""
    lead = draw(st.sampled_from(('', 'ERROR ', '[sshd] ', 'retry 2: ', '{', '/srv/Zq7p/a.log: ')))
    prefix = draw(st.sampled_from((
        'connect to host ', 'Connection to host ', 'Connecting to host ',
        'Connection closed by ', 'Connection reset by ', 'Connection closed by user ',
        'Connection closed by invalid user ', 'Connection closed by authenticating user ',
        'Connection to ', 'Connecting to ', 'Failed to resolve ', 'Connection refused by ',
        'Cancelled by user: ', 'Closed by host: ', 'user=', 'host=',
    )))
    secret = draw(st.sampled_from((
        'zq7', 'atlas7', 'tnr-0', 'user-pc', 'user.example.lan', 'invalid-host',
        'n\u00f6de2', '10.0.7.7', '2001:db8::7', '42', '1', '2', 'CORP\\zq7u',
    )))
    mid = draw(st.sampled_from((
        'failed', 'lost', 'timeout', 'abort', 'workers', 'worker', 'hosts', 'error', 'retry', 'request',
        'during', 'port 22', 'host: atlas7', 'user="zq7\\"s host="atlas"',
    )))
    sep = draw(st.sampled_from((' ', ';', '!', '?', '..', ', ', ': ', '/', '\\')))
    tail = draw(st.sampled_from((
        '', ' port 22', ' (10.0.7.7)', ' retry ' + secret, ' /srv/Zq7q/f.mp3',
        " \u2018Zq7r\u2019s Dir/a.mp3\u2019",
    )))
    line = f'{lead}{prefix}{secret}{sep}{mid}{tail}'
    secrets = [secret]
    if 'atlas7' in mid:
        secrets.append('atlas7')
    if 'atlas"' in mid:
        secrets.append('atlas')
    if 'Zq7p' in lead:
        secrets.append('Zq7p')
    if 'Zq7q' in tail:
        secrets.append('Zq7q')
    if 'Zq7r' in tail:
        secrets.append('Zq7r')
    return line, secrets


@st.composite
def _path_with_quotes_and_possessives_line(draw):
    prefix = draw(st.sampled_from(_PATH_PREFIXES))
    root = draw(st.sampled_from((_HOME_ROOT, '/srv', '')))
    opener, closer = draw(st.sampled_from((
        ('\u2018', '\u2019'),
        ('\u201c', '\u201d'),
        ("'", "'"),
        ('"', '"'),
        ('', ''),
    )))
    closed = draw(st.booleans()) if opener else False
    seg1 = draw(st.sampled_from(('zq7', 'Zq7a\u2019w', 'Bob\u2019s Mix', 'O\u2019Brien Dir', 'Zq7 Rock \u201980s')))
    seg2 = draw(st.sampled_from(('Kids\u2019 Songs', 'Zq7bs\u2019 w', 'The Jones\u2019 Files', "Zoe's Dir", 'My \u201d Dir', 'My \u201cQ\u201d Dir')))
    seg3 = draw(st.sampled_from(('SubDir', "Zq7c'w", 'Extra Folder', '')))
    suffix = draw(st.sampled_from(('', ' port 22', ' failed', ' and done')))

    parts = [p for p in (root, seg1, seg2, seg3, 'a.mp3') if p]
    path = '/'.join(parts).replace('//', '/')
    end_quote = closer if closed else ''
    line = f'{prefix}{opener}{path}{end_quote}{suffix}'

    # Distinct secret substrings inside the directory segments (never the filename a.mp3).
    secrets = []
    for seg in (seg1, seg2, seg3):
        for word in re.findall(r'[A-Za-z][A-Za-z0-9]{2,}', seg):
            if word not in ('Mix', 'Dir', 'Rock', 'The', 'SubDir', 'Extra', 'Folder'):
                secrets.append(word)
    return line, secrets


_OVERLAP_HEADS = ('ci', 'zq7', 'kq9', 'gw4')
_OVERLAP_SHARED = ('ops7', 'web1', 'lan2', 'corp')
_OVERLAP_TAILS = ('atlas', 'corp7', 'build9', 'models')


@st.composite
def _overlap_host_user_line(draw):
    """A user name continues the host's dotted name (H1 overlap family)."""
    head = draw(st.sampled_from(_OVERLAP_HEADS))
    shared = draw(st.sampled_from(_OVERLAP_SHARED))
    tail = draw(st.sampled_from(_OVERLAP_TAILS))
    host = f'{head}.{shared}'
    user = f'{shared}.{tail}'
    host_field = draw(st.sampled_from((
        f'host={host}',
        f'connect to host {host} port 22',
        f'host: "{host}"',
        f'Permanently added {host}',
        f'getaddrinfo failed for {host}',
    )))
    user_field = draw(st.sampled_from((
        f'user={user}',
        f"user: '{user}'",
        f'Connection closed by invalid user {user} 10.9.1.4 port 22',
        f'Connection closed by user {user} 10.9.1.4 port 22',
        f'"user": "{user}"',
        f'Connection reset by authenticating user {user}',
    )))
    fields = [host_field, user_field]
    if draw(st.booleans()):
        fields.reverse()
    field_sep = draw(st.sampled_from((' ', '; ', '\n')))
    chain = f'{host}.{tail}' if draw(st.booleans()) else f'{host}.{tail}.x2'
    tail_sep = draw(st.sampled_from((' retry ', '; ', '\n', ' then ')))
    line = field_sep.join(fields) + tail_sep + chain
    return line, [host, user, head, shared, tail]


generated_log_line = st.one_of(
    _connection_line(),
    _field_and_escape_line(),
    _ssh_auth_line(),
    _path_with_quotes_and_possessives_line(),
    _scorer_style_mixed_line(),
    _overlap_host_user_line(),
)


def _count_secret(secret, text):
    if re.match(r'\w', secret):
        return len(re.findall(r'(?<![\w-])' + re.escape(secret) + r'(?![\w-])', text, flags=re.I))
    return text.count(secret)


def _extract_non_redacted_words(text):
    return _WORD_TOKEN_RE.findall(text.replace('<redacted>', ' '))


def _is_allowed_revealed_token(token, head_out):
    if token.lower() in _CLOSED_RESTORE_WORDS:
        return True
    if token.isascii() and token.isdecimal() and len(token) <= 6:
        nouns = _CLOSED_COUNT_SINGULAR if token == '1' else _CLOSED_COUNT_PLURAL
        pattern = re.compile(
            r'(?<!\w)' + re.escape(token) + r'[ \t]+(?:' + '|'.join(sorted(nouns)) + r')(?=[ \t]|$|[,;!?).:](?:[ \t]|$))',
            re.I,
        )
        return pattern.search(head_out) is not None
    return False


class LogRedactionDifferentialProperties(unittest.TestCase):
    @given(generated_log_line)
    def test_every_secret_hidden_by_origin_main_stays_hidden_on_head(self, case):
        line, secrets = case
        base_out = frozen_origin_main_get_path_free_text(line)
        head_out = get_path_free_text(line)
        for secret in secrets:
            if secret.lower() in _CLOSED_RESTORE_WORDS:
                continue
            if _count_secret(secret, head_out) > _count_secret(secret, base_out):
                if _is_allowed_revealed_token(secret, head_out):
                    continue
                self.fail(
                    f'Regression vs origin/main: {secret!r} hidden on base ({base_out!r}) '
                    f'but leaked on head ({head_out!r}) for input {line!r}'
                )

    @given(generated_log_line)
    def test_every_token_revealed_beyond_origin_main_is_in_closed_word_lists(self, case):
        line, _secrets = case
        base_out = frozen_origin_main_get_path_free_text(line)
        head_out = get_path_free_text(line)
        base_counts = Counter(_extract_non_redacted_words(base_out))
        head_counts = Counter(_extract_non_redacted_words(head_out))
        extra = head_counts - base_counts
        for token in extra:
            self.assertTrue(
                _is_allowed_revealed_token(token, head_out),
                f'Disallowed token {token!r} revealed on head ({head_out!r}) '
                f'vs origin/main ({base_out!r}) for input {line!r}',
            )

    @given(
        st.sampled_from(('Connection to ', 'Connecting to ', 'Failed to resolve ', 'Connection refused by ')),
        st.sampled_from(('1', '2', '7', '42', '123')),
        st.sampled_from((
            'now', 'again', 'reset', 'dropped', 'unreachable', 'lost', 'failed',
            'refused: x', 'port 22', 'error: Connection refused', 'retry', 'request timed out', '',
        )),
    )
    def test_numeric_host_aliases_without_count_noun_always_redact(self, prefix, num, suffix):
        line = f'{prefix}{num}' + (f' {suffix}' if suffix else '')
        base_out = frozen_origin_main_get_path_free_text(line)
        head_out = get_path_free_text(line)
        if num not in base_out:
            self.assertNotIn(num, head_out, f'{num!r} leaked in {head_out!r} for {line!r}')

    @given(
        st.sampled_from(('Connection closed by ', 'Connection reset by ', 'Connection closed by remote host ')),
        st.sampled_from(('user', 'invalid', 'authenticated', 'authenticating')),
        st.sampled_from(('-pc', '.example.lan', '-gw', '.zq7.lan', '9')),
        st.sampled_from(('', ' port 22', ' failed')),
    )
    def test_hosts_prefixed_with_ssh_keywords_always_redact(self, prefix, keyword, tail, suffix):
        host = keyword + tail
        line = f'{prefix}{host}{suffix}'
        base_out = frozen_origin_main_get_path_free_text(line)
        head_out = get_path_free_text(line)
        self.assertNotIn(host, base_out)
        self.assertNotIn(host, head_out, f'{host!r} leaked in {head_out!r} for {line!r}')

    @given(_overlap_host_user_line())
    def test_overlap_user_names_never_split_origin_main_hosts(self, case):
        # H1: a longer additive user repeat must not split a host origin/main hides whole.
        line, secrets = case
        base_out = frozen_origin_main_get_path_free_text(line)
        head_out = get_path_free_text(line)
        for secret in secrets:
            if _count_secret(secret, head_out) > _count_secret(secret, base_out):
                self.fail(
                    f'H1 overlap leak: {secret!r} hidden on base ({base_out!r}) '
                    f'but leaked on head ({head_out!r}) for input {line!r}'
                )
        base_counts = Counter(_extract_non_redacted_words(base_out))
        head_counts = Counter(_extract_non_redacted_words(head_out))
        for token in head_counts - base_counts:
            self.assertTrue(
                _is_allowed_revealed_token(token, head_out),
                f'Disallowed token {token!r} revealed on head ({head_out!r}) '
                f'vs origin/main ({base_out!r}) for input {line!r}',
            )

    def test_property_module_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(found), 4)
        for name, configured in found.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, configured, name)


if __name__ == '__main__':
    unittest.main()
