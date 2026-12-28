"""Compiled log-redaction patterns, closed word sets, and repeat extractors."""
import errno
import ipaddress
import re
import tokenize

from lazy_regex import lazy_compile

# Tokenize the whole diagnostic together. In particular an apostrophe in a
# word must have the same meaning for counters, quoted paths and division.
# _LOG_TOKEN and its helper patterns preserve origin/main's redaction floor
# while extending host/curly-quote matching and avoiding regex backtracking.
_STRING_PREFIX = r"(?:[bruft]|[bft]r|r[bft])"
_WORD_APOSTROPHE = r"(?<=[^\W_])'(?=[^\W\d_])"
_CURLY_WORD_APOSTROPHE = r"(?<=[^\W_])\u2019(?=[^\W\d_])"
_CURLY_CLOSE_END = r"(?=:?[.;!?]*(?:[\s,)}]|$))"
_DECADE = lazy_compile(r"\d{2}s\b", re.I)
_LOCK_PREFIX = 'Could not acquire file lock on '
_LOCK_WAIT = lazy_compile(r' within \S+ seconds\.')
_LOCK_TAIL = lazy_compile(r'\.lock(?= within \S+ seconds\.)')
_LOG_TOKEN = lazy_compile(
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
_HOST_VALUE = lazy_compile(r"(?P<name>\w[\w.-]*|\[[\w:.%-]+\])(?::\d+)?|[a-f0-9]*:[a-f0-9:]+(?:%[\w.-]+)?", re.I)
_COUNT_RESULT = lazy_compile(r"^([^\\/\n]*\bexpected [0-9]+/[0-9]+\b[^\n]*, got [0-9]+)/([0-9]+)$")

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
_STRICT_BOUNDARY_RE = lazy_compile(r"(?:[ \t]+|$|[,;!?).](?:[ \t]|$))")
_STRICT_END_OR_PUNCT = lazy_compile(r"(?:$|[,;!?).](?:[ \t]|$))")
_HOST_STATUS_FOLLOW = lazy_compile(r"(?:[ \t]+(?!\s|port\s+\d+\b)|$|[,;!?).](?:[ \t]|$))", re.I)
_TIMED_OUT_FOLLOW = lazy_compile(r"[ \t]+out(?=(?:[ \t]+(?!\s|port\s+\d+\b)|$|[,;!?).](?:[ \t]|$)))", re.I)
_PROSE_COLON_LEAD = lazy_compile(r"(?:^|[\s(\[{;,])(?:Connection[ \t]+)?(?:cancell?ed|closed)[ \t]+by[ \t]+$", re.I)
_PROSE_COLON_FIELD = lazy_compile(r"^(?:user|host)[ \t]*:[ \t]*([a-z]+)$", re.I)
_PROSE_COLON_AFTER_USER = lazy_compile(rf":[ \t]*([a-z]+){_STRICT_BOUNDARY}", re.I)
_PROSE_USER_FOLLOW_RE = lazy_compile(rf"[ \t]+([a-z]+){_STRICT_BOUNDARY}", re.I)
_COUNT_PREFIX_RE = lazy_compile(r"^(?:connect(?:ion|ing) to|Connection refused by|Failed to resolve)[ \t]+$", re.I)
_COUNT_NOUN_FOLLOW = lazy_compile(rf"[ \t]+([a-z]+){_STRICT_COUNT_BOUNDARY}", re.I)
_HOST_STATUS_PREFIX_RE = lazy_compile(r"^connect(?:ion|ing)?[ \t]+to[ \t]+host[ \t]+$", re.I)
_CONN_CLOSED_BY_RE = lazy_compile(r"^Connection (?:closed|reset) by[ \t]+$", re.I)
_USER_WORD_AFTER_RE = lazy_compile(r"[ \t]+user(?=[ \t]+)", re.I)
_SPACES_RE = lazy_compile(r"[ \t]+")

# Additive pass helpers (#3157, #3161): strictly more redacting than origin/main.
_SSH_AUTH_NON_HOST_RE = lazy_compile(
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
_SSH_AUTH_TAIL_RE = lazy_compile(
    r"(?P<space>[ \t]+)"
    rf"""(?:(?:'(?P<sq>{_SSH_QUOTED_SINGLE})'|"(?P<dq>{_SSH_QUOTED_DOUBLE})")|(?P<user>[^\s,;)}}]+))""",
    re.I,
)
_SSH_AUTH_HOST_RE = lazy_compile(
    r"(?:[ \t]+(?:from[ \t]+)?|[,)][ \t]*from[ \t]+)(?P<host>[\w@.:%\[\]-]+)(?=[\s,;)}!?]|$)(?![ \t]*=)",
    re.I,
)
_SSH_CONN_TAIL_RE = lazy_compile(
    r"(?P<space>[ \t]+)(?!port[ \t]+\d+\b)(?P<user>[^\s,;)}:/\\]+)[ \t]+"
    r"(?P<open>\([ \t]*)?(?P<host>[\w@.:%\[\]-]+)(?(open)[ \t]*\)|(?=[\s,;)}!?]|$))(?![ \t]*=)",
    re.I,
)
_SSH_SINGLE_HOST_RE = lazy_compile(
    r"(?P<space>[ \t]+)(?P<host>[\w@.:%\[\]-]+)(?=[\s,;)}!?]|$)(?![ \t]*=)",
    re.I,
)
_SSH_LIST_TOKEN_RE = lazy_compile(r"(?P<host>[\w@.:%\[\]-]+)(?=[\s,;)}!?]|$)(?![ \t]*=)")
_SSH_CLOSE_RE = lazy_compile(r"[ \t]*\)(?![ \t]*=)")
_SSH_LABEL_VALUE_RE = lazy_compile(r"[ \t]+(?:[0-9]+|[a-zA-Z-]+(?:[ \t]+[a-zA-Z-]+)*)(?=[ \t]*,)")
_SSH_LIST_STATUS_RE = lazy_compile(r"(?:timed[ \t]+out|closed)(?=[ \t]*,)", re.I)
_SSH_LIST_SUFFIX_RE = lazy_compile(r"[.:]+")
_SSH_ERRNOS = frozenset(errno.errorcode.values()) | {'E2BIG', 'ECONNRESET', 'ETIMEDOUT', 'EPIPE'}
_SSH_DIAGNOSTIC_RE = lazy_compile(
    r"(?:HTTP|TLS|SSL|SSH|OpenSSH|SFTP|SOCKS?)v?\d+(?:\.\d+)*"
    r"|v\d+(?:\.\d+)+|IPv[46]|(?:TCP|UDP|QUIC)\d+"
    r"|(?:err(?:or|no)?|wsa)-?\d+|(?-i:EAI\d+|E\d{2,})",
    re.I,
)
_SHORT_HOST_RE = lazy_compile(r"[^\W_]+(?:-+[^\W_]+)*")
_ENDPOINT_SLOT_KINDS = frozenset(('login', 'endpoint', 'url', 'address'))
_SSH_ROLE_HOST_RE = lazy_compile(
    r"\bConnection (?:closed|reset) by[ \t]+"
    r"(?:(?:peer|server|remote)[ \t]+(?P<open>\([ \t]*)?|(?P<bare_open>\([ \t]*))",
    re.I,
)
_COUNT_HOST_RE = lazy_compile(
    r"[ \t]+(?:[a-z-]+[ \t]+)*(?P<noun>[a-z]+)[ \t]*\((?P<host>[\w@.:%\[\]-]+)\)", re.I,
)
_PORT_FOLLOW_RE = lazy_compile(r"[ \t]+port[ \t]+\d+\b", re.I)
_BRACKET_HOST_RE = lazy_compile(r"\[[\w:.%-]+\]", re.I)
# Accept Unicode letters after a dot without treating versions like TLS1.3 as hosts.
_DOT_WORD_RE = lazy_compile(r"\.[^\W\d_]|^\d+(?:\.\d+){3}\.?$")
_PORT_ADDRESS_RE = lazy_compile(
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


_JOINED_STRING_STARTS = {getattr(tokenize, name, None) for name in ('FSTRING_START', 'TSTRING_START')}
_JOINED_STRING_ENDS = {getattr(tokenize, name, None) for name in ('FSTRING_END', 'TSTRING_END')}

# A traceback frame's first line: `  File "<path>", line N, in <function>`.
# Exception groups indent frames with vertical bars. Match only at the start
# of a chunk, allowing literal newlines inside the quoted path (#3262).
_TRACEBACK_FILE = lazy_compile(r'([ \t|]*File ")([\s\S]*?)(", line \d+(?=(?:, in [^\n]*)?(?:\n|$)))')
