"""SSH, endpoint, slot-marker, and closed-set restoration redaction helpers."""
import ipaddress
import re
import tokenize
from typing import TypeGuard

from atofe_redaction_patterns import (
    _BRACKET_HOST_RE,
    _CONN_CLOSED_BY_RE,
    _COUNT_HOST_RE,
    _COUNT_NOUN_FOLLOW,
    _COUNT_PREFIX_RE,
    _DECADE,
    _DOT_WORD_RE,
    _ENDPOINT_SLOT_KINDS,
    _HOST_STATUS_FOLLOW,
    _HOST_STATUS_PREFIX_RE,
    _HOST_STATUS_WORDS,
    _JOINED_STRING_ENDS,
    _JOINED_STRING_STARTS,
    _PORT_ADDRESS_RE,
    _PORT_FOLLOW_RE,
    _PROSE_COLON_AFTER_USER,
    _PROSE_COLON_FIELD,
    _PROSE_COLON_LEAD,
    _PROSE_COLON_STATUS_WORDS,
    _PROSE_USER_FOLLOW_RE,
    _PROSE_USER_FOLLOWERS,
    _READABLE_COUNT_NOUNS,
    _READABLE_COUNT_PLURAL,
    _READABLE_COUNT_SINGULAR,
    _SHORT_HOST_RE,
    _SPACES_RE,
    _SSH_AUTH_HOST_RE,
    _SSH_AUTH_KEYWORDS,
    _SSH_AUTH_NON_HOST_RE,
    _SSH_AUTH_TAIL_RE,
    _SSH_CLOSE_RE,
    _SSH_CONN_TAIL_RE,
    _SSH_DIAGNOSTIC_RE,
    _SSH_ERRNOS,
    _SSH_LABEL_VALUE_RE,
    _SSH_LIST_STATUS_RE,
    _SSH_LIST_SUFFIX_RE,
    _SSH_LIST_TOKEN_RE,
    _SSH_ROLE_HOST_RE,
    _SSH_SINGLE_HOST_RE,
    _STRICT_BOUNDARY_RE,
    _STRICT_END_OR_PUNCT,
    _TIMED_OUT_FOLLOW,
    _USER_WORD_AFTER_RE,
    _get_host_repeats,
    _get_user_repeats,
)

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

    def is_list_item(candidate: re.Match[str] | None, end_limit: int) -> TypeGuard[re.Match[str]]:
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
