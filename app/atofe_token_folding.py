"""Unicode case-folding rules and linear-time multi-token redaction."""
import functools
import re
import unicodedata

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
