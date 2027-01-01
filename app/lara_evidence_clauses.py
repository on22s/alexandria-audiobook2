"""Split the text around a quotation into sentences and clauses and find their subjects.

Part of the roxy_speaker_phrases split (#4403).
"""

import re
from english_noun_heads import HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS
from lazy_regex import lazy_compile
from qwen_align import DOTTED_TITLE_PREFIXES
from dialogue_spans import get_nested_quote_matcher as _get_nested_quote_matcher

from roxy_quote_vocabulary import (
    _CLAUSE_TOKEN_RE,
    _CLAUSE_VERB_STOP_RE,
    _COMMA_ADJUNCT_RE,
    _DISPLAYED_DETERMINERS,
    _DREAM_SETTING_RE,
    _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE,
    _ELLIPTIC_ORDINAL_NP_RE,
    _EPISTEMIC_UNCERTAINTY_ADVERB_RE,
    _INANIMATE_DELIVERY_ACTIVE_RE,
    _LISTENER_NEGATION_RE,
    _LISTENER_TAIL_FORBIDDEN_RE,
    _LIVE_SPEECH_OR_OVERRIDE_RE,
    _LIVE_TAKEOVER_RE,
    _MEDIA_DEVICE_ANCHORS,
    _PLAYBACK_ACTIVE_RE,
    _PLAYBACK_CANCEL_RE,
    _PLAYBACK_NEGATION_RE,
    _PLAYBACK_QUOTE_NP,
    _POLYSEMOUS_SOURCE_NOUNS,
    _QUOTED_NAME_OPERAND,
    _QUOTED_NAME_REFERENCE,
    _SENTENCE_END,
    _SHUTDOWN_MANNER,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _SUBJECT_PRONOUNS,
    _UPCOMING_QUOTE_HEAD,
)
from roxy_quote_marks import (
    _is_single_quote_opener,
    _record_single_quote_closer,
    _single_quote_span_limit,
)
from lara_noun_phrases import (
    _EMBEDDED_INTERROGATIVE_RE,
    _EPISTEMIC_POSSIBILITY_MODAL_RE,
    _LABEL_CODE_TOKEN_RE,
    _LISTENER_PARTICIPLE_TAIL_RE,
    _LISTENER_VP_RE,
    _NP_POST_MODIFIER_STOPS,
    _OBSERVER_NEGATED_INACTION_VP_RE,
    _context_labels_noun_as_object,
    _extract_governing_np,
    _get_source_operand_text,
    _is_evidence_upper_initial,
    _is_valid_device_label_words,
    _is_valid_proper_name_words,
    _matches_noun_set,
)


def _is_valid_listener_tail(tail):
    """True when `tail` contains only adverbial/PP/participial listener modifiers."""
    rest = tail.strip()
    while rest:
        part = _LISTENER_PARTICIPLE_TAIL_RE.match(rest)
        if part:
            rest = rest[part.end():].strip()
            continue
        return not _LISTENER_TAIL_FORBIDDEN_RE.search(rest)
    return True


def _is_observer_negated_inaction_vp(cleaned):
    """True when a subjectless negated VP expresses only passive observer inaction."""
    if _PLAYBACK_CANCEL_RE.search(cleaned):
        return False
    match = _OBSERVER_NEGATED_INACTION_VP_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])


def _is_pure_listener_vp(vp):
    """True when a subjectless coordinated VP expresses only listening/waiting/attention."""
    cleaned = vp.strip(" ,;:-—–")
    if not cleaned or len(cleaned) > 120:
        return False
    if _is_observer_negated_inaction_vp(cleaned):
        return True
    if _LIVE_SPEECH_OR_OVERRIDE_RE.search(cleaned) or _LISTENER_NEGATION_RE.search(cleaned):
        return False
    match = _LISTENER_VP_RE.match(cleaned)
    if not match:
        return False
    return _is_valid_listener_tail(cleaned[match.end():])
_DEVICE_CANCEL_ACTION_RE = lazy_compile(
    r"\b(?:cancels?|cancelled|canceled|overrides?|overrode|replaces?|replaced|ignores?|ignored|"
    r"fails?\s+to|failed\s+to|refuses?\s+to|refused\s+to|ceases?\s+to|ceased\s+to)\b",
    re.IGNORECASE,
)
_NO_UPCOMING_QUOTE_RE = lazy_compile(rf"\bno\s+{_UPCOMING_QUOTE_HEAD}\b", re.IGNORECASE)
_PLAYBACK_QUOTE_NP_RE = lazy_compile(rf"\b{_PLAYBACK_QUOTE_NP}\b", re.IGNORECASE)


def _has_asserted_cancel_action(clause):
    match = _DEVICE_CANCEL_ACTION_RE.search(clause)
    if not match or re.search(r"\b(?:if|unless|whether)\b", clause, re.I):
        return False
    lead = clause[:match.start()].strip()
    if not lead:
        return True
    actor = _extract_clause_subject_np(clause, clause)
    if not actor:
        return False
    words = ([actor["det"]] if actor["det"] else []) + list(actor["tokens"])
    subject = " ".join(words).casefold()
    lead = lead.casefold()
    if lead == subject:
        return True
    return lead.startswith(subject + " ") and bool(re.fullmatch(
        rf"(?:(?:has|had|did) )?{_SHUTDOWN_MANNER}", lead[len(subject) + 1:] + " "))


def _clause_negates_upcoming_source(clause, *, allow_elliptic=False):
    """True when `clause` explicitly negates an upcoming-utterance source binding."""
    if _NO_UPCOMING_QUOTE_RE.search(clause):
        return True
    has_target = bool(_PLAYBACK_QUOTE_NP_RE.search(clause)) or (
        allow_elliptic and bool(_ELLIPTIC_ORDINAL_NP_RE.search(clause))
    )
    return has_target and bool(_PLAYBACK_NEGATION_RE.search(clause))
_EXPLICIT_CLAUSE_SUBJECT_START_RE = lazy_compile(
    r"^(?:the|a|an|this|that|these|those|my|your|his|her|its|our|their|"
    r"he|she|they|i|we|it|someone|somebody|nobody|everyone|everybody|"
    r"both|all|each|either|neither|\d+)\b",
    re.IGNORECASE,
)


def _has_explicit_clause_subject(text):
    """True when `text` begins with an explicit subject NP rather than a bare VP."""
    stripped = text.strip()
    if _QUOTED_NAME_REFERENCE.match(stripped):
        return True
    if not stripped:
        return False
    if _EXPLICIT_CLAUSE_SUBJECT_START_RE.match(stripped):
        return True
    first = _CLAUSE_TOKEN_RE.match(stripped)
    if not first:
        return False
    tok = first.group(0)
    if _is_evidence_upper_initial(tok):
        return True
    return _matches_noun_set(tok, _HUMAN_ROLE_NOUNS)


def _is_known_subject_head_noun(word, context):
    return (
        _matches_noun_set(word, _MEDIA_DEVICE_ANCHORS)
        or _matches_noun_set(word, _HUMAN_ROLE_NOUNS)
        or _matches_noun_set(word, _POLYSEMOUS_SOURCE_NOUNS)
        or _context_labels_noun_as_object(context, word.casefold())
    )


def _extract_clause_subject_np(clause, full_context):
    """Extract the leading grammatical subject NP from a full clause (stopping before its verb)."""
    head_clause = re.split(r"[,.;:!?()\[\]—–\r\n\u2028\u2029]", clause.strip(), maxsplit=1)[0]
    for pattern in (_PLAYBACK_ACTIVE_RE, _INANIMATE_DELIVERY_ACTIVE_RE):
        match = pattern.search(head_clause)
        if match and match.start() > 0:
            head_clause = head_clause[:match.start()].strip()
            break
    if _QUOTED_NAME_REFERENCE.match(head_clause):
        return _extract_governing_np(head_clause, full_context)
    head_clause = _get_source_operand_text(head_clause, full_context)
    raw_tokens = _CLAUSE_TOKEN_RE.findall(head_clause)
    if not raw_tokens:
        return None
    idx = 0
    det = None
    first_cf = raw_tokens[0].casefold()
    if first_cf in _DISPLAYED_DETERMINERS or first_cf == "its":
        det = first_cf
        idx = 1
    words = []
    limit = min(len(raw_tokens), idx + 8)
    for pos in range(idx, limit):
        tok = raw_tokens[pos]
        tok_cf = tok.casefold()
        if not words and det is None and tok_cf in _SUBJECT_PRONOUNS:
            words.append(tok)
            break
        if tok_cf in _NP_POST_MODIFIER_STOPS:
            break
        if words and _CLAUSE_VERB_STOP_RE.match(tok):
            break
        if words and (tok_cf in _DISPLAYED_DETERMINERS
                      or tok_cf in {"its", "it", "her", "him", "them", "me", "us"}):
            if len(words) >= 2 and not _is_known_subject_head_noun(words[-1], full_context):
                words.pop()
            break
        if words and _is_evidence_upper_initial(words[-1]) and not _is_evidence_upper_initial(tok):
            break
        words.append(tok)
        if _is_known_subject_head_noun(tok, full_context):
            next_tok = raw_tokens[pos + 1] if pos + 1 < limit else None
            if next_tok is None:
                break
            next_is_appos_name = (
                _matches_noun_set(tok, _HUMAN_ROLE_NOUNS)
                and _is_evidence_upper_initial(next_tok)
            )
            if (not next_is_appos_name
                    and (bool(_CLAUSE_VERB_STOP_RE.match(next_tok))
                         or not _is_known_subject_head_noun(next_tok, full_context))):
                break
    if not words:
        return None
    return {"det": det, "tokens": tuple(words)}
_SENTENCE_WITH_DELIM_RE = lazy_compile(r"([.!?…。！？;\r\n\u2028\u2029]+)")


def _split_evidence_sentences_with_spans(nfc):
    """Split `nfc` into `(start, sentence, is_question)` tuples without splitting dotted titles."""
    # Keep the full operand, including an internal dot, at its original offsets.
    masked = _QUOTED_NAME_OPERAND.sub(lambda m: " " * len(m[0]), nfc)
    masked = _LABEL_CODE_TOKEN_RE.sub(lambda m: m[0].replace(".", " "), masked)
    parts = _SENTENCE_WITH_DELIM_RE.split(masked)
    sentences = []
    buf = ""
    buf_start = None
    cursor = 0
    for i in range(0, len(parts), 2):
        delim = parts[i + 1] if i + 1 < len(parts) else ""
        chunk_start = cursor
        chunk = nfc[cursor:cursor + len(parts[i])]
        cursor += len(chunk) + len(delim)
        if buf_start is None:
            buf_start = chunk_start
        if (delim == "." and i + 2 < len(parts)
                and parts[i + 2].startswith((" ", "\t"))):
            last_tok = _CLAUSE_TOKEN_RE.findall(chunk)
            if last_tok and last_tok[-1].casefold() in DOTTED_TITLE_PREFIXES:
                buf += chunk + delim
                continue
        raw = buf + chunk
        stripped = raw.strip()
        if stripped:
            lead_ws = len(raw) - len(raw.lstrip())
            sentences.append((buf_start + lead_ws, stripped, "?" in delim or "？" in delim))
        buf = ""
        buf_start = None
    if buf_start is not None and buf.strip():
        lead_ws = len(buf) - len(buf.lstrip())
        sentences.append((buf_start + lead_ws, buf.strip(), False))
    return sentences


_ASSERTIVE_THAT_CLAUSE_RE = lazy_compile(r"\bthat\b", re.IGNORECASE)
_LEADING_EPISTEMIC_ADV_COMMA_RE = lazy_compile(
    r"^\s*(?:perhaps|maybe|possibly|probably|apparently|supposedly|presumably)\s*,",
    re.IGNORECASE,
)
_TRAILING_INTERROGATIVE_INTRO_RE = lazy_compile(
    r"\b(?:whether|if|perhaps|maybe|possibly|probably|apparently|supposedly|presumably|"
    r"wonders?|wondered|wondering|asks?|asked|asking|doubts?|doubted|doubting|"
    r"questions?|questioned|questioning|checks?|checked|checking|"
    r"unsure|uncertain|not\s+(?:sure|certain)|"
    r"tried\s+to\s+(?:establish|determine|tell|see|find\s+out|know|confirm))\s*$",
    re.IGNORECASE,
)


def _collapse_lead_in_adjuncts(lead_in):
    """Collapse comma-delimited parenthetical adjuncts without crossing a new assertive clause."""
    work = lead_in
    for _ in range(4):
        match = _COMMA_ADJUNCT_RE.search(work)
        if not match:
            break
        before = work[:match.start()].rstrip()
        after = work[match.end():].lstrip()
        if (after and _ASSERTIVE_THAT_CLAUSE_RE.search(after)
                and not _TRAILING_INTERROGATIVE_INTRO_RE.search(before)):
            break
        work = f"{before} {after}".strip() if after else f"{before} "
    return work


def _has_epistemic_uncertainty(lead_in, predicate_span=""):
    """True when an embedded interrogative, epistemic adverb, or possibility modal hedges a source."""
    collapsed = _collapse_lead_in_adjuncts(lead_in)
    if _LEADING_EPISTEMIC_ADV_COMMA_RE.match(collapsed):
        return True
    local_lead = collapsed.rsplit(",", 1)[-1]
    if _EMBEDDED_INTERROGATIVE_RE.search(local_lead):
        return True
    if predicate_span and re.search(r"\bif\s*$", local_lead, re.IGNORECASE):
        if _EMBEDDED_INTERROGATIVE_RE.search(f"{local_lead.rstrip()} {predicate_span.lstrip()}"):
            return True
    if (_EPISTEMIC_UNCERTAINTY_ADVERB_RE.search(local_lead)
            or _EPISTEMIC_UNCERTAINTY_ADVERB_RE.search(predicate_span)):
        return True
    return bool(_EPISTEMIC_POSSIBILITY_MODAL_RE.search(predicate_span))


def _is_dream_framed_delivery(clause):
    """A dream can frame the clause or modify the delivery directly."""
    clause = clause.strip()
    frame = _DREAM_SETTING_RE.search(clause)
    if not frame:
        return False
    if frame.start() == 0:
        rest = clause[frame.end():].lstrip()
        return rest.startswith(",") or _has_explicit_clause_subject(rest)
    if frame.end() != len(clause):
        return False
    before = clause[:frame.start()].rstrip(" ,")
    for pattern in (_INANIMATE_DELIVERY_ACTIVE_RE, _ELLIPTIC_INANIMATE_DELIVERY_ACTIVE_RE, _LIVE_TAKEOVER_RE):
        for delivery in pattern.finditer(before):
            if re.fullmatch(r"(?:\s+(?:aloud|live|personally|in person))*", before[delivery.end():], re.I):
                return True
    return False


def _split_nested_quote_segments(text):
    """Split `text` into unquoted chunks and top-level balanced quoted spans."""
    find_close = _get_nested_quote_matcher(text)
    length = len(text)
    segments = []
    plain = []
    memo = {}  # the single-quote checks look ahead, and share what they find
    pos = 0
    while pos < length:
        char = text[pos]
        close_pos = find_close(pos)
        if close_pos is None:
            close_pos = -1
        if char in _SINGLE_QUOTE_OPEN_CLOSE and _is_single_quote_opener(text, pos):
            single_closer = _SINGLE_QUOTE_OPEN_CLOSE[char]
            limit = _single_quote_span_limit(text, pos)
            stack = [(pos, single_closer)]
            cursor = pos + 1
            while cursor < limit:
                level_closer = stack[-1][1]
                if (text[cursor] == level_closer
                        and _record_single_quote_closer(
                            text, cursor, limit, stack[-1][0], memo=memo)):
                    stack.pop()
                    if not stack:
                        close_pos = cursor
                        break
                else:
                    inner_closer = _SINGLE_QUOTE_OPEN_CLOSE.get(text[cursor])
                    if inner_closer is not None and _is_single_quote_opener(text, cursor):
                        stack.append((cursor, inner_closer))
                cursor += 1
        if close_pos != -1:
            if plain:
                segments.append(("plain", "".join(plain)))
                plain = []
            inner = text[pos + 1:close_pos].strip()
            nxt = close_pos + 1
            while nxt < length and text[nxt].isspace():
                nxt += 1
            ends_sentence = bool(inner and inner[-1] in _SENTENCE_END)
            starts_new = nxt >= length or _is_evidence_upper_initial(text[nxt])
            mask_token = "“”." if ends_sentence and starts_new else "“”"
            segments.append(("quote", inner, mask_token))
            pos = close_pos + 1
            continue
        plain.append(char)
        pos += 1
    if plain:
        segments.append(("plain", "".join(plain)))
    return segments


def _project_quote_evidence(segments):
    """Build an outer-clause scan string keeping candidate name/label spans and their offsets."""
    out = []
    quote_spans = []
    offset = 0
    for seg in segments:
        if seg[0] == "plain":
            chunk = seg[1]
            out.append(chunk)
            offset += len(chunk)
            continue
        _, inner, mask_token = seg
        words = inner.split()
        if _is_valid_proper_name_words(words) or _is_valid_device_label_words(words):
            quoted = f"“{inner}”"
            quote_spans.append((offset, offset + len(quoted)))
            out.append(quoted)
            offset += len(quoted)
        else:
            out.append(mask_token)
            offset += len(mask_token)
    return "".join(out), quote_spans
