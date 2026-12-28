"""Find the speech tag or action beat beside a quotation and the subject it names.

Part of the roxy_speaker_phrases split (#4403).
"""

import re
from lazy_regex import lazy_compile
from dialogue_spans import LINE_BREAK as _LINE_BREAK

from roxy_quote_vocabulary import (
    NAME_TITLE_PREFIXES,
    _CONTINUATION_LINE_WRAP,
    _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS,
    _CONTINUATION_TAG_PRONOUNS,
    _DASH_TAG_INTRODUCER,
    _PARAGRAPH_BREAK,
    _PRINTED_MEDIUM_PHRASE_RE,
    _SENTENCE_END,
    _SENTENCE_OPENING_WORDS,
    _SIBLING_TAG_ADVERBIAL_TAIL,
    _SIBLING_TAG_INV_SUBJECT_SPLIT,
    _SIBLING_TAG_LEADING_PUNCT,
    _SIBLING_TAG_VERB_FIRST_RE,
    _SIBLING_TAG_VERB_RE,
    _SILENT_IN_WORD,
    _SOURCE_TAG_VERBS,
    _TAG_ADVERB,
    _TAG_ALIAS_TITLE,
    _TAG_DOTTED_TITLE,
    _TAG_OBJECT_PRONOUNS,
    _TAG_OTHER_TITLE,
    _TAG_OTHER_TITLE_START,
    _TAG_PERIOD,
)
from roxy_alias_identity import (
    _COMBINING_MARK_CHARS,
    _CONTINUATION_OWN_TAG_CLAUSE,
    _CONTINUATION_OWN_TAG_DETERMINER_INVERTED,
    _CONTINUATION_OWN_TAG_INVERTED,
    _CONTINUATION_OWN_TAG_INVERTED_NAMED,
    _CONTINUATION_OWN_TAG_NAMED_CLAUSE,
    _SIBLING_TAG_INTERJECTION_TAIL,
    _TAG_NAME,
    _TAG_WORD,
    _get_title_key,
    _is_valid_tag_name,
)
from lara_noun_phrases import _is_evidence_lower_word, _is_evidence_word, _normalize_evidence_text

# One source for the object-pronoun alternation (Rule 15).
_TAG_OBJECT = (rf"(?:(?-i:{'|'.join(sorted(_TAG_OBJECT_PRONOUNS))})"
               rf"|{_TAG_NAME})")


def _compile_speech_tag(before, after):
    """Keep the reporting clause and its raw capture bounds the same for both name reads."""
    return lazy_compile(
        rf"^[ \t]*(?:[,;][ \t]*)?(?:"
        rf"(?P<before>{before})(?:[ \t]+(?P<adv_before>{_TAG_ADVERB}))?[ \t]+"
        rf"(?:(?P<verb_before>{_SOURCE_TAG_VERBS})(?:[ \t]+(?P<adv_after>{_TAG_ADVERB}))?(?:[ \t]+to[ \t]+(?P<obj_b>{_TAG_OBJECT}))?|"
        rf"(?P<verb_told>told|tells)[ \t]+(?P<obj_t>{_TAG_OBJECT})(?:[ \t]+(?P<adv_after_t>{_TAG_ADVERB}))?)|"
        rf"(?P<verb_after>{_SOURCE_TAG_VERBS})[ \t]+(?P<after>{after})"
        rf"(?:[ \t]+{_TAG_ADVERB})?(?:[ \t]+to[ \t]+(?P<obj_a>{_TAG_OBJECT}))?)"
        r"(?=[ \t]*(?:[,.!?:;。]|…(?!\w)))", re.IGNORECASE)


_SOURCE_SPEECH_TAG = _compile_speech_tag(
    rf"(?:{_TAG_ALIAS_TITLE}[ \t]+)?{_TAG_NAME}", rf"(?:{_TAG_OTHER_TITLE}[ \t]+)?{_TAG_NAME}")
# A second read can cross a period only inside a complete cast label. Keep
# the ordinary name grammar for objects, titles and continuation guards.
_TAG_INITIAL = rf"[^\W\d_][{_COMBINING_MARK_CHARS}{_SILENT_IN_WORD}]*\."
_DOTTED_SUBJECT = (rf"(?:{_TAG_DOTTED_TITLE}[ \t]+)?(?:{_TAG_WORD}[ \t]+){{0,2}}"
                   rf"{_TAG_WORD}\.[ \t]+(?:{_TAG_INITIAL}[ \t]+){{0,2}}"
                   rf"(?:{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,2}}?|\d+)")
_DOTTED_SPEECH_TAG = _compile_speech_tag(_DOTTED_SUBJECT, _DOTTED_SUBJECT)
# A lowercase reporting verb the lists do not carry, followed immediately by
# a capitalised name, is the same inverted own-tag shape ("interposed Kit.",
# "came Kit's reply.", "was Kit's answer."). The first word must start
# lowercase and the next word must start uppercase, so a lowercase non-name
# clause ("somebody began.", "she added afterwards,") and a participle that
# names a character later ("fixing her eyes upon Elinor,") stay continuations.
_CONTINUATION_OWN_TAG_VERB_FIRST = lazy_compile(
    r"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    r"(?-i:[a-z])[^\W\d_]*[ \t]+"
    r"(?P<subject>(?-i:[A-Z])[\w’'-]*)"
    r"(?:[ \t]+[\w’'-]+(?:[ \t]+[\w’'-]+){0,2})?"
    r"(?=[ \t]*[,.!?:;])")
_CONTINUATION_COORDINATORS = frozenset({"and", "or"})
# A colon may introduce the tag ("No": Kit said it flatly.), and a tag may sit
# in parentheses ("No" (Kit said).) (#2454). A parenthesis holds a tag only
# when it is subject-first: a stage direction there ("(apostrophising Adèle)",
# "(with a faltering voice)") is the same speaker's action.
_CONTINUATION_COLON_INTRODUCER = lazy_compile(r"^[ \t]*:")
_CONTINUATION_PARENTHESISED_TAG = lazy_compile(r"^[ \t]*\((?P<tag>[^()]{1,80})\)")
# A period inside a title abbreviation ("Mrs. Bennet said.", "Col. Brandon
# said.") is a character _TAG_WORD cannot cross, so the continuation guards
# would miss the quotation's own tag or beat. This is a shape, not a second
# title list (Rule 15): any capitalised word of up to six letters followed by
# a period and a word that can follow a title has the period dropped before
# matching. The coordinated form is included ("Mr. and Mrs. Bennet said."),
# where the word after the first title is lowercase "and" (or "&") rather than
# the next capitalised name (#2391 r6 BLOCKER 2: stripping only before a
# capitalised word was how r4 lost the gate-2 fix). The flattened text is only
# tested; it never becomes evidence, and the direct read does not use it.
# Out-of-vocabulary titles ("Col.", "M.", "Messrs.") therefore work without
# extending #2388's NAME_TITLE_PREFIXES. A coordinated title may spell its
# conjunction as "&" ("Mr. & Mrs. Bennet said."); the guard shapes read words,
# so "&" is normalised to "and" before matching (#2391 r7 LOW 2), with or
# without spaces around it ("Mr.&Mrs. Bennet said.", #2454).
_CONTINUATION_AMPERSAND = lazy_compile(r"[ \t]*&[ \t]*")
_CONTINUATION_DOTTED_ABBREVIATION = lazy_compile(
    r"\b(?P<title>[A-Z][a-z]{0,5})\.(?=[ \t]+(?:[A-Z]|and\b))")

_SIBLING_TAG_AFTER_WORDS = frozenset({
    "across", "after", "again", "aloud", "and", "as", "at", "away", "back",
    "before", "behind", "beside", "down", "from", "in", "into", "now", "off",
    "on", "once", "onto", "out", "over", "still", "then", "through", "to",
    "toward", "towards", "under", "up", "while", "with", "without",
})
_SIBLING_TAG_NEXT_TOKEN_RE = lazy_compile(r"^[ \t]+([^\s.,;:!?…—–\-\(\[\)\]]+)")
_SIBLING_TAG_NOT_PARTICIPLE = frozenset({
    "anything", "everything", "nothing", "something", "thing",
})


def _extract_mixed_sibling_tag_subject(tail):
    """Extract the reporting subject word list from a mixed-sibling tag, or None."""
    rest = _SIBLING_TAG_LEADING_PUNCT.sub("", _normalize_evidence_text(tail))
    dash = _DASH_TAG_INTRODUCER.match(rest)
    if dash:
        rest = rest[dash.end():]
    if not rest:
        return None
    inv = _SIBLING_TAG_VERB_FIRST_RE.match(rest)
    if inv:
        after = inv.group("after")
        if not _PRINTED_MEDIUM_PHRASE_RE.search(after):
            clause = _SIBLING_TAG_INV_SUBJECT_SPLIT.split(after, 1)[0].strip()
            words = _strip_leading_tag_adverb(clause).split()
            if words:
                return words
    verb = _SIBLING_TAG_VERB_RE.search(rest)
    if not verb or verb.start() == 0:
        return None
    after_verb = rest[verb.end():]
    if not _is_valid_tag_post_verb(after_verb):
        return None
    before = rest[:verb.start()].strip()
    if not before or any(c in _SENTENCE_END for c in before):
        return None
    before = _SIBLING_TAG_INTERJECTION_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    before = _SIBLING_TAG_ADVERBIAL_TAIL.sub("", before).strip()
    before = _strip_leading_tag_adverb(before)
    words = before.split()
    return words or None


def _strip_leading_tag_adverb(before):
    words = before.split()
    if len(words) >= 2 and _is_evidence_lower_word(words[-1]) and words[-1].endswith("ly"):
        return " ".join(words[:-1])
    return before


def _is_valid_tag_post_verb(after_verb):
    if _PRINTED_MEDIUM_PHRASE_RE.search(after_verb):
        return False
    stripped = after_verb.lstrip(" \t")
    if not stripped or stripped[0] in ".,;:!?…—–-([":
        return True
    word_match = _SIBLING_TAG_NEXT_TOKEN_RE.match(after_verb)
    if not word_match:
        return False
    word = word_match.group(1)
    if not _is_evidence_word(word, allow_period=False):
        return False
    word_cf = word.casefold()
    return (word_cf in _SIBLING_TAG_AFTER_WORDS
            or (_is_evidence_lower_word(word)
                and word_cf not in _SIBLING_TAG_NOT_PARTICIPLE
                and word_cf.endswith(("ly", "ing"))))
_DIRECT_TAG_LINE_BREAK = lazy_compile(_LINE_BREAK)
# A beat's pre-subject adverb is sentence-initial, so its first letter may be
# uppercase ("Slowly, Kit shook his head."); _TAG_ADVERB is lowercase-only.
_CONTINUATION_BEAT_ADVERB = (
    r"(?-i:[A-Za-z][\w’'" + _SILENT_IN_WORD + r"-]*ly)")
# A coordinated adverb phrase before the subject is still the beat's adverb
# slot, not its subject: "Slowly and carefully, Kit shook his head." and
# "Slowly, carefully, Kit shook his head." (#2391 r7 LOW 1). A list runs to
# four adverbs joined by "and" or a comma, and a later adverb may carry one
# lowercase word before it: a degree word ("Slowly and somewhat reluctantly,
# Kit…") or the "and" of a ", and" list ("Slowly, carefully, and quietly,
# Kit…"). "Slowly, carefully and quietly, Kit…" is covered too (#2454).
_CONTINUATION_BEAT_ADVERB_LINK = r"(?:[ \t]*,[ \t]*|[ \t]+and[ \t]+)"
_CONTINUATION_BEAT_ADVERB_PHRASE = (
    rf"{_CONTINUATION_BEAT_ADVERB}"
    rf"(?:{_CONTINUATION_BEAT_ADVERB_LINK}"
    rf"(?:(?-i:[a-z]+)[ \t]+)?{_CONTINUATION_BEAT_ADVERB}){{0,3}}")
# A sentence opener can repeat, and a repeat word can follow it: "Then again
# Kit laughed.", "And then Kit laughed.". Neither word is the beat's subject.
_CONTINUATION_BEAT_REPEAT_ALT = "again|once|twice|too|also"
# A determiner phrase longer than _TAG_NAME's four-word cap ("the stranger in
# the cloak", "the old man by the door") is still the quotation's own tag. This
# shape is abstain-only: it never becomes evidence and the direct read does not
# use it (NIT 1, #2391 r5). The word cap stays bounded so it cannot run on into
# the next sentence; it covers a subject of up to twelve words, beyond the eight
# the earlier r5 cap allowed (#2391 r6 LOW 3).
_CONTINUATION_LONG_SUBJECT = (
    rf"(?:{'|'.join(sorted(_CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS))})"
    rf"(?:[ \t]+{_TAG_WORD}){{1,11}}")
_CONTINUATION_OWN_TAG_LONG_SUBJECT = lazy_compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?(?:"
    rf"(?P<subject>{_CONTINUATION_LONG_SUBJECT})[ \t]+{_SOURCE_TAG_VERBS}\b"
    rf"|{_SOURCE_TAG_VERBS}[ \t]+(?P<subject_after>{_CONTINUATION_LONG_SUBJECT}))"
    rf"(?=[ \t]*[,.!?:;])", re.IGNORECASE)


def _fold_continuation_line_wraps(text):
    """Fold one paragraph's hard line wraps to spaces; a paragraph break ends it.

    Only physical line wraps (CRLF, CR or LF) need folding here.
    """
    paragraph = _PARAGRAPH_BREAK.split(text, 1)[0]
    return _CONTINUATION_LINE_WRAP.sub(" ", paragraph)


def _get_direct_speech_tag(tail, roster_keys):
    """Leave a lowercase tail after an inverted name to the own-tag check."""
    tag = _SOURCE_SPEECH_TAG.match(tail)
    if tag and tag["after"]:
        name = tag["after"]
        if title := _TAG_OTHER_TITLE_START.match(tail, tag.start("after")):
            # The tag pattern can back off to the rank before a long
            # modifier. Read the following name from the source tail.
            subject = _SIBLING_TAG_INV_SUBJECT_SPLIT.split(tail[title.end():].strip(), 1)[0]
            if _is_valid_tag_name(subject):
                # A complete titled name needs its own roster match. The
                # title alone cannot prove the speaker (#2953).
                return tag if tag.end("after") > title.end() else None
            # "said Gen. Vale left." ends at the roster name. Match again
            # up to its period so both proof offsets end there too.
            if title[0][:-1].casefold() in roster_keys:
                return _SOURCE_SPEECH_TAG.match(tail, 0, title.end())
            return tag
        words = name.split()
        # A capital after a particle may still belong to the name
        # ("Vale de Vere"). Keep that unresolved direct tag.
        if words[0][:1].isupper() and words[-1][:1].islower():
            return None
    return tag


def _get_direct_tag_tail(text):
    """One paragraph of `text` with each single line break as same-length spaces.

    The direct speech-tag read uses this, so a tag split across one hard wrap
    matches (#2387) while every offset into the result is still the offset
    into `text`. `_SOURCE_SPEECH_TAG` separates words with `[ \t]+`, so a CRLF
    read as two spaces is the same gap. A paragraph break ends the tail, the
    same reading `_fold_continuation_line_wraps` uses.
    """
    paragraph = _PARAGRAPH_BREAK.split(text, 1)[0]
    return _DIRECT_TAG_LINE_BREAK.sub(
        lambda match: " " * len(match.group(0)), paragraph)


def _flatten_continuation_dotted_title(tail):
    """Drop the period of a title abbreviation so the guard shapes can match.

    "Mrs. Bennet said." becomes "Mrs Bennet said.", and the same happens
    anywhere in `tail` ("old Mr. Bennet said."), so a title outside the
    vocabulary ("Col.", "M.", "Messrs.") is covered by the same shape. A
    coordinated "&" is normalised to "and" first, so both spellings of the
    conjunction are covered. Only the period is removed; the whitespace after
    it stays. The result is only tested by the continuation guard and never
    becomes evidence.
    """
    tail = _CONTINUATION_AMPERSAND.sub(" and ", tail)
    return _CONTINUATION_DOTTED_ABBREVIATION.sub(r"\g<title>", tail)


def _quote_ends_with_question(text):
    """Whether a quotation's own text ends in a question mark (incl. ?!)."""
    text = text.rstrip()
    return text.endswith("?") or text.endswith("?!")


def _get_continuation_tag_verb(match):
    """The speech verb a bare continuation tag carries, casefolded."""
    for group in ("verb_a", "verb_b", "verb_c"):
        value = match.group(group)
        if value:
            return value.casefold()
    return None


def _get_continuation_named_clause_subject(tail):
    """The name that opens `tail` before a direct speech verb, or None.

    "Kit said it flatly." is the quotation's own tag even though the direct
    rule cannot read the words after the verb (#2454), and its subject is
    "Kit". A pronoun, a determiner or a sentence opener as the first word is
    not a name, so those return None.
    """
    named = _CONTINUATION_OWN_TAG_NAMED_CLAUSE.match(tail)
    if named is None:
        return None
    subject = named.group("subject")
    first = subject.split()[0]
    key = first.casefold()
    if (first[:1].isupper() and key not in _CONTINUATION_TAG_PRONOUNS
            and key not in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS
            and key not in _SENTENCE_OPENING_WORDS):
        return subject
    return None


def _is_continuation_named_clause(tail):
    """Whether `tail` opens with a capitalised name and a direct speech verb."""
    return _get_continuation_named_clause_subject(tail) is not None


def _get_continuation_inverted_named_tag(tail):
    """The inverted tag with a capitalised subject that opens `tail`, or None.

    `tail` is the text after the closing quote, with or without the guard's
    flattened titles. "says Mr. Ben with the air of a tired man," and "said
    Kit and Ben," match. "said he with a smile," does not, because its
    subject is lowercase.
    """
    match = _CONTINUATION_OWN_TAG_INVERTED_NAMED.match(tail)
    if match is None:
        return None
    # A dotted title in any case marks the quotation's own tag (#2387 L1).
    return match if match.group("title") or match.group("words")[:1].isupper() else None


def _get_continuation_inverted_tag_subject(tail):
    """The one name an inverted tag at the start of `tail` gives, or None.

    `tail` is the folded text after the closing quote; a tag behind a colon
    introducer gives no subject, so its quotation abstains. The subject is the
    dotted title, if any, and the capitalised words after the verb ("Mr. Ben"
    in "says Mr. Ben with the air of a tired man,"). The title keeps its
    period, because the resolver reads "Mr. Ben" as a title and "Mr Ben" as
    an unknown two-word name. It is None when the subject is coordinated
    ("Kit and Ben", "Mr. and Mrs. Vale"), because the tag names two people. A
    possessive ("Kit's mother") and a capitalised pronoun, determiner or
    sentence opener ("said I", "said The man") are left to the resolver,
    which names nobody for them.
    """
    tail = _CONTINUATION_AMPERSAND.sub(" and ", tail)
    match = _get_continuation_inverted_named_tag(tail)
    if match is None:
        return None
    # A failed direct read must not recover an initial or title as an
    # alias when checking earlier speakers in the paragraph.
    words = match.group("words").split()
    if not match["title"] and len(words) == 1 and _TAG_PERIOD.match(tail, match.end("words")):
        return None
    count = 0
    while count < len(words) and words[count][:1].isupper():
        count += 1
    if count < len(words) and words[count].casefold() in _CONTINUATION_COORDINATORS:
        return None
    return ((match.group("title") or "") + " ".join(words[:count])).strip()


def _get_continuation_guard_text(tail):
    """`tail` as the own-tag shapes read it: no colon introducer, flat titles."""
    return _flatten_continuation_dotted_title(
        _CONTINUATION_COLON_INTRODUCER.sub(" ", tail, count=1))


def _has_continuation_own_tag(tail):
    """Whether the text after a closing quote carries that quotation's tag.

    True when `tail` matches the direct-tag rule ("Kit said.", "Kit muttered.",
    "Kit said to Nita."), the same rule behind a dash introducer
    ("No"-Kit said.), a clause-shaped tag ("Kit began.", "Kit went on.",
    "Kit, however, said.", "Kit (smiling) said."), or that clause inverted
    ("began Kit.", "interposed Kit.", "came Kit's reply.", "came the
    reply."), behind a colon or in parentheses ("(Kit said)."), or with
    words the direct rule cannot read after its verb ("Kit said it
    flatly.", "says Mr. Ben with the air of a tired man,"). A subject longer
    than the direct rule's four-word cap ("the old man by the door said.")
    is still recognised, because a quotation with a tag of its own must never
    inherit the previous speaker. A title abbreviation's period ("Mrs. Bennet
    said.", "old Mr. Bennet said.", "Col. Brandon said.") is dropped first,
    because _TAG_WORD cannot cross it.
    Any hit means the quotation belongs to that tag, so it must not inherit
    the previous quotation's speaker; it also means the dash/clause form is
    not evidence.
    """
    parenthesised = _CONTINUATION_PARENTHESISED_TAG.match(tail)
    if parenthesised:
        inner = _flatten_continuation_dotted_title(parenthesised.group("tag") + ".")
        if (_SOURCE_SPEECH_TAG.match(inner)
                or _is_continuation_named_clause(inner)):
            return True
    tail = _get_continuation_guard_text(tail)
    if _SOURCE_SPEECH_TAG.match(tail):
        return True
    dash = _DASH_TAG_INTRODUCER.match(tail)
    if dash and _SOURCE_SPEECH_TAG.match(tail[dash.end():]):
        return True
    clause = _CONTINUATION_OWN_TAG_CLAUSE.match(tail)
    if clause is not None:
        if clause.group("pronoun"):
            return True
        subject = clause.group("subject").split()
        if (subject[0][:1].isupper()
                or subject[0].casefold()
                in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS):
            return True
    if (_is_continuation_named_clause(tail)
            or _get_continuation_inverted_named_tag(tail) is not None):
        return True
    return (_CONTINUATION_OWN_TAG_DETERMINER_INVERTED.match(tail) is not None
            or _CONTINUATION_OWN_TAG_INVERTED.match(tail) is not None
            or _CONTINUATION_OWN_TAG_VERB_FIRST.match(tail) is not None
            or _CONTINUATION_OWN_TAG_LONG_SUBJECT.match(tail) is not None)


# An action beat that names another character is not evidence that the
# quotation continues the earlier tag: "No." Kit crossed his arms. Pronouns and
# determiner phrases ("She", "the man") are not names, so "No." She shook her
# head. keeps the inherited speaker; a beat naming A's own speaker adds
# nothing, so it keeps it too. A sentence-opening word ("Then Kit laughed."),
# optionally followed by a comma and/or one -ly adverb ("Then, Kit laughed.",
# "Then suddenly Kit laughed.", "Slowly, Kit shook his head."), a repeated opener
# and a repeat word ("Then again Kit laughed.") are skipped so the beat's real
# subject is still read. This guard only ever adds an abstention.
_CONTINUATION_SENTENCE_OPENER_ALT = "|".join(sorted(_SENTENCE_OPENING_WORDS))
_CONTINUATION_ACTION_BEAT = lazy_compile(
    rf"^[ \t]*(?:[,;\u2014\u2013-][ \t]*)?"
    rf"(?:(?i:{_CONTINUATION_SENTENCE_OPENER_ALT})[ \t]*,?[ \t]*){{0,2}}"
    rf"(?:(?P<adverb>{_CONTINUATION_BEAT_ADVERB_PHRASE})[ \t]*,?[ \t]*)?"
    rf"(?:(?i:{_CONTINUATION_BEAT_REPEAT_ALT})[ \t]+)?"
    rf"(?P<subject>{_TAG_WORD})"
    rf"(?=[ \t]+{_TAG_WORD}"
    rf"|,[ \t]*{_TAG_WORD}(?:[ \t]+{_TAG_WORD}){{0,2}}[ \t]*,[ \t]*{_TAG_WORD})")


def _get_continuation_action_beat_subject(tail):
    """The character an action-beat clause after the quotation names, or None."""
    flat = _flatten_continuation_dotted_title(tail)
    match = _CONTINUATION_ACTION_BEAT.match(flat)
    if match is None:
        return None
    first = match.group("subject")
    key = first.casefold()
    if (not first[:1].isupper() or key in _CONTINUATION_TAG_PRONOUNS
            or key in _CONTINUATION_OWN_TAG_SUBJECT_DETERMINERS
            or key in _SENTENCE_OPENING_WORDS):
        return None
    if _get_title_key(first) in NAME_TITLE_PREFIXES:
        # "Mrs Bennet crossed her arms." (the period was flattened above).
        rest = flat[match.end():].split()
        return f"{first} {rest[0]}" if rest else None
    return first
