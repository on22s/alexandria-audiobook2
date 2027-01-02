"""Dash-opened dialogue detection, tagging, and nested-quote masking for dialogue_spans."""

from functools import lru_cache
import itertools
import re

from english_noun_heads import HUMAN_ROLE_NOUNS, get_canonical_noun_head
from lazy_regex import lazy_compile
from aisha_quote_conventions import (
    HORIZONTAL_SPACE, PAIRED, _BOOK_DASH_SPACE, _CLOSERS_BY_OPENER, _DASH_SENTENCE_END,
    _PAIRED_MARKS, _chevron_direction, _get_convention_pairs, _paired_spans, _paragraph_breaks,
    classify_german_high_marks, get_guillemet_direction, is_inch_mark,
)


# ONE table defines every dialogue dash: (text, length, strength). The regex,
# the separator set, the length/strength lookups and the certification rule all
# derive from it, so a fourth dash form cannot be recognised by one and
# mis-measured by another (Rule 15, #2395 review 1 nit 1 / low 4). `strong`
# certifies a line-dash convention on its own, in every context, exactly as on
# main. `weak` (`--`) certifies only where the caller passes the whole book's
# detected `dash_lines` convention: a chunk's own shape cannot tell dialogue
# from a ToC row (#2447 gate 2 blocker 2). Single `-` stays out so list
# bullets and hyphenated prose never become dialogue.
DASH_MARKS = (
    ("—", 1, "strong"),   # em dash
    ("–", 1, "strong"),   # en dash
    ("--", 2, "weak"),    # ASCII double hyphen (`---` rules excluded below)
)


def _dash_mark_pattern(mark):
    """-> regex source for one table mark.

    A hyphen-run mark gets boundary lookarounds so `--` never matches inside a
    longer rule (`---`, `----`). Every other mark is matched literally.
    """
    escaped = re.escape(mark)
    return rf"(?<!-){escaped}(?!-)" if set(mark) == {"-"} else escaped


_DASH_MARK_PATTERN = "(?:" + "|".join(
    _dash_mark_pattern(mark) for mark, _length, _strength in DASH_MARKS) + ")"
_DASH_SEPS = frozenset(mark for mark, _length, _strength in DASH_MARKS)
# Longest first, so a later `-` entry cannot shadow `--`.
_DASH_BY_LENGTH = tuple(sorted(DASH_MARKS, key=lambda row: row[1], reverse=True))
DASH_LINE = lazy_compile(
    rf"^[{_BOOK_DASH_SPACE}]*{_DASH_MARK_PATTERN}[{_BOOK_DASH_SPACE}]*(\S.*)$", re.M)
_CHUNK_DASH_LINE = lazy_compile(
    rf"^[{HORIZONTAL_SPACE}]*{_DASH_MARK_PATTERN}[{HORIZONTAL_SPACE}]*(\S.*)$", re.M)

# An epigraph attribution or signature line opens with the same dash as
# dialogue (`--GERTRUDE STEIN _in conversation_`, `--_Ecclesiastes_`). A short
# sequence of capitalised name words (initials and `de`/`van`/`of`-style
# particles allowed), with no sentence-final punctuation and no lowercase word
# other than a particle, has the SHAPE of an attribution (#2395 review 1
# blocker 1, Rule 15). Lowercase words are refused, which subsumes the "no
# lowercase verb" condition: only particles may be lowercase. The shape is
# consulted for the weak `--` form only, by the ONE per-line predicate that
# both whole-book detection and labelling use (`_weak_dash_line_is_dialogue`).
# `—`/`–` lines never consult it, so they keep main's label in every context:
# `— Mamo` in a quote-dense book and the `—John Smith` signature pair are
# main's `other_convention`/SPOKEN verdicts respectively (#2447 gate 2
# blocker 1).
_DASH_ATTRIBUTION_PARTICLES = frozenset(
    ("de", "van", "von", "der", "den", "da", "di", "du", "la", "le", "del",
     "della", "dos", "das", "of", "bin", "ibn", "al", "el", "y", "e"))
_DASH_ITALIC_NOTE = lazy_compile(r"[_*][^_*\r\n]+[_*]")
_DASH_ATTRIBUTION_MAX_WORDS = 5


def is_dash_attribution(line):
    """-> True when a dash-opened line's body has the shape of an attribution.

    The body is the text after the dash and its padding. A fully italic body
    (`_Ecclesiastes_`) keeps its word for the name check; an italic editorial
    annotation after the name (`GERTRUDE STEIN _in conversation_`) is
    decoration. Pure shape read; only weak `--` whole-book detection consults
    it (#2447 gate 2 blocker 2), so a name-only `—` line stays speech
    (`—Mamá`), as on main.
    """
    body = _DASH_ITALIC_NOTE.sub(" ", line or "").strip()
    if not body:
        raw = (line or "").strip()
        if len(raw) >= 2 and raw[0] in "_*" and raw[-1] == raw[0]:
            body = raw[1:-1].strip()
    if not body or body[-1] in _DASH_SENTENCE_END:
        return False
    words = body.split()
    if not 1 <= len(words) <= _DASH_ATTRIBUTION_MAX_WORDS:
        return False
    named = False
    for word in words:
        if word in _DASH_ATTRIBUTION_PARTICLES:
            continue
        if not word[0].isupper():
            return False
        named = True
    return named


def _starts_like_speech(body):
    """-> True when a dash line's body opens like dialogue, not a continuation.

    A `--` line is weak evidence, so it counts toward whole-book detection only
    when it reads as speech: an uppercase or caseless letter, a digit, or
    opening punctuation (`¿`, `¡`, `«`, `"`). A lower-case hard-wrap
    continuation (`--and wept.`) never does (#2447 gate 1 blocker 2).
    """
    return bool(body) and not body[0].islower()


# Whole-book detection cannot certify a chunk, so it asks whether `--` lines
# are this book's dialogue at all; labelling asks the same per-line question
# once the book's weak form is established. A ToC, list or diary row has the
# same "capitalised and punctuated" shape as speech, so those are never
# `--` evidence or `--` dialogue (#2447 gate 2 blocker 2). Kept to a handful
# of shapes, which is enough for the gate repros: a heading word, a
# day-and-month row, or a one-or-two word item. Attribution is the separate
# `_weak_dash_is_attribution` question (`--J. B. Smith, Esq.`).
_DASH_HEADING_SHAPE = lazy_compile(
    r"^(?:contents|table of contents|chapter|volume|part|book|section|act|scene|"
    r"interlude|appendix|preface|foreword|prologue|epilogue|index)\b",
    re.IGNORECASE)
_DASH_DIARY_SHAPE = lazy_compile(r"^\d{1,2}\s+[^\W\d_]+\.\s")
_DASH_SHORT_ITEM_WORDS = 2
# The gate's hard-wrap repro starts directly under a line that continues the
# sentence. Dialogue normally starts a paragraph or follows a finished line.
# This is the establishment floor, not the detection floor: `detect_convention`
# still needs `MIN_CONVENTION_PAIRS` (5) dash lines for ANY convention, so a
# three- or four-line fragment is evidence but not yet a book. The effective
# detection floor for a weak `--` book is therefore 5 (#2447 r5 low 4).
_DASH_WEAK_FLOOR = 3
# Prose opened with `--` (a block quote, a footnote) opens like speech too.
# At least one third of the counted lines must carry a dialogue anchor: `?`/`!`
# or one of the reporting verbs in the table below (Rule 15, no second list).
# Six verse lines or six `--1. See ...` notes carry neither, so they cannot
# establish `--` dialogue (#2447 r5 low 2).
_DASH_ANCHOR_DIVISOR = 3
# Paired-quote spans veto the weak `--` form only when they are AT LEAST AS
# MANY as the counted speech-like weak lines. A real `--` novel quotes a title
# or a letter now and then, so an absolute three-span veto left every real
# `--` book measured (5/5) detecting nothing (#2447 gate 3 low 1). The ratio
# still refuses a paired-quote book whose `--` asides are fewer than its quote
# spans (#2447 r5 low 3). `—`/`–` never consult it: they certify by strength
# as on main.
_DASH_PAIRED_VETO_RATIO = 1


def _weak_dash_is_attribution(body):
    """-> True when a weak `--` body has the shape of an attribution.

    ONE attribution question for detection and labelling (Rule 15, #2447 r1 /
    gate 3 blocker 1). A signature row ends with a full stop, which
    `is_dash_attribution` refuses by design (`--Author Name.` is spoken for
    the strong form), so the stop is removed and the same name-shape question
    asked. Removing this question lets a punctuated signature row become
    `--` evidence (#2447 gate 3 nit 1).
    """
    stripped = (body or "").strip()
    return (is_dash_attribution(stripped)
            or is_dash_attribution(stripped.rstrip(".,;:!")))


def _weak_dash_is_structural(body):
    """-> True when a weak `--` body is a ToC/list/diary row.

    Shape read for detection and labelling alike (Rule 15): these shapes have
    the same capitalised, punctuated look as speech but are never `--`
    dialogue. Attribution (`_weak_dash_is_attribution`) is a separate
    question.
    """
    stripped = body.strip()
    if not stripped:
        return True
    if (_DASH_HEADING_SHAPE.match(stripped)
            or _DASH_DIARY_SHAPE.match(stripped)):
        return True
    words = stripped.split()
    if (stripped[-1] in ".;" and len(words) <= _DASH_SHORT_ITEM_WORDS
            and all(word[0].isupper() or word[0].isdigit() for word in words)):
        return True
    return False


def _weak_dash_is_hard_wrap(text, start):
    """-> True when a weak `--` line continues the previous line's sentence.

    `--I knew it was over.` under `... and then` is a wrapped narration line,
    not a speech line (#2447 gate 2 blocker 2). A blank line, the top of the
    text, or a previous dash line means a real line; a previous line that ends
    with sentence punctuation is finished. The dash forms come from the one
    table, so a fourth form cannot be missed here (Rule 15, #2447 gate 3 nit 2).
    """
    line_start = text.rfind("\n", 0, start) + 1
    previous = text[:max(0, line_start - 1)].rsplit("\n", 1)[-1].rstrip(HORIZONTAL_SPACE)
    if not previous:
        return False
    if _line_dash_mark(previous)[0]:
        return False
    return previous[-1] not in ".!?…:;"


def _weak_dash_line_is_dialogue(text, match):
    """-> True when this weak `--` line passes every per-line dialogue filter.

    ONE predicate for detection and labelling (Rule 15, #2447 gate 3 blocker 1).
    An attribution-shaped body, a body that does not open like speech, a
    ToC/list/diary/signature row and a hard-wrapped continuation are never
    `--` dialogue: the same lines that cannot establish the convention in a
    whole book must not be labelled SPOKEN when the caller supplies one.
    `—`/`–` lines never consult it, exactly as on main.
    """
    body = match.group(1)
    return (not _weak_dash_is_attribution(body)
            and _starts_like_speech(body)
            and not _weak_dash_is_structural(body)
            and not _weak_dash_is_hard_wrap(text, match.start()))


def _weak_dash_evidence(text):
    """-> weak `--` lines that can establish `--` dialogue in a WHOLE book.

    A line opens like speech, is not attribution-shaped, is not a ToC/list/
    diary row and is not a hard-wrapped continuation — the same predicate that
    gates labelling (`_weak_dash_line_is_dialogue`). Chunk certification never
    uses this: it needs the caller's book-level `dash_lines` convention
    instead (`_weak_dash_dialogue_established`).
    """
    for match in DASH_LINE.finditer(text):
        if _line_dash_mark(match.group(0))[1] != "weak":
            continue
        if not _weak_dash_line_is_dialogue(text, match):
            continue
        yield match


def _weak_dash_refused_ranges(text):
    """-> body ranges of weak `--` lines the shared predicate refuses.

    In a book whose weak `--` form IS its dialogue, a line that fails the
    per-line predicate is dialogue-ambiguous, not narration: the model's
    speaker is kept and the row is routed (#2447 r8 BLOCKER 1). The predicate
    is the same one detection and labelling use, so a line can never be
    refused here by one answer and certified there by another (Rule 15).
    """
    ranges = []
    for match in DASH_LINE.finditer(text):
        if _line_dash_mark(match.group(0))[1] != "weak":
            continue
        if not _weak_dash_line_is_dialogue(text, match):
            ranges.append((match.start(1), match.end(1)))
    return ranges


# In a book whose whole-book convention is the weak `--` form, ANY hyphen run
# of two or more opens the line's speech unless it joins two word characters
# (`word--word`) that are not a reporting-verb tag. This is the ONE rule
# (#2447 r11 BLOCKER 1) and it covers every printed opener the earlier rounds
# found: a line-start `--`, a printed `[25]` or `25.` prefix, `(--`, a tight
# `.--` / `?--` / `!--` after a finished sentence, `dijo:--Yo`, a `--- ` typo,
# and an interior `?--preguntó X--.` or `días--dijo X--` tag line whose
# opening dash the edition dropped. There is deliberately no spacing guard:
# the tight form is also how these books open speech after narration, and the
# guard certified such speech NARRATOR where main keeps the model's speaker.
# Routing is the safe direction.
_WEAK_DASH_RUN = lazy_compile(r"-{2,}")


def _weak_dash_run_joins_words(text, start, stop):
    """-> True when the hyphen run at [start, stop) is a narration join.

    A word character on BOTH sides is the interruption form (`crecía--y`,
    `word--word`), which is narration and never opens speech. One side alone
    is a printed opener (`25.--No`, `?--preguntó`, `(--¡Animal!`).

    A reporting verb on the right is the exception: `Hace días--dijo
    Golfín--que…` is a speech tag that abuts the preceding word, not a
    compound, so it opens speech like any other interior tag (#2447 r11
    BLOCKER 1, the gate's no-opener class). The verb vocabulary is the one
    dash table below, not a second list (Rule 15).
    """
    if not (start > 0 and stop < len(text)):
        return False
    left_word = text[start - 1].isalnum() or text[start - 1] == "_"
    right_word = text[stop].isalnum() or text[stop] == "_"
    if not (left_word and right_word):
        return False
    return not _DASH_VERB.match(text, stop)


def _has_weak_dash_speech_opener(text, start, end):
    """-> True when a weak `--` on this line opens speech.

    The ONE opener question (Rule 15, #2447 r11 BLOCKER 1): any hyphen run of
    two or more on the line opens speech unless a word character sits on BOTH
    sides of it (`word--word`). A reporting verb on the right is a tag, not a
    join (`Hace días--dijo Golfín--que…`), so it opens like the other interior
    tags. The dash's own strength and the text before it are not consulted, so
    `.--`, `?--`, `!--`, `(--`, `25.--No`, `25.-- No`, `dijo:--Yo` and the
    `--- ` typo are the same opener. `start` is the first non-space character
    of the line and `end` its end offset.

    The speech may start on the next line: a hard wrap can leave the opener
    last on its line (`Pepe le dijo: --`), and it opens the paragraph's
    following lines like any other opener (#2456). A run with nothing on the
    line before or after it (a rule of hyphens) is not an opener. The caller routes the WHOLE line and
    every later line of the paragraph through it, so a speech whose tag sits
    after a dropped opening dash (`¿En dónde…?--preguntó X--.`) is routed too
    (#2447 r9, r10, r11).
    """
    for run in _WEAK_DASH_RUN.finditer(text, start, end):
        if _weak_dash_run_joins_words(text, run.start(), run.end()):
            continue
        body = run.end()
        while body < end and text[body] in HORIZONTAL_SPACE:
            body += 1
        if body < end or text[start:run.start()].strip(HORIZONTAL_SPACE):
            return True
    return False


def _weak_dash_continuation_ranges(text):
    """-> body ranges of lines that carry or continue weak `--` speech.

    Gutenberg plain text is hard-wrapped, and `DASH_LINE` captures only a
    physical line that STARTS with `--`. A speech can also open after a colon
    or a finished sentence inside a line, or behind a printed line number, and
    every later line of that speech is outside every span. `mark_entries`
    certified those lines narration and `apply_source_narration` overwrote the
    model's speaker with NARRATOR. Main has no `--` convention on such a book
    and keeps the model's speaker, so this is a confident wrong label (#2447
    r9 BLOCKER 1, r10 BLOCKER 1).

    In a book whose weak `--` form is its dialogue, every line that opens or
    continues a speech before the paragraph break that ends it is routed
    instead (dialogue ambiguity, model speaker kept), never narration.
    Paragraphs are read with the shared `_paragraph_breaks` reading, so this
    cannot disagree with the rest of the module about where a paragraph ends
    (Rule 15). Openers are the one shared `_has_weak_dash_speech_opener`
    question, so a `word--word` interruption never starts a route. The caller
    asks only when `_weak_dash_dialogue_established` returned True, which
    refuses a book with any strong `—`/`–` line (`has_strong_dash_line`), so
    every dash line inside this reading is the weak form and an em/en-dash
    book keeps main's behaviour.
    """
    ranges = []
    paragraph_start = 0
    for at, after in _paragraph_breaks(text) + [(len(text), len(text))]:
        seen_weak = False
        for line in re.finditer(r"[^\r\n]+", text[paragraph_start:at]):
            raw = line.group(0)
            start = paragraph_start + line.start() + len(raw) - len(raw.lstrip(HORIZONTAL_SPACE))
            end = paragraph_start + line.end()
            if get_dash_mark(text, start)[0]:
                # Weak form only (the caller's book answer guarantees it):
                # this line opens a new speech, so what follows may continue it.
                seen_weak = True
                continue
            if seen_weak:
                # Already inside a speech: the whole line is its continuation.
                ranges.append((start, end))
                continue
            if _has_weak_dash_speech_opener(text, start, end):
                # The line carries a weak `--` opener anywhere in it. The WHOLE
                # line is routed, not only the text after the dash, so a speech
                # whose tag follows a dropped opening dash keeps the model's
                # speaker (#2447 r11 BLOCKER 1).
                seen_weak = True
                ranges.append((start, end))
        paragraph_start = after
    return ranges


def _weak_dash_is_anchored(body):
    """-> True when a weak `--` body carries a dialogue anchor.

    A block quote or footnote row opens with the same capitalised and
    punctuated shape as speech, so shape alone cannot make it dialogue. A
    `?`/`!` or a reporting verb is the evidence that a line is spoken. The
    verb must be one of the anchors in the shared dash table (#2447).
    """
    return "?" in body or "!" in body or bool(_WEAK_DASH_VERB.search(body))


def _weak_dash_dialogue_established(text):
    """-> True when `text` is a WHOLE book that runs `--` dialogue.

    ONE whole-book question and ONE name for it (Rule 15, #2447 gate 4 nit 2):
    at least `_DASH_WEAK_FLOOR` weak lines open like speech and pass every
    per-line filter, outer quote pairs are fewer than those lines (the ratio
    veto), and a third of the lines carry a dialogue anchor (`?`/`!` or a
    reporting verb from `_WEAK_DASH_VERB`). Called with a chunk it answers about the
    chunk, so the whole-book callers pass their result down through
    `weak_dash=` (`mark_entries`, `split_into_chunk_records`) instead of
    asking again per chunk.

    A book with even one strong `—`/`–` line is an em/en-dash book, and those
    keep main's `--` behaviour: main never read `--` as dialogue in any
    context, so three anchored `--` lines in an em book stay narration
    (#2447 gate 4 nit 1).

    `detect_convention` additionally requires `MIN_CONVENTION_PAIRS` (5)
    dash lines, so the EFFECTIVE detection floor for a weak `--` book is 5:
    three or four lines are established evidence but still too short to be a
    book (#2447 r5 low 4).

    `—`/`–` never enter this predicate: they certify on strength, exactly as
    on main, in every context.
    """
    if has_strong_dash_line(text):
        return False
    evidence = list(_weak_dash_evidence(text))
    if len(evidence) < _DASH_WEAK_FLOOR:
        return False
    if _count_convention_pairs(text) * _DASH_PAIRED_VETO_RATIO >= len(evidence):
        return False
    anchored = sum(1 for match in evidence
                   if _weak_dash_is_anchored(match.group(1)))
    return anchored * _DASH_ANCHOR_DIVISOR >= len(evidence)


def iter_dash_lines(text, convention=None, weak_dash=None):
    """-> dash lines this context may treat as dialogue.

    `—`/`–` always yield, exactly as on main in every context: the attribution
    exclusion is `--`-only (#2447 gate 2 blocker 1). A weak `--` line yields
    only when the caller passes the book's `dash_lines` convention AND the
    weak form is the book's dialogue, and even then only when the line passes
    the shared per-line predicate (`_weak_dash_line_is_dialogue`). A chunk
    cannot see its book, so `weak_dash` carries the whole-book answer from
    `mark_entries` / `split_into_chunk_records`; with it unset the question is
    asked of `text` itself (#2447 gate 3 blocker 1).
    """
    if weak_dash is None:
        weak_dash = _weak_dash_dialogue_established(text)
    weak_certified = convention == "dash_lines" and weak_dash
    for match in _CHUNK_DASH_LINE.finditer(text):
        strength = _line_dash_mark(match.group(0))[1]
        if strength == "weak" and not (
                weak_certified
                and _weak_dash_line_is_dialogue(text, match)):
            continue
        yield match


def count_dash_lines(text):
    """-> dash dialogue lines in a WHOLE book, for `detect_convention`.

    Strong `—`/`–` lines all count, exactly as on main, so em/en-dash books
    keep main's detection. Weak `--` evidence counts only when
    `_weak_dash_dialogue_established` says the book runs `--` dialogue (floor
    + per-line filters + ratio veto + anchor), so a ToC/list/signature/
    hard-wrap book can never become `dash_lines` on those shapes alone (#2447
    gate 2 blocker 2). Not a certification rule: `iter_dash_lines` asks the
    caller's convention instead.
    """
    strong = 0
    for match in DASH_LINE.finditer(text):
        if _line_dash_mark(match.group(0))[1] != "weak":
            strong += 1
    if not _weak_dash_dialogue_established(text):
        return strong
    return strong + sum(1 for _match in _weak_dash_evidence(text))


def has_strong_dash_line(text):
    """-> True when `text` has at least one strong (`—`/`–`) dash line.

    Whole-book detection counts both strengths, so this asks the different
    question an unchecked chunk asks: can `pass_quality` certify a dash line
    here at all? Only the strong forms, exactly as on main (#2447 r5 nit 3).
    Drawn from the one dash table, so a new strong form is covered once.
    """
    for match in _CHUNK_DASH_LINE.finditer(text):
        if _line_dash_mark(match.group(0))[1] == "strong":
            return True
    return False


def _line_dash_mark(line):
    """-> (length, strength) of the dialogue dash opening `line`, or (0, None).

    The line-start lookup every consumer shares, so `DASH_LINE` and the
    table's strength read cannot disagree about where a line's dash begins
    (Rule 15, #2447 gate 3 nit 2).
    """
    return get_dash_mark(line, len(line) - len(line.lstrip(HORIZONTAL_SPACE)))


def get_dash_mark(text, index):
    """-> (length, strength) of a dialogue dash at `index`, or (0, None)."""
    for mark, length, strength in _DASH_BY_LENGTH:
        if not text.startswith(mark, index):
            continue
        if set(mark) == {"-"}:
            if index > 0 and text[index - 1] == "-":
                continue
            if index + length < len(text) and text[index + length] == "-":
                continue
        return length, strength
    return 0, None


def get_dash_mark_length(text, index):
    """-> length of a dialogue dash at `index` (1 for —/–, 2 for `--`), or 0."""
    return get_dash_mark(text, index)[0]


# The paired-quote repair in pass_quality uses a separate English vocabulary.
# These forms need a subject because disse, sagte and сказал can also
# mean "I said". They cannot establish weak -- dialogue by themselves.
_GERMAN_REPORTING_VERBS = (
    "sagte|sagten|fragte|fragten|antwortete|erwiderte|rief|flüsterte|"
    "murmelte|erklärte|meinte|entgegnete"
)
_DASH_SUBJECT_VERBS = (
    # Italian and Portuguese share disse.
    "disse|dissero|rispose|risposero|chiese|domandò|aggiunse|esclamò|"
    "gridò|sussurrò|mormorò|continuò|replicò|spiegò|"
    "disseram|respondeu|responderam|perguntou|falou|acrescentou|exclamou|"
    "gritou|sussurrou|murmurou|continuou|replicou|explicou|"
    # Russian
    "сказал|сказала|сказали|ответил|ответила|ответили|спросил|спросила|"
    "добавил|добавила|воскликнул|воскликнула|крикнул|крикнула|"
    "прошептал|прошептала|продолжил|продолжила|пояснил|пояснила|"
    "произнёс|произнес|произнесла|заметил|заметила|"
    f"{_GERMAN_REPORTING_VERBS}|"
    # Polish
    "powiedział|powiedziała|powiedzieli|odparł|odparła|odpowiedział|"
    "odpowiedziała|zapytał|zapytała|spytał|spytała|dodał|dodała|wyjaśnił|wyjaśniła|"
    "zawołał|zawołała|szepnął|szepnęła|krzyknął|krzyknęła|rzekł|rzekła"
)
_DASH_ENGLISH_TAGS = (
    # English (past and 3sg present; bare infinitives omitted so spoken
    # imperatives like "don't ask" do not trigger a split)
    "said", "says", "replied", "replies", "answered", "answers", "asked", "asks",
    "whispered", "whispers", "murmured", "murmurs", "muttered", "mutters", "mumbled", "mumbles",
    "shouted", "shouts", "yelled", "yells", "cried", "cries", "exclaimed", "exclaims",
    "added", "adds", "continued", "continues", "repeated", "repeats", "responded", "responds",
    "retorted", "retorts", "interrupted", "interrupts", "insisted", "insists",
    "explained", "explains", "inquired", "inquires", "demanded", "demands",
    "stammered", "stammers", "snapped", "snaps", "growled", "growls", "hissed", "hisses",
    "screamed", "screams", "gasped", "gasps", "sighed", "sighs", "called", "calls",
)
_DASH_ENGLISH_FORMS = frozenset(_DASH_ENGLISH_TAGS)
_DASH_ENGLISH_VERBS = "|".join(_DASH_ENGLISH_TAGS)
_DASH_ANCHOR_VERBS = _DASH_ENGLISH_VERBS + "|" + (
    # Spanish (preterite, imperfect, present)
    # First-person forms are speech in a dash line (`— ..., digo, ...`), so
    # they are deliberately absent (#2329 finding 2).
    "dijo|decía|decíamos|decían|dice|dijeron|dicen|contó|"
    "díjole|díjoles|díjome|díjote|díjose|"
    "respondió|respondía|respondían|responde|respondieron|responden|"
    "contestó|contestaba|contestaban|contesta|contestaron|contestan|"
    "preguntó|preguntaba|preguntaban|pregunta|preguntaron|preguntan|"
    "susurró|susurraba|susurra|murmuró|murmuraba|murmura|"
    "gritó|gritaba|gritaban|grita|exclamó|exclamaba|exclama|"
    "añadió|añadía|añade|agregó|agregaba|agrega|"
    "continuó|continuaba|continúa|siguió|seguía|"
    "prosiguió|proseguía|prosigue|repuso|reponía|reponen|"
    "repitió|repetía|repite|replicó|replicaba|replica|"
    "interrumpió|interrumpía|interrumpe|insistió|insistía|insiste|"
    "explicó|explicaba|explica|comentó|comentaba|comenta|"
    "suspiró|suspiraba|suspira|musitó|musitaba|musita|"
    "inquirió|inquiría|inquiere|balbuceó|balbuceaba|balbucea|"
    "gruñó|gruñía|gruñe|espetó|espetaba|espeta|suplicó|suplicaba|suplica|"
    "protestó|protestaba|protesta|advirtió|advertía|advierte|"
    "ordenó|ordenaba|ordena|confesó|confesaba|confiesa|"
    "aclaró|aclaraba|aclara|concluyó|concluía|concluye|"
    "declaró|declaraba|declara|manifestó|manifestaba|manifiesta|"
    "observó|observaba|observa|objetó|objetaba|objeta|"
    "indicó|indicaba|indica|"
    # French (passé simple, imparfait, present; clitic s'/m' handled in prefix)
    "dit|disait|disaient|dirent|disent|"
    "répondit|répondait|répondaient|répond|répondirent|répondent|"
    "demanda|demandait|demandaient|demande|demandèrent|demandent|"
    "murmura|murmurait|murmuraient|murmure|murmurèrent|murmurent|"
    "chuchota|chuchotait|chuchotaient|chuchote|"
    "cria|criait|criaient|crie|crièrent|crient|"
    "écria|écriait|écriaient|écrie|écrièrent|écrient|"
    "exclama|exclamait|exclame|"
    "ajouta|ajoutait|ajoutaient|ajoute|ajoutèrent|ajoutent|"
    "continua|continuait|continuaient|"
    "reprit|repris|reprenait|reprenaient|reprend|poursuivit|poursuivait|poursuit|"
    "répéta|répétait|répétaient|répète|répliqua|répliquait|répliquaient|réplique|"
    "rétorqua|rétorquait|rétorquaient|rétorque|interrompit|interrompait|interrompt|"
    "insista|insistait|insistaient|insiste|expliqua|expliquait|expliquaient|explique|"
    "questionna|questionnait|questionnaient|questionne|interrogea|interrogeait|interroge|"
    "hurla|hurlait|hurle|souffla|soufflait|souffle|"
    "soupira|soupirait|soupiraient|soupire|"
    "balbutia|balbutiait|balbutiaient|balbutie|bégaya|bégayait|bégaie|bégaye|"
    "grommela|grommelait|grommelaient|grommelle|grogna|grognait|grogne|"
    "supplia|suppliait|suppliaient|supplie|protesta|protestait|proteste|"
    "avoua|avouait|avouaient|avoue|déclara|déclarait|déclaraient|déclare|"
    "annonça|annonçait|annonçaient|annonce|conclut|concluait|fit|remarqua|"
    "remarquait|remarquaient|remarque|hasarda|hasardait|hasarde|"
    "bredouilla|bredouillait|bredouille|faisait|faisaient|firent|"
    "concéda|concédait|concédaient|concède|repartit|repartait|"
    # `pensé`/`songé` are deliberately absent: the bare participles are never
    # tags on their own, and Spanish `pensé` is first-person speech
    # (#2390 review 3 finding 1). `pensa`/`pensait` are French tags.
    "pensa|pensait|pensaient|songea|songeait|"
    "objecta|objectait|objectaient|objecte|objectent"
)
# These Polish forms can stand alone on a strong dash line.
_DASH_STRONG_VERBS = _DASH_SUBJECT_VERBS + "|mówił|mówiła|mówili"
_DASH_REPORTING_VERBS = _DASH_STRONG_VERBS + "|" + _DASH_ANCHOR_VERBS
_DASH_TAG_FORMS = tuple(_DASH_REPORTING_VERBS.split("|"))
_DASH_REQUIRES_SUBJECT = frozenset(_DASH_SUBJECT_VERBS.split("|"))
# Spanish compound tags: auxiliary `ha`/`había` + participle (`ha dicho Ana`)
# is one verb phrase, not the auxiliary alone (#2390 review 3 finding 5).
# First-person `he`/`hemos` stay out, like every other first-person form.
_DASH_COMPOUND_AUXILIARIES = frozenset("ha había habían han".split())
_DASH_COMPOUND_PARTICIPLES = frozenset(
    "dicho contestado respondido preguntado susurrado murmurado gritado "
    "exclamado añadido agregado continuado seguido proseguido repuesto "
    "repetido replicado interrumpido insistido explicado comentado "
    "suspirado musitado inquirido balbuceado gruñido espetado suplicado "
    "protestado advertido ordenado confesado aclarado concluido declarado "
    "manifestado observado objetado indicado".split())
_DASH_FRENCH_COMPOUND_AUXILIARIES = frozenset("a avait ont avaient".split())
_DASH_FRENCH_PRONOUNS = frozenset("il elle ils elles on".split())
_DASH_FRENCH_SINGULAR_SPEAKERS = frozenset(
    "docteur professeur médecin maître père mère frère sœur soeur roi reine prêtre curé "
    "juge capitaine commissaire directeur garçon fille homme femme général soldat gardien "
    "vieillard voisin voisine baron comte duc prince monsieur madame mademoiselle".split())
_DASH_FRENCH_PLURAL_SPEAKERS = frozenset(f"{noun}s" for noun in _DASH_FRENCH_SINGULAR_SPEAKERS) | frozenset(
    "enfants élèves gardes parents amis gens autres généraux messieurs mesdames mesdemoiselles".split())
# These reporting participles can precede a bare plural speaker (`ont crié les étudiants.`).
_DASH_FRENCH_BARE_PLURAL_PARTICIPLES = frozenset(
    "crié murmuré répondu chuchoté hurlé soupiré répliqué rétorqué".split())
# These take a person as their object too (`« Le Monde » a interrompu le directeur.`), so a noun behind them proves no speaker.
_DASH_FRENCH_PERSON_OBJECT_PARTICIPLES = frozenset("demandé déclaré interrompu remarqué repris".split())
# Capitalized or not, these open a sentence of the speaker (`« Au feu ! » Qui a crié ?`), not a clause that names one.
_DASH_FRENCH_INDEFINITES = frozenset("qui on personne rien tout cela ça ceci chacun chacune nul nulle aucun aucune".split())
# Where a quotation stands in front of a clause: it begins the turn, or other speech comes first.
_FIRST_QUOTE, _INNER_QUOTE = "first", "inner"
_DASH_FRENCH_COMPOUND_PARTICIPLES = frozenset(
    "dit répondu demandé crié murmuré ajouté déclaré expliqué chuchoté hurlé "
    "soupiré répliqué rétorqué interrompu remarqué conclu avoué continué repris répété".split())
# One reporting verb as a whole word, with an optional Spanish enclitic
# pronoun (`preguntóle`, `contestóles`, `díjole`).
_DASH_TAG_VERB_LIMIT = 4
_DASH_TAG_TOKEN = lazy_compile(r"[^\W\d_]+")
# A period continues a name only before a literal, case-sensitive tag.
# The full tag reader also accepts case variants and Spanish enclitics.
_DASH_BARE_VERB = rf"(?:{_DASH_REPORTING_VERBS})(?!\w)"
_DASH_ENCLITIC = r"(?:les|le|me|te|se|lo|la)"
_WEAK_DASH_VERB = lazy_compile(
    rf"(?:{_DASH_ANCHOR_VERBS}){_DASH_ENCLITIC}?(?!\w)",
    re.IGNORECASE)
_DASH_VERB = lazy_compile(
    rf"{_DASH_BARE_VERB}|(?:{_DASH_ANCHOR_VERBS}){_DASH_ENCLITIC}(?!\w)",
    re.IGNORECASE)
# Words before a reporting verb may name a subject but never an object,
# conjunction, relative, adverb or determiner (#2329 review finding 2).
_DASH_ENGLISH_STOPWORDS = frozenset(
    "an the this that these those my your his her its our their some any no "
    "every each and or but so yet for nor because which who whom whose what "
    "when where while if then here there now again still just only too also "
    "never always not very quite well suddenly finally immediately quietly "
    "softly loudly quickly slowly already almost really perhaps maybe however".split())
_DASH_TAG_STOPWORDS = _DASH_ENGLISH_STOPWORDS | frozenset(
    "el la los las un una unos unas este esta estos estas ese esa esos esas "
    "aquel aquella mi tu su nuestro nuestra y e o u pero sino que como cuando "
    "porque aunque mientras si et mais ou car donc or ni ce cet cette ces mon "
    "ton son notre votre des du autrement tout tous toute toutes comme comment "
    "quand lorsque lorsqu puisque parce afin tandis pendant depuis ainsi alors "
    "enfin pourtant cependant voilà voici ensuite puis malgré selon según "
    "ma che quando perché non poi mas não então как но что когда если не "
    "aber wenn wie dass weil ale gdy jak że nie".split())
# Subject pronouns a tag may carry. First and second person are speech.
_DASH_THIRD_PERSON = frozenset(
    "he she it they one il elle on ils elles él ella ellos ellas "
    "lei egli loro ele ela eles elas он она они er sie es ona oni".split())
_DASH_OTHER_PERSON = frozenset(
    "i we you je j nous vous tu yo nosotros nosotras tú vosotros vosotras "
    "usted ustedes io noi voi eu nós você vocês vós я мы ты вы "
    "ich wir du ihr ja my ty wy".split())
# Object/reflexive clitics that can precede a reporting verb (`lui dit-il`,
# `se disait-elle`, `me dijo`).
_DASH_CLITICS = frozenset(
    "me te se nos os lui leur le les en mi ti gli ci vi lhe lhes".split())
# Italian lui can also be the subject. Russian manner adverbs can precede
# an inverted tag (тихо сказал Алексей).
_DASH_SUBJECT_CLITICS = frozenset({"lui"})
_DASH_MANNER_ADVERBS = frozenset({"тихо", "громко"})
# Complementizers that begin a reported clause (`dice Pepe que…`, `dijo que
# sí`). Relative pronouns (`qui`, `who`, `which`, `dont`) are deliberately
# absent: `replicó un viejo ladino que montaba…` and `interrompit Charles qui
# mordait…` are tags whose subject carries a relative clause, and rejecting
# them routed a third of Vergara's evidenced tags to the model (#2390 review 3).
_DASH_TAG_COMPLEMENTIZERS = frozenset(
    "que that si como cuando porque puisque car aunque mientras pero sino "
    "because while although che quando perché что чтобы как если "
    "dass daß ob weil że czy żeby".split())
_DASH_TAG_OBJECTS = frozenset(
    "nothing something anything everything todo nada algo verdad mentira eso "
    "esto cosas cela ça ceci niente qualcosa verità verdade tudo "
    "это ничего правду etwas nichts prawdę nic".split())
# First-person reporting forms are the character speaking, never the narrator
# (`— No, dije, es tarde.`). They are absent from the table, and this guard
# also refuses them if one is tabled later (#2390 review 6).
_DASH_FIRST_PERSON = frozenset(
    "dije digo dijimos dijiste decíamos dis disais écriai écrivis répondis "
    "demandai murmurai criai pensé contesté respondí pregunté susurré murmuré "
    "grité exclamé añadí agregué continué seguí proseguí repuse repetí "
    "repliqué interrumpí insistí expliqué comenté suspiré musité inquirí "
    "balbuceé gruñí espeté supliqué protesté advertí ordené confesé aclaré "
    "concluí declaré manifesté observé objeté indiqué "
    "dissi risposi chiesi aggiunsi rispondo falei respondi perguntei "
    "говорю скажу отвечаю спрашиваю sage frage antworte "
    "powiedziałem powiedziałam zapytałem zapytałam mówię".split())
# The one table is a single string, with French forms from `dit` on.
# A French dash tag always carries an inverted subject
# (`disait-il`, `dit Emma`), so a subjectless French-only form with nothing
# after it is speech, never a tag (`— …, disait:`, #2390 gate 2 B1). Derived
# from the table itself so a new French form is covered without a second list
# (Rule 15). Four forms occur in both halves (`exclama`, `insiste`,
# `murmura`, `protesta`) and are common Spanish 3sg present tags, so every
# form before `dit` (`_DASH_NON_FRENCH_VERBS`)
# is subtracted; the set stays derived from the one table (#2390 gate 3 N-1,
# #2442).
_DASH_NON_FRENCH_VERBS = frozenset(
    _DASH_TAG_FORMS[:_DASH_TAG_FORMS.index("dit")])
_DASH_FRENCH_ONLY_VERBS = (
    frozenset(_DASH_TAG_FORMS[_DASH_TAG_FORMS.index("dit"):])
    - _DASH_NON_FRENCH_VERBS)
# Present-tense 3sg forms that are also the `tú`/`tu` imperative, in the
# table above. In Spanish and in French -er verbs the imperative has the same
# spelling as the 3sg present (`contesta`, `avoue`), so a comma-introduced
# subjectless form is far more likely the character continuing their command
# than a narrator tag (#2390 gate 1 G1). The set is deliberately narrow:
#   - `dit`, `répond`, `reprend`, `poursuit`, `interrompt` are -re/-ir
#     presents whose imperative differs (`dis`, `réponds`, ...), and they are
#     the common real tags on the measured books;
#   - `dice`/`dicen`/`repone` have a different or no `tú` imperative;
#   - a form that is also a French passé simple (`murmura`, `exclama`,
#     `protesta`, `declara`, `observa`) stays out of this set, because the
#     table is language-agnostic and `observa le clerc` is a real French tag
#     on Bovary. Those forms route through
#     `_DASH_PAST_COLLISION_IMPERATIVES` only when nothing follows the verb.
# First-person forms are absent on purpose: they are speech even when they
# are grammatically present (`digo`).
_DASH_PRESENT_IMPERATIVE = frozenset(
    # Spanish 3sg present = tú imperative
    "contesta contestan pregunta preguntan responde responden susurra "
    "grita añade agrega continúa prosigue repite replica interrumpe insiste "
    "explica comenta suspira musita inquiere balbucea gruñe espeta suplica "
    "advierte ordena confiesa aclara concluye manifiesta objeta indica "
    # French 3sg present = tu imperative (-er verbs)
    "murmure chuchote crie écrie exclame ajoute répète réplique rétorque "
    "insiste explique questionne interroge hurle souffle soupire balbutie "
    "bégaie bégaye grommelle grogne supplie proteste avoue déclare annonce "
    "remarque hasarde bredouille concède objecte objectent demande".split())
# French 3sg forms that are also a passé simple and so can be a real tag
# (`observa le clerc`). When nothing follows the verb they are the character
# continuing their command (`— Venga, observa.`, #2390 gate 2 G1-a); a word
# after them keeps the tag reading.
_DASH_PAST_COLLISION_IMPERATIVES = frozenset(
    "murmura exclama protesta declara observa".split())
# Prepositions that open an object phrase after an imperative, never a
# subject (`— Anda, pregunta a Ana.`, `— Allons, explique à Emma.`;
# #2390 gate 2 G1-b).
_DASH_IMPERATIVE_OBJECT_PREPOSITIONS = frozenset(
    "a à al au aux por para con de del to with for avec pour sur en".split())
# Breaks after which a lower-case imperative is still the character
# continuing their command (`— Allons! avoue.`, `— ¡Vamos! contesta.`;
# #2390 gate 2 G1-c).
_DASH_IMPERATIVE_INTRODUCERS = (",", "!", "?", "…", "...")
_DASH_MARK_RE = lazy_compile(_DASH_MARK_PATTERN)
_DASH_BREAK = lazy_compile(rf"\.{{3}}|{_DASH_MARK_PATTERN}|[,!?…]")
_DASH_TAG_INTRODUCERS = "!?…"
_DASH_CLOSE_QUOTES = frozenset(close for _open, close in PAIRED if _open not in ("»", "„")) | {"’"}
# A possible turn after narration, with a second dash introducing its tag.
# Its formatting establishes uncertainty, not speech or a speaker identity.
INTERIOR_DASH_TURN = lazy_compile(
    rf"[.!?。！？…][{HORIZONTAL_SPACE}]+{_DASH_MARK_PATTERN}[{HORIZONTAL_SPACE}]*"
    rf"(\S(?:(?!{_DASH_MARK_PATTERN})[^\r\n])*?[,!?！？…])[{HORIZONTAL_SPACE}]+"
    rf"{_DASH_MARK_PATTERN}[{HORIZONTAL_SPACE}]+\S")
# Script form: a speaker label, a colon, then the line.
LABEL_LINE = lazy_compile(r"^[ \t]*([A-Z][A-Z .'’-]{1,30}):[ \t]+(\S.*)$", re.M)


def _label_line_ranges(text):
    """-> body ranges of printed `NAME: …` label lines.

    Main reads a book carrying these labels as `label_lines` and voices them.
    In a book whose `--` form is its dialogue, head's `dash_lines` does not
    voice them, so they are routed and keep the model's speaker instead of
    becoming a confident NARRATOR (#2447 r8 BLOCKER 2). A pure read of
    `LABEL_LINE`, which `spoken_spans` uses for the same rows.
    """
    return [(match.start(2), match.end(2))
            for match in LABEL_LINE.finditer(text)]


# Speech marked in a way the book does not mainly use. A line found inside one
# lies outside the detected quotes without being narration: ‘single’ quotes in
# a “double”-quote book, a dash-opened line, «guillemets», or an opening mark
# the author never closed. `’` is also the apostrophe, so a ‘…’ pair closes
# only at a `’` that no letter follows ("‘I don’t know,’ she said").
# One self-describing `(pattern, opener, closer, kind)` table: no caller has to
# inspect regex source to know what a pattern is (#2395 review 1 nit 2).
# Double-guillemet directions (`«…»`, `»…«`) derive from `PAIRED` (one table,
# Rule 15); `_other_speech_spans` refuses a match whose delimiter already opens
# or closes a primary pair unless its body is a short note (#2399), and picks
# one direction for `‹…›`/`›…‹`.
_DOUBLE_GUILLEMET_PAIRS = tuple(
    (opener, closer) for opener, closer in PAIRED if opener in ("«", "»"))
_SINGLE_GUILLEMET_PAIRS = (("‹", "›"), ("›", "‹"))
_OTHER_PAIRED_SPECS = (
    (lazy_compile(r"‘((?:[^‘’\n]|’(?=\w))+)’(?!\w)"), "‘", "’", "single_curly"),
    *((lazy_compile(rf"{opener}([^{opener}{closer}]+){closer}"), opener, closer,
       "double_guillemet") for opener, closer in _DOUBLE_GUILLEMET_PAIRS),
    *((lazy_compile(rf"{opener}([^{opener}{closer}\n]+){closer}"), opener, closer,
       "single_guillemet") for opener, closer in _SINGLE_GUILLEMET_PAIRS),
    # Low-high single marks (‚…‘). The opener is never an apostrophe, so it
    # anchors the pair on its own; the closer is the next ‘ after it.
    (lazy_compile(r"‚([^‚‘\n]+)‘"), "‚", "‘", "low_high_single"),
    # German low-high is secondary speech in an otherwise non-German book; it
    # is included in PAIRED only when dense enough to be that book's convention.
    # get_other_speech_spans skips pairs already found by _paired_spans.
    (lazy_compile(r"„([^„“\n]+)“"), "„", "“", "german_low_high"),
    (lazy_compile(r"„([^„”\n]+)”"), "„", "”", "polish_low_high"),
)
OTHER_PAIRED = [pattern for pattern, _opener, _closer, _kind in _OTHER_PAIRED_SPECS]
# A mark here can ALSO close a different pair - `“` closes `„…“` - so a caller
# must skip an occurrence that closes a real pair. get_other_speech_spans does.
UNCLOSED_OPENERS = {"“": "”", "「": "」", "『": "』", "„": "“"}


_NESTED_MARK_RE = lazy_compile("[" + re.escape("".join(sorted(
    _PAIRED_MARKS | {c for _, op, cl, _ in _OTHER_PAIRED_SPECS for c in (op, cl)}))) + "]")


_NESTED_CLOSERS = frozenset(closer for pairs in (PAIRED, [spec[1:3] for spec in _OTHER_PAIRED_SPECS])
                            for _, closer in pairs)


# Local curly elisions (`give ‘em a hand`, `rock ‘n roll`, `rock ‘n’ roll`,
# #3322) shared with `pass_quality` (Rule 15).
LOCAL_ELISION_RE = lazy_compile(r"(?<=[A-Za-z] )‘(?:(?:em|n)(?= [a-z])|n(?=’))")
# Additional dash-line-only elision boundaries (`Get ‘em, said the boys’.`,
# `Get ‘em—said the boys’.`, `‘Tis true — said the boys’.`,
# `He said “Give ‘em, Joe”`), never used in `pass_quality` (#3322).
_SECONDARY_ELISION_RE = lazy_compile(
    r"(?:(?<=[A-Za-z] )‘(?:em|er|im|un|n)"
    r"|(?<![A-Za-z])‘(?:[Tt](?:is|was|were|will)|cause|cos|round|bout|till?|neath|\d\ds?))"
    r"(?![A-Za-z0-9’])"
)


def get_nested_quote_matcher(text, *, secondary=False):
    """Return a typed matcher for one bounded slice of source text.

    At an opener, return the closing index or -1 for a broken pair. An
    orphan closer also gives -1. Other characters give None. The evidence
    reader handles single quotes separately, including their apostrophes.
    """
    pairs = {key: set(value) for key, value in _CLOSERS_BY_OPENER.items()}
    directions = [get_guillemet_direction(text)]
    if secondary:
        for _, opener, closer, _ in _OTHER_PAIRED_SPECS:
            pairs.setdefault(opener, set()).add(closer)
        directions.append(_chevron_direction(text, "‹", "›"))
    marks = set(pairs).union(*pairs.values())
    for _, closer in directions:
        pairs.pop(closer, None)
    english = classify_german_high_marks(text)[1] if "„" in text else ()
    # The top opener determines the next step. If a walk fails, every
    # still-open level will fail again from the same mark (#3926). If it
    # succeeds, every level inside it closes at the same place again.
    lost = set()
    closed = {}

    def find_close(start):
        stack = []
        levels = []
        opened = []
        for pos in range(start, len(text)):
            mark = text[pos]
            opener = stack[-1] if stack else None
            closes = bool(stack and mark in pairs[opener] and pos not in english)
            if (mark not in marks
                    or (mark == "’" and (opener != "‘" or text[pos + 1:pos + 2].isalnum()))
                    or (secondary and mark == "‘" and opener != "‚"
                        and (LOCAL_ELISION_RE.match(text, pos) or _SECONDARY_ELISION_RE.match(text, pos)))
                    or ((mark in ('"', '＂', '“') or secondary and mark == "”")
                        and is_inch_mark(text, pos, mark, secondary and closes, opener=opener))):
                if not stack:
                    return None
                continue
            if stack:
                if (pos, opener) in lost:
                    break
                levels[-1].append((pos, opener))
                if closes:
                    stack.pop()
                    levels.pop()
                    closed[opened.pop()] = pos
                    if not stack:
                        return pos
                    continue
            if mark not in pairs:
                break
            if not stack and start in closed:
                return closed[start]
            stack.append(mark)
            levels.append([])
            opened.append(pos)
        lost.update(*levels)
        return -1

    return find_close


def _mask_inner_quotes(text, *, singles=True):
    """Also locate the first unmatched mark and the first real broken quote.

    A lone `‘` or `’` can be an apostrophe (`‘em`), so it does not break a
    paired quotation by itself. With `singles=False` no `‘` opens a quotation.
    """
    if not _NESTED_MARK_RE.search(text):
        return text, [], None, None
    find_close = get_nested_quote_matcher(text, secondary=True)
    spans = []
    chars = list(text)
    pos = 0
    unmatched = broken = None
    while pos < len(text):
        close = find_close(pos) if singles or text[pos] != "‘" else None
        if close is None or close < 0:
            if close is not None:
                if unmatched is None:
                    unmatched = pos
                if broken is None and text[pos] not in ("‘", "’"):
                    broken = pos
            pos += 1
            continue
        spans.append((pos, close + 1))
        chars[pos:close + 1] = "x" * (close + 1 - pos)
        pos = close + 1
    return "".join(chars), spans, unmatched, broken


def get_masked_inner_quotes(text):
    """Hide complete quoted passages, including their dashes and tags.

    Return the equal-length mask and half-open spans in this line or
    quotation body. None in place of the spans signals an unmatched mark.
    """
    masked, spans, unmatched, _broken = _mask_inner_quotes(text)
    return masked, spans if unmatched is None else None


def _count_convention_pairs(text):
    """Give each outer speech one vote in detection and the weak dash veto."""
    return sum(1 for _ in _get_convention_pairs(_paired_spans(text, release_mixed=False, by_shape=False)))


def validate_spoken_spans(spans, text):
    """Raise unless every detected span is a real, non-empty source range.

    Called on the spans as each convention found them, BEFORE `spoken_spans`
    sorts and merges. The merge repairs order and overlap by construction, so a
    check placed after it could never fail - it would only describe the merge.
    Overlap is legal here, because a book may mark one line with two
    conventions at once; only the range itself is refused. Pure read.
    """
    for start, end in spans:
        if type(start) is not int or type(end) is not int:
            raise ValueError("Speech span offsets must be integers")
        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"Invalid speech span {start}:{end} in {len(text)} characters")
    return True


@lru_cache(maxsize=1)
def _get_dotted_titles():
    # The shared vocabulary imports dialogue_spans, so it is read on first use.
    from lucy_reply_attribution import _REPLY_HONORIFICS
    from roxy_quote_vocabulary import _TAG_ABBREVIATIONS, DOTTED_TITLE_PREFIXES
    return (DOTTED_TITLE_PREFIXES | _TAG_ABBREVIATIONS
            | {title[:-1].lower() for title in _REPLY_HONORIFICS if title.endswith(".")})


def _is_initial(word):
    return len(word) == 1 and word.isupper()


def _is_dotted_title(word):
    return word[:1].isupper() and word.lower() in _get_dotted_titles()


# A comma or the reporting verb goes on with the tag, so the period in front of it belongs to a name.
_DASH_TAG_GOES_ON = lazy_compile(
    rf"[{HORIZONTAL_SPACE})\]}}]*,|[{HORIZONTAL_SPACE}]+{_DASH_BARE_VERB}")
_DASH_TAG_VERB = lazy_compile(rf"(?<!\w){_DASH_BARE_VERB}")
# `I` is almost never a surname. Behind a title or an initial it opens a sentence (`said the Prof. I will come.`). Other
# languages have an `I` too (Polish `powiedział Prof. I wyszedł.`), so the tag needs an English verb.
_DASH_NEW_SENTENCE = lazy_compile(rf"[{HORIZONTAL_SPACE}]+I(?:[’'][a-z]+)?[{HORIZONTAL_SPACE}]+[a-z]")


def _get_word_start(text, start, end):
    """-> the start of the word in front of `end`, past the spaces between them."""
    end = _rstrip_index(text, end, HORIZONTAL_SPACE)
    while end > start and text[end - 1].isalpha():
        end -= 1
    return end


def _get_english_tag_verb_end(text, start, limit):
    """Return the first English verb end among the four possible tag words, or past the line."""
    words = itertools.islice(_DASH_TAG_TOKEN.finditer(text, start, limit), _DASH_TAG_VERB_LIMIT)
    return next((word.end() for word in words if word.group() in _DASH_ENGLISH_FORMS), limit + 1)


def _is_name_period(text, start, begin, end, limit, *, after_quote=None, english_verb_end=None):
    """Tell whether the period in front of `end` belongs to the name word at `begin`, in the tag clause at `start`.

    An initial or a title has its own (`M. Homais`, `Mr. Power`). Behind any other capital word, only a comma or the
    reporting verb shows that the tag goes on (`said Jo Hale Jr.,`, `Jo Hale Jr. said`). A word behind a comma is only
    the end of a name (`Jo Hale, Jr. said`).
    """
    word = text[begin:end - 1].rstrip()
    if _is_initial(word) or _is_dotted_title(word):
        if not _DASH_NEW_SENTENCE.match(text, end, limit):
            return True
        if english_verb_end is None:
            english_verb_end = _get_english_tag_verb_end(text, start, begin)
        return english_verb_end > begin
    goes_on = _DASH_TAG_GOES_ON.match(text, end, limit)
    behind_comma = text.endswith(",", 0, _rstrip_index(text, begin, HORIZONTAL_SPACE))
    if not goes_on or not word[:1].isupper() or behind_comma:
        return False
    if goes_on[0].endswith(","):
        return True
    # A tag has one verb, so a second one opens a sentence (`said Jo. says who?`).
    if _DASH_TAG_VERB.search(text, start, begin):
        return False
    # The tag reader can find a compound in the first four words. Include both
    # the participle and the subject (`ha dicho Ana. pregunta a Luis.`).
    # French compounds still require the quote context of the tag itself.
    words = list(itertools.islice(_DASH_TAG_TOKEN.finditer(text, start, end - 1), 6))
    verb = _dash_tag_verb(words, after_quote=after_quote)
    return verb is None or verb[1] == verb[0] + 1


def _dash_tag_clause_end(text, start, limit, *, quote=False, after_quote=None):
    """-> (end, delimiter) for the tag clause beginning at `start`.

    The clause ends at the first comma, period, `!`, `?`, ellipsis, semicolon
    or dash after the verb and its subject (#2329 review finding 1). A period
    that belongs to a name (`M. Homais`, `Mr. Power`) is not a boundary.
    `quote` is for the reader of quotation tags, which handles titles itself.
    """
    after_quote = _get_clause_quote(text, start, limit, after_quote)
    index = start
    english_verb_end = None
    while index < limit:
        dash_len = get_dash_mark_length(text, index)
        if dash_len:
            return index + dash_len, text[index:index + dash_len]
        char = text[index]
        if char in ",!?;:…" or (quote and char in "。！？、，；：\r\n\u2028\u2029"):
            return index + 1, char
        if char == ".":
            if text.startswith("...", index):
                return index + 3, "..."
            begin = _get_word_start(text, start, index)
            # A long prefix must be tokenized just once, even with many `M. I am` candidates.
            if not quote and english_verb_end is None and _DASH_NEW_SENTENCE.match(text, index + 1, limit):
                english_verb_end = _get_english_tag_verb_end(text, start, limit)
            if (_is_initial(text[begin:index].rstrip()) if quote
                    else _is_name_period(text, start, begin, index + 1, limit, after_quote=after_quote,
                                         english_verb_end=english_verb_end)):
                index += 1
                continue
            return index + 1, "."
        index += 1
    return limit, ""


def _dash_tag_tokens(text, start, end):
    return list(_DASH_TAG_TOKEN.finditer(text, start, end))


def _dash_word_looks_like_subject(word):
    """Is one word a name or a third-person pronoun, not an object or adverb?

    This is the single word-level subject test used by every dash-tag helper,
    so the three callers cannot drift apart (Rule 15; #2390 gate 2 R-1).
    """
    return word.lower() in _DASH_THIRD_PERSON or word[:1].isupper()


def _dash_preverb_is_subject(words):
    """Are the words before a reporting verb a subject, not speech?

    A pronoun (`he`, `lui`, `se`) or a proper name/title is a subject; a
    conjunction, relative, adverb, determiner or first/second-person pronoun
    is speech (`that said`, `como dice`, `I said`, `el muy tonto dijo`).
    """
    if not words:
        return True
    lowered = [word.lower() for word in words]
    if any(word in _DASH_TAG_STOPWORDS or word in _DASH_OTHER_PERSON
           for word in lowered):
        return False
    return (_dash_preverb_is_real_subject(words)
            or words[-1].lower() in _DASH_CLITICS)


def _dash_preverb_is_real_subject(words):
    """Is the last word before the verb a name or third-person pronoun?

    A clitic (`lui`, `se`) is not a subject: `lui dit-il` and `se disait-il`
    are inverted tags, and their real subject follows the verb (#2390 gate 1
    G2).
    """
    return _dash_word_looks_like_subject(words[-1])


def _dash_preverb_is_subject_then_clitics(words):
    """Is a real subject followed only by object clitics before the verb?

    `il le dit`, `Dieu le dit`, `elle le demande`: the object is before the
    verb, so the post-verb window cannot see it. A subject followed by at
    least one clitic is a clause, not a tag (#2390 gate 2 G2-a). An inverted
    tag puts its subject after the verb, so this never matches `lui dit-il`.
    """
    for index, word in enumerate(words):
        if _dash_word_looks_like_subject(word):
            rest = words[index + 1:]
            return bool(rest) and all(
                other.lower() in _DASH_CLITICS for other in rest)
    return False


def _dash_present_tense_is_subjectless(words, verb_index, subject_index):
    """Is a present form with no subject a subjectless imperative?

    The `tú`/`tu` imperative of a tabled Spanish/French verb shares the 3sg
    present spelling (`contesta`, `avoue`). With no subject before the verb
    and no name or pronoun after it, the form is the character continuing
    their command, not a narrator tag, so the line must be routed
    (#2390 gate 1 G1). A determiner + noun after the verb (`contesta la
    carta`) is an object here, not a subject; a preposition opens an object
    too (`pregunta a Ana`, #2390 gate 2 G1-b). The five past-tense collisions
    (`observa`, `murmura`, ...) are subjectless only when nothing follows the
    verb (#2390 gate 2 G1-a).
    """
    form = words[verb_index].group().lower()
    if form in _DASH_PAST_COLLISION_IMPERATIVES:
        return not words[subject_index:]
    if form not in _DASH_PRESENT_IMPERATIVE:
        return False
    window = [word.group() for word in words[subject_index:subject_index + 3]]
    if window and (window[0].lower()
                   in _DASH_IMPERATIVE_OBJECT_PREPOSITIONS):
        return True
    return not any(_dash_word_looks_like_subject(word) for word in window)


def _dash_inverted_is_tag(tail):
    """Is the text after an inverted reporting verb a subject, not speech?

    Inverted tags (`dijo Ana`, `répondit-il`, `said he`) may be followed by a
    name, a pronoun or a determiner+noun SUBJECT. A complementizer inside the
    subject window (the first three words after the verb) starts a reported
    clause, so `dice Pepe que sea yo franco` and `dijo que sí` are speech. An
    object noun in that window (`ha dicho la verdad`, `il faisait cela`) is
    speech too: a tag names a subject, never an object (#2390 review 4
    findings 2 and 3). A relative clause after the subject (`replicó un viejo
    ladino que montaba…`) is not in that window and does not reject (#2390
    review 3).
    """
    lowered = [word.lower() for word in tail]
    if any(word in _DASH_TAG_COMPLEMENTIZERS for word in lowered[:3]):
        return False
    if any(word in _DASH_TAG_OBJECTS for word in lowered[:3]):
        return False
    if lowered and lowered[0] in _DASH_OTHER_PERSON:
        return False
    return True


def _dash_prefixed_clitic(text, words, verb_index):
    """Is `s'écria` / `m'écriai` one verb token split by its clitic?"""
    return (verb_index == 1 and words[0].group().lower() in "smtljdn"
            and text[words[0].end():words[1].start()].strip() in ("'", "’"))


def _dash_introducer_precedes_verb(text, words, verb_index):
    """Is the reporting verb the next word after `!`/`?`/`…`, modulo a clitic?

    A pronominal clitic may sit between the punctuation and the verb
    (`— Quelle folie! se disait-il.`), and `s'écria` carries its clitic inside
    the verb token (#2390 review 4).
    """
    if verb_index == 0 or _dash_prefixed_clitic(text, words, verb_index):
        return True
    return (verb_index == 1 and words[0].group().lower() in _DASH_CLITICS
            and text[words[0].start()].islower())


def _dash_tabled_tag_word(words, index):
    """Is `words[index]` a tabled reporting verb that can open a tag?

    The `dit-on` idiom is excluded here, once, so the candidate and evidence
    scans cannot disagree about what counts as a tag verb (#2390 review 3
    finding 6).
    """
    if not _DASH_VERB.fullmatch(words[index].group()):
        return False
    return not (words[index].group().lower() == "dit"
                and index + 1 < len(words)
                and words[index + 1].group().lower() == "on")


def _is_french_subject_first(before, auxiliary):
    """Do these words name who speaks in front of a French perfect (`Paul a dit`, `les enfants ont crié`)?

    An object pronoun alone (`« Le Monde » l’a dit.`) leaves the quotation as the subject.
    """
    if len(before) == 2 and before[0].lower() == "les":
        return auxiliary in ("ont", "avaient")
    return (before[-1].lower() not in _DASH_FRENCH_INDEFINITES
            and (before[-1].lower() in _DASH_FRENCH_PRONOUNS or before[-1][:1].isupper()))


def _is_french_subject_behind(behind, auxiliary, participle, *, stopped=True):
    """Do the words behind a French perfect name who speaks (`a dit Paul`, `ont crié les petits enfants`)?

    An unstopped quotation (`« Le Monde » a interrompu Paul.`) leaves the title as a possible subject.
    Another noun behind a transitive participle (`« Stop ! » ont expliqué les causes de la guerre.`)
    can be the object instead of the speaker.
    """
    if not stopped:
        return False
    if behind[0][0].isupper():
        return True
    if participle in _DASH_FRENCH_PERSON_OBJECT_PARTICIPLES:
        return False
    article, *nouns = [word.lower() for word in behind[:3]]
    if article == "les":
        return auxiliary in ("ont", "avaient") and bool(nouns) and (
            participle in _DASH_FRENCH_BARE_PLURAL_PARTICIPLES
            or not _DASH_FRENCH_PLURAL_SPEAKERS.isdisjoint(nouns))
    return (article in ("le", "la", "un", "une") and auxiliary in ("a", "avait")
            and bool(nouns) and nouns[0] in _DASH_FRENCH_SINGULAR_SPEAKERS)


def _dash_tag_verb(words, *, after_quote=None):
    """-> (verb_index, subject_index) for the tag verb in `words`, or None.

    A Spanish compound tag (`ha dicho Ana`) starts at its auxiliary and its
    participle is part of the verb phrase, so the subject starts after both
    (#2390 review 3 finding 5).
    """
    for index in range(min(len(words), _DASH_TAG_VERB_LIMIT)):
        if _dash_tabled_tag_word(words, index):
            return index, index + 1
        if (words[index].group().lower() in _DASH_COMPOUND_AUXILIARIES
                and index + 1 < len(words)
                and words[index + 1].group().lower()
                in _DASH_COMPOUND_PARTICIPLES
                # A compound tag names its subject (`ha dicho Ana`). Without
                # one, `ha dicho:` is reported speech inside a speech line,
                # not a tag (#2390 review 3, measured Vergara line).
                and index + 2 < len(words)):
            return index, index + 2
        # `« Va ! » a dit Paul.` reports the quotation. Without one, the same words
        # are ordinary speech (`— Mon père, lui, a dit non.`), and an object can stand
        # behind the verb (`« Nana » a déclaré la guerre.`), so a name, an article and a person who speaks,
        # hyphenated pronoun inversion (`avait-elle répondu`), or end-of-clause subject-first
        # form (`Paul a dit`, `les enfants ont crié`) is required.
        if after_quote:
            place, stopped = after_quote
            word = words[index].group().lower()
            if word in _DASH_FRENCH_COMPOUND_AUXILIARIES:
                if (index + 2 < len(words)
                        and words[index + 1].group().lower() in _DASH_FRENCH_COMPOUND_PARTICIPLES):
                    participle = words[index + 1].group().lower()
                    behind = [other.group() for other in words[index + 2:index + 5]]
                    # A bare quote can be the subject and even a proper name the object
                    # (`« Le Monde » a interrompu Paul.`).
                    if _is_french_subject_behind(behind, word, participle, stopped=stopped):
                        return index, index + 2
                if (index + 2 < len(words)
                        and words[index + 1].group().lower() in _DASH_FRENCH_PRONOUNS
                        and words[index + 2].group().lower() in _DASH_FRENCH_COMPOUND_PARTICIPLES):
                    return index, index + 2
                if (index + 3 < len(words)
                        and words[index + 1].group().lower() == "t"
                        and words[index + 2].group().lower() in _DASH_FRENCH_PRONOUNS
                        and words[index + 3].group().lower() in _DASH_FRENCH_COMPOUND_PARTICIPLES):
                    return index, index + 3
                # `Quand j’ai dit « Non », il a crié.` is one sentence of the speaker, so the quotation must come first.
                if (place == _FIRST_QUOTE and index >= 1 and index + 1 == len(words) - 1
                        and words[index + 1].group().lower() in _DASH_FRENCH_COMPOUND_PARTICIPLES
                        and _is_french_subject_first([other.group() for other in words[:index]], word)):
                    return index, index + 2
    return None


def _get_clause_quote(text, pos, limit, after_quote):
    """-> `after_quote`, or None where the clause is a question (`« Le Monde » a-t-il répondu ?`): no narrator asks it."""
    if after_quote:
        stop = re.compile(r"[.!?…«»“”„]").search(text, pos, limit)
        if stop and stop.group() == "?":
            return None
    return after_quote


def _dash_tag_candidate(
    text, pos, limit, introducer, *, after_quote_close=False, after_quote_stop=False, after_quote=None,
):
    """Could a reporting-verb tag start at `pos`?

    A comma is only a break candidate when a listed verb follows within the
    subject limit; ordinary commas inside speech are not breaks. A dash is
    always a candidate (#1216), because it can introduce a turn with no tag.
    `!`, `?` and an ellipsis are candidates before a lower-case verb
    (optionally behind one clitic), or before a lower-case third-person
    pronoun + verb on a plain dash line (`—That do? he asked, turning.`) or
    directly after a closing quote mark (`“Never again…” she replied.`).
    """
    clause_end, delimiter = _dash_tag_clause_end(text, pos, limit, after_quote=after_quote)
    words = _dash_tag_tokens(text, pos, clause_end)
    found = _dash_tag_verb(words, after_quote=_get_clause_quote(text, pos, limit, after_quote))
    if found is None:
        return False
    index = found[0]
    if introducer in _DASH_TAG_INTRODUCERS or introducer == "...":
        if not text[words[0].start()].islower():
            return False
        if _dash_introducer_precedes_verb(text, words, index):
            return True
        if index != 1:
            return False
        if after_quote_stop:
            return (after_quote_close and len(words) == 2
                    and _dash_preverb_is_subject([words[0].group()]))
        return delimiter not in ("!", "?") and _dash_preverb_is_real_subject([words[0].group()])
    return True


_DASH_NOUN_TAG = lazy_compile(
    rf"((?:[^\W\d_]+(?:[’'-][^\W\d_]+)*\.?[{HORIZONTAL_SPACE}]+){{1,6}}?)(?:{_DASH_ENGLISH_VERBS})(?![\w’'-])")


@lru_cache(maxsize=1)
def _get_noun_tag_vocabulary():
    # The shared vocabulary imports dialogue_spans, so it is read on first use.
    from roxy_quote_vocabulary import _AUTO_REPORT_DET, _CONTINUATION_TAG_PRONOUNS
    return re.compile(_AUTO_REPORT_DET), _CONTINUATION_TAG_PRONOUNS


def _get_noun_tag_verb_end(text, pos, limit, quotes):
    """-> the end of the reporting verb where an English clause at `pos` puts a noun before it, or None.

    `—About the boatman? Mr Power asked.` and `—Drink! the editor cried.` have such a tag, but `—Stop! Enough said.`
    has the same shape. The clause is a question for the reply, never proof of a tag. A capital determiner or a
    pronoun (`—Wait! He asked.`) opens a new sentence, and nobody narrates an echo question (`—What! Mary said?`).
    """
    match = _DASH_NOUN_TAG.match(text, pos, limit)
    if not match or _dash_tag_clause_end(text, match.end(1), limit)[1] in ("!", "?"):
        return None
    determiner, pronouns = _get_noun_tag_vocabulary()
    words = list(re.finditer(r"\S+", match[1]))
    for index, found in enumerate(words):
        word = found.group()
        if (word.endswith(".") and not _is_name_period(text, pos, pos + found.start(), pos + found.end(), limit)
                # The mask writes letters over a nested quotation (`—Why? “Emma” said it all.`).
                or quotes and pos + found.start() in quotes
                or word.lower() in pronouns):
            return None
        if determiner.fullmatch(word):
            if index + 1 == len(words):
                return None
        elif (word.lower() in _DASH_ENGLISH_STOPWORDS or word == "A") and (index == 0 or word != "and"):
            return None
    return match.end()


# `_get_dash_tag_verdict` answers. A French incise is speech like any other
# non-tag, but it names the one subjectless shape a line keeps routing even
# after a later tag splits it (#2442).
_DASH_TAG = "tag"
_DASH_NOT_TAG = "not_tag"
_DASH_FRENCH_INCISE = "french_incise"


def _dash_tag_evidence(text, pos, limit, introducer, *, after_quote=None):
    """-> True when a reporting-verb tag starts at `pos`."""
    return _get_dash_tag_verdict(text, pos, limit, introducer, after_quote=after_quote) == _DASH_TAG


_ZH_THIRD_PERSON_SUBJECTS = frozenset((
    "他", "她", "他们", "她们", "他們", "她們",
    "那人", "众人", "眾人",
))
_ZH_FORBIDDEN_SUBJECT_CHARS = frozenset("我你您咱它他她对對向给給")
_ZH_FORBIDDEN_SUBJECT_WORDS = frozenset((
    "大家", "大伙", "大众", "有人", "无人", "無人", "没人", "沒人", "人人",
    "别人", "別人", "人家", "各位", "诸位", "諸位",
    "明天", "今天", "昨天", "当时", "當時", "那时", "那時", "现在", "現在",
    "以后", "以後", "以前", "刚才", "剛才", "后来", "後來", "回头", "回頭",
    "最好", "可以", "应该", "應該", "必须", "必須", "需要", "能够", "能夠",
    "坐下", "站起", "过来", "過來", "回去", "回家", "往下", "差不多",
    "其实", "其實", "当然", "當然",
    "确实", "確實", "真的", "本来", "本來", "原来", "原來", "实在", "實在",
    "总算", "總算", "终于", "終於", "结果", "結果", "不过", "不過", "但是",
    "可是", "虽然", "雖然", "因为", "因為", "所以", "如果", "要是", "只要",
    "只有", "除非", "不管", "无论", "無論", "既然", "而且", "并且", "或者",
    "还是", "還是", "甚至", "尤其", "特别", "特別", "非常", "十分", "稍微",
    "有点", "一点", "一起", "一块", "一样", "一直", "一定", "一般", "一下",
    "一边", "一面", "一时", "一会", "一再", "一共", "一切", "所有", "全部",
    "任何", "多少", "怎么", "怎麼", "什么", "什麼", "哪里", "哪儿", "这里",
    "这儿", "那里", "那儿", "这么", "那么", "这样", "那样", "彼此", "互相",
    "自己", "亲自", "直接", "顺便", "随便", "隨便", "故意", "特意", "特地", "专门",
    "只好", "只能", "只得", "不必", "不用", "不能", "不要", "不得", "不敢",
    "不肯", "不想", "不会", "不是", "没有", "沒有", "从未", "从来", "从不",
    "永远", "始终", "仍然", "依然", "依旧", "刚刚", "正好", "刚好", "恰好",
    "幸好", "还好", "几乎", "差点", "大概", "大约", "也许", "或许", "可能",
    "肯定", "必然", "必定", "居然", "竟然", "果然", "难道", "究竟", "到底",
    "干脆", "索性", "简直", "根本", "完全", "绝对", "的确", "实话", "老实", "老實",
    "坦白", "简单", "簡單", "按理", "照理", "按说", "据说", "听说", "常言", "俗话",
    "古人", "何况", "况且", "否则", "不然", "于是", "因此", "因而", "从而",
    "进而", "反而", "宁可", "与其", "不如", "就算", "哪怕", "即使", "纵然",
    "尽管", "儘管", "说话", "讲话", "废话", "实情", "真相", "道理", "原因", "事情",
    "问题", "声音", "的话", "接着", "继续", "大声", "小声", "轻声", "低声",
    "高声",
    "曾经", "曾經", "比如", "慢慢", "好好", "详细", "詳細", "仔细", "仔細",
    "认真", "認真", "立刻", "快点", "快點", "慢点", "慢點", "正确", "正確",
    "标准", "標準", "重新", "照实", "照實", "严格", "嚴格", "具体", "具體",
    "准确", "準確", "坦率", "平心", "明白", "进来", "進來", "出去", "路上",
    "电话", "電話", "书上", "書上", "报纸", "報紙", "上级", "上級", "中文",
    "英语", "英語", "一问", "一問", "提问", "提問", "传说", "傳說", "学问",
    "學問", "顾问", "顧問", "报道", "報道", "人行", "下水", "武士", "空手",
    "跆拳", "公路", "黄泉", "黃泉", "公道", "街道", "天下公", "黑龙江",
    "黑龍江",
))
_ZH_FORBIDDEN_LEAD_CHARS = frozenset(
    "不没沒别別莫勿非无無未可能应應必须須要会會得敢肯想愿願请請让讓"
    "被把给給向对對跟和与與为為以从從在到去来來再又也都就才还還只很"
    "太最更越怎谁誰何啥哪这這那每各全凡自己某有当當如若虽雖但而且或"
    "既因所于於其此彼却卻竟总總已将將刚剛"
)
_ZH_FORBIDDEN_TAIL_CHARS = frozenset(
    "的地得着著了过過不也都就才还還只又再能会會要声聲话話"
)
# Longest reporting verbs first so manner+verb phrases split cleanly from the subject.
_ZH_REPORTING_TAG_RE = lazy_compile(
    r"^([\u4e00-\u9fffA-Za-z·]{1,5}?)"
    r"(?:(?:[对對向](?:他们|她们|他們|她們|他|她))|又)?"
    r"(低声答道|低聲答道|轻声答道|輕聲答道|淡淡地说|淡淡地說|冷冷地说|冷冷地說"
    r"|轻轻地说|輕輕地說|慢慢地说|慢慢地說|低声地说|低聲地說|轻声地说|輕聲地說"
    r"|大声地说|大聲地說|小声地说|小聲地說|笑着答道|笑著答道"
    r"|低声说|低聲說|轻声说|輕聲說|小声说|小聲說|大声说|大聲說"
    r"|低声道|低聲道|轻声道|輕聲道|小声道|小聲道|低声问|低聲問|轻声问|輕聲問"
    r"|笑着说|笑著說|笑着问|笑著問|笑着答|笑著答"
    r"|冷笑道|冷笑说|冷笑說|微笑道|苦笑道|大笑道|轻笑道|輕笑道"
    r"|回答道|回答说|回答說"
    r"|说道|說道|问道|問道|答道|回答|回道|笑道|喊道|叫道|叹道|嘆道|歎道"
    r"|嚷道|怒道|喝道|骂道|罵道|劝道|勸道|催道|应道|應道|接道|补道"
    r"|说|說|问|問|答|道)$"
)
_JA_FORBIDDEN_SUBJECT_PREFIXES = (
    "私", "僕", "俺", "自分", "我", "吾", "貴方", "貴様", "お前", "君",
    "皆", "誰", "何", "一人", "誰か", "誰も", "何か", "何も",
)
_JA_REPORTING_TAG_RE = lazy_compile(
    r"^と([おご]?[\u4e00-\u9fff\u30a0-\u30ff々ー・]{1,8}"
    r"(?:さん|くん|ちゃん|さま|様|君|氏|先生|殿|たち|達|ら)?)"
    r"[はがも]"
    r"(言いました|答えました|尋ねました|聞きました|叫びました|云いました"
    r"|言った|言う|言います|云った|云う|答えた|答える|尋ねた|尋ねる"
    r"|聞いた|訊いた|訊ねた|問うた|問う|叫んだ|囁いた|ささやいた"
    r"|呟いた|つぶやいた|笑った|怒鳴った|続けた|繰り返した|付け加えた|反論した)$"
)


def _is_cjk_reporting_tag(clause):
    """Is `clause` a Chinese or Japanese reporting tag with a pronoun or name subject?

    Requires an explicit third-person pronoun or name/role subject (#3869, #3202)
    so ordinary Chinese/Japanese speech clauses (`明天继续说。`, `有人小声说。`,
    `とりあえずは答えた。`, `と私たちは答えた。`, `と花子はそうは言った。`)
    return False.
    """
    end, _ = _dash_tag_clause_end(clause, 0, len(clause), quote=True)
    first = clause[:end].strip().rstrip("。！？，、；：.!?…")
    if not first or not any("\u3040" <= ch <= "\u9fff" for ch in first):
        return False
    ja_match = _JA_REPORTING_TAG_RE.match(first)
    if ja_match:
        subject = ja_match.group(1)
        return not any(subject.startswith(prefix) for prefix in _JA_FORBIDDEN_SUBJECT_PREFIXES)
    zh_match = _ZH_REPORTING_TAG_RE.match(first)
    if not zh_match:
        return False
    subject, verb = zh_match.group(1), zh_match.group(2)
    if subject in _ZH_THIRD_PERSON_SUBJECTS:
        return True
    if len(subject) < 2 or not any("\u4e00" <= ch <= "\u9fff" for ch in subject):
        return False
    if verb == "道" and subject[-1] in "知之":
        return False
    if verb == "道" and subject[-1] in "街隧频頻铁鐵报報":
        return False
    if verb in ("说", "說") and subject[-1] in "小下传傳":
        return False
    if verb in ("问", "問") and subject[-1] in "学學顾顧提":
        return False
    if (subject in _ZH_FORBIDDEN_SUBJECT_WORDS
            or subject[0] in _ZH_FORBIDDEN_LEAD_CHARS
            or subject[-1] in _ZH_FORBIDDEN_TAIL_CHARS
            or any(ch in _ZH_FORBIDDEN_SUBJECT_CHARS for ch in subject)
            or any(subject.startswith(word) or subject.endswith(word)
                   for word in _ZH_FORBIDDEN_SUBJECT_WORDS)):
        return False
    return True


def is_quote_reporting_tag(tail, *, allow_bare=False, inside_speech=False, quote_stopped=False):
    """Check a clause beside a quote with the dash reader's verb and subject rules.

    Set `inside_speech` for a clause from the words of a speech. Chinese and
    Japanese tags have no word spaces, so `慢慢说。` ("speak slowly") looks like
    a name and a verb there. Only the place after a closing mark proves a tag.
    """
    clause = tail.lstrip(HORIZONTAL_SPACE + ",;:–—、，；：")
    if allow_bare and _DASH_VERB.fullmatch(clause.rstrip(".!?…")):
        # Polish can omit the subject. A bare verb adds doubt about a
        # missing closer, but cannot prove a digit-ended German close.
        return True
    if not inside_speech and _is_cjk_reporting_tag(clause):
        return True
    after_quote = None if inside_speech else (_FIRST_QUOTE, quote_stopped)
    return _dash_tag_evidence(clause, 0, len(clause), ",", after_quote=after_quote)


_DASH_GERMAN_SPEAKERS = frozenset(
    "Vater Mutter Sohn Tochter Bruder Schwester Mann Frau Kind Junge Mädchen Lehrer Lehrerin Alte".split())
# Common nouns can name the speaker without an article in Polish and Russian.
_DASH_SPEAKER_NOUNS = frozenset("ojciec matka syn córka brat siostra отец мать сын дочь брат сестра старик".split())


def _is_inverted_tag_subject(tail):
    if not tail:
        return False
    first = tail[0].lower()
    if first in {"der", "die", "das", "ein", "eine"}:
        # Only "der" distinguishes a masculine subject from a direct
        # object. For ambiguous articles require a speaker noun.
        if len(tail) > 2 and tail[1].islower() and tail[1].endswith(("e", "er", "es")):
            return tail[2] in _DASH_GERMAN_SPEAKERS
        return (len(tail) > 1 and tail[1][:1].isupper()
                and (first == "der" or tail[1] in _DASH_GERMAN_SPEAKERS))
    if first in {"stary", "stara", "młody", "młoda"}:
        return len(tail) > 1 and tail[1] in _DASH_SPEAKER_NOUNS
    # Portuguese articles after the verb are distinct from a Spanish
    # conjunction before it. Require a speaker noun, not "disse o segredo".
    if first in {"o", "a"}:
        return len(tail) > 1 and tail[1] in {"pai", "mãe", "filho", "filha", "homem", "mulher"}
    return (first in _DASH_SUBJECT_CLITICS or first in _DASH_SPEAKER_NOUNS
            or _dash_word_looks_like_subject(tail[0]))


def _get_dash_tag_verdict(text, pos, limit, introducer, *, after_quote=None):
    """-> `_DASH_TAG`, `_DASH_FRENCH_INCISE` or `_DASH_NOT_TAG` at `pos`.

    `introducer` is the break character before the tag. The `!`/`?`/ellipsis
    shape is gated in `_dash_tag_candidate` alone (one decision, not two:
    #2390 review 6); this decides which side of the verb is the subject.
    """
    clause_end, _delimiter = _dash_tag_clause_end(text, pos, limit, after_quote=after_quote)
    words = _dash_tag_tokens(text, pos, clause_end)
    found = _dash_tag_verb(words, after_quote=_get_clause_quote(text, pos, limit, after_quote))
    if found is None:
        return _DASH_NOT_TAG
    verb_index, subject_index = found
    tail = [word.group() for word in words[subject_index:]]
    form = words[verb_index].group().lower()
    if form in _DASH_FIRST_PERSON:
        return _DASH_NOT_TAG
    prefixed = _dash_prefixed_clitic(text, words, verb_index)
    if verb_index == 0 or prefixed:
        # s'écria / m'écriai: the clitic belongs to the verb, not the subject.
        before = []
    else:
        before = [word.group() for word in words[:verb_index]]
    if form in _DASH_REQUIRES_SUBJECT:
        # A hyphenated Portuguese object belongs to the verb. Do not let
        # it stand in for the subject or hide a first-person pronoun.
        if (tail and tail[0].lower() in _DASH_CLITICS
                and text[words[verb_index].end():words[subject_index].start()] == "-"):
            tail = tail[1:]
        if len(before) == 1 and (before[0] in _DASH_MANNER_ADVERBS
                                 or (tail and before[0].lower() in _DASH_CLITICS)):
            before = []
        if not before:
            # "sagte ich" and "сказал я" invert the subject. Subject-first
            # "ich sagte" and "я сказал" remain speech.
            if tail in (["ich"], ["я"]):
                return _DASH_TAG
            if not _is_inverted_tag_subject(tail):
                return _DASH_NOT_TAG
        elif before[-1].lower() not in _DASH_SUBJECT_CLITICS and not _dash_word_looks_like_subject(before[-1]):
            return _DASH_NOT_TAG
    if not before:
        if (form == "contó" and introducer not in _DASH_SEPS
                and not _is_inverted_tag_subject(tail)):
            # Short comma replies (`— Sí, contó hasta diez.`) keep `contó`
            # ("counted") spoken unless a dash or subject frames a tag.
            return _DASH_NOT_TAG
        # A final object or particle ("called me", "said so") is not
        # an inverted speaker. A longer subject can start with "her".
        if (form in _DASH_ENGLISH_FORMS and len(tail) == 1
                and tail[0].lower() in {"me", "him", "her", "it", "us", "them", "so", "hello"}):
            return _DASH_NOT_TAG
        if (introducer in _DASH_IMPERATIVE_INTRODUCERS
                and _dash_present_tense_is_subjectless(
                    words, verb_index, subject_index)):
            return _DASH_NOT_TAG
        if not tail and form in _DASH_FRENCH_ONLY_VERBS:
            # A French incise always carries an inverted subject, so a
            # subjectless French-only verb is speech, not a tag
            # (#2390 gate 2 B1).
            return _DASH_FRENCH_INCISE
        return _DASH_TAG if _dash_inverted_is_tag(tail) else _DASH_NOT_TAG
    if (introducer == ","
            and all(word.lower() in _DASH_CLITICS for word in before)
            and _dash_present_tense_is_subjectless(
                words, verb_index, subject_index)):
        # A Spanish pro-drop imperative can carry an object clitic; the
        # clitic must not hide the subjectless form
        # (`— Sí, le pregunta la hora.`, #2390 gate 2 G1-d).
        return _DASH_NOT_TAG
    if _dash_preverb_is_subject_then_clitics(before):
        # `il le dit`: a real subject and an object pronoun before the verb
        # are a clause, not a tag (#2390 gate 2 G2-a).
        return _DASH_NOT_TAG
    if _dash_preverb_is_real_subject(before) and tail:
        # A real subject before the verb can leave only adverbs after it in
        # a tag, and this routes even those (`— Yes, he said quietly.`); any
        # word here is treated as an object, so the clause is speech and the
        # line is routed (#2390 gate 1 G2; comment corrected in #2390 gate 2
        # C-1). The inverted half (`dijo lo mismo` vs `dijo Ana`) stays
        # decided by the object list in `_dash_inverted_is_tag`.
        return _DASH_NOT_TAG
    if _dash_preverb_is_subject(before) and _dash_inverted_is_tag(tail):
        return _DASH_TAG
    if (after_quote and not tail and form in ("ont", "avaient")
            and subject_index == verb_index + 2
            and len(before) == 2 and before[0].lower() == "les"):
        # End-of-clause plural subject-first French compound past behind a quote (`les enfants ont crié.`).
        return _DASH_TAG
    return _DASH_NOT_TAG


def _split_dash_line_with_break(text, start, end, *, quote_stops=(), quotes=None, quote_gaps=None):
    """Like `split_dash_line`, also returning the first interior break.

    The fourth value lists the ranges whose speaker is not vouched for: the
    text after an unverified break. `mark_entries` publishes those as
    dialogue ambiguity, so the source map never overrides the model's own
    label for them (#2390 review 1).

    `quotes` maps the start of each nested quotation to its end. `quote_gaps` maps the marks
    and spaces right behind them, where a clause reports the quotation, to the quotation's place.
    """
    while start < end and text[start] in HORIZONTAL_SPACE:
        start += 1
    limit = end
    while limit > start and text[limit - 1] in HORIZONTAL_SPACE + "\r":
        limit -= 1
    if start >= limit:
        return [], False, None, []
    parts, speech_start, scan = [], start, start
    split_any, unverified, first_break = False, False, None
    unverified_ranges = []
    pending_unverified = False
    # A subjectless French-only incise, or a clause with a noun before its
    # English verb, keeps the line routed even after a later tag splits it
    # (#2442, #4558): the later tag vouches for its own clause only.
    pending_incise = False
    # Text after the last unverified break, closed at the next evidenced tag:
    # a later real tag is vouched for and must not be swallowed by the range
    # (#2390 review 3 finding 4).
    open_range_start = None

    def close_unverified(until):
        nonlocal open_range_start
        if open_range_start is not None:
            unverified_ranges.append((open_range_start, until))
            open_range_start = None

    while scan < limit:
        match = _DASH_BREAK.search(text, scan, limit)
        if match is None:
            break
        sep, after = match.group(0), match.end()
        while after < limit and text[after] in HORIZONTAL_SPACE:
            after += 1
        if after >= limit:
            break
        if (sep in ",!?…" or sep == "...") and get_dash_mark_length(text, after):
            # `? —preguntó` / `, —dijo` / `, --dijo`: the dash introduces the tag.
            scan = after
            continue
        close_end = match.end()
        after_quote_close = False
        after_quote_stop = False
        after_quote = quote_gaps.get(match.start()) if quote_gaps else None
        if sep in _DASH_TAG_INTRODUCERS or sep == "...":
            quote_end = after
            while quote_end < limit and text[quote_end] in _DASH_CLOSE_QUOTES:
                quote_end += 1
            if quote_end > after:
                after_quote_stop = True
                behind_quote = quote_end
                while behind_quote < limit and text[behind_quote] in HORIZONTAL_SPACE:
                    behind_quote += 1
                if behind_quote < limit and get_dash_mark_length(text, behind_quote):
                    scan = behind_quote
                    continue
                if (behind_quote > quote_end and behind_quote < limit
                        and text[behind_quote].islower()
                        and _dash_tag_clause_end(text, behind_quote, limit, after_quote=after_quote)[1] != ","):
                    close_end = quote_end
                    after = behind_quote
                    after_quote_close = True
            elif match.start() in quote_stops:
                after_quote_stop = True
                if _dash_tag_clause_end(text, after, limit, after_quote=after_quote)[1] != ",":
                    after_quote_close = True
        if not _dash_tag_candidate(
                text, after, limit, sep, after_quote_close=after_quote_close,
                after_quote_stop=after_quote_stop, after_quote=after_quote):
            # An ordinary comma is punctuation inside speech, and `!`/`?`/
            # ellipsis is speech punctuation unless a lower-case reporting
            # verb follows (#2329 finding 3). A dash with no tag is the
            # interior-dash ambiguity already tracked by #1216.
            noun_tag = (_get_noun_tag_verb_end(text, after, limit, quotes)
                        if not after_quote_stop and (sep in _DASH_TAG_INTRODUCERS or sep == "...") else None)
            if noun_tag and not split_any and not text[noun_tag:limit].strip(HORIZONTAL_SPACE + "."):
                # The clause ends the line. The source map vouches for the opening speech only. Auto and Lexical ask
                # for the whole line, because the clause can also be speech.
                return ([("SPOKEN", speech_start, close_end), ("NARRATOR", after, limit)], True,
                        first_break or (start, match.start()), [(speech_start, limit)])
            pending_incise = pending_incise or noun_tag is not None
            if sep in _DASH_SEPS or noun_tag:
                if first_break is None:
                    first_break = (start, match.start())
                if split_any:
                    unverified = True
                    if open_range_start is None:
                        open_range_start = match.start()
                else:
                    pending_unverified = True
            scan = match.end()
            continue
        if first_break is None:
            first_break = (start, match.start())
        speech_end = match.start() if sep in _DASH_SEPS else close_end
        while speech_end > speech_start and text[speech_end - 1] in HORIZONTAL_SPACE:
            speech_end -= 1
        verdict = (_DASH_NOT_TAG if speech_end <= speech_start
                   else _get_dash_tag_verdict(text, after, limit, sep, after_quote=after_quote))
        if verdict != _DASH_TAG:
            # Before the first split a break with no evidence is just speech
            # punctuation. After one split it is a later unverified break,
            # and the line must stay ambiguous (#2329 finding 6).
            if split_any:
                unverified = True
                if open_range_start is None:
                    open_range_start = match.start()
            else:
                pending_unverified = True
                if verdict == _DASH_FRENCH_INCISE:
                    pending_incise = True
            scan = match.end()
            continue
        close_unverified(match.start())
        if not split_any and pending_incise:
            unverified = True
        split_any = True
        pending_unverified = False
        parts.append(("SPOKEN", speech_start, speech_end))
        clause_end, delimiter = _dash_tag_clause_end(text, after, limit, after_quote=after_quote)
        if delimiter == "," and sep in _DASH_SEPS:
            # A comma inside a dash-opened tag can introduce more narration.
            # Only another dash on this line resumes speech.
            # A dash between two words or numbers (`Milano–Roma`) joins
            # them; it does not close the tag.
            closing = _DASH_MARK_RE.search(text, clause_end, limit)
            while (closing and closing.start() > 0 and closing.end() < len(text)
                   and text[closing.start() - 1].isalnum() and text[closing.end()].isalnum()):
                closing = _DASH_MARK_RE.search(text, closing.end(), limit)
            if closing and quotes:
                next_q = clause_end
                while next_q < closing.start() and text[next_q] in HORIZONTAL_SPACE:
                    next_q += 1
                if next_q in quotes:
                    # A quotation with its own clause (`said Jo, “and stay,” – — added Ann, “please.”`) is speech.
                    # Any other one belongs to this clause (`said Jo, “Emma” in hand, — and stay.`).
                    behind = quotes[next_q]
                    while behind < closing.start() and text[behind] in HORIZONTAL_SPACE + ",;:.":
                        behind += 1
                    if behind == closing.start() or _dash_tag_evidence(
                            text, behind, closing.start(), ",", after_quote=(_INNER_QUOTE, True)):
                        closing = None
            if closing:
                clause_end, delimiter = closing.end(), closing.group()
        if delimiter in _DASH_SEPS:
            # A closing dash ends the tag and the same character resumes
            # speech (`—Hola —dijo Ana—. Vamos.`).
            tag_end = clause_end - len(delimiter)
            while tag_end > after and text[tag_end - 1] in HORIZONTAL_SPACE:
                tag_end -= 1
            if tag_end > after:
                parts.append(("NARRATOR", after, tag_end))
            resume = clause_end
            while resume < limit and text[resume] in ".,;:" + HORIZONTAL_SPACE:
                resume += 1
            speech_start = scan = resume
            continue
        if delimiter == "," and sep not in _DASH_SEPS:
            # An incise: speech resumes after the comma
            # (`— Oui, répondit-il, je viens demain.`). The tag span keeps the
            # comma so the line's text stays accounted for.
            parts.append(("NARRATOR", after, clause_end))
            scan = clause_end
            while scan < limit and text[scan] in HORIZONTAL_SPACE:
                scan += 1
            speech_start = scan
            continue
        # A period, `!`, `?`, ellipsis, semicolon or colon ends the tag. The
        # rest is narration, unless a new dash resumes speech. Text after
        # such a tag may still be the same speaker, so the line is not
        # vouched for and is routed to the model (#2329 decision 1).
        resume = clause_end
        while resume < limit and text[resume] in HORIZONTAL_SPACE:
            resume += 1
        resume_dash = get_dash_mark_length(text, resume) if resume < limit else 0
        if resume_dash:
            parts.append(("NARRATOR", after, clause_end))
            resume += resume_dash
            while resume < limit and text[resume] in ".,;:" + HORIZONTAL_SPACE:
                resume += 1
            speech_start = scan = resume
            continue
        if resume < limit or delimiter == ",":
            unverified = True
        if resume < limit:
            unverified_ranges.append((resume, limit))
        parts.append(("NARRATOR", after, limit))
        speech_start = limit
        break
    if not split_any:
        return [("SPOKEN", start, end)], pending_unverified, first_break, []
    close_unverified(limit)
    if speech_start < limit:
        parts.append(("SPOKEN", speech_start, limit))
    return parts, unverified, first_break, unverified_ranges


_QUOTE_TURN_GAP = lazy_compile(rf"([,;:.!?…]*)[{HORIZONTAL_SPACE}]*({_DASH_MARK_PATTERN})?[{HORIZONTAL_SPACE}]*")
_DASH_FRENCH_PLURAL_NOMINAL = lazy_compile(
    rf"[{HORIZONTAL_SPACE}]*(?:les|des|ces|mes|tes|ses|nos|vos|leurs)[{HORIZONTAL_SPACE}]+", re.I)
_DASH_FRENCH_PLURAL_PERFECT = lazy_compile(rf"(?:ont|avaient)[{HORIZONTAL_SPACE}]+")
# A comma clause between two quotations (`“stay,” she added, “here.”`), without a mark inside it.
_QUOTE_INCISE = lazy_compile(
    rf"(?:[{HORIZONTAL_SPACE}]*(,))?[{HORIZONTAL_SPACE}]*([^\W\d_][^,;:.!?…—–]*),[{HORIZONTAL_SPACE}]*")
_DASH_WORK_TITLE_LEAD = lazy_compile(
    rf"\b(?:book|novel|poem|story|chapter|play|volume)[{HORIZONTAL_SPACE}]+"
    rf"(?:(?:was|is)[{HORIZONTAL_SPACE}]+)?(?:called|titled|entitled)"
    rf"(?:[{HORIZONTAL_SPACE}]*:)?[{HORIZONTAL_SPACE}]*$", re.I)


def _get_quote_first_reading(masked, close, stopped, parts, *, later_quotes=()):
    """-> the parts of a turn that begins with a quotation, or None if the reply must choose them.

    The quotation can be the whole speech (`— « Va ! » dit Paul, et il
    sortit.`) or its first words (`— «Лалку» читал Вася, — сказал он.`). Only
    a tag right after it, or a dash before that tag, settles which one.
    """
    gap = _QUOTE_TURN_GAP.match(masked, close)
    limit = len(masked.rstrip(HORIZONTAL_SPACE + "\r"))
    if gap.end() >= limit:
        return parts
    tagged = len(parts) > 1
    if (tagged and parts[0][2] > gap.end(1)
            and (not gap.group(2) or masked[gap.end(1):parts[0][2]].strip(HORIZONTAL_SPACE + "—–"))):
        # A clause right behind a later quotation reports that one alone (`“I know—” She paused. “Go!” she
        # said.`), so the words between them can be narration.
        last = max((end for _, end in later_quotes if end <= parts[0][2]), default=None)
        own_tag = last is not None and _QUOTE_TURN_GAP.fullmatch(masked, last, parts[1][1])
        return None if stopped or own_tag and not own_tag.group(2) else parts
    if not tagged:
        return None
    if gap.group(2):
        return parts
    if _DASH_MARK_RE.search(masked, gap.end(), limit):
        return None  # A later dash can resume the speech.
    if any(start >= gap.end() for start, _ in later_quotes):
        return None  # A later quote can resume the speech or name a title.
    return [("SPOKEN", parts[0][1], gap.end(1)), ("NARRATOR", gap.end(), limit)]


def get_inner_stop(text, start, end):
    """-> the last character of this quotation before its closing marks (`,` in `“Go,”`)."""
    return text[start:end].rstrip(HORIZONTAL_SPACE + "".join(_NESTED_CLOSERS))[-1:]


def is_stopped_reporting_quote(text, start, end):
    """Does punctuation separate the quote from a possible reporting clause?"""
    gap = _QUOTE_TURN_GAP.match(text, end)
    if gap.group(1) or gap.group(2):
        return True
    if get_inner_stop(text, start, end) not in tuple(".,!?…"):
        return False
    # A title can keep its own stop and still govern a plural verb.
    return not (_DASH_FRENCH_PLURAL_PERFECT.match(text, gap.end())
                and _DASH_FRENCH_PLURAL_NOMINAL.match(text, start + 1, end))


def _rstrip_index(text, end, chars):
    """-> `end` stepped back past any trailing characters in `chars` without slicing from 0."""
    while end > 0 and text[end - 1] in chars:
        end -= 1
    return end


def _has_quotation_with_its_own_tag(line, nested, parts):
    """Does a quotation that begins a new sentence of this line have a reporting clause of its own?

    `—her mother’s hat—and went. “Good-bye,” she said.` can be a wrapped line
    of narration. In `— Il a crié « Au feu ! » dit Paul.` the words before the
    quotation introduce it, so the clause reports the whole turn.
    """
    trim = HORIZONTAL_SPACE + ","
    tagged = {_rstrip_index(line, end, trim)
              for (role, _, end), (following, _, _) in zip(parts, parts[1:], strict=False)
              if role == "SPOKEN" and following == "NARRATOR"}
    for start, end in nested:
        before = _rstrip_index(line, start, HORIZONTAL_SPACE)
        if not before or line[before - 1] not in ".!?…—–":
            continue
        # The verb of the clause can be unknown (`“Who is it?” she asked, trembling.`).
        if end in tagged or (not tagged and get_inner_stop(line, start, end) in tuple(",!?…")
                             and line[end:].lstrip(HORIZONTAL_SPACE)[:1].islower()):
            return True
    return False


_REPEATED_DASH = lazy_compile(rf"(?<=[—–])[{HORIZONTAL_SPACE}]*[—–]")


def _get_masked_line_reading(line, masked, spans):
    """Read a dash line behind the mask of its nested quotations.

    A stop just inside the closing mark ends the speech before a tag
    (`« Va ! » dit Paul.`). Leave it visible in the closing mark's place.
    """
    # Each dash behind another one (even across spaces, `– —`) reads as spaces, preserving offsets.
    chars = list(_REPEATED_DASH.sub(lambda match: " " * len(match.group(0)), masked))
    quote_stops = set()
    for a, b in spans:
        body = line[a:b].rstrip(HORIZONTAL_SPACE + "".join(_NESTED_CLOSERS))
        if body[-1:] in tuple(",!?…") or body.endswith("..."):
            chars[b - 1] = "…" if body.endswith("...") else body[-1]
            quote_stops.add(b - 1)
    masked = "".join(chars)
    gaps = {}
    # Every quote starts with a non-space in the mask. Only the first
    # non-space on the line can therefore introduce the opening quotation.
    opening = len(masked) - len(masked.lstrip(HORIZONTAL_SPACE))
    for a, b in spans:
        place = _FIRST_QUOTE if a == opening else _INNER_QUOTE
        stopped = is_stopped_reporting_quote(line, a, b)
        at = b - 1
        while at == b - 1 or at < len(line) and line[at] in HORIZONTAL_SPACE + ",;:.!?…":
            gaps[at] = (place, stopped)
            at += 1
        gaps[at] = (place, stopped)
    options = {"quote_stops": quote_stops, "quotes": dict(spans), "quote_gaps": gaps}
    return masked, _split_dash_line_with_break(masked, 0, len(masked), **options), options


# Only a clause about writing or a title makes the quotation its subject
# (`“Keep out!” was painted there.`, `“Time’s up.” became the school motto.`).
# Bare `is`/`was`/`had`/`became` also reports speech (`“Never!” was the reply.`).
_DASH_QUOTED_SUBJECT_AUX = rf"(?:is|are|was|were|has|had|est|était|sont|étaient)[{HORIZONTAL_SPACE}]+"
_DASH_QUOTED_SUBJECT_AUXILIARY = lazy_compile(_DASH_QUOTED_SUBJECT_AUX)
_DASH_QUOTED_SUBJECT_PREDICATE = lazy_compile(
    rf"(?:is|are|was|were|has|had|became|est|était|sont|étaient)[{HORIZONTAL_SPACE}]+(?:"
    rf"(?:(?:been|now|still|also|once|[^\W\d_]+ly|bien|encore|toujours)[{HORIZONTAL_SPACE}]+){{0,2}}"
    r"(?:painted|written|printed|carved|engraved|inscribed|scrawled|scratched|stamped|chalked|lettered|embroidered"
    r"|(?:écrit|peint|inscrit|gravé|imprimé|affiché)e?s?)"
    rf"|(?:the|its|his|her|their|my|your|our|le|son|les)[{HORIZONTAL_SPACE}]+(?:[^\W\d_][^\s,;:.!?…]*[{HORIZONTAL_SPACE}]+){{0,2}}"
    r"(?:title|heading|headline|caption|inscription|motto|banner|titre))\b")
_DASH_QUOTED_REPLY_PREDICATE = lazy_compile(
    rf"(?:is|are|was|were|has|had|became|est|était|sont|étaient)[{HORIZONTAL_SPACE}]+(?:(?:been|été)[{HORIZONTAL_SPACE}]+)?(?:"
    r"said|heard|spoken|cried|shouted|yelled|whispered|muttered"
    rf"|all[{HORIZONTAL_SPACE}]+(?:he|she|they)[{HORIZONTAL_SPACE}]+said"
    rf"|(?:the|his|her|their|my|your|our|sa|son|la)[{HORIZONTAL_SPACE}]+"
    rf"(?:(?:last|only|first|spoken|written|seule|unique)[{HORIZONTAL_SPACE}]+)?(?:reply|answer|words?|réponse))\b")
# These clauses fit a sign and a voice (`“Keep out!” hung on the gate.`, `“Never!” hung on her lips.`,
# `“Never!” were the last words of the captain.`), so the reply decides.
_DASH_QUOTED_SUBJECT_OR_SPEECH = lazy_compile(
    rf"(?:{_DASH_QUOTED_SUBJECT_AUX}(?:"
    rf"(?:(?:been|now|still|also|once|[^\W\d_]+ly)[{HORIZONTAL_SPACE}]+){{0,2}}(?:hung|faded)"
    rf"|(?:the|its|his|her|their|my|your|our|le|son|les)[{HORIZONTAL_SPACE}]+(?:[^\W\d_][^\s,;:.!?…]*[{HORIZONTAL_SPACE}]+){{0,2}}"
    rf"(?:sign|words[{HORIZONTAL_SPACE}]+(?:on|of)|mots[{HORIZONTAL_SPACE}]+(?:du|de|sur)))"
    rf"|(?:hung|became|appeared|stood)[{HORIZONTAL_SPACE}]+(?:above|over|on|beside|across|by|at|the|a|an|its|his|her|their))\b")


_WRITTEN_CLAUSE_WORDS = frozenset({"who", "whom", "whose", "which", "without"})
# The written sources that English also uses without a determiner, so a person can collect, cut or write them
# (`the woman collecting post`). A plural form such as `news` needs no entry.
_WRITTEN_MASS_NOUNS = frozenset(
    "code court film judgment law order paper play post press radio stone tape text warning".split())


def _is_written_participle_modifier(word):
    """-> True when `word` is a lowercase or all-caps `-ing` participle modifier."""
    return (word.islower() or word.isupper()) and len(word) > 4 and word.casefold().endswith("ing")


@lru_cache(maxsize=1)
def _get_written_reading_matcher():
    # The shared vocabulary imports dialogue_spans. Use its noun head,
    # not the last word of a location ('read the guard by the sign').
    from roxy_quote_vocabulary import (
        _AUTO_DETERMINER, _AUTO_NP_WORD, _AUTO_PLACEMENT_PREP, _AUTO_REPORT_DET,
        _INANIMATE_WRITTEN_SOURCE_NOUNS, _MARKING, _OTHER_TITLE_PREFIXES,
    )

    # Keep the narrower 'in the' and 'from the' for 'in a whisper' and 'from a distance'.
    place = rf"(?:(?:in|from)\s+the|(?!(?:in|from)\b){_AUTO_PLACEMENT_PREP}\s+{_AUTO_DETERMINER})"
    location = rf"(?:\s+{place}(?:\s+{_AUTO_NP_WORD}){{1,3}})"
    # A predeterminer ('both') may precede a central determiner ('both her letters', 'both these signs').
    central_det = r"(?:the|my|your|his|her|its|our|their|these|those|[\w’'-]+[’']s)"
    det = rf"(?:both(?:\s+{central_det})?|{_AUTO_REPORT_DET})"
    # A second determiner starts another phrase ('read the boy holding his book'). These words can
    # also follow the first one ('the king’s letter', 'his every letter', 'the no entry sign',
    # 'the This Way Up label').
    title_det = r"[A-Z][a-z]*(?=\s+[A-Z])"
    repeated = rf"(?![\w’'-]+[’']s\b|(?i:every|many|several|no)\b|{title_det})(?i:{_AUTO_REPORT_DET}|its)(?![\w’'-])"
    modifier = rf"(?!(?i:{_AUTO_PLACEMENT_PREP})\b|{repeated}){_AUTO_NP_WORD}"
    subject = rf"{det}\s+((?:{modifier}\s+){{0,3}})({_AUTO_NP_WORD}){location}?"
    pattern = re.compile(rf"(?:reads?\s+{subject}|{subject}\s+reads?)(?=[,.!?;…]|$)")
    reader_nouns = HUMAN_ROLE_NOUNS | (_OTHER_TITLE_PREFIXES - {"the", "his", "her"})
    det_word = re.compile(rf"(?:{_AUTO_REPORT_DET}|its)", re.I)
    return pattern, _INANIMATE_WRITTEN_SOURCE_NOUNS, re.compile(rf"{_MARKING}s?", re.I), reader_nouns, det_word


def _is_written_reading(clause):
    """'Read the sign' can be a command. Only a lower-case reading verb
    with a written subject ('read the sign', 'the sign read') settles it.
    """
    if "read" not in clause:
        return False
    pattern, nouns, marking, reader_nouns, det_word = _get_written_reading_matcher()
    match = pattern.match(clause)
    if not match:
        return False
    mods = (match[1] or match[3] or "").split()
    head = match[2] or match[4]
    if not (get_canonical_noun_head(head, nouns) or marking.fullmatch(head)):
        return False
    # A reader can hold or write bare plural things and bare mass nouns (`the boy holding books`, `the guard sorting
    # paper`). Any other bare singular noun is the head of a compound (`the men working sign`, `the new WHO notice`).
    plural = re.search(r"[^s]s$", head.casefold()) is not None
    bare_object = plural or head.casefold() in _WRITTEN_MASS_NOUNS
    for index, word in enumerate(mods[1:], 1):
        behind = mods[index + 1:]
        if (word.islower() or word.isupper()) and word.casefold() in _WRITTEN_CLAUSE_WORDS:
            if word.casefold() == "without":
                if bare_object:
                    return False
            # The last word can be the verb of a relative clause (`the woman who signs`). `WHO` can be a name.
            elif word.islower() or plural and behind:
                return False
        elif _is_written_participle_modifier(word):
            # Words in capitals stand on the sign (`the VISITOR PARKING ONE sign`).
            if ((bare_object or behind and behind[0] in ("one", "another", "either", "neither"))
                    and get_canonical_noun_head(mods[index - 1], reader_nouns)):
                return False
            if behind and det_word.fullmatch(behind[0]):
                return False
    return True


def _is_clause_behind_speech(line, start, end, clause):
    """Recognize a clause after a later quotation that has no quoted subject."""
    if not clause[:1].isalpha() or _DASH_MARK_RE.search(clause) or _DASH_WORK_TITLE_LEAD.search(clause):
        return False
    inner = get_inner_stop(line, start, end)
    return (inner in tuple(".,!?…")
            or is_quote_reporting_tag(clause, quote_stopped=inner in tuple(".,!?…")))


def _get_dash_tag_reading(text, start, end):
    """Split a line outside nested quotes and return original source offsets.

    The last value lists the nested quotes. None says that the marks do not
    settle the line, so the reply chooses its boundaries.
    """
    # `start` is behind one dash. Read `——“Go!” Tom said.` like `—“Go!” Tom said.`
    opening = quote_at = start
    while quote_at < end and text[quote_at] in HORIZONTAL_SPACE + "—–":
        quote_at += 1
    if text[start:quote_at].strip(HORIZONTAL_SPACE) and _NESTED_MARK_RE.match(text, quote_at, end):
        start = quote_at
    line = text[start:end]
    masked, spans, _unmatched, broken = _mask_inner_quotes(line)
    if broken is not None:
        # A missing mark can put any later tag inside the speech. Keep the
        # known opening before the first possible tag or lost mark, and let
        # the reply choose only the tail.
        _, _, first, _ = _split_dash_line_with_break(masked, 0, broken)
        tail = start + (first[1] if first else broken)
        return [("SPOKEN", start, end)], True, (start, tail), [(tail, end)], None
    if not spans:
        # A lone ‘ can be an apostrophe (`‘em`).
        return (*_split_dash_line_with_break(text, opening, end), [])
    masked, (parts, ambiguous, first, tails), split_options = _get_masked_line_reading(line, masked, spans)
    if any(line[a] == "‘" and line[b - 2].isalnum() for a, b in spans):
        # `’` behind a letter can be a possessive, and `‘` an elision (`I like ‘Em — said the
        # boys’ father.`). Where that pair changes the split, keep the known opening and let the
        # reply choose only the tail, as behind a missing mark.
        outer, others, _, _ = _mask_inner_quotes(line, singles=False)
        _, (plain, _, _, _), _ = _get_masked_line_reading(line, outer, others)
        if plain != parts:
            tail = start + min(rows[0][2] for rows in (plain, parts))
            return [("SPOKEN", start, end)], True, (start, tail), [(tail, end)], None
    if not masked[:spans[0][0]].strip(HORIZONTAL_SPACE):
        a, b = spans[0]
        stopped = get_inner_stop(line, a, b) in tuple(".,!?…")
        settled = _get_quote_first_reading(masked, b, stopped, parts, later_quotes=spans[1:])
        if len(spans) == 1:
            gap = _QUOTE_TURN_GAP.match(line, b)
            tag = gap.end()
            if gap.group(2) in ("—", "–"):
                while tag < len(line) and line[tag] in HORIZONTAL_SPACE + "—–":
                    tag += 1
            padded_stop = (line[a] in "«»" and line[b - 2] in HORIZONTAL_SPACE
                           and get_inner_stop(line, a, b) in ("!", "?"))
            if (tag > gap.end() or settled is None and (not stopped or padded_stop)):
                limit = len(line.rstrip(HORIZONTAL_SPACE + "\r"))
                if (tag < limit and not _DASH_MARK_RE.search(line, tag, limit)
                        and is_quote_reporting_tag(
                            line[tag:limit], quote_stopped=is_stopped_reporting_quote(line, a, b))):
                    settled = [("SPOKEN", a, gap.end(1)), ("NARRATOR", tag, limit)]
            elif (settled and len(settled) > 2 and settled[0][2] <= gap.end()
                    and (dash := _DASH_MARK_RE.search(line, settled[1][1]))):
                # Behind a quoted speech, a second dash can go on with the narration
                # (`—«¡Ahora!»—gritó Mesía—; y volvió atrás.`) or with the speech, so the reply decides.
                settled = [settled[0], ("NARRATOR", settled[1][1], len(line.rstrip(HORIZONTAL_SPACE + "\r")))]
                ambiguous, tails = True, [(dash.start(), settled[1][2])]
                first = settled[0][1:]
        elif (settled is None and parts[0][0] == "SPOKEN"
                and not _QUOTE_TURN_GAP.match(masked, b).group(2)):
            # A period-stopped reporting tag before a second quotation
            # (`— « Va ! » dit Paul. « Et vite ! »`, `— “Halt!” Tom said. “Run!”`)
            # settles without a dash; comma incises stay deferred.
            next_start = spans[1][0]
            # The first split can stand behind the second quotation (`“Halt!” Tom said. “Run!” she said.`).
            has_first_tag = len(parts) == 2 and parts[1][1] < next_start
            tag_start = parts[1][1] if has_first_tag else b
            while tag_start < next_start and line[tag_start] in HORIZONTAL_SPACE:
                tag_start += 1
            before = line[tag_start:next_start].rstrip(HORIZONTAL_SPACE)
            if (before.endswith(".") and not _DASH_MARK_RE.search(before)
                    and not _DASH_WORK_TITLE_LEAD.search(line, tag_start, next_start)
                    and is_quote_reporting_tag(before, quote_stopped=is_stopped_reporting_quote(line, a, b))):
                if has_first_tag:
                    settled = parts
                else:
                    limit = len(line.rstrip(HORIZONTAL_SPACE + "\r"))
                    settled = [("SPOKEN", a, b), ("NARRATOR", tag_start, limit)]
                    # The loop below settles the later quotations, or the reply does.
                    ambiguous, tails = True, [(next_start, limit)]
        if settled is None:
            return [(role, start + a, start + b) for role, a, b in parts], True, None, [(start, end)], None
        parts = settled
        if len(spans) > 1 and len(parts) >= 2 and parts[-1][0] == "NARRATOR":
            title_start, title_end = spans[-1]
            tag_start, tag_end = parts[-1][1:]
            if (len(spans) == 2 and tag_start <= title_start < title_end <= tag_end
                    and _DASH_WORK_TITLE_LEAD.search(line, tag_start, title_start)
                    and not line[title_end:tag_end].strip(HORIZONTAL_SPACE + ".")):
                # An explicit name for a work in the narrator clause is part of that clause.
                ambiguous = False
                tails = []
            else:
                # Iteratively split later quotations right after punctuation inside
                # the trailing reporting clause (including 3+ alternating quotes),
                # while keeping words before a quote (`said Jo, reading “Emma.”`) narrated.
                split_parts = list(parts[:-1])
                pending_tail = parts[-1]
                prev_had_dash = bool(_QUOTE_TURN_GAP.match(masked, b).group(2))
                span_idx = 1
                split_ok = False
                narrated_to = 0  # Behind the last quoted subject. The narrator row before it is checked already.
                while span_idx < len(spans) and pending_tail is not None:
                    tag_start, tag_end = pending_tail[1], pending_tail[2]
                    qa, qb = spans[span_idx]
                    if qa < tag_start or qb > tag_end:
                        break
                    unread = max(tag_start, narrated_to)
                    before = line[unread:qa].rstrip(HORIZONTAL_SPACE)
                    dash_cont = prev_had_dash and bool(before) and before[-1] in ",.;:!?…"
                    stop_cont = (not prev_had_dash and before.endswith(".")
                                 and is_quote_reporting_tag(
                                     before, quote_stopped=is_stopped_reporting_quote(line, *spans[span_idx - 1])))
                    if (not (dash_cont or stop_cont) or _DASH_MARK_RE.search(before)
                            or _DASH_WORK_TITLE_LEAD.search(line, unread, qa)):
                        break
                    pending_tail = None
                    span_idx += 1
                    rest_end = spans[span_idx][0] if span_idx < len(spans) else tag_end
                    rest = line[qb:rest_end].strip(HORIZONTAL_SPACE)
                    if _DASH_QUOTED_SUBJECT_PREDICATE.match(rest) or _is_written_reading(rest):
                        # The quotation is the subject (`“Keep out!” was painted there.`).
                        # A later dash leaves the rest open without changing the inscription.
                        if dash := _DASH_MARK_RE.search(line, qb, rest_end):
                            parts = [*split_parts, ("NARRATOR", tag_start, tag_end)]
                            first = parts[0][1:]
                            ambiguous, tails = True, [(dash.start(), tag_end)]
                            break
                        if span_idx == len(spans):
                            split_parts.append(("NARRATOR", tag_start, tag_end))
                            split_ok = True
                        elif rest.endswith(tuple(".!?…")):
                            pending_tail = ("NARRATOR", tag_start, tag_end)
                            prev_had_dash = True
                            narrated_to = qb
                        continue
                    if ((_DASH_QUOTED_SUBJECT_OR_SPEECH.match(rest)
                         and not (rest.startswith("became") and _DASH_QUOTED_REPLY_PREDICATE.match(rest)))
                            or (_DASH_QUOTED_SUBJECT_AUXILIARY.match(rest)
                                and get_inner_stop(line, qa, qb) in tuple(".,!?…")
                                and not _DASH_QUOTED_REPLY_PREDICATE.match(rest))):
                        # A quotation can govern the clause in either role, so the reply decides.
                        parts = [*split_parts, ("NARRATOR", tag_start, tag_end)]
                        first = parts[0][1:]
                        ambiguous, tails = True, [(tag_start, tag_end)]
                        break
                    split_parts.append(("NARRATOR", tag_start, unread + len(before)))
                    incise = span_idx < len(spans) and _QUOTE_INCISE.fullmatch(line, qb, spans[span_idx][0])
                    if (incise and line[incise.start(2)].islower()
                            and (incise[1] or get_inner_stop(line, qa, qb) in tuple(",!?…"))):
                        # `“and stay,” she added, “with me.”`: a clause between two quotations needs no listed verb.
                        split_parts.append(("SPOKEN", qa, qb))
                        pending_tail = ("NARRATOR", incise.start(2), tag_end)
                        prev_had_dash = True
                        continue
                    if span_idx < len(spans) and rest[-1:] in tuple(".!?…") and _is_clause_behind_speech(line, qa, qb, rest):
                        split_parts.append(("SPOKEN", qa, qb))
                        pending_tail = ("NARRATOR", rest_end - len(line[qb:rest_end].lstrip(HORIZONTAL_SPACE)), tag_end)
                        prev_had_dash = True
                        continue
                    sub_parts, sub_ambiguous, _, _ = _split_dash_line_with_break(
                        masked, qa, tag_end, **split_options)
                    if len(sub_parts) == 1:
                        split_parts.append(("SPOKEN", qa, qb))
                        split_ok = span_idx == len(spans) and not rest
                        if span_idx == len(spans) and _is_clause_behind_speech(line, qa, qb, rest):
                            split_parts.append(("NARRATOR", tag_end - len(rest), tag_end))
                            split_ok = True
                    elif not line[qb:sub_parts[0][2]].strip(",;:.!?…"):
                        if span_idx == len(spans) and len(sub_parts) > 2:
                            # No quotation follows, so the words behind the tag stay with it
                            # (`“Now!” said he, looking at Jo.`). Only a later dash can resume the speech.
                            tag = sub_parts[1][1]
                            sub_parts = [sub_parts[0], ("NARRATOR", tag, tag_end)]
                            if dash := _DASH_MARK_RE.search(line, tag, tag_end):
                                parts = [*split_parts, *sub_parts]
                                first = parts[0][1:]
                                ambiguous, tails = True, [(dash.start(), tag_end)]
                                break
                        split_parts.extend(sub_parts)
                        if span_idx == len(spans):
                            split_ok = not sub_ambiguous
                        elif len(sub_parts) == 2:
                            pending_tail = split_parts.pop()
                            prev_had_dash = bool(_QUOTE_TURN_GAP.match(masked, qb).group(2))
                if split_ok:
                    parts = split_parts
                    ambiguous = False
                    tails = []
    elif _has_quotation_with_its_own_tag(line, spans, parts):
        return [(role, start + a, start + b) for role, a, b in parts], True, None, [(start, end)], None
    return ([(role, start + a, start + b) for role, a, b in parts], ambiguous,
            (start + first[0], start + first[1]) if first else None,
            [(start + a, start + b) for a, b in tails],
            [(start + a, start + b) for a, b in spans])


# A tag keeps the stops and the closing bracket behind its own stop (`dit-il....`, `he said.) I will come.`).
_DASH_TAG_ENDS = HORIZONTAL_SPACE + ".,;:!?…)]}"
_DASH_TAG_END_RUN = lazy_compile(rf"[{re.escape(_DASH_TAG_ENDS)}]*")


def get_dash_line_reading(text, start, end):
    """Like `_get_dash_tag_reading`, with speech behind a tag that ends in a stop (`—Yes, he said. I will come.`).

    The reply still decides who has those words, so the ambiguity and its ranges stay the same. Quote marks only mode
    has no reply to ask. A dash before the tag, or a quotation that opens the line, lets the narration go on instead
    (`—Hola —dijo Ana. Se levantó.`). `split_dash_line` keeps the shorter reading for the source map.
    A capital clause that ends the line stays speech here, because it can be a new sentence (`—Stop! Enough said.`).
    """
    reading = _get_dash_tag_reading(text, start, end)
    parts, _ambiguous, first, tails, nested = reading
    if not tails:
        return reading
    opened = nested and nested[0][0] == parts[0][1]
    masked, options = text[start:end], {}
    if nested:
        masked, _, options = _get_masked_line_reading(
            masked, _mask_inner_quotes(masked)[0], [(a - start, b - start) for a, b in nested])
    parts, rows = list(parts), parts
    while (not opened and len(rows) > 1 and tails and rows[-1][0] == "NARRATOR" and rows[-1][1] < tails[-1][0]
           and not text[rows[-2][2]:rows[-1][1]].strip(HORIZONTAL_SPACE)):
        resume, limit = tails[-1]
        tag_end = _rstrip_index(text, resume, HORIZONTAL_SPACE)
        if text[tag_end - 1] in _NESTED_CLOSERS:
            break  # The stop belongs to a title in the tag (`dit Luc en lisant « Va ! » sur le mur.`).
        resume = _DASH_TAG_END_RUN.match(text, resume, limit).end()
        if (get_dash_mark_length(text, resume)
                or not any(masked[index].isalnum() for index in range(resume - start, limit - start))):
            break  # No words are left to speak, or a dash can open either voice (`he said....--I will come.`).
        parts[-1] = ("NARRATOR", rows[-1][1], _rstrip_index(text, resume, HORIZONTAL_SPACE))
        rows, _, _, tails = _split_dash_line_with_break(masked, resume - start, limit - start, **options)
        rows = [(role, start + a, start + b) for role, a, b in rows]
        tails = [(start + a, start + b) for a, b in tails]
        parts += rows
    if first and len(rows) == 2 and tails == [(rows[0][1], rows[1][2])] and text[rows[1][1]].isupper():
        parts[-2:] = [("SPOKEN", *tails[0])]
    return parts, *reading[1:]


def split_dash_line(text, start, end):
    """Split one dash-opened line body into (parts, ambiguous).

    `text[start:end]` is the content after the opening dash of a single line.
    Returns `(parts, ambiguous)` where `parts` is a list of
    `(type, span_start, span_end)` offsets ("SPOKEN" or "NARRATOR") and
    `ambiguous` is True iff any interior break on the line lacked
    reporting-verb tag evidence. Single shared rule for `dialogue_spans` and
    `pass_quality` (#2329).
    """
    parts, ambiguous, _break, _ranges, _quotes = _get_dash_tag_reading(text, start, end)
    return parts, ambiguous


def get_dash_comma_tails(text, parts, quotes):
    """Yield (tag start, tail start, tail end) for undashed tags with words behind them.

    Step 1 allows speech or narration after the tag (`Yes, he said, smiling.`,
    `Yes! said Jo, smiling.`), up to the next reporting tag, or up to the end
    of the line behind a tag that ends in a stop (`Yes, he said. He left.`).
    A dialogue dash on either side of the tag settles
    the boundary instead. `quotes` holds the line's nested quotations.
    """
    openers = {opener for opener, _ in quotes or ()}
    # A quotation that opens the line settles a tag that ends in a stop (`“Halt!” Tom said. “Run!”`).
    stops = "," if parts and parts[0][1] in openers else ",.;:" + _DASH_TAG_INTRODUCERS
    closing = HORIZONTAL_SPACE + "".join(_NESTED_CLOSERS)
    for (prev_role, _, speech_end), (role, start, end), (next_role, tail, stop) in zip(
            parts, parts[1:], parts[2:], strict=False):
        # The stop can be inside a closing mark (`I heard “Go!” said Jo, smiling.`). There, a tail
        # in quotation marks is speech (`I heard “Go!” said Jo, “and left.”`).
        stop_end = speech_end if tail in openers else _rstrip_index(text, speech_end, closing)
        # The tag's own stop is the first one (`he said...,` ends a sentence, `he said (at last),` does not).
        word_end = _rstrip_index(text, end, _DASH_TAG_ENDS)
        own_stop = text[word_end:end].lstrip(HORIZONTAL_SPACE + ")]}")[:1]
        # A period can belong to the last name (`said Mr. J.,`). Read that word only, because a quotation
        # in front of it can hold its own stops (`dit Luc en lisant « Va, va » à M. J.,`).
        if (own_stop == "." and text[end - 1] == ","
                and _dash_tag_clause_end(text, _get_word_start(text, start, word_end), end) == (end, ",")):
            own_stop = ","
        if (prev_role == "SPOKEN" and role == "NARRATOR" and next_role == "SPOKEN"
                and (text[stop_end - 1] in "," + _DASH_TAG_INTRODUCERS or text.endswith("...", 0, stop_end))
                and own_stop and own_stop in stops
                and not text[speech_end:start].strip(HORIZONTAL_SPACE)
                and not text[end:tail].strip(HORIZONTAL_SPACE) and not get_dash_mark_length(text, tail)):
            if own_stop != ",":
                yield start, tail, parts[-1][2]
                return
            yield start, tail, stop


def dash_line_unverified_prefixes(text, convention=None, weak_dash=None):
    """-> opening speech before the first interior break for ambiguous lines.

    The quote gate cannot vouch for the rest of an unverified dash line, but
    the opening speech is unambiguous: it must be SPOKEN (#2329 finding 5).
    `convention` / `weak_dash` are the book's answers, exactly as for
    `iter_dash_lines`: a whole-book caller passes them so a weak `--` line is
    scanned under the same per-line predicate as labelling (Rule 15).
    """
    return dash_line_opening_prefixes(text, convention, weak_dash, ambiguous_only=True)


def dash_line_opening_prefixes(text, convention=None, weak_dash=None, *, ambiguous_only=False):
    """Return the speech before each line's first interior break."""
    prefixes = []
    for match in iter_dash_lines(text, convention, weak_dash):
        _parts, ambiguous, first_break, _ranges, _quotes = get_dash_line_reading(
            text, match.start(1), match.end(1))
        if ambiguous_only and not ambiguous:
            continue
        if first_break is not None and first_break[0] < first_break[1]:
            prefixes.append(text[first_break[0]:first_break[1]].strip())
    return prefixes


def dash_line_unverified_tails(text, convention=None, weak_dash=None):
    """-> ranges after an unverified break on ambiguous dash lines.

    A period-like tag ends the tag clause, but the text after it may be the
    same character still speaking (`— Partez! dit Emma. C'est se moquer…`).
    The segmenter cannot vouch for it, so the map must not either: these
    ranges become `dialogue_ambiguity`, exactly like
    `get_interior_dash_ambiguities`, and `apply_source_narration` leaves the
    model's label alone (#2390 review 1).

    `convention` / `weak_dash` are the book's answers, exactly as for
    `iter_dash_lines`. `mark_entries` passes them, so a weak `--` line in a
    book that runs `--` dialogue is scanned at all and its ambiguous tail is
    routed instead of becoming a confident NARRATOR claim (Rule 15, #2447
    r7 BLOCKER 1).
    """
    ranges = []
    for match in iter_dash_lines(text, convention, weak_dash):
        _parts, ambiguous, _break, tails, _quotes = get_dash_line_reading(
            text, match.start(1), match.end(1))
        if ambiguous:
            ranges.extend(tails)
    return ranges


def dash_line_unverified_ranges(text, convention=None, weak_dash=None):
    """-> ranges on ambiguous dash lines whose speaker is not vouched for.

    The quote gate checks one line at a time (#2390 review 3 finding 3): every
    ambiguous line contributes the text from its first unverified break to the
    line end, including a whole-line break where no tag split the line at all.
    Confident lines elsewhere in the chunk keep full region validation.

    `convention` / `weak_dash` are the book's answers, exactly as for
    `iter_dash_lines` (Rule 15). A chunk-level caller leaves them unset and
    gets main's strong-dash-only scan.
    """
    ranges = []
    for match in iter_dash_lines(text, convention, weak_dash):
        parts, ambiguous, first_break, tails, _quotes = get_dash_line_reading(
            text, match.start(1), match.end(1))
        if not ambiguous:
            continue
        if tails:
            ranges.extend(tails)
        elif first_break is not None:
            limit = len(text[:match.end(1)].rstrip(HORIZONTAL_SPACE + "\r"))
            if (len(parts) > 1 and parts[-1][0] == "NARRATOR" and parts[-1][2] == limit
                    and text[limit - 1] == "," and first_break[1] >= parts[0][2]):
                continue
            ranges.append((first_break[1], match.end(1)))
    return ranges
