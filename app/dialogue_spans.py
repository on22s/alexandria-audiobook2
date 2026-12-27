"""Where is the spoken text, according to the book itself?

WHY THIS EXISTS. Generation is told to drop the outermost dialogue quotes -
`text` is what the TTS voice says, and a voice should not say punctuation. The
instruction is followed unevenly (22%, 16% and 1% retention across three
books), and either way the FACT that a line was speech is destroyed rather than
recorded. Everything downstream then has to re-infer it from prose the model
already rewrote: today's attribution scorer guesses from quote coverage, and it
guessed wrong three times before it was trusted.

So the map is built from the SOURCE, before any model touches it, and travels
with the entries as data. Two consequences worth having:

  - it does not depend on the model complying with anything;
  - the attribution question becomes "who said this known line", which is the
    formulation that reaches 90.6% on PDNC with an 8B model, rather than
    "segment this prose and also tell me who spoke".

QUOTE MARKS ARE ONE CONVENTION, NOT THE CONVENTION. Authors also mark speech
with an em dash at the start of a line, or with a script-style `NAME:` prefix.
The convention is detected per book rather than assumed, because assuming one
is how a book with 6,925 quote marks in its source was recorded here as "a book
that does not mark dialogue".
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from itertools import accumulate, pairwise
import logging
import math
import re
import unicodedata

from lazy_regex import lazy_compile
from speaker_identity import get_speaker_identity_key, is_speaker_merge_allowed
from source_normalization import PARAGRAPH_BREAK as BLANK_LINE, iter_source_paragraph_ranges
from silent_word_characters import (SILENT_WORD_CHARACTERS,
                                    map_word_boundaries_to_spaces,
                                    remove_silent_word_characters)

PAIRED = [
    ('"', '"'),
    ("“", "”"),      # curly “ ” (English, Dutch, Turkish, ...)
    ("„", "“"),      # low-high „ “ (German, Czech, Slovak)
    ("„", "”"),      # low-high „ ” (Polish, Hungarian, Croatian, Baltics)
    ("「", "」"),      # 「 」
    ("『", "』"),      # 『 』
    ("＂", "＂"),      # full-width straight
    ("«", "»"),      # guillemets (French, Russian, Italian, ...)
    ("»", "«"),      # reversed guillemets (Danish)
]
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
# The whole-book convention, and with it the chunk cuts, counts dash lines with these spaces only.
_BOOK_DASH_SPACE = " \t\xa0\u202f"
DASH_LINE = lazy_compile(
    rf"^[{_BOOK_DASH_SPACE}]*{_DASH_MARK_PATTERN}[{_BOOK_DASH_SPACE}]*(\S.*)$", re.M)
# A chunk also knows the typographic spaces beside a dash: Russian Wikisource prints
# `—\u2007Не думаю,\u202f—\u2009ответил он.` The CJK indent U+3000 is not one of them.
HORIZONTAL_SPACE = (_BOOK_DASH_SPACE + "\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
                    "\u2007\u2008\u2009\u200a\u205f")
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
_DASH_SENTENCE_END = ".!?…。！？"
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
_DASH_ENGLISH_VERBS = (
    # English (past and 3sg present; bare infinitives omitted so spoken
    # imperatives like "don't ask" do not trigger a split)
    "said|says|replied|replies|answered|answers|asked|asks|"
    "whispered|whispers|murmured|murmurs|muttered|mutters|mumbled|mumbles|"
    "shouted|shouts|yelled|yells|cried|cries|exclaimed|exclaims|"
    "added|adds|continued|continues|repeated|repeats|responded|responds|"
    "retorted|retorts|interrupted|interrupts|insisted|insists|"
    "explained|explains|inquired|inquires|demanded|demands|"
    "stammered|stammers|snapped|snaps|growled|growls|hissed|hisses|"
    "screamed|screams|gasped|gasps|sighed|sighs|called|calls"
)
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
_DASH_ENGLISH_FORMS = frozenset(_DASH_ENGLISH_VERBS.split("|"))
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
_DASH_TAG_TOKEN = lazy_compile(r"[^\W\d_]+")
_WEAK_DASH_VERB = lazy_compile(
    rf"(?:{_DASH_ANCHOR_VERBS})(?:les|le|me|te|se|lo|la)?(?!\w)",
    re.IGNORECASE)
_DASH_VERB = lazy_compile(
    rf"(?:{_DASH_STRONG_VERBS})(?!\w)|{_WEAK_DASH_VERB.pattern}",
    re.IGNORECASE)
# Words before a reporting verb may name a subject but never an object,
# conjunction, relative, adverb or determiner (#2329 review finding 2).
_DASH_TAG_STOPWORDS = frozenset(
    "an the this that these those my your his her its our their some any no "
    "every each and or but so yet for nor because which who whom whose what "
    "when where while if then here there now again still just only too also "
    "never always not very quite well suddenly finally immediately quietly "
    "softly loudly quickly slowly already almost really perhaps maybe however "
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

# Marks stripped before an entry's text is matched against the source: the
# delimiters this module pairs, so a line whose quotes the model dropped still
# locates. ‘ and ’ are absent on purpose - ’ is the apostrophe, and removing it
# breaks every contraction.
QUOTE_MARKS = '"“”„「」『』＂'
_QUOTE_MARKS_RE = lazy_compile(f"[{QUOTE_MARKS}]")
# Where a quote can START, for the one place that must recognise a mark without
# pairing it (a printed speaker name sits immediately before one). Derived from
# PAIRED so a newly paired convention cannot be forgotten here.
QUOTE_OPENERS = "".join(dict.fromkeys(opener for opener, _closer in PAIRED))

# A blank line however the source spells it: LF, CRLF or CR, with spaces or tabs
# on the empty line. `"\n\n"` alone was blind to every file whose blank lines
# carry a trailing space, which left the cross-paragraph refusal below silently
# optional on exactly those books.
#
# CRLF is ONE line break, not CR + LF: `\r(?!\n)` blocks the backtrack that
# read a single CRLF hard wrap as a blank line (#2507). A pattern string, the
# same reading as `pass_quality._LINE_BREAK`, so that module can share it.
LINE_BREAK = r"(?:\r\n|\r(?!\n)|\n)"
_LINE_BREAK_RE = lazy_compile(LINE_BREAK)
# One non-whitespace character. An unclosed opener whose paragraph body holds
# none of these is not speech: there are no words to speak.
_NON_WHITESPACE = lazy_compile(r"\S")
# French typography spaces a quote from its marks with these (`«\xa0Bonjour\xa0»`).
_NO_BREAK_SPACES = "\xa0\u202f"


def _paragraph_breaks(text):
    """-> [(blank-line offset, offset of the first non-space character after)].

    A paired quote legitimately runs across a paragraph break when the next
    paragraph re-opens it with the same mark - that is how a multi-paragraph
    speech prints. Anything else after the break is narration. Indexed once for
    the whole text and tested by bisect, because scanning every break inside
    every rejected candidate is what makes a chain of unclosed openers
    quadratic. Offsets only: a one-character slice per break copied the entire
    break list on a pathological text, which is a measured property here.
    """
    breaks, after = [], 0
    while found := BLANK_LINE.search(text, after):
        after = found.end()
        while after < len(text) and text[after].isspace():
            after += 1
        breaks.append((found.start(), after))
    return breaks


def _next_blank_line(text, start):
    """-> offset of the first blank line at or after `start`, or -1."""
    found = BLANK_LINE.search(text, start)
    return -1 if found is None else found.start()


def _is_unbroken(breaks, position, end):
    """Does no narration break sit strictly inside this candidate pair?"""
    index = bisect_right(breaks, position)
    return index == len(breaks) or breaks[index] >= end - 1


def _has_break_between(breaks, start, end):
    """Does an offset in sorted `breaks` fall after `start` and before `end`?"""
    index = bisect_right(breaks, start)
    return index < len(breaks) and breaks[index] < end


def _get_breaks_before(text, position, spaces=" \t\r\n"):
    """-> (offset where the whitespace before `position` starts, its line breaks)."""
    start = position
    while start > 0 and text[start - 1] in spaces:
        start -= 1
    return start, _LINE_BREAK_RE.findall(text, start, position)


def _get_offsets(find):
    """-> every offset `find(search_from)` returns, scanning forward from 0."""
    found, at = [], find(0)
    while at != -1:
        found.append(at)
        at = find(at + 1)
    return found


def _is_reopening(text, position, marks):
    """Does the opener at `position` re-open the quote the text before left open?

    A multi-paragraph speech re-opens its quote after a blank line. Quoted
    verse re-opens it at each line, and there the last quote mark before it
    is the same opener, past any nested quote of another mark that closes
    (`«Il m'a dit “va-t'en”\\n«Alors`). After any other mark on the line above
    (`«Hello” she said.\\n«Bye»`) the opener starts a new quote (#2507).
    `marks` holds the sorted offsets of every paired quote mark.
    """
    breaks = _get_breaks_before(text, position)[1]
    if len(breaks) != 1:
        return len(breaks) > 1
    index = bisect_left(marks, position)
    while (index > 1 and text[marks[index - 2]] != text[position]
           and text[marks[index - 1]] in _closer_marks(text[marks[index - 2]])):
        index -= 2
    return index > 0 and text[marks[index - 1]] == text[position]


def _has_only_reopenings(text, position, end):
    """Can the first speech reach its closer without nesting (#2721)?

    An earlier mark might pair with this opener. Otherwise, if the only
    marks inside are this same opener immediately after a line break,
    each reopens the speech. Count in place without building a mark list.
    """
    if _PAIRED_MARK_RE.search(text, 0, position):
        return False
    mark = text[position]
    start = position + 1
    line_starts = text.count("\n" + mark, start, end) + text.count("\r" + mark, start, end)
    return (text.count(mark, start, end) == line_starts
            and not any(text.count(other, start, end) for other in _PAIRED_MARKS if other != mark))


def _get_unclosed_openers(text, openers, closers, breaks, marks):
    """-> the openers left open when the marks are matched like brackets.

    A closer closes the latest open opener, and a narration break (`breaks`)
    ends every quote open before it. An opener that re-opens an open quote
    (`_is_reopening`) is not pushed. An opener followed by a space counts as a
    closer: no quote begins with a space, and OCR misreads closers that way.
    French guillemets also allow plain spaces inside the quote (`«\\xa0Hello`).
    An opener left open is one main can only pair with a nested quote's
    closer (`«Hello\\nThen she said «Bye»`, #2507).
    """
    unclosed, stack = set(), []
    events = sorted([(at, 0) for at in breaks] + [(at, 1) for at in openers]
                    + [(at, 2) for at in closers])
    for at, kind in events:
        if kind == 0:
            unclosed.update(stack)
            stack.clear()
        elif kind == 1 and not (at + 1 < len(text) and text[at + 1].isspace()
                                and text[at + 1] not in _NO_BREAK_SPACES
                                and not (text[at] == "«" and text[at + 1] in HORIZONTAL_SPACE)):
            if not (stack and _is_reopening(text, at, marks)):
                stack.append(at)
        elif stack:
            stack.pop()
    unclosed.update(stack)
    return unclosed


def _is_claimed_by_curly(text, position, marks, curly, closes):
    """Does an unpaired curly mark beside this straight mark own it (#2507)?

    OCR can print one end of a curly pair straight (`“Hi" she said.`,
    `"Hi” she said.`). The straight mark then belongs to the curly mark next
    to it in the same paragraph, if that curly mark has no partner of its
    own. `marks` holds the sorted offsets of every paired quote mark, `curly`
    those of every `“` and `”`, and `closes` the `“` offsets that close German
    `„`.
    """
    paragraphs = _paragraph_break_offsets(text)
    index = bisect_left(marks, position)
    before = marks[index - 1] if index else -1
    if (before != -1 and text[before] == "“" and before not in closes
            and not _has_break_between(paragraphs, before, position)):
        following = bisect_right(curly, before)
        if (following == len(curly) or text[curly[following]] == "“"
                or _has_break_between(paragraphs, before, curly[following])):
            return True
    after = marks[index + 1] if index + 1 < len(marks) else -1
    if (after != -1 and text[after] == "”"
            and not _has_break_between(paragraphs, position, after)):
        preceding = bisect_left(curly, after) - 1
        return (preceding < 0 or text[curly[preceding]] == "”"
                or _has_break_between(paragraphs, curly[preceding], after))
    return False


_german_high_mark_cache = (None, None)


# The sentence-end characters. ONE constant for the whole rule: the guard and
# the closer walk ask the same sentence-end question, so they share the
# predicate below (rev7 Low 2, Rule 15).
_SENTENCE_ENDS = ".!?…"
# A comma, semicolon, colon or dash between the digit mark and the closer is a
# clause boundary, not part of one speech (`„Seite 6“ sagte er, Komm“`), so the
# guard abstains and keeps main's pairing (rev7 Low 1). A hyphen counts only
# with whitespace on one side of it, so a compound (`Brett-Form`) does not.
_CLAUSE_SEPARATORS = ",;:–—"


def _final_run_start(text, start, end):
    """-> index where the run of terminal punctuation and whitespace before `end` starts.

    When `end` is the closer that ends the speech, that run is the speech's
    own end (`„Ein 6“ Brett.“`, `„Es ist 6“ breit. “`): the closing period sits
    directly before its closer, so it is not a sentence break before the
    closer. The guard exempts it; the walk does not use this directly.
    """
    cut = end
    while cut > start and (text[cut - 1] in _SENTENCE_ENDS
                           or text[cut - 1].isspace()):
        cut -= 1
    return cut


def _sentence_end_outside_the_final_run(text, start, end):
    """Is a sentence end in `text[start:end]` other than the final run?

    The run of terminal punctuation and whitespace directly before the closer
    is the speech's own end (`„Ein 6“ Brett.“`, `„Es ist 6“ breit. “`), so it
    is exempt. Every other `.`, `!`, `?` or `…` in the slice means a sentence
    ended and more text followed before the closer: narration the source
    dropped an opener for, whatever character follows the punctuation. The
    r5 regex needed a word after it, so a dash, bracket, parenthesis or a
    second quote defeated the guard (rev6 Low 1).

    Bounded scans, no slice copy: `str.find` runs in C over `[start, cut)`,
    where `text[start:cut]` copied the gap per digit-adjacent `“` (rev7
    nit 7).
    """
    cut = _final_run_start(text, start, end)
    for char in _SENTENCE_ENDS:
        if text.find(char, start, cut) != -1:
            return True
    return False


def _clause_separator_outside_the_final_run(text, start, end):
    """Is a clause separator in `text[start:end]` other than the final run?

    `,`, `;`, `:` and the en and em dash put narration and a sentence boundary
    between the digit mark and the closer; a hyphen does the same when
    whitespace stands on one side of it. Either way the gap is not one
    speech, so the inch reading abstains and keeps main's pairing
    (`„Seite 6“ sagte er, Komm“`, rev7 Low 1). The final run is exempt exactly
    as for the sentence-end scan; the scan is bounded and copies nothing.
    """
    cut = _final_run_start(text, start, end)
    for char in _CLAUSE_SEPARATORS:
        if text.find(char, start, cut) != -1:
            return True
    hyphen = text.find("-", start, cut)
    while hyphen != -1:
        if ((hyphen > start and text[hyphen - 1].isspace())
                or (hyphen + 1 < end and text[hyphen + 1].isspace())):
            return True
        hyphen = text.find("-", hyphen + 1, cut)
    return False


# `\w`, the same class `_has_word_character` documents, compiled once.
_WORD_CHARACTER = lazy_compile(r"\w")


def _has_word_character(text, start, end):
    r"""Does `text[start:end]` hold a character a regex `\w` would match?

    A gap with no word character at all (`„Seite 6“:“`, `„Seite 6“,“`,
    `„Es ist 6““`) is not one speech holding a measurement, so the inch
    reading abstains and keeps main's pairing (rev7 Low 1). Scanned over the
    whole gap: the final run holds no word character, so the answer is the
    same with or without the exemption. A bounded regex search: no copy.
    """
    return _WORD_CHARACTER.search(text, start, end) is not None


def classify_german_high_marks(text):
    """-> (closes, opens, inches) for every `“` (U+201C) in a German low-high context.

    ONE shared decision for `_ambiguous_mark_roles`, `is_inch_mark` (including
    `_paired_spans.next_closer` / `next_opener`), and
    `pass_quality.analyze_outer_quote_regions` (Rule 15, #2357).

    `closes` and `opens` are `main`'s ordinary pairing, unchanged: a German
    speech still pairs across paragraph breaks, exactly as before. Only the
    inch-mark decision adds to that answer:

      * `inches`: a digit-adjacent `“` (number char immediately before) inside
        an open `„` when a later `“` in the SAME paragraph and same German
        segment (before any new `„`) can close the speech — a plain
        closer-shaped `“`, or a later digit-adjacent `“` when
        `is_measurement_continuation` confirms a measurement — and no
        sentence end at all lies between that `“` and the closer that would
        end the speech, apart from the terminal run directly before that
        closer. The end closer is the first later closer, unless that closer
        opens a quote which a later closer closes with no sentence end
        between them: then the speech really ends at the later closer
        (`„Seite 6“ sagte er.“ Komm“, sagte sie.`). Any `.`, `!`, `?` or `…`
        in between suppresses the inch reading, whatever follows it — a word,
        a dash, a bracket, a parenthesis or a second quote — so a dropped
        opener never certifies a merge (`„Seite 6“ sagte er. – Komm“`,
        `„Seite 6“ sagte er.)Komm“`, `„Seite 6“ sagte er. [Komm]“`). A period
        that ends the speech itself sits in the terminal run directly before
        its closer (`„Ein 6“ Brett.“ Dann …`) and is exempt, so a real inch
        mark is kept.

        A clause separator in the same gap (`,`, `;`, `:`, the en or em
        dash, or a hyphen with whitespace on one side) suppresses the inch
        reading too, as does a gap that holds no word character at all
        (`„Seite 6“ sagte er, Komm“`, `„Seite 6“:“`, `„Seite 6“,“`,
        `„Es ist 6““`): the gap is narration the source dropped an opener
        for, so `main`'s pairing is kept (rev7 Low 1). A real inch followed
        by a comma (`„Ein 6“ Brett, sagte er.“`) loses the inch exactly as
        `main` does; that is accepted and listed in the Limits.

        An UNPAIRED nested opener in the gap (`„Seite 6“ sagte er
        “Komm.“ …`) suppresses the inch reading for the same reason: the
        inch walk would swallow that renamed speech into SPOKEN. A nested
        quotation the source pairs with `”` before the closer
        (`„Ein 6“ Brett “Mahagoni” lang“`) is contained in the measured
        speech, so the inch is kept (rev8 Low 1).

        An empty gap before the next `”` (`„Es ist 6“”`) is the bare Polish
        `„…”` shape, so the mark is never an inch there either and `main`'s
        ordinary pairing decides (`„Es ist 6“” breit“ sagte er.`), matching
        `digit_ended_german_speech_closes`.

    The lookahead is paragraph-bounded, so a digit-adjacent `“` before a blank
    line never pairs across it; ordinary pairing is not paragraph-bounded
    (B1, #2463 r1). Every other convention is byte-identical to `main`.

    With no `„` in `text` there is no German low-high context, so the empty
    role sets are returned without scanning; `is_inch_mark` likewise keeps
    `main`'s answer for a `“` there.
    """
    if "„" not in text:
        # No shared mark: no `“` is in a German low-high context, and this scan
        # would otherwise cost ~41 ms on a 1.4 MB English book.
        return set(), set(), set()
    # ONE entry, last writer wins: strings are immutable, so holding the
    # previous text only keeps at most one chunk (~1 MB) alive and a later
    # call with a different object simply replaces it. See the cache tests.
    global _german_high_mark_cache
    cached_text, cached_result = _german_high_mark_cache
    if cached_text is text:
        return cached_result

    all_marks = [(m.start(), m.group()) for m in _QUOTE_MARKS_RE.finditer(text)]
    positions = [pos for pos, _ in all_marks]
    mark_at = dict(all_marks)
    quotes = [pos for pos, mark in all_marks if mark == "“"]
    de_openers = [pos for pos, mark in all_marks if mark == "„"]
    para_breaks = _paragraph_break_offsets(text)

    def para_of(pos):
        return bisect_right(para_breaks, pos)

    def next_english_mark(pos):
        """Next mark that can pair with `“`, skipping self-paired straight ones.

        In `„He said “it's "5" wide” to me.“` the `"` marks pair among
        themselves; letting them decide the next mark misreads the following
        `“` as a German closer and fragments the utterance.
        """
        index = bisect_right(positions, pos)
        while index < len(positions) and mark_at[positions[index]] in ('"', '＂'):
            index += 1
        return positions[index] if index < len(positions) else None

    def can_close_german(pos):
        """A `“` can close a pending `„`: no `”`, or only whitespace to it."""
        closer = next_english_mark(pos)
        if closer is None or mark_at[closer] != "”":
            return True
        for at in range(pos + 1, closer):
            if not text[at].isspace():
                return False
        return True

    def is_closer_shaped_german(pos):
        """False when `pos` is shaped like an English opener (` “Word` or `(“Word`)."""
        if is_opener_shaped(text, pos):
            # A padded German closer may precede the tag's comma (#2473).
            return text.startswith(",", pos + 1)
        if (pos > 0 and text[pos - 1] in "([{"
                and pos + 1 < len(text) and text[pos + 1].isalpha()):
            return False
        return True

    digit_before = {pos: (pos > 0 and is_number_char(text[pos - 1])) for pos in quotes}
    closer_candidate = {pos: can_close_german(pos) for pos in quotes}
    # The inch lookahead is bounded to the SAME paragraph and the SAME German
    # segment — a blank line or a new `„` starts a new one. This bound applies
    # only to the inch decision; `closes`/`opens` below stay main's.
    plain_closers_by_seg = defaultdict(list)
    digit_closers_by_seg = defaultdict(list)
    # A later digit-adjacent `“` is a closer only when it does not read as a
    # measurement (`8“ breit` is an inch mark, not the close of narration).
    measurement_continuation = {
        pos: is_measurement_continuation(text, pos)
        for pos in quotes if digit_before[pos]
    }
    any_closers_by_seg = defaultdict(list)
    for index, pos in enumerate(quotes):
        if closer_candidate[pos] and is_closer_shaped_german(pos):
            seg_key = (para_of(pos), bisect_right(de_openers, pos))
            if digit_before[pos]:
                digit_closers_by_seg[seg_key].append(index)
                if measurement_continuation[pos]:
                    continue
            else:
                plain_closers_by_seg[seg_key].append(index)
            any_closers_by_seg[seg_key].append(index)

    def first_later_in_seg(table, pos, after_index):
        candidates = table.get((para_of(pos), bisect_right(de_openers, pos)), ())
        found = bisect_left(candidates, after_index)
        return quotes[candidates[found]] if found < len(candidates) else None

    def last_later_in_seg(table, pos, after_index):
        candidates = table.get((para_of(pos), bisect_right(de_openers, pos)), ())
        return (quotes[candidates[-1]]
                if candidates and candidates[-1] >= after_index else None)

    # An UNPAIRED nested quote opened between the digit mark and the closer
    # (`… sagte er “Komm.“ …`) is not part of the measured speech: an inch
    # reading that spans it swallows that quote into SPOKEN (rev7: keep the
    # head/main reading there). A nested English quotation the source pairs
    # (`… “Mahagoni” …`) is contained in the speech, and the measured reading
    # may span it, so the inch mark is kept (rev8 Low 1).
    nested_openers = sorted(pos for pos in quotes if is_opener_shaped(text, pos))

    def holds_nested_opener(pos, end):
        """Is an unpaired opener-shaped `“` in `text[pos:end]`?

        `can_close_german` is the module's one pairing question (Rule 15): a
        nested `“` whose own `”` closes it before the closer cannot close the
        German speech, so it is an English quotation contained in the
        measured speech. Only an opener with no such partner before the
        closer is the dropped opener an inch reading must not swallow.
        """
        index = bisect_right(nested_openers, pos)
        while index < len(nested_openers) and nested_openers[index] < end:
            nested = nested_openers[index]
            index += 1
            partner = next_english_mark(nested)
            if (partner is not None and partner < end
                    and not can_close_german(nested)):
                continue
            return True
        return False

    def closer_ending_speech(pos, target):
        """-> the closer that ends the speech `pos`'s inch mark continues.

        A nearer closer that itself opens a quote a LATER closer closes with
        no sentence end between them is the next speech's dropped opening
        quote (`„Seite 6“ sagte er.“ Komm“, …`: the re-opened `Komm` closes
        later), so the speech's real end is that later closer. When a
        sentence ends after the nearer closer (`„Ein 6“ Brett.“ Dann sagte
        er. Komm“ …`, whatever separator follows the sentence) the later mark
        belongs to another sentence: the nearer closer ends this speech,
        exactly as on the rev4 head.

        The question is the guard's, asked with the same predicate: the range
        ends at `later + 1`, because the terminal run directly before a
        candidate closer is text between the two closers here, not the end of
        the speech the inch mark continues, and the final-run exemption must
        not hide it (rev7 Low 2).
        """
        after = bisect_right(quotes, target)
        # Fast path: every step below only asks whether a sentence end lies
        # before the next closer. With none before the LAST closer in the
        # segment, no step can stop, so the speech ends there. Without it a
        # paragraph with thousands of closers and no sentence end walks them
        # one by one for every digit mark (measured quadratic).
        last = last_later_in_seg(any_closers_by_seg, pos, after)
        if last is None:
            return target
        if not _sentence_end_outside_the_final_run(text, target + 1, last + 1):
            return last
        while True:
            later = first_later_in_seg(any_closers_by_seg, pos, after)
            if later is None:
                return target
            if _sentence_end_outside_the_final_run(text, target + 1, later + 1):
                return target
            target = later
            after = bisect_right(quotes, target)

    def inch_mark_close(pos, after):
        """-> the closer that makes `pos` an inch mark, or None.

        The inch reading is taken ONLY when there is no sentence end at all
        between `pos` and the closer that would end the speech, in the same
        paragraph, apart from the run of terminal punctuation and whitespace
        that sits directly before that closer. Whitespace, quote marks and the
        shape of that closer do not matter, and neither does what follows the
        sentence end (a dash, bracket, parenthesis or a second quote). No
        clause separator may lie in the gap either, no unpaired nested opener
        may lie before the closer, and the gap must hold at least one word
        character. Every other case abstains and keeps main's pairing.
        """
        target = first_later_in_seg(plain_closers_by_seg, pos, after)
        if target is None:
            digit_target = first_later_in_seg(digit_closers_by_seg, pos, after)
            if digit_target is not None and is_measurement_continuation(text, pos):
                target = digit_target
        if target is None:
            return None
        end = closer_ending_speech(pos, target)
        if (_sentence_end_outside_the_final_run(text, pos + 1, end)
                or _clause_separator_outside_the_final_run(text, pos + 1, end)
                or not _has_word_character(text, pos + 1, end)
                or holds_nested_opener(pos, end)):
            # A sentence ended, a clause separator followed, the gap holds no
            # word at all, or an unpaired nested opener lies before the
            # closer: this is not one measured speech. main closes here.
            return None
        return target

    # `main`'s ordinary pairing, unchanged: `“` closes `„…“`, opens `“…”`, and
    # a stray padded `„` is recognised exactly as before. Paragraph breaks do
    # NOT reset the pending `„`; only the inch lookahead above is bounded.
    closer_indices = defaultdict(list)
    segment = {pos: bisect_right(de_openers, pos) for pos in quotes}
    for index, pos in enumerate(quotes):
        if closer_candidate[pos]:
            closer_indices[segment[pos]].append(index)

    def later_closer_in_segment(pos, after_index):
        candidates = closer_indices.get(bisect_right(de_openers, pos), ())
        found = bisect_left(candidates, after_index)
        return found < len(candidates)

    closes, opens, inches = set(), set(), set()
    de_stack = []
    for pos, mark in all_marks:
        if mark == "„":
            de_stack.append(pos)
        elif mark == "“":
            after = bisect_right(quotes, pos)
            empty_gap = text.startswith("”", pos + 1)
            if (digit_before[pos] and de_stack
                    and not empty_gap and inch_mark_close(pos, after)):
                # An empty gap before the next `”` (`6“”`) is the bare Polish
                # `„…”` shape, so it abstains exactly as the analyzer's
                # `digit_ended_german_speech_closes` does; main's ordinary
                # pairing then keeps the text in the speech (#2463 r4 nit).
                inches.add(pos)
                continue
            closer = next_english_mark(pos)
            has_closer = closer is not None and mark_at[closer] == "”"
            if not closer_candidate[pos] and has_closer:
                # Real English content: nested only if a later `“` in this same
                # German segment can still close the pair. With no later `“`,
                # a real pending `„` (text directly after it) is closed here;
                # only a whitespace-padded `„` is a stray mark.
                stray = False
                if after == len(quotes):
                    if de_stack:
                        # A space before `“` means the pending `„` was a stray
                        # mark („ narration “Real speech.”); a real German
                        # closer follows the speech text directly (da.“).
                        stray = pos > 0 and text[pos - 1].isspace()
                        if not stray:
                            opener = de_stack[-1] + 1
                            stray = opener >= len(text) or text[opener].isspace()
                        # `„“Title” …”`: a `“` directly after the pending `„`
                        # with content before its `”`, and a later `”` to
                        # close the speech, opens an English title; it does
                        # not close an empty German speech (#2775).
                        opens_english = stray or (pos == de_stack[-1] + 1
                                                  and closer > pos + 1
                                                  and text.find("”", closer + 1) >= 0)
                    else:
                        opens_english = True
                elif (text[pos - 1].isalpha() and _is_closer_shaped(text, pos)
                      and (not later_closer_in_segment(pos, after)
                           or is_opener_shaped(text, quotes[after]))):
                    # A German title ends here even when the next speech
                    # opens with the same mark (#2982).
                    opens_english = False
                elif later_closer_in_segment(pos, after):
                    opens_english = True
                else:
                    # No later German closer in this segment. A padded gap
                    # (`” narration ”`) means this `“` closes German; an
                    # unpadded one is real English speech after a stray `„`.
                    stray = not (closer == pos + 1
                                 or text[pos + 1].isspace()
                                 or text[closer - 1].isspace())
                    opens_english = stray
            else:
                opens_english = False
                stray = False
            # A Polish title can leave a pending low mark. The next
            # English speech may itself start with another such title.
            if (closer is not None and mark_at[closer] == "„" and is_opener_shaped(text, pos)
                    and text[pos + 1].isalpha()):
                opens_english = True
            if opens_english or not de_stack:
                opens.add(pos)
                if stray and de_stack:
                    # The pending `„` was a stray mark, not a real opener.
                    de_stack.pop()
            else:
                closes.add(pos)
                de_stack.pop()

    result = (closes, opens, inches)
    _german_high_mark_cache = (text, result)
    return result


def _ambiguous_mark_roles(text):
    """-> (closer offsets, opener offsets) for marks shared between pairs.

    Delegates to `classify_german_high_marks` so closer, English-opener and
    inch-mark roles are decided in one place (Rule 15, #2357).
    """
    closes, opens, _inches = classify_german_high_marks(text)
    return closes, opens


# A `„` pair whose content holds the other convention's closer cannot say
# which mark closes it, so it casts no vote (`„6“”` and `„We leave at 6“.”`
# both read either way). The ambiguous shape is exactly the digit-ended speech
# the inch decision handles, so it must not settle the convention itself.
_CLEAR_GERMAN_LOW_HIGH = lazy_compile(r"„[^„“”\n]+“(?!”)")
_CLEAR_POLISH_LOW_HIGH = lazy_compile(r"„[^„“”\n]+”")
_low_high_convention_cache = (None, None)


def low_high_closes_with_polish_quote(text):
    """-> True when this text's low-high dialogue closes with `”` (Polish).

    `„` opens two conventions (`PAIRED`): German `„…“` and Polish `„…”`. The
    shared inch decision is defined only for the German closer, and rev1's
    scope decision requires every other convention to stay byte-identical to
    `main` (#2357, #2463 rev2 finding 1). Counted, not guessed: only a pair
    whose content holds neither closing mark votes, and the German reading
    wins a tie because `main`'s pairing is kept whenever this returns False.
    """
    if "„" not in text:
        return False
    global _low_high_convention_cache
    cached_text, cached_result = _low_high_convention_cache
    if cached_text is text:
        return cached_result
    german = len(_CLEAR_GERMAN_LOW_HIGH.findall(text))
    polish = len(_CLEAR_POLISH_LOW_HIGH.findall(text))
    result = polish > german
    _low_high_convention_cache = (text, result)
    return result


def digit_ended_german_speech_closes(text, position):
    """-> may a digit-adjacent `“` at `position` close a German low-high speech?

    Used by `pass_quality.analyze_outer_quote_regions` for the digit-ended
    speech followed directly by a stray `”` (`„We leave at 6“.”`). Three
    abstentions keep the remedy inside German low-high (#2463 rev2 finding 1,
    rev3 finding 1):

      * a text whose low-high dialogue closes with `”` is Polish, so that
        `”` is the pair's closer and `main`'s pairing is kept;
      * a number that begins the speech (`„6“”`) measures nothing before it,
        and `main`'s pairing is kept there too; and
      * an empty gap before the `”` (`„Na 6“”`, `„To ma 6“”.`) carries no
        punctuation separating the two closers, so it is also the bare Polish
        `„…”` shape; `main`'s pairing is kept rather than guessed.

    `classify_german_high_marks` abstains on the same empty gap, so the
    analyzer's inch set never disagrees with this predicate.

    Any uncertainty therefore falls back to `main`, which is always safe.
    """
    if text.startswith("”", position + 1):
        # Empty gap: `„…<digit>“”` is indistinguishable from a bare Polish
        # `„…”` pair, so the German-only reading must not split it.
        return False
    return (not low_high_closes_with_polish_quote(text)
            and _has_measured_word_before(text, position))


def _has_measured_word_before(text, position):
    """Is there a word between the `„` before `position` and the number there?"""
    opener = text.rfind("„", 0, position)
    return opener != -1 and any(
        char.isalpha() for char in text[opener + 1:position])


MIN_CONVENTION_PAIRS = 5

_CLOSE_FOLLOW = r"[\s,.;:!?…—–]"


def _count_guillemet_shapes(text, opener, closer):
    """-> how many marks are shaped like this direction's opener or closer.

    A padded pair votes together. A lone mid-line breadcrumb ("Menu »
    Next") casts no vote. Closing punctuation cannot start a speech.
    """
    # An ellipsis introducing a word (with optional space) or a lone ellipsis /
    # exclamation / question reply belongs to the opening speech (#3908). Keep
    # `closing_punct` strict for `closed` so a trailing ellipsis after a closer
    # (`» Oui «… Il`) still casts a closing vote.
    closing_punct = r"(?!…\w|\.\.\.\w)[.,;:!?…]"
    opening_block = (
        rf"(?!(?:…|\.\.\.)(?:[{HORIZONTAL_SPACE}]*(?:\w|[!?]+{closer})|{closer})"
        rf"|[!?]+{closer})[.,;:!?…]"
    )
    opened = re.findall(
        rf"(?m)(?:^[{HORIZONTAL_SPACE}]*{opener}|(?<!\S){opener}(?=\S))"
        rf"(?![{HORIZONTAL_SPACE}]*{opening_block})"
        rf"|(?:(?<!\S)|^[{HORIZONTAL_SPACE}]*(?:[—–][{HORIZONTAL_SPACE}]*)+)"
        rf"{opener}(?=[{HORIZONTAL_SPACE}]+(?:"
        rf"(?:(?:…|\.\.\.)[{HORIZONTAL_SPACE}]*)?(?:[^\s{opener}{closer}.,;:!?…]|[!?]+(?=[{HORIZONTAL_SPACE}]+{closer}))"
        rf"|(?:…|\.\.\.)(?=[{HORIZONTAL_SPACE}]+{closer}))"
        rf"[^{opener}{closer}\r\n]*[{HORIZONTAL_SPACE}]{closer}(?:{_CLOSE_FOLLOW}|$))",
        text,
    )
    closed = re.findall(
        rf"(?m)(?<=\S){closer}(?={_CLOSE_FOLLOW}|$)"
        rf"|{closer}(?={closing_punct}|[{HORIZONTAL_SPACE}]*$)", text)
    return len(opened) + len(closed)


def _chevron_direction(text, forward_open, forward_close):
    """-> (opener, closer) for one chevron pair in `text`, or (None, None)."""
    first_open = text.find(forward_open)
    first_close = text.find(forward_close)
    if first_open == -1 and first_close == -1:
        return None, None
    forward = _count_guillemet_shapes(text, forward_open, forward_close)
    reverse = _count_guillemet_shapes(text, forward_close, forward_open)
    if forward == reverse:
        forward_first = first_open != -1 and (
            first_close == -1 or first_open < first_close)
        return ((forward_open, forward_close) if forward_first
                else (forward_close, forward_open))
    return ((forward_open, forward_close) if forward > reverse
            else (forward_close, forward_open))


def get_guillemet_direction(text):
    """-> (opener, closer) for the text's guillemets, or (None, None).

    A text uses one direction: `«…»` (French, Russian, ...) or `»…«` (Danish,
    German chevrons). Pairing both directions independently makes every closer
    an opener too and labels the narration between speeches as spoken.

    Decided by how the marks sit against the text, not by which comes first:
    one stray mark before the first speech (a breadcrumb `Menu » Chapitre`)
    otherwise flipped the direction for the whole book and inverted every
    speech into narration. The first mark decides only a tie.
    Both modules ask this function for the direction.
    """
    return _chevron_direction(text, "«", "»")


def is_opener_shaped(text, position):
    """Is the mark at `position` followed by text and preceded by whitespace?

    A straight mark cannot say whether it opens or closes. One padded on both
    sides (`a " thing`) or glued to a word on its left is not where a speech
    begins.
    """
    before = text[position - 1] if position else "\n"
    after = text[position + 1] if position + 1 < len(text) else "\n"
    return before.isspace() and not after.isspace()


# A reply begins with a word. Marks may stand before it, but no stop or closing
# bracket, except an ellipsis. A reply can also be an ellipsis alone.
# The bound keeps a long run of marks linear: each mark looks 40 signs ahead.
_REPLY_START = lazy_compile(r"(?=\.\.\.|[^.,;:!?)\]}。，、；：！？）］｝」』】》〉»؟،۔·])(?:[^\w\s]|_){0,40}(?:[^\W_]|(?<=[.…])[\"＂])")
_UNSPACED = lazy_compile(r"(?:[^\w\s]|_){0,40}[\u3040-\u30ff\u3400-\u9fff]")
# A full-width sign is as good as a letter: `"OK！"Tom说` has no word spaces either.
_UNSPACED_BEFORE = lazy_compile(
    rf"(?:[\u3040-\u30ff\u3400-\u9fff]|[，。、；！？～）〉》」』】]|——|……)(?:[^\w\s]|_){{0,8}}[{HORIZONTAL_SPACE}]?\Z")
_INDENT = lazy_compile(r"[^\S\r\n]*")
_PARAGRAPH_BEGIN = lazy_compile(r"[\r\n]|\s\s")  # an empty or an indented line
_STRAIGHT_BESIDE_UNSPACED = lazy_compile(r"[\"＂][\u3040-\u30ff\u3400-\u9fff]")
_INNER_SPACE = HORIZONTAL_SPACE + "\u3000"
_LINE_BREAK_CHARS = frozenset("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
_UNSPACED_WORD = lazy_compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_UNSPACED_TERM = lazy_compile(r"[^\W_](?:[^\n。！？!?；;：:]{0,18}[^\s。！？!?；;：:，,、])?")
_CLOSING_STOPS = frozenset(".,;:!?)]}。，、；：！？．）］｝」』】》〉»؟،؛۔·।॥")
_FOOTNOTE_MARK = lazy_compile(r"(?:\[(?:\d{1,4}|[A-Za-z])\]|\d{1,4}|[*†‡]{1,3})(?=[\s.,;:!?)\]—–-]|$)")
_SHAPE_OPEN = 1
_SHAPE_CLOSE = 2
_SHAPE_NEUTRAL = 0
_DEPTH_SKIP_COST = 2
_DEPTH_CONTRA_COST = 3


def _is_word_char(char):
    """Is `char` a letter, a digit or a vowel sign that ends a Hindi or Thai word?"""
    return char.isalnum() or unicodedata.category(char).startswith("M")


def _is_inner_space(char):
    """Is `char` horizontal whitespace that can pad the inside of straight quotes?"""
    return char.isspace() and char not in _LINE_BREAK_CHARS


def _get_quote_spacing(text, positions):
    """-> how many more straight quotes have a space inside than have none.

    Only a mark at the edge of a line counts: it opens at the start and closes
    at the end, in every language. Count spaced and unspaced edges apart so a
    hard-wrapped spaced-quote text only reads as unspaced when unspaced edges
    outnumber spaced ones by more than four to one (#3871). 0 when the edges
    don't tell.
    """
    spaced = unspaced = 0
    for at in positions:
        before, after = at, at + 1
        while before and text[before - 1].isspace() and text[before - 1] not in "\r\n":
            before -= 1
        while after < len(text) and text[after].isspace() and text[after] not in "\r\n":
            after += 1
        starts = not before or text[before - 1] in "\r\n"
        ends = after == len(text) or text[after] in "\r\n"
        if starts != ends:
            if after > at + 1 if starts else before < at:
                spaced += 1
            else:
                unspaced += 1
    if unspaced > 4 * spaced:
        return -(unspaced - spaced)
    return max(0, spaced - unspaced)


def _is_glued_opener_shaped(text, position):
    """Is the mark at `position` glued to the reply it starts, not a closer?

    A mark is closer-shaped when text precedes it and a word boundary
    follows. A speech that follows narration can start the same way, because
    the narration ends in punctuation instead of a space: after a dash,
    colon, bracket, slash, semicolon, ellipsis, symbol or a full stop without
    a space (`he said—"...no`, `:"…fine"`, `("...ok"`, `he said."...No."`).

    Shape, not a separator list: the mark opens when it is glued to what
    follows and that is a reply - a word, or an ellipsis, full stop or
    apostrophe run. A word after it needs no letter or digit before the mark
    (`he said"s` is narration, not a close); a punctuation-led reply may
    follow a letter too (`he said"...no`), because a closer glued straight to
    a word is not a word boundary and so was never closer-shaped anyway.
    """
    if position <= 0 or position + 1 >= len(text):
        return False
    before = text[position - 1]
    after = text[position + 1]
    if after.isspace():
        return False
    if after.isalpha():
        return not before.isalnum()
    return after in ".…'"


def is_speech_opener_shaped(text, position):
    """Can the straight mark at `position` open a speech?

    It can when whitespace or the start of the text precedes it
    (`is_opener_shaped`), or when it is glued to the reply it starts after a
    dash, bracket, colon, ellipsis or comma (`_is_glued_opener_shaped`:
    `Ma turned—"They`, `("They`, `said,"They`).
    """
    return is_opener_shaped(text, position) or _is_glued_opener_shaped(text, position)


_CLOSER_SENTENCE_END = frozenset(".!?。！？")
# Hiragana, Katakana (full/ext/halfwidth), CJK Ideographs (BMP/Ext A/Compat/Ext B-I),
# and Hangul Syllables, Jamo (NFD), and Compatibility Jamo (excludes invisible
# Hangul fillers U+115F, U+1160, U+3164, and U+FFA0).
_CJK_OR_HANGUL_FOLLOW = lazy_compile(
    r"[\u1100-\u115e\u1161-\u11ff\u3040-\u30ff\u3130-\u3163\u3165-\u318f"
    r"\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
    r"\uff65-\uff9f\U00020000-\U0003ffff]"
)


def is_glued_cjk_closer(text, position):
    """Does the straight mark at `position` close a sentence, with CJK or Hangul glued behind it (#3052)?

    `。"林` looks the same when the mark opens a speech after a sentence, so its
    place decides: the marks of its paragraph are paired, and this one is the
    second of a pair.
    """
    if position <= 0 or position >= len(text):
        return False
    mark = text[position]
    if (mark not in ('"', "＂") or text[position - 1] not in _CLOSER_SENTENCE_END
            or not _CJK_OR_HANGUL_FOLLOW.match(text, position + 1)):
        return False
    plain = _mark_index(text, mark)[1]
    first = bisect_left(plain, _paragraph_start(text, position))
    end = bisect_left(plain, _paragraph_end(text, position))
    return (end - first) % 2 == 0 and (bisect_left(plain, position, first, end) - first) % 2 == 1


def _is_closer_shaped(text, position):
    """Does `position` sit after text and before a word boundary?

    A self-paired mark (`"`, `＂`) cannot say whether it opens or closes;
    text before it and a word boundary after it mark a closer. Shared by
    both self-paired inside-speech branches in `is_inch_mark` (#2398).
    """
    following = position + 1
    return (position > 0 and not text[position - 1].isspace()
            and (following >= len(text) or not text[following].isalnum()))


def _skip_spaces(text, index):
    """-> offset of the first non-space at or after `index`."""
    while index < len(text) and text[index] in HORIZONTAL_SPACE:
        index += 1
    return index


_CLOSERS_BY_OPENER = {}
for _pair_opener, _pair_closer in PAIRED:
    _CLOSERS_BY_OPENER.setdefault(_pair_opener, set()).add(_pair_closer)
# Every mark a convention pairs, so a measurement can end with a different
# quote character than the inch mark that opened it (`6" and 8”`, `6" and 8»`).
_PAIRED_MARKS = frozenset(mark for pair in PAIRED for mark in pair)
_PAIRED_MARK_RE = lazy_compile("[" + re.escape("".join(sorted(_PAIRED_MARKS))) + "]")


def _closer_marks(opener):
    """-> the mark characters that can close a span this opener began."""
    return _CLOSERS_BY_OPENER.get(opener, set())


_NUMBER_CATEGORIES = frozenset(("Nd", "No"))
# Words that join two measurements (`6" by 8"`) or name the unit after one.
_MEASURE_LINKS = frozenset(("by", "x", "and", "to"))
_MEASURE_UNITS = frozenset((
    "wide", "long", "tall", "high", "deep", "thick", "thin", "broad",
    "across", "square", "cubic", "diameter", "radius",
    "inch", "inches", "foot", "feet", "ft", "cm", "mm", "meter", "meters",
    "metre", "metres", "kilometer", "kilometre", "mile", "miles", "pound",
    "pounds", "lb", "lbs", "oz", "kg", "gram", "grams", "g", "litre",
    "liter", "litres", "liters", "gallon", "gallons"))


def is_number_char(char):
    """Is `char` a digit for spellings like `6"`, `3½"` and `8²"`?

    Unicode `Nd` and `No` cover ASCII digits, `½`/`¼` and `²`; a CJK numeral
    such as `三` is a letter (`Lo`) and is not one.
    """
    return unicodedata.category(char) in _NUMBER_CATEGORIES


# A one-entry cache keyed by text identity. Two threads alternating texts
# evict each other, so each rescans (measured: 0.50 s for 4 threads against
# 0.30 s serial); the result stays correct, only the scan repeats. Threading a
# per-call index down would remove the rescan and these two module globals, but
# each predicate (`is_inch_mark`, `_paired_spans`, pass_quality's analyzer)
# would have to carry it; the single-entry cache is kept because it is inert
# correctness-wise and the cost is one paragraph scan per text (#2318 review).
_blank_line_cache = (None, ())


def _paragraph_break_offsets(text):
    """-> tuple of blank-line start offsets in `text`, cached by identity."""
    global _blank_line_cache
    cached_text, offsets = _blank_line_cache
    if cached_text is not text:
        # One scan per text, then bisect. Searching from each digit mark was
        # quadratic on a text with no blank line at all.
        offsets = tuple(match.start() for match in BLANK_LINE.finditer(text))
        _blank_line_cache = (text, offsets)
    return offsets


def _paragraph_end(text, position):
    """-> offset of the blank line that ends the paragraph holding `position`."""
    offsets = _paragraph_break_offsets(text)
    index = bisect_right(offsets, position)
    return offsets[index] if index < len(offsets) else len(text)


def _ends_paragraph(text, position):
    """Does the paragraph holding `position` end at or after it?"""
    tail = text[position + 1:]
    return not tail.strip() or bool(BLANK_LINE.match(tail))


def _paragraph_start(text, position):
    """-> offset where the paragraph holding `position` begins."""
    offsets = _paragraph_break_offsets(text)
    index = bisect_left(offsets, position)
    return BLANK_LINE.match(text, offsets[index - 1]).end() if index else 0


def _odd_earlier_marks(text, position, mark):
    """Does this paragraph hold an unmatched earlier `mark` before `position`?

    Counted over marks that are not number-preceded, since a number-preceded
    mark is never an opener and may itself be an inch mark.
    """
    start = _paragraph_start(text, position)
    count = 0
    found = text.find(mark, start, position)
    while found != -1:
        if found == 0 or not is_number_char(text[found - 1]):
            count += 1
        found = text.find(mark, found + 1, position)
    return count % 2 == 1


_mark_index_cache = (None, {})


def _mark_index(text, mark):
    """-> (all offsets, offsets not number-preceded) of `mark`, cached per text.

    Indexed once per text and tested by bisect. Searching forward from every
    digit mark was quadratic on a text whose paragraph holds no plain closer.
    One entry keyed by text identity, so threads alternating texts rescan
    rather than share; correct, and the rescan is one pass per text.
    """
    global _mark_index_cache
    cached_text, index = _mark_index_cache
    if cached_text is not text:
        index = {}
        _mark_index_cache = (text, index)
    entry = index.get(mark)
    if entry is None:
        every, plain = [], []
        found = text.find(mark)
        while found != -1:
            every.append(found)
            if found == 0 or not is_number_char(text[found - 1]):
                plain.append(found)
            found = text.find(mark, found + 1)
        entry = (tuple(every), tuple(plain))
        index[mark] = entry
    return entry


def _next_mark(text, mark, start, end, plain_only=False):
    """-> first `mark` offset in [start, end), optionally not number-preceded."""
    every, plain = _mark_index(text, mark)
    offsets = plain if plain_only else every
    index = bisect_left(offsets, start)
    return offsets[index] if index < len(offsets) and offsets[index] < end else -1


def _next_plain_mark(text, marks, start, end):
    """-> first occurrence of any of `marks` in [start, end) not number-preceded."""
    best = -1
    for mark in marks:
        found = _next_mark(text, mark, start, end, plain_only=True)
        if found != -1 and (best == -1 or found < best):
            best = found
    return best


def _next_any_mark(text, marks, start, end):
    """-> first occurrence of any of `marks` in [start, end), digit or not."""
    best = -1
    for mark in marks:
        found = _next_mark(text, mark, start, end)
        if found != -1 and (best == -1 or found < best):
            best = found
    return best


def _number_ends_at(text, index):
    """-> offset just past the number starting at `index`, or -1 if none.

    A decimal separator is part of the number only when a digit follows it,
    so `8.5` and `8,5` are one number while `8, next` is not.
    """
    end = index
    while end < len(text):
        if is_number_char(text[end]):
            end += 1
        elif (text[end] in ",."
              and end + 1 < len(text) and is_number_char(text[end + 1])):
            end += 2
        else:
            break
    return end if end > index else -1


def _number_ends_at_a_mark(text, index):
    """Does a number starting at `index` end at a quote mark (`8"`)?

    The second half of a measurement: a linked number (`6" by 8"`, `6" and
    8”`) or one that follows a unit word (`6" wide, 8"`). Without the mark
    the number is narration (`5" and 3 of them nodded`).
    """
    number_end = _number_ends_at(text, index)
    return (number_end != -1 and number_end < len(text)
            and text[number_end] in _PAIRED_MARKS)


def _unit_word_ends_measurement(text, index):
    """Does the unit word at `index` finish the measurement inside its clause?

    The same requirement the link branch has: what follows must confirm the
    reading. Confirmed by the end of the text, a quote mark, or a comma, `×`
    or link word whose number a quote mark follows (`6" wide and 8"`). Any
    other word, or a sentence end with text after it, starts narration
    (`Room 12" deep in the cellar`, `Room 12" deep. The shelf was 8" deep.`),
    so the `12"` mark must close the speech (#2318).
    """
    index = _skip_spaces(text, index)
    if index >= len(text):
        return True
    if text[index] in _PAIRED_MARKS:
        return True
    if text[index] in ",×":
        return _number_ends_at_a_mark(text, _skip_spaces(text, index + 1))
    end = index
    while end < len(text) and text[end].isalpha():
        end += 1
    if text[index:end].casefold() in _MEASURE_LINKS:
        return _number_ends_at_a_mark(text, _skip_spaces(text, end))
    return False


def is_measurement_continuation(text, position, *, allow_unfinished=False):
    """Does the text after this number-preceded mark still read as a measurement?

    Consulted when no plain closer is left in the paragraph (every later one
    is number-preceded). Unambiguous evidence: a unit word that finishes the
    measurement in its own clause (`6" wide`, `6" wide and 8"`), or a second
    number linked by `by`/`x`/`×`/`and`/`,`/`to` that is itself followed by a
    quote mark (`6" by 8"`, and the mixed `6" and 8”`). A link word and a
    number in narration (`5" and 3 of them nodded`) are not evidence, because
    no quote mark follows the second number; that closes the speech (#2318).
    A unit word followed by narration (`Room 12" deep in the cellar`, `Room
    12" deep. The shelf was 8" deep.`) is not evidence either, and closes the
    speech. Anything else closes it (`12" she said`).
    """
    index = _skip_spaces(text, position + 1)
    if index >= len(text):
        return False
    if text[index] in ",×":
        return _number_ends_at_a_mark(text, _skip_spaces(text, index + 1))
    end = index
    while end < len(text) and text[end].isalpha():
        end += 1
    word = text[index:end].casefold()
    if word in _MEASURE_LINKS:
        return _number_ends_at_a_mark(text, _skip_spaces(text, end))
    if word in _MEASURE_UNITS:
        # For an unclosed speech a unit alone makes the close doubtful.
        # Only a complete measurement can establish a literal inch mark.
        return allow_unfinished or _unit_word_ends_measurement(text, end)
    return False


def is_inch_mark(text, position, mark, inside_speech=False, opener=None):
    """Is the number-preceded `mark` at `position` a measurement, not a delimiter?

    Outside speech a measurement is a measurement anywhere, including at the
    end of a line (`The board was 6"`). A paragraph-final mark is a reprise
    closer instead when the paragraph holds an odd number of earlier plain
    marks (`"Part two ends 5"`), which is how a continued speech prints.

    Inside open speech the number may instead be the end of the sentence, so
    the next mark decides:

      - the same mark (a self-paired `"`): an inch mark unless the next
        non-number-preceded same mark is closer-shaped (text before it, word
        boundary after it), because that one would then have to open;
      - a different opener (`“`, `„`, `«`, `「`, ...): an inch mark unless
        that opener's own non-number-preceded closer comes before any new
        opener of it.

    When every later closer is number-preceded, none of them can close the
    speech, and `is_measurement_continuation` decides from the text after the
    mark; otherwise this mark closes.

    A mark with no later closer before the next opener (or the paragraph end)
    can be the only way to close the speech, so it closes whatever word
    follows. A speech continued into the next paragraph is not distinguished:
    the next paragraph opens with the same mark whether it continues this
    speech or begins a new one, so a number-preceded mark with no later closer
    always closes (#2314).

    One predicate for `_paired_spans`, pass_quality's analyzer and
    `_has_quote_delimiter`, and the three-pass repair (#2314).
    """
    if position <= 0 or not is_number_char(text[position - 1]):
        return False
    # An ordinal item reference (`No. 3"`) is not an inch measurement when
    # outside speech (e.g. flipped-parity unclosed-paragraph reprise) and not
    # followed by an explicit measurement continuation.
    if not inside_speech:
        digit_start = position
        while digit_start > 0 and text[digit_start - 1].isdigit():
            digit_start -= 1
        if (digit_start < position
                and re.search(r"(?:^|\W)No\.[ \t]+$", text[max(0, digit_start - 10):digit_start])
                and not is_measurement_continuation(text, position, allow_unfinished=True)):
            return False
    if mark == "“":
        # German low-high (`„…“`) shares `“` with the English opener `“…”`:
        # delegate to the single shared classifier so `_ambiguous_mark_roles`,
        # `is_inch_mark` and `pass_quality.analyze_outer_quote_regions` can
        # never disagree (Rule 15, #2357). With no `„` in the text the
        # classifier returns no inch marks, so this is `main`'s answer.
        return position in classify_german_high_marks(text)[2]
    after = position + 1
    while after < len(text) and text[after].isspace():
        after += 1
    if not inside_speech and after < len(text) and text[after] == mark:
        # `12" "Next` and `12""Next`: the mark before the new quote is an
        # inch mark, not that quote's delimiter.
        return True
    if inside_speech and opener is not None and opener != mark:
        paragraph_end = _paragraph_end(text, position)
        closers = _closer_marks(opener)
        if opener in closers:
            # A self-paired opener (`"`, `＂`) cannot tell its own marks apart,
            # so any later plain one may be the closer.
            bound = paragraph_end
        else:
            # A closer after the next opener of this speech belongs to that
            # speech, so only marks before it can close this one.
            next_opener = _next_mark(text, opener, position + 1, paragraph_end)
            bound = paragraph_end if next_opener == -1 else next_opener
        next_closer = _next_plain_mark(
            text, closers, position + 1, bound)
        if next_closer != -1 and _is_glued_opener_shaped(text, next_closer):
            # A mark that opens the next speech cannot close this one, and
            # neither can anything after it (`“Room 5” he said. Later, ”no”
            # came back.`, #2318).
            next_closer = -1
        if next_closer == -1:
            later = _next_any_mark(text, closers, position + 1, bound)
            if later == -1:
                # Nothing else can close this speech, so this mark closes,
                # whatever word follows (`“It was 1945” long ago.`).
                return False
            # Only number-preceded marks are left; one of them must become
            # the closer, and the text after this one decides
            # (`6” by 8”` keeps it, `12” she said` closes).
            return is_measurement_continuation(text, position)
        if next_closer == position + 1 and text[next_closer] == mark:
            # `“12””`: the second same mark is the real closer and this one is
            # its decoration, as main reads it.
            return False
        if opener in closers:
            # A self-paired opener has no distinct closer character; judge the
            # later mark by shape, just like the same-mark branch below (#2398).
            return _is_closer_shaped(text, next_closer)
        return True
    if position + 1 >= len(text) or text[position + 1] in "\r\n":
        if inside_speech:
            return False
        if (_ends_paragraph(text, position)
                and _odd_earlier_marks(text, position, mark)):
            # A paragraph that re-opened the quote has no closer but this one,
            # so it still closes. With balanced earlier marks it cannot. The
            # parity caller cannot see depth at all; the analyzer reaches this
            # only outside speech, where the same imbalance is the only clue
            # that a CRLF paragraph re-opened its quote (#2314).
            return False
        return True
    if not inside_speech:
        return True
    paragraph_end = _paragraph_end(text, position)
    next_position = _next_plain_mark(text, (mark,), position + 1, paragraph_end)
    if next_position == -1:
        if _next_mark(text, mark, position + 1, paragraph_end) == -1:
            # This mark is the only thing that can close the speech, so it
            # does.
            return False
        return is_measurement_continuation(text, position)
    # Closer-shaped means text before the mark and a word boundary after it.
    # A mark glued to a reply that follows a dash, colon, bracket, slash,
    # semicolon, ellipsis, symbol or no-space full stop is an opener whatever
    # follows it (`—"...no`, `:"…fine"`, `("...ok"`, `he said."...No."`), so
    # it decides nothing here and this mark closes as always.
    if _is_glued_opener_shaped(text, next_position):
        return False
    return _is_closer_shaped(text, next_position)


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


def _has_non_inch_high_mark(text, start, end, inches):
    """Is there a `“` in `[start, end)` that is not a shared inch mark?

    `_paired_spans` asks this to decide whether a `”` belongs to a Polish
    low-high pair. It consults the shared classifier's `inches` set so an inch
    mark (measurement text) does not cancel the pair, while every delimiter
    still does exactly as on `main` (#2463 L6).
    """
    at = text.find("“", start, end)
    while at != -1:
        if at not in inches:
            return True
        at = text.find("“", at + 1, end)
    return False


def _content_span(text, start, end):
    """Trim whitespace just inside a quote pair from `[start, end)` (#2470).

    `analyze_outer_quote_regions` emits speakable text without the whitespace
    that sits just inside a delimiter, so a span that kept it disagreed with
    the analyzer's region text for the same words. Trimming here keeps the
    span surface (`spoken_spans`) and the region surface aligned; offsets for
    every pair without edge whitespace are unchanged.
    """
    content = text[start:end]
    stripped = content.strip()
    if not stripped:
        return (start, start)
    leading = len(content) - len(content.lstrip())
    return (start + leading, start + leading + len(stripped))


def _get_convention_pairs(spans):
    """Count an outer speech once, even when it quotes another convention."""
    furthest = -1
    for start, end in sorted(spans):
        if end > furthest:
            yield start, end
            furthest = end


def _get_low_high_pairs(text, closes, inches):
    """Pair shared closers with the innermost opener in a balanced paragraph.

    The separate convention scans can both take the same title closer, or
    match a Polish opener to a later German speech (#2983). Leave damaged
    paragraphs and continuations to the existing recovery scans.
    """
    if "„" not in text or "”" not in text or "“" not in text:
        return {}
    pairs = {}
    marks = re.compile("[„“”]")
    start = 0
    for stop in (*_paragraph_break_offsets(text), len(text)):
        begin, start = start, stop
        if any(text.find(mark, begin, stop) < 0 for mark in "„“”"):
            continue
        stack, pending = [], {}
        for match in marks.finditer(text, begin, stop):
            pos = match.start()
            if pos in inches:
                continue
            if text[pos] == "„" or (text[pos] == "“" and pos not in closes):
                stack.append(pos)
            elif (not stack or stack[-1] + 1 == pos
                  or (pos in closes and text[stack[-1]] != "„")):
                break
            elif not is_inch_mark(text, pos, text[pos], True, opener=text[stack[-1]]):
                pending[stack.pop()] = pos
        else:
            # Only Polish pairs compete with English for a right double
            # quote. Keep the German OCR ranges used by preflight (#2518).
            if not stack and any(text[a] == "„" and text[b] == "”" for a, b in pending.items()):
                pairs.update(pending)
    return pairs


# The only attributions the #3092 release trusts (Rule 15: one table). Each
# is a subject pronoun and a reporting verb that agree, written subject first
# Reply attribution shapes for mixed-mark reprise release (#3092, #3383, #3384).
_REPLY_ENGLISH_VERBS = ("said", "asked", "answered", "replied", "called", "shouted",
                        "whispered", "cried", "added", "murmured", "muttered")
_REPLY_FRENCH_VERBS = {
    # 3rd person singular takes il/elle; a vowel ending needs the -t- link.
    "singular": ("dit", "répondit", "reprit", "demanda-t", "cria-t", "ajouta-t",
                 "murmura-t", "répliqua-t"),
    "singular_plain": ("dit", "répondit", "reprit", "demanda", "cria", "ajouta",
                       "murmura", "répliqua"),
    "plural": ("dirent", "répondirent", "reprirent", "demandèrent", "crièrent",
               "ajoutèrent", "murmurèrent", "répliquèrent"),
}
_REPLY_OTHER_LANG_PAIRS = (
    # Spanish (number-agreed, both orders + sentence-initial capitalized subject)
    [f"{p} {v}" for p in ("él", "ella", "Él", "Ella")
     for v in ("dijo", "preguntó", "respondió", "contestó", "susurró", "gritó", "añadió", "murmuró")]
    + [f"{v} {p}" for p in ("él", "ella")
       for v in ("dijo", "preguntó", "respondió", "contestó", "susurró", "gritó", "añadió", "murmuró")]
    + [f"{p} {v}" for p in ("ellos", "ellas", "Ellos", "Ellas")
       for v in ("dijeron", "preguntaron", "respondieron", "contestaron", "susurraron", "gritaron", "añadieron", "murmuraron")]
    + [f"{v} {p}" for p in ("ellos", "ellas")
       for v in ("dijeron", "preguntaron", "respondieron", "contestaron", "susurraron", "gritaron", "añadieron", "murmuraron")]
    # German (number-agreed, both orders + inverted 1sg; capitalized Sie is plural-only)
    + [f"{p} {v}" for p in ("er", "sie", "Er")
       for v in ("sagte", "fragte", "antwortete", "rief", "flüsterte", "erwiderte", "murmelte")]
    + [f"{v} {p}" for p in ("er", "sie", "ich")
       for v in ("sagte", "fragte", "antwortete", "rief", "flüsterte", "erwiderte", "murmelte")]
    + [f"{p} {v}" for p in ("wir", "sie", "Wir", "Sie")
       for v in ("sagten", "fragten", "antworteten", "riefen", "flüsterten", "erwiderten", "murmelten")]
    + [f"{v} {p}" for p in ("wir", "sie")
       for v in ("sagten", "fragten", "antworteten", "riefen", "flüsterten", "erwiderten", "murmelten")]
    # Russian (gender/number-agreed, both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("он", "Он")
       for v in ("сказал", "спросил", "ответил", "прошептал", "крикнул", "добавил", "пробормотал")]
    + [f"{v} он" for v in ("сказал", "спросил", "ответил", "прошептал", "крикнул", "добавил", "пробормотал")]
    + [f"{p} {v}" for p in ("она", "Она")
       for v in ("сказала", "спросила", "ответила", "прошептала", "крикнула", "добавила", "пробормотала")]
    + [f"{v} она" for v in ("сказала", "спросила", "ответила", "прошептала", "крикнула", "добавила", "пробормотала")]
    + [f"{p} {v}" for p in ("они", "Они")
       for v in ("сказали", "спросили", "ответили", "прошептали", "крикнули", "добавили", "пробормотали")]
    + [f"{v} они" for v in ("сказали", "спросили", "ответили", "прошептали", "крикнули", "добавили", "пробормотали")]
    # Italian (both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("lui", "lei", "ella", "Lui", "Lei", "Ella")
       for v in ("disse", "chiese", "rispose", "sussurrò", "mormorò", "gridò", "aggiunse")]
    + [f"{v} {p}" for p in ("lui", "lei", "ella")
       for v in ("disse", "chiese", "rispose", "sussurrò", "mormorò", "gridò", "aggiunse")]
    # Portuguese (both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("ele", "ela", "Ele", "Ela")
       for v in ("disse", "perguntou", "respondeu", "sussurrou", "murmurou", "gritou", "acrescentou")]
    + [f"{v} {p}" for p in ("ele", "ela")
       for v in ("disse", "perguntou", "respondeu", "sussurrou", "murmurou", "gritou", "acrescentou")]
    # Dutch (both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("hij", "zij", "ze", "Hij", "Zij", "Ze")
       for v in ("zei", "vroeg", "antwoordde", "fluisterde", "riep", "mompelde")]
    + [f"{v} {p}" for p in ("hij", "zij", "ze")
       for v in ("zei", "vroeg", "antwoordde", "fluisterde", "riep", "mompelde")]
    # Polish (gender-agreed, both orders + sentence-initial capitalized subject)
    + [f"{p} {v}" for p in ("on", "On")
       for v in ("powiedział", "zapytał", "odpowiedział", "szepnął", "krzyknął", "dodał")]
    + [f"{v} on" for v in ("powiedział", "zapytał", "odpowiedział", "szepnął", "krzyknął", "dodał")]
    + [f"{p} {v}" for p in ("ona", "Ona")
       for v in ("powiedziała", "zapytała", "odpowiedziała", "szepnęła", "krzyknęła", "dodała")]
    + [f"{v} ona" for v in ("powiedziała", "zapytała", "odpowiedziała", "szepnęła", "krzyknęła", "dodała")]
)
_REPLY_ATTRIBUTIONS = frozenset(
    [f"{pronoun} {verb}" for pronoun in ("he", "she", "they", "I", "we", "you",
                                         "He", "She", "They", "We", "You")
     for verb in _REPLY_ENGLISH_VERBS]
    # Exclude inverted `verb + you` because `you` is also an object pronoun (`called you.`).
    + [f"{verb} {pronoun}" for pronoun in ("he", "she", "they", "I", "we")
       for verb in _REPLY_ENGLISH_VERBS]
    + [f"{verb}-{pronoun}" for verb in _REPLY_FRENCH_VERBS["singular"] for pronoun in ("il", "elle")]
    + [f"{verb}-{pronoun}" for verb in _REPLY_FRENCH_VERBS["plural"] for pronoun in ("ils", "elles")]
    + [f"{pronoun} {verb}" for pronoun in ("il", "elle", "Il", "Elle") for verb in _REPLY_FRENCH_VERBS["singular_plain"]]
    + [f"{pronoun} {verb}" for pronoun in ("ils", "elles", "Ils", "Elles") for verb in _REPLY_FRENCH_VERBS["plural"]]
    + _REPLY_OTHER_LANG_PAIRS)
_LABEL_COMBINING_MARKS = "".join(
    chr(cp) for cp in range(0x0300, 0x10000)
    if unicodedata.category(chr(cp)) in ("Mn", "Mc")
)


def _fold_speaker_label_key(name):
    """Single NFC + case-fold key for speaker_labels and reply corroboration (Rule 15)."""
    from speaker_identity import get_case_folded
    collapsed = remove_silent_word_characters(" ".join(name.split()))
    return get_case_folded(unicodedata.normalize("NFC", collapsed))


_REPLY_HONORIFICS = frozenset((
    "Mr.", "Mrs.", "Ms.", "Miss", "Dr.", "Prof.", "Capt.", "Rev.",
    "Lt.", "Col.", "Insp.", "Det.", "Sen.", "Sir", "Lady", "Lord",
    "Msgr.", "Comdr.", "Fr.", "Mme.", "M.", "Sra.", "Sr.", "Hr.",
))
_REPLY_STACKED_HONORIFICS = frozenset((
    ("Rev.", "Dr."),
    ("Rev.", "Fr."),
    ("Rev.", "Mr."),
    ("Rev.", "Msgr."),
    ("Prof.", "Dr."),
    ("Lt.", "Col."),
    ("Lt.", "Comdr."),
    ("Det.", "Insp."),
))
# Owner Decision 1 default: role-noun replies (`said the foreman.`) require
# speaker_names corroboration. Populate this frozenset to re-enable stateless
# role nouns without touching any other code.
_REPLY_STATELESS_ROLE_NOUNS = frozenset()
_REPLY_PAIR_RE = lazy_compile(r"[^\W\d_]+(?: |-t-|-)[^\W\d_]+")
_REPLY_NAME_PART = rf"[^\W\d_](?:[^\W\d_]|[{_LABEL_COMBINING_MARKS}])*"
_REPLY_NAME_TOKEN = rf"{_REPLY_NAME_PART}(?:['’-]{_REPLY_NAME_PART})*"
_REPLY_ENGLISH_VERB_ALT = "|".join(_REPLY_ENGLISH_VERBS)
_REPLY_TITLED_SUBJECT_RE = lazy_compile(
    rf"((?:(?:[^\W\d_]{{1,5}}\.|Miss|Sir|Lady|Lord) ){{1,2}})"
    rf"({_REPLY_NAME_TOKEN}(?: {_REPLY_NAME_TOKEN})?) ({_REPLY_ENGLISH_VERB_ALT})\b"
)
_REPLY_BARE_NAME_RE = lazy_compile(
    rf"({_REPLY_NAME_TOKEN}(?: {_REPLY_NAME_TOKEN})?) ({_REPLY_ENGLISH_VERB_ALT})\b"
)
_REPLY_ROLE_SUBJECT_RE = lazy_compile(
    rf"(the|a|an|The|A|An) ([a-z]+(?:[- ][a-z]+)?) ({_REPLY_ENGLISH_VERB_ALT})\b"
)
_REPLY_ROLE_INVERTED_RE = lazy_compile(
    rf"({_REPLY_ENGLISH_VERB_ALT}) (the|a|an) ([a-z]+(?:[- ][a-z]+)?)\b"
)
_REPLY_TERMINAL_RE = lazy_compile(r"(?:[!?]+|\.(?!\.))")


def _is_capitalized_name(token):
    nfc = unicodedata.normalize("NFC", token)
    if not nfc or not nfc[0].isupper() or not any(ch.islower() for ch in nfc):
        return False
    # Marks left after NFC should not hide adjacent capitals or a plural suffix.
    letters = "".join(ch for ch in nfc if unicodedata.category(ch) not in ("Mn", "Mc"))
    for index, part in enumerate(re.split(r"['’ʼ-]", letters)):
        if not part or not part[0].isupper() or (index and not any(ch.islower() for ch in part)):
            return False
        if any(a.isupper() and b.isupper() for a, b in zip(part, part[1:], strict=False)):
            return False
        if len(part) >= 2 and part[-2].isupper() and part[-1] == "s":
            return False
    return True


def _get_corroborated_names(speaker_names):
    if not speaker_names:
        return frozenset()
    allowed = set()
    for name in speaker_names:
        if not isinstance(name, str) or not get_speaker_identity_key(name):
            continue
        if not is_speaker_merge_allowed(name, name):
            continue
        folded = _fold_speaker_label_key(name)
        bare = re.sub(r"^(?:the|a|an)[ -]", "", folded)
        if bare != folded and not is_speaker_merge_allowed(bare, bare):
            continue
        allowed.add(folded)
    return frozenset(allowed)


def _is_corroborated_reply_role(role, corroborated_names):
    if not is_speaker_merge_allowed(role, role):
        return False
    if _REPLY_STATELESS_ROLE_NOUNS and role in _REPLY_STATELESS_ROLE_NOUNS:
        return True
    if not corroborated_names:
        return False
    return (
        role in corroborated_names
        or f"the {role}" in corroborated_names
        or f"a {role}" in corroborated_names
        or f"an {role}" in corroborated_names
    )


def _match_reply_core(text, pos, limit, corroborated_names=None):
    """-> end offset of a closed-evidence attribution core at `pos`, or None."""
    pair = _REPLY_PAIR_RE.match(text, pos, limit)
    if pair is not None and pair.group() in _REPLY_ATTRIBUTIONS:
        return pair.end()
    role_inv = _REPLY_ROLE_INVERTED_RE.match(text, pos, limit)
    if role_inv is not None and _is_corroborated_reply_role(role_inv.group(3), corroborated_names):
        return role_inv.end()
    role_sub = _REPLY_ROLE_SUBJECT_RE.match(text, pos, limit)
    if role_sub is not None and _is_corroborated_reply_role(role_sub.group(2), corroborated_names):
        return role_sub.end()
    titled = _REPLY_TITLED_SUBJECT_RE.match(text, pos, limit)
    if titled is not None:
        titles = tuple(titled.group(1).split())
        name = titled.group(2)
        valid_titles = (
            (len(titles) == 1 and titles[0] in _REPLY_HONORIFICS)
            or titles in _REPLY_STACKED_HONORIFICS
        )
        if valid_titles and all(_is_capitalized_name(part) for part in name.split()):
            return titled.end()
    if corroborated_names:
        bare = _REPLY_BARE_NAME_RE.match(text, pos, limit)
        if bare is not None:
            name = bare.group(1)
            if (all(_is_capitalized_name(part) for part in name.split())
                    and _fold_speaker_label_key(name) in corroborated_names):
                return bare.end()
    return None


def _read_reply_attribution(text, start, limit, corroborated_names=None):
    """-> the end of a strict closed-pattern attribution starting at `start`, or None.

    Accepts closed-table pronoun/verb pairs (in English, French, Spanish, German,
    Russian, Italian, Portuguese, Dutch and Polish), titled English speakers,
    and speaker-corroborated bare names or role NPs, followed directly by
    terminal punctuation (single `.` or stacked `!`/`?`).
    """
    core_end = _match_reply_core(text, start, limit, corroborated_names)
    if core_end is None:
        return None
    term = _REPLY_TERMINAL_RE.match(text, core_end, limit)
    if term is None:
        return None
    stop = term.end()
    if stop < limit and not text[stop].isspace():
        return None
    return stop


def _is_turn_opener_char(char):
    """True when `char` can open an independent reply (uppercase or caseless letter)."""
    return char.isupper() or unicodedata.category(char) == "Lo"


def _is_independent_quote_turn(text, pairs, index, corroborated_names=None):
    """Check each adjacent reply through to its attribution or paragraph end."""
    limit = _paragraph_end(text, pairs[index][1])
    while True:
        start, end = pairs[index]
        body = text[start:end].strip()
        is_lone_ellipsis = body in ("…", "...")
        if not (is_speech_opener_shaped(text, start - 1)
                and (_is_turn_opener_char(text[start]) or is_lone_ellipsis)
                and _is_closer_shaped(text, end) and end < limit):
            return False
        punctuation = text[end - 1]
        if punctuation not in _DASH_SENTENCE_END + ",":
            return False
        after = end + 1
        while after < limit and text[after].isspace():
            after += 1
        # A comma needs a tag ("Go," he said). A terminal mark can also
        # stand alone or lead into another independently evidenced reply.
        if after == limit:
            return punctuation != ","
        if index + 1 < len(pairs) and after == pairs[index + 1][0] - 1:
            if punctuation == ",":
                return False
            index += 1
            continue
        # Release only an attribution the closed rules account for in full.
        stop = _read_reply_attribution(text, after, limit, corroborated_names)
        if stop is None:
            return False
        while stop < limit and text[stop].isspace():
            stop += 1
        if stop == limit or _is_turn_opener_char(text[stop]):
            # A verb cannot be an abbreviation, so its mark ends the sentence.
            return True
        if index + 1 == len(pairs) or stop != pairs[index + 1][0] - 1:
            return False
        index += 1


def _is_mixed_reprise_close(text, pairs, index, marks, paragraph_starts,
                            corroborated_names=None):
    """Can the straight close stand despite the stray curly opener (#3092, #3384)?

    The pair reopens at a paragraph break, has a stray mid-paragraph curly
    opener inside, then closes before a reporting tag and a separate turn.
    """
    if index + 1 == len(pairs):
        return False
    start, end = pairs[index]
    following, last = pairs[index + 1]
    if following - 1 not in paragraph_starts:
        return False
    at = bisect_left(marks, end)
    if at < 2 or marks[at + 1:at + 3] != [following - 1, last]:
        return False
    reopen, curly = marks[at - 2:at]
    if not (start - 1 < reopen < curly < end):
        return False
    # The report is one evidenced attribution after a single space (#3092, #3383).
    report = _read_reply_attribution(text, end + 2, following - 1, corroborated_names)
    return (text[reopen] == text[end] and reopen in paragraph_starts
            and text[curly] == "“" and curly not in paragraph_starts
            and _is_closer_shaped(text, end) and text[end + 1] == " "
            and report is not None and not text[report:following - 1].strip()
            and _is_independent_quote_turn(text, pairs, index + 1, corroborated_names))


def _join_fixed_width_lines(text):
    """-> (`text` without its fixed-width line breaks, the offset of each character kept).

    A Chinese or Japanese file with lines of one width breaks them anywhere,
    also between a speech and its closing mark. Such a break says nothing about
    the mark behind it. The full lines of such a file end inside a sentence, on
    a letter; paragraphs that happen to be equally long do not. Every other text
    comes back whole.
    """
    breaks = [found.span() for found in _LINE_BREAK_RE.finditer(text)]
    starts = [0, *(after for _at, after in breaks)]
    # Editors count signs or columns; a straight mark or a Latin letter is half as wide as a sign.
    narrow = [0, *accumulate(char.isascii() for char in text)]
    lines, count = [], 0
    for half in (0, 1):
        widths = [at - start - half * ((narrow[at] - narrow[start]) // 2)
                  for (at, _after), start in zip(breaks, starts, strict=False)]
        inside = Counter(width for (at, _after), width in zip(breaks, widths, strict=True)
                         if width >= 8 and _UNSPACED.match(text[at - 1]))
        full = max(inside, key=inside.get, default=0)
        found = sum(inside[full + step] for step in (-1, 0, 1))
        if found > count:
            # To keep a stop or a mark off a line start, a line runs up to two signs over or short.
            lines, count = [abs(width - full) <= 2 for width in widths], found
    kept, start = [], 0
    if count >= 2 and 4 * count > sum(lines):
        for (at, after), is_full in zip(breaks, lines, strict=True):
            # A footnote mark ends a paragraph (`"走吧。"[4]⏎"好。"`).
            if is_full and text[at - 1] not in "0123456789]*†‡" and not _PARAGRAPH_BEGIN.match(text, after):
                kept.append(range(start, at))
                start = after
    kept.append(range(start, len(text)))
    return ("".join(text[part.start:part.stop] for part in kept),
            [offset for part in kept for offset in part])


def _paired_spans(text, *, release_mixed=True, speaker_names=None, by_shape=True):
    if by_shape and _STRAIGHT_BESIDE_UNSPACED.search(text):
        joined, offsets = _join_fixed_width_lines(text)
        if len(joined) < len(text):
            return [(offsets[start - 1] + 1, offsets[end]) for start, end in _paired_spans(
                joined, release_mixed=release_mixed, speaker_names=speaker_names)]
    corroborated_names = _get_corroborated_names(speaker_names) if release_mixed else frozenset()
    spans = []
    split_pairs = {}
    used_de = set()  # a `„` consumed by one closer convention is not reused
    guillemet_opener = get_guillemet_direction(text)[0]
    breaks = starts = marks = None
    masks = {}
    # `“` closes „…“, opens “…”, or acts as an inch mark. Resolve each
    # occurrence once through the shared classifier, then skip non-openers when
    # looking for openers and vice versa (#2357).
    closes, opens = _ambiguous_mark_roles(text)
    inches = classify_german_high_marks(text)[2]
    shared = _get_low_high_pairs(text, closes, inches)
    spans.extend((start + 1, end) for start, end in shared.items())
    used_de.update(start for start in shared if text[start] == "„")

    def prepare():
        """-> (breaks, offsets where a paragraph begins), built once per call.

        Lazy on purpose: a text whose openers never close completes no pair and
        so pays no paragraph scan at all, which the unclosed-opener cost test
        pins.
        """
        nonlocal breaks, starts
        if breaks is None:
            breaks = _paragraph_breaks(text)
            starts = {after for _at, after in breaks}
        return breaks, starts

    def get_marks():
        """-> sorted offsets of every paired quote mark, built once per call."""
        nonlocal marks
        if marks is None:
            marks = [found.start() for found in _PAIRED_MARK_RE.finditer(text)]
        return marks

    def narration_breaks(opener):
        """-> offsets of the breaks this opener does NOT re-open."""
        mask = masks.get(opener)
        if mask is None:
            mask = [at for at, after in prepare()[0]
                    if not text.startswith(opener, after)]
            masks[opener] = mask
        return mask

    for opener, closer in PAIRED:
        if opener in ("«", "»") and opener != guillemet_opener:
            continue
        if opener == closer:
            # Straight quotes cannot be told apart, so they can only be paired
            # by position - and in a book that mixes “ ” with " ", one
            # unmatched straight mark shifts every pair after it and the
            # "span" swallows the narration between two unrelated quotes. That
            # is not hypothetical: it marked `The kettle began to hiss.` as spoken in
            # seriesa18 and inflated the misattribution rate.
            #
            # So a straight pair answers the SAME question a distinct-mark pair
            # does: does a narration break sit between these two marks? A break
            # the next paragraph re-opens with this same mark is a continued
            # speech, not a close. The old blanket "no blank line in any
            # straight pair" answered a different question, and lost the first
            # paragraph of every continued speech with it.
            positions = []
            for match in re.finditer(re.escape(opener), text):
                position = match.start()
                # A mark immediately after a number can be an inch mark (5"
                # wide), outside a span or inside one; the predicate answers
                # from the mark's own context. Parity is all this pairing
                # has, so a paragraph-final mark stays a reprise closer while
                # the paragraph holds an unmatched earlier mark.
                if is_inch_mark(text, position, opener,
                                len(positions) % 2 == 1):
                    continue
                positions.append(position)
            if not positions:
                continue
            # A mark that begins a paragraph re-opens this quote, so it can
            # never be a closer, and only an opener-shaped mark may pair
            # across a paragraph break.
            blank_lines = [at for at, _after in prepare()[0]]
            runs = narration_breaks(opener)

            spacing = _get_quote_spacing(text, positions)
            lines = [0, *(found.end() for found in _LINE_BREAK_RE.finditer(text))]
            unspaced = _STRAIGHT_BESIDE_UNSPACED.search(text) is not None

            def can_be_stray(position, *, spacing=spacing, blank_lines=blank_lines, positions=positions):
                # A mark with a reply right behind it opens. With a space inside
                # every quotation, each mark has the shape of the other kind, so
                # shape proves nothing. Where the lines don't show the spacing,
                # a stray mark leaves an odd count of marks in its paragraph.
                if _REPLY_START.match(text, position + 1):
                    return False
                if spacing:
                    return spacing < 0
                paragraph = bisect_right(blank_lines, position)
                start = blank_lines[paragraph - 1] if paragraph else 0
                end = blank_lines[paragraph] if paragraph < len(blank_lines) else len(text)
                return (bisect_left(positions, end) - bisect_left(positions, start)) % 2 == 1

            def ends_speech(position):
                # A mark glued to a colon or a dash looks like a closer too.
                # So does one after a colon or an opening bracket.
                return (_is_closer_shaped(text, position) and not _is_glued_opener_shaped(text, position)
                        and text[position - 1] not in ":([{：（［｛")

            def begins_speech(position):
                # A mark before a stop or a closing bracket ends a speech, also after a space.
                return is_opener_shaped(text, position) and _REPLY_START.match(text, position + 1)

            def has_inner_spaces(start, end, opener=opener):
                # Chinese and Japanese put no space between words, so a space
                # after one mark and before the next lies inside the marks.
                # A hard wrap may place a single line break right beside either
                # mark or its inner space (#3871).
                left = start + 1
                if left < end and text[left] in "\r\n":
                    left += 2 if text.startswith("\r\n", left) else 1
                right = end - 1
                if right > left and text[right] in "\r\n":
                    right -= 2 if right >= 1 and text[right - 1:right + 1] == "\r\n" else 1
                if left >= right or not (_is_inner_space(text[left]) and _is_inner_space(text[right])):
                    return False
                after = end + 1
                if after < len(text) and text[after] in "\r\n":
                    after += 2 if text.startswith("\r\n", after) else 1
                if after < len(text) and _UNSPACED.match(text, after):
                    return True
                prev = start - 1
                min_prev = max(0, start - 4)
                while prev >= min_prev and text[prev] != opener and (
                        text[prev] in "\r\n" or (not text[prev].isalnum() and not text[prev].isspace())):
                    prev -= 1
                if prev >= 0 and _UNSPACED.match(text[prev]):
                    pos = left
                    while pos < right and (_is_inner_space(text[pos]) or text[pos] in "\r\n"):
                        pos += 1
                    return pos <= right and bool(_UNSPACED.match(text, pos))
                return False

            def is_spaced_punct_pair(start, end):
                # Spaced non-CJK quote such as `He said," Come here ".` or `Il dit :" Oui ".`
                if end - start <= 2 or not (_is_inner_space(text[start + 1]) and _is_inner_space(text[end - 1])):
                    return False
                left_ok = start == 0 or text[start - 1] in ":([{,*：（［｛" or text[start - 1].isspace()
                right_ok = (end + 1 == len(text) or text[end + 1] in _CLOSING_STOPS
                            or text[end + 1] in "—–*_[")
                return left_ok and right_ok

            def mark_shape(position, opener=opener):
                # Disjoint opener / closer / neutral shape for the depth solver.
                if position > 0 and position + 1 < len(text):
                    before_ch, after_ch = text[position - 1], text[position + 1]
                    if _UNSPACED.match(after_ch):
                        # Unspaced CJK has no word spaces around marks. A stop
                        # or a comma proves nothing: `"好吧，"李雷說` closes and
                        # `他走了。"你好` opens. A space after text can be a slip
                        # (`"走吧。 "他說`). Only a line start, a colon or a
                        # bracket proves an opener (`："那`).
                        if before_ch in HORIZONTAL_SPACE and position >= 2 and not text[position - 2].isspace():
                            return _SHAPE_NEUTRAL
                        if before_ch.isspace() or before_ch in ":([{：（［｛":
                            return _SHAPE_OPEN
                        return _SHAPE_NEUTRAL
                    if (not after_ch.isspace() and after_ch not in _CLOSING_STOPS
                            and _UNSPACED_BEFORE.search(text, max(0, position - 10), position)):
                        # In unspaced CJK, a mark glued between two signs or words
                        # can close (`"好吧，"——他`, `"倒了』"[4]向导`) or open
                        # (`他走了。"……好`, `他看。"4月"`).
                        return _SHAPE_NEUTRAL
                    if after_ch in "。！？!?" and _UNSPACED_BEFORE.search(text, max(0, position - 10), position):
                        after = position + 1
                        while after < len(text) and text[after] in "。！？!?…":
                            after += 1
                        if text.startswith(opener, after):
                            # `他喊："？！"她笑了。`: a reply that holds only signs.
                            return _SHAPE_OPEN if before_ch in ":：" else _SHAPE_NEUTRAL
                    if _UNSPACED.match(before_ch):
                        if after_ch in HORIZONTAL_SPACE + "\n" and _UNSPACED.match(text, position + 2):
                            # A slip (`指着" 甲"字`) or a hard wrap (`寫著是"⏎賈氏宗祠`).
                            return _SHAPE_NEUTRAL
                        after = position + 1
                        while after < len(text) and text[after] in _CLOSING_STOPS:
                            after += 1
                        if text.startswith(opener, after):
                            # `畫上了一個"？"，`: the marks hold only a sign.
                            return _SHAPE_NEUTRAL
                    if before_ch in "\r\n" and after_ch in HORIZONTAL_SPACE:
                        after = _skip_spaces(text, position + 1)
                        if _REPLY_START.match(text, after) and not text[after].islower():
                            # A slip (`" Never!"`), not a wrapped closer (`"Wait.⏎" she said.`).
                            return _SHAPE_OPEN
                    if before_ch in "\r\n" and after_ch in "—–-":
                        # `"—never"` and the wrapped closer in `"Wait.⏎"—she said.`
                        # look the same.
                        return _SHAPE_NEUTRAL
                    note = _FOOTNOTE_MARK.match(text, position + 1)
                    if not before_ch.isspace():
                        # Trailing ellipsis after closer (`"order"… That's`, `"good."… I`) unless
                        # glued to a reply word (`he said"...no`, `:"…fine"`).
                        if after_ch == "…" or text.startswith("...", position + 1):
                            after_ell = position + (2 if after_ch == "…" else 4)
                            if (after_ell >= len(text) or text[after_ell].isspace()
                                    or text[after_ell] in _CLOSING_STOPS
                                    or text[after_ell] in "—–-"):
                                return _SHAPE_CLOSE
                        # A dash or a footnote mark glued after a closing sign
                        # (`."—he`, `?"—"No"`, `""—`, `."30`, `)"[4]`, `."*`).
                        if (not before_ch.isalnum() and before_ch not in ":([{"
                                and (after_ch in "—–-" or note)):
                            return _SHAPE_CLOSE
                    elif (before_ch in HORIZONTAL_SPACE and note
                            and (not after_ch.isdigit() or text[note.end():note.end() + 1] in "\r\n")):
                        # A slip (`hurt? "[4]`). A number with words behind it opens (`"12 men`).
                        return _SHAPE_NEUTRAL
                    glued = position - 1 if before_ch == opener else position
                    if glued and text[glued - 1] in ".,?!" and after_ch.isalpha():
                        # `"Go home,"he said.` lost a space where the mark closes and
                        # `he said,"Go home."` where it opens. Both look the same.
                        return _SHAPE_NEUTRAL
                if _REPLY_START.match(text, position + 1) and (
                        is_opener_shaped(text, position)
                        or not _is_word_char(text[position - 1]) and text[position + 1] != opener):
                    return _SHAPE_OPEN
                if ends_speech(position):
                    return _SHAPE_CLOSE
                if position + 1 < len(text) and text[position + 1] in _CLOSING_STOPS:
                    after = position + 1
                    while after < len(text) and text[after] in ".?!？！":
                        after += 1
                    if after > position + 1 and is_opener_shaped(text, position) and (
                            text[after:after + 1].isalnum() or text.startswith(opener, after)):
                        # `a ".45 calibre"` or `a "?"`: a sign can begin the words.
                        return _SHAPE_OPEN
                    return _SHAPE_CLOSE
                return _SHAPE_NEUTRAL

            def ends_paragraph(position, opener=opener):
                after = _skip_spaces(text, position + 1)
                if after >= len(text):
                    return True
                if text[after] not in "\r\n":
                    return False
                rest = after
                while rest < len(text) and text[rest].isspace():
                    rest += 1
                return (rest >= len(text) or text[rest] == opener
                        or _paragraph_end(text, position) <= after)

            def is_introduced(position):
                # `he cried, "Come back!"`: the text before a quotation inside
                # a speech does not end a sentence.
                before = position - 1
                while before >= 0 and text[before].isspace():
                    before -= 1
                return before >= 0 and (text[before].isalnum() or text[before] in ",;:")

            def is_soft_wrapped(position, line_starts, paragraph_starts, blank_line_paras):
                # A single line break inside a paragraph wraps a nested quote
                # when the line above ends mid-sentence, or when this text
                # separates paragraphs by blank lines rather than single newlines.
                if not line_starts.get(position) or position in paragraph_starts:
                    return False
                return blank_line_paras or is_introduced(position)

            def pair_segment_by_depth(seg, reopens, stops, paragraph_starts, line_starts,
                                      continued_starts, line_reopens, blank_line_paras=False,
                                      spacing=spacing, blank_lines=blank_lines, opener=opener,
                                      unspaced=unspaced, keep_whole_lines=False):
                """Solve straight-quote nesting depth (0/1/2) on one unbroken segment.

                #3868 (missing closer) and #3870 (nested closer `""`) share one
                rule: track depth 0 (narration), 1 (outer speech) and 2 (nested
                quotation inside speech), starting and ending at depth 0, and
                pick the reading of minimum penalty. Skipping a stray/unclosed
                mark is allowed only at depth 0 (never inside open speech, so
                narration between speeches is not swallowed).
                """
                def continues_line_above(mark, speech_start):
                    # Where every paragraph is one line, a speech runs on only from
                    # a line that holds its first mark or opens with a mark itself.
                    # A stray mark (`起来" 她坐下。`) must not swallow the next line.
                    above = line_reopens.get(mark)
                    return above is not None and (speech_start in opening or not text[speech_start + 1].isspace()) and (
                        above <= speech_start or text[_INDENT.match(text, above).end()] == opener)

                def opens_term(i):
                    # `他說的"自由"，你信嗎`: no space or colon shows where a term inside
                    # a Chinese or Japanese speech opens, but words stand on both sides
                    # of its first mark. A comma before its second mark ends a tag, and
                    # so does a stop with no other sign behind that mark (not
                    # `他說"走吧！"，我說"好。"，`).
                    p = seg[i]
                    if i + 1 == len(seg) or not p or not _UNSPACED_WORD.match(text[p - 1]):
                        return False
                    end = seg[i + 1]
                    stop = text[end - 1] in "。！？!?" and text[end + 1:end + 2] in _CLOSING_STOPS
                    return bool(_UNSPACED_TERM.fullmatch(text, p + 1, end - stop))

                n = len(seg)
                if n < 2:
                    return []
                if (spacing == 0 and n % 2 == 0
                        and all(
                            _is_inner_space(text[seg[k] + 1]) and _is_inner_space(text[seg[k + 1] - 1])
                            and (is_spaced_punct_pair(seg[k], seg[k + 1])
                                 or (seg[k] > 0 and seg[k + 1] + 1 < len(text)
                                     and not (text[seg[k] - 1].isascii() and text[seg[k + 1] + 1].isascii())))
                            for k in range(0, n, 2)
                        )):
                    # Spaced-quote segment with no edge signal (e.g. Thai/CJK/French).
                    out = []
                    for k in range(0, n, 2):
                        a, b = seg[k], seg[k + 1]
                        if b - a > 1 and (is_opener_shaped(text, a) or _is_unbroken(stops, a, b)):
                            out.append((a + 1, b))
                    return out

                shapes = [mark_shape(p) for p in seg]
                # Marks at a line start, also the second one of a text that begins with two.
                begins_line = {p for p in seg if not p or line_starts.get(p) or p == 1 and text[0] == opener}
                # A speech runs on for free only from a mark that surely opens.
                opening = begins_line | {p for p, shape in zip(seg, shapes, strict=True) if shape == _SHAPE_OPEN}

                # Precompute boundary crossings between adjacent marks in O(n).
                crossed_stop = [False] * n
                crossed_blank = [False] * n
                crossed_nl = [False] * n
                si = bisect_right(stops, seg[0])
                bi = bisect_right(blank_lines, seg[0])
                n_stops, n_blanks = len(stops), len(blank_lines)
                for idx in range(1, n):
                    prev_p, cur_p = seg[idx - 1], seg[idx]
                    while si < n_stops and stops[si] <= prev_p:
                        si += 1
                    if si < n_stops and stops[si] < cur_p:
                        crossed_stop[idx] = True
                    while bi < n_blanks and blank_lines[bi] <= prev_p:
                        bi += 1
                    if bi < n_blanks and blank_lines[bi] < cur_p:
                        crossed_blank[idx] = True
                    if _LINE_BREAK_RE.search(text, prev_p + 1, cur_p):
                        crossed_nl[idx] = True

                # A Chinese or Japanese line with an even count of marks holds whole
                # speeches. A speech from the lines above that runs into it costs as
                # much as a dropped mark. Otherwise one slip could swap the roles in
                # all the lines below.
                enters_whole_line = [False] * n
                first = 0
                for idx in range(1, n + 1) if keep_whole_lines else ():
                    if idx == n or crossed_nl[idx]:
                        enters_whole_line[first] = (idx - first) % 2 == 0 and bool(
                            _STRAIGHT_BESIDE_UNSPACED.search(text, seg[first], seg[idx - 1] + 2))
                        first = idx

                # States:
                # 0=out
                # 1=d1(opener-shaped, clean), 2=d1(plain, clean)
                # 3=d2(opener-shaped), 4=d2(plain)
                # 5=d1(opener-shaped, nested), 6=d1(plain, nested)
                # 7=d1(opened by closer-shaped mark; cannot nest or cross stops)
                inf = 1 << 60
                # The small costs of all marks together stay below one stride.
                stride = 8 * n + 8
                costs = [[inf] * 8 for _ in range(n + 1)]
                opens = [[-1] * 8 for _ in range(n + 1)]
                back = [[None] * 8 for _ in range(n + 1)]
                costs[0][0] = 0

                def relax(dst_i, dst_s, cand_cost, open_pos, prev_i, prev_s, span):
                    if cand_cost < costs[dst_i][dst_s]:
                        costs[dst_i][dst_s] = cand_cost
                        opens[dst_i][dst_s] = open_pos
                        back[dst_i][dst_s] = (prev_i, prev_s, span)

                for i in range(n):
                    cur = costs[i]
                    cur_open = opens[i]
                    p = seg[i]
                    shape = shapes[i]
                    is_reopen = p in reopens
                    opener_ok = is_opener_shaped(text, p)

                    # Invalidate depth states that cannot cross the boundary before seg[i].
                    stop_cut = bool(i and crossed_stop[i])
                    blank_cut = bool(i and crossed_blank[i])
                    c0 = cur[0]
                    enter_cost = _DEPTH_SKIP_COST * stride if enters_whole_line[i] else 0
                    c1 = cur[1] + enter_cost
                    c2 = inf if stop_cut else cur[2] + enter_cost
                    c3 = inf if blank_cut else cur[3] + enter_cost
                    c4 = cur[4] + enter_cost
                    c5 = cur[5] + enter_cost
                    c6 = inf if stop_cut else cur[6] + enter_cost
                    c7 = inf if stop_cut else cur[7] + enter_cost

                    if c0 < inf:
                        # 1. Open outer speech (0 -> d1), tried before skip to break ties
                        # left-to-right. An unsure opener loses a tie against a sure one.
                        if shape == _SHAPE_CLOSE:
                            relax(i + 1, 7, c0 + _DEPTH_CONTRA_COST * stride, p, i, 0, None)
                        else:
                            dst = 1 if opener_ok or p in begins_line else 2
                            relax(i + 1, dst, c0 + (2 if shape == _SHAPE_NEUTRAL else 0), p, i, 0, None)
                            if shape == _SHAPE_OPEN and not opener_ok:
                                # `he cried—"put it down.` may run on into the next
                                # paragraph, but `"Go home,"he said.` only lost a
                                # space. With this cost, a stray mark before it
                                # is dearer than reading that mark as a closer.
                                relax(i + 1, 1, c0 + 5 * stride // 4, p, i, 0, None)
                        # 2. Inner-spaced CJK pair (i -> i + 2 at depth 0, cost 0).
                        if i + 1 < n and seg[i + 1] - p > 1 and has_inner_spaces(p, seg[i + 1]):
                            relax(i + 2, 0, c0, -1, i, 0, (p + 1, seg[i + 1]))
                        # 3. Skip stray / unclosed mark at depth 0. A doubled mark is one
                        # slip: where neither a space nor a word shows which of the two
                        # is right (`走吧。""他說`), dropping one costs half, and a little
                        # more than a speech that runs on (`"好。""走吧。⏎"快點。"`).
                        doubled = (shape == _SHAPE_NEUTRAL and i > 0 and p - seg[i - 1] == 1
                                   or i + 1 < n and seg[i + 1] - p == 1 and shapes[i + 1] == _SHAPE_NEUTRAL)
                        relax(i + 1, 0, c0 + (stride + 4 if doubled else _DEPTH_SKIP_COST * stride + 1), -1, i, 0, None)

                    for state, c_val, d2_state, nested_outer in (
                        (1, c1, 3, False),
                        (2, c2, 4, False),
                        (5, c5, 3, True),
                        (6, c6, 4, True),
                    ):
                        if c_val >= inf:
                            continue
                        op = cur_open[state]
                        soft_wrap = is_soft_wrapped(p, line_starts, paragraph_starts, blank_line_paras)
                        # 1. Reopen outer speech across paragraph / verse / CRLF line break.
                        # After a nested quote already closed inside this speech, only
                        # outer text before the break lets it run on, not a paragraph
                        # that ended on a closing quote (#3868). At a single line break
                        # a new speech is likelier, so there it costs half a skipped mark,
                        # and a hard wrap is no paragraph at all. A mark that reopens the
                        # speech explains why it runs into a whole line.
                        if shape != _SHAPE_CLOSE and (is_reopen or p in line_reopens) and (
                                not nested_outer or text[seg[i - 1] + 1:p].strip()):
                            if p in continued_starts or is_reopen and not nested_outer and op in opening:
                                relax(i + 1, state, c_val - enter_cost, op, i, state, None)
                            elif (is_reopen or not soft_wrap) and continues_line_above(p, op):
                                line_cost = 0 if is_reopen and op in opening else stride
                                relax(i + 1, state, c_val - enter_cost + line_cost, op, i, state, None)
                        # 2. Open nested quotation inside speech (d1 -> d2). A line-start
                        # opener can nest only when both its closer and the outer closer
                        # sit on the same line (not when a line break intervenes, which is
                        # a continuation or a new speaker turn, #3868).
                        if shape == _SHAPE_NEUTRAL and opens_term(i):
                            # Only a tie-breaker, dearer than one more plain pair. A cost
                            # in strides adds up over a page with many such terms, until
                            # it is cheaper to swap speech and narration from the first
                            # mark to the last one.
                            relax(i + 1, d2_state, c_val + 8, op, i, state, None)
                        if shape == _SHAPE_OPEN and (not is_reopen or soft_wrap):
                            line_nest_ok = (
                                not line_starts.get(p)
                                or (not nested_outer and i + 2 < n
                                    and not _LINE_BREAK_RE.search(text, p, seg[i + 2]))
                            )
                            if line_nest_ok and not is_reopen:
                                # Immediately adjacent `""Word` is usually a doubled
                                # opening mark rather than a nested quote starting on
                                # the first character; still cheaper than dropping both
                                # marks of a real `""Never!" he cried."` speech.
                                adj_cost = 5 * stride // 2 if p - op == 1 else 0
                                relax(i + 1, d2_state, c_val + adj_cost, op, i, state, None)
                            elif soft_wrap:
                                # A line that breaks inside a sentence is a hard
                                # wrap, so its first mark can open a quotation.
                                # Only the first one costs: two would cost more
                                # than dropping both marks of the outer speech.
                                wrap_cost = 0 if nested_outer else _DEPTH_CONTRA_COST * stride
                                relax(i + 1, d2_state, c_val + wrap_cost, op, i, state, None)
                        # 3. Close outer speech (d1 -> 0) when non-empty. A mark in `reopens`
                        # reopens a continued speech and can never close it; a speech that
                        # already nested depth 2 must close on a real closer.
                        if not is_reopen and p - op > 1:
                            if nested_outer:
                                if shape == _SHAPE_CLOSE:
                                    relax(i + 1, 0, c_val, -1, i, state, (op + 1, p))
                                elif shape == _SHAPE_NEUTRAL:
                                    # `"他说："走吧。"我就走了。"她说`: only when the
                                    # flat reading contradicts a mark's shape.
                                    relax(i + 1, 0, c_val + stride, -1, i, state, (op + 1, p))
                            else:
                                close_pen = _DEPTH_CONTRA_COST if shape == _SHAPE_OPEN else 0
                                tie_pen = (1 if shape == _SHAPE_NEUTRAL else 0) + (3 if crossed_nl[i] else 0)
                                relax(i + 1, 0, c_val + close_pen * stride + tie_pen, -1, i, state, (op + 1, p))

                    if c7 < inf:
                        op = cur_open[7]
                        if not is_reopen and p - op > 1:
                            close_pen = _DEPTH_CONTRA_COST if shape == _SHAPE_OPEN else 0
                            tie_pen = (1 if shape == _SHAPE_NEUTRAL else 0) + (3 if crossed_nl[i] else 0)
                            relax(i + 1, 0, c7 + close_pen * stride + tie_pen, -1, i, 7, (op + 1, p))

                    for state, c_val, d1_state in ((3, c3, 5), (4, c4, 6)):
                        if c_val >= inf:
                            continue
                        # Close nested quotation (d2 -> d1_nested); never close depth 2 on an opener.
                        if shape != _SHAPE_OPEN:
                            relax(i + 1, d1_state, c_val, cur_open[state], i, state, None)
                        # One mark can close both quotations at the end of a
                        # paragraph (`he cried, "Come back!"`), also after a full
                        # stop when the next paragraph opens with a mark.
                        if (shape == _SHAPE_CLOSE and ends_paragraph(p)
                                and (is_introduced(seg[i - 1])
                                     or (i + 1 < n and (seg[i + 1] in paragraph_starts
                                                        or continues_line_above(seg[i + 1], cur_open[state]))))):
                            # Dearer than half a skip pair, so a normal pair before
                            # `,"--narration` stays cheaper; cheaper than a lost opener.
                            relax(i + 1, 0, c_val + 3 * stride // 2, -1, i, state,
                                  (cur_open[state] + 1, p))

                if unspaced and not keep_whole_lines and costs[n][0] >= stride:
                    # Only a text with a slip needs that cost. Where every mark fits, a
                    # speech may close and another one open in a line (`走。⏎好，"他說，"你⏎留下。"`).
                    # There the cost would add up until it is cheaper to swap the whole page.
                    return pair_segment_by_depth(
                        seg, reopens, stops, paragraph_starts, line_starts, continued_starts,
                        line_reopens, blank_line_paras, keep_whole_lines=True)

                out = []
                idx, st_now = n, 0
                while idx > 0:
                    step = back[idx][st_now]
                    if step is None:
                        break
                    prev_i, prev_s, span = step
                    if span is not None:
                        out.append(span)
                    idx, st_now = prev_i, prev_s
                out.reverse()
                return out

            def pair(positions, reopens, stops, narration, paragraph_starts, line_starts,
                     continued_starts, line_reopens, spacing=spacing, blank_lines=blank_lines):
                """-> straight pairs, reading each mark in `reopens` as a reopening.

                Only an opener-shaped mark may pair across a break in `stops`,
                and no pair crosses a break in `narration`. Precompute the next
                non-reopening mark once; the old inner scan restarted at every
                opener and was quadratic on a straight-quote reprise chain.
                """
                if by_shape and spacing <= 0 and positions:
                    blank_line_paras = (bool(blank_lines)
                                        and len(blank_lines) >= sum(
                                            1 for pos, br in line_starts.items()
                                            if br and pos not in paragraph_starts))
                    pairs = []
                    seg_start = 0
                    ni = bisect_right(narration, positions[0])
                    n_narr = len(narration)
                    for idx in range(1, len(positions)):
                        prev_p, cur_p = positions[idx - 1], positions[idx]
                        while ni < n_narr and narration[ni] <= prev_p:
                            ni += 1
                        if ni < n_narr and narration[ni] < cur_p:
                            pairs.extend(pair_segment_by_depth(
                                positions[seg_start:idx], reopens, stops,
                                paragraph_starts, line_starts, continued_starts, line_reopens,
                                blank_line_paras))
                            seg_start = idx
                    pairs.extend(pair_segment_by_depth(
                        positions[seg_start:], reopens, stops,
                        paragraph_starts, line_starts, continued_starts, line_reopens,
                        blank_line_paras))
                    return pairs

                next_plain = [len(positions)] * len(positions)
                last = len(positions)
                for candidate_index in range(len(positions) - 1, -1, -1):
                    next_plain[candidate_index] = last
                    if positions[candidate_index] not in reopens:
                        last = candidate_index
                pairs, index, nested = [], 0, False
                while index + 1 < len(positions):
                    start = positions[index]
                    if (by_shape and not nested and index + 2 < len(positions) and ends_speech(start)
                            and begins_speech(positions[index + 1])
                            and not has_inner_spaces(start, positions[index + 1])
                            and ends_speech(positions[index + 2]) and can_be_stray(start)):
                        # A stray closing mark before a whole quotation. Pairing
                        # it would swap speech and narration from here on (#3691).
                        index += 1
                        continue
                    candidate_index = next_plain[index]
                    while candidate_index < len(positions) and positions[candidate_index] - start <= 1:
                        candidate_index = next_plain[candidate_index]
                    if candidate_index >= len(positions):
                        index += 1
                        continue
                    end = positions[candidate_index]
                    if not _is_unbroken(narration, start, end):
                        # Every later mark crosses that same break too.
                        index += 1
                        if (index + 1 < len(positions) and _is_closer_shaped(text, end)
                                and not (by_shape and _is_glued_opener_shaped(text, end))
                                and is_opener_shaped(text, positions[index + 1])
                                and text[end + 1:positions[index + 1]].strip()):
                            # This mark closes the speech and the next one opens
                            # another. The text between them is a reporting tag
                            # or narration, not a quotation (#3667).
                            index += 1
                        continue
                    if (not is_opener_shaped(text, start)
                            and not _is_unbroken(stops, start, end)):
                        # A reprise break looks the same after a real opener and
                        # after a stray mark in narration (`a " thing.\n\n"Go,"`).
                        # Only an opener-shaped mark may carry a pair across one;
                        # otherwise the narration up to the next speech is spoken.
                        index += 1
                        continue
                    pairs.append((start + 1, end))
                    # That mark may open a quotation inside this speech instead.
                    nested = is_speech_opener_shaped(text, end)
                    index = candidate_index + 1
                return pairs

            curly = [at for at in get_marks() if text[at] in "“”"]
            claimed = {position for position in positions if curly and _is_claimed_by_curly(
                text, position, get_marks(), curly, closes)}

            # Chinese and Japanese paragraphs begin with ideographic spaces.
            indents = " \t\r\n\u3000" if by_shape else " \t\r\n"
            line_starts = {at: _get_breaks_before(text, at, indents)[1] for at in positions}

            def count_failures(pairs, positions, unit, owned=claimed, line_starts=line_starts):
                """-> {unit: its marks the pairs fail}.

                A mark fails when no pair covers it, unless an unpaired curly
                mark owns it: dropping it is the repair. An owned mark fails
                when a pair covers it. A pair also fails when it closes on a mark
                that begins a reply at the start of a line.
                """
                opens = [start for start, _end in pairs]
                failed = Counter()
                for position in positions:
                    covering = bisect_right(opens, position + 1) - 1
                    covered = covering >= 0 and pairs[covering][1] >= position
                    if covered == (position in owned):
                        failed[unit(position)] += 1
                for _start, end in pairs:
                    if by_shape and line_starts.get(end) and mark_shape(end) == _SHAPE_OPEN:
                        failed[unit(end)] += 1
                return failed

            def get_unit(*readings, blank_lines=blank_lines):
                """-> (mark offset -> its group of paragraphs).

                Paragraphs that a pair of any reading joins form one group, so
                every reading's pairs lie wholly inside one group.
                """
                firsts, lasts = [], []
                for first, last in sorted(
                        (bisect_right(blank_lines, start - 1), bisect_right(blank_lines, end))
                        for reading in readings for start, end in reading):
                    if lasts and first <= lasts[-1]:
                        lasts[-1] = max(lasts[-1], last)
                    elif first < last:
                        firsts.append(first)
                        lasts.append(last)

                def get_group(mark_offset):
                    paragraph = bisect_right(blank_lines, mark_offset)
                    index = bisect_right(firsts, paragraph) - 1
                    return firsts[index] if index >= 0 and paragraph <= lasts[index] else paragraph
                return get_group

            def is_nested_line_term(index, crlf_wrap, positions=positions):
                # Both the term and its speech close on this line. In
                # damaged text require a later opener on the same line,
                # or unrelated lines can look like nesting (#2943, #2944).
                if not 0 < index < len(positions) - 2:
                    return False
                previous, at, inner, outer = positions[index - 1:index + 3]
                if not (is_opener_shaped(text, previous) and is_opener_shaped(text, at)
                        and _is_closer_shaped(text, inner) and _is_closer_shaped(text, outer)
                        and not _LINE_BREAK_RE.search(text, at, outer)):
                    return False
                return crlf_wrap or (index + 3 < len(positions)
                                     and is_opener_shaped(text, positions[index + 3])
                                     and not _LINE_BREAK_RE.search(text, outer, positions[index + 3]))

            paragraphs, paragraph_starts = prepare()
            reopens = paragraph_starts.copy()
            # Each later mark at the start of a line -> where the line above starts.
            line_reopens = {}
            verse = []
            for index, at in enumerate(positions):
                if line_starts[at] and at not in paragraph_starts:
                    crlf_wrap = "\r\n" in line_starts[at]
                    if is_nested_line_term(index, crlf_wrap):
                        verse.clear()
                        continue
                    line_reopens[at] = lines[bisect_right(lines, _get_breaks_before(text, at, indents)[0]) - 1]
                    if crlf_wrap:
                        reopens.add(at)
                    if is_opener_shaped(text, at):
                        verse.append(at)
                        continue
                # Consecutive line openers after an opener and before a
                # mid-line closer keep the middle lines spoken (#2947).
                first = index - len(verse) - 1
                if (len(verse) >= 2 and first >= 0 and _is_closer_shaped(text, at)
                        and (is_opener_shaped(text, positions[first])
                             or (by_shape and first >= 2 and is_opener_shaped(text, positions[first - 2])
                                 and not _LINE_BREAK_RE.search(text, positions[first - 2], positions[first])
                                 and bool(text[positions[first] + 1:verse[0]].strip())
                                 and not _LINE_BREAK_RE.search(
                                     text, positions[first] + 1,
                                     verse[0] - len(line_starts.get(verse[0], "")))))):
                    reopens.update(verse)
                verse.clear()
            crlf = [found.start() for found in re.finditer("\r\n", text)]
            reopened = re.compile("[ \t\r\n]*" + re.escape(opener))
            stops = sorted(blank_lines + crlf)
            pairs = pair(positions, reopens, stops,
                         sorted(runs + [at for at in crlf if not reopened.match(text, at)]),
                         paragraph_starts, line_starts, reopens, line_reopens)
            if release_mixed and claimed:
                for index, (start, end) in enumerate(pairs):
                    if end in claimed and _is_mixed_reprise_close(
                            text, pairs, index, get_marks(), paragraph_starts,
                            corroborated_names):
                        # Save the two turns. Let the normal repairs and the
                        # low-high vote see exactly the original pairs.
                        split_pairs[start, pairs[index + 1][1]] = pairs[index:index + 2]
            if count_failures(pairs, positions, lambda position: 0):
                # #2507 repairs only a paragraph whose marks main cannot all
                # pair, or where an unpaired curly mark owns a straight one.
                # Reopen at line starts outside nested terms and drop owned
                # marks unless they close an earlier speech. Repair only groups of
                # paragraphs where it leaves fewer marks failing, and never
                # where it re-reads a mark of paragraphs main pairs fully.
                kept = [position for position in positions if position not in claimed]
                again = reopens | line_reopens.keys()
                # A mismatched continuation still ends at its own closer
                # even without a nested term before the speech (#2945).
                if claimed:
                    plain = [at for at in positions if at not in paragraph_starts or at in claimed]
                    ends = [end for _start, end in pairs]
                    extra_closers, continued = set(), set()
                    for damaged in claimed:
                        paragraph = bisect_right(blank_lines, damaged)
                        index = bisect_left(plain, damaged)
                        if not paragraph or not index:
                            continue
                        boundary, after = paragraphs[paragraph - 1]
                        tail = plain[index - 1]
                        if (tail >= boundary or tail in claimed or not is_opener_shaped(text, tail)
                                or _has_break_between(runs, tail, boundary)):
                            continue
                        last = bisect_left(ends, tail) - 1
                        if last >= 0 and line_starts[ends[last]]:
                            continue
                        if damaged == after and not text.startswith("”", after + 1):
                            extra_closers.add(get_marks()[bisect_right(get_marks(), damaged)])
                        elif (text.startswith("“", after) and _is_closer_shaped(text, damaged)
                              and get_marks()[bisect_left(get_marks(), damaged) - 1] == after):
                            extra_closers.add(damaged)
                            continued.add(boundary)
                    if extra_closers:
                        kept = sorted(kept + list(extra_closers))
                        runs = [at for at in runs if at not in continued]
                repaired = pair(kept, again, stops, runs, paragraph_starts, line_starts, reopens, line_reopens)
                unit, own_unit = get_unit(pairs, repaired), get_unit(pairs)
                failing = count_failures(pairs, positions, unit)
                left = count_failures(repaired, kept, unit, owned=())
                own = count_failures(pairs, positions, own_unit)
                sound = {unit(at) for at in again - reopens if not own[own_unit(at)]}
                fixed = {group for group, count in failing.items()
                         if left[group] < count and group not in sound}
                pairs = sorted(
                    [found for found in pairs if unit(found[0] - 1) not in fixed]
                    + [found for found in repaired if unit(found[0] - 1) in fixed])
            spans.extend(pairs)
        else:
            # One rule for every pair, short or long: a blank line inside it
            # must be followed by the same mark and nothing else. A long speech
            # is fine (#1533, 9 of Dorian Gray's speeches run past 2,000
            # characters), and so is a speech whose paragraphs each re-open the
            # quotation. A break followed by narration is a separate speech, so
            # a pair reaching across it has swallowed narration - and its length
            # says nothing about that, which is why no pair is exempt. A
            # rejected pair advances to the next opener, as the old bounded
            # regex did.
            def next_any_opener(search_from, opener=opener):
                candidate = text.find(opener, search_from)
                while candidate != -1 and (
                        candidate in closes or candidate in inches):
                    candidate = text.find(opener, candidate + 1)
                return candidate

            def next_opener(search_from):
                candidate = next_any_opener(search_from)
                while candidate != -1 and (candidate in shared or candidate in used_de):
                    candidate = next_any_opener(candidate + 1)
                return candidate

            def next_closer(search_from, opener=opener, closer=closer):
                """-> the next closer offset that neither opens English nor is an inch mark, or -1.

                A mark the role classifier calls an English opener (`opens`,
                populated only for `“`) is skipped. Number-preceded inch marks
                are skipped via `is_inch_mark`, which shares
                `classify_german_high_marks` for German low-high (`„…“`, #2357).
                """
                candidate = text.find(closer, search_from)
                while candidate != -1 and (
                        candidate in opens
                        or is_inch_mark(text, candidate, closer, True,
                                        opener=opener)):
                    candidate = text.find(closer, candidate + 1)
                return candidate

            position = next_opener(0)
            end, bad_breaks, unclosed = 0, None, None
            while position != -1:
                # Rejected openers can share one distant closer. Cache that
                # forward search and inspect offsets without copying every
                # remaining interior substring.
                if end <= position:
                    end = next_closer(position + 1)
                if end == -1:
                    break
                if (opener == "„" and closer == "”"
                        and _has_non_inch_high_mark(text, position + 1, end,
                                                    inches)):
                    # A `“` that the shared classifier does not call an inch
                    # mark before this `”` means the mark belongs to English
                    # or German speech, not to a Polish low-high pair. An inch
                    # mark is measurement text and never a delimiter, so it
                    # does not cancel the pair (#2463 L6).
                    position = next_opener(position + 1)
                    continue
                if bad_breaks is None:
                    bad_breaks = narration_breaks(opener)
                if position + 1 < end and _is_unbroken(bad_breaks, position, end):
                    if unclosed is None and not _has_only_reopenings(text, position, end):
                        unclosed = _get_unclosed_openers(
                            text, _get_offsets(next_any_opener),
                            _get_offsets(next_closer), bad_breaks, get_marks())
                    # An unclosed opener here always has a later opener: with
                    # none, its closer lies past a narration break.
                    if unclosed and position in unclosed and _LINE_BREAK_RE.search(
                            text, position, next_any_opener(position + 1)):
                        # No closer of its own: main's pair would run across a
                        # line into the next quotation's closer (#2507).
                        position = next_opener(position + 1)
                        continue
                    spans.append((position + 1, end))
                    if opener == "„":
                        used_de.add(position)
                    position = next_opener(end + 1)
                else:
                    position = next_opener(position + 1)
    if used_de and len(spans) >= MIN_CONVENTION_PAIRS:
        votes = list(_get_convention_pairs(spans))
        low_high = [pair for pair in votes if pair[0] - 1 in used_de]
        count = len(low_high)
        others = len(votes) - count
        if len(votes) >= MIN_CONVENTION_PAIRS and count < others:
            # A lone low-high quote in a book whose dialogue uses another mark
            # is usually a sign, foreign term or title — not speech. Surface it
            # as other speech instead of giving it a character voice.
            # Drop its nested quotes with it. Keep the raw delimiters
            # inside other speeches for get_other_speech_spans.
            def is_excluded(pair):
                index = bisect_right(low_high, pair) - 1
                return index >= 0 and pair[1] <= low_high[index][1]

            spans = [pair for pair in spans if not is_excluded(pair)]
    if split_pairs:
        # Only split a range that actually swallowed this report (#3092).
        return [part for pair in spans for part in split_pairs.get(pair, (pair,))]
    return spans


def _count_convention_pairs(text):
    """Give each outer speech one vote in detection and the weak dash veto."""
    return sum(1 for _ in _get_convention_pairs(_paired_spans(text, release_mixed=False, by_shape=False)))


def detect_convention(text):
    """-> the name of the dialogue convention this text uses, or None.

    Counted rather than guessed: whichever marker actually carries the
    dialogue wins, and a book that uses none returns None so the caller can
    say "cannot tell" instead of returning an empty map that reads as "no
    dialogue".
    """
    counts = {
        "paired_quotes": _count_convention_pairs(text),
        "dash_lines": count_dash_lines(text),
        "label_lines": len(LABEL_LINE.findall(text)),
    }
    best = max(counts, key=counts.get)
    if counts[best] < MIN_CONVENTION_PAIRS:
        return None
    return best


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


def _dash_tag_clause_end(text, start, limit, *, quote=False):
    """-> (end, delimiter) for the tag clause beginning at `start`.

    The clause ends at the first comma, period, `!`, `?`, ellipsis, semicolon
    or dash after the verb and its subject (#2329 review finding 1). A period
    inside a single-letter abbreviation (`M. Homais`) is not a boundary.
    """
    index = start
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
            before = index - 1
            while before >= start and text[before] in HORIZONTAL_SPACE:
                before -= 1
            word_end = before
            while before >= start and text[before].isalpha():
                before -= 1
            word = text[before + 1:word_end + 1]
            if len(word) == 1 and word.isupper():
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
    for index in range(min(len(words), 4)):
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


def _dash_tag_candidate(text, pos, limit, introducer, *, after_quote_close=False, after_quote=None):
    """Could a reporting-verb tag start at `pos`?

    A comma is only a break candidate when a listed verb follows within the
    subject limit; ordinary commas inside speech are not breaks. A dash is
    always a candidate (#1216), because it can introduce a turn with no tag.
    `!`, `?` and an ellipsis are candidates only before a lower-case verb
    (optionally behind one clitic, or a subject pronoun right after a closing
    quote mark such as `“Never again…” she replied.`).
    """
    clause_end, _delimiter = _dash_tag_clause_end(text, pos, limit)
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
        return (after_quote_close and index == 1 and len(words) == 2
                and _dash_preverb_is_subject([words[0].group()]))
    return True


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
    clause_end, _delimiter = _dash_tag_clause_end(text, pos, limit)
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
    # A subjectless French-only incise before the first tag keeps the line
    # routed even after a later tag splits it (#2442): the later tag vouches
    # for its own clause, not for the incise.
    pending_french_incise = False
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
        if sep in _DASH_TAG_INTRODUCERS or sep == "...":
            quote_end = after
            while quote_end < limit and text[quote_end] in _DASH_CLOSE_QUOTES:
                quote_end += 1
            if quote_end > after:
                after_quote = quote_end
                while after_quote < limit and text[after_quote] in HORIZONTAL_SPACE:
                    after_quote += 1
                if after_quote < limit and get_dash_mark_length(text, after_quote):
                    scan = after_quote
                    continue
                if (after_quote > quote_end and after_quote < limit
                        and text[after_quote].islower()
                        and _dash_tag_clause_end(text, after_quote, limit)[1] != ","):
                    close_end = quote_end
                    after = after_quote
                    after_quote_close = True
            elif (match.start() in quote_stops
                  and _dash_tag_clause_end(text, after, limit)[1] != ","):
                after_quote_close = True
        after_quote = quote_gaps.get(match.start()) if quote_gaps else None
        if not _dash_tag_candidate(text, after, limit, sep, after_quote_close=after_quote_close,
                                   after_quote=after_quote):
            # An ordinary comma is punctuation inside speech, and `!`/`?`/
            # ellipsis is speech punctuation unless a lower-case reporting
            # verb follows (#2329 finding 3). A dash with no tag is the
            # interior-dash ambiguity already tracked by #1216.
            if sep in _DASH_SEPS:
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
                    pending_french_incise = True
            scan = match.end()
            continue
        close_unverified(match.start())
        if not split_any and pending_french_incise:
            unverified = True
        split_any = True
        pending_unverified = False
        parts.append(("SPOKEN", speech_start, speech_end))
        clause_end, delimiter = _dash_tag_clause_end(text, after, limit)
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
    for a, b in spans:
        place = _INNER_QUOTE if masked[:a].strip(HORIZONTAL_SPACE) else _FIRST_QUOTE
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


def _is_clause_behind_speech(line, start, end, clause):
    """Recognize a clause after a later quotation that has no quoted subject."""
    if not clause[:1].isalpha() or _DASH_MARK_RE.search(clause) or _DASH_WORK_TITLE_LEAD.search(clause):
        return False
    inner = get_inner_stop(line, start, end)
    return (inner in tuple(".,!?…")
            or is_quote_reporting_tag(clause, quote_stopped=inner in tuple(".,!?…")))


def get_dash_line_reading(text, start, end):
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
                    if _DASH_QUOTED_SUBJECT_PREDICATE.match(rest):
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


def split_dash_line(text, start, end):
    """Split one dash-opened line body into (parts, ambiguous).

    `text[start:end]` is the content after the opening dash of a single line.
    Returns `(parts, ambiguous)` where `parts` is a list of
    `(type, span_start, span_end)` offsets ("SPOKEN" or "NARRATOR") and
    `ambiguous` is True iff any interior break on the line lacked
    reporting-verb tag evidence. Single shared rule for `dialogue_spans` and
    `pass_quality` (#2329).
    """
    parts, ambiguous, _break, _ranges, _quotes = get_dash_line_reading(text, start, end)
    return parts, ambiguous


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
        _parts, ambiguous, first_break, tails, _quotes = get_dash_line_reading(
            text, match.start(1), match.end(1))
        if not ambiguous:
            continue
        if tails:
            ranges.extend(tails)
        elif first_break is not None:
            ranges.append((first_break[1], match.end(1)))
    return ranges


def _dash_line_spans(text, convention=None, weak_dash=None):
    return [
        (start, end)
        for match in iter_dash_lines(text, convention, weak_dash)
        for kind, start, end in split_dash_line(text, match.start(1), match.end(1))[0]
        if kind == "SPOKEN"
    ]


def spoken_spans(text, convention=None, weak_dash=None, *, strip_edges=True, speaker_names=None):
    """-> sorted, non-overlapping (start, end) offsets of spoken text.

    `weak_dash` is the whole-book `--` decision for a chunk that cannot see
    its book (`mark_entries`, `split_into_chunk_records` pass it); when unset,
    `iter_dash_lines` asks `text` itself.

    `strip_edges=False` keeps the raw pair bounds, including the whitespace
    just inside a delimiter. Callers that protect a quotation from a cut or
    prove a source pair need those bounds; the default is the speakable text
    `analyze_outer_quote_regions` emits (#2470).
    """
    if convention is None:
        convention = detect_convention(text)
    if convention is None:
        return []
    if convention == "paired_quotes":
        if not strip_edges:
            # Chunk cuts, saved checkpoints and preflight read the raw bounds.
            spans = _paired_spans(text, speaker_names=speaker_names, by_shape=False)
        else:
            spans = (_paired_spans(text, speaker_names=speaker_names)
                     if speaker_names else _paired_spans(text))
    elif convention == "dash_lines":
        spans = _dash_line_spans(text, convention, weak_dash)
    elif convention == "label_lines":
        spans = [(m.start(2), m.end(2)) for m in LABEL_LINE.finditer(text)]
    else:
        raise ValueError(f"Unknown dialogue convention: {convention!r}")
    validate_spoken_spans(spans, text)
    spans.sort()
    merged = _merge_sorted_ranges(spans)
    if convention == "paired_quotes" and strip_edges:
        # Speakable spans omit the whitespace just inside a delimiter, the
        # same characters `analyze_outer_quote_regions` leaves out of its
        # region text (#2470). Trim AFTER the merge so an overlap the raw
        # pair bounds already joined is not split into two spans; callers
        # that need the raw bounds pass `strip_edges=False`.
        trimmed = []
        for start, end in merged:
            start, end = _content_span(text, start, end)
            if start < end:  # a whitespace-only body has no words to speak
                trimmed.append((start, end))
        merged = trimmed
    return merged


def _merge_sorted_ranges(ranges):
    """-> sorted `(start, end)` ranges with every touching or overlapping run joined."""
    merged = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _unclosed_opener_spans(text, pairs, inside_primary):
    """-> [(start, end)] for every unclosed opener, empty bodies included.

    The range runs from just after the mark to the end of its paragraph. A body
    of nothing but whitespace is still returned here, so that the one place
    that knows which openers are unclosed is also the place mark_entries asks
    about a line straddling such a mark. get_other_speech_spans drops those
    ranges because they are not speech.

    `inside_primary(start, end)` is the caller's membership test against the
    merged primary pairs, so the pairs are merged once per call (#2420).
    """
    # An opening mark with no partner: speech to the end of its paragraph.
    # Membership is one bisect into the merged pairs, not a scan of all of
    # them per opener, which made well-formed books quadratic. The mark that
    # CLOSES a real pair is skipped: `“` closes `„…“`, so without this every
    # German speech ended in a phantom "unclosed opener".
    # A “ that closes a „ is no opener either, even when that pair was refused
    # (#3692). One that begins a paragraph still opens a speech.
    closed = {stop for _begin, stop in pairs} | {
        at for at in _ambiguous_mark_roles(text)[0] if text[_paragraph_start(text, at):at].strip()}
    spans = []
    # Openers are ordered: reuse this paragraph's end, including the absence
    # of another break, as _paired_spans does.
    for opener, closer in UNCLOSED_OPENERS.items():
        paragraph_break = None
        for match in re.finditer(re.escape(opener), text):
            start = match.start() + 1
            if text.startswith(closer, start):  # “” is closed, just empty
                continue
            if match.start() in closed:
                continue
            if inside_primary(start, start):
                continue
            if paragraph_break is None or 0 <= paragraph_break < start:
                paragraph_break = _next_blank_line(text, start)
            spans.append((start, len(text) if paragraph_break == -1 else paragraph_break))
    return spans


# The #2399 note shape has its OWN constants (#2447 gate 1 nit 2), not the
# dash-attribution ones: the two questions ("is this a signature line?" and
# "is this an inner note?") happen to share a shape today, but a dash tweak
# must not silently change which chevron bodies surface as notes.
_NOTE_SENTENCE_END = ".!?…。！？"
_NOTE_PARTICLES = frozenset(
    ("de", "van", "von", "der", "den", "da", "di", "du", "la", "le", "del",
     "della", "dos", "das", "of", "bin", "ibn", "al", "el", "y", "e"))
_NOTE_MAX_WORDS = 5


def _is_note_fragment(content):
    """-> True when a chevron pair's body reads as an inner note, not a sentence.

    A note consumed by the primary-delimiter guard (`«odd»`, `«Hallo»`,
    `«The Times»`) is a single word or a short title-shaped phrase, with no
    sentence-final punctuation. Narration that merely lies between two
    reversed speeches (`He walked over.`, `Two words`) has a sentence shape
    or a lowercase non-title word and stays unflagged (#2399). A one-word
    body must contain a letter: `«42»` is not a note (#2447 gate 1 nit 1).
    """
    body = content.strip()
    if not body or body[-1] in _NOTE_SENTENCE_END:
        return False
    words = body.split()
    if not 1 <= len(words) <= _NOTE_MAX_WORDS:
        return False
    if len(words) == 1:
        return any(char.isalpha() for char in body)
    return all(word in _NOTE_PARTICLES or word[0].isupper()
               for word in words)


# Adjacent primary marks rule out inner primary quotes. Secondary marks,
# vertical brackets, ornamental quotes, measurements and markup also veto.
_SECONDARY_MARKS = "".join(op + cl for _, op, cl, _ in _OTHER_PAIRED_SPECS)
_CONTINUATION_BREAK = lazy_compile(
    rf"['{re.escape(_SECONDARY_MARKS)}＇`′″‵‶<>:：]|&(?:lt|gt|quot);")


def _has_quote_punctuation(text):
    return any(unicodedata.category(char) in {"Pi", "Pf", "Ps", "Pe"}
               or "QUOTATION MARK" in unicodedata.name(char, "") for char in text)


_DROPPED_G_PARTICIPLES = frozenset((
    "achin agreein aimin answerin appearin arguin armin askin assistin attackin "
    "attendin avoidin awakenin backin bailin bakin bannin bargainin barkin bashin "
    "bathin battlin beamin bearin beatin becomin beggin beginnin bein believin "
    "belongin bendin bettin bindin bitin blamin blastin bleedin blessin blinkin "
    "blockin bloomin blowin bluffin blushin boardin boastin boilin borin borrowin "
    "bossin botherin bouncin bowin bowlin braggin breakin breathin breedin brewin "
    "bringin brushin bubblin bucklin budgin buildin bumpin burnin burstin buryin "
    "bustin buyin callin campin cannin capturin carin carryin carvin cashin "
    "castin catchin changin chantin chargin charmin chasin chatterin cheatin "
    "checkin cheerin chewin chillin chokin choosin choppin chucklin churnin "
    "claimin clampin clappin clashin cleanin clearin clickin climbin clingin "
    "clippin cloggin closin clownin clutchin coastin coilin coinin combin comin "
    "commandin complainin confessin confidin considerin containin continuin "
    "cookin coolin copin copyin costin coughin countin courtin coverin cowerin "
    "crackin crammin crashin crawlin creakin creamin creepin crossin crouchin "
    "crowin crownin crumblin crunchin crushin cryin cuddlin curin cussin cuttin "
    "dancin darin darkenin dartin dashin datin dealin deceivin decidin deepenin "
    "defendin deliverin demandin dependin deservin detainin differin diggin "
    "dinin disappearin discoverin discussin ditchin dividin divin dodgin doin "
    "doublin doubtin draggin drainin drawin dreadin dreamin dressin driftin "
    "drillin drinkin drippin drivin droolin droppin drownin drummin dryin duckin "
    "dumpin dwellin dyin earnin eatin endin endurin enterin entertainin escapin "
    "excitin existin expectin explainin explorin extendin facin fadin failin "
    "faintin fallin farmin fastenin favorin fearin feedin feelin fetchin fiddlin "
    "fightin figurin filin fillin findin finishin firin fishin fittin fixin "
    "flailin flamin flappin flashin flatterin fleein flinchin flingin flippin "
    "flirtin floatin floggin floppin flowin flushin flutterin flyin foamin "
    "foldin followin foolin forgettin forgivin framin freein freezin frettin "
    "frightenin frownin fryin fussin gainin gamblin gaspin gatherin gazin gearin "
    "gettin givin glancin glarin gleamin gleanin glidin glimmerin glistenin "
    "glowin gnawin goin grabbin grantin greetin grievin grillin grindin grinnin "
    "grippin groanin groomin groundin growin growlin grumblin gruntin guardin "
    "guessin guidin gulpin gunnin gushin hailin hammerin handin handlin hangin "
    "hankerin happenin harmin hastenin hatchin hatin haulin havin headin healin "
    "hearin heatin helpin hidin hintin hirin hissin hitchin hittin hoardin "
    "holdin honorin hopin hoppin hostin hoverin howlin huddlin huffin huggin "
    "hummin huntin hurryin hurtin hushin hustlin ignorin imaginin informin "
    "insistin intendin invadin invitin itchin jabbin jailin jammin jeerin joggin "
    "joinin jokin judgin jugglin jumpin keepin kickin kiddin killin kissin "
    "kneelin knittin knockin knowin laborin laggin landin lastin latchin laughin "
    "layin leadin leakin leanin leapin learnin leavin lendin lettin lickin "
    "liftin lightenin lightin likin limpin lingerin listenin listin livin loadin "
    "loanin lockin loggin longin lookin loomin loosenin losin lovin lowerin "
    "luggin lurkin lyin mailin maintainin makin managin marchin markin marryin "
    "mashin matchin matterin meanin measurin meddlin meetin meltin mendin messin "
    "mindin missin mixin moanin mockin moppin mountin movin muggin mullin "
    "mumblin munchin murderin mutterin naggin nailin namin nappin nearin needin "
    "noddin noticin observin obtainin offerin openin orderin owin ownin pacin "
    "packin paddlin paintin pantin parkin partin passin patchin pawin payin "
    "peekin peelin peepin peerin performin persistin pettin pickin pilin pinchin "
    "pinnin pitchin placin plannin plantin playin pleadin ploddin plottin plowin "
    "pluckin pluggin plungin pointin pokin ponderin poppin postin poundin pourin "
    "poutin praisin prayin preachin pressin pretendin printin promisin protectin "
    "protestin provin providin prowlin pryin pullin pumpin punchin punishin "
    "pushin puttin quibblin quittin quiverin racin rainin ramblin rammin rangin "
    "rantin rappin rattlin reachin reactin readin reapin receivin recoverin "
    "regrettin relyin remainin rememberin rentin repeatin replyin reportin "
    "requestin resistin restin restorin retainin returnin reviewin rhymin ridin "
    "riggin ringin rippin risin riskin roamin roarin roastin robbin rockin "
    "rollin rootin rottin rowin rubbin ruinin runnin rushin rustin rustlin "
    "saddlin sailin savin sawin sayin scannin scarin scatterin schoolin scoldin "
    "scorin scornin scoutin scowlin scramblin scrapin scratchin screamin screwin "
    "scribblin scrollin scrubbin sealin searchin seatin securin seein seekin "
    "seemin seepin sellin sendin servin settin settlin sewin shakin shamin "
    "shapin sharin shatterin shavin sheddin shieldin shiftin shinin shippin "
    "shiverin shockin shootin shoppin shoutin shovin showin shreddin shrinkin "
    "shruggin shunnin shuttin sighin singin sinkin sinnin sippin sittin skatin "
    "sketchin skimmin skinnin skippin slammin slappin slashin slayin sleepin "
    "slidin slippin slitherin sloppin slouchin slowin sluggin slumpin smashin "
    "smearin smellin smilin smirkin smokin smotherin smugglin snaggin snappin "
    "snatchin sneakin sneerin sniffin snorin snortin snowin snubbin soarin "
    "sobbin softenin soilin sortin soundin sowin sparklin speakin speedin "
    "spellin spendin spillin spinnin spittin splashin splittin spoilin spookin "
    "spottin sprawlin sprayin spreadin springin sprinklin sprintin spyin "
    "squintin stabbin stackin staggerin stainin stalkin stallin stammerin "
    "stampin standin starin startin starvin stayin stealin steamin steerin "
    "stemmin steppin stewin stickin stingin stinkin stirrin stitchin stompin "
    "stoppin storin stormin stowin strainin stranglin strappin strayin streamin "
    "stretchin strikin stringin strippin strollin strugglin strummin struttin "
    "studyin stuffin stumblin stumpin stunnin suckin sufferin suggestin sunnin "
    "supportin supposin sustainin swallowin swarmin swayin swearin sweatin "
    "sweepin swellin swimmin swingin switchin takin talkin tamin tamperin tappin "
    "tastin teachin tearin teasin tellin tendin testin thankin thawin thinkin "
    "thinnin threatenin thrillin throbbin throwin thrustin thumpin thunderin "
    "tickin ticklin tightenin tillin timin tinkerin tippin tirin toastin toilin "
    "tossin touchin towerin towin tracin trackin tradin trailin trainin trampin "
    "trappin trashin travelin treadin treatin tremblin trickin trimmin trippin "
    "trottin troublin trustin tryin tuckin tuggin tumblin turnin twistin "
    "twitchin tyin unpackin untyin usin vanishin venturin viewin visitin votin "
    "vowin wadin waggin wailin waitin wakin walkin wanderin wantin warmin warnin "
    "washin wastin watchin waterin wavin weakenin wearin weatherin weavin weepin "
    "weighin welcomin wettin wheelin whimperin whinin whippin whiskin whisperin "
    "whistlin widenin wieldin willin windin winkin winnin wipin wirin wishin "
    "witherin wobblin wonderin workin worryin woundin wrappin wrestlin wringin "
    "writin yawnin yellin yelpin yieldin zippin zoomin"
).split())
_DROPPED_G_PROGRESSIVE = lazy_compile(
    r"\b(?:(?:[Ii]['’]m|(?:[Ww]e|[Yy]ou)['’]re)[ \t]+[a-z]+in|"
    r"(?:I['’]M|(?:WE|YOU)['’]RE)[ \t]+[A-Z]+IN)['’](?!\w)")


def _is_dropped_g_progressive(match):
    return match.group().split()[1][:-1].lower() in _DROPPED_G_PARTICIPLES
_FRENCH_MODAL = lazy_compile(
    r"(?:je (?:peux|dois|vais)|tu (?:peux|dois|vas)|nous (?:pouvons|devons|allons)|"
    r"vous (?:pouvez|devez|allez))\b", re.IGNORECASE)


def _is_spaced_guillemet_opener(text, pos):
    """A repeated opener after indentation or a reporting lead signals damage."""
    if text[pos + 1] not in HORIZONTAL_SPACE:
        return False
    start = _paragraph_start(text, pos)
    left = pos
    while left > start and text[left - 1].isspace():
        left -= 1
    if left == start:
        return True
    # Bound the reporting lead, even on a long line of stray guillemets.
    lead = text[max(start, pos - 512):pos].rstrip()
    return lead.endswith(":") or _has_reporting_clause(lead)


def _has_foreign_mark(body):
    """Does the body hold a mark that plain speech would not?"""
    # Ignore only the apostrophes accounted for by a contracted progressive.
    punctuation = _DROPPED_G_PROGRESSIVE.sub(
        lambda match: " " if _is_dropped_g_progressive(match) else match.group(),
        body,
    )
    return bool(_CONTINUATION_BREAK.search(punctuation) or DASH_LINE.search(body)
                or _has_quote_punctuation(punctuation))


def _has_only_word_marks(body, paragraphs):
    """Do its apostrophes and colons belong to the words (#3710)?"""
    # pass_quality imports this module for the shared quote and tag rules.
    from pass_quality import get_single_quoted_speech_spans

    # A colon at the end of a paragraph, or after a printed name, introduces
    # what comes next.
    return not (get_single_quoted_speech_spans(body) or LABEL_LINE.search(body)
                or any(_normalize(paragraph).endswith((":", "：")) for paragraph in paragraphs)
                or _has_foreign_mark(re.sub("['’:：]", " ", body)))


def _get_spoken_paragraphs(body):
    return [body[a:b] for a, b in iter_source_paragraph_ranges(body) if _normalize(body[a:b])]


def _is_blank_or_tag(tail):
    return not tail.strip() or is_quote_reporting_tag(tail)


def _get_unreopened_spans(text, primary_delimiters, inside_primary):
    """Find paragraph-bound pairs for the row check in mark_entries (#3048).

    A pair may hold whole primary pairs. The row check decides whether they
    are quotations inside the speech (#3692).
    """
    guillemet_opener = get_guillemet_direction(text)[0]
    marks = [match.start() for match in _PAIRED_MARK_RE.finditer(text)]
    loose = [index for index, at in enumerate(marks) if at not in primary_delimiters]
    for first, last in pairwise(loose):
        start, end = marks[first], marks[last]
        prior = marks[first - 1] if first else None
        if text[start] in ("«", "»") and text[start] != guillemet_opener:
            continue
        if text[end] not in _closer_marks(text[start]) or inside_primary(start, start):
            continue
        # A repeat opener belongs to the preceding damaged speech. Do not
        # take its last two paragraphs as a new, clean pair.
        if (prior is not None and prior not in primary_delimiters and text[prior] == text[start]
                and (is_speech_opener_shaped(text, prior)
                     or (text[prior] == guillemet_opener and _is_spaced_guillemet_opener(text, prior)))
                and not is_inch_mark(text, prior, text[prior])):
            continue
        gap = BLANK_LINE.search(text, start + 1, end)
        if not gap or not _has_word_character(text, start + 1, gap.start()):
            continue
        if not _has_word_character(text, _paragraph_start(text, end), end):
            continue
        # A reporting tag (#3667) or another whole speech (#3692) may follow
        # the closing mark. Any other text there still refuses the pair.
        stop = _paragraph_end(text, end)
        if last + 1 < len(marks) and marks[last + 1] in primary_delimiters:
            stop = min(stop, marks[last + 1])
        if text[_paragraph_start(text, start):start].strip() or not _is_blank_or_tag(text[end + 1:stop]):
            continue
        body = text[start + 1:end]
        if text[end] in '"＂“”' and is_number_char(body.rstrip()[-1]):
            continue
        body = _PAIRED_MARK_RE.sub(" ", body)
        if last > first + 1 or _has_foreign_mark(body):
            paragraphs = _get_spoken_paragraphs(body)
            if _has_one_short_middle(paragraphs) or not _has_only_word_marks(body, paragraphs):
                continue
        yield start + 1, end


_GERMAN_INDEFINITE = r"(?:niemand|(?:irgend)?jemand|irgendwer|(?:kein|jed)(?:er|es|e)|alle)"
_GERMAN_INDEFINITE_SUBJECT_TAG = lazy_compile(
    rf"({_GERMAN_INDEFINITE})((?:\s+\S+)*?)\s+((?:{_GERMAN_REPORTING_VERBS})\b.*)",
    re.IGNORECASE,
)
_GERMAN_INDEFINITE_VERB_TAG = lazy_compile(
    rf"(?:{_GERMAN_REPORTING_VERBS})\s+{_GERMAN_INDEFINITE}",
    re.IGNORECASE,
)
_GERMAN_SURNAME_ATTACHED = lazy_compile(
    rf"[\w\-‐‑‒–—−'’{_LABEL_COMBINING_MARKS}]"
)
# Structured noble and compound surname prefixes after a German indefinite.
# Bare German articles (der/die/das/den/dem) and German prepositional phrases
# (von der/von dem/von den/vom, zu der/zu dem/zu den) stay excluded so
# "Jemand von der Polizei rief." and "rief Jemand den Namen." stay unresolved.
_GERMAN_SURNAME_PREFIXES = frozenset((
    ("von", "und", "zu"),
    ("van", "der"), ("van", "den"), ("van", "de"), ("van", "'t"), ("van", "’t"),
    ("de", "la"), ("de", "le"), ("de", "las"), ("de", "los"),
)) | frozenset(
    (particle,) for particle in (
        (_DASH_ATTRIBUTION_PARTICLES - {"der", "den", "das"})
        | frozenset("zu zum zur des ter ten af".split())
    )
)
_GERMAN_SURNAME_HEAD = lazy_compile(r"(?:[a-z]+['’])?([^\W\d_])")
_REPORTING_TITLE_ABBREVS = frozenset(
    title.removesuffix(".").lower() for title in _REPLY_HONORIFICS if title.endswith(".")
) | frozenset("frl st gen sgt mag ing dipl mlle srta dokt".split())
_REPORTING_TITLE_QUALIFIER_WORDS = (
    "med|phil|jur|iur|rer|nat|pol|oec|theol|sc|sci|dent|techn|vet|hum|pharm|"
    "medic|agr|soc|univ|habil|mult|ing|dipl|mag|dr|prof|math|phys|chem|biol|"
    "hist|lit|litt|art|mus|psych|paed|päd|soz|econ|arch|hon|em|cand|lic|jr|sr|"
    "ret|publ|utr|lett"
)
_TITLE_HORIZONTAL_SPACE = r"[^\S\r\n\v\f\x1c-\x1f\x85\u2028\u2029]"
# Consume dotted academic qualifiers and initials together, only after a title.
# Unicode horizontal spaces (including thin spaces) and hyphens inside degrees
# or initials (Dr.-Ing., M.-L.) are allowed; a line break ends the title span.
_REPORTING_TITLE_QUALIFIERS = lazy_compile(
    rf"(?:(?:{_TITLE_HORIZONTAL_SPACE}*|[-‐‑])"
    rf"(?:ès{_TITLE_HORIZONTAL_SPACE}+)?"
    rf"(?:(?:{_REPORTING_TITLE_QUALIFIER_WORDS})\."
    rf"|[^\W\d_][{_LABEL_COMBINING_MARKS}]*\.))+",
    re.IGNORECASE,
)


def _is_reporting_title_clause(clause, delimiter):
    """Did this clause end at a title abbreviation that belongs to the next clause?"""
    if delimiter != ".":
        return False
    tokens = _dash_tag_tokens(clause, 0, len(clause))
    if not tokens or tokens[-1].end() != len(clause) - 1:
        return False
    last = tokens[-1].group()
    return last[0].isupper() and last.lower() in _REPORTING_TITLE_ABBREVS


def _has_german_surname_continuation(rest, *, complete=False):
    """Look for a capitalized head, possibly after a structured surname prefix."""
    if _GERMAN_SURNAME_ATTACHED.match(rest):
        return True
    words = rest.split()
    prefix_len = 0
    for length in (3, 2, 1):
        if tuple(words[:length]) in _GERMAN_SURNAME_PREFIXES:
            prefix_len = length
            break
    tail = words[prefix_len:]
    if not tail:
        return False
    for word in (tail if complete else tail[:1]):
        head = _GERMAN_SURNAME_HEAD.match(word)
        if not head or not head[1].isupper():
            return False
    return True


def _resolve_german_indefinite_clause(clause, *, titled):
    """Validate German indefinite subjects and return the clause for shared tag checks."""
    # A particle chain can put the verb beyond the shared four-word search, so
    # collapse a validated compound subject onto its leading token while keeping
    # the entire predicate for the shared reporting-tag checks.
    subject = _GERMAN_INDEFINITE_SUBJECT_TAG.match(clause)
    if subject:
        if subject[2]:
            if not _has_german_surname_continuation(subject[2], complete=True):
                return None
            return f"{subject[1]} {subject[3]}"
        return clause if titled else None
    inverted = _GERMAN_INDEFINITE_VERB_TAG.match(clause)
    if inverted and not _has_german_surname_continuation(clause[inverted.end():]):
        return None
    return clause


def _has_reporting_clause(text):
    """A row can contain action and a separate tag in either order."""
    text = unicodedata.normalize(
        "NFC", map_word_boundaries_to_spaces(remove_silent_word_characters(text))
    )
    start = 0
    titled = False
    while start < len(text):
        end, delimiter = _dash_tag_clause_end(text, start, len(text), quote=True)
        clause = _resolve_german_indefinite_clause(text[start:end].strip(), titled=titled)
        if clause is None:
            titled = False
            start = end
            continue
        if is_quote_reporting_tag(clause, inside_speech=True):
            return True
        # For a prepositional complement, check the predicate on its own
        # too. The shared reader distinguishes "ha dicho con firmeza"
        # from "ha dicho la verdad" when the verb leads the clause.
        words = _dash_tag_tokens(clause, 0, len(clause))
        verb = _dash_tag_verb(words)
        if (verb and verb[0] and verb[1] < len(words)
                and words[verb[1]].group().lower() in _DASH_IMPERATIVE_OBJECT_PREPOSITIONS
                and _dash_preverb_is_subject([word.group() for word in words[:verb[0]]])
                and not is_quote_reporting_tag(clause[:words[verb[1]].start()])
                and is_quote_reporting_tag(clause[words[verb[0]].start():])):
            return True
        titled = _is_reporting_title_clause(clause, delimiter)
        qualifiers = _REPORTING_TITLE_QUALIFIERS.match(text, end) if titled else None
        start = qualifiers.end() if qualifiers else end
    return False


def _is_plain_speech_row(text):
    """Require a single clause with evidence beyond a missing reporting tag."""
    from pass_quality import _SUBJECT_MODAL_RE

    end, _ = _dash_tag_clause_end(text, 0, len(text), quote=True)
    tokens = _dash_tag_tokens(text, 0, end)
    if end != len(text) or len(tokens) < 3 or _dash_tag_verb(tokens):
        return False
    dropped_g = _DROPPED_G_PROGRESSIVE.match(text)
    if (dropped_g and _is_dropped_g_progressive(dropped_g)) or _FRENCH_MODAL.match(text):
        # The tag reader only searches the first four words for a verb.
        return not any(_dash_tabled_tag_word(tokens, i) for i in range(4, len(tokens)))
    # A pronoun alone can also be an article in another language.
    return (tokens[0].group().lower() in _DASH_OTHER_PERSON
            and bool(_SUBJECT_MODAL_RE.match(text[tokens[1].start():])))


# A reporting line is short. Of the 391 collected in the reviews of #3532, the
# longest clause has 38 columns and the longest line 51. A wide character is two.
_REPORTING_CLAUSE_COLUMNS = 40
_REPORTING_LINE_COLUMNS = 60


_KANA_OR_HANGUL = lazy_compile(r"[\u3040-\u30ff\uac00-\ud7af]")


def _is_short_line(paragraph, wide):
    """Is this paragraph short enough to be nothing but a reporting line?"""
    def get_columns(text):
        return sum(wide if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)

    line = unicodedata.normalize("NFC", _normalize(paragraph))
    if get_columns(line) >= _REPORTING_LINE_COLUMNS:
        return False
    start = 0
    while start < len(line):
        end, _ = _dash_tag_clause_end(line, start, len(line), quote=True)
        if get_columns(line[start:end]) >= _REPORTING_CLAUSE_COLUMNS:
            return False
        start = end
    return True


def _has_one_short_middle(paragraphs, wide=None):
    """Is this one short line between two paragraphs?

    Two quotes that lost the marks around a short report look the same as one
    speech of three paragraphs. The marks and the voice cannot settle that shape.
    """
    if len(paragraphs) != 3:
        return False
    if wide is None:
        wide = 2 if _KANA_OR_HANGUL.search("".join(paragraphs)) else 3
    return _is_short_line(paragraphs[1], wide)


# Below this many words on either side, a book cannot say how its speech or its
# narration reads. Measured on 1,572 cases from public-domain books.
_MIN_VOICE_WORDS = 1000
_VOICE_WORD = lazy_compile(r"[^\W\d_]+")


def _get_voice_words(text):
    """-> the words of the text, in pairs of characters where a script has no word spaces."""
    for word in _VOICE_WORD.findall(unicodedata.normalize("NFC", _normalize(text)).casefold()):
        if unicodedata.east_asian_width(word[0]) in "WF":
            yield from (word[at:at + 2] for at in range(max(1, len(word) - 1)))
        else:
            yield word


def _count_voice_words(text, spoken, unknown):
    """-> (words the book quotes, words it tells), leaving out the ranges in `unknown`."""
    said, told = Counter(), Counter()
    for start, end in spoken:
        said.update(_get_voice_words(text[start:end]))
    at = 0
    for start, end in [*_merge_sorted_ranges(sorted([*spoken, *unknown])), (len(text), len(text))]:
        told.update(_get_voice_words(text[at:start]))
        at = end
    return said, told


def _reads_as_narration(paragraphs, said, told):
    """Are these paragraphs more like the book's narration than its speech?"""
    totals = said.total(), told.total()
    if min(totals) < _MIN_VOICE_WORDS:
        return False
    size = len(said.keys() | told.keys())
    odds = sum(math.log((said[word] + 1) / (totals[0] + size)) - math.log((told[word] + 1) / (totals[1] + size))
               for paragraph in paragraphs for word in _get_voice_words(paragraph)
               if word in said or word in told)
    return odds < 0


def _names_speaker(text, speaker):
    """Does the text name the character who would say it?"""
    # pass_quality imports this module for the shared quote and tag rules.
    from pass_quality import NAME_ATTESTATION_UNATTESTED, get_name_attestation_verdict

    text, speaker = (unicodedata.normalize("NFC", value) for value in (text, speaker))
    # One mention in a script without capitals is "unverifiable", not absent.
    return get_name_attestation_verdict(speaker, text, 1) != NAME_ATTESTATION_UNATTESTED


def _get_lexical_speech_ranges(text, normalized_source, raw_offsets, quoted):
    """Locate consecutive spoken regions without guessing across missing text."""
    # pass_quality imports this module for the shared quote and tag rules.
    from pass_quality import analyze_outer_quote_regions

    cursor = 0
    start = None
    for region in analyze_outer_quote_regions(text)["regions"]:
        needle = _normalize(region["text"])
        if not needle:
            continue
        # Normalization retains guillemets. The lexical reader leaves
        # delimiters out of region text, including reversed guillemets.
        while cursor < len(normalized_source) and normalized_source[cursor] in " «»":
            if normalized_source[cursor] == needle[0]:
                break
            cursor += 1
        if not normalized_source.startswith(needle, cursor):
            # A printed speaker label (`IVO: "A pebble."`) is stripped from
            # the lexical region text; advance past that label prefix only (#3384).
            if cursor < len(raw_offsets):
                raw_pos = raw_offsets[cursor]
                line_start = text.rfind("\n", 0, raw_pos) + 1
                label_match = LABEL_LINE.match(text, line_start)
                if label_match and label_match.start() <= raw_pos < label_match.start(2):
                    label_norm = _normalize(label_match.group(1) + ":")
                    if normalized_source.startswith(label_norm, cursor):
                        after_label = cursor + len(label_norm)
                        while after_label < len(normalized_source) and normalized_source[after_label] in " «»":
                            if normalized_source[after_label] == needle[0]:
                                break
                            after_label += 1
                        if normalized_source.startswith(needle, after_label):
                            cursor = after_label
        if not normalized_source.startswith(needle, cursor):
            break
        if region["type"] == "SPOKEN" or raw_offsets[cursor] in quoted:
            if start is None:
                start = raw_offsets[cursor]
        elif start is not None:
            yield start, raw_offsets[cursor - 1] + 1
            start = None
        cursor += len(needle)
    if start is not None:
        yield start, raw_offsets[cursor - 1] + 1


def _get_continuation_rows(text, marked, candidates, normalized_source, raw_offsets, spans, other_speech):
    """Require one assigned voice and complete row evidence across the pair.

    The marks balance and the model gave every row to one character, so the
    rows keep that voice (#3532). A row that reports speech or names its own
    speaker is evidence of narration, and the whole pair is then refused.
    """
    candidates = list(candidates)
    if not candidates:
        return
    located = sorted((*row["source_span"], i) for i, row in enumerate(marked)
                     if "source_span" in row)
    starts = [start for start, _end in spans]
    speech = _get_lexical_speech_ranges(text, normalized_source, raw_offsets, frozenset(starts))
    words = None
    spoken_start, spoken_end = 0, 0
    for start, end in candidates:
        first = bisect_left(located, (start,))
        stop = bisect_left(located, (end,))
        if stop - first < 3 or (first and located[first - 1][1] > start):
            continue
        # A sentence split can add a row without adding a paragraph.
        body = text[start:end]
        paragraphs = _get_spoken_paragraphs(body)
        if len(paragraphs) < 3:
            continue
        # Every row must then read as plain speech.
        doubtful = _has_one_short_middle(paragraphs)
        cursor = start
        speaker = marked[located[first][2]].get("speaker")
        # All rows must match this exact label. A reserved label cannot
        # identify a character even when every row has the same spelling.
        if (not isinstance(speaker, str) or not get_speaker_identity_key(speaker)
                or not is_speaker_merge_allowed(speaker, speaker)):
            continue
        for expected, (left, right, index) in enumerate(located[first:stop], located[first][2]):
            row = marked[index]
            if (index != expected or left < cursor or right > end or _normalize(text[cursor:left])
                    or row.get("speaker") != speaker or row.get("type") == "NARRATOR"
                    or any(a <= left or b >= right for a, b in spans[bisect_left(starts, left):bisect_left(starts, right)])
                    or BLANK_LINE.search(text, left, right)
                    or _has_reporting_clause(text[left:right])
                    or (not _is_plain_speech_row(text[left:right])
                        and (doubtful or _names_speaker(text[left:right], speaker)))):
                break
            cursor = right
        else:
            if _normalize(text[cursor:end]):
                continue
            # A mark, a length or a speech right after it adds doubt that only
            # the book's own words can settle.
            if (_has_foreign_mark(body) or (not doubtful and _has_one_short_middle(paragraphs, 2))
                    or not _is_blank_or_tag(text[end + 1:_paragraph_end(text, end)])):
                if words is None:
                    words = _count_voice_words(text, spans, [*other_speech, *candidates])
                if _reads_as_narration(paragraphs[1:-1], *words):
                    continue
            while spoken_end <= start:
                span = next(speech, None)
                if span is None:
                    return
                spoken_start, spoken_end = span
            if spoken_start > located[first][0] or spoken_end < located[stop - 1][1]:
                continue
            yield from range(located[first][2], located[stop - 1][2] + 1)


def _other_speech_spans(text, convention, weak_dash=None, *, by_shape=True):
    """Return other speech, empty openers and optional row-dependent candidates.

    `spans` is what get_other_speech_spans returns. `no_body_opener_spans` are
    the unclosed opener ranges with no paragraph body: not speech, so not
    returned, but mark_entries still tests a line against them so a line that
    straddles such a mark is still "other convention", not narration.
    `weak_dash` is the whole-book `--` decision, as in `spoken_spans`.
    """
    if convention is None:
        return [], [], []
    raw = {} if by_shape else {"by_shape": False}
    pairs = sorted(_paired_spans(text, **raw) if convention == "paired_quotes"
                   else _paired_spans(text, release_mixed=False, **raw))
    merged = _merge_sorted_ranges(pairs)
    starts = [begin for begin, _stop in merged]

    def inside_primary(start, end):
        index = bisect_right(starts, start) - 1
        return index >= 0 and merged[index][1] >= end

    # A delimiter that already opens or closes a primary pair cannot also
    # delimit opposite-direction secondary speech across intervening narration
    # (e.g. `»First.« narration »Second.«`, #2399). A SHORT note consumed by
    # the same ambiguity still surfaces as on main (`»... «odd» ... »`, and
    # German `»Er sagte: «Hallo» und ging.«`), because its body is a note
    # fragment rather than a sentence (#2395 review 1 low 1).
    primary_delimiters = {offset for begin, stop in pairs
                          for offset in (begin - 1, stop)}
    single_guillemet_opener = _chevron_direction(text, "‹", "›")[0]
    spans = []
    for pattern, opener, closer, kind in _OTHER_PAIRED_SPECS:
        if kind == "single_guillemet" and opener != single_guillemet_opener:
            continue
        for match in pattern.finditer(text):
            start, end = match.start(1), match.end(1)
            if kind == "double_guillemet" and (
                    match.start() in primary_delimiters
                    or match.end() - 1 in primary_delimiters
            ) and not _is_note_fragment(text[start:end]):
                continue
            if (BLANK_LINE.search(text, start, end) is None
                    and not inside_primary(start, end)):
                spans.append((start, end))
    if convention != "dash_lines":
        spans += _dash_line_spans(text, convention, weak_dash)
    if convention != "paired_quotes":
        spans += pairs
        return spans, [], []
    candidates = _get_unreopened_spans(text, primary_delimiters, inside_primary)
    no_body = []
    for start, end in _unclosed_opener_spans(text, pairs, inside_primary):
        # An opener with no paragraph body is not speech. Without this an
        # opener at the end of the text, or immediately before a blank line,
        # comes back as the zero-length (start, start) range that
        # validate_spoken_spans refuses. Whitespace-only counts as empty.
        # Characters mark_entries' normalization removes that are not
        # whitespace (U+2060 WORD JOINER, U+00AD SOFT HYPHEN, the QUOTE_MARKS
        # such as ＂) are not covered here, so a body made only of them still
        # yields a span; other zero-width characters (U+200B, U+200D, U+FEFF)
        # are not removed by normalization at all. The scan stops at the
        # first non-whitespace character, so it costs nothing for ordinary
        # speech.
        (spans if _NON_WHITESPACE.search(text, start, end) else no_body).append(
            (start, end))
    return spans, no_body, candidates


def get_other_speech_spans(text, convention, *, by_shape=True):
    """-> (start, end) offsets of speech marked other than by `convention`.

    Only used to stop calling such a line narration; it is never marked spoken
    from this, because which convention carries a book's dialogue is counted
    by detect_convention, not guessed here. Spans do not cross a blank line,
    and an unclosed opener with no paragraph body yields no span.
    ``by_shape=False`` gives the raw bounds, as ``strip_edges=False`` does in
    spoken_spans: the cuts of a saved book must stay reproducible.
    """
    return _other_speech_spans(text, convention, by_shape=by_shape)[0]


def get_interior_dash_ambiguities(text, convention):
    """Return candidate utterance offsets without classifying them as speech."""
    if convention != "dash_lines":
        return []
    return [(match.start(1), match.end(1)) for match in INTERIOR_DASH_TURN.finditer(text)
            if any(character.isalpha() for character in match.group(1))]


def _normalize(value):
    return re.sub(r"\s+", " ", _QUOTE_MARKS_RE.sub(
        "", remove_silent_word_characters(value or ""))).strip()


def _normalize_with_offsets(value):
    """Return normalized text plus each character's offset in the raw text."""
    characters, offsets = [], []
    pending_space = None
    for index, character in enumerate(value or ""):
        if character in QUOTE_MARKS or character in SILENT_WORD_CHARACTERS:
            continue
        if character.isspace():
            if characters and pending_space is None:
                pending_space = index
            continue
        if pending_space is not None and characters:
            characters.append(" ")
            offsets.append(pending_space)
        pending_space = None
        characters.append(character)
        offsets.append(index)
    return "".join(characters), offsets


class SourceSpanError(ValueError):
    def __init__(self, reason_code, *, fragment_number=None, entry_number=None):
        self.reason_code = reason_code
        self.fragment_number = fragment_number
        self.entry_number = entry_number
        super().__init__(f'Source span verification failed: reason={reason_code}; '
                         f'entry={entry_number}; fragment={fragment_number}')


def get_source_span_fragments(source_text, original_text, source_span, fragments):
    """Map an ordered partition within one established raw-source interval."""
    if not isinstance(source_text, str):
        raise SourceSpanError('source_unavailable', fragment_number=1)
    if (not isinstance(source_span, (list, tuple))
            or len(source_span) != 2 or any(type(offset) is not int for offset in source_span)):
        raise SourceSpanError('invalid_span', fragment_number=1)
    start, end = source_span
    if not 0 <= start < end <= len(source_text):
        raise SourceSpanError('span_out_of_bounds', fragment_number=1)
    normalized, offsets = _normalize_with_offsets(source_text[start:end])
    needles = [_normalize(fragment) for fragment in fragments]
    if not normalized or normalized != _normalize(original_text):
        raise SourceSpanError('source_text_mismatch', fragment_number=1)
    cursor = 0
    for number, needle in enumerate(needles, 1):
        if not needle or not normalized.startswith(needle, cursor):
            raise SourceSpanError('fragment_partition_mismatch', fragment_number=number)
        cursor += len(needle)
        if number < len(needles):
            if normalized[cursor:cursor + 1] != ' ':
                raise SourceSpanError('fragment_partition_mismatch', fragment_number=number)
            cursor += 1
    if not needles or cursor != len(normalized):
        raise SourceSpanError('fragment_partition_mismatch', fragment_number=len(needles) or 1)
    spans, cursor, previous_end = [], 0, start
    for number, needle in enumerate(needles, 1):
        left = start + offsets[cursor]
        right = start + offsets[cursor + len(needle) - 1] + 1
        if (not start <= left < right <= end or left < previous_end
                or _normalize(source_text[left:right]) != needle):
            raise SourceSpanError('fragment_offsets_unverified', fragment_number=number)
        spans.append([left, right])
        previous_end = right
        cursor += len(needle) + 1
    return spans


def get_source_match_positions(source, needles):
    """Index all exact pattern occurrences in one shared source traversal."""
    edges, failures, outputs, terminal = [{}], [0], [0], [None]
    positions = {needle: [] for needle in needles if needle}
    for needle in positions:
        node = 0
        for character in needle:
            child = edges[node].get(character)
            if child is None:
                child = len(edges)
                edges[node][character] = child
                edges.append({})
                failures.append(0)
                outputs.append(0)
                terminal.append(None)
            node = child
        terminal[node] = needle
    queue = deque(edges[0].values())
    while queue:
        node = queue.popleft()
        for character, child in edges[node].items():
            fallback = failures[node]
            while fallback and character not in edges[fallback]:
                fallback = failures[fallback]
            failures[child] = edges[fallback].get(character, 0)
            failed = failures[child]
            outputs[child] = failed if terminal[failed] is not None else outputs[failed]
            queue.append(child)
    node = 0
    for index, character in enumerate(source):
        while node and character not in edges[node]:
            node = failures[node]
        node = edges[node].get(character, 0)
        matched = node if terminal[node] is not None else outputs[node]
        while matched:
            needle = terminal[matched]
            positions[needle].append(index - len(needle) + 1)
            matched = outputs[matched]
    return positions


def _entry_needle(entry):
    return _normalize(str(entry.get("text") or ""))


def mark_entries(entries, source_text, convention=None, speaker_names=None):
    """-> a NEW list of entries carrying `spoken` and `source_span`.

    Entries are matched forward through the source, in order, because the same
    short line ("Oh.") occurs many times and the first match is rarely the
    right one. A line that cannot be located is left unmarked rather than
    guessed: `spoken` absent means "not established", which is a different
    claim from `spoken: false`.
    """
    convention = detect_convention(source_text) if convention is None else convention
    # The weak `--` question is asked once on the whole book and carried down:
    # a chunk cannot see the book, and an em-dash book's convention name is
    # `dash_lines` too (#2447 gate 3 blocker 1).
    weak_dash = (convention == "dash_lines"
                 and _weak_dash_dialogue_established(source_text))
    entries = list(entries)
    if speaker_names is None:
        speaker_names = {str(entry.get('speaker') or '') for entry in entries}
    speaker_names = tuple(speaker_names)
    spans = spoken_spans(source_text, convention, weak_dash, speaker_names=speaker_names)
    ambiguities = get_interior_dash_ambiguities(source_text, convention)
    unverified_tails = (dash_line_unverified_tails(
                            source_text, convention, weak_dash)
                        if convention == "dash_lines" else [])
    other_speech, no_body_openers, candidates = _other_speech_spans(
        source_text, convention, weak_dash)
    # In a book that runs `--` dialogue, a `--` line the shared predicate
    # refuses is dialogue-ambiguous, not narration (#2447 r8 BLOCKER 1), a
    # printed `NAME: …` label line is main's `label_lines` speech
    # (#2447 r8 BLOCKER 2), and the wrapped continuation lines of a `--`
    # speech are part of that speech (#2447 r9 BLOCKER 1). All are routed, so
    # the model's speaker is kept and none becomes a confident NARRATOR.
    refused_weak = (_weak_dash_refused_ranges(source_text)
                    if weak_dash else [])
    label_lines = _label_line_ranges(source_text) if weak_dash else []
    continued_weak = (_weak_dash_continuation_ranges(source_text)
                      if weak_dash else [])
    # A line that straddles an unclosed opener with no paragraph body is still
    # "other convention", not narration: #2380 changed what
    # get_other_speech_spans returns, not what reaches the audio. Those ranges
    # are not returned by get_other_speech_spans, so they are tested here.
    other_speech = other_speech + no_body_openers
    # Printed speaker labels, keyed by where their quote begins. Only for books
    # that use the convention as a rule: three stray matches in a book that
    # does not would attribute three lines from noise.
    labels = (dict(speaker_labels(source_text, speaker_names=speaker_names))
              if uses_speaker_labels(source_text, speaker_names=speaker_names) else {})
    normalized_source, raw_offsets = _normalize_with_offsets(source_text)
    marked, cursor = [], 0
    used_positions = {}
    match_positions = None
    for entry_index, entry in enumerate(entries):
        row = dict(entry)
        row.pop('source_speaker', None)
        row.pop('source_span', None)
        row.pop('spoken', None)
        row.pop('dialogue_ambiguity', None)
        needle = _entry_needle(entry)
        if needle:
            if match_positions is None:
                normalized_where = normalized_source.find(needle, cursor)
                if normalized_where == -1:
                    match_positions = get_source_match_positions(
                        normalized_source,
                        (_entry_needle(item) for item in entries[entry_index:]))
            if match_positions is not None:
                occurrences = match_positions.get(needle, [])
                position = bisect_left(occurrences, cursor)
                used = used_positions.get(needle, set())
                normalized_where = next((where for where in occurrences[position:]
                                         if where not in used), -1)
                if normalized_where == -1:
                    normalized_where = next((where for where in occurrences
                                             if where not in used), -1)
            if normalized_where != -1:
                used_positions.setdefault(needle, set()).add(normalized_where)
                cursor = normalized_where + len(needle)
                entry_start = raw_offsets[normalized_where]
                entry_end = raw_offsets[normalized_where + len(needle) - 1] + 1
                overlap = any(span_start < entry_end and entry_start < span_stop
                              for span_start, span_stop in spans)
                if not overlap and any(span_start < entry_end and entry_start < span_stop
                                       for span_start, span_stop in unverified_tails):
                    # After a period-like tag the speaker is not established:
                    # the source map must not overrule the model that was
                    # asked because of that uncertainty (#2390 review 1).
                    row["dialogue_ambiguity"] = "unverified_dash_tail"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in ambiguities):
                    row["dialogue_ambiguity"] = "interior_dash_turn"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in other_speech):
                    # Outside the main quotes, inside speech marked another
                    # way: not established narration, so never voiced as it.
                    row["dialogue_ambiguity"] = "other_convention"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in refused_weak):
                    # A `--` line this book's own per-line predicate refused:
                    # dialogue-ambiguous, so keep the model's speaker rather
                    # than claiming narration (#2447 r8 BLOCKER 1).
                    row["dialogue_ambiguity"] = "weak_dash_ambiguity"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in continued_weak):
                    # A wrapped continuation line of a `--` speech, which is
                    # not itself a dash line: keep the model's speaker rather
                    # than claiming narration (#2447 r9 BLOCKER 1).
                    row["dialogue_ambiguity"] = "weak_dash_ambiguity"
                elif not overlap and any(span_start < entry_end and entry_start < span_stop
                                         for span_start, span_stop in label_lines):
                    # main's `label_lines` speech in the same book: route it
                    # instead of overwriting the model with NARRATOR
                    # (#2447 r8 BLOCKER 2).
                    row["dialogue_ambiguity"] = "other_convention"
                else:
                    row["spoken"] = bool(overlap)
                row["source_span"] = [entry_start, entry_end]
                # THE AUTHOR'S OWN ANSWER, where the book prints one. Checked
                # against the model on set7_part01: they agree on 2,909 of
                # 2,967 lines, and every disagreement is the model misspelling
                # the printed name - "LONG HAILED GIRL" for "Long Haired
                # Girl". So this is not a second opinion, it is the source.
                printed = next((labels[p] for p in (entry_start - 1, entry_start - 2,
                                                    entry_start)
                                if p in labels), None)
                if printed:
                    row["source_speaker"] = printed
        marked.append(row)
    # Only now do we know which input voices cover an unreopened pair.
    for index in _get_continuation_rows(
            source_text, marked, candidates, normalized_source, raw_offsets, spans, other_speech):
        row = marked[index]
        if row.get("spoken") is False:
            del row["spoken"]
            row["dialogue_ambiguity"] = "other_convention"
    return marked


def apply_dialogue_map(entries, source_text, speaker_names=None):
    """Return source-mapped entries and reproducible mapping measurements."""
    convention = detect_convention(source_text)
    if not convention:
        return {"entries": list(entries), "convention": None,
                "located": 0, "spoken": 0, "ambiguous": 0, "speaker_changes": [],
                "narration_changes": []}
    mapped = mark_entries(entries, source_text, convention, speaker_names=speaker_names)
    mapped, speaker_changes = apply_source_speakers(mapped)
    mapped, narration_changes = apply_source_narration(mapped)
    ambiguous = sum(1 for entry in mapped if entry.get("dialogue_ambiguity"))
    if ambiguous:
        kinds = Counter(entry["dialogue_ambiguity"] for entry in mapped if entry.get("dialogue_ambiguity"))
        logging.getLogger(__name__).warning(
            "Dialogue map: %s entries need review (%s); spoken status is unestablished.",
            ambiguous, ", ".join(f"{count} {kind}" for kind, count in sorted(kinds.items())))
    return {
        "entries": mapped,
        "convention": convention,
        "located": sum(1 for entry in mapped if "source_span" in entry),
        "spoken": sum(1 for entry in mapped if entry.get("spoken")),
        "ambiguous": ambiguous,
        "speaker_changes": speaker_changes,
        "narration_changes": narration_changes,
    }


def get_source_narration(entry):
    """True/False when the source says narration/speech, None when unestablished."""
    spoken = entry.get("spoken")
    return not spoken if type(spoken) is bool else None


def apply_source_narration(entries):
    """-> (entries, changes) with source-confirmed narration voiced by NARRATOR.

    #1534: a model-split chunk can type narration as speech and the naming pass
    then gives it a character. Where the source's quote marks place the line
    outside every quotation, that is the fact and the character is the guess,
    so the speaker becomes NARRATOR and the change is recorded. A printed
    speaker label is the source too, so a line carrying one is left alone, and
    so is a bracketed paragraph the book's owner chose to voice (#2808).
    """
    from bracket_roles import BRACKET_ROLE_FIELD
    updated, changes = [], []
    for entry in entries:
        row = dict(entry)
        current = str(row.get("speaker") or "")
        if (get_source_narration(row) is True and current != "NARRATOR"
                and not row.get("source_speaker") and not row.get(BRACKET_ROLE_FIELD)):
            row["speaker"] = "NARRATOR"
            changes.append({"type": "source_narration", "before": current,
                            "after": "NARRATOR"})
        updated.append(row)
    return updated, changes

# A NAME IMMEDIATELY BEFORE THE QUOTE. Web-novel transcripts often print the
# speaker and then the line:
#
#     Maren “Wait… Tovin, was this gate always open?”
#     Tovin “No? Did you lose the key, Maren?”
#
# set7_part01 is written this way throughout, which is why its dialogue is
# attributed almost perfectly (2 errors in 3,044 lines) while seriesa18 - blank
# lines and no tag at all, five speech verbs in the whole book - sits near 50%.
# The model is not doing worse on one book; the book is handing it the answer.
#
# Where that answer is printed, copying it is free and deterministic, and it
# needs no model call at all.
_SILENT_IN_WORD = "".join(SILENT_WORD_CHARACTERS)
_LABEL_BASE_CHARS = r"\w.\'’" + _SILENT_IN_WORD + "\u200c\u200d" + r"-"
_LABEL_COMB_RE = r"[" + _LABEL_COMBINING_MARKS + r"]*"
_LABEL_TOKEN_RE = (
    r"(?:['’][^\W\d_]" + _LABEL_COMB_RE
    + r"(?:[" + _LABEL_BASE_CHARS + r"]" + _LABEL_COMB_RE + r"){1,20}"
    + r"|[^\W\d_]" + _LABEL_COMB_RE
    + r"(?:[" + _LABEL_BASE_CHARS + r"]" + _LABEL_COMB_RE + r"){0,20})"
)
_LABEL_TAIL_TOKEN_RE = (
    r"['’]?[^\W_]" + _LABEL_COMB_RE
    + r"(?:[" + _LABEL_BASE_CHARS + r"]" + _LABEL_COMB_RE + r"){0,20}"
)
LABEL_BEFORE_QUOTE = lazy_compile(
    # A label may begin with an invisible character (#2316) and include Unicode
    # combining marks (NFD Latin, Indic/Malayalam ZWJ chillu, Persian ZWNJ); fold below.
    r'(?:^|\n)[ \t' + _SILENT_IN_WORD + r']*(' + _LABEL_TOKEN_RE
    + r'(?:[ \t]+' + _LABEL_TAIL_TOKEN_RE + r'){0,5})'
    r'[ \t]+(?=[' + QUOTE_OPENERS + '])')


def speaker_labels(text, minimum_repeats=3, speaker_names=()):
    """-> [(quote_start, name)] for quotes introduced by a printed speaker name.

    A name must recur before it is believed. One capitalised word before a
    quote is a coincidence - "Suddenly “Get down!"" would qualify - but a token
    that introduces three or more quotes across a book is how that book prints
    its speakers. This is the cheapest possible attribution signal and it is
    exact where it applies, so it must not be extended by guessing: a book
    without the convention gets an empty list, not a weak one. A corroborated
    speaker inventory is required; repetition alone cannot establish a name.
    """
    # Repetition establishes formatting, not identity: sentence adverbs can
    # recur before quotes too. Require a corroborated cast name rather than
    # trying to enumerate every word that could be narration.
    from speaker_identity import get_normalized_speaker_label
    known = {
        _fold_speaker_label_key(name)
        for name in speaker_names
        if isinstance(name, str) and get_normalized_speaker_label(name)
    }
    matched = []
    for m in LABEL_BEFORE_QUOTE.finditer(text):
        name = remove_silent_word_characters(" ".join(m.group(1).split()))
        visible = sum(
            1 for ch in unicodedata.normalize("NFC", name)
            if unicodedata.category(ch) not in ("Cf", "Mn", "Mc")
        )
        if visible < 2:
            continue
        folded = _fold_speaker_label_key(name)
        if folded in known:
            matched.append((m.end(), name, folded))
    counts = {}
    for _, _, folded in matched:
        counts[folded] = counts.get(folded, 0) + 1
    return [(pos, name) for pos, name, folded in matched
            if counts[folded] >= minimum_repeats]


def uses_speaker_labels(text, threshold=0.3, speaker_names=()):
    """Does this book print the speaker before the line, as a rule?"""
    # Keep the label threshold based on the same set of detected pairs,
    # including pairs whose bodies contain only whitespace.
    spans = spoken_spans(text, strip_edges=False)
    if not spans:
        return False
    labelled = speaker_labels(text, speaker_names=speaker_names)
    return len(labelled) >= threshold * len(spans)


def apply_source_speakers(entries):
    """-> (entries, changes) with printed speaker labels made authoritative.

    Only where the book printed a name next to the line. Everywhere else the
    entry is untouched: this signal is exact where it exists and silent where
    it does not, and stretching it further would trade its one virtue for
    coverage.
    """
    updated, changes = [], []
    for entry in entries:
        row = dict(entry)
        printed = row.get("source_speaker")
        if printed:
            current = str(row.get("speaker") or "")
            canonical = printed.upper()
            if canonical != current.upper():
                row["speaker"] = canonical
                changes.append({"type": "printed_speaker_label",
                                "before": current, "after": canonical})
        updated.append(row)
    return updated, changes
