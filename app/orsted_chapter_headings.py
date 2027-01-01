"""Recognize chapter headings and preserve their positions in the source text."""

from collections import Counter
import hashlib
import re
from speech_policy import is_sentence_terminated
from utils import is_nonverbal_text

CHAPTER_HEADING_RE = re.compile(
    r'^(chapter|part|book|volume|prologue|epilogue|introduction|conclusion|act|section'
    r'|глава|часть|книга|том|пролог|эпилог|введение|заключение|предисловие|послесловие|интерлюдия|акт|раздел)\b',
    re.IGNORECASE
)
NUMBERED_HEADING_SUFFIX_RE = re.compile(r'\s+(?:[0-9]+|[ivxlcdm]+)[.!?。！？]?$', re.IGNORECASE)
UNNUMBERED_CHAPTER_HEADINGS = frozenset({
    "prelude", "prologue", "epilogue", "introduction", "conclusion",
    "пролог", "эпилог", "введение", "заключение", "предисловие", "послесловие",
})
CHAPTER_CONTEXT_PAIRS = {
    '(': ')', '[': ']', '{': '}', '<': '>',
    '“': '”', '‘': '’', '«': '»', '「': '」', '『': '』',
}
CHAPTER_CONTEXT_CLOSERS = frozenset(CHAPTER_CONTEXT_PAIRS.values())
CHAPTER_QUOTE_EDGE_RE = re.compile(r"(?<!\w)['‘]|['’](?!\w)")
_NUMBER_WORD = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
                r"fifty|sixty|seventy|eighty|ninety|hundred)")
_RU_NUMBER_WORD = (
    r"(?:перв(?:ая|ый)|втор(?:ая|ой)|треть(?:я|ий)|четв[её]рт(?:ая|ый)|пят(?:ая|ый)|"
    r"шест(?:ая|ой)|седьм(?:ая|ой)|восьм(?:ая|ой)|девят(?:ая|ый)|десят(?:ая|ый)|"
    r"одиннадцат(?:ая|ый)|двенадцат(?:ая|ый)|тринадцат(?:ая|ый)|четырнадцат(?:ая|ый)|"
    r"пятнадцат(?:ая|ый)|шестнадцат(?:ая|ый)|семнадцат(?:ая|ый)|восемнадцат(?:ая|ый)|"
    r"девятнадцат(?:ая|ый)|двадцат(?:ая|ый|ь)|тридцат(?:ая|ый|ь)|сороков(?:ая|ой)|сорок|"
    r"пятидесят(?:ая|ый)|пятьдесят)")
# "Chapter 3: The Broken Lantern (2)", "Chapter Five - The Gate", "Prologue: Ash",
# "Глава 1. Утро", "Глава 2: Возвращение", "Глава 3 — Буря", "Пролог. Пепел".
# Annotation often returns a heading as the first paragraph of the narration
# that follows it; the splitter only knew bare "Chapter 3", so a titled heading
# was never split out and the book lost every chapter boundary (#1921).
TITLED_CHAPTER_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:(?:chapter|part|book|volume|act|section)\s+(?:[0-9]+|(?-i:[IVXLCDM]+)|"
    + _NUMBER_WORD + r"(?:-" + _NUMBER_WORD + r")?)"
    r"|prologue|epilogue|prelude|interlude|introduction|conclusion|afterword|foreword)"
    r"\s*[:\-\u2013\u2014]\s*"
    r"|"
    r"(?:(?:глава|часть|книга|том|акт|раздел)\s+(?:[0-9]+|(?-i:[IVXLCDM]+)|"
    + _RU_NUMBER_WORD + r"(?:\s+" + _RU_NUMBER_WORD + r")?)"
    r"|пролог|эпилог|введение|заключение|предисловие|послесловие|интерлюдия)"
    r"(?:\.\s+|\s*[:\-\u2013\u2014]\s*)"
    r")(\S)", re.IGNORECASE)
# "Part One", "Preface", "Глава первая", "Интерлюдия" and a bare "1" are too weak to split
# chapters on, but they do open a story or a front section (#4686). A year is no heading,
# so a number has at most 3 digits.
_WEAK_HEADING_RE = re.compile(
    r"(?:(?:chapter|part|book|act|section)\s+" + _NUMBER_WORD + r"(?:\s" + _NUMBER_WORD + r")?"
    r"|(?:глава|часть|книга|том|акт|раздел)\s+" + _RU_NUMBER_WORD + r"(?:\s+" + _RU_NUMBER_WORD + r")?"
    r"|preface|foreword|afterword|interlude|предисловие|послесловие|интерлюдия"
    r"|[0-9]{1,3}|(?-i:[IVXLC]+))[.:]?", re.IGNORECASE)


def is_weak_chapter_heading(line):
    """True for a whole line that is a heading, but one that no chapter split uses."""
    return bool(_WEAK_HEADING_RE.fullmatch(line.strip()))


def is_titled_chapter_heading(text):
    """A keyword-and-number heading followed by a title, short and not a
    sentence: "Chapter 3: The Gate". The caller requires its own paragraph."""
    label = text.strip()
    match = TITLED_CHAPTER_HEADING_RE.match(label)
    # A title starts with a capital, a digit, a quote or a letter without case
    # (CJK); prose after "Section 2:" or "Part 2 -" usually starts lowercase.
    if not match or len(label) > 120 or "\n" in label or match.group(1).islower():
        return False
    title = label[match.start(1):]
    # Not a sentence (the shared rule: . ! ? and CJK stops), not a cut-off line
    # ("... The Storm -"), and not a number range ("Chapter 3-5").
    return not (is_sentence_terminated(label) or is_heading_lookalike(label)
                or re.fullmatch(r"[\d\s,.\-\u2013\u2014]+", title))


def is_numbered_heading(text):
    heading = CHAPTER_HEADING_RE.match(text)
    return bool(heading and NUMBERED_HEADING_SUFFIX_RE.fullmatch(text[heading.end():]))


def get_chapter_heading_offsets(text, unnumbered_labels=UNNUMBERED_CHAPTER_HEADINGS):
    """Map eligible heading offsets to labels, keeping paragraph context intact."""
    lines = text.splitlines(keepends=True)
    offsets, offset = {}, 0
    for index, line in enumerate(lines):
        label = line.strip()
        standalone = (index == 0 or not lines[index - 1].strip()) and (
            index + 1 == len(lines) or not lines[index + 1].strip())
        if is_numbered_heading(label) or (standalone and (
                label.casefold() in unnumbered_labels or is_titled_chapter_heading(label))):
            offsets[offset] = label.casefold()
        offset += len(line)
    return offsets


def get_unnumbered_chapter_counts(text):
    """Count candidates using the same paragraph rules as actual heading splits."""
    return Counter(label for label in get_chapter_heading_offsets(text).values()
                   if label in UNNUMBERED_CHAPTER_HEADINGS)


def is_apostrophe(text, position, stack):
    """True for a ' or ’ that is an apostrophe, not a quote: an elision before a
    digit ("the '90s") or a word-final possessive ("James'", "dogs’") that has no
    open single quote to close."""
    char = text[position]
    if char not in "'’":
        return False
    before = text[position - 1] if position else ""
    after = text[position + 1] if position + 1 < len(text) else ""
    before_is_word = bool(before) and (before.isalnum() or before == "_")
    after_is_word = bool(after) and (after.isalnum() or after == "_")
    if after.isdigit() and not before_is_word:
        return True
    return before_is_word and not after_is_word and not (stack and stack[-1] == char)


def is_chapter_line_context_unambiguous(text, unnumbered_labels=()):
    """Defer rows with enclosed headings or unbalanced delimiter context."""
    stack = []
    offset = 0
    headings = get_chapter_heading_offsets(text, unnumbered_labels)
    for line in text.splitlines(keepends=True):
        if offset in headings and stack:
            return False
        for position, char in enumerate(line, offset):
            if is_apostrophe(text, position, stack):
                continue
            if char in "'‘’" and not CHAPTER_QUOTE_EDGE_RE.match(text, position):
                continue
            if char in ('"', "'"):
                if stack and stack[-1] == char:
                    stack.pop()
                else:
                    stack.append(char)
            elif char in CHAPTER_CONTEXT_PAIRS:
                stack.append(CHAPTER_CONTEXT_PAIRS[char])
            elif char in CHAPTER_CONTEXT_CLOSERS:
                if not stack or stack[-1] != char:
                    return False
                stack.pop()
        offset += len(line)
    return not stack


def _is_structural_text(text, max_length=80):
    """Check if text is a title, chapter heading, dedication, or other structural fragment."""
    stripped = text.strip()
    if not stripped:
        return True
    if is_numbered_heading(stripped):
        return True
    # Very short and not a full sentence (no sentence-ending punctuation)
    if (max_length is None or len(stripped) < max_length) and not is_sentence_terminated(stripped):
        return True
    return False


# A short unterminated line that still is not a heading: a sentence cut off
# with a dash, ellipsis or comma, or a bracketed system/status-window line.
CONTINUATION_END_RE = re.compile(r"(?:[,;:\-\u2013\u2014]|\.\.\.|\u2026)$")


# 第一章 / 第1話 / 第十二回 ...: the CJK counterpart of the English keyword list.
# 回 and 部 are also everyday counters, and prose continues with a particle or
# a counted noun ("第一回目の", "第一部隊が", "第一章は"), so a heading's counter
# must not be followed by one of those.
CJK_CHAPTER_HEADING_RE = re.compile(
    r"^第\s*[0-9\uff10-\uff19一二三四五六七八九十百千零〇两兩]+\s*[章話话節节回卷部幕]"
    r"(?![のはがをにでともへや目次隊队分門门])")
HEADING_BRACKETS = {"[": "]", "\u3010": "\u3011", "\u300c": "\u300d", "(": ")", "\uff08": "\uff09"}
HEADING_RULE_MARKS = "-~\u2013\u2014\u301c\u30fb"


def get_heading_core(text):
    """Text inside a matching bracket pair or between dashes on both ends."""
    core = text.strip()
    while len(core) > 2 and core[0] in HEADING_BRACKETS and core[-1] == HEADING_BRACKETS[core[0]]:
        core = core[1:-1].strip()
    framed = core.strip(HEADING_RULE_MARKS).strip()
    is_framed = core[:1] in HEADING_RULE_MARKS and core[-1:] in HEADING_RULE_MARKS
    return framed if is_framed and framed and "\n" not in framed else core


def is_keyword_chapter_heading(text):
    """A heading named by a chapter keyword (English or CJK), even when it is
    framed by a bracket pair or by dashes on both ends ("【第一章】", "- Chapter 1 -")."""
    core = get_heading_core(text)
    return bool(CHAPTER_HEADING_RE.match(core) or CJK_CHAPTER_HEADING_RE.match(core)
                or is_titled_chapter_heading(core))


def is_heading_lookalike(text):
    """Short, unterminated, yet not a chapter title (#1921): an interrupted
    sentence ("He was about to say -") or a status-window line ("[Status]")."""
    stripped = text.strip()
    return bool(CONTINUATION_END_RE.search(stripped) or (
        stripped[:1] in "[\u3010" and stripped[-1:] in "]\u3011"))


def is_smart_chapter_text(text):
    """Use the existing long keyword-title policy for source and export decisions.

    A keyword heading ("Chapter 3: ...") is always eligible; any other short
    unterminated line must not look like an interrupted sentence or a status line."""
    stripped = text.strip()
    if CHAPTER_HEADING_RE.match(stripped):
        return _is_structural_text(text, max_length=None)
    if is_keyword_chapter_heading(stripped):
        return _is_structural_text(text, max_length=80)
    return _is_structural_text(text, max_length=80) and not is_heading_lookalike(stripped)


def get_chapter_text_digest(text):
    """Bind the source structural role to exact text, including reviewed surrogates."""
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def get_chunk_chapter_start(chunk):
    """Return a source role only while its evidence matches the exact chunk text."""
    origin = chunk.get("chapter_origin")
    if (isinstance(origin, dict) and type(origin.get("is_heading")) is bool and
            origin.get("text_sha256") == get_chapter_text_digest(chunk.get("text", ""))):
        return origin["is_heading"]
    return None


def get_leading_heading(text):
    """(heading, rest) when text opens with a TITLED keyword heading paragraph
    ("Chapter 3: The Gate", then a blank line), else (None, text).

    Titled only: in a spoken entry a bare "Chapter 2" or "Prologue" is a phrase
    said aloud in the story and stays speech (test_spoken_heading_intent)."""
    lines = text.split("\n")
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is None:
        return None, text
    label = lines[first].strip()
    standalone = first + 1 == len(lines) or not lines[first + 1].strip()
    if (standalone and not any(mark in label for mark in "\"\u201c\u201d")
            and is_titled_chapter_heading(label)):
        return label, "\n".join(lines[first + 1:])
    return None, text


def get_chapter_text_parts(text, unnumbered_labels=UNNUMBERED_CHAPTER_HEADINGS):
    """Keep prepared heading lines without isolating nonverbal-only pieces."""
    parts = []
    offset = start = 0
    headings = get_chapter_heading_offsets(text, unnumbered_labels)
    for line in text.splitlines(keepends=True):
        if offset in headings:
            if text[start:offset].strip():
                parts.append(text[start:offset])
            parts.append(line)
            start = offset + len(line)
        offset += len(line)
    if not parts:
        return [text]
    if text[start:].strip():
        parts.append(text[start:])
    joined = []
    for part in parts:
        if joined and (is_nonverbal_text(part) or is_nonverbal_text(joined[-1])):
            joined[-1] += part
        else:
            joined.append(part)
    return joined
