"""Chapter- and section-level first-person narrators (#4258).

`first_person_narrator` names one narrator for the whole book. An optional
`pov_map` overrides it for single sections, such as an Interlude that another
character tells. Each entry has one anchor and runs to the end of the chapter
that holds the anchor, or to the next entry if that comes first:

    {"chapter_index": 4, "pov_speaker": "MIRA VOSS", "source": "explicit"}
    {"char_offset": 18204, "pov_speaker": null}

`chapter_index` counts the sections of `get_pov_chapters`, from 0. `char_offset`
counts Unicode code points of the prepared source. Script row numbers are no
anchor: rows do not exist before Step 1, and Review splits and joins them.
`pov_speaker: null` is a section without a first-person narrator.

This module is the one place that decides who narrates a section. Generation
saves that answer on each row (`POV_SPEAKER_FIELD`), and Review reads it from
there, so the two cannot disagree.
"""

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
from itertools import accumulate, chain, groupby, pairwise
import json
import re
from typing import Any

from bracket_roles import BRACKET_ROLE_FIELD
from dialogue_spans import PAIRED, QUOTE_MARKS, _normalize_with_offsets
from narrator_prompt import get_valid_narrator_name, is_narrator_attested, normalize_narrator_name
from orsted_chapter_headings import (
    CJK_CHAPTER_HEADING_RE,
    TITLED_CHAPTER_HEADING_RE,
    UNNUMBERED_CHAPTER_HEADINGS,
    get_chapter_heading_offsets,
    get_heading_core,
    is_heading_lookalike,
    is_weak_chapter_heading,
)
from recall_core import tokens
from silent_word_characters import SILENT_WORD_CHARACTERS
from source_normalization import PARAGRAPH_BREAK
from speech_policy import is_sentence_terminated

POV_SPEAKER_FIELD = "pov_speaker"
POV_SOURCES = ("explicit", "detected")
# The map travels on the worker's command line, which Windows cuts at 32,767
# characters. 100 entries fit there even with 100-character names.
MAX_POV_ENTRIES = 100
MAX_HEADING_CHARS = 120
# A table of contents is a run of headings without text between them. A real
# section opens with at most a few ("Part Two", "Interlude", "Mira's POV").
MAX_STACKED_HEADINGS = 3
# More titles than this under one heading ("Chapter 1" in 200 volumes) must match exactly.
MAX_COMPARED_TITLES = 100
# How far from its expected place a short row is searched, in characters. Only
# a longer row may be found further away: "Oh." would match the wrong line.
ROW_SEARCH_SLACK = 200
UNIQUE_ROW_CHARS = 40
# These limits keep a book that repeats one line thousands of times fast.
MAX_ROWS_TOGETHER = 48
MAX_ROW_PLACES = 4
MAX_COMPARED_CHARS = 4000
WINDOW_SLACK = 2000

REVIEW_POV_RULE = (
    "SECTION NARRATOR: {narrator} tells this section in the first person, even if another character narrates "
    "the rest of the book. In the narration and its dialogue tags, \"I\", \"me\" and \"my\" mean {narrator}: "
    "a line tagged \"I said\" belongs to {narrator}. Narration rows keep speaker NARRATOR.")

_POV_ANCHORS = ("chapter_index", "char_offset")
_POV_FIELDS = frozenset({*_POV_ANCHORS, "pov_speaker", "source"})
# "Interlude", "Extra 2", "Side Story 1: The Cat", "番外編". A heading only
# suggests a section to the user; it never changes a speaker by itself.
_ALTERNATE_HEADING_RE = re.compile(
    r"(?:interlude|intermission|(?:extra|bonus|side)(?:\s+(?:chapter|story))?|short\s+story|gaiden|интерлюдия)"
    r"(?:\s+(?:[0-9]+|[ivxlc]+))?(?:\s*[:.\-\u2013\u2014]\s*(?P<title>\S.*))?"
    r"|(?:幕間|幕间|間章|间章|閑話|闲话|番外|外伝|外传|外傳).*", re.IGNORECASE)
# "Mira's POV", "POV: Mira", "Mira Voss POV", "Mira's Point of View".
_NAMED_POV_RE = re.compile(
    r"(?:pov|point\s+of\s+view)\s*[:\-\u2013\u2014]\s*\S.*"
    r"|\S+(?:\s+\S+){0,3}['\u2019]s?\s+(?:pov|point\s+of\s+view)"
    r"|\S+(?:\s+\S+){0,3}\s+pov", re.IGNORECASE)
# Guillemets are quotation marks too, but `_normalize_with_offsets` keeps them. This makes it drop them.
_PAIRED_AS_QUOTE = str.maketrans(dict.fromkeys(chain.from_iterable(PAIRED), '"'))
_MARKS = frozenset(chain(QUOTE_MARKS, *PAIRED))
_CLOSERS = frozenset(closer for _, closer in PAIRED)
_CLOSING_ONLY_MARKS = _CLOSERS - {opener for opener, _ in PAIRED}
_CLOSERS_OF = {opener: frozenset(closer for other, closer in PAIRED if other == opener) for opener, _ in PAIRED}
_AFTER_CLOSER_PUNCT = frozenset(",;:!?)]}\u2019\u203a")
_OPENERS = {closer: [opener for opener, other in PAIRED if other == closer] for _, closer in PAIRED}
_MARK_RUN_RE = re.compile(f"[{re.escape(''.join(sorted(_MARKS)))}]+")
_CONTENTS_PUNCT_TRANS = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2010": "-", "\u2011": "-",
    "\u2013": "-", "\u2014": "-", "\u00a0": " "})
_DIVISION_KINDS = frozenset({"part", "book", "volume", "act", "часть", "книга", "том", "акт"})
_BARE_NUMBER_RE = re.compile(r"(?:[0-9]{1,3}|[IVXLC]+)[.:]?")


@dataclass(frozen=True, slots=True)
class PovChapter:
    """One section of the prepared source, from its heading to the next one."""

    chapter_index: int
    char_offset: int
    heading: str
    is_candidate: bool


@dataclass(frozen=True, slots=True)
class PovSection:
    """Characters `start` up to, not including, `end` have this narrator."""

    start: int
    end: int
    pov_speaker: str | None
    source: str


@dataclass(frozen=True, slots=True)
class _QuoteCut:
    """A cut at a quotation mark that normalized text leaves out, and what stands around it between two words.

    `gap` has the marks there and single spaces, and `after` counts the marks behind the cut.
    `preceding_closers` has the padded closing marks before it, other than its own mark.
    """

    gap: str
    after: int
    starts_paragraph: bool
    preceding_closers: tuple[str, ...]


def is_alternate_pov_heading(label: str) -> bool:
    """True for a heading that often changes who narrates: Interlude, Extra, Side Story, "Mira's POV"."""
    core = get_heading_core(label)
    if not core or len(core) > MAX_HEADING_CHARS or is_sentence_terminated(core) or is_heading_lookalike(core):
        return False
    titled = TITLED_CHAPTER_HEADING_RE.match(core)
    for text in (core, core[titled.start(1):] if titled else ""):
        match = _ALTERNATE_HEADING_RE.fullmatch(text)
        # "Extra - we paid more" is prose, as in is_titled_chapter_heading.
        if (match and not (match["title"] or "")[:1].islower()) or _NAMED_POV_RE.fullmatch(text):
            return True
    return False


def _get_opening_size(labels: Sequence[str], later: Counter[str]) -> int:
    """How many headings at the end of one stack open a section; those before them are a table of contents.

    A contents line comes again as a heading in `later`, the headings after this stack.
    """
    if len(labels) <= MAX_STACKED_HEADINGS:
        return len(labels)
    for size in range(MAX_STACKED_HEADINGS + 1):
        place = len(labels) - 1 - size
        if labels[:place + 1].count(labels[place]) <= later[labels[place]]:
            return size
    # The contents use other words than the headings: only the last one is sure.
    return 1


def _get_contents_heading(label: str) -> tuple[str, str]:
    """Return the heading and the words of its optional title, in a spelling that can be compared."""
    match = TITLED_CHAPTER_HEADING_RE.match(label)
    heading = label[:match.start(1)] if match else label
    title = " ".join(tokens(label[match.start(1):])) if match else ""
    return heading.translate(_CONTENTS_PUNCT_TRANS).casefold().rstrip(" \t:.-"), title


def _has_same_title(one: str, other: str) -> bool:
    """True if a list and a heading can mean one chapter: a title can be left out, cut or get a subtitle."""
    return f" {one} " in f" {other} " or f" {other} " in f" {one} "


def _get_heading_kind(key: str) -> str:
    """"chapter" for "chapter 12". One section opens with at most one heading of each kind."""
    return key.partition(" ")[0]


class _HeadingCounts:
    """How often each heading and title opens a section in one part of the book."""

    def __init__(self) -> None:
        self.totals: Counter[str] = Counter()
        self.titles: dict[str, Counter[str]] = {}

    def add_headings(self, headings: Iterable[tuple[str, str]]) -> None:
        for key, title in headings:
            self.totals[key] += 1
            self.titles.setdefault(key, Counter())[title] += 1

    def get_misfit(self, entries: Sequence[tuple[str, str]], opening: Sequence[tuple[str, str]]) -> tuple[int, int]:
        """Compare a list of contents with `opening` and these headings. -> (misfit, entries with a heading).

        An entry without a heading counts most, then one whose heading has another title. A list can
        leave out later volumes. But each of them starts at "Chapter 1", so no later chapter can
        have more headings left over than the first one.
        """
        listed: dict[str, Counter[str]] = {}
        for key, title in entries:
            listed.setdefault(key, Counter())[title] += 1
        misfit = matched = 0
        first_extras: dict[str, int] = {}
        for key, wanted in listed.items():
            here = Counter(title for other, title in opening if other == key)
            entry_count, heading_count = sum(wanted.values()), self.totals[key] + sum(here.values())
            paired = min(entry_count, heading_count)
            matched += paired
            misfit += 3 * (entry_count - paired)
            extra = heading_count - paired
            # The keys are in the order of the list, so the first of each kind comes first.
            misfit += max(0, extra - first_extras.setdefault(_get_heading_kind(key), extra))
            titles = self.titles.get(key, Counter())
            missing = {title: count - titles[title] - here[title] for title, count in wanted.items()
                       if title and count > titles[title] + here[title]}
            if missing and len(titles) <= MAX_COMPARED_TITLES:
                spare = sum(max(0, titles[title] + here[title] - wanted[title]) for title in {*titles, *here}
                            if title and any(_has_same_title(title, other) for other in missing))
            else:
                spare = 0
            without_title = sum(missing.values()) - spare - titles[""] - here[""]
            misfit += 2 * max(0, without_title - (entry_count - paired))
        return misfit, matched


def _get_labeled_opening(stack: Sequence[tuple[str, str]], volume: _HeadingCounts,
                         book: _HeadingCounts) -> int | None:
    """Where a list of contents under its label ends and the first section opens, or None if nothing tells.

    The list and the headings of the body have to account for each other. So try each size of the
    opening, for a list of one volume and for a list of the whole book, and take the best fit.
    `volume` has the headings up to the next list of contents, and `book` has all of them.
    """
    best = None
    for size in range(min(len(stack) - 1, MAX_STACKED_HEADINGS) + 1):
        entries, opening = stack[:len(stack) - size], stack[len(stack) - size:]
        kinds = [_get_heading_kind(key) for key, _ in opening]
        if len(set(kinds)) < len(kinds):
            continue
        keys = {key for key, _ in entries}
        listed_kinds = {_get_heading_kind(key) for key in keys}
        listed = [key in keys for key, _ in opening]
        # An opening can have a heading that the list leaves out: "Prologue" alone, or "Volume 1" over
        # "Chapter 1". But "Chapter 9" after eight listed chapters is the end of the list, and so is
        # "Epilogue" before "Chapter 1".
        unlisted = sum(not listed[place] and (kind in listed_kinds or kind not in _DIVISION_KINDS and any(listed[place:]))
                       for place, kind in enumerate(kinds))
        for headings in (volume, book):
            misfit, matched = headings.get_misfit(entries, opening)
            # On a tie, a list of one volume wins, and then the shorter opening.
            fit = misfit + 4 * unlisted, headings is book, size
            if matched and (best is None or fit < best):
                best = fit
    return None if best is None else len(stack) - best[2]


def get_pov_chapters(source_text: str) -> tuple[PovChapter, ...]:
    """The sections that `chapter_index` counts, in source order."""
    labels, numbers = set(UNNUMBERED_CHAPTER_HEADINGS), set()
    contents_starts: set[int] = set()
    previous_label = ""
    offset = 0
    for line in source_text.splitlines(keepends=True):
        label = line.strip()
        if label:
            if previous_label in {"contents", "table of contents"}:
                contents_starts.add(offset)
            previous_label = label.casefold()
        offset += len(line)
        if not label or len(label) > MAX_HEADING_CHARS:
            continue
        if _BARE_NUMBER_RE.fullmatch(label):
            numbers.add(label.casefold())
        elif (is_weak_chapter_heading(label) or is_alternate_pov_heading(label)
              or (CJK_CHAPTER_HEADING_RE.match(get_heading_core(label)) and not is_sentence_terminated(label))):
            labels.add(label.casefold())
    headings = get_chapter_heading_offsets(source_text, labels | numbers)
    # Lines that leave two headings in one stack: blank ones and other labels.
    known = {"", *labels, *numbers}
    counted = [label for label in headings.values() if label in numbers]
    # Numbers that start again in every chapter mark its parts, not chapters.
    if len(set(counted)) != len(counted) and len(counted) != len(headings):
        headings = {offset: label for offset, label in headings.items() if label not in numbers}

    stacks: list[list[tuple[int, str]]] = []
    previous_end = -1
    for offset in sorted(headings):
        line_end = source_text.find("\n", offset)
        line = source_text[offset:line_end if line_end >= 0 else len(source_text)]
        between = source_text[max(previous_end, 0):offset].splitlines()
        if previous_end >= 0 and all(row.strip().casefold() in known for row in between):
            stacks[-1].append((offset, line.strip()))
        else:
            stacks.append([(offset, line.strip())])
        previous_end = offset + len(line)
    sections: list[tuple[list[tuple[int, str]], bool]] = []
    later: Counter[str] = Counter()
    # The headings that open sections after this stack: all of them, and up to the next list of contents.
    book_headings, volume_headings = _HeadingCounts(), _HeadingCounts()
    for stack in reversed(stacks):
        labels_here = [label.casefold() for _, label in stack]
        opening = len(stack) - _get_opening_size(labels_here, later)
        later.update(labels_here)
        if contents_starts:
            contents_headings = [_get_contents_heading(label) for _, label in stack]
            if is_labeled := stack[0][0] in contents_starts:
                place = _get_labeled_opening(contents_headings, volume_headings, book_headings)
                opening = opening if place is None else place
            book_headings.add_headings(contents_headings[opening:])
            if is_labeled:
                volume_headings = _HeadingCounts()
            else:
                volume_headings.add_headings(contents_headings[opening:])
        # Last section first, like the stacks; turned around below.
        if opening < len(stack):
            sections.append((stack[opening:], False))
        if opening:
            sections.append((stack[:opening], True))
    sections.reverse()
    return tuple(PovChapter(
        chapter_index=index, char_offset=section[0][0],
        heading=" / ".join(label for _, label in section[:MAX_STACKED_HEADINGS]),
        is_candidate=not is_toc and any(
            is_alternate_pov_heading(label) for _, label in section))
        for index, (section, is_toc) in enumerate(sections))


def get_valid_pov_map(value: object) -> list[dict[str, Any]] | None:
    """Return the canonical map, or raise ValueError. None and [] mean no map.

    This checks the shape only. `get_pov_sections` checks it against the book.
    """
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("pov_map must be a list of entries")
    if len(value) > MAX_POV_ENTRIES:
        raise ValueError(f"pov_map can have at most {MAX_POV_ENTRIES} entries")
    entries: list[dict[str, Any]] = []
    for number, item in enumerate(value, 1):
        if not isinstance(item, dict):
            raise ValueError(f"pov_map entry {number} must be an object")
        if not _POV_FIELDS.issuperset(item):
            raise ValueError(f"pov_map entry {number} has an unknown field; use one of {', '.join(sorted(_POV_FIELDS))}")
        anchors = [name for name in _POV_ANCHORS if name in item]
        if len(anchors) != 1:
            raise ValueError(f"pov_map entry {number} needs exactly one of chapter_index and char_offset")
        position = item[anchors[0]]
        if type(position) is not int or position < 0:
            raise ValueError(f"pov_map entry {number}: {anchors[0]} must be a whole number, 0 or more")
        source = item.get("source", "explicit")
        if source not in POV_SOURCES:
            raise ValueError(f"pov_map entry {number}: source must be explicit or detected")
        speaker = item.get("pov_speaker", "")
        if speaker is not None:
            if not isinstance(speaker, str):
                raise ValueError(f"pov_map entry {number}: pov_speaker must be a name or null")
            try:
                speaker.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ValueError(f"pov_map entry {number}: pov_speaker must be valid UTF-8 text") from error
            try:
                speaker = get_valid_narrator_name(speaker)
            except ValueError as error:
                raise ValueError(f"pov_map entry {number}: {error}") from error
            if speaker is None:
                raise ValueError(f"pov_map entry {number}: pov_speaker must be a name or null")
        entries.append({anchors[0]: position, "pov_speaker": speaker, "source": source})
    return entries or None


def _get_anchored_ranges(anchors: Iterable[int], chapter_starts: Sequence[int], length: int) -> list[tuple[int, int]]:
    """Run each anchor to the next one or to the end of its chapter."""
    starts = sorted(anchors)
    ranges = []
    for start, following in zip(starts, [*starts, length][1:], strict=True):
        place = bisect_right(chapter_starts, start)
        chapter_end = chapter_starts[place] if place < len(chapter_starts) else length
        ranges.append((start, min(following, chapter_end)))
    return ranges


def get_pov_sections(pov_map: object, source_text: str) -> tuple[PovSection, ...]:
    """Resolve the map against the prepared source into sorted, separate sections.

    Raises ValueError for an anchor outside the book, two entries of one source
    at the same place, and a character that the book does not name often enough.
    An explicit entry wins over a detected one wherever both apply.
    """
    entries = get_valid_pov_map(pov_map)
    if entries is None:
        return ()
    chapters = [chapter.char_offset for chapter in get_pov_chapters(source_text)]
    anchors: dict[str, dict[int, str | None]] = {source: {} for source in POV_SOURCES}
    attested: set[str | None] = {None}
    for number, entry in enumerate(entries, 1):
        if "chapter_index" in entry:
            if entry["chapter_index"] >= len(chapters):
                raise ValueError(f"pov_map entry {number}: chapter_index {entry['chapter_index']} does not exist; "
                                 f"this book has {len(chapters)} sections, counted from 0")
            start = chapters[entry["chapter_index"]]
        else:
            start = entry["char_offset"]
            if start >= len(source_text):
                raise ValueError(f"pov_map entry {number}: char_offset is past the end of the book")
        if start in anchors[entry["source"]]:
            raise ValueError(f"pov_map entry {number} starts at the same place as an earlier {entry['source']} entry")
        speaker = entry["pov_speaker"]
        if speaker not in attested and not is_narrator_attested(speaker, source_text):
            raise ValueError(f"pov_map entry {number}: pov_speaker must appear by name at least three times in "
                             "the prepared source")
        attested.add(speaker)
        anchors[entry["source"]][start] = speaker
    sections = [PovSection(start, end, anchors["explicit"][start], "explicit")
                for start, end in _get_anchored_ranges(anchors["explicit"], chapters, len(source_text))]
    for start, end in _get_anchored_ranges(anchors["detected"], chapters, len(source_text)):
        if any(section.start <= start < section.end for section in sections if section.source == "explicit"):
            continue
        end = min([end, *(later for later in anchors["explicit"] if later > start)])
        sections.append(PovSection(start, end, anchors["detected"][start], "detected"))
    return tuple(sorted(sections, key=lambda section: section.start))


def get_pov_speaker(sections: Sequence[PovSection], char_offset: int, default: str | None) -> str | None:
    """Who narrates the character at `char_offset`; `default` is the book's narrator."""
    place = bisect_right(sections, char_offset, key=lambda section: section.start) - 1
    return sections[place].pov_speaker if place >= 0 and char_offset < sections[place].end else default


def get_pov_identity_fields(pov_map: object, source_text: str) -> dict[str, str]:
    """-> the run-identity key of a map, and nothing without one.

    It covers the resolved sections, so two ways to write one map are one run.
    """
    if not (sections := get_pov_sections(pov_map, source_text)):
        return {}
    resolved = [[section.start, section.end, section.pov_speaker] for section in sections]
    encoded = json.dumps({"row_layout": 8, "sections": resolved}).encode("ascii")
    return {"pov_map_sha256": hashlib.sha256(encoded).hexdigest()}


def get_pov_cuts(sections: Sequence[PovSection], default: str | None, source_length: int) -> list[int]:
    """The interior source positions where the effective narrator changes."""
    boundaries = {position for section in sections for position in (section.start, section.end)}
    default = normalize_narrator_name(default) or None
    return sorted(position for position in boundaries if 0 < position < source_length
                  and get_pov_speaker(sections, position - 1, default)
                  != get_pov_speaker(sections, position, default))


def _get_normalized(text: str) -> tuple[str, list[int]]:
    """-> the text without quotation marks and with single spaces, and the raw place of each character."""
    return _normalize_with_offsets(text.translate(_PAIRED_AS_QUOTE))


def _get_anchor_rows(texts: Sequence[str], source: str) -> list[tuple[int, int]]:
    """-> (row, source start) of the long rows that can have one place only, in order on both sides."""
    counts = Counter(text[:UNIQUE_ROW_CHARS] for text in texts if len(text) >= UNIQUE_ROW_CHARS)
    wanted = {opening for opening, count in counts.items() if count == 1}
    places: dict[str, int] = {}
    if wanted:
        for start in range(len(source) - UNIQUE_ROW_CHARS + 1):
            opening = source[start:start + UNIQUE_ROW_CHARS]
            if opening in wanted:
                places[opening] = -1 if opening in places else start
    found = [(row, start) for row, text in enumerate(texts)
             if (start := places.get(text[:UNIQUE_ROW_CHARS], -1)) >= 0 and source.startswith(text, start)]
    # The longest run of rows whose places also increase: one moved row must not displace the rest.
    ends: list[int] = []
    tops: list[int] = []
    before: list[int] = []
    for number, (_, start) in enumerate(found):
        size = bisect_left(ends, start)
        before.append(tops[size - 1] if size else -1)
        ends[size:size + 1] = [start]
        tops[size:size + 1] = [number]
    longest = []
    number = tops[-1] if tops else -1
    while number >= 0:
        longest.append(found[number])
        number = before[number]
    anchors: list[tuple[int, int]] = []
    for row, start in reversed(longest):
        if not anchors or start >= anchors[-1][1] + len(texts[anchors[-1][0]]):
            anchors.append((row, start))
    return anchors


def _get_gap_cost(joined: str, between: str) -> tuple[int, int]:
    """How badly the rows that were not found account for the source text in their place: (words, characters)."""
    if joined == between:
        return 0, 0
    length = abs(len(joined) - len(between))
    if max(len(joined), len(between)) > MAX_COMPARED_CHARS:
        return length // 5, length
    words = Counter(tokens(joined))
    words.subtract(tokens(between))
    return sum(map(abs, words.values())), length


def _iter_nearest(text: str, source: str, expected: int, low: int, high: int) -> Iterator[int]:
    """Yield the matches of `text` in low:high that are nearest to `expected`, on both sides of it."""
    start = max(low, expected)
    for _ in range(MAX_ROW_PLACES):
        start = source.find(text, start, high)
        if start < 0:
            break
        yield start
        start += 1
    start = min(high, expected + len(text) - 1)
    for _ in range(MAX_ROW_PLACES):
        start = source.rfind(text, low, start)
        if start < 0:
            break
        yield start
        start += len(text) - 1


def _get_row_matches(texts: Sequence[str], first: int, last: int, source: str, start: int, end: int,
                     is_closed: bool) -> list[tuple[int, int]]:
    """Place rows first:last, in order, in source start:end. -> [(row, source start)] of the rows found.

    As many rows as possible are found. Of two ways to find as many, the better one leaves rows and
    source text between the matches that fit each other: in their words, then in their length.
    `is_closed` says that the row at `last` starts at `end`.
    """
    # A state is (end of the match, its row, word cost, character cost, its start, state before it).
    states: list[list[tuple[int, int, int, int, int, Any]]] = [[(start, first - 1, 0, 0, start, None)]]
    costs: dict[tuple[str, str], tuple[int, int]] = {}
    prefix_chars = list(accumulate((len(text) for text in texts[first:last]), initial=0))
    prefix_non_empty = list(accumulate((int(bool(text)) for text in texts[first:last]), initial=0))
    prefix_step = list(accumulate((len(text) + 1 for text in texts[first:last]), initial=0))

    def get_cost(state: tuple[int, int, int, int, int, Any], row: int, place: int) -> tuple[int, int]:
        left, right = state[0], place
        while left < right and source[left].isspace():
            left += 1
        while right > left and source[right - 1].isspace():
            right -= 1
        first_gap, last_gap = state[1] + 1 - first, row - first
        joined_len = (prefix_chars[last_gap] - prefix_chars[first_gap]
                      + max(0, prefix_non_empty[last_gap] - prefix_non_empty[first_gap] - 1))
        between_len = right - left
        if max(joined_len, between_len) > MAX_COMPARED_CHARS:
            length = abs(joined_len - between_len)
            return state[2] + length // 5, state[3] + length
        key = " ".join(filter(None, texts[state[1] + 1:row])), source[left:right]
        if key not in costs:
            costs[key] = _get_gap_cost(*key)
        words, length = costs[key]
        return state[2] + words, state[3] + length

    ahead, behind = start, end - prefix_step[-1]
    for row in range(first, last):
        text = texts[row]
        if text:
            expected = [ahead, behind] if is_closed else [ahead]
            if len(states) > 1:
                tracked = min(states[-1], key=lambda item: item[2:4])
                projected = tracked[0] + prefix_step[row - first] - prefix_step[tracked[1] + 1 - first]
                if projected not in expected:
                    expected.append(projected)
            low, high = start, end
            if len(text) < UNIQUE_ROW_CHARS:
                low = max(start, min(expected) - ROW_SEARCH_SLACK)
                high = min(end, max(expected) + len(text) + ROW_SEARCH_SLACK)
            places = sorted({place for near in expected for place in _iter_nearest(text, source, near, low, high)})
            added = []
            for place in places:
                for count in range(len(states) - 1, -1, -1):
                    best = None
                    for state in reversed(states[count]):
                        # A cost only grows, so a state that already costs as much cannot win.
                        if state[0] <= place and (best is None or state[2:4] < best[0]):
                            cost = get_cost(state, row, place)
                            if best is None or cost < best[0]:
                                best = cost, state
                    if best is not None:
                        added.append((count + 1, (place + len(text), row, *best[0], place, best[1])))
                        break
            for count, state in added:
                if count == len(states):
                    states.append([])
                states[count].append(state)
        ahead += len(text) + 1
        behind += len(text) + 1

    def get_total(state: tuple[int, int, int, int, int, Any]) -> tuple[int, int]:
        rest = sum(len(text) + 1 for text in texts[state[1] + 1:last])
        return get_cost(state, last, end if is_closed else min(end, state[0] + rest))

    matches = []
    state = min(states[-1], key=get_total)
    while state[5] is not None:
        matches.append((state[1], state[4]))
        state = state[5]
    return matches[::-1]


def _iter_text_places(texts: Sequence[str], source: str) -> Iterator[tuple[int, bool]]:
    """Yield (start, was it found) for each text, in order. Both sides are normalized.

    Step 1 may have changed, dropped or joined rows, and a short line can occur many times. So no
    row is placed by itself. Long rows with one possible place divide the book first. Between two
    of them, all the rows are placed together (`_get_row_matches`). A row that the source does not
    have shares the text between its neighbours with the other such rows there.
    """
    matches: list[tuple[int, int]] = []
    row = cursor = 0
    for anchor, anchor_start in [*_get_anchor_rows(texts, source), (len(texts), len(source))]:
        is_anchor = anchor < len(texts)
        while row < anchor:
            last = min(anchor, row + MAX_ROWS_TOGETHER)
            is_last = last == anchor
            length = sum(len(text) + 1 for text in texts[row:last])
            end = anchor_start if is_last else min(anchor_start, cursor + 2 * length + WINDOW_SLACK)
            found = _get_row_matches(texts, row, last, source, cursor, end, is_last and is_anchor)
            if is_last:
                matches += found
                break
            # The next rows can still change the last places here, so keep the first half only.
            middle = row + MAX_ROWS_TOGETHER // 2
            if kept := [match for match in found if match[0] < middle]:
                matches += kept
                row, cursor = kept[-1][0] + 1, kept[-1][1] + len(texts[kept[-1][0]])
            else:
                cursor = min(anchor_start, cursor + sum(len(text) + 1 for text in texts[row:middle]))
                row = middle
        if is_anchor:
            matches.append((anchor, anchor_start))
            row, cursor = anchor + 1, anchor_start + len(texts[anchor])

    row = cursor = 0
    for found_row, found_start in [*matches, (len(texts), len(source))]:
        missing = [len(text) + 1 for text in texts[row:found_row]]
        total_missing = sum(missing)
        room = max(0, found_start - cursor)
        if found_row == len(texts):
            room = min(room, total_missing)
        for before in accumulate(missing[:-1], initial=0) if missing else ():
            yield cursor + room * before // total_missing, False
        if found_row < len(texts):
            yield found_start, True
            row, cursor = found_row + 1, found_start + len(texts[found_row])


def _get_inner_cuts(cuts: Sequence[int], start: int, end: int) -> Sequence[int]:
    """The sorted `cuts` that divide start:end, without its two edges."""
    return cuts[bisect_right(cuts, start):bisect_left(cuts, end)]


def _get_word_gap(text: str, offsets: Sequence[int], place: int) -> tuple[int, int]:
    """The raw text, as (start, end), between the normalized character at `place` and the one before it.

    Normalized text has one space there or nothing. The space belongs to the gap.
    """
    before = place - 1
    if before >= 0 and text[offsets[before]].isspace():
        before -= 1
    return offsets[before] + 1 if before >= 0 else 0, offsets[place]


def _get_gap_shape(gap: str) -> str:
    """The quotation marks of a word gap, and one space for each run of whitespace."""
    return re.sub(r"\s+", " ", "".join(char for char in gap if char in _MARKS or char.isspace()))


def _precedes_word(text: str, place: int) -> bool:
    """True if a quotation mark ending at `place` attaches to a following word."""
    while place < len(text):
        char = text[place]
        if char.isspace() or char in _MARKS or char in _AFTER_CLOSER_PUNCT:
            return False
        if char.isalnum():
            return True
        place += 1
    return False


def _count_unmatched_closers(text: str, end: int, mark: str) -> int:
    """How many closers for `mark` appear unmatched in the same paragraph after `end`."""
    closers = _CLOSERS_OF.get(mark, frozenset())
    if not closers:
        return 0
    stop = min(len(text), end + MAX_COMPARED_CHARS)
    if boundary := PARAGRAPH_BREAK.search(text, end, stop):
        stop = boundary.start()
    if mark in closers:
        return text.count(mark, end, stop) % 2
    depth = unmatched = 0
    for run in _MARK_RUN_RE.finditer(text, end, stop):
        for char in run.group():
            if char == mark:
                depth += 1
            elif char in closers:
                if depth:
                    depth -= 1
                else:
                    unmatched += 1
    return unmatched


def _get_closing_marks(text: str, start: int, end: int, orphans: Sequence[str]) -> set[int]:
    """The quotation marks in start:end that close a quotation of the words before them.

    A mark that touches a word on one side only belongs to that word. For one between spaces, as in
    "« Le Moulin »", it matters whether a quotation is still open in this paragraph. Each padded
    closer in `orphans` can close one mark in start:end even if its start is not in `text`.
    """
    begin = max(0, start - MAX_COMPARED_CHARS)
    for match in PARAGRAPH_BREAK.finditer(text, begin, start):
        begin = match.end()
    closing: set[int] = set()
    still_open = ""
    remaining_orphans = Counter(orphans)
    unmatched_ahead: dict[str, int] = {}
    last_end = begin
    for run in _MARK_RUN_RE.finditer(text, begin, end):
        if run.start() > start and (boundary := PARAGRAPH_BREAK.search(text, max(last_end, start), run.start())):
            begin = boundary.end()
            still_open = ""
            remaining_orphans.clear()
        last_end = run.end()
        left = _get_silent_start(text, run.start())
        follows_word = left > begin and not text[left - 1].isspace()
        precedes_word = _precedes_word(text, run.end())
        for place in range(*run.span()):
            mark = text[place]
            opener = max(map(still_open.rfind, _OPENERS.get(mark, ())), default=-1)
            if follows_word != precedes_word:
                closes = follows_word
            elif opener >= 0:
                closes = True
            elif place >= start and remaining_orphans[mark] > 0:
                if mark not in unmatched_ahead:
                    unmatched_ahead[mark] = _count_unmatched_closers(text, end, mark)
                closes = text.count(mark, place, end) > unmatched_ahead[mark]
            else:
                closes = False
            if closes or mark in _CLOSING_ONLY_MARKS:
                if place >= start:
                    closing.add(place)
                    if follows_word == precedes_word and remaining_orphans[mark] > 0:
                        remaining_orphans[mark] -= 1
                if opener >= 0:
                    still_open = still_open[:opener]
            else:
                still_open += mark
    return closing


def _get_normalized_cuts(source: str, offsets: Sequence[int],
                         cuts: Sequence[int]) -> dict[int, _QuoteCut | None]:
    """Index the cuts by the normalized character that starts the new section."""
    places: dict[int, _QuoteCut | None] = {}
    for cut in cuts:
        place = bisect_left(offsets, cut)
        if place < len(offsets) and source[offsets[place]].isspace():
            place += 1
        mark_at = cut
        while mark_at < len(source) and (source[mark_at].isspace() or source[mark_at] in SILENT_WORD_CHARACTERS):
            mark_at += 1
        if source[mark_at:mark_at + 1] in _MARKS and place < len(offsets):
            gap_start, gap_end = _get_word_gap(source, offsets, place)
            # Only marks after whitespace in gap_start:mark_at are padded and can need orphan help.
            space = next((index for index in range(gap_start, mark_at) if source[index].isspace()), mark_at)
            earlier = source[space:mark_at]
            places[place] = _QuoteCut(
                _get_gap_shape(source[gap_start:gap_end]), sum(char in _MARKS for char in source[mark_at + 1:gap_end]),
                PARAGRAPH_BREAK.search(source, gap_start, mark_at) is not None,
                tuple(char for char in earlier if char in _CLOSERS and char != source[mark_at]))
        else:
            places.setdefault(place, None)
    return places


def _get_silent_start(text: str, place: int) -> int:
    """Move to the left over silent characters, so that whitespace before them still counts as beside the cut."""
    while place > 0 and text[place - 1] in SILENT_WORD_CHARACTERS:
        place -= 1
    return place


def _get_raw_cut(text: str, offsets: Sequence[int], place: int, quote: _QuoteCut | None) -> int:
    """The raw start of the section whose first normalized character is at `place`.

    If Step 1 left the marks there as they are, the cut is at the same mark. Otherwise the new
    section gets the marks that open a quotation. They are counted back from its first character,
    and the marks that close one stay with the words before.
    """
    if quote is None:
        return offsets[place]
    start, end = _get_word_gap(text, offsets, place)
    marks = [index for index in range(start, end) if text[index] in _MARKS]
    if marks and _get_gap_shape(text[start:end]) == quote.gap:
        return _get_silent_start(text, marks[len(marks) - 1 - quote.after])
    if quote.starts_paragraph and (boundary := PARAGRAPH_BREAK.search(text, start, end)):
        marks = [index for index in marks if index >= boundary.end()]
    else:
        closing = _get_closing_marks(text, start, end, quote.preceding_closers)
        marks = [index for index in marks if index not in closing]
    if not marks:
        return offsets[place]
    cut = marks[max(0, len(marks) - 1 - quote.after)]
    # A mark that Step 1 added in front of the first one belongs to the same quotation.
    while cut - 1 in marks:
        cut -= 1
    return _get_silent_start(text, cut)


def iter_pov_chunk_cuts(source_text: str, chunks: Sequence[str], cuts: Sequence[int]) -> Iterator[list[int]]:
    """Yield the places of the source `cuts` in each chunk, which may have other whitespace."""
    source, offsets = _get_normalized(source_text)
    marks = _get_normalized_cuts(source_text, offsets, cuts)
    places = sorted(marks)
    parts = [_get_normalized(chunk) for chunk in chunks]
    for chunk, (text, chunk_offsets), (start, found) in zip(
            chunks, parts, _iter_text_places([text for text, _ in parts], source), strict=True):
        yield [_get_raw_cut(chunk, chunk_offsets, place - start, marks[place])
               for place in _get_inner_cuts(places, start, start + len(text))
               ] if found else []


def _get_word_start(text: str, place: int) -> int:
    """Step back over an opening quotation mark, which normalized text does not have."""
    while 0 < place and (text[place - 1] in _MARKS or text[place - 1] in SILENT_WORD_CHARACTERS) and (
            not text[place].isspace()):
        place -= 1
    return place


def split_rows_at_pov_cuts(rows: list[dict[str, Any]], source_text: str,
                           cuts: Sequence[int]) -> list[dict[str, Any]]:
    """Split narration rows where the narrator changes. `cuts` are places in `source_text`.

    Step 1 joins paragraphs, so one narration row can hold the end of a chapter and the heading of
    the next. A row stays whole if the source does not have its text, or if the cut is inside a
    word. A spoken line has one speaker, and a bracket or System row is one unit: neither is split.
    """
    if not cuts:
        return rows
    source, offsets = _get_normalized(source_text)
    marks = _get_normalized_cuts(source_text, offsets, cuts)
    places = sorted(marks)
    parts = [_get_normalized(row["text"]) for row in rows]
    result = []
    for row, (text, row_offsets), (start, found) in zip(
            rows, parts, _iter_text_places([text for text, _ in parts], source), strict=True):
        raw = row["text"]
        breaks = []
        if found and row["type"] == "NARRATOR" and not row.get(BRACKET_ROLE_FIELD):
            breaks = [_get_raw_cut(raw, row_offsets, place - start, marks[place])
                      if marks[place] else _get_word_start(raw, row_offsets[place - start])
                      for place in _get_inner_cuts(places, start, start + len(text))]
            breaks = [place for place in breaks if raw[place - 1].isspace() or raw[place].isspace()]
        if breaks:
            result += [{**row, "text": text} for left, right in pairwise([0, *breaks, len(raw)])
                       if (text := raw[left:right].strip())]
        else:
            result.append(row)
    return result


def _get_row_offsets(rows: Iterable[Mapping[str, Any]], source_text: str) -> Iterator[int]:
    """Yield the source offset of the middle of each row."""
    source, offsets = _get_normalized(source_text)
    texts = [_get_normalized(str(row.get("text") or ""))[0] for row in rows]
    places = [start for start, _ in _iter_text_places(texts, source)]
    for text, (start, following) in zip(texts, pairwise([*places, len(source)]), strict=True):
        # A row that Step 1 made longer still ends where the next one starts.
        middle = min(start + len(text) // 2, max(start, following - 1), len(offsets) - 1)
        yield offsets[middle] if offsets else 0


def get_row_narrators(rows: Sequence[Mapping[str, Any]], source_text: str, sections: Sequence[PovSection],
                      default: str | None) -> list[str | None]:
    """The narrator of each Step 1 row. A row over a boundary goes where its middle is.

    `default` is the book's narrator in any spelling, or an empty value for none.
    """
    default = normalize_narrator_name(default) or None
    return [get_pov_speaker(sections, offset, default) for offset in _get_row_offsets(rows, source_text)]


def iter_pov_batches(batches: Iterable[list[tuple[int, Any]]],
                     narrators: Sequence[str | None] | None) -> Iterator[list[tuple[int, Any]]]:
    """Split each batch of (index, row) where the narrator changes. None splits nothing."""
    for batch in batches:
        if narrators is None:
            yield batch
        else:
            for _, run in groupby(batch, key=lambda item: narrators[item[0]]):
                yield list(run)


def get_rows_with_pov(rows: Iterable[dict[str, Any] | None],
                      narrators: Sequence[str | None]) -> list[dict[str, Any] | None]:
    """Save each row's narrator on a copy of it, for Review."""
    return [None if row is None else {**row, POV_SPEAKER_FIELD: narrator}
            for row, narrator in zip(rows, narrators, strict=True)]


def get_saved_row_narrators(rows: Sequence[Any]) -> list[str | None] | None:
    """Read the narrators that generation saved, or None for a script without a map.

    A row that the user added later has none of its own. It takes the one before
    it, or at the start the one after it.
    """
    saved = [index for index, row in enumerate(rows) if isinstance(row, dict) and POV_SPEAKER_FIELD in row]
    if not saved:
        return None
    narrators: list[str | None] = []
    for index, following in zip([0, *saved[1:]], [*saved[1:], len(rows)], strict=True):
        value = rows[max(index, saved[0])][POV_SPEAKER_FIELD]
        try:
            narrator = get_valid_narrator_name(value) if isinstance(value, str) else None
        except ValueError:
            narrator = None
        narrators += [narrator] * (following - index)
    return narrators


def get_pov_windows(windows: Iterable[tuple[int, int]],
                    rows: Sequence[Any]) -> list[tuple[int, int]]:
    """Split Review's (start, end) windows where the saved narrator changes."""
    narrators = get_saved_row_narrators(rows)
    batches = ([(index, None) for index in range(start, end)] for start, end in windows)
    return [(run[0][0], run[-1][0] + 1) for run in iter_pov_batches(batches, narrators)]


def get_review_pov_rule(rows: Sequence[Any], narrator: str | None = None) -> str | None:
    """The Review rule for the full script's narrator, or the one saved in these rows."""
    if narrator is None:
        narrators = set(get_saved_row_narrators(rows) or ())
        narrator = narrators.pop() if len(narrators) == 1 else None
    if narrator is None:
        return None
    return REVIEW_POV_RULE.format(narrator=narrator)
