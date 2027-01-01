"""Matching model entries against analyzed source quote regions."""

import bisect
import operator
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import NamedTuple
from lazy_regex import lazy_compile
from cliff_review_source_order import normalize_text
from literal_fidelity import _normalized_with_offsets
from silent_word_characters import remove_silent_word_characters
from source_normalization import iter_source_paragraph_ranges
from zenith_text_normalization import _APOSTROPHE_FOLD
from bracket_roles import is_model_system_row
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    HORIZONTAL_SPACE as _HORIZONTAL_SPACE,
    _PAIRED_MARK_RE,
    classify_german_high_marks as _classify_german_high_marks,
    dash_line_opening_prefixes as _dash_openings,
    dash_line_unverified_prefixes as _dash_prefixes,
    dash_line_unverified_ranges as _dash_ranges,
    has_strong_dash_line as _has_strong_dash_line,
    is_inch_mark as _is_inch_mark,
    is_number_char as _is_number_char,
    is_quote_reporting_tag as _is_quote_reporting_tag,
    iter_dash_lines as _iter_dash_lines,
)

from lara_single_quote_marks import OpenSpeech
from lucy_quote_marks import _closer_marks
from lucy_quote_shapes import _is_closer_shaped, is_speech_opener_shaped
from roxy_quote_source_evidence import _is_mixed_sibling_reporting_tag
from roxy_quote_vocabulary import (
    DEFAULT_QUOTE_READING_POLICY,
    QUOTE_MARKS,
    QuoteReadingPolicy,
    _DOUBLE_QUOTE_PAIRS,
    _LEADING_PAUSE_HALF,
    _PAIRED_QUOTE_CHARS,
    _PAIR_OPENERS,
    _QUOTE_CHARS,
    _ROW_PLACEMENT_WORDS,
    _SENTENCE_END,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _TRAILING_PAUSE_HALF,
    coerce_quote_reading_policy,
    get_quote_reading_policy,
    resolve_quote_reading_policy,
)
from roxy_single_quote_spans import (
    _get_auto_quote_gate_spans,
    _get_outer_quote_intervals,
    _get_undecided_nested_openers,
    _is_paragraph_continuation_opener,
    _is_quoted_letter_span,
    _matches_displayed_object_entries,
    _matches_region_partition,
    _paired_quote_intervals,
    _paired_quote_ranges,
    get_range_reach,
    matches_auto_quote_roles,
)
from roxy_quote_regions import _iter_single_quote_regions, analyze_outer_quote_regions
from roxy_system_quotes import (
    BEFORE_SETTLED_MARKS,
    LEXICAL_QUESTION_KEY,
    SETTLED_SINGLE_ROLES_KEY,
    UNCLOSED_REGIONS_KEY,
    _analyze_chunk_quotes,
    _get_carried_paragraph_reading,
    _get_western_line_names,
    get_settled_credit_lines,
    is_certain_dash_turn,
    is_narrated_term,
    is_utterance_shaped,
    iter_chunk_quote_analyses,
)



def _split_quote_regions(source_text, *, reading_policy=None):
    """Return (analysis, outside, inside) for outer dialogue quotes."""
    # Without a supplied analysis the chunk may end mid-speech. Do not
    # infer a missing closer and exempt the speech as unpaired (#2815).
    policy = coerce_quote_reading_policy(reading_policy)
    analysis = analyze_outer_quote_regions(
        source_text, allow_open_end=True, **policy.as_standalone_kwargs(default_earlier=True))
    outside = [entry["text"] for entry in analysis["regions"]
               if entry["type"] == "NARRATOR"]
    inside = [entry["text"] for entry in analysis["regions"]
              if entry["type"] == "SPOKEN"]
    return analysis, outside, inside


def _number_mark_token(text, position):
    """-> the number and mark ending at `position`, e.g. `12"` or `8.5”`."""
    start = position
    while start > 0 and (_is_number_char(text[start - 1])
                         or text[start - 1] in ".,"):
        start -= 1
    return text[start:position + 1]


def _region_has_number_mark(region, token):
    """Does `region` hold `token` as a whole number and mark?

    A plain substring test matched `5"` inside `15"`, so an inch-mark row was
    treated as still present only because a longer measurement elsewhere
    contained the same digits, and the finding became crosses_quote_boundary
    instead of mixed_quote_region (#2318). The boundary is the one
    `_number_mark_token` uses to extend a number: another digit or `.`/`,`
    directly before the match makes it part of that longer number.
    """
    start = region.find(token)
    while start != -1:
        before = region[start - 1] if start else ""
        if not before or (before not in ".," and not _is_number_char(before)):
            return True
        start = region.find(token, start + 1)
    return False


def _get_text_with_single_spaces(text):
    """-> (`text` with one space for each run of white space, the offset in `text` of each sign of it)."""
    kept = [at for at, sign in enumerate(text) if not (sign.isspace() and at and text[at - 1].isspace())]
    return "".join(" " if text[at].isspace() else text[at] for at in kept), kept


def _get_allowed_nested_quote_positions(text, content_ranges, source_text, row_start):
    """-> positions in `text` of quote marks that are content, not delimiters.

    Match adopted speech (#2331) or an inner term (#3023, #3017) in a
    row, including a split row within that content (#2862). Other marks
    still trigger `mixed_quote_region`. A row can join the lines that the
    source wraps, so only the place of white space counts, not its form (#3193).
    """
    allowed = set()
    row, row_offsets = _get_text_with_single_spaces(text.strip())
    lead = len(text) - len(text.lstrip())
    for content_start, content_end in content_ranges:
        content = _get_text_with_single_spaces(source_text[content_start:content_end].strip())[0]
        if not content:
            continue
        if 0 < len(row) < len(content) and row in content:
            # A fragment repeated outside the speech might carry real
            # delimiters. The fragment alone cannot identify that copy.
            if row_start is not None and content_start <= row_start < content_end:
                # The row stands there word for word, up to the end of the content.
                here = _get_text_with_single_spaces(source_text[row_start:content_end])[0]
                if here.startswith(row):
                    return {i for i, char in enumerate(text) if char in _QUOTE_CHARS}
        at = row.find(content)
        while at != -1:
            allowed.update(lead + row_offsets[at + i] for i, char in enumerate(content) if char in _QUOTE_CHARS)
            at = row.find(content, at + 1)
    return allowed


def _get_term_mark_positions(text, source_text, begin, marks, counts):
    """-> the positions in `text` of the `marks` of terms, for a row whose first word stands at `begin` in the source (#3080).

    `marks` maps the source offset of each mark to its term, and `counts` maps each term to the number of its marks. The
    row must repeat the source sign by sign up to the term, so an equal term elsewhere vouches for nothing. White space and
    the form of an apostrophe can differ, and the row can leave out quotation marks, but a term keeps all its marks or none.
    """
    first = next(_ROW_PLACEMENT_WORDS.finditer(text)).start()
    text, kept = text.translate(_APOSTROPHE_FOLD), {}
    for step, at, place in ((1, first, begin), (-1, first - 1, begin - 1)):
        while 0 <= at < len(text) and 0 <= place < len(source_text):
            sign = source_text[place]
            if text[at].isspace():
                at += step
            elif sign.translate(_APOSTROPHE_FOLD) == text[at]:
                if place in marks:
                    kept[at] = marks[place]
                at += step
                place += step
            elif sign.isspace() or sign in _PAIRED_QUOTE_CHARS or place in marks:
                place += step
            else:
                break
    found = Counter(kept.values())
    return {at for at, term in kept.items() if found[term] == counts[term]}


def _has_quote_delimiter(text, region_texts, allowed_positions=frozenset(), german_inches=()):
    """True unless every quote character in `text` is content, not a delimiter.

    An inch mark after a number (`6" wide`, `6” wide`) is speakable text, so
    a row carrying only those is not mixed (#2314). It counts as text only
    when the same number+mark appears in the analyzed region, which keeps
    measurements and drops delimiters: a row that kept a real closer after a
    digit has no such counterpart and stays mixed, as it was before #2314.

    `allowed_positions` names marks that are content because the row is
    reproducing an adopted single-quoted span that nests a quote (#2331). It
    is positional on purpose: the same character elsewhere in the row is still
    a delimiter.
    """
    for position, char in enumerate(text):
        if char not in _QUOTE_CHARS or position in allowed_positions:
            continue
        token = _number_mark_token(text, position)
        # The row lacks the source's outer German delimiters, so its
        # classifier alone cannot recognize the measurement (#2984).
        if ((_is_inch_mark(text, position, char) or token in german_inches)
                and any(_region_has_number_mark(region, token)
                        for region in region_texts)):
            continue
        return True
    return False


_ROW_END_PUNCTUATION = _SENTENCE_END | set("—–")


def _region_contains_entry(regions, entry_text):
    needle = normalize_text(entry_text).split()
    if not needle:
        return True
    part = " ".join(entry_text.split())
    for region in regions:
        haystack = normalize_text(region).split()
        if any(haystack[i:i + len(needle)] == needle
               for i in range(len(haystack) - len(needle) + 1)):
            return True
        # A row can end at punctuation without a space (#2991). Require
        # its literal text within one region, allowing whitespace changes.
        source = " ".join(region.split())
        at = source.find(part)
        while at >= 0:
            end = at + len(part)
            if ((not at or source[at - 1] == " " or source[at - 1] in _ROW_END_PUNCTUATION)
                    and (end == len(source) or source[end] == " " or source[end - 1] in _ROW_END_PUNCTUATION)):
                return True
            at = source.find(part, at + 1)
    return False


def _nested_pair_only_entries(entries, adopted_spans, source_text):
    """-> entry numbers whose SPOKEN text is only a nested pair, inside out.

    In a targeted chunk the single-quote delimiters are real delimiters even
    though `_QUOTE_CHARS` cannot see them. A row whose SPOKEN text is only the
    paired phrase inside an adopted span, while a NARRATOR row reproduces text
    from that span, is main's inside-out split: the nested phrase is not the
    speech (#2331 review 4 finding 3).
    """
    narrator_words = [normalize_text(str(entry.get("text") or "")).split()
                      for entry in entries
                      if isinstance(entry, dict)
                      and entry.get("type") == "NARRATOR"]
    flagged = set()
    for _opener, content_start, content_end, _closer in adopted_spans:
        for nested_start, nested_end in _paired_quote_ranges(
                source_text, content_start, content_end):
            nested = normalize_text(
                source_text[nested_start + 1:nested_end]).split()
            if not nested:
                continue
            inside_fragments = [
                words for words in (
                    normalize_text(source_text[content_start:nested_start]).split(),
                    normalize_text(source_text[nested_end + 1:content_end]).split())
                if words]
            if not inside_fragments:
                continue
            reproduced = any(
                any(narrator[i:i + len(fragment)] == fragment
                    for i in range(len(narrator) - len(fragment) + 1))
                for narrator in narrator_words
                for fragment in inside_fragments)
            if not reproduced:
                continue
            for number, entry in enumerate(entries, 1):
                if (isinstance(entry, dict)
                        and entry.get("type") == "SPOKEN"
                        and normalize_text(
                            str(entry.get("text") or "")).split() == nested):
                    flagged.add(number)
    return flagged


def _matches_unadopted_single_quote_span(text, spans, source_text):
    """Is this row one complete single-quoted speech span the analysis did not
    adopt?

    The analyzer certifies only spans that nest a paired quote, so sibling
    plain single-quoted speeches stay in its NARRATOR text; a model that splits
    them as SPOKEN is right about the source and was rejected
    `quote_region_misclassified` (#2331 review 2). Exact normalized equality
    keeps a partial row or a delimiter-keeping row out.
    """
    target = normalize_text(text)
    if not target:
        return False
    return any(normalize_text(source_text[start:end]) == target
               for _opener, start, end, _closer in spans)


def _contiguous_spoken_groups(entries, model_system=False):
    """-> runs of consecutive SPOKEN entries as one text per run.

    A NARRATOR entry between two SPOKEN ones breaks the run: the model put
    narration there, so the words are no longer contiguous dialogue.
    """
    groups, current = [], []
    for entry in entries:
        if isinstance(entry, dict) and (entry.get("type") == "SPOKEN"
                                       or is_model_system_row(entry, model_system)):
            current.append(str(entry.get("text") or ""))
        elif current:
            groups.append(" ".join(current))
            current = []
    if current:
        groups.append(" ".join(current))
    return groups


def _index_placement_words(text):
    """-> ((start, end, key, is it glued to the word before it) of each word, the indexes of the words with each key)."""
    words, indexes, previous = [], defaultdict(list), None
    for match in _ROW_PLACEMENT_WORDS.finditer(text):
        glued = previous is not None and not any(
            char.isspace() for char in text[previous:match.start()])
        key = normalize_text(match.group().translate(_APOSTROPHE_FOLD))
        indexes[key].append(len(words))
        words.append((match.start(), match.end(), key, glued))
        previous = match.end()
    return words, indexes


def _iter_entry_places(source_text, entries, source_index=None):
    """Yield (number, entry, (begin, end)) per entry with a place in the source, and None as the place of one with no words.

    Each entry's words are placed in the source in reply order, each search
    starting after the previous entry's words (#2807). Matching its words
    anywhere in a tail exempted a row outside it whose words a tail also held,
    such as `No,` beside a tail that says "nothing".

    A word is a run of word characters, joined across an apostrophe of any
    form in `_APOSTROPHE_VARIANTS` or a hyphen. Its key is `normalize_text`
    after every apostrophe form becomes `'`: lowercased (not casefolded, so
    `STRASSE` is not `Straße`), with the apostrophes and hyphens dropped
    (`don‘t`, `donʼt` and `dont` are one word). Inside a row, the gap between
    two words must match the source's: glued by punctuation alone
    (`она.Пойдём`), or holding whitespace, since `normalize_text` joins the
    first kind into one word.

    `source_index` is `_index_placement_words(source_text)`, if the caller has it.
    """
    source, starts = source_index or _index_placement_words(source_text)
    cursor = 0
    for number, entry in enumerate(entries, 1):
        row = [(word, glued) for _start, _end, word, glued in _index_placement_words(
            str(entry.get("text") or "") if isinstance(entry, dict) else "")[0]]
        if not row:
            yield number, entry, None
            continue
        candidates = starts.get(row[0][0], ())
        for at in range(bisect.bisect_left(candidates, cursor), len(candidates)):
            index = candidates[at]
            # The gap before the row's first word lies outside the row. The
            # words are compared one at a time, so a row that does not fit
            # stops at its first unequal word (#2825).
            if index + len(row) <= len(source) and all(
                    source[index + offset][2:] == row[offset] for offset in range(1, len(row))):
                cursor = index + len(row)
                yield number, entry, (source[index][0], source[cursor - 1][1])
                break


def _get_unverified_entry_numbers(source_text, entries, ranges, *, speech_starts=(), narrated_ranges=(), spoken_ranges=()):
    """-> the numbers of the entries that lie inside text the segmenter could not vouch for.

    Only containment of the ENTRY inside the tail is left to the model: a
    model may sentence-split an unverified tail, and each piece is unchecked.
    A tail inside the entry is not skipped (#2390 review 4 finding 1): an
    entry that merges a confident line with an unverified tail still contains
    vouched text, so the quote-region gate must validate it, or a confident
    tag in the merged entry would escape validation. That is the same class as
    the rev3 chunk-wide downgrade, one entry narrower.

    An entry with no words is exempt, as before.
    """
    # Each positioned row starts later than the preceding one. Advance
    # through the source once, even for many identical interrupted turns.
    # `narrated_ranges` count only for a NARRATOR row, `spoken_ranges` for the others.
    ends = ({}, {})
    for is_narrated, extra in ((False, spoken_ranges), (True, narrated_ranges)):
        for low, high in (*ranges, *extra):
            ends[is_narrated][low] = max(ends[is_narrated].get(low, 0), high)
    scanned, reach = 0, [0, 0]
    numbers = set()
    for number, entry, place in _iter_entry_places(source_text, entries):
        if place is None:
            numbers.add(number)
            continue
        begin, end = place
        # A missing final closer leaves the tag unsettled. Repeated
        # paragraph openers still establish the start of speech.
        if (entry.get("type") == "NARRATOR" and speech_starts
                and any(begin <= at < end for at in speech_starts)):
            continue
        while scanned <= begin:
            reach = [max(far, high.get(scanned, 0)) for far, high in zip(reach, ends, strict=True)]
            scanned += 1
        if end <= reach[entry.get("type") == "NARRATOR"]:
            numbers.add(number)
    return numbers


def _get_single_role_findings(source_text, entries, roles, *, quoted_must_be_spoken, unquoted_must_be_narrator):
    """-> the rows that contradict the settled `roles` in a chunk whose only marks are single quotes (#3215).

    A narrator row may hold no word of a tagged speech, and no spoken row may be a narrated term. A longer spoken row
    around the term is the model's own reading of the sentence.
    """
    findings = []
    for number, entry, place in _iter_entry_places(source_text, entries):
        if place is None:
            continue
        begin, end = place
        kind = entry.get("type")
        if (kind == "NARRATOR" and quoted_must_be_spoken
                and any(role == "SPOKEN" and begin < last and first < end for first, last, role in roles)
                or kind == "SPOKEN" and unquoted_must_be_narrator
                and any(role == "NARRATOR" and first <= begin and end <= last for first, last, role in roles)):
            findings.append({
                "code": "quote_region_misclassified", "entry_number": number, "rule": "settled_single_quote",
                "message": "SPOKEN text must originate inside quotes and NARRATOR text outside quotes."})
    return findings


def _matches_nested_narration_reading(text, entries, adopted):
    """Match by position so the inner phrase cannot trade roles with a separate
    speech, even if both have the same words. Keep explicit speech tags.
    """
    undecided = _get_undecided_nested_openers(text, adopted)
    if not undecided:
        return False
    paired = _paired_quote_intervals(text, 0, len(text))
    outer = _get_outer_quote_intervals(paired, adopted) if paired else None
    if not outer:
        return False
    spans = [(start, end, None if start in undecided else "SPOKEN") for start, end in outer]
    if matches_auto_quote_roles(text, entries, spans):
        return True
    # The marks-only split also omits inner delimiters. Skip just those
    # positions, never the words inside them or a neighbouring speech.
    inner_marks = {pos for pair in set(paired).difference(outer) for pos in pair}
    return matches_auto_quote_roles(text, entries, spans, inner_marks)


def _get_reopened_letter_ranges(source_text):
    """Return [(start, end + 1), ...] for quoted letters after a reading/writing lead (#3482)."""
    continuations = []
    paired = _paired_quote_intervals(source_text, 0, len(source_text), continuations)
    if not paired:
        return []
    cont_set = set(continuations)
    return [
        (start, end + 1)
        for start, end in paired
        if _is_quoted_letter_span(source_text, start, end, cont_set)
    ]


_NON_SPACE = lazy_compile(r"\S+")


class _RegionTokens(NamedTuple):
    words: list
    spans: list
    span_starts: tuple
    word_index: dict


class _RegionRun(NamedTuple):
    first_region: int
    last_region: int
    raw: str
    tokens: _RegionTokens | None
    word_chars: str
    word_char_offsets: list
    ambiguous_edges: frozenset
    offsets: tuple
    offset_regions: tuple
    offset_ends: tuple


def _get_letter_region_indices(source_text, source_regions, letter_ranges):
    """-> indices of `SPOKEN` regions in `source_regions` contained inside `letter_ranges` (#3482)."""
    if not letter_ranges:
        return set()
    indices = set()
    cursor = 0
    for idx, region in enumerate(source_regions):
        text = str(region.get("text") or "")
        placed = _place_row(source_text, text, cursor)
        region_span = None
        if placed is not None:
            end = placed[1]
            if "\n" in text and end - placed[0] < len(text.strip()):
                for line in text.splitlines()[1:]:
                    line_text = line.strip()
                    line_placed = _place_row(source_text, line_text, end) if line_text else None
                    if line_placed is not None:
                        end = line_placed[1]
            cursor = end
            region_span = (placed[0], end)
        if (
            region.get("type") == "SPOKEN"
            and region_span is not None
            and any(l_start <= region_span[0] and region_span[1] <= l_end for l_start, l_end in letter_ranges)
        ):
            indices.add(idx)
    return indices


def _get_narrator_outside_with_letters(source_text, source_regions, letter_ranges):
    """Return narration runs merging `NARRATOR` regions with `SPOKEN` regions inside `letter_ranges`."""
    letter_indices = _get_letter_region_indices(source_text, source_regions, letter_ranges)
    merged = []
    run = []
    for idx, region in enumerate(source_regions):
        text = str(region.get("text") or "")
        is_allowed = region.get("type") == "NARRATOR" or idx in letter_indices
        if is_allowed:
            if text:
                run.append(text)
        elif run:
            merged.append(" ".join(run))
            run = []
    if run:
        merged.append(" ".join(run))
    return merged


def _index_region_tokens(text):
    words = []
    spans = []
    word_index = {}
    for match in _NON_SPACE.finditer(text):
        word = normalize_text(match.group())
        if word:
            word_index.setdefault(word, []).append(len(words))
            words.append(word)
            spans.append(match.span())
    return _RegionTokens(words, spans, tuple(start for start, _ in spans), word_index)


# The characters that `normalize_text` keeps. Combining marks are not among them.
_ROW_WORD_CHAR = lazy_compile(r"\w")
_ROW_OPENING_MARKS = _PAIR_OPENERS | frozenset(_SINGLE_QUOTE_OPEN_CLOSE)
# Protect a whole whitespace token with path, mailbox, fragment, query
# or port syntax. A path needs no host, and a time like 10:30 is prose.
_ROW_ADDRESS_MARKER = lazy_compile(
    r"[/\\@#]|\bmailto:|\bwww\.|\?[^?]*[=&]|(?<!\d):\d", re.IGNORECASE)
_ROW_INTERNAL_DOT = lazy_compile(r"\w\.\w")


def _is_address_token(token):
    if _ROW_ADDRESS_MARKER.search(token):
        return True
    # In a dotted name a double hyphen can be part of a label on
    # either side of the dot, even without a path or query.
    name, _, query = token.partition("?")
    if not _ROW_INTERNAL_DOT.search(name):
        return False
    if "--" in name:
        return True
    # A lone query flag has no separator. Two capitalized sentence
    # starts ("left.Why?Go!") still suggest joined prose.
    return bool(query) and not (name.rpartition(".")[2].istitle() and query[0].isupper())


def _get_word_chars(text):
    """-> (the word characters of `text` without case, spaces or marks, their offsets in `text`)."""
    chars = []
    offsets = []
    for at, char in enumerate(text):
        for folded in char.casefold():
            if _ROW_WORD_CHAR.match(folded):
                chars.append(folded)
                offsets.append(at)
    return "".join(chars), offsets


def _get_ambiguous_row_edges(raw, offsets):
    """Index word-character boundaries that need the original role check."""
    edges = set()
    token_end = 0
    in_address = False
    for edge in range(1, len(offsets)):
        left, right = offsets[edge - 1] + 1, offsets[edge]
        if left >= right or raw[left] == " ":
            continue
        marks = remove_silent_word_characters(raw[left:right])
        if " " in marks:
            continue
        # Check the whole token once. A break can come before its address
        # marker (a double hyphen in a mailbox name) or after it (a query).
        if left >= token_end:
            token_start = raw.rfind(" ", 0, left) + 1
            token_end = raw.find(" ", right)
            if token_end == -1:
                token_end = len(raw)
            token = remove_silent_word_characters(raw[token_start:token_end])
            in_address = _is_address_token(token)
        # A lone dot or a mark between digits may belong to a number.
        # An opening quote still matters after a dash or sentence ending.
        if (in_address or marks == "." or (raw[left - 1].isdigit() and raw[right].isdigit())
                or not _ROW_OPENING_MARKS.isdisjoint(marks)
                or ("--" not in marks and _ROW_END_PUNCTUATION.isdisjoint(marks))):
            edges.add(edge)
    return frozenset(edges)


def _index_run_text(raw):
    chars, offsets = _get_word_chars(raw)
    return _index_region_tokens(raw), chars, offsets, _get_ambiguous_row_edges(raw, offsets)


def _build_region_run(region_indices, raw_texts, *, index_text=_index_run_text):
    """Build a searchable token/char run over ordered `region_indices`, or None if empty."""
    parts = []
    offsets = []
    pos = 0
    for r_idx in region_indices:
        raw = raw_texts[r_idx]
        if not raw:
            continue
        if parts:
            pos += 1
        parts.append(raw)
        end = pos + len(raw)
        offsets.append((pos, end, r_idx))
        pos = end
    if not offsets:
        return None
    run_raw = " ".join(parts)
    if index_text is None:
        chars, char_offsets = _get_word_chars(run_raw)
        tokens, edges = None, frozenset()
    else:
        tokens, chars, char_offsets, edges = index_text(run_raw)
    return _RegionRun(
        offsets[0][2],
        offsets[-1][2],
        run_raw,
        tokens,
        chars,
        char_offsets,
        edges,
        tuple(offsets),
        tuple(item[2] for item in offsets),
        tuple(item[1] for item in offsets),
    )


def _run_min_char(run, min_pos):
    """-> minimum local character offset in `run` at or after global `min_pos`, or None."""
    cur_r, cur_c = min_pos
    idx = bisect.bisect_left(run.offset_regions, cur_r)
    if idx >= len(run.offsets):
        return None
    base, end, r_idx = run.offsets[idx]
    if r_idx == cur_r:
        target = base + cur_c
        if target < end:
            return target
        if idx + 1 < len(run.offsets):
            return run.offsets[idx + 1][0]
        return None
    return base


def _run_char_to_pos(run, char_at, *, is_end=False):
    """Map a local character offset in `run.raw` back to `(region_idx, local_offset)`."""
    idx = (
        bisect.bisect_left(run.offset_ends, char_at)
        if is_end
        else bisect.bisect_right(run.offset_ends, char_at)
    )
    base, _end, r_idx = run.offsets[idx]
    # A start on the space between two regions belongs to the next region.
    return r_idx, max(0, char_at - base)


def _find_earliest_token_span(tokens, needle, min_char):
    positions = tokens.word_index.get(needle[0])
    if positions:
        k = len(needle)
        lo = bisect.bisect_left(tokens.span_starts, min_char)
        p_idx = bisect.bisect_left(positions, lo)
        limit = len(tokens.words) - k
        while p_idx < len(positions):
            idx = positions[p_idx]
            if idx > limit:
                break
            if tokens.words[idx:idx + k] == needle:
                return tokens.spans[idx][0], tokens.spans[idx + k - 1][1]
            p_idx += 1
    return None


def _find_earliest_run_match(run, needle, part, min_pos):
    """-> earliest-ending `(start_pos, end_pos)` match in `run` with `start_pos >= min_pos`, or None."""
    min_char = _run_min_char(run, min_pos)
    if min_char is None:
        return None
    found = _find_earliest_token_span(run.tokens, needle, min_char)
    best_start, best_end = found if found is not None else (None, None)
    # A row can end at punctuation without a space (#2991).
    if part:
        raw = run.raw
        at = raw.find(part, min_char)
        while at >= 0:
            end = at + len(part)
            if best_end is not None and end >= best_end:
                break
            if ((not at or raw[at - 1] == " " or raw[at - 1] in _ROW_END_PUNCTUATION)
                    and (end == len(raw) or raw[end] == " " or raw[end - 1] in _ROW_END_PUNCTUATION)):
                best_start, best_end = at, end
                break
            at = raw.find(part, at + 1)
    if best_end is None:
        return None
    return (
        _run_char_to_pos(run, best_start, is_end=False),
        _run_char_to_pos(run, best_end, is_end=True),
    )


def _make_region_check(regions):
    """Share each row's evidence across occurrences, runs and both passes of this chunk."""
    @lru_cache(maxsize=None)
    def contains(text):
        return _region_contains_entry(regions, text)

    return contains


def _matches_row_joins(run, start, end, words):
    """Allow spaces around a dash only where it could also separate rows."""
    source = run.raw[start:end]
    if normalize_text(source) == words:
        return True

    def space_word_dash(match):
        # Use the same edge as the row search, including inside a range or URL.
        edge = bisect.bisect_left(run.word_char_offsets, start + match.start())
        return match[0] if edge in run.ambiguous_edges else " "

    return normalize_text(re.sub("[—–]", space_word_dash, source)) == words


def _find_earliest_run_place(run, text, min_pos, *, contains=None):
    """-> the first `(start_pos, end_pos)` in `run` at `>= min_pos` with the word characters of `text`, or None.

    Only the edges have to fall between words. This finds a row after any joined
    break (`Wait...go`, `Wait--go`, `(Wait.)go`), however the row spells its marks.
    For a role match, also check the joins. Exempt rows and the diagnostic
    walk only need the position.
    """
    needle, _ = _get_word_chars(text)
    min_char = _run_min_char(run, min_pos)
    if min_char is None or not needle:
        return None
    raw, offsets = run.raw, run.word_char_offsets
    words = normalize_text(text) if contains is not None else None
    at = run.word_chars.find(needle, bisect.bisect_left(offsets, min_char))
    while at >= 0:
        after = at + len(needle)
        start, end = offsets[at], offsets[after - 1] + 1
        ambiguous = at in run.ambiguous_edges or after in run.ambiguous_edges
        if (not (start and _ROW_WORD_CHAR.match(raw[start - 1])) and not _ROW_WORD_CHAR.match(raw, end)
                and (contains is None or ((not ambiguous or contains(text))
                                          and _matches_row_joins(run, start, end, words)))):
            return _run_char_to_pos(run, start, is_end=False), _run_char_to_pos(run, end, is_end=True)
        at = run.word_chars.find(needle, at + 1)
    return None


def _make_row_speller(source_text):
    """-> a function that takes row texts in reply order and returns each with its letters encoded as in `source_text` (#3246).

    `á` can be one character, or `a` and a combining mark. They are the same letter, but the checks of this module compare
    raw characters and raw offsets. A book can hold either form, or both, and a model mostly replies with the first.
    Each row is placed by its word characters, at or after the row before it. A letter that is not canonically equal to
    the one at its place, apart from its case, stays as it is, so a wrong accent is still wrong.
    """
    composed_source, source_spans = _normalized_with_offsets(source_text)
    chars, offsets = _get_word_chars(composed_source)
    # A row starts and ends at one of these. `ß` folds to two characters, and a row cannot start at the second.
    edges = [at for at, (before, offset) in enumerate(zip([-1, *offsets], offsets, strict=False))
             if before < offset and not (offset and _ROW_WORD_CHAR.match(composed_source[offset - 1]))] + [len(chars)]
    known_edges, missed, cursor = set(edges), set(), 0

    def spell(text):
        nonlocal cursor
        composed, spans = _normalized_with_offsets(text)
        needle, row_offsets = _get_word_chars(composed)
        if needle in missed:
            return text
        at = chars.find(needle, cursor)
        while at >= 0 and not (at in known_edges and at + len(needle) in known_edges):
            # Go on at the next word, not at the next letter. A long word would take quadratic time.
            at = chars.find(needle, edges[bisect.bisect_right(edges, at)])
        if at < 0:
            missed.add(needle)
            return text
        cursor = at + len(needle)
        parts, copied = [], 0
        for row_at, source_at in zip(row_offsets, offsets[at:cursor], strict=True):
            (begin, end), (low, high) = spans[row_at], source_spans[source_at]
            letter, source_letter = text[begin:end], source_text[low:high]
            if begin < copied or letter == source_letter:
                continue
            own = _get_composed_letter(letter)
            if own.lower() != _get_composed_letter(source_letter).lower():
                continue
            # The gate accepts `É` for `é`, so a letter in another case keeps its case. Only U+1FBE has no such spelling.
            cased = (source_letter, source_letter.lower(), source_letter[:1].title() + source_letter[1:], letter)
            parts += text[copied:begin], next((part for part in cased if part.lower() == source_letter.lower()
                                               and _get_composed_letter(part) == own), source_letter)
            copied = end
        return "".join(parts) + text[copied:]

    return spell


def _get_composed_letter(letter):
    return unicodedata.normalize("NFC", remove_silent_word_characters(letter))


def _spell_rows(entries, get_speller):
    """-> `entries` with the text of each row spelled by `get_speller(row)`, or `entries` itself if no text changes."""
    rows = []
    for entry in entries:
        text = entry.get("text") if isinstance(entry, dict) else None
        spell = get_speller(entry) if isinstance(text, str) else None
        spelled = spell(text) if spell else text
        rows.append(entry if spelled == text else {**entry, "text": spelled})
    return entries if all(map(operator.is_, rows, entries)) else rows


def _get_source_spelled_rows(source_text, entries):
    """-> `entries` with each letter encoded as the source encodes it, or `entries` itself if no letter differs (#3246)."""
    texts = [row["text"] for row in entries if isinstance(row, dict) and isinstance(row.get("text"), str)]
    if all(unicodedata.is_normalized("NFC", text) for text in (source_text, *texts)):
        return entries
    speller = _make_row_speller(source_text)
    return _spell_rows(entries, lambda row: speller)


def _get_role_spelled_rows(source_text, entries, quote_analysis, *, reading_policy=None):
    """-> `entries` with each SPOKEN or NARRATOR row encoded as the regions of its own role encode it (#3246).

    Only a source that holds both encodings needs this. If a row before `“Olé!”` is missing or edited, the speech can take
    the encoding of an `Olé` in the narration.
    """
    if any(unicodedata.is_normalized(form, source_text) for form in ("NFC", "NFD")):
        return entries
    regions = (quote_analysis or _split_quote_regions(source_text, reading_policy=reading_policy)[0]).get("regions") or ()
    spellers = [(role, _make_row_speller(" ".join(region["text"] for region in regions if region["type"] == role)))
                for role in ("SPOKEN", "NARRATOR")]
    return _spell_rows(entries, lambda row: next((spell for role, spell in spellers if row.get("type") == role), None))


def _find_earliest_match_in_runs(runs, item, min_pos, contains):
    """-> earliest-ending `(start_pos, end_pos)` across disjoint ordered `runs` at `>= min_pos`."""
    for run in runs:
        if run.last_region < min_pos[0]:
            continue
        found = _find_earliest_run_match(run, item.needle, item.part, min_pos)
        place = _find_earliest_run_place(run, item.part, min_pos, contains=contains)
        if place is not None and (found is None or place[1] < found[1]):
            found = place
        if found is not None:
            return found
    return None


def _make_run_matcher(runs, contains):
    """Reuse a row's failed search at or beyond the position where it failed."""
    missed_from = {}

    def find(item, min_pos):
        if item.part in missed_from and missed_from[item.part] <= min_pos:
            return None
        span = _find_earliest_match_in_runs(runs, item, min_pos, contains)
        if span is None:
            missed_from[item.part] = min_pos
        return span

    return find


# What can stand between a printed name and the mark that opens its speech (`Mara: “`, `Mara—“`).
_LABEL_COLONS, _LABEL_DASHES = " :：", ("—", "–", "-")
_LABEL_END = _LABEL_COLONS + "".join(_LABEL_DASHES)


class _RoleMatchItem(NamedTuple):
    number: int
    text: str
    needle: list
    part: str
    is_spoken: bool
    enforced: bool
    is_unadopted_single: bool


def _match_quote_region_roles(source_text, source_regions, letter_ranges, items, outside, inside, narrator_outside):
    """Match entry texts to ordered `source_regions` in monotonic token order (#3938).

    Phase 1 runs an earliest-end greedy scan over role-compatible runs, which is
    exact for existence of a non-overlapping monotonic alignment. When no valid
    alignment exists, Phase 2 aligns entries by earliest monotonic text position
    across both roles to pinpoint the misclassified or boundary-crossing rows.
    """
    letter_indices = _get_letter_region_indices(source_text, source_regions, letter_ranges)
    in_speech = _make_region_check(inside)
    placed_regions = []
    for idx, region in _iter_single_quote_regions(source_text, source_regions, in_speech):
        if region.get("source_label"):
            # The analysis removes printed names from the text. Keep their
            # positions so a label row cannot consume a later mention.
            placed_regions.append(({"type": "LABEL", "text": region["source_label"]}, False))
        placed_regions.append((region, idx in letter_indices and region["type"] == "SPOKEN"))
    source_regions = [region for region, _is_letter in placed_regions]
    letter_indices = {idx for idx, (_region, is_letter) in enumerate(placed_regions) if is_letter}
    raw_texts = [" ".join(str(region.get("text") or "").split()) for region in source_regions]
    # Identical lines share the read-only text index, never their positions.
    index_text = lru_cache(maxsize=None)(_index_run_text)

    def build_run(indices):
        return _build_region_run(indices, raw_texts, index_text=index_text)

    def fold_name(text):
        return " ".join(remove_silent_word_characters(text).translate(_APOSTROPHE_FOLD).split()).casefold()

    # A printed name is narration at its own place (#4221), and a row can join it to the narration in front of it.
    names = tuple({fold_name(region["text"]) for region in source_regions if region.get("type") == "LABEL"})
    # Only a name that the book prints with a dash (`Mara—“`) has one. Beside `Mara:`, a row `Mara—` is a speech.
    dashed_names = tuple(name.rstrip(_LABEL_END) for name in names if name.endswith(_LABEL_DASHES))

    def ends_with_name(part):
        part = fold_name(part)
        return part.rstrip(_LABEL_COLONS).endswith(names) or part.rstrip(_LABEL_END).endswith(dashed_names)

    label_runs, lead = [], []
    for idx, region in enumerate(source_regions):
        if region.get("type") == "SPOKEN":
            lead = []
            continue
        lead.append(idx)
        if region.get("type") == "LABEL" and (run := build_run(lead)) is not None:
            label_runs.append(run)
    spoken_runs = [
        run for idx, region in enumerate(source_regions)
        if region.get("type") == "SPOKEN"
        and (run := build_run((idx,))) is not None
    ]
    outside_runs = [
        run for idx, region in enumerate(source_regions)
        if region.get("type") == "NARRATOR"
        and (run := build_run((idx,))) is not None
    ]
    if letter_ranges:
        narrator_runs = []
        group = []
        for idx, region in enumerate(source_regions):
            if region.get("type") == "NARRATOR" or idx in letter_indices:
                group.append(idx)
            elif group:
                run = build_run(group)
                if run is not None:
                    narrator_runs.append(run)
                group = []
        if group:
            run = build_run(group)
            if run is not None:
                narrator_runs.append(run)
    else:
        narrator_runs = outside_runs
    # Exempt rows and diagnostics only use character positions across roles.
    all_run = _build_region_run(range(len(source_regions)), raw_texts, index_text=None)
    in_prose = _make_region_check(outside)
    in_narration = _make_region_check(narrator_outside) if letter_ranges else in_prose

    find_spoken = _make_run_matcher(spoken_runs, in_speech)
    find_outside = _make_run_matcher(outside_runs, in_prose)
    find_narrator = _make_run_matcher(narrator_runs, in_narration) if letter_ranges else find_outside
    find_label = _make_run_matcher(label_runs, in_narration)

    def find_expected(item, cur):
        if item.is_spoken:
            found = find_spoken(item, cur)
            if item.is_unadopted_single:
                alt = find_outside(item, cur)
                if alt is not None and (found is None or alt[1] < found[1]):
                    found = alt
            return found
        found = find_narrator(item, cur)
        # `Mara?` is a speech, not the printed `Mara:`, unless the narration has these words too.
        if label_runs and (in_narration(item.part) or ends_with_name(item.part)):
            label = find_label(item, cur)
            if label is not None and (found is None or label[1] < found[1]):
                return label
        return found

    def advance_exempt(item, cur):
        if not item.needle or all_run is None:
            return cur
        found = _find_earliest_run_place(all_run, item.text, cur)
        return found[1] if found is not None else cur

    cur = (0, 0)
    all_matched = True
    for item in items:
        if not item.enforced:
            cur = advance_exempt(item, cur)
            continue
        if not item.needle:
            continue
        found = find_expected(item, cur)
        if found is not None:
            cur = found[1]
        elif item.is_unadopted_single:
            continue
        else:
            all_matched = False
            break
    if all_matched:
        return {}

    role_findings = {}
    cur = (0, 0)
    for item in items:
        if not item.enforced:
            cur = advance_exempt(item, cur)
            continue
        if not item.needle:
            continue
        exp_span = find_expected(item, cur)
        find_other = find_outside if item.is_spoken else find_spoken
        in_other = in_prose if item.is_spoken else in_speech
        oth_span = find_other(item, cur)
        any_span = _find_earliest_run_place(all_run, item.text, cur) if all_run is not None else None
        # A row that lost a quoted pause can also occur intact later. Report
        # the earlier crossing and leave the later copy for its own row.
        if any_span is not None and all(
                span is None or any_span[1] < span[1] for span in (exp_span, oth_span)) and (exp_span or oth_span):
            role_findings[item.number] = {
                "code": "quote_region_misclassified",
                "entry_number": item.number,
                "message": "SPOKEN text must originate inside quotes and NARRATOR text outside quotes.",
            }
            cur = any_span[1]
        elif exp_span is not None and (oth_span is None or exp_span[1] <= oth_span[1]):
            cur = exp_span[1]
        elif oth_span is not None:
            role_findings[item.number] = {
                "code": "quote_region_misclassified",
                "entry_number": item.number,
                "message": "SPOKEN text must originate inside quotes and NARRATOR text outside quotes.",
            }
            cur = oth_span[1]
        elif item.is_unadopted_single:
            continue
        else:
            if any_span is not None:
                cur = any_span[1]
            in_expected = in_speech if item.is_spoken else in_narration
            if not in_expected(item.part) and in_other(item.part):
                role_findings[item.number] = {
                    "code": "quote_region_misclassified",
                    "entry_number": item.number,
                    "message": "SPOKEN text must originate inside quotes and NARRATOR text outside quotes.",
                }
            else:
                role_findings[item.number] = {
                    "code": "crosses_quote_boundary",
                    "entry_number": item.number,
                    "message": "Entry text crosses a dialogue quote boundary; split narration and spoken text.",
                }
    return role_findings


def _get_closed_range(text, analysis):
    """-> the range of a chunk behind the end of a speech that runs into it and before the start of one that runs out of it."""
    pairs = analysis.get("outer_quote_pairs", ())
    closers = analysis.get("outer_quote_closers", ())
    # Without a speech that runs into the chunk, only a closer that nothing opened can end one.
    ends = (set(closers) - {end for _, end, _ in pairs} if analysis.get("initial_depth") else
            [repair["offset"] for repair in analysis.get("repairs", ()) if repair["code"] == "ignored_unmatched_close_quote"])
    first = min(ends, default=None)
    if first is None or any(start < first for start, _, _ in pairs):
        if analysis.get("initial_depth"):
            return 0, 0
        first = -1
    behind = max([first, *closers]) + 1
    return first + 1, next((at for at in range(behind, len(text))
                            if text[at] in _PAIRED_QUOTE_CHARS and not _is_inch_mark(text, at, text[at])), len(text))


def _iter_term_stretches(source_text, analysis, reading_policy=None):
    """-> (start, end, terms): each stretch between speeches that holds quoted words that the narrator may say.

    A chunk edge can cut a speech and leave no doubt about the marks between its two speeches. They are read as a chunk
    of their own, where the reply decides what Auto only guesses (#4269). If marks inside the chunk are in doubt, only a
    paragraph whose quotations are all words that the narrator may say is a stretch (#4250). The paragraphs are read in
    order, as the chunks of a book are, because a term in a speech that is still open belongs to the speaker.
    `reading_policy` carries the explicit `QuoteReadingPolicy` of the caller or saved analysis (#4785).
    """
    if isinstance(reading_policy, bool):
        policy = QuoteReadingPolicy(before_settled_marks=reading_policy)
    else:
        policy = resolve_quote_reading_policy(reading_policy, analysis)
    stretch_policy = QuoteReadingPolicy(
        before_paragraph_join=policy.is_before_paragraph_join(),
        before_settled_marks=policy.is_before_settled_marks(),
        before_label_doubts=policy.before_label_doubts,
    )
    options = dict(style="", reading_policy=stretch_policy)
    if _LEADING_PAUSE_HALF.match(source_text.strip()) or _TRAILING_PAUSE_HALF.search(source_text.strip()):
        return  # Beside a pause that a chunk edge cuts, every row keeps its check (#3305, #3358).
    start, end = _get_closed_range(source_text, analysis)
    if start < end:
        # Without the break behind it, a paragraph hides a single-quoted speech that has no closer.
        text = source_text[start:end].rstrip() + "\n\n"
        reading = next(iter_chunk_quote_analyses([text], **options))
        if not reading.get("auto_quote_unverified"):
            low, terms = start, []
            for first, last, role in _get_auto_quote_gate_spans(text, reading, True)[0] or ():
                if is_narrated_term(text[first:last], role):
                    terms.append((start + first, start + last))
                    continue
                if terms:
                    yield low, start + first, terms
                low, terms = start + last + 1, []
            if terms:
                yield low, end, terms
            return
    ranges = list(iter_source_paragraph_ranges(source_text))
    readings = iter_chunk_quote_analyses(
        [source_text[start:end].rstrip() + "\n\n" for start, end in ranges], **options,
        initial_depth=analysis.get("initial_depth", 0), initial_outer_opener=analysis.get("initial_outer_opener"))
    for (start, end), reading in zip(ranges, readings, strict=True):
        spans = reading.get("auto_quote_spans") or ()
        if spans and not reading.get("auto_quote_unverified") and all(
                is_narrated_term(source_text[start + first:start + last], role) for first, last, role in spans):
            yield start, end, [(start + first, start + last) for first, last, _ in spans]


def _iter_term_paragraphs(source_text, analysis, reading_policy=None):
    """-> the range of each stretch of `_iter_term_stretches`."""
    policy = resolve_quote_reading_policy(reading_policy, analysis)
    return ((start, end) for start, end, _ in _iter_term_stretches(source_text, analysis, policy))


# The region gate checks all paired marks but these.
_GUILLEMETS = _PAIRED_QUOTE_CHARS - _QUOTE_CHARS
_WORD_STOPS = _SENTENCE_END | set(",;:")


class _DashTurnTerms(NamedTuple):
    """The quoted words that the narrator may say in a chunk with a certain dash turn (#4471)."""
    marks: Mapping     # the source offset of each quotation mark -> its term
    dashes: Mapping    # the source offset of each dash that opens a line without quotation marks -> its line
    first_words: tuple  # the first word of each dash line, or None. A line that begins with a quotation is left out.
    has_turn: bool     # False if all dash lines are credits, which the narrator says with their titles


def _get_dash_turn_terms(source_text, analysis, reading_policy=None):
    """-> the `_DashTurnTerms` of a chunk, or None without such words or such a turn or credit."""
    if isinstance(reading_policy, bool):
        policy = QuoteReadingPolicy(before_settled_marks=reading_policy)
    else:
        policy = resolve_quote_reading_policy(reading_policy, analysis)
    is_older = policy.is_before_settled_marks()
    # The older readings, from before #4605, call a credit a turn.
    credit_lines = [] if is_older else get_settled_credit_lines(
        source_text, reads_single_quotes="later_quote_reading" in analysis)
    # Where each line has its dash, its first word and its end.
    dash_lines = [] if credit_lines else [
        (match.end() - len(match.group().lstrip(_HORIZONTAL_SPACE)), match.start(1), match.end(1))
        for match in _iter_dash_lines(source_text)]
    marks = {at: first for _, _, terms in _iter_term_stretches(source_text, analysis, policy)
             for first, last in terms for at in (first, last)}
    for start, end in credit_lines:
        titles = [at for at in range(start, end) if source_text[at] in _PAIRED_QUOTE_CHARS]
        marks.update((at, titles[number - number % 2]) for number, at in enumerate(titles))
        marks.update((at, at) for at in range(start, end) if source_text[at] in "—–")
    if not marks or not (credit_lines or any(is_certain_dash_turn(source_text, *line) for line in dash_lines)):
        return None
    # The marks of a quotation decide about a dash line that begins with one, and about the dash of a line that holds one.
    return _DashTurnTerms(
        MappingProxyType(marks),
        MappingProxyType({
            at: start for start, body, end in dash_lines if _PAIRED_QUOTE_CHARS.isdisjoint(source_text[start:end])
            for at in range(start, body) if source_text[at] in "—–"}),
        tuple(_ROW_PLACEMENT_WORDS.search(source_text, body, end) for _, body, end in dash_lines
              if source_text[body] not in _PAIRED_QUOTE_CHARS),
        not credit_lines)


def _is_no_dash_turn_voiced(terms, narrated):
    """Do the narrator rows, at the places `narrated`, hold the first word of every dash line?"""
    def is_narrated(word):
        row = bisect.bisect_left(narrated, (word.start() + 1,)) - 1
        return row >= 0 and word.end() <= narrated[row][1]

    return not terms.has_turn or bool(terms.dashes) and all(word is not None and is_narrated(word) for word in terms.first_words)


def _read_without_term_marks(source_text, analysis, terms, none_voiced, auto_quote_roles, *, reading_policy=None):
    """-> (the marks that are left out, the source without them, its analysis), or None if the gate cannot read that text."""
    marks = {**terms.marks, **(terms.dashes if none_voiced else {})}
    masked = _blank_positions(source_text, marks)
    # The credits of this text have no marks left.
    context = {**analysis.get("chunk_quote_context", {}), "settled_lines": ((), _get_western_line_names(source_text))}
    if reading_policy is not None:
        policy = coerce_quote_reading_policy(reading_policy)
        if policy.is_before_settled_marks():
            context[BEFORE_SETTLED_MARKS] = True
        if policy.is_before_paragraph_join():
            context["before_paragraph_join"] = True
        if policy.before_label_doubts:
            context["before_label_doubts"] = True
    reading = _analyze_chunk_quotes(masked, context, auto_quote_roles, analysis.get("html_lines"), analysis.get("html_roles"))
    if none_voiced and _PAIRED_QUOTE_CHARS.isdisjoint(masked):
        reading["regions"] = [{"type": "NARRATOR", "text": masked}]
    if UNCLOSED_REGIONS_KEY in analysis:
        reading[UNCLOSED_REGIONS_KEY] = None  # The reply can still end a speech that lost its closer.
    # Without regions or Auto's own roles the gate checks no role, and this reading would let every reply pass.
    return (marks, masked, reading) if reading.get("regions") or reading.get("auto_quote_spans") else None


def _blank_positions(text, positions):
    """-> `text` with a space at each of `positions`.

    A stop right behind one changes places with it, so that it still ends its word.
    """
    signs = [" " if at in positions else char for at, char in enumerate(text)]
    for at in range(len(signs) - 1):
        if at in positions and signs[at + 1] in _WORD_STOPS:
            signs[at], signs[at + 1] = signs[at + 1], signs[at]
    return "".join(signs)


def get_narrated_term_reading(source_text, entries, analysis, auto_quote_roles, *, reading_policy=None):
    """-> (source, rows, analysis) without the marks of the terms that the narrator may say beside a dash turn, or None (#4471).

    Quotation marks off the dash lines show a book that marks its speech with them, where a plain dash line is narration
    (#3130). The marks of words that the narrator says show no such thing. Without them, the dash turns are read as in
    any other dash chunk. Without Auto, a reply can also narrate all dash lines, as beside the marks of a speech.
    Lexical reads the marks by rules of its own.
    """
    if not _has_strong_dash_line(source_text) or not isinstance(entries, list) or "lexical_title_context" in (analysis or {}):
        return None
    is_paste = analysis is None
    policy = (coerce_quote_reading_policy(reading_policy) if reading_policy is not None
              else DEFAULT_QUOTE_READING_POLICY if is_paste
              else get_quote_reading_policy(analysis))
    analysis = analysis or analyze_outer_quote_regions(source_text, **policy.as_standalone_kwargs(default_earlier=True))
    terms = _get_dash_turn_terms(source_text, analysis, policy)
    if terms is None:
        return None
    entries = _get_source_spelled_rows(source_text, entries)
    places = {number: place for number, _, place in _iter_entry_places(source_text, entries)
              if place and entries[number - 1].get("type") == "NARRATOR"}
    none_voiced = _is_no_dash_turn_voiced(terms, list(places.values()))
    if none_voiced and terms.has_turn and (auto_quote_roles or is_paste):
        return None  # Auto lets the reply narrate the terms anyway, so its own check of the dash lines is final.
    found = _read_without_term_marks(
        source_text, analysis, terms, none_voiced, auto_quote_roles, reading_policy=policy)
    if found is None:
        return None
    marks, masked, reading = found
    counts, rows = Counter(marks.values()), []
    guillemets = {at: at for at, char in enumerate(masked) if char in _GUILLEMETS}
    for number, entry in enumerate(entries, 1):
        if isinstance(entry, dict) and entry.get("type") == "NARRATOR":
            text, begin = str(entry.get("text") or ""), places.get(number, (None,))[0]
            if begin is not None:
                text = _blank_positions(text, _get_term_mark_positions(text, source_text, begin, marks, counts))
                entry = {**entry, "text": text}
            # The guillemets that are left must be pairs at their place in the source.
            left = {at for at, char in enumerate(text) if char in _GUILLEMETS}
            if left and (len(left) % 2 or begin is None or left != _get_term_mark_positions(
                    text, masked, begin, guillemets, Counter(guillemets.values()))):
                return None
        rows.append(entry)
    return masked, rows, reading


@lru_cache(maxsize=16)
def _get_narrated_term_dash_index(source_text, reading_policy=DEFAULT_QUOTE_READING_POLICY):
    """-> what `is_narrated_term_beside_dash_row` needs to know about a chunk, or None if no row of it can pass.

    The cache hands the same value to every caller, so nothing in it can change.
    `reading_policy` is part of the cache key so different reading policies never poison each other (#4785).
    """
    policy = coerce_quote_reading_policy(reading_policy)
    if not _has_strong_dash_line(source_text):
        return None
    # A row can encode `é` in another way than the book (#3246).
    source_text = unicodedata.normalize("NFC", source_text)
    analysis = analyze_outer_quote_regions(source_text, **policy.as_standalone_kwargs(default_earlier=True))
    # Single-quoted words can hide the dash turns from the gate, which then takes them only beside quoted speech.
    if any(source_text[start] in _SINGLE_QUOTE_OPEN_CLOSE for start, _, _ in analysis.get("outer_quote_pairs", ())):
        return None
    terms = _get_dash_turn_terms(source_text, analysis, policy)
    if terms is None:
        return None
    marks = tuple(found and (MappingProxyType(found[0]), MappingProxyType(Counter(found[0].values()))) for found in (
        _read_without_term_marks(source_text, analysis, terms, none_voiced, False, reading_policy=policy)
        for none_voiced in (False, True)))
    words, indexes = _index_placement_words(source_text)
    return source_text, (tuple(words), MappingProxyType({key: tuple(at) for key, at in indexes.items()})), terms, marks


def is_narrated_term_beside_dash_row(source_text, row_text, *, reading_policy=None):
    """True if a narrator row has quotation marks only around words that the narrator may say beside a dash turn (#4471).

    The `llm` repair asks this about each quoted narrator row, so the chunk is read once for all its rows.
    """
    index = _get_narrated_term_dash_index(source_text, coerce_quote_reading_policy(reading_policy))
    if index is None:
        return False
    source_text, words, terms, marks = index
    row_text = unicodedata.normalize("NFC", row_text)
    place = next((place for _, _, place in _iter_entry_places(source_text, [{"text": row_text}], words)), None)
    if place is None or (found := marks[_is_no_dash_turn_voiced(terms, [place])]) is None:
        return False
    return _PAIRED_QUOTE_CHARS.isdisjoint(
        _blank_positions(row_text, _get_term_mark_positions(row_text, source_text, place[0], *found)))


def _is_local_dash_paste_candidate(source_text):
    """True when a paste without saved analysis may hold #3067/#3069 dash or guillemet turns."""
    return (("—" in source_text or "–" in source_text)
            and ("«" in source_text or _has_strong_dash_line(source_text)
                 and (any(mark in source_text for mark in QUOTE_MARKS)
                      or any(mark in source_text for mark in _SINGLE_QUOTE_OPEN_CLOSE))))


def _get_typed_quote_region_findings(source_text, entries, quote_analysis, *, quoted_must_be_spoken,
                                     unquoted_must_be_narrator, model_system, reading_policy=None):
    """Return (findings, quote_gate) with telemetry local to this validation.

    NOT A FINDING - TELEMETRY. A narration-only chunk legitimately contains no
    quotes and must still pass, so the skip cannot block. It is recorded in the
    report as `quote_gate` instead, which is the difference between "checked
    and clean" and "did not check".

    THE EARLY RETURN USED TO BE SILENT. A source with no quote characters got
    `[]`, which every caller reads as "no problems found" - indistinguishable
    from a book that passed. This gate only understands paired quotes, but
    `dialogue_spans` knows two other conventions a novel can use (a leading
    em-dash, and a script-style `NAME:` label), and on such a book the gate
    would quietly check nothing at all.

    Measured 2026-08-20 over all 85 sources on this machine - the light
    novels, the saved library and PDNC - every one uses paired quotes, so this
    is latent rather than live. It is fixed anyway because a guard that
    disables itself without saying so is the shape that has already cost this
    project three separate measurements ([[Rule 8]]).
    """
    policy = resolve_quote_reading_policy(reading_policy, quote_analysis)
    unverified_prefixes = None
    unverified_ranges = []
    if quote_analysis is None and _is_local_dash_paste_candidate(source_text):
        # A paste without a saved analysis needs the same line boundaries.
        local = analyze_outer_quote_regions(
            source_text, allow_open_end=True, auto_quote_roles=False,
            **policy.as_standalone_kwargs(default_earlier=True))
        if local.get("dash_quote_marks") or local.get("unverified_quote_ranges") or local.get("reply_ranges"):
            quote_analysis = local
    single_roles = quote_analysis and (quote_analysis.get("single_quote_roles") or quote_analysis.get(SETTLED_SINGLE_ROLES_KEY))
    if single_roles and (wrong := _get_single_role_findings(
            source_text, entries, single_roles, quoted_must_be_spoken=quoted_must_be_spoken,
            unquoted_must_be_narrator=unquoted_must_be_narrator)):
        return wrong, "ran"
    if quote_analysis and quote_analysis.get("unverified_dash"):
        unverified_prefixes = (quote_analysis.get("unverified_dash_prefixes")
                               or _dash_prefixes(source_text))
        # The downgrade is per LINE, not per chunk: only the ambiguous line's
        # unverified tail is unchecked, and every confident line in the same
        # chunk keeps full region validation (#2390 review 3 finding 3).
        unverified_ranges = _dash_ranges(source_text)
        # A deferred turn with a quotation has its own reply range, without its reporting clause. A pause dash in
        # another line of the chunk must not hand that clause back to the reply.
        decided = get_range_reach((start, end) for start, end, _ in (quote_analysis or {}).get("reply_ranges", ()))
        unverified_ranges = [(start, end) for start, end in unverified_ranges if decided(end) <= start]
    # Keep the supplied depth and pairing evidence even when it has no regions.
    if quote_analysis and quote_analysis.get("unverified_carried_ranges"):
        quote_analysis = _get_carried_paragraph_reading(
            source_text, quote_analysis, model_system=model_system and any(is_model_system_row(r, True) for r in entries))
    range_analysis = quote_analysis
    if quote_analysis and not quote_analysis.get("regions"):
        quote_analysis = None
    if not quote_analysis and unverified_prefixes is None and \
            not any(char in source_text for char in _QUOTE_CHARS):
        # Without analysis, protect the opening speech even when a known
        # tag made the split confident. Leave the rest to the model.
        unverified_prefixes = _dash_openings(source_text) or None
        if unverified_prefixes is None:
            try:
                from dialogue_spans import detect_convention
                convention = detect_convention(source_text)
                if (convention == "dash_lines"
                        and not _has_strong_dash_line(source_text)):
                    # The gate only checks strong dashes. Preserve the
                    # no-convention result for weak ASCII `--` (#2447).
                    convention = None
                if (convention in (None, "paired_quotes")
                        and any(opener in source_text
                                for opener in _SINGLE_QUOTE_OPEN_CLOSE)):
                    # Nested guillemets can establish a paired-quote
                    # convention inside an outer single-quoted speech.
                    single_analysis = analyze_outer_quote_regions(
                        source_text, **policy.as_standalone_kwargs(default_earlier=True))
                    if (single_analysis.get("adopted_single_quote_spans")
                            or single_analysis.get("unresolved_single_boundary")
                            or (single_analysis.get("uncertain_single_quoted_speech")
                                and single_analysis.get("regions"))):
                        quote_analysis = single_analysis
            except Exception as exc:                        # noqa: BLE001
                return [], "skipped:error:" + type(exc).__name__
            if not quote_analysis:
                return [], "skipped:" + (convention or "none_detected")
    findings = []
    if unverified_prefixes is not None:
        # Only the text before the first interior break is unambiguous; the
        # model owns the rest of an unverified line (#2329 finding 5). A model
        # may split that opening speech into consecutive SPOKEN entries, so the
        # prefix passes when its words lie in order across them (#2390 review 2).
        for prefix in unverified_prefixes:
            if not prefix or any(_region_contains_entry([group], prefix)
                                 for group in _contiguous_spoken_groups(entries, model_system)):
                continue
            entry_number = next(
                (number for number, entry in enumerate(entries, 1)
                 if isinstance(entry, dict)
                 and _region_contains_entry([str(entry.get("text") or "")],
                                            prefix)), 1)
            findings.append({
                "code": "quote_region_misclassified", "entry_number": entry_number,
                "rule": "unverified_dash_speech",
                "message": "The opening speech of a dash line must be SPOKEN."})
    if not quote_analysis:
        if unverified_prefixes is not None:
            return findings, "ran"
        source_analysis, outside, inside = _split_quote_regions(source_text, reading_policy=policy)
        adopted_spans = None
    else:
        source_regions = quote_analysis["regions"]
        outside = [entry["text"] for entry in source_regions
                   if entry["type"] == "NARRATOR"]
        inside = [entry["text"] for entry in source_regions
                  if entry["type"] == "SPOKEN"]
        adopted_spans = quote_analysis.get("adopted_single_quote_spans")
        source_analysis = quote_analysis
    enforce_both = quoted_must_be_spoken and unquoted_must_be_narrator
    if enforce_both and source_analysis.get("unresolved_single_boundary"):
        return [{"code": "mixed_quote_region", "entry_number": 1, "rule": "unresolved_single_boundary",
                 "message": "The source does not establish where the single-quoted speech ends."}], "ran"
    if source_analysis.get("exact_displayed_object"):
        if _matches_displayed_object_entries(source_text, entries, model_system=model_system):
            return [], "ran"
        if enforce_both:
            return [{"code": "quote_region_misclassified", "entry_number": 1, "rule": "displayed_object",
                     "message": "Keep the displayed quotation in the attribution following the speech."}], "ran"
    if source_analysis.get("exact_sibling_regions") and enforce_both:
        if _matches_region_partition(source_analysis["regions"], entries, model_system=model_system):
            return [], "ran"
        return [{"code": "quote_region_misclassified", "entry_number": 1, "rule": "sibling_regions",
                 "message": "Preserve the text and roles of the separate quoted speeches."}], "ran"
    if adopted_spans is None:
        # The spans the analyzer actually adopted (Rule 15): a span it could
        # not open is not speech, so its marks are not content either.
        adopted_spans = source_analysis.get("adopted_single_quote_spans", [])
    if (adopted_spans and enforce_both
            and _matches_nested_narration_reading(source_text, entries, adopted_spans)):
        return findings, "ran"
    # Complete single-quoted speeches the analysis did not adopt (#2331
    # review 2). Only a targeted chunk reports them.
    unadopted_spans = source_analysis.get("unadopted_single_quote_spans") or []
    # In a targeted chunk the adopted span's single-quote delimiters are real
    # delimiters. A row that keeps only the nested pair as SPOKEN and puts the
    # span's own words in NARRATOR is inside out (#2331 review 4 finding 3).
    nested_pair_only = (_nested_pair_only_entries(
        entries, adopted_spans, source_text) if adopted_spans else set())
    # Only the supplied analysis knows the run's Auto policy. The fallback
    # walk cannot grant Auto exemptions to a legacy paste (#2993).
    # A narrated row can begin above the dash of such a turn. A spoken one cannot.
    quote_ranges = source_analysis.get("unverified_quote_ranges", ())
    if range_analysis:
        unverified_ranges = [*unverified_ranges, *range_analysis.get("unverified_carried_ranges", ()),
                             *((start, stop) for start, stop, *_ in (*range_analysis.get("single_speeches", ()),
                                                                     *range_analysis.get("open_single_ranges", ())))]
    speech_starts = {word.start() for start, end, _ in (range_analysis or {}).get("single_speeches", ())
                     for word in _ROW_PLACEMENT_WORDS.finditer(source_text, start, end)}
    # A remark can interrupt a speech in guillemets, and a quotation with a stop
    # inside that opens a deferred dash turn cannot become narration.
    reply_ranges = source_analysis.get("reply_ranges", ())
    for start, end, speech_first in reply_ranges:
        if speech_first and 0 <= start < end <= len(source_text):
            word = _ROW_PLACEMENT_WORDS.search(source_text, start, end)
            if word:
                speech_starts.add(word.start())
    if range_analysis and range_analysis.get("auto_quote_unpaired_ranges"):
        stretches = range_analysis["auto_quote_unpaired_ranges"]
        unverified_ranges = [*unverified_ranges, *stretches]
        for (first, stop), (second, end) in zip(stretches, stretches[1:], strict=False):
            if (stop == second and source_text[first] == source_text[second] == "“"
                    and _is_paragraph_continuation_opener(source_text, second)):
                for start, limit in ((first, stop), (second, end)):
                    word = _ROW_PLACEMENT_WORDS.search(source_text, start, limit)
                    # A misprinted closer at the end of a paragraph cannot
                    # establish speech in the next plain paragraph (#2901).
                    if word and not _BLANK_LINE.search(source_text, start, word.start()):
                        speech_starts.add(word.start())
    if range_analysis and range_analysis.get("unverified_quote_split") and range_analysis.get("unverified_carried_ranges") and not range_analysis.get("auto_quote_unpaired_ranges"):
        paired_marks = {start for start, _end, _conts in range_analysis.get("outer_quote_pairs", ())}
        paired_marks.update(range_analysis.get("outer_quote_closers", ()))
        for carried_start, _carried_end in range_analysis["unverified_carried_ranges"]:
            if carried_start <= 0:
                continue
            para_end = carried_start
            while para_end > 0 and source_text[para_end - 1] in "\r\n \t":
                para_end -= 1
            blank = None
            for match in _BLANK_LINE.finditer(source_text, 0, para_end):
                blank = match
            para_start = blank.end() if blank else 0
            for rev_open, unclosed_open in (("»", "«"), ("«", "»")):
                rev_pos = source_text.find(rev_open, para_start, para_end)
                while rev_pos != -1 and rev_pos in paired_marks:
                    rev_pos = source_text.find(rev_open, rev_pos + 1, para_end)
                if rev_pos == -1:
                    continue
                unclosed_pos = source_text.find(unclosed_open, rev_pos + 1, para_end)
                while unclosed_pos != -1 and unclosed_pos in paired_marks:
                    unclosed_pos = source_text.find(unclosed_open, unclosed_pos + 1, para_end)
                if unclosed_pos != -1:
                    unverified_ranges = [*unverified_ranges, (rev_pos, carried_start)]
                    break
    letter_ranges = (
        _get_reopened_letter_ranges(source_text) if quoted_must_be_spoken else []
    )
    if letter_ranges:
        unverified_ranges = [*unverified_ranges, *letter_ranges]
    unverified_numbers = (_get_unverified_entry_numbers(source_text, entries, unverified_ranges,
                                                         speech_starts=speech_starts, narrated_ranges=quote_ranges,
                                                         spoken_ranges=[span[:2] for span in reply_ranges])
                          if unverified_ranges or quote_ranges or reply_ranges else set())
    if range_analysis and range_analysis.get("auto_quote_unverified") and not range_analysis.get("auto_quote_spans"):
        terms = _get_unverified_entry_numbers(
            source_text, entries, (), speech_starts=speech_starts,
            narrated_ranges=_iter_term_paragraphs(source_text, range_analysis, reading_policy=policy))
        # A row without words has no place in a paragraph.
        for number in terms:
            entry = entries[number - 1]
            if isinstance(entry, dict) and _ROW_PLACEMENT_WORDS.search(str(entry.get("text") or "")):
                unverified_numbers.add(number)
    german_inches = {_number_mark_token(source_text, at)
                     for at in source_analysis.get("carried_german_inches", _classify_german_high_marks(source_text)[2])}
    content_ranges = [(start, end) for _, start, end, _ in adopted_spans]
    content_ranges.extend(source_analysis.get("quoted_term_ranges", ()))
    for start in source_analysis.get("html_lines", ()):
        end = source_text.find("\n", start)
        content_ranges.append((start, len(source_text) if end < 0 else end))
    spoken_ranges = content_ranges
    narrator_ranges = [*content_ranges, *letter_ranges] if letter_ranges else content_ranges
    narrator_outside = (
        [*outside, *_get_narrator_outside_with_letters(source_text, source_analysis["regions"], letter_ranges)]
        if letter_ranges else outside
    )
    dash_marks = set(source_analysis.get("dash_quote_marks", ()))
    # An identical term elsewhere may carry real outer delimiters, so the
    # place of a row vouches for its marks, never for its role (#3080).
    inner_marks = {at: term for term, (start, end) in enumerate(source_analysis.get("inner_quote_terms", ()))
                   for at in range(start, end) if source_text[at] in _PAIRED_QUOTE_CHARS}
    inner_counts = Counter(inner_marks.values())
    row_places = {number: place for number, _, place in _iter_entry_places(source_text, entries) if place} if inner_marks else {}
    cursor = 0
    role_items = []
    pre_findings = {}
    for number, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "")
        placed = _place_row(source_text, text, cursor) if spoken_ranges or dash_marks else None
        if placed:
            cursor = placed[1]
        entry_type = entry.get("type")
        is_spoken = entry_type == "SPOKEN"
        needle = normalize_text(text).split()
        part = " ".join(text.split())
        if is_model_system_row(entry, model_system):
            role_items.append(_RoleMatchItem(number, text, needle, part, is_spoken, False, False))
            continue
        enforce_entry = (quoted_must_be_spoken if entry_type == "NARRATOR"
                         else unquoted_must_be_narrator)
        if not enforce_entry or number in unverified_numbers:
            role_items.append(_RoleMatchItem(number, text, needle, part, is_spoken, False, False))
            continue
        if number in nested_pair_only:
            pre_findings[number] = {
                "code": "quote_region_misclassified", "entry_number": number,
                "rule": "nested_pair_only",
                "message": "SPOKEN text is only the phrase quoted inside single-quoted speech; the surrounding words are the speech.",
            }
            role_items.append(_RoleMatchItem(number, text, needle, part, is_spoken, False, False))
            continue
        expected = inside if is_spoken else narrator_outside
        other = outside if is_spoken else inside
        ranges = spoken_ranges if is_spoken else narrator_ranges
        allowed = _get_allowed_nested_quote_positions(text, ranges, source_text, placed[0] if placed else None)
        if dash_marks and placed and source_text.startswith(text, placed[0]):
            allowed.update(i for i, char in enumerate(text) if char in _QUOTE_CHARS and placed[0] + i in dash_marks)
        if is_spoken and number in row_places:
            allowed.update(_get_term_mark_positions(text, source_text, row_places[number][0], inner_marks, inner_counts))
        if _has_quote_delimiter(text, expected + other, allowed, german_inches):
            pre_findings[number] = {
                "code": "mixed_quote_region", "entry_number": number,
                "message": "An entry combines quote delimiters with narration or dialogue; split at the quote boundary.",
            }
            role_items.append(_RoleMatchItem(number, text, needle, part, is_spoken, False, False))
            continue
        is_unadopted = bool(
            is_spoken and adopted_spans and unadopted_spans
            and _matches_unadopted_single_quote_span(text, unadopted_spans, source_text)
        )
        role_items.append(_RoleMatchItem(number, text, needle, part, is_spoken, True, is_unadopted))
    role_findings = (
        _match_quote_region_roles(
            source_text, source_analysis["regions"], letter_ranges, role_items,
            outside, inside, narrator_outside,
        )
        if any(item.enforced for item in role_items)
        else {}
    )
    for item in role_items:
        finding = pre_findings.get(item.number) or role_findings.get(item.number)
        if finding is not None:
            findings.append(finding)
    return findings, "ran"


def _quote_region_findings(source_text, entries, quote_analysis=None,
                           quoted_must_be_spoken=True,
                           unquoted_must_be_narrator=True, *, model_system=False, reading_policy=None):
    """Judge the rows in the character encoding of the source, and if they fail as they are typed (#3246)."""
    def judge(rows):
        return _get_typed_quote_region_findings(
            source_text, rows, quote_analysis, quoted_must_be_spoken=quoted_must_be_spoken,
            unquoted_must_be_narrator=unquoted_must_be_narrator, model_system=model_system,
            reading_policy=reading_policy)

    spelled = _get_source_spelled_rows(source_text, entries)
    findings, quote_gate = judge(spelled)
    if findings:
        # Where a source holds a word in both encodings, a row can take the one of another copy.
        for rows in (_get_role_spelled_rows(source_text, spelled, quote_analysis, reading_policy=reading_policy), entries):
            if rows is not spelled and not (other := judge(rows))[0]:
                return other
        if quoted_must_be_spoken and unquoted_must_be_narrator:
            for text, analysis in _iter_reply_readings(
                    source_text, spelled, quote_analysis, reading_policy=reading_policy):
                other = _get_typed_quote_region_findings(
                    text, spelled, analysis, quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
                    model_system=model_system, reading_policy=reading_policy)
                if not other[0]:
                    return other
    return findings, quote_gate


# With one of these the marks give the whole chunk one split, or none, so a reply cannot choose another reading of them.
_FINAL_VERDICTS = "unresolved_single_boundary", "exact_displayed_object", "exact_sibling_regions"


def _iter_reply_readings(source_text, entries, analysis, *, reading_policy=None):
    """Yield (source, analysis) for each reading of the marks that is as good as `analysis` and that the reply can choose."""
    if not isinstance(entries, list):
        return
    if is_paste := analysis is None:
        policy = coerce_quote_reading_policy(reading_policy)
        analysis = next(iter_chunk_quote_analyses(
            [source_text], auto_quote_roles=False, style="", reading_policy=policy))
        if analysis.get("reads_settled_marks"):
            yield source_text, analysis
    context, is_auto = analysis.get("chunk_quote_context"), bool(analysis.get("later_quote_reading"))
    policy = resolve_quote_reading_policy(reading_policy, analysis)
    if (not context or policy.is_before_settled_marks() or "system_masked_source" in analysis
            or not is_auto and UNCLOSED_REGIONS_KEY not in analysis):
        return  # A saved reading and an older Auto policy keep their marks.
    if (not analysis["regions"] or any(analysis.get(key) for key in _FINAL_VERDICTS)
            or not any(isinstance(entry, dict) and entry.get("type") == "SPOKEN" for entry in entries)):
        return  # Without regions, another reading of the marks could free a dash turn. And a reply without speech chooses nothing.

    def read(text):
        return _analyze_chunk_quotes(text, context, is_auto, analysis.get("html_lines"), analysis.get("html_roles"))

    def get_places(text):
        return [(entries[number - 1].get("type"), *place) for number, _, place in _iter_entry_places(text, entries) if place]

    is_reread = analysis.get("reads_settled_marks") or LEXICAL_QUESTION_KEY in analysis
    closed, start = _get_closed_speech_source(source_text, get_places(source_text), analysis)
    if closed is not None:
        reading = read(closed)
        # The marks have to be clear in that text, or the reply still chooses between two readings of them. And in a chunk
        # that begins in a speech, no closer can change the roles of the words before its paragraph.
        length = sum(map(str.isalnum, source_text[:start])) if reading["initial_depth"] else 0
        if (reading["regions"] and _get_sign_roles(reading)[:length] == _get_sign_roles(analysis)[:length]
                and (reading.get("reads_settled_marks") or _is_split_clear(closed, start, reading, is_auto))):
            source_text, analysis, is_reread = closed, reading, True
            yield source_text, analysis
    # Auto by itself refused such a turn beside marks in doubt, so there it needs a reading that these rules gave the chunk.
    voiced = None if is_paste or is_auto and not is_reread else _get_voiced_single_source(source_text, get_places(source_text), analysis)
    if voiced is not None:
        reading = read(voiced)
        if reading["regions"] and (analysis.get("unverified_quote_split") or not reading.get("unverified_quote_split")):
            yield voiced, reading


def _get_sign_roles(analysis):
    return [region["type"] for region in analysis["regions"] for sign in region["text"] if sign.isalnum()]


def _is_split_clear(text, start, reading, auto_quote_roles):
    """Do the marks of `text` leave no doubt about its split in `reading`, at least from the paragraph at `start` on?

    A chunk edge in the middle of a speech leaves a doubt about the words before `start`, so then only the rest counts.
    """
    if reading["initial_depth"] and start:
        reading = analyze_outer_quote_regions(text[start:], auto_quote_roles=auto_quote_roles, **{
            **reading["chunk_quote_context"], "initial_depth": 0, "initial_outer_opener": None, "previous_tail": "",
            "unverified_continuation": False, "unmarked_start": False, "single_turns": ()})
    # Auto gives no quotation a role beside a speech that a chunk edge cuts, also where no mark is damaged.
    is_cut = reading["initial_depth"] or reading["final_depth"]
    return not (reading["repairs"] or reading.get("unverified_quote_split") or reading.get("auto_quote_unverified") and not is_cut)


def _is_certain_reporting_clause(tail):
    """Is `tail` a reporting clause from its first word on? In `home he said.` it begins behind a word of the speech."""
    words = tail.split(None, 1)
    return _is_mixed_sibling_reporting_tag(tail) or (
        _is_quote_reporting_tag(tail) and not (len(words) > 1 and _is_mixed_sibling_reporting_tag(words[1])))


def _get_open_speeches(text, start, end):
    """-> [(mark, opener)] of `text[start:end]`: the opener of the outer speech that is open behind each mark, or None.

    The list ends at a mark that closes nothing, because the marks behind it do not show what is open.
    """
    opened, found = [], []
    for mark in _PAIRED_MARK_RE.finditer(text, start, end):
        at = mark.start()
        level = next((level for level in reversed(range(len(opened))) if mark.group() in _closer_marks(text[opened[level]])), None)
        is_known = True
        if level is not None and _is_closer_shaped(text, at):
            del opened[level:]
        elif _closer_marks(mark.group()) and is_speech_opener_shaped(text, at):
            opened.append(at)
        else:
            is_known = bool(opened)
        found.append((at, opened[0] if opened else None))
        if not is_known:
            break
    return found


def _get_closed_speech_source(source_text, places, analysis):
    """-> (the source with a closer where the reply ends a speech that lost its own before a reporting clause, the start of
    the first such paragraph), or (None, 0) without one (#3073).

    The next paragraph can go on with such a speech, so the reply decides whether the clause is a part of it.
    """
    if not analysis.get("unverified_quote_split") or analysis.get("html_lines"):
        return None, 0
    paragraphs = list(iter_source_paragraph_ranges(source_text))
    pieces, done, first, open_speeches, closers = [], 0, 0, {}, {}
    for (kind, at, last), (next_kind, begin, _) in zip(places, places[1:], strict=False):
        start, end = paragraphs[max(bisect.bisect_left(paragraphs, (at + 1,)) - 1, 0)]
        if kind != "SPOKEN" or next_kind != "NARRATOR" or not at < begin < end:
            continue
        if start not in open_speeches:
            open_speeches[start] = _get_open_speeches(source_text, start, end)
        before = bisect.bisect_left(open_speeches[start], (begin,))
        opener = open_speeches[start][before - 1][1] if before else None
        behind = _PAIRED_MARK_RE.search(source_text, begin, end)
        if opener is None or not _is_certain_reporting_clause(source_text[begin:behind.start() if behind else end]):
            continue
        while source_text[begin - 1] in "—– \t\r\n":
            begin -= 1
        if begin < max(last, done):
            return None, 0
        if (sign := source_text[opener]) not in closers:
            # The book shows which mark closes such a speech.
            closers[sign] = next((mark.group() for mark in _PAIRED_MARK_RE.finditer(source_text) if mark.group() in _closer_marks(sign)
                                  and _is_closer_shaped(source_text, mark.start())), None) or min(_closer_marks(sign))
        first = first if pieces else start
        pieces += source_text[done:begin], closers[sign]
        done = begin
    return ("".join((*pieces, source_text[done:])), first) if pieces else (None, 0)


def _get_voiced_single_source(source_text, places, analysis):
    """-> the source with double marks around the single-quoted turns that the reply voices and may voice, or None (#4275).

    Outside Auto, double marks elsewhere in a chunk made every single-quoted turn without a tag narration. Auto lets the
    reply decide about an utterance or a thought in single quotes, and it calls a term or a title narration.
    """
    spoken = sorted((first, last) for kind, first, last in places if kind == "SPOKEN")
    marks = next((pair for pair in _DOUBLE_QUOTE_PAIRS if pair[0] != pair[1] and "„" not in pair
                  and not any(mark in source_text for mark in pair)), None)
    if not spoken or marks is None or not any(source_text[start] in _SINGLE_QUOTE_OPEN_CLOSE
                                              for start, _, _ in analysis.get("outer_quote_pairs", ())):
        return None
    reading = _analyze_chunk_quotes(source_text, analysis["chunk_quote_context"], True,
                                    analysis.get("html_lines"), analysis.get("html_roles"))
    spans = _get_auto_quote_gate_spans(source_text, reading, True)[0] or [
        (start, end, None) for start, end, _ in analysis["outer_quote_pairs"]]
    signs = list(source_text)
    for start, end, role in spans:
        row = bisect.bisect_left(spoken, (end,)) - 1  # the last spoken row that begins before the end of the quotation
        if start < 0 or source_text[start] not in _SINGLE_QUOTE_OPEN_CLOSE or row < 0 or spoken[row][1] <= start:
            continue
        if isinstance(role, OpenSpeech):
            # The reply ends the speech at one of the marks that can end it, or runs with it to the end.
            end = next((at for at in sorted(role.ends) if at >= spoken[row][1]), len(source_text) if role.runs_on else None)
            if end is None:
                return None
        elif role != "SPOKEN" and (role is not None or not is_utterance_shaped(source_text, start, end)):
            return None
        if not _PAIRED_QUOTE_CHARS.isdisjoint(source_text[start:end]):
            continue
        signs[start] = marks[0]
        signs[end:end + 1] = marks[1:] if end < len(source_text) else ""
    return "".join(signs) if "".join(signs) != source_text else None


def _place_row(source_text, text, start=0):
    """-> (offset, end) of `_find_row_offset`'s placement, or None."""
    for candidate in (text.strip(), text.strip().strip("".join(_QUOTE_CHARS)).strip()):
        if candidate:
            offset = source_text.find(candidate, start)
            words = candidate.split()
            if len(words) > 1 and source_text.find(words[0], start, len(source_text) if offset < 0 else offset) != -1:
                # The row can join two lines of the source. An earlier copy that wraps is as good as a later one that does not (#3193).
                wrapped = re.compile(r"\s+".join(re.escape(word) for word in words)).search(
                    source_text, start, len(source_text) if offset < 0 else offset)
                if wrapped:
                    return wrapped.span()
            if offset != -1:
                return offset, offset + len(candidate)
    words = _ROW_WORDS.findall(text)[:6]
    for count in range(len(words), 1, -1):
        match = re.compile(r"(?<!\w)" + r"\W+".join(map(re.escape, words[:count]))).search(source_text, start)
        if match:
            return match.start(), match.end()
    return None


_ROW_WORDS = lazy_compile(r"\w+(?:['’-]\w+)*")
