"""Unicode, normalization, comparison-view, and matcher helpers for preflight.

Lowest layer of the script preflight split (#4261); imports no sibling
preflight modules.
"""

import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from functools import lru_cache

from silent_word_characters import (
    SILENT_WORD_CHARACTERS, WORD_BOUNDARIES, ZERO_WIDTH_JOINER,
    ZERO_WIDTH_NON_JOINER, remove_silent_word_characters)
from source_normalization import iter_source_paragraph_ranges
from utils import get_unsafe_text_controls


_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
# `\w` includes UNDERSCORE, and Project Gutenberg marks italics with it:
# the source says "explain _myself_", so the token was "_myself_" and never
# matched the model's "myself". 23 of the 28 public-domain novels use the
# convention, so every one of them was being measured against a source whose
# emphasised words could not be matched.
#
# Alice in Wonderland was discarded over exactly this - all 919 entries, all
# 25 chunks generated - because a duplicated pair scored "not in the source"
# when the only difference was two underscores the model correctly dropped.
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FRONT_MATTER_RE = re.compile(
    r"\b(?:copyright|all rights reserved|isbn(?:-1[03])?|table of contents)\b",
    re.IGNORECASE,
)
_NARRATION_RE = re.compile(
    r"\b(?:he|she|they|subaru|emilia)\s+(?:said|asked|replied|thought|looked|felt|was|were)\b",
    re.IGNORECASE,
)
_SCRIPT_PREFIXES = ("LATIN", "CYRILLIC", "HIRAGANA", "KATAKANA", "CJK",
                    "ARABIC", "HEBREW", "HANGUL", "GREEK", "THAI")

# Two digit TOKENS can be two fragments of ONE numeral ("1 000", "5-6"), and
# the duplicate gate must not credit either fragment. Crossing a line is not
# joining a numeral, though: a digit that opens a line after a line that ended
# in a number is a new line, not the far half of a number (#2304 gate 3).
# \n, \r, U+2028 and U+2029 are the project's line endings; \x0b, \x0c, \x85
# and the three C0 information separators \x1c-\x1e are line endings in
# Python's ``str.splitlines`` (readers do not all agree) although the
# paragraph iterator treats them as horizontal space, so no numeral joins
# across any of them.
_NUMBER_GAP_LINE_BREAKS = "\n\r\u2028\u2029\x0b\x0c\x85\x1c\x1d\x1e"
# Range and clock marks join two digit tokens into one numeral ONLY when the
# mark touches both digits. A SPACED mark is sentence punctuation, not a range
# or a clock: "1914 — 5" is a year and a separate number, and "12: 5" is a
# count and a new sentence. A slash follows the same rule as every other mark:
# glued "5/6" is a ratio and joins, while a spaced "12 / 5" (a ratio or quoted
# verse) is punctuation. Glued hyphen, en dash, em dash, figure dash, minus,
# Gutenberg's double hyphen, ASCII tilde, wave dash, fullwidth tilde and slash
# are ranges; a glued colon is a clock. (#2304 gate 4 L1/L2, gate 5 L3 - one
# glued-only rule for every mark.)
_NUMERAL_GAP_MARKS = frozenset((
    "-", "--", "\u2013", "\u2014", "\u2012", "\u2212",
    "~", "\u301c", "\uff5e", "/", ":"))
# Whitespace that is NOT a line break: the same-line spacing the mark rule
# rejects. Kept as its own list so narrowing the line-break guard cannot turn
# a break into a horizontal space. Python's ``str.strip`` removes \x1f as
# whitespace too, so it is spacing here; leaving it out made a mark beside it
# look glued (#2304 gate 6 L1).
_HORIZONTAL_GAP_SPACES = frozenset(
    " \t\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008"
    "\u2009\u200a\u202f\u205f\u3000\x1f")


def _number_gap_line_breaks(gap):
    """The line-break sequences inside a gap, CRLF counted as one break.

    The characters are the project's line endings plus the vertical controls
    and C0 information separators that Python's ``str.splitlines`` breaks on
    (#2304 gate 3, gate 6 L1). The paragraph iterator,
    ``source_normalization.iter_source_paragraph_ranges``, reads those
    controls as horizontal space, so they end a numeral here without ending a
    paragraph there. ``\r\n`` is one ending even though it is two characters, so a single
    Windows wrap is one break and not the blank line a page number needs.
    """
    breaks = []
    index = 0
    while index < len(gap):
        if gap.startswith("\r\n", index):
            breaks.append("\r\n")
            index += 2
            continue
        if gap[index] in _NUMBER_GAP_LINE_BREAKS:
            breaks.append(gap[index])
        index += 1
    return breaks


def _raw_number_gap(source_text, comparison_text, start, stop, gap,
                    word_boundaries, offsets):
    """The untouched source gap when the comparison offsets still point at it.

    The comparison key maps a word boundary (U+200B) to an ordinary space, so
    an invisible boundary between a digit and its mark looks exactly like real
    spacing there. The raw slice decides it: ``5\\u200b-6`` is a glued range
    whose mark a reader sees touching the digit. Folding can change the source
    length anywhere in the book - before OR after this gap - so the comparison
    offsets are not source offsets; ``offsets`` (``_comparison_offset_map``)
    maps each one back. The slice is returned only when folding it reproduces
    the comparison gap exactly; otherwise the caller falls back to the
    comparison gap's spacing.
    """
    if source_text == comparison_text or offsets is None:
        return None
    raw = source_text[offsets[start]:offsets[stop]]
    if _comparison_text(raw, word_boundaries=word_boundaries) != gap:
        return None
    return raw


_COMBINING_MARK_WORD_PATTERN = None
# Apostrophe-like characters that are the same typography to a reader: ASCII
# apostrophe, curly single quotes, grave/acute accents and a modifier letter.
_APOSTROPHE_VARIANTS = "'\u2018\u2019\u0060\u00b4\u02bc"
_APOSTROPHE_FOLD = str.maketrans({character: "'" for character in _APOSTROPHE_VARIANTS})
_INTRAWORD_APOSTROPHE_RE = re.compile(r"(?<=\w)'(?=\w)")
_INTRAWORD_APOSTROPHE_VARIANT_RE = re.compile(
    rf"(?<=\w)[{re.escape(_APOSTROPHE_VARIANTS)}](?=\w)")
_FORMAT_TRANSLATIONS = None


def ensure_format_translations():
    """Build the two comparison views of Unicode format characters (category Cf).

    ONE definition of which Cf characters break a word and which only vanish
    (#2316's ``silent_word_characters``). ``WORD_BOUNDARIES`` (U+200B) is a word
    break: the "space" view maps it to a space, so "Go\\u200bhome" and "Go home"
    tokenise the same way, while the "fused" view deletes it, so the same source
    also matches "Gohome". ``SILENT_WORD_CHARACTERS`` (U+00AD, U+2060) are
    deleted in both views: they sit inside a word.

    ZWNJ (``ZERO_WIDTH_NON_JOINER``) is lexical (#2316), so it is kept inside
    the token rather than deleted; ZWJ (``ZERO_WIDTH_JOINER``) is a
    glyph-joining hint and is deleted, because a Devanagari conjunct spelled
    with and without it is the same word. The remaining Cf characters (BOM,
    bidi controls) are in neither of #2316's sets because they are
    directional. The duplicate key keeps its previous treatment of them -
    deletion, which joins, never breaks, a word - so this change is only
    about the boundary characters (#2293).

    Built once, from the Unicode database, because a per-character category
    lookup costs about 0.2 s per megabyte.
    """
    global _FORMAT_TRANSLATIONS
    if _FORMAT_TRANSLATIONS is None:
        spaced = {character: " " for character in WORD_BOUNDARIES}
        fused = {character: None for character in WORD_BOUNDARIES}
        for character in SILENT_WORD_CHARACTERS:
            spaced[character] = None
            fused[character] = None
        for character in (ZERO_WIDTH_JOINER,):
            spaced[character] = None
            fused[character] = None
        for code in range(0x110000):
            character = chr(code)
            if character in spaced or character in (
                    ZERO_WIDTH_NON_JOINER, ZERO_WIDTH_JOINER):
                continue
            if unicodedata.category(character) != "Cf":
                continue
            spaced[character] = None
            fused[character] = None
        _FORMAT_TRANSLATIONS = (str.maketrans(spaced), str.maketrans(fused))
    return _FORMAT_TRANSLATIONS


def remove_format_characters(text, *, word_boundaries="fused"):
    """Delete the Cf characters that vanish from a comparison key.

    ``word_boundaries="space"`` keeps a boundary character as a word break;
    "fused" deletes it so the two words it separated compare as one. ZWNJ is
    lexical and kept in both views. Comparison only; stored text, reported
    offsets and hashes are untouched.
    """
    spaced, fused = ensure_format_translations()
    return text.translate(spaced if word_boundaries == "space" else fused)


def ensure_combining_mark_word_pattern():
    """Return a regex that treats a combining mark as part of the word it follows.

    _WORD_RE cannot match a mark, so Thai "แล้ว" splits into "แล" and "ว"; the
    split then lands differently in source and output and a faithful re-split
    fuses differently. Built once from the Unicode database, because a
    per-character category lookup costs about 0.2 s per megabyte.
    """
    global _COMBINING_MARK_WORD_PATTERN
    if _COMBINING_MARK_WORD_PATTERN is None:
        ranges, start, previous = [], None, None
        for code in range(0x110000):
            if 0xD800 <= code <= 0xDFFF:
                continue
            if unicodedata.category(chr(code))[0] != "M":
                if start is not None:
                    ranges.append((start, previous))
                    start = previous = None
                continue
            if start is None:
                start = previous = code
            elif code == previous + 1:
                previous = code
            else:
                ranges.append((start, previous))
                start = previous = code
        if start is not None:
            ranges.append((start, previous))
        marks = "".join("\\U%08x" % first if first == last
                        else "\\U%08x-\\U%08x" % (first, last)
                        for first, last in ranges)
        _COMBINING_MARK_WORD_PATTERN = re.compile(
            r"[^\W_](?:[^\W_]|[%s]|%s)*"
            % (marks, re.escape(ZERO_WIDTH_NON_JOINER)), re.UNICODE)
    return _COMBINING_MARK_WORD_PATTERN


def _character_script(character):
    name = unicodedata.name(character, "")
    return next((prefix for prefix in _SCRIPT_PREFIXES if name.startswith(prefix)), None)


def get_unicode_scripts(text):
    """Read the Unicode script identities of this exact text snapshot."""
    return frozenset(script for char in str(text or "")
                     if (script := _character_script(char)))


def audit_unicode_text(text, source_text=None, *, source_scripts=None):
    """Describe Unicode scripts and source-unsupported characters without mutation."""
    text = str(text or "")
    scripts = sorted(get_unicode_scripts(text))
    if source_scripts is None:
        source_scripts = get_unicode_scripts(source_text)
    introduced = (sorted(set(scripts) - source_scripts) if source_text is not None
                  else sorted(set(scripts) - {"LATIN"}))
    controls = get_unsafe_text_controls(text)
    mixed = []
    for match in _WORD_RE.finditer(text):
        word_scripts = sorted(get_unicode_scripts(match.group()))
        if "LATIN" in word_scripts and len(word_scripts) > 1:
            mixed.append({"text": match.group(), "scripts": word_scripts,
                          "offset": match.start()})
    return {"normalization": "NFC", "is_nfc": text == unicodedata.normalize("NFC", text),
            "scripts": scripts, "introduced_scripts": introduced,
            "replacement_character_count": text.count("\ufffd"),
            "unsafe_controls": controls,
            "format_controls": sorted({f"U+{ord(char):04X}" for char in text
                                       if unicodedata.category(char) == "Cf"}),
            "mixed_script_words": mixed}


def is_possible_misattributed_narration(text, speaker):
    return (bool(speaker) and speaker.casefold() not in {"narrator", "narration"}
            and bool(_NARRATION_RE.search(text)))


def _normalize(value):
    # One order everywhere (#2316): delete the silent characters first, then
    # NFC, so a base letter and a combining mark on either side of one compose.
    return " ".join(unicodedata.normalize(
        "NFC", remove_silent_word_characters(value)).split()).casefold()


def get_normalized_word_tokens(value):
    """Read immutable word tokens using the existing preflight normalization."""
    return tuple(_WORD_RE.findall(_normalize(value)))


def _normalize_words(value):
    return " ".join(get_normalized_word_tokens(value))


def _comparison_text(text, *, word_boundaries="space"):
    # Transformation shared by the one comparison key. NFKC folds compatibility
    # typography ("ＯＫ" -> "OK"); Cf characters are invisible, so a
    # WORD_BOUNDARIES character is a word break in the default "space" view and
    # the fused view deletes it (#2316, #2293); every apostrophe variant folds
    # to ASCII before the intraword rule. Line endings stay intact here because
    # get_comparison_tokens_and_gaps decides from the project's paragraph
    # definition whether a break lets its neighbours fuse. Comparison only:
    # stored text, reported offsets and hashes are untouched.
    text = str(text or "")
    if text.isascii():
        if "`" in text:
            text = text.replace("`", "'")
        text = text.lower()
        if "'" in text:
            text = _INTRAWORD_APOSTROPHE_RE.sub("", text)
        return text
    text = remove_format_characters(
        unicodedata.normalize("NFKC", text.translate(_APOSTROPHE_FOLD)),
        word_boundaries=word_boundaries)
    # NFC before and after casefold: deleting a silent character can expose a
    # composable base+mark, and casefold itself can produce or decompose a mark
    # ("İ".casefold() == "i\u0307", Greek iota subscript), so NFC after folding
    # is what makes one word spelled two ways comparable.
    text = unicodedata.normalize(
        "NFC", unicodedata.normalize("NFC", text).casefold())
    if "'" in text:
        text = _INTRAWORD_APOSTROPHE_RE.sub("", text)
    return text


def _comparison_offset_map(source_text, comparison_text, word_boundaries):
    """Map each comparison-text offset back to the source offset it came from.

    Folding is not length-preserving: NFKC expands a ligature (``ﬁ`` ->
    ``fi``), casefold expands ``ß`` to ``ss``, and an intraword apostrophe is
    deleted, so a comparison offset is not a source offset. The map is built
    one character cluster at a time (a character with the combining marks that
    can compose with it) so NFC sees the same cluster the whole text did. It is
    accepted only when it reproduces the comparison text's length exactly;
    otherwise None is returned and the caller keeps the comparison spacing
    rather than risk a wrong slice. A character that composes only with a
    neighbour which is not a combining mark - halfwidth katakana with a voiced
    mark U+FF9E/U+FF9F (Lm, not M) and conjoining Hangul jamo - is one such
    case, so the cluster walk asks the fold itself whether the pair composes.
    Only the offsets have to be right: a context-dependent character fold (a
    word-final Greek sigma) maps to the right source position even when its
    character differs.
    """
    positions = []
    folded_parts = []
    index = 0
    length = len(source_text)
    while index < length:
        stop = index + 1
        # Only a non-ASCII character can compose or be a combining mark; skip
        # the lookups for the common ASCII text.
        while stop < length and source_text[stop] > "\x7f":
            if (unicodedata.combining(source_text[stop])
                    or unicodedata.category(source_text[stop]).startswith("M")
                    or _folds_with_neighbour(source_text[index:stop],
                                             source_text[stop],
                                             word_boundaries)):
                stop += 1
            else:
                break
        folded = _folded_comparison_cluster(source_text[index:stop],
                                            word_boundaries)
        folded_parts.append(folded)
        positions.extend([index] * len(folded))
        index = stop
    folded_text = "".join(folded_parts)
    if len(folded_text) != len(comparison_text):
        # The intraword apostrophe is removed only after folding, so a
        # per-cluster fold keeps one that the whole text deleted.
        removed = {match.start()
                   for match in _INTRAWORD_APOSTROPHE_RE.finditer(folded_text)}
        if not removed or len(folded_text) - len(removed) != len(comparison_text):
            return None
        positions = [position for offset, position in enumerate(positions)
                     if offset not in removed]
    if len(positions) != len(comparison_text):
        return None
    return positions + [len(source_text)]


@lru_cache(maxsize=8192)
def _folded_comparison_cluster(cluster, word_boundaries):
    """One cluster's fold, cached: a book repeats few distinct clusters."""
    return _comparison_text(cluster, word_boundaries=word_boundaries)


@lru_cache(maxsize=8192)
def _folds_with_neighbour(cluster, following, word_boundaries):
    """Whether `following` folds into `cluster` as one character cluster.

    The composition test is the fold itself: a pair that folds shorter than its
    two parts is one cluster to the whole-text fold, whatever its Unicode
    categories say. That keeps the offset map in step for halfwidth katakana
    plus a voiced mark and for conjoining Hangul jamo, which compose under
    NFKC but are not combining marks (#2462 r9 N4). Composition never lengthens
    a fold, so "shorter than the parts" cannot fire on an ordinary neighbour.
    """
    return (len(_folded_comparison_cluster(cluster + following,
                                           word_boundaries))
            < len(_folded_comparison_cluster(cluster, word_boundaries))
            + len(_folded_comparison_cluster(following, word_boundaries)))


def _comparison_word_pattern(text):
    # _WORD_RE cannot match a mark, so ASCII keeps it. A mark belongs to the
    # word it follows, so a mark inside a word never moves a token boundary.
    # Marks stay in the token, not dropped: Thai ก่า and ก้า are different
    # words, as are pointed and unpointed Hebrew.
    return _WORD_RE if text.isascii() else ensure_combining_mark_word_pattern()


def get_comparison_word_view(text, *, word_boundaries="space"):
    """THE comparison key; the duplicate gate and word coverage both use it."""
    text = _comparison_text(text, word_boundaries=word_boundaries)
    return " ".join(_comparison_word_pattern(text).findall(text))


def _gap_is_one_paragraph(gap):
    """Whether a whitespace gap between two tokens stays inside one paragraph.

    The project's paragraph iterator is the only definition: a gap that holds a
    paragraph break (a blank line or U+2029) becomes two spans once a word
    follows it, while a soft wrap stays one. A gap of ASCII spaces cannot hold
    a break - a paragraph break needs a line ending - so the common case never
    calls the iterator.

    An invisible character does not make a blank line a wrap. ZWNJ is kept in
    the comparison key while every other Cf character has already been deleted,
    so a line holding only one of them used to be a wrap in one spelling and a
    paragraph break in the other. Cf characters are not whitespace to the
    iterator, so they are removed before the question is asked: a blank line is
    blank whatever invisible character it carries.
    """
    if not gap.strip(" "):
        return True
    visible = gap if gap.isascii() else "".join(
        character for character in gap
        if unicodedata.category(character) != "Cf")
    return len(list(iter_source_paragraph_ranges(visible + "x"))) == 1


def get_comparison_tokens_and_gaps(text, *, word_boundaries="space",
                                   comparison_text=None, token_spans=None):
    """Comparison-key tokens and whether each gap may fuse its two neighbours.

    ``token_spans``, when given, receives each token's ``(start, end)`` offset
    in the comparison text, so a caller can ask what characters sit beside a
    token (the number rule's whole-numeral test needs exactly that).

    A gap is fusable only when it holds whitespace (or a ZWNJ, treated as an
    optional separator) and no paragraph break: punctuation keeps two lines
    apart even though the key drops the punctuation itself, and the words on
    either side of a paragraph break are separate lines. The break decision is
    the project's ONE paragraph definition, ``iter_source_paragraph_ranges``: a
    single line ending (\\n, \\r\\n, \\r, U+2028) is a soft wrap and its words
    may fuse for capacity, while a blank line or U+2029 ends a paragraph and
    never fuses (#2293). Other Unicode whitespace (\\x0b, \\x0c, \\x1c-\\x1e,
    \\x85) is not a line ending to that definition, so it is treated like the
    horizontal space it is - but when one of them sits between two line
    endings, the gap is a blank line and does not fuse.
    """
    text = (_comparison_text(text, word_boundaries=word_boundaries)
            if comparison_text is None else comparison_text)
    tokens, fusable = [], []
    previous_end = 0
    for match in _comparison_word_pattern(text).finditer(text):
        if tokens:
            gap = text[previous_end:match.start()]
            fusable.append(all(
                character.isspace() or character == ZERO_WIDTH_NON_JOINER
                for character in gap) and _gap_is_one_paragraph(gap))
        else:
            fusable.append(False)
        tokens.append(match.group())
        if token_spans is not None:
            token_spans.append(match.span())
        previous_end = match.end()
    return tokens, fusable


_CF_SEPARATION_TABLE = None


def _cf_as_space(text):
    """Return the text with every invisible format character (Cf) as a space.

    Every Cf character is invisible - U+200B ZWSP, U+200C ZWNJ, U+200D ZWJ,
    U+2060 word joiner, U+FEFF BOM, the bidi controls and the rest - so a line
    and a source copy it claims must compare the same way whichever of them
    sits between two words or inside one. The spelling key joins the normalized
    words; copy claiming splits them on both sides. Both sides run through this
    one definition, or the verdict depends on which spelling the script
    happened to emit (#2462).

    The table is reused from ensure_format_translations' cached Cf inventory
    (plus the two characters it excludes, ZWNJ and ZWJ) rather than scanning
    the Unicode database again; the category check keeps it exactly the Cf set.
    """
    global _CF_SEPARATION_TABLE
    if text.isascii():
        return text
    if _CF_SEPARATION_TABLE is None:
        spaced, _fused = ensure_format_translations()
        characters = {chr(code) for code in spaced}
        characters.update((ZERO_WIDTH_NON_JOINER, ZERO_WIDTH_JOINER))
        _CF_SEPARATION_TABLE = str.maketrans({
            character: " " for character in characters
            if unicodedata.category(character) == "Cf"})
    return text.translate(_CF_SEPARATION_TABLE)


def _boundary_insensitive_key(phrase):
    """Spelling-independent key shared by variants of one line."""
    return "".join(_cf_as_space(phrase).split())


# Terminal marks that end a sentence in the scripts the comparison key accepts.
# A fused run of source words may not cross one: "Now. Here" is two sentences,
# never the line "Nowhere", however the spelling key joins their words. The set
# is enumerated, not Unicode sentence-break complete: the ellipsis, the
# fullwidth and halfwidth forms, the Devanagari dandas, the Arabic question mark
# and Urdu full stop, the interrobang, the reversed question mark and the
# Ethiopic full stop are listed beside ".", "!" and "?".
#
# The Greek question mark U+037E is deliberately absent. NFKC folds it to ";"
# before the comparison view sees it, and ";" is not a sentence end in the
# spelling key's view, so an entry here can never match a gap: it is inert, and
# no test could tell it apart from its own removal.
_SENTENCE_ENDS = frozenset(
    ".!?\u2026\u3002\uff61\uff01\uff1f\u0964\u0965\u061f\u06d4"
    "\u203d\u2e2e\u1362")


def _fused_run_gap_joins(gap):
    """Whether two source words divided by `gap` may join one fused run.

    The run must stay inside one source line and one sentence. The project's one
    line definition, `_gap_is_one_paragraph`, is the line test: a soft wrap stays
    one line, a blank line or U+2029 ends it. A sentence end in the gap stops the
    run too. Every other separator - space, hyphen, dash, comma, a Cf character -
    may join, because the spelling key itself already treats it as one separator
    for the same line (#2462 gate B1).
    """
    return (_gap_is_one_paragraph(gap)
            and _SENTENCE_ENDS.isdisjoint(gap))


def _emitted_sentence_offsets(text, word_boundaries="space"):
    """Key offsets where an emitted spelling separates two words with a sentence end.

    The offset is measured the way `_boundary_insensitive_key` measures the
    group key, so it can be compared with the fused run's position: the
    comparison words before the mark, with every Cf character read as a
    separator. A sentence mark that belongs to the emitted line itself sits at
    one of these offsets, and the run may cross there (gate 3 B1: "Mr. Brown",
    "Stop. To-day"). A mark the line does not carry is never in the set, so
    `"Now. Here"` cannot become the line `"Nowhere"`.
    """
    comparison = _comparison_text(text, word_boundaries=word_boundaries)
    spans = []
    tokens, _fusable = get_comparison_tokens_and_gaps(
        text, comparison_text=comparison, token_spans=spans)
    offsets = set()
    length = 0
    for index in range(len(tokens) - 1):
        length += len(_boundary_insensitive_key(tokens[index]))
        if not _SENTENCE_ENDS.isdisjoint(comparison[spans[index][1]:spans[index + 1][0]]):
            offsets.add(length)
    return offsets


def _build_boundary_insensitive_matcher(source_text, *, comparison_text=None):
    comparison = (comparison_text if comparison_text is not None
                  else _comparison_text(source_text))
    token_spans = []
    tokens, fusable = get_comparison_tokens_and_gaps(
        source_text, comparison_text=comparison, token_spans=token_spans)
    fused_parts = []
    start_to_index = {}
    end_to_index = {}
    bad_boundaries = []
    offset = 0
    for index, token in enumerate(tokens):
        if index and not fusable[index]:
            bad_boundaries.append(offset)
        stripped = token.replace(ZERO_WIDTH_NON_JOINER, "")
        start_to_index[offset] = index
        fused_parts.append(stripped)
        offset += len(stripped)
        end_to_index[offset] = index + 1
    fused_source = "".join(fused_parts)

    def match_occurrences(phrase):
        target = _boundary_insensitive_key(phrase)
        if not target:
            return 0, Counter(), set()
        count = 0
        whole_tokens = Counter()
        claimed_indices = set()
        search_from = 0
        while True:
            # The fused source is scanned in C; Python only validates a hit's
            # two ends and the punctuation/line-break gaps inside it.
            start = fused_source.find(target, search_from)
            if start < 0:
                return count, whole_tokens, claimed_indices
            stop = start + len(target)
            boundary = bisect_right(bad_boundaries, start)
            tok_start = start_to_index.get(start)
            tok_stop = end_to_index.get(stop)
            if (tok_start is not None and tok_stop is not None
                    and (boundary == len(bad_boundaries)
                         or bad_boundaries[boundary] >= stop)):
                count += 1
                if tok_stop - tok_start == 1:
                    whole_tokens[tokens[tok_start]] += 1
                claimed_indices.update(range(tok_start, tok_stop))
                search_from = stop
            else:
                search_from = start + 1

    # The matcher has already tokenized this source and classified every gap;
    # the fused-run pass reuses that one walk instead of paying for a second.
    # These attributes are the matcher's own analysis, never a caller value.
    match_occurrences.source_comparison = comparison
    match_occurrences.source_tokens = tokens
    match_occurrences.source_token_spans = token_spans
    return match_occurrences


def get_boundary_insensitive_counter(source_text):
    """Count source copies of a line however its word boundaries are spelled.

    ONE rule: a line is the same line with a space, with U+200B, or fused, so a
    copy is counted when consecutive source tokens concatenate to the phrase
    and both ends sit on token boundaries. Tokens fuse across whitespace within
    a paragraph - including a soft-wrapped line ending - but punctuation and a
    paragraph break (a blank line or U+2029) still separate lines, and copies
    may not overlap, so capacity can never exceed the number of source copies
    the book actually carries. Every invisible format character (Unicode
    category Cf) is an optional separator here, in the phrase as well as the
    source: the primary key keeps ZWNJ inside its word, but a line written with
    "می" + ZWNJ + "روم" and one written "میروم" (or "می روم") are the same line
    for capacity (#2293), and U+200B, U+200D, U+2060, U+FEFF and the soft
    hyphen behave the same way in both the counter's phrase and its source
    (#2462 gate 4 N2).
    """
    match_occurrences = _build_boundary_insensitive_matcher(source_text)
    return lambda phrase: match_occurrences(phrase)[0]


def _finding(severity, code, message, entry_numbers=None, **details):
    result = {"severity": severity, "code": code, "message": message}
    if entry_numbers:
        result["entry_numbers"] = entry_numbers
    if details:
        result["details"] = details
    return result
