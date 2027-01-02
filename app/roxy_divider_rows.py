"""Scene-break and divider-row classification helpers."""

import bisect
import functools
import itertools
import operator
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from collections.abc import Mapping
from sieg_chunk_analysis import as_chunk_analysis
from lazy_regex import lazy_compile
from recall_core import tokens
from scene_breaks import is_scene_break_ornament
from silent_word_characters import remove_silent_word_characters
from speech_policy import MUSIC_CHARS, SCENE_BREAK_MARKER, SPEECH_BREAKS, get_scene_break_text
from zenith_text_normalization import _APOSTROPHE_VARIANTS
from bracket_roles import BRACKET_SHAPES, is_model_system_row
from dialogue_spans import BLANK_LINE as _BLANK_LINE

from roxy_quote_vocabulary import (
    _AUTO_WORDS,
    _BEFORE_OPENER,
    _FULL_STOP,
    _PAIRED_QUOTE_CHARS,
    _PAUSE_OPENER,
    _QUOTE_CHARS,
    _SIGN_BEHIND_CLOSER,
    _SINGLE_QUOTE_MARKS,
    _STRAIGHT_SINGLE_ELISION,
)
from roxy_single_quote_spans import (
    DashSpeech,
    OpenSpeech,
    ReplyRange,
    _get_auto_quote_gate_spans,
    _is_single_opener_behind_word,
    _is_unreadable_auto_row,
    is_apostrophe_shaped,
)
from roxy_quote_regions import analyze_outer_quote_regions
from roxy_system_quotes import _fold_word_text, _get_folded_word_offsets

_PAUSE_MARK = lazy_compile(_BEFORE_OPENER + _PAUSE_OPENER)


# What a reply can spell another way than the book: a quotation mark, an apostrophe, a run of dots and a run of dashes.
_SPELLING_PIECE = lazy_compile(
    rf"(?P<mark>[{re.escape(''.join(sorted(_PAIRED_QUOTE_CHARS.union(_APOSTROPHE_VARIANTS))))}])"
    r"|(?P<dots>[.⋯‥]*[…⋯‥][.…⋯‥]*|\.(?:[^\S\n]*\.)+)|(?P<dash>[—–―‒-]+)|[^\w\s]")
_SPELLING_FOLDS = {"mark": "", "dots": "…", "dash": "—"}
# In a copy `“` and `”` are the outer marks and nothing else. A speech ends with its paragraph at the latest.
_COPY_SPEECH = lazy_compile(r"“((?:[^“”\n]|\n(?!\s*\n))*)")
_SPACED_STOP = lazy_compile(rf"\s+(?:,|{_FULL_STOP})")


def _fold_spelling(text):
    """-> the `text` between two words with one spelling for dots, dashes and spaces, and without its marks.

    French books print a space before `!`, `?`, `;` and `:`, and a model often types none.
    """
    folded = _SPELLING_PIECE.sub(lambda match: _SPELLING_FOLDS.get(match.lastgroup, match.group()), text)
    return re.sub(" ?([…—]) ?| (?=[!?;:])", r"\1", re.sub(r"\s+", " ", folded))


def _get_spelling_words(text):
    """-> [(word, start, end)]: the words of `text` as `tokens` reads them, with their places in it."""
    folded, starts, ends = _get_folded_word_offsets(text)
    return [(match.group().casefold(), starts[match.start()], ends[match.end() - 1])
            for match in re.finditer(r"\w+", folded)]


def _get_spelling_pieces(text, start=0, end=None):
    """-> (marks, signs): the places of the marks in `text[start:end]`, and the `(start, end)` of each other sign there."""
    marks, signs = [], []
    for match in _SPELLING_PIECE.finditer(text, start, len(text) if end is None else end):
        if match["mark"]:
            marks.append(match.start())
        else:
            signs.append(match.span())
    return marks, signs


def _match_spelling_marks(source, marks, said):
    """-> the places of `marks` in the book that the marks `said` in a reply stand for, in order. None if it has more."""
    found = []
    for left, mark in zip(range(len(said) - 1, -1, -1), said, strict=True):
        choice = marks[:max(len(marks) - left, 0)]
        if not choice:
            return None
        # The reply can have left out one of two marks (`“Go,”’`). A double mark and a single one stay apart.
        same = [at for at in choice if (source[at] in _PAIRED_QUOTE_CHARS) == (mark in _PAIRED_QUOTE_CHARS)]
        found.append((same or choice)[0])
        marks = marks[marks.index(found[-1]) + 1:]
    return found


def _get_silent_marks(source, spans, continuations, is_in_row):
    """-> the places of the marks that a reply may leave out: those of a quotation inside another one.

    An apostrophe is none of them, and neither is a mark that can start or end a speech. So where the marks leave the end
    of the speech open, the row must go on around the quotation, or up to it from a word right before it.
    `is_in_row` tells whether the words before and behind a place are in the same row.
    """
    silent = set()
    for start, end, role in spans:
        if isinstance(role, OpenSpeech):
            for first, last, _ in role.inner:
                if source[first] in _PAIRED_QUOTE_CHARS and is_in_row(first) and (
                        is_in_row(last) or _is_single_opener_behind_word(source, first)):
                    silent.update((first, last))
            continue
        if isinstance(role, DashSpeech):
            inner_start, inner_end = role.body_start, end + 1
        elif isinstance(role, ReplyRange):
            inner_start, inner_end = max(start, 0), end + 1
        else:
            inner_start, inner_end = max(start, 0) + 1, end
        silent.update(at for at in _get_spelling_pieces(source, inner_start, inner_end)[0]
                      if at not in continuations and (
                          source[at] in _PAIRED_QUOTE_CHARS or not (
                              source[at - 1].isalnum() and source[at + 1:at + 2].isalnum() or is_apostrophe_shaped(source, at)
                              or _STRAIGHT_SINGLE_ELISION.match(source, at + 1))))
    return silent


def _get_spelling_fold(source, start, end):
    """-> the function that folds `source[start:end]` between two words.

    It folds nothing around a quotation without a word, or around the half that a cut leaves of one. The marks are all
    that a reply can say about such a pause, so they have checks of their own (#3305).
    """
    marks, signs = _get_spelling_pieces(source, start, end)
    dots = [first for first, last in signs if _fold_spelling(source[first:last]) == "…"]
    # The mark behind a word or a comma opens nothing: `'We were goin'…'`, `‘Go home,’ … ‘now’`.
    opener = next((at for at in marks if _PAUSE_MARK.match(source, at)), end)
    is_pause = marks and any((opener < at or not start) and (marks[-1] > at or end == len(source)) for at in dots)
    return str if is_pause else _fold_spelling


def _split_spelling_gap(source, start, end, tail, head, silent):
    """-> (stop, begin, left_out): where the book ends the row before `source[start:end]` and begins the row behind it.

    `tail` and `head` are the texts of these rows in the gap, and `left_out` holds the marks that the rows have not.
    The result is None if a row has another sign than the book there.
    """
    # The whole gap tells whether a mark opens a quoted pause, also where a row ends inside it.
    fold = _get_spelling_fold(source, start, end)

    def is_same(first, last, said):
        return (fold(source[first:last]).strip() == fold(said).strip()
                and bool(_SPACED_STOP.match(source, first)) == bool(_SPACED_STOP.match(said)))

    marks, signs = _get_spelling_pieces(source, start, end)
    (tail_marks, tail_signs), (head_marks, head_signs) = _get_spelling_pieces(tail), _get_spelling_pieces(head)
    ended = _match_spelling_marks(source, marks, [tail[at] for at in tail_marks])
    opened = None if ended is None else _match_spelling_marks(
        source, [at for at in reversed(marks) if not ended or at > ended[-1]], [head[at] for at in reversed(head_marks)])
    if opened is None or len(tail_signs) + len(head_signs) > len(signs):
        return None
    stop = max([start, *(at + 1 for at in ended), *(last for _, last in signs[:len(tail_signs)])])
    begin = min([end, *opened, *(first for first, _ in signs[len(signs) - len(head_signs):])])
    if stop > begin or not is_same(start, stop, tail) or not is_same(begin, end, head):
        return None
    for at in marks:
        if at in silent and stop <= at < begin:
            if source[at + 1:at + 2].isalnum() or source[at - 1:at].isspace():
                begin = at
            else:
                stop = at + 1
    return stop, begin, set(marks).difference(ended, opened, silent)


def _get_german_cut_boundary_marks(source, analysis):
    """-> (carried_close, open_marks) offsets of cut German „…“ boundary marks in `source` (#3790)."""
    if not isinstance(source, str) or not source or not isinstance(analysis, Mapping):
        return None, ()
    analysis = as_chunk_analysis(analysis)
    has_initial = bool(analysis.initial_depth) and analysis.initial_outer_opener == "„"
    has_final = bool(analysis.final_depth) and analysis.final_outer_opener == "„"
    if not (has_initial or has_final):
        return None, ()
    quote_source = (analysis.system_masked_source or source)
    if len(quote_source) != len(source):
        quote_source = source
    info = analysis
    if has_initial and "outer_quote_closers" not in analysis and ("“" in quote_source or "”" in quote_source):
        info = analyze_outer_quote_regions(
            quote_source,
            initial_depth=analysis.initial_depth,
            initial_outer_opener="„",
            allow_open_end=bool(analysis.final_depth),
            earlier_reading=False,
        )
    pairs = info.outer_quote_pairs or ()
    paired_closers = {right for _, right, *_ in pairs}
    carried_end = None
    if has_initial:
        # The incoming speech can use a different closer from the outgoing one.
        carried_end = next(
            (pos for pos in info.outer_quote_closers or ()
             if pos not in paired_closers and 0 <= pos < len(source)),
            None,
        )
    open_marks = []
    if has_initial:
        limit = carried_end if carried_end is not None else len(source)
        first_non_ws = len(quote_source) - len(quote_source.lstrip(" \t"))
        if first_non_ws + 1 < limit and quote_source[first_non_ws] == "„":
            open_marks.append(first_non_ws)
        for blank in _BLANK_LINE.finditer(quote_source, 0, limit):
            at = blank.end()
            while at < limit and quote_source[at] in " \t":
                at += 1
            if at + 1 < limit and quote_source[at] == "„":
                open_marks.append(at)
    if has_final and (not has_initial or carried_end is not None):
        floor = max(
            carried_end if carried_end is not None else -1,
            max(paired_closers, default=-1),
        ) + 1
        first_open = quote_source.find("„", floor)
        if first_open >= 0 and first_open + 1 < len(source):
            open_marks.append(first_open)
            for blank in _BLANK_LINE.finditer(quote_source, first_open + 1):
                at = blank.end()
                while at < len(source) and quote_source[at] in " \t":
                    at += 1
                if at + 1 < len(source) and quote_source[at] == "„":
                    open_marks.append(at)
    # A closer at offset zero has no speech text before it in this chunk.
    carried_close = carried_end if carried_end and quote_source[carried_end] == "“" else None
    return carried_close, tuple(sorted(set(open_marks)))


def _get_german_cut_stripped_rows(source, entries, analysis):
    """-> copy of `entries` without verified cut German „…“ edge marks, or `entries` unchanged (#3790)."""
    if not isinstance(entries, list) or not entries:
        return entries
    carried_close, open_marks = _get_german_cut_boundary_marks(source, analysis)
    if carried_close is None and not open_marks:
        return entries

    def get_alignment_tokens(text):
        # The regular gate judges omitted inner quotes. For alignment, fold
        # German and Swiss single marks along with the usual spelling marks.
        folded = _fold_spelling(_fold_word_text(text)).casefold()
        return [token for token in _AUTO_WORDS.findall(folded) if token not in ("‚", "‹", "›")]

    marks = dict.fromkeys(open_marks, "„")
    if carried_close is not None:
        marks[carried_close] = "“"
    book_tokens = []
    unused_opens = set()
    close_after = None
    cursor = 0
    for offset, mark in sorted(marks.items()):
        book_tokens.extend(get_alignment_tokens(source[cursor:offset]))
        if mark == "„":
            unused_opens.add(len(book_tokens))
        else:
            close_after = len(book_tokens)
        cursor = offset + 1
    book_tokens.extend(get_alignment_tokens(source[cursor:]))

    start = 0
    changed = False
    result = []
    for index, row in enumerate(entries):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            result.extend(entries[index:])
            break
        text = row["text"].strip()
        row_tokens = get_alignment_tokens(text)
        end = start + len(row_tokens)
        # Every earlier row must already account for its share of the book.
        # Searching ahead would let a repeated phrase borrow a later mark.
        if book_tokens[start:end] != row_tokens:
            result.extend(entries[index:])
            break
        new_text = text
        if row_tokens and row.get("type") == "SPOKEN":
            if text.startswith("„") and start in unused_opens:
                unused_opens.discard(start)
                new_text = new_text[1:]
            if text.endswith("“") and end == close_after:
                close_after = None
                new_text = new_text[:-1]
        changed |= new_text != text
        result.append(row if new_text == text else {**row, "text": new_text})
        start = end
    return result if changed else entries


# A reply can use other symbols or Markdown escapes for a divider (#3271).
# Keep quotation marks, sentence punctuation and music cues out of this repair.
_DIVIDER_SIGNS = frozenset(SPEECH_BREAKS + "＊∗⁎⁑⁂※＿")
_DIVIDER_RULE_CHARS = frozenset("-–—―‒−－~～〜=≡#+·・･")
_DIVIDER_ESCAPE_TARGETS = frozenset("*_-~=#")
_DIVIDER_VARIATION_SELECTORS = frozenset("\ufe0e\ufe0f")
_DIVIDER_WRAPPERS = dict(itertools.chain.from_iterable(BRACKET_SHAPES.values())) | {"(": ")", "（": "）", "{": "}"}
_DIVIDER_FRAME_EDGE = lazy_compile(
    rf"(?=[{re.escape(''.join(_DIVIDER_WRAPPERS))}])|(?<=[{re.escape(''.join(_DIVIDER_WRAPPERS.values()))}])")
# One ornament can hold several signs, e.g. "* * *". The voice makes one pause of them.
_DIVIDER_PAUSES = lazy_compile(rf"{SCENE_BREAK_MARKER}(?:\s*{SCENE_BREAK_MARKER})*")


def _is_divider_only_text(text, *, for_source=False):
    """True when a single line holds only scene-divider symbols (#3271)."""
    if not isinstance(text, str):
        return False
    cleaned = unicodedata.normalize("NFC", remove_silent_word_characters(text)).strip()
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        return False
    # Check the symbols inside a printed frame, but ask the speech rule
    # about the whole line. Brackets can also enclose a message or a cue.
    closer = _DIVIDER_WRAPPERS.get(cleaned[0])
    signs = cleaned
    if closer:
        if cleaned[-1] != closer:
            return False
        signs = cleaned[1:-1].strip()
    symbol = zero = rule = 0
    escaped = False
    for index, char in enumerate(signs):
        if escaped:
            escaped = False
            if char not in _DIVIDER_ESCAPE_TARGETS:
                return False
        elif char.isspace():
            continue
        elif char == "\\":
            escaped = True
            continue
        elif char in _DIVIDER_VARIATION_SELECTORS:
            if index == 0 or signs[index - 1].isspace():
                return False
            continue
        if char == "〇":
            zero += 1
        elif char in _DIVIDER_RULE_CHARS:
            rule += 1
        elif char not in MUSIC_CHARS and (char in _DIVIDER_SIGNS or "\u2500" <= char <= "\u27bf"
                                          or unicodedata.category(char) == "So"):
            symbol += 1
        else:
            return False
    if escaped:
        return False
    if not for_source and not closer:
        return True
    # A row of ideographic zeros has word tokens. Keep its exact spelling,
    # even though the voice does not treat a numeral as an ornament.
    if zero:
        return not closer and (zero >= 2 or rule >= 2)
    return (symbol > 0 or rule >= 3) and is_scene_break_ornament(cleaned)


def _get_divider_quote_spans(analysis):
    if not analysis:
        return ()
    return (
        *((left, right) for left, right, *_ in analysis.outer_quote_pairs),
        *((left, right) for _, left, right, _ in analysis.adopted_single_quote_spans),
        *((left, right) for left, right, *_ in analysis.single_speeches),
    )


def _is_span_inside_quote(source_text, start, end, analysis):
    """True when `source_text[start:end]` lies inside an outer quotation."""
    if not analysis:
        return False
    spans = _get_divider_quote_spans(analysis)
    if any(left < start and end <= right for left, right in spans):
        return True
    if analysis.initial_depth and not _BLANK_LINE.search(source_text, 0, start):
        closers = analysis.outer_quote_closers
        return not closers or start < closers[0]
    return False


def _get_source_divider_lines(source_text, quote_analysis, reply):
    """Locate scene breaks and the quote delimiters a model may have removed."""
    candidates, offset = [], 0
    for line in source_text.splitlines(keepends=True):
        text = line.strip()
        if text and _is_divider_only_text(text, for_source=True):
            start = offset + len(line) - len(line.lstrip())
            candidates.append((start, start + len(text), text))
        offset += len(line)
    if not candidates:
        return (), set()
    analysis = as_chunk_analysis(quote_analysis) if quote_analysis else None
    if (not quote_analysis or "outer_quote_pairs" not in quote_analysis) and any(
            char in source_text for char in (_QUOTE_CHARS | _SINGLE_QUOTE_MARKS)):
        analysis = analyze_outer_quote_regions(source_text, earlier_reading=False)
    breaks = [item for item in candidates if not _is_span_inside_quote(source_text, item[0], item[1], analysis)]
    omitted = {at for left, right in _get_divider_quote_spans(analysis)
               if source_text[left:right + 1] not in reply for at in (left, right)}
    return breaks, omitted


def _get_divider_words(text):
    """Return the word anchors and their original spans. Keep names like user_name intact.

    A run made entirely of underscores or ideographic zeros can itself be a divider.
    Leave it in the gap, where the book decides whether it is literal.
    """
    folded, starts, ends = _get_folded_word_offsets(text)
    words = []
    for match in re.finditer(r"\w+", folded):
        word = match.group()
        if not word.strip("_〇"):
            continue
        parts = tokens(word)
        if len(parts) == 1:
            words.append((parts[0], starts[match.start()], ends[match.end() - 1]))
        else:
            # tokens() counts the characters of a CJK word separately.
            words.extend((char.casefold(), starts[at], ends[at]) for at, char in enumerate(word, match.start())
                         if char.isalnum())
    return words


def _get_gap_signs(text, start, stop, omitted=(), *, fold_stops=False):
    """Compare punctuation by spelling while keeping the full original span of each sign."""
    signs, spans = [], []
    at = start
    while at < stop:
        char = text[at]
        if char.isspace() or at in omitted:
            at += 1
            continue
        end = at + 1
        # Never cut before a combining mark, a variation selector or inside a joined emoji.
        while end < stop and (unicodedata.category(text[end]).startswith("M") or text[end] == "\u200d"
                              or text[end - 1] == "\u200d" or "\U0001f3fb" <= text[end] <= "\U0001f3ff"):
            end += 1
        if char in _QUOTE_CHARS:
            sign = '"'
        elif char in _SINGLE_QUOTE_MARKS:
            sign = "'"
        elif char in "-–—―‒−":
            if char == "-" and end < stop and text[end] == "-":
                end += 1
            sign = "-"
        elif char == "⋯":
            sign = "..."
        elif unicodedata.category(char).startswith("P"):
            sign = unicodedata.normalize("NFKC", char)
        else:
            sign = text[at:end].rstrip("\ufe0e\ufe0f")
        if fold_stops and sign and not sign.strip(".?!。"):
            # A question can end in "?!", "!?" or "...?". Compare the
            # whole run as one unit, with its span in the original text.
            sign = "?"
            if signs and signs[-1] == "?" and at == spans[-1][1]:
                spans[-1] = (spans[-1][0], end)
                at = end
                continue
        signs.append(sign)
        spans.extend([(at, end)] * len(sign))
        at = end
    return "".join(signs), spans


def _get_divider_slots(source, source_gap, breaks, quote_marks, reply, reply_gap, spoken_starts):
    """Reserve the book's signs before, between and after the breaks, in order.

    Only the spans left between those reservations may be replaced. The same
    rule covers a separate row, a joined line and a break inside a sentence.
    """
    lo, hi = reply_gap
    first, last = source_gap
    runs, regions, cursor = [], [], first
    for start, end, text in breaks:
        if runs and not source[cursor:start].strip():
            runs[-1].append(text)
        else:
            regions.append((cursor, start))
            runs.append([text])
        cursor = end
    regions.append((cursor, last))

    def get_matches(fold_stops):
        # Read the outside edges inward. In "© ©" for "*** ©" only
        # the last copy can be the literal one, even across a row boundary.
        signs, spans = _get_gap_signs(reply, lo, hi, fold_stops=fold_stops)
        matched, start = [], 0
        for index, (left, right) in enumerate(regions):
            # A title can keep its marks while a speech on the other side
            # of the break loses them.
            for omit in ((), quote_marks):
                part, places = _get_gap_signs(source, left, right, omit, fold_stops=fold_stops)
                if index == 0:
                    pos = 0
                    if fold_stops and part.endswith("?") and not signs.startswith(part):
                        part, places = part[:-1], places[:-1]
                elif index == len(runs):
                    pos = len(signs) - len(part)
                else:
                    pos = signs.find(part, start)
                    # With the same glyph in speech and narration, the
                    # quoted copy belongs to the speaker between the breaks.
                    if pos >= 0 and part and omit:
                        at = bisect.bisect_left(spoken_starts, spans[pos][0])
                        if at < len(spoken_starts):
                            speech = bisect.bisect_left(spans, (spoken_starts[at],))
                            if signs.startswith(part, speech):
                                pos = speech
                if pos >= start and signs.startswith(part, pos):
                    break
            else:
                return None
            start = pos + len(part)
            matched.append((pos, start, places))
        return matched, signs, spans

    result = get_matches(False) or get_matches(True)
    if result is None:
        return None
    matched, signs, spans = result

    slots, splits = [], []
    for i, (start, stop, places) in enumerate(matched):
        # Restore line boundaries between literal signs as well ("© © ⁂").
        if places and i == 0 and "\n" in source[first:places[0][0]]:
            splits.append((lo, spans[start][0]))
        for n in range(1, len(places)):
            if "\n" in source[places[n - 1][1]:places[n][0]]:
                splits.append((spans[start + n - 1][1], spans[start + n][0]))
        if i == len(runs):
            if places and "\n" in source[places[-1][1]:last]:
                splits.append((spans[stop - 1][1], hi))
            break
        right = matched[i + 1][0]
        # A longer cluster (e.g. "???" for "?") still ends the same sentence.
        while stop < right and signs[stop] in ".?!。":
            stop += 1
        # Multiple normalized characters can come from one mark, e.g. an ellipsis.
        if any(0 < k < len(signs) and (spans[k - 1] == spans[k] or
               (signs[k - 1:k + 1] == "__" and spans[k - 1][1] == spans[k][0])) for k in (stop, right)):
            return None
        left_at = spans[stop - 1][1] if stop else lo
        right_at = spans[right][0] if right < len(spans) else hi
        slots.append((left_at, right_at, runs[i]))
    return slots, splits


def _get_own_divider_places(typed, printed):
    """-> the place in `printed` of the divider that each sign in `typed` stands for, in order.

    A sign that the book prints in this run keeps its own place (`◆` for `〇 〇 〇` and `◆`). A respelled one takes the
    next divider of its kind, because the voice pauses at `***` and at `◆`, but not at the numeral `〇 〇 〇`. `typed`
    must not be longer than `printed`, so that every later sign still gets a place.
    """
    from utils import is_nonverbal_text

    def get_keys(sign):
        return _get_gap_signs(sign, 0, len(sign))[0], is_nonverbal_text(sign)

    known = defaultdict(list)
    for at, sign in enumerate(printed):
        for key in get_keys(sign):
            known[key].append(at)
    places, at = [], 0
    for last, sign in enumerate(typed, len(printed) - len(typed)):
        for key in get_keys(sign):
            ahead = bisect.bisect_left(known[key], at)
            if ahead < len(known[key]) and known[key][ahead] <= last:
                at = known[key][ahead]
                break
        places.append(at)
        at += 1
    return places


def _map_divider_source_positions(non_div_source, out_non_div, positions):
    """Map the gaps between matching words, including the two ends of the chunk."""
    if non_div_source == out_non_div:
        return [(pos, pos) for pos in positions]
    blocks = [b for b in SequenceMatcher(
        None, non_div_source, out_non_div, autojunk=False).get_matching_blocks() if b.size > 0]
    mapped, source_len, out_len = [], len(non_div_source), len(out_non_div)
    for src_pos in positions:
        out_pos = None
        if src_pos == 0:
            if source_len == 0 or (blocks and blocks[0].a == 0 and blocks[0].b == 0):
                out_pos = 0
        elif src_pos == source_len:
            if blocks and blocks[-1].a + blocks[-1].size == source_len and blocks[-1].b + blocks[-1].size == out_len:
                out_pos = out_len
        else:
            for b in blocks:
                if b.a < src_pos < b.a + b.size:
                    out_pos = b.b + (src_pos - b.a)
                    break
        if out_pos is not None:
            mapped.append((src_pos, out_pos))
    return mapped


def _get_divider_pause_counts(rows, *, starts_after_text=False):
    """Count pauses by the number of words before them, regardless of speaker."""
    from utils import is_nonverbal_text

    counts, offset = Counter(), 0
    for text in rows:
        # Speech attaches a nonverbal row (even "…") to the preceding words.
        # The same punctuation inside a longer row need not make a pause.
        if (offset or starts_after_text) and text.strip() and is_nonverbal_text(text):
            counts[offset] += 1
            continue
        for line in text.splitlines():
            words = [word for word, _, _ in _get_divider_words(line)]
            if not words:
                is_pause = (is_scene_break_ornament(line) if offset or starts_after_text
                            else _is_divider_only_text(line))
                if is_pause:
                    counts[offset] += 1
                continue
            parts = _DIVIDER_PAUSES.split(get_scene_break_text(line))
            if len(parts) > 1:
                groups = [[word for word, _, _ in _get_divider_words(part)] for part in parts]
                if [word for group in groups for word in group] != words:
                    return None  # The speech reading changed the anchors on this line.
                position = offset
                for group in groups[:-1]:
                    position += len(group)
                    counts[position] += 1
            offset += len(words)
    return counts


def get_divider_reconciled_rows(source_text, entries, quote_analysis=None, *, unquoted_must_be_narrator=True):
    """Restore a divider only in the gap between its matching words, preserving row ownership."""
    if (not isinstance(source_text, str) or not isinstance(entries, list) or not entries
            or any(not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip()
                   for row in entries)):
        return entries
    reply = "\n".join(row["text"] for row in entries)
    breaks, quote_marks = _get_source_divider_lines(source_text, quote_analysis, reply)
    if not breaks:
        return entries

    starts, spoken_starts, offset = [], [], 0
    for row in entries:
        starts.append(offset)
        if row.get("type") == "SPOKEN":
            spoken_starts.append(offset)
        offset += len(row["text"]) + 1

    def row_at(at):
        return bisect.bisect_right(starts, at) - 1

    def eligible(index):
        role = entries[index].get("type")
        return role == "NARRATOR" or (not unquoted_must_be_narrator and role == "SPOKEN")

    book, typed = _get_divider_words(source_text), _get_divider_words(reply)
    by_word = defaultdict(list)
    word_starts = [start for _, start, _ in book]
    for item in breaks:
        by_word[bisect.bisect_left(word_starts, item[0])].append(item)
    book_words = [word for word, _, _ in book]
    reply_words = [word for word, _, _ in typed]
    mapped = _map_divider_source_positions(book_words, reply_words, by_word)
    if not mapped:
        return entries

    def gap(words, pos, size):
        return (words[pos - 1][2] if pos else 0, words[pos][1] if pos < len(words) else size)

    def get_edits(slots, *, at_own_places=False):
        # Validate the whole gap before making any edits. Never consume
        # an extra line, a word, a cue or a role that cannot hold a break.
        replacements, drops = [], []
        for begin, end, dividers in slots:
            lines, signs = [], []
            for line in re.finditer(r"[^\r\n]+", reply[begin:end]):
                text = line.group().strip()
                if not text:
                    continue
                left, right = begin + line.start(), begin + line.end()
                index = row_at(left)
                if not eligible(index):
                    return None
                # Two adjacent dividers can share a line. Each complete
                # frame and each unframed run must pass the same check.
                parts = [part for part in _DIVIDER_FRAME_EDGE.split(text) if part.strip()]
                if len(signs) + len(parts) > len(dividers) or not all(map(_is_divider_only_text, parts)):
                    return None
                lines.append((index, left, right, len(signs), len(signs) + len(parts) - 1))
                signs.extend(parts)
            places = _get_own_divider_places(signs, dividers) if at_own_places else range(len(signs))
            cursor, used = begin, 0
            for index, left, right, first, last in lines:
                if used < places[first]:
                    drops.append((cursor, left, dividers[used:places[first]]))
                cursor, used = right, places[last] + 1
                replacements.append((index, left, right, "\n\n".join(dividers[places[first]:used])))
            if used < len(dividers):
                drops.append((cursor, end, dividers[used:]))
        return replacements, drops

    repairs = {}
    for src_pos, pos in mapped:
        lo, hi = gap(typed, pos, len(reply))
        result = _get_divider_slots(source_text, gap(book, src_pos, len(source_text)), by_word[src_pos],
                                    quote_marks, reply, (lo, hi), spoken_starts)
        if result is None:
            continue
        slots, splits = result
        changes = get_edits(slots)
        if changes is not None:
            repairs[pos] = (*changes, splits, src_pos, slots)

    from utils import is_nonverbal_text

    previous_tail = as_chunk_analysis(quote_analysis).chunk_quote_context.get("previous_tail") if quote_analysis else None
    starts_after_text = not is_nonverbal_text(previous_tail)

    def get_printed_pauses():
        # A wrapped line belongs to its paragraph. Only a separate row makes
        # punctuation alone (like an ellipsis) count as a pause.
        unquoted = "".join(" " if at in quote_marks else c for at, c in enumerate(source_text))
        rows = _BLANK_LINE.split(unquoted)
        # A divider with no blank line beside it shows a book that starts a paragraph on every line.
        if any(not _BLANK_LINE.search(source_text, *gap(book, at, len(source_text))) for at in by_word):
            rows = unquoted.splitlines()
        return _get_divider_pause_counts(rows, starts_after_text=starts_after_text)

    def get_moved_divider_positions(heard, printed):
        if heard is None or printed is None:
            return None
        # Even a divider read as text ("〇 〇 〇") can be retyped as a pause
        # in the same place. Count each printed divider at least once.
        printed = printed | Counter({at: len(dividers) for at, dividers in by_word.items()})

        # Splitting a quotation can put its punctuation on a row of its own.
        # Credit that pause only when the signs still match between the same words.
        quotes = _PAIRED_QUOTE_CHARS | _SINGLE_QUOTE_MARKS | {"‹", "›"}
        quoted = {bisect.bisect_left(word_starts, at) for at, c in enumerate(source_text) if c in quotes}
        places = _map_divider_source_positions(book_words, reply_words, printed.keys() | quoted)
        allowed = {pos: at for at, pos in places}
        moved = set()
        for pos, count in heard.items():
            if pos in repairs:
                continue
            at = allowed.get(pos)
            if at is not None and count <= printed[at]:
                continue
            if at is None or at not in quoted:
                moved.add(pos)
                continue
            signs = [_get_gap_signs(text, *gap(words, place, len(text)))[0]
                     for text, words, place in ((source_text, book, at), (reply, typed, pos))]
            original, actual = ("".join(c for c in part if c not in quotes) for part in signs)
            if original != actual:
                moved.add(pos)
        return moved

    if not repairs:
        return entries
    heard = _get_divider_pause_counts((row["text"] for row in entries), starts_after_text=starts_after_text)
    printed_pauses = get_printed_pauses()
    moved_positions = get_moved_divider_positions(heard, printed_pauses)
    moved = moved_positions is None or bool(moved_positions)
    if moved and book_words != reply_words:
        # A symbol correction must not mask a changed word at the quality gate.
        return entries

    def get_gap_tokens(text, words, pos):
        left, right = gap(words, pos, len(text))
        return Counter(tokens(text[left:right]))

    def get_pauses(line):
        """-> the number of words in front of each pause in a line that stands in a row with words."""
        parts = _DIVIDER_PAUSES.split(get_scene_break_text(line))
        return list(itertools.accumulate(len(_get_divider_words(part)) for part in parts[:-1]))

    line_starts = [0, *(match.end() for match in re.finditer(r"\n", reply))]

    def get_line_number(at):
        return bisect.bisect_right(line_starts, at) - 1

    def get_typed_pauses(start, end):
        """-> the place of each pause in this part of a reply line."""
        first = bisect.bisect_left(typed, start, key=operator.itemgetter(1))
        return Counter(first + words for words in get_pauses(reply[start:end]))

    def get_line_end(line):
        return line_starts[line + 1] - 1 if line + 1 < len(line_starts) else len(reply)

    @functools.cache
    def get_line_pauses(line):
        # Many gaps can share a line. Fragments retained after edits are disjoint
        # and read only once, so cache only the original line's pause positions.
        return get_typed_pauses(line_starts[line], get_line_end(line))

    def is_typed_pause(pos, left):
        """Tell whether the reply makes a pause at this sign (`[◆]` inside a sentence makes none)."""
        return pos in get_line_pauses(get_line_number(left))

    @functools.cache
    def get_pauses_lost_to_rewrites():
        # Two rewrites can silence the same pause at a line boundary. Read
        # each affected line with all its divider gaps removed.
        cuts = defaultdict(list)
        for position in repairs:
            left, right = gap(typed, position, len(reply))
            for line in range(get_line_number(left), get_line_number(right) + 1):
                cuts[line].append((left, right))
        lost = Counter()
        for line, gaps in cuts.items():
            start, end = line_starts[line], get_line_end(line)
            original = get_line_pauses(line)
            if not original:
                continue
            retained = Counter()
            for left, right in sorted(gaps):
                if start < left:
                    retained.update(get_typed_pauses(start, left))
                start = max(start, right)
            if start < end:
                retained.update(get_typed_pauses(start, end))
            lost.update(original - retained)
        return lost

    def has_audible_ornament(rows, has_text):
        """Tell whether `rows` contain an ornament after audible text (`〇 〇 〇` is spoken, `[◆]` is not)."""
        for row in rows:
            if is_scene_break_ornament(row):
                if has_text:
                    return True
            elif not is_nonverbal_text(row):
                has_text = True
        return False

    pos0_printed_pause = (
        not starts_after_text and has_audible_ornament((text for _, _, text in by_word.get(0, ())), False)
    )
    pos0_end = gap(typed, 0, len(reply))[1]

    def has_pos0_heard_pause():
        """Tell whether pos 0 already produces an audible ornament, nonverbal row, or inline pause before the first word."""
        if starts_after_text:
            return False
        has_text = False
        for index, entry in enumerate(entries):
            if starts[index] > pos0_end:
                break
            text = entry["text"]
            whole_pos0_entry = starts[index] + len(text) <= pos0_end
            if whole_pos0_entry and is_nonverbal_text(text):
                if has_text:
                    return True
                continue
            for line in text.splitlines():
                line_has_words = bool(_get_divider_words(line))
                if not line_has_words and is_scene_break_ornament(line):
                    if has_text:
                        return True
                    continue
                parts = _DIVIDER_PAUSES.split(get_scene_break_text(line))
                if len(parts) > 1:
                    for part in parts[:-1]:
                        if _get_divider_words(part):
                            return False
                        if has_text or not is_nonverbal_text(part):
                            return True
                if line_has_words:
                    return False
                if not is_nonverbal_text(line):
                    has_text = True
        return False

    pos0_heard_pause = has_pos0_heard_pause()

    def adds_pause(pos, left, divider):
        """Tell whether the line breaks in `divider` add a pause (`〇 〇 〇 [◆]` on one line makes none)."""
        rows = divider.split("\n\n")
        return (len(rows) > 1 and has_audible_ornament(rows, pos > 0 or starts_after_text)
                and not is_typed_pause(pos, left))

    def is_ornament_lost(replacements, own_replacements, missing):
        """Tell whether `___` or `〇 〇 〇` would replace a pause of the reply that has another place in the run."""
        for (_, left, right, text), (*_, own_text) in zip(replacements, own_replacements, strict=True):
            words = Counter(tokens(text))
            if text != own_text and words and words <= missing and not tokens(reply[left:right]):
                return True
        return False

    def get_lost_dividers(drops, missing):
        """-> the dropped dividers with words that the reply lacks, and the words that are still missing after them."""
        lost = []
        for left, right, dividers in drops:
            texts = []
            for text in dividers:
                words = Counter(tokens(text))
                if words and words <= missing:
                    missing = missing - words
                    texts.append(text)
            lost.append((left, right, texts))
        return lost, missing

    # A leading sign needs a preceding chunk to make a pause. A moved
    # divider can itself carry tokens (e.g. "___").
    audible_move = False
    moved_tokens = Counter()
    for pos in moved_positions or ():
        if pos or starts_after_text:
            audible_move = True
        moved_tokens.update(get_gap_tokens(reply, typed, pos))

    def remove_nearest_position(positions, target):
        at = bisect.bisect_left(positions, target)
        if at == len(positions) or (at > 0 and target - positions[at - 1] < positions[at] - target):
            at -= 1
        positions.pop(at)

    # A moved pause can stand for one missing printed pause. An extra sign beside a printed pause stands for none.
    # The words are the same here, so a place has one number in the book and the reply.
    marks = sorted(pos for pos in moved_positions or () if (pos > 0 or starts_after_text) and pos not in printed_pauses)
    pausing = set()
    if marks:
        # Line edits can silence a printed pause on an edited frame just as they can silence a moved one.
        lost_pauses = get_pauses_lost_to_rewrites()
        pos0_restores_pause = False
        if 0 in repairs and heard is not None and heard[0] > 0:
            replacements0, drops0, _, src_pos0, slots0 = repairs[0]
            if drops0:
                missing0 = (get_gap_tokens(source_text, book, src_pos0)
                            - get_gap_tokens(reply, typed, 0) - moved_tokens)
                own_replacements0, _ = get_edits(slots0, at_own_places=True)
                pos0_restores_pause = is_ornament_lost(replacements0, own_replacements0, missing0)
            else:
                kept_rows0 = [
                    divider for _, left, _, divider in replacements0
                    if not (audible_move and not is_nonverbal_text(reply[:left]) and is_scene_break_ornament(divider))
                ]
                pos0_restores_pause = has_audible_ornament(kept_rows0, False)
        lacking = {
            pos for pos in printed_pauses
            if ((pos > 0 or starts_after_text) and heard[pos] <= lost_pauses[pos])
            or (pos == 0 and pos0_printed_pause and not pos0_heard_pause and not pos0_restores_pause)
        }
        # `〇 〇 〇 ◆` on one line makes a pause too, but `heard` does not count it.
        lacking -= {pos for pos, (replacements, *_) in repairs.items()
                    if any(is_typed_pause(pos, left) for _, left, *_ in replacements)}

        # An incomplete run and a run of ornaments alone get no pause back below.
        lines = sorted(pos for pos, (replacements, drops, *_) in repairs.items() if pos in lacking and not drops
                       and any(adds_pause(pos, left, text) and not is_scene_break_ornament(text)
                               for _, left, _, text in replacements))
        # A move can account for a printed pause only if it survives the line edits.
        available = [pos for pos in marks if heard[pos] > lost_pauses[pos]]
        for pos in sorted(lacking.difference(lines))[:len(available)]:
            remove_nearest_position(available, pos)
        # Consume each remaining move once. At equal distance, leave the earlier line eligible for restoration.
        for pos in available[:len(lines)]:
            remove_nearest_position(lines, pos)
        pausing.update(lines)

    # Ideographic zeros can be spoken, so a relocated numeral divider may
    # occupy no pause. Limit repairs to zeros that the reply actually lacks.
    zeros_left = source_text.count("〇") - reply.count("〇")

    def reserve_zeros(change):
        nonlocal zeros_left
        if change > max(0, zeros_left):
            return False
        zeros_left -= change
        return True

    # A later replacement may remove the only copy of a moved numeral.
    # Count those removals before spending any zeros, in either gap order.
    additions = []
    edits, insertions = defaultdict(list), defaultdict(list)
    for pos, (replacements, drops, splits, src_pos, slots) in repairs.items():
        displaced = moved and bool(drops)
        has_pause = heard is not None and heard[pos] > 0
        if displaced:
            # Match equal tokens in this gap before assigning corrections.
            # If "***" moved out of "***", "___", keep the surviving "___".
            printed = get_gap_tokens(source_text, book, src_pos)
            kept = get_gap_tokens(reply, typed, pos)
            missing, extra = printed - kept, kept - printed
            relocated = missing & moved_tokens
            missing -= relocated
            moved_tokens -= relocated
            lost = []
            if has_pause:
                own_replacements, own_drops = get_edits(slots, at_own_places=True)
                if is_ornament_lost(replacements, own_replacements, missing):
                    # Put each sign in its own place, and return the dropped `___` and `〇 〇 〇` beside it. A dropped
                    # ornament stays out, because the moved pause stands for it.
                    replacements, drops = own_replacements, own_drops
                    lost, missing = get_lost_dividers(drops, missing)
                    displaced = lost != drops
            drops, splits = lost, (() if displaced else splits)
        # Even a complete rewrite can turn an inline sign into a second pause.
        has_gap_pause = has_pause if (pos > 0 or starts_after_text) else pos0_heard_pause
        for index, left, right, divider in replacements:
            has_text_before = pos > 0 or starts_after_text or not is_nonverbal_text(reply[:left])
            if audible_move and has_text_before and not has_gap_pause and is_scene_break_ornament(divider):
                continue
            if marks and pos not in pausing and adds_pause(pos, left, divider):
                line = divider.replace("\n\n", " ")
                if not get_pauses(line):
                    divider = line
                # `〇 〇 〇 ◆` pauses on one line too. Only the words of the book are worth that second pause.
                elif tokens(reply[left:right]) == tokens(line):
                    continue
            if displaced:
                # Correct a partial run only when that fixes a token mismatch.
                before, after = Counter(tokens(reply[left:right])), Counter(tokens(divider))
                removed, added = before - after, after - before
                if heard is None or before == after or not (removed <= extra and added <= missing):
                    continue
            change = divider.count("〇") - reply[left:right].count("〇")
            if change > 0:
                additions.append((index, left, right, False, [(divider, change)]))
            else:
                zeros_left -= change
                edits[index].append((left, right, divider))
            if displaced:
                missing.subtract(added)
                extra.subtract(removed)
        for left, right in splits:
            index = row_at(left)
            if left <= right and index == row_at(right) and eligible(index) and "\n" not in reply[left:right]:
                edits[index].append((left, right, ""))
        for left, right, dividers in drops:
            index = row_at(right)
            separate = left == 0 or right == len(reply) or row_at(left) != index
            if not separate and not eligible(index):
                continue
            additions.append((index, left, right, separate, [(text, text.count("〇")) for text in dividers]))

    for index, left, right, separate, candidates in additions:
        dividers = [text for text, change in candidates if reserve_zeros(change)]
        if not dividers:
            continue
        if separate:
            insertions[len(entries) if right == len(reply) else index].extend(dividers)
        else:
            edits[index].append((left, right, "\n\n".join(dividers)))

    rebuilt = []
    for index, row in enumerate(entries):
        rebuilt.extend({"type": "NARRATOR", "text": text} for text in insertions[index])
        text, at, pieces = row["text"], 0, []
        # Cut each piece out of the reply itself. White space that is trimmed
        # beside one divider must not move the place of the next.
        for start, end, middle in sorted(edits[index]):
            kept = text[at:start - starts[index]]
            pieces.extend((kept.strip() if pieces else kept.rstrip(), middle))
            at = end - starts[index]
        if pieces:
            text = "\n\n".join(filter(None, (*pieces, text[at:].lstrip())))
        rebuilt.append({**row, "text": text} if text != row["text"] else row)
    rebuilt.extend({"type": "NARRATOR", "text": text} for text in insertions[len(entries)])
    return rebuilt if rebuilt != entries else entries


def get_book_spelled_rows(source, entries, analysis):
    """-> `entries` in the spelling of the book, or as they are if they have other words or signs than `source` (#3784).

    A model types `don't` for `don’t` and `--` for `—`, or leaves out the marks of a quotation inside a speech. Nobody
    hears that, and it says nothing about the words, the voices or the borders between the rows. Those stay as the reply
    has them, and what stands between the words comes from the book. So the gate judges only what can be heard, and
    Step 1 saves the text of the book. A mark that the reply left out stays out if it can end a speech or is an apostrophe.
    A scene divider that the reply left out comes back as a row, so the result can have more rows (#3271).
    """
    if not isinstance(entries, list) or any(_is_unreadable_auto_row(row, True) for row in entries):
        return entries
    analysis = as_chunk_analysis(analysis)
    entries = _get_german_cut_stripped_rows(source, entries, analysis)
    entries = get_divider_reconciled_rows(source, entries, analysis)
    spans, _ = _get_auto_quote_gate_spans((analysis.system_masked_source or source), analysis, True)
    is_copy = analysis.chunk_quote_context.get("is_copy")
    if is_copy:
        # The reply can make narration of the only mark, and then the copy has no speech.
        spans = [(match.start(), match.end(1), None) for match in _COPY_SPEECH.finditer(source)]
    if not (spans or is_copy):
        return entries
    book, rows = _get_spelling_words(source), [_get_spelling_words(row["text"]) for row in entries]
    if [word for word, *_ in book] != [word for row in rows for word, *_ in row]:
        return entries
    owners = [number for number, row in enumerate(rows) for _ in row]
    word_ends = [end for *_, end in book]

    def is_in_row(at):
        number = bisect.bisect_right(word_ends, at)
        return 0 < number < len(book) and owners[number - 1] == owners[number]

    def get_row_stop(number, start, tail, cut):
        # `Go home,` for `‘Go home’,`: the speech ends at its mark, and the sign behind it is no part of it.
        stop, _, lost = cut
        for at in _get_spelling_pieces(source, start, stop)[0] if entries[number]["type"] == "SPOKEN" else ():
            sign = _SIGN_BEHIND_CLOSER.match(source, at + 1)
            if sign and sign.end() == stop and at not in silent and (at in lost or not tail.rstrip().endswith(sign[1])):
                return at + (at not in lost)
        return stop

    silent = _get_silent_marks(source, spans, analysis.auto_quote_continuations, is_in_row)
    bounds, left_out = [[0, 0] for _ in entries], set()
    start, word, left, tail, wordless = 0, 0, None, "", []
    for right in (*range(len(entries)), None):
        if right is not None and not rows[right]:
            wordless.append(right)
            continue
        end = len(source) if right is None else book[word][1]
        fold = _get_spelling_fold(source, start, end)
        for number in wordless:
            # A row without a word is a pause or a dash. The row before can have the same one at its end.
            text = entries[number]["text"].strip()
            (marks, signs), said = _get_spelling_pieces(source, start, end), _get_spelling_pieces(text)[1]
            first = len(_get_spelling_pieces(tail)[1])
            place = next(((signs[at][0], signs[at + len(said) - 1][1]) for at in range(first, len(signs) - len(said) + 1)
                          if said and fold(source[signs[at][0]:signs[at + len(said) - 1][1]]) == fold(text[said[0][0]:said[-1][1]])), None)
            if place is None:
                return entries
            # Its own marks stand right beside it, or it is another pause (`‘…’` for `‘…—’`).
            if said[0][0] > 0:
                place = max((at for at in marks if at < place[0]), default=place[0]), place[1]
            if said[-1][1] < len(text):
                place = place[0], min((at + 1 for at in marks if at >= place[1]), default=place[1])
            if len(_get_spelling_pieces(source, *place)[1]) != len(said):
                return entries
            cut = _split_spelling_gap(source, start, place[0], tail, "", silent)
            if cut is None:
                return entries
            if left is not None:
                bounds[left][1] = get_row_stop(left, start, tail, cut)
                left_out |= cut[2]
            bounds[number] = place
            start, left, tail = place[1], None, ""
        text = "" if right is None else entries[right]["text"]
        cut = _split_spelling_gap(source, start, end, tail, "" if right is None else text[:rows[right][0][1]], silent)
        if cut is None:
            return entries
        if left is not None:
            bounds[left][1] = get_row_stop(left, start, tail, cut)
        left_out |= cut[2]
        if right is None:
            break
        bounds[right][0] = cut[1]
        for (_, _, first), (_, last, _), (_, _, begin), (_, stop, _) in zip(
                rows[right], rows[right][1:], book[word:], book[word + 1:], strict=False):
            if text[first:last] != source[begin:stop]:
                marks, said = _get_spelling_pieces(source, begin, stop)[0], _get_spelling_pieces(text, first, last)[0]
                found = _match_spelling_marks(source, marks, [text[at] for at in said])
                fold = _get_spelling_fold(source, begin, stop)
                if found is None or fold(text[first:last]) != fold(source[begin:stop]):
                    return entries
                left_out.update(set(marks).difference(found, silent))
        word += len(rows[right])
        start, left, tail, wordless = book[word - 1][2], right, text[rows[right][-1][2]:], []

    def read_words(text):
        return [(match.group(), text[match.start() - 1:match.start()].isspace()) for match in _AUTO_WORDS.finditer(text)]

    spelled = []
    for entry, (begin, stop) in zip(entries, bounds, strict=True):
        text = "".join(char for at, char in enumerate(source[begin:stop], begin) if at not in left_out)
        if "\n" not in entry["text"]:
            text = re.sub(r"\s+", " ", text)
        is_same = is_model_system_row(entry, True) or read_words(text) == read_words(entry["text"])
        spelled.append(entry if is_same else {**entry, "text": text})
    spelled = entries if all(map(operator.is_, spelled, entries)) else spelled
    return _get_german_cut_stripped_rows(source, spelled, analysis)
