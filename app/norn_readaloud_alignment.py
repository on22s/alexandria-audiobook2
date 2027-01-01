"""Spine-to-chunk word alignment, hidden-word diagnosis, and mismatch hints.

Extracted from :mod:`epub_readaloud` (#4261).
"""
import re
import xml.etree.ElementTree as ET
from bisect import bisect_right
from itertools import zip_longest
from typing import Any
from scene_breaks import is_scene_break_ornament
from source_normalization import map_recorded_source_normalizations

from norn_epub_xml_safety import XHTML_NS
from nanahoshi_alignment_text_match import get_indel

from norn_epub_structure import (
    _XHTML_BODY_EXCLUDE,
    _flow_name,
    _get_excluded_tags,
    _get_flow_exclusions,
    _is_excluded_tag,
    _is_head_element,
    _is_hidden_element,
    _visible_text,
    get_normalized_words,
    get_spoken_text,
    get_spoken_words,
)
from norn_readaloud_markup import _get_script_words, _get_structure_hint


def get_former_entries(script_entries, reading=None):
    """Return the takes with a saved reading, by default the one before #3831."""
    from speech_policy import SIGNS_OF_3768
    from speech_text import get_speech_normalization
    if reading is None:
        reading = SIGNS_OF_3768
    return [{**entry, "prepared_text": get_speech_normalization(entry["text"], reading)["text"]}
            if "text" in entry else entry for entry in script_entries]


def _describe_first_difference(source_words, chunk_words):
    """Name the first word where the EPUB and the spoken script disagree."""
    for position, (book, spoken) in enumerate(zip(source_words, chunk_words)):
        if book != spoken:
            context = " ".join(source_words[max(0, position - 3):position])
            return (f"first difference after {context!r}: EPUB {book!r}, spoken {spoken!r}"
                    if context else f"first difference: EPUB {book!r}, spoken {spoken!r}")
    if len(source_words) > len(chunk_words):
        return f"the spoken script ends before EPUB word {source_words[len(chunk_words)]!r}"
    return "the spoken script continues past the EPUB text"


_HIDDEN_WORDS_NOTE = " The EPUB hides"
# XML has no such character, so a chapter's own text cannot hold this mark.
_HIDDEN_MARK_RE = re.compile('\x01(\\d+)\x01')


def _scan_hidden_elements(read_chapter, path, media_type, legacy_joined, *, older_ruby=False):
    """Collect hidden/<template> word runs for one chapter without scanning visible words yet."""
    root, segments, _full = read_chapter(path, media_type=media_type, legacy_joined=legacy_joined)
    excluded = _get_excluded_tags(media_type)
    order = {id(segment["element"]): number for number, segment in enumerate(segments, 1)}
    hidden, after, started = [], {}, 0
    pending = [(root, excluded)]
    while pending:
        element, policy = pending.pop()
        policy = _get_flow_exclusions(element, policy)
        started = order.get(id(element), started)
        is_template = (_flow_name(element.tag, policy) == 'template'
                       and _is_excluded_tag(element.tag, policy))
        if _is_hidden_element(element, policy) or is_template:
            for node in element.iter():
                for key in [key for key in node.attrib if key.lower() in ('hidden', 'aria-hidden')]:
                    del node.attrib[key]
                if is_template and _flow_name(node.tag, policy) == 'template':
                    node.tag = f'{{{XHTML_NS}}}div'
            tail, element.tail = element.tail, None
            parent = ET.Element(f'{{{XHTML_NS}}}div')
            parent.append(element)
            words = get_spoken_words(_visible_text(
                parent, policy, legacy_joined=legacy_joined, older_ruby=older_ruby))
            # Hide it again from the text around it, and mark its place there.
            element.set('aria-hidden', 'true')
            element.tail = f'\x01{len(hidden)}\x01{tail or ""}'
            after.setdefault(started, []).append(len(hidden))
            hidden.append(words)
        elif _is_head_element(element.tag, policy) or not _is_excluded_tag(element.tag, policy):
            pending.extend((child, policy) for child in reversed(list(element)))
    return segments, excluded, hidden, after


def _place_hidden_runs(segments, excluded, hidden, after, legacy_joined, *, older_ruby=False):
    """Place collected hidden runs among a chapter's visible words."""
    visible, starts = [], []
    runs = [(0, hidden[mark]) for mark in after.get(0, ())]
    for number, segment in enumerate(segments, 1):
        starts.append(len(visible))
        if hidden:
            marked = _visible_text(
                segment["element"], _XHTML_BODY_EXCLUDE if segment.get("in_body") else excluded,
                skip_titles=bool(segment.get("skip_titles")), in_svg=bool(segment.get("in_svg")),
                legacy_joined=legacy_joined, older_ruby=older_ruby)
            if '\x01' in marked:
                pieces = _HIDDEN_MARK_RE.split(marked)
                parts = [get_spoken_words(piece) for piece in pieces[::2]]
                marks = [int(mark) for mark in pieces[1::2]]
                words = get_spoken_words(segment["text"])
                if [word for part in parts for word in part] != words:
                    # The element stands inside a word. Put its words after this segment.
                    parts, marks = [words], []
                for part, mark in zip_longest(parts, marks):
                    visible.extend(part)
                    if mark is not None:
                        runs.append((len(visible), hidden[mark]))
                inside = set(marks)
                runs.extend((len(visible), hidden[mark])
                            for mark in after.get(number, ()) if mark not in inside)
                continue
        visible.extend(get_spoken_words(segment["text"]))
        runs.extend((len(visible), hidden[mark]) for mark in after.get(number, ()))
    return visible, starts, runs


def _find_hidden_words(visible, runs, position, spoken, at, ends):
    """Find the script words at the first mismatch that the EPUB hides.

    ``position`` in ``visible`` and ``at`` in ``spoken`` name one place, and
    ``ends`` holds the end of each chunk in ``spoken``. Returns (start, end)
    in ``spoken``, or None when hidden text does not explain the mismatch.
    """
    while position < len(visible) and at < len(spoken) and visible[position] == spoken[at]:
        position += 1
        at += 1
    for offset, words in reversed(runs):
        # Visible text can repeat the start of the hidden text before it, as
        # after a hidden copy of a heading. The mismatch comes that much later.
        repeated = position - offset
        if not 0 <= repeated <= len(words):
            continue
        start, end = at - repeated, at - repeated + len(words)
        if (start >= 0 and spoken[start:end] == words
                and spoken[end:end + repeated] == visible[offset:position]):
            return start, end
        if repeated:
            continue
        # The user may have removed some of these chunks already. Look for
        # the others in order, and require the visible text after them.
        text = f" {' '.join(words + visible[position:])} "
        hidden_end = len(' '.join(words)) + 1
        cursor, end = 0, at
        for chunk_end in ends[bisect_right(ends, at):]:
            if chunk_end == end:
                continue
            part = f" {' '.join(spoken[end:chunk_end])} "
            found = text.find(part, cursor)
            if not 0 <= found < hidden_end:
                break
            cursor = found + len(part) - 1
            if cursor > hidden_end:
                end += text.count(' ', found, hidden_end)
                break
            end = chunk_end
        if end > at and (position == len(visible) or spoken[end:end + 1] == [visible[position]]):
            return at, end
    return None


def _describe_hidden_words(read_chapter, chapters, segment_index, script_entries, chunk, matched_words, *,
                           older_ruby=False):
    """Say what helps when the script holds words that the EPUB hides.

    ``chapters`` are the (path, media type, legacy_joined) rows of the last
    synchronized chapter and of those read after it. The mismatch is at
    ``segment_index`` of the last row, or at that chapter's end for None, ``matched_words``
    into ``chunk``. Returns '' when hidden text does not explain it.
    """
    visible, starts, runs, offset = [], [], [], 0
    try:
        scanned = [(*_scan_hidden_elements(read_chapter, *chapter, older_ruby=older_ruby), chapter[2])
                   for chapter in chapters]
        if not any(words for _, _, hidden, _, _ in scanned for words in hidden):
            return ""
        for chapter in scanned:
            offset = len(visible)
            words, starts, hidden_runs = _place_hidden_runs(*chapter, older_ruby=older_ruby)
            visible.extend(words)
            for place, hidden_words in hidden_runs:
                if runs and runs[-1][0] == offset + place:
                    runs[-1][1].extend(hidden_words)
                elif hidden_words:
                    runs.append((offset + place, list(hidden_words)))
    except RecursionError:
        # Segmenting skips a hidden element, however deep it is nested.
        return ""
    if not runs:
        return ""
    position = len(visible) if segment_index is None else offset + starts[segment_index]
    spoken, ends = [], []
    for entry in script_entries:
        spoken.extend(_get_script_words(entry["prepared_text"]))
        ends.append(len(spoken))
    found = _find_hidden_words(
        visible, runs, position, spoken, (ends[chunk - 1] if chunk else 0) + matched_words, ends)
    if found is None:
        return ""
    start, end = found
    first, last = bisect_right(ends, start), bisect_right(ends, end - 1)
    if first == last:
        chunks, those, whose = f"chunk {script_entries[first]['index'] + 1}", "that chunk", "its"
    else:
        chunks, those, whose = (f"chunks {script_entries[first]['index'] + 1} to "
                                f"{script_entries[last]['index'] + 1}"), "those chunks", "their"
    if start == (ends[first - 1] if first else 0) and end == ends[last]:
        note = f"the words in audio {chunks}, so the export leaves them out. Delete {those}"
    else:
        words = spoken[start:end]
        if len(words) > 12:
            words = words[:6] + ['...'] + words[-6:]
        note = (f"{' '.join(words)!r} in audio {chunks}, so the export leaves it out. "
                f"Take it out of {those} and generate {whose} audio again")
    return (f"{_HIDDEN_WORDS_NOTE} {note}. If an older version of the app imported this book, "
            "you can also import it again and generate a new script.")


_ALIGNMENT_EXACT_MAX_WORDS = 25_000
_ALIGNMENT_EXACT_MAX_PAIRS = 600_000
_ALIGNMENT_EXACT_MAX_DENSITY = 48
_ALIGNMENT_SAMPLE_BUDGET = 120


def get_word_alignment_score(source_words, script_words):
    """Score a refused match. Exact word coverage alone admits a mapping.

    Count the longest common subsequence even in repetitive chapters. Keep
    the #3763 work limits for larger inputs and for the stdlib fallback.
    """
    import difflib
    from collections import Counter

    if not source_words and not script_words:
        return 1.0
    if not source_words or not script_words:
        return 0.0
    if source_words == script_words:
        return 1.0
    total = len(source_words) + len(script_words)
    if total <= _ALIGNMENT_EXACT_MAX_WORDS:
        indel = get_indel()
        matched = None
        if indel is not None:
            # Divide twice the match count directly to keep difflib's rounding.
            matched = indel.similarity(source_words, script_words)
            # With a pure insertion into repeated prose the greedy matcher
            # can anchor a later copy. Keep that established hint when the
            # original work budget permits it.
            if matched < 2 * min(len(source_words), len(script_words)):
                return matched / total
        script_counts = Counter(script_words)
        pairs = sum(count * script_counts[word] for word, count in Counter(source_words).items())
        if not pairs:
            return 0.0
        if matched is not None and pairs == matched // 2:
            return matched / total  # no competing positions
        if (pairs <= _ALIGNMENT_EXACT_MAX_PAIRS
                and pairs <= _ALIGNMENT_EXACT_MAX_DENSITY * max(len(source_words), len(script_words))):
            return difflib.SequenceMatcher(None, source_words, script_words, autojunk=False).ratio()
        if matched is not None:
            return matched / total

    # Only oversized inputs or a missing accelerator need the bounded
    # estimate. Compare each pair separately so no match crosses a seam.
    a = min(len(source_words), max(1, round(_ALIGNMENT_SAMPLE_BUDGET * len(source_words) / total)))
    b = min(len(script_words), max(1, _ALIGNMENT_SAMPLE_BUDGET - a))
    windows = 1 if min(a, b) <= 4 or a == len(source_words) or b == len(script_words) else 4

    def window(words, limit, index):
        width, extra = divmod(limit, windows)
        width += index < extra
        start = (len(words) - width) * index // max(1, windows - 1)
        return words[start:start + width]

    matched = 0
    for i in range(windows):
        matcher = difflib.SequenceMatcher(
            None, window(source_words, a, i), window(script_words, b, i), autojunk=False)
        matched += sum(block.size for block in matcher.get_matching_blocks())
    return 2.0 * matched / (a + b)


def _get_span_group(segment_words, first, script_words, cursor, *, carried=None,
                    title_words=None, interior_titles=None, allow_open_end=False, spine_segments=None,
                    source_normalizations=None, initial_consumed=None):
    """Smallest segment run from ``first`` that ends with a chunk boundary.

    Segments and chunks are consumed together until their concatenated
    words are equal and end at the same place, whatever the shape: the
    first chunk may overrun the first segment, or a later chunk may run
    on into the next segment (#1844). Returns
    ([(segment_index, word_start, word_end)], end_chunk, is_open,
    used_record_indexes, spoken_overrides), or
    (None, cursor, False, (), {}) when the words disagree or no common
    boundary is reached. ``initial_consumed`` is read-only input; the new
    consumed indexes and rewritten spoken texts are returned for the
    caller to commit only on success (Rule 17).

    ``allow_open_end``: when this document's segments run out while the
    last chunk still has words, the group stays open (``is_open``) for the
    next spine document to finish — a chapter split across files.
    ``carried`` = (group_first_chunk, book_words_already_matched) resumes
    such a group: word offsets continue from the previous document so
    one group keeps one word numbering across files.
    ``title_words`` (#2560) are a navigation label's words spoken at the
    start of the group's first chunk ahead of any segment: they must match
    those chunk words, no member owns them, and a lone segment they lead is
    returned as a group so its word window leaves them out. On a retry,
    interior_titles supplies extraction's exact insertions between segments.
    These words also fall outside both adjacent highlight windows.
    """
    if carried is not None:
        group_start, matched = carried
        spoken = [w for words in script_words[group_start:cursor] for w in words]
        book = spoken[:matched]
        checked = len(book)
    else:
        book, spoken = list(title_words or ()), []
        checked = 0
    members = []
    end = cursor
    trial_consumed = set(initial_consumed or ())
    local_overrides = {}

    def _try_words(candidate_words):
        nonlocal end, checked
        book.extend(candidate_words)
        while len(spoken) < len(book) and end < len(script_words):
            spoken.extend(script_words[end])
            end += 1
        common = min(len(book), len(spoken))
        if book[checked:common] != spoken[checked:common]:
            return False
        checked = common
        return len(spoken) >= len(book)

    for index in range(first, len(segment_words)):
        words = segment_words[index]
        if not words:
            continue
        if interior_titles and index > first:
            for label in interior_titles.get(index, ()):
                if not _try_words(get_spoken_words(label)):
                    return None, cursor, False, (), {}
        saved_book, saved_spoken, saved_end, saved_checked = (
            len(book), len(spoken), end, checked)
        if not _try_words(words):
            if not (source_normalizations and spine_segments is not None):
                return None, cursor, False, (), {}
            del book[saved_book:]
            del spoken[saved_spoken:]
            end, checked = saved_end, saved_checked
            mapped_text, used = map_recorded_source_normalizations(
                spine_segments[index]["text"], source_normalizations,
                consumed=trial_consumed)
            if not used:
                return None, cursor, False, (), {}
            mapped_spoken = get_spoken_text(mapped_text)
            mapped_words = get_normalized_words(mapped_spoken)
            if not mapped_words:
                trial_consumed.update(used)
                continue
            if not _try_words(mapped_words):
                return None, cursor, False, (), {}
            trial_consumed.update(used)
            local_overrides[index] = mapped_spoken
            words = mapped_words
        members.append((index, saved_book, saved_book + len(words)))
        if len(spoken) == len(book):
            # A lone segment exactly covered by whole chunks is the plain
            # case, not a group, unless it finishes a carried group.
            if len(members) > 1 or carried is not None or title_words:
                return members, end, False, trial_consumed, local_overrides
            return None, cursor, False, (), {}
    if allow_open_end and members and len(spoken) > len(book):
        return members, end, True, trial_consumed, local_overrides
    return None, cursor, False, (), {}


def _get_title_prefixed_groups(insertions, skipped_labels, segment_index, segment_words,
                               script_words, cursor, *, allow_span, spine_segments,
                               source_normalizations, initial_consumed):
    """Navigation labels spoken at the start of the chunk before their segment (#2560).

    The caller supplies only extracted insertions at this segment's start.
    Its text and any following segments must end on a real chunk boundary
    inside the document. Return every distinct fit so ambiguity can refuse.
    """
    chunk = script_words[cursor]
    found = []
    remaining = (tuple(get_spoken_words(label)) for label in insertions.get(segment_index, ()))
    # Earlier whole title chunks can consume separate insertions at this
    # boundary. The combined chunk needs an insertion still ahead of them.
    for skipped in skipped_labels:
        if not any(words == skipped for words in remaining):
            return found
    for words in dict.fromkeys(remaining):
        if not words or len(chunk) <= len(words) or tuple(chunk[:len(words)]) != words:
            continue
        members, end, _is_open, used, overrides = _get_span_group(
            segment_words, segment_index, script_words, cursor, title_words=words,
            interior_titles=insertions,
            spine_segments=spine_segments, source_normalizations=source_normalizations,
            initial_consumed=initial_consumed)
        if members and (allow_span or len(members) == 1):
            found.append((members, end, used, overrides))
    return found


_JOINED_WORDS_NOTE = (
    " The script has the same letters with other word breaks. If an older version of the app "
    "imported this book, import it again and generate a new script.")


def _describe_joined_words(segment_words, segment_index, spoken):
    """Say so when the script has the EPUB's letters but other word breaks (#3702)."""
    book = ''.join(word for words in segment_words[segment_index:segment_index + 20]
                   for word in words)
    said = ''.join(spoken)
    if not said or not (book.startswith(said) or said.startswith(book)):
        return ''
    return _JOINED_WORDS_NOTE


def _get_labels_before_words(labels, segment_words):
    """Move the navigation labels of a silent ornament to the next segment with words, or to the end."""
    moved = {}
    for index, names in sorted((labels or {}).items()):
        while index < len(segment_words) and not segment_words[index]:
            index += 1
        moved.setdefault(index, []).extend(names)
    return moved


class _LazyWords:
    """Compute spoken or script words per item on demand and cache each index."""
    __slots__ = ("_items", "_extract", "_cache")

    def __init__(self, items, extract):
        self._items = items
        self._extract = extract
        self._cache = {}

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self._items)))]
        if index < 0:
            index += len(self._items)
        if not 0 <= index < len(self._items):
            raise IndexError(index)
        words = self._cache.get(index)
        if words is None:
            words = self._extract(self._items[index])
            self._cache[index] = words
        return words

    def __iter__(self):
        for i in range(len(self._items)):
            yield self[i]


class _SynchronizationRefusal(ValueError):
    """The script or its timing failed to match a successfully read chapter."""
    fitted: tuple[int, int] | None = None


def _get_mismatch(message, chunk, words=0):
    """Return a refusal that records how many chunks, and words of the next one, fitted before it."""
    error = _SynchronizationRefusal(message)
    error.fitted = (chunk, words)
    return error


def map_spine_to_chunks(spine_segments, script_entries, *, start=0, threshold=None, require_full_coverage=False,
                        allow_span=False, optional_titles=None, carry=None, allow_open_end=False,
                        source_normalizations=None, initial_consumed_normalizations=None,
                        allow_joined_title=False, get_inserted_titles=None, get_hidden_note=None):
    """Map each spine segment to a contiguous chunk range or fail closed.

    script_entries: [{index, prepared_text, start_frame, end_frame}]
    Matching is sequential and monotonic with exact normalized token
    coverage: similarity is only a search hint, never authority for
    different actual spoken text. A changed word fails even at high ratio.
    Coverage must be exact and contiguous from ``cursor``: leading,
    interior or trailing dropped chunks (including missing/corrupt clip
    rows, which never reach ``script_entries``) fail closed rather than
    fabricating positions. ``threshold`` is retained for backwards
    compatibility but ignored; exact coverage is the authority.

    Many chunks may form one segment (split). One chunk spanning
    multiple segments has no exact segment boundary and is refused
    explicitly with a spanning error — inventing sub-paragraph timing
    would fabricate positions. With ``allow_span`` (#1844) the smallest
    run of segments whose combined words end exactly on a chunk
    boundary becomes one span group instead: every member row carries
    the group's chunk range and frames plus ``span_group`` (the group's
    first chunk) and ``span_words`` (its [start, end) word offsets in
    the group's concatenated chunk words). No frame inside the group is
    invented here; callers either time members from aligned tokens or
    highlight the whole group as one block.

    ``optional_titles`` maps a segment index to navigation labels that
    script extraction may have spoken just before it (a TOC title it
    inserted because the chapter body has no matching heading). Only when
    that segment fails to map, and the chunk at the cursor is exactly one
    of those labels, is the chunk consumed with no highlight and the
    segment retried; a heading that is really in the text always maps
    first. For labels within a longer chunk, ``get_inserted_titles``
    supplies actual insertions at the segment start. When a label fits
    (#2560), the segment, or the smallest run of segments that ends on a
    chunk boundary, takes the whole chunk range; its rows carry
    ``span_words`` that leave the label's words out, so aligned timing
    never gives them to the text (:func:`_get_title_prefixed_groups`).

    Chunk-timed exports may also map a bodyless root's title and visible
    flow together when its title matches a navigation label, the first
    chunk starts with the title and some flow, and the contiguous chunks
    cover exactly the title followed by the flow.

    ``allow_open_end`` lets the last span group stay open when the
    document ends inside a chunk (a chapter split across files); its rows
    carry ``crosses_document``. Pass :func:`get_open_group_carry` of that
    mapping as ``carry`` for the next document, which finishes the group
    first. Only aligned (Qwen) timing can place such a split; chunk-timed
    builds refuse it.

    ``source_normalizations`` are recorded preprocessing rewrites; a segment
    that does not match its raw spine words is retried through the shared
    mapping helper and, when it matches, its rewritten spoken text is carried
    on the row as ``spoken_text``. ``initial_consumed_normalizations`` is
    read-only input; the returned consumed set is the caller's to carry into
    the next spine document (Rule 17).

    ``get_hidden_note`` takes a segment index, a chunk and the words already
    matched in it. It returns what a refusal at that place adds when the EPUB
    hides the script's words there (:func:`_describe_hidden_words`), or ''.

    Returns (mapping, end_cursor, consumed_normalizations), retaining each
    row's original segment_index.
    """
    if not spine_segments:
        raise ValueError("Spine document has no readable segments.")
    if not script_entries:
        raise ValueError("There are no script entries with audio to synchronize.")
    if not isinstance(start, int) or start < 0 or start > len(script_entries):
        raise ValueError("Spine mapping cursor is invalid.")
    script_words = _LazyWords(script_entries, lambda entry: _get_script_words(entry["prepared_text"]))
    # EPUB text is compared as it would be spoken (#1844), the way every
    # script chunk was: prepared_text is already speech-prepared.
    segment_words = _LazyWords(spine_segments, lambda segment: get_spoken_words(segment["text"]))
    inserted_titles = None
    skipped_labels = {}
    optional_titles = _get_labels_before_words(optional_titles, segment_words)
    mapping: list[dict[str, Any]] = []
    cursor = start
    segment_index = -1
    consumed = set(initial_consumed_normalizations or ())
    initial_consumed_count = len(consumed)

    def _append_group(members, group_start, group_end, crosses, still_open=False,
                      spoken_overrides=None):
        for member_index, word_start, word_end in members:
            member = spine_segments[member_index]
            row = {"fragment": member["fragment"], "text": member["text"],
                   "segment_index": member_index,
                   "chunk_indexes": list(range(group_start, group_end)),
                   "start_frame": script_entries[group_start]["start_frame"],
                   "end_frame": script_entries[group_end - 1]["end_frame"],
                   "span_group": group_start,
                   "span_words": (word_start, word_end)}
            if spoken_overrides and member_index in spoken_overrides:
                row["spoken_text"] = spoken_overrides[member_index]
            if crosses:
                row["crosses_document"] = True
            if still_open:
                row["open_group"] = True
            mapping.append(row)

    def _get_note(index, chunk, matched_words=0):
        return get_hidden_note(index, chunk, matched_words) if get_hidden_note is not None else ""

    def _match_chunks(target_words):
        combined = []
        for candidate in range(cursor, len(script_entries)):
            combined.extend(script_words[candidate])
            if len(combined) > len(target_words):
                return None
            if combined == target_words:
                return candidate + 1
        return None

    if carry is not None:
        # Finish the span group the previous spine document left open.
        group_start, matched = carry["group"], carry["matched_words"]
        if not (0 <= group_start < start <= len(script_entries)):
            raise ValueError("Spine mapping carry is invalid.")
        members, group_end, still_open, used, carry_overrides = _get_span_group(
            segment_words, 0, script_words, start, carried=(group_start, matched),
            allow_open_end=allow_open_end, spine_segments=spine_segments,
            source_normalizations=source_normalizations,
            initial_consumed=consumed)
        if not members:
            first_text = next((s["text"] for s, w in zip(spine_segments, segment_words) if w), "")
            raise _get_mismatch(
                f"A script chunk continues past the end of the previous EPUB file, but the "
                f"next file does not start with its remaining words (next file starts "
                f"{first_text[:80]!r}).{_get_note(0, group_start, matched)}", group_start, matched)
        consumed.update(used)
        _append_group(members, group_start, group_end, True, still_open,
                      spoken_overrides=carry_overrides)
        segment_index = members[-1][0]
        cursor = group_end
        if still_open:
            return mapping, cursor, consumed
    while segment_index + 1 < len(spine_segments):
        segment_index += 1
        segment = spine_segments[segment_index]
        source_words = segment_words[segment_index]
        if not source_words:
            # A separately recorded turn can use its own frames. A silent
            # ornament without a matching audio row keeps no highlight.
            if (cursor < len(script_entries) and not script_words[cursor]
                    and script_entries[cursor]["prepared_text"].strip() in
                    (segment["text"].strip(), get_spoken_text(segment["text"]).strip())):
                entry = script_entries[cursor]
                mapping.append({"fragment": segment["fragment"], "text": segment["text"],
                                "segment_index": segment_index, "chunk_indexes": [cursor],
                                "start_frame": entry["start_frame"], "end_frame": entry["end_frame"],
                                "wordless": True})
                cursor += 1
            continue
        if cursor >= len(script_entries):
            if source_normalizations:
                mapped_text, used = map_recorded_source_normalizations(
                    segment["text"], source_normalizations, consumed=consumed)
                if used and not get_spoken_words(mapped_text):
                    consumed.update(used)
                    continue
            raise _get_mismatch(
                f"No unambiguous synchronization for spine text: {segment['text'][:80]!r} "
                f"(script exhausted)", cursor)
        end_candidate = _match_chunks(source_words)
        mapped_spoken = None
        if end_candidate is None and source_normalizations:
            mapped_text, used = map_recorded_source_normalizations(
                segment["text"], source_normalizations, consumed=consumed)
            if used:
                candidate_spoken = get_spoken_text(mapped_text)
                mapped_words = get_normalized_words(candidate_spoken)
                if not mapped_words:
                    consumed.update(used)
                    continue
                end_candidate = _match_chunks(mapped_words)
                if end_candidate is not None:
                    consumed.update(used)
                    mapped_spoken = candidate_spoken
        if end_candidate is None and allow_joined_title and (title := segment.get("bodyless_title")):
            title_words = get_spoken_words(title)
            labels = optional_titles.get(segment_index, ())
            first_chunk = script_words[cursor]
            if (title_words and len(first_chunk) > len(title_words)
                    and first_chunk[:len(title_words)] == title_words
                    and any(title_words == get_spoken_words(label) for label in labels)):
                end_candidate = _match_chunks(title_words + source_words)
        if end_candidate is None:
            # A chunk runs on past this segment: the first chunk overruns
            # it, or a later chunk carries on into the next segment.
            members, group_end, still_open, used, group_overrides = (
                _get_span_group(segment_words, segment_index, script_words, cursor,
                                allow_open_end=allow_open_end,
                                spine_segments=spine_segments,
                                source_normalizations=source_normalizations,
                                initial_consumed=consumed)
                if allow_span else (None, cursor, False, (), {}))
            if not members and inserted_titles is None and get_inserted_titles is not None:
                # A span can reach a label several chunks past the cursor.
                # Cache the document's insertions independently of that cursor.
                inserted_titles = _get_labels_before_words(get_inserted_titles(), segment_words)
            if not members and allow_span and inserted_titles:
                # A single chunk can cover the preceding paragraph, an
                # inserted title and its paragraph. Require exact book order
                # and a real chunk boundary within this file.
                members, group_end, still_open, used, group_overrides = _get_span_group(
                    segment_words, segment_index, script_words, cursor,
                    interior_titles=inserted_titles, spine_segments=spine_segments,
                    source_normalizations=source_normalizations, initial_consumed=consumed)
            if members:
                consumed.update(used)
                _append_group(members, cursor, group_end, still_open, still_open,
                              spoken_overrides=group_overrides)
                segment_index = members[-1][0]
                cursor = group_end
                if still_open:
                    break
                continue
            titles = optional_titles.get(segment_index, ())
            actual_titles = (inserted_titles or {}).get(segment_index, ())
            skipped = skipped_labels.get(segment_index, ())
            if any(get_spoken_words(label) == script_words[cursor]
                   for label in (actual_titles or titles)[len(skipped):]):
                # An inserted navigation title was spoken here: its audio
                # plays without a highlight, then this segment is retried.
                skipped_labels.setdefault(segment_index, []).append(tuple(script_words[cursor]))
                cursor += 1
                segment_index -= 1
                continue
            prefixed = _get_title_prefixed_groups(
                inserted_titles or {}, skipped,
                segment_index, segment_words, script_words, cursor, allow_span=allow_span,
                spine_segments=spine_segments,
                source_normalizations=source_normalizations, initial_consumed=consumed)
            if len(prefixed) > 1:
                raise _get_mismatch(
                    f"More than one navigation label fits the start of audio chunk "
                    f"{script_entries[cursor]['index'] + 1} in book order before spine text "
                    f"{segment['text'][:80]!r}; refusing to choose one.", cursor)
            if prefixed:
                (members, group_end, used, group_overrides), = prefixed
                consumed.update(used)
                _append_group(members, cursor, group_end, False,
                              spoken_overrides=group_overrides)
                if len(members) == 1:
                    # A lone paragraph is an ordinary row; only its word
                    # window (which leaves the label's words out) is kept.
                    del mapping[-1]["span_group"]
                segment_index = members[-1][0]
                cursor = group_end
                continue
            element = segment.get("element")
            structure = _get_structure_hint(element.iter()) if element is not None else ""
            probe = [w for words in script_words[cursor:cursor + 3] for w in words]
            if len(probe) > len(source_words) and probe[:len(source_words)] == source_words:
                raise _get_mismatch(
                    f"One script chunk spans multiple spine segments "
                    f"(first spine text {segment['text'][:80]!r} continues beyond one segment); "
                    f"supported mapping is one segment per contiguous chunk range "
                    f"— re-split the chunk or re-align the script.{structure}"
                    f"{_get_note(segment_index, cursor)}", cursor, len(source_words))
            hint = get_word_alignment_score(source_words, probe) if probe else 0.0
            fitted = next((position for position, (book, spoken) in enumerate(zip(source_words, probe, strict=False))
                           if book != spoken), min(len(source_words), len(probe)))
            raise _get_mismatch(
                f"No unambiguous synchronization for spine text: {segment['text'][:80]!r} "
                f"(no exact contiguous normalized coverage; partial hint {hint:.2f}; "
                f"{_describe_first_difference(source_words, probe)}, "
                f"at audio chunk {script_entries[cursor]['index'] + 1} in book order){structure}"
                f"{_get_note(segment_index, cursor)}"
                f"{_describe_joined_words(segment_words, segment_index, script_words[cursor])}",
                cursor, fitted)
        chunk_indexes = list(range(cursor, end_candidate))
        row = {"fragment": segment["fragment"], "text": segment["text"],
               "segment_index": segment_index,
               "chunk_indexes": chunk_indexes,
               "start_frame": script_entries[cursor]["start_frame"],
               "end_frame": script_entries[end_candidate - 1]["end_frame"]}
        if mapped_spoken is not None:
            row["spoken_text"] = mapped_spoken
        mapping.append(row)
        cursor = end_candidate
    for label in optional_titles.get(len(segment_words), ()):
        if script_words[cursor:cursor + 1] == [get_spoken_words(label)]:
            cursor += 1  # Only a silent ornament follows this title in its file.
    if (cursor == start and not mapping and len(consumed) == initial_consumed_count
            and not any(is_scene_break_ornament(segment["text"]) for segment in spine_segments)):
        raise _SynchronizationRefusal("No spine text could be synchronized.")
    if require_full_coverage:
        used = {index for row in mapping for index in row["chunk_indexes"]}
        first, last = min(used), max(used)
        gap = [i for i in range(first, last + 1) if i not in used]
        if gap:
            raise ValueError(f"Script entries {gap} have no unambiguous spine match; failing closed.")
        missing = [entry["index"] for entry in script_entries if entry["index"] not in used]
        if missing:
            raise ValueError(
                f"Script entries {missing} have no unambiguous spine match; failing closed.")
    return mapping, cursor, consumed
