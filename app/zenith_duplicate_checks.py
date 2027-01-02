"""Adjacent exact, near-duplicate, and seam narration duplicate checks.

Extracted from :mod:`script_preflight` (#4261).
"""

from sieg_chunk_analysis import as_chunk_analysis
import difflib
import re
from collections import Counter

from dialogue_spans import spoken_spans
from silent_word_characters import remove_silent_word_characters
from zenith_source_index import (
    get_source_block_occurrences,
    get_source_phrase_counter,
    get_source_phrase_occurrences,
)
from zenith_text_normalization import (
    _APOSTROPHE_VARIANTS,
    _finding,
    _normalize_words,
    ensure_combining_mark_word_pattern,
)


def find_adjacent_duplicate_blocks(texts, source_text, *, source_normalized=None, count_phrase=None):
    # Callers pass comparison-normalized entry text, but a soft hyphen or word
    # joiner must not make two copies of one block compare unequal (#2316).
    texts = [remove_silent_word_characters(text) for text in texts]
    findings = []
    occupied = set()
    if source_normalized is None:
        source_normalized = _normalize_words(source_text)
    count_phrase = count_phrase or get_source_phrase_counter(source_normalized)
    for block_size in range(5, 1, -1):
        index = 0
        while index + (2 * block_size) <= len(texts):
            left = texts[index:index + block_size]
            right = texts[index + block_size:index + (2 * block_size)]
            positions = set(range(index, index + (2 * block_size)))
            if (positions.isdisjoint(occupied) and left == right and
                    all(len(text) >= 8 for text in left)):
                # TWO WAYS TO ASK "does the source contain this block?", and
                # the contiguous one alone is wrong.
                #
                # Entries are not contiguous spans of the source - a dialogue
                # entry is followed in the book by narration the next entry
                # skips. So joining two entries and searching for that string
                # finds nothing whenever anything sits between them, and a
                # plain duplication scores 0, which reads as "the model
                # invented this" when it means "these two lines are not
                # adjacent in the book".
                #
                # Alice in Wonderland: the Caterpillar's "Explain yourself!"
                # and Alice's reply were emitted twice. Each line occurs once
                # in the source; joined, they occur zero times, because "said
                # Alice" sits between them. The book generated all 25 chunks,
                # the repair knew how to fix it, and it was thrown away as
                # unresolvable - 919 entries discarded over two lines.
                #
                # So fall back to the per-entry minimum: if every line in the
                # block is in the source, the block is duplicated (removable).
                # Only a line the source lacks entirely is an invention.
                contiguous = count_phrase(_normalize_words(" ".join(left)))
                source_occurrences = get_source_block_occurrences(
                    source_normalized, left, count_phrase=count_phrase)
                # A block the SOURCE itself repeats is faithful
                # transcription, not a defect. seriesb03 opens with its
                # title eight times; the whole-book gate rejected the
                # finished book for reproducing it, after all 49 chunks had
                # generated cleanly. script_repair.py already made this
                # distinction for the repair path - having it in only one of
                # the two places is how the same book failed twice for the
                # same reason (Rule 15: one decision, one implementation).
                faithful = source_occurrences >= 2
                findings.append(_finding(
                    "manual_review" if faithful else "blocking",
                    "adjacent_duplicate_block",
                    f"Entries {index + 1}-{index + block_size} are repeated "
                    + ("immediately, and the source repeats them too."
                       if faithful else "immediately."),
                    list(range(index + 1, index + (2 * block_size) + 1)),
                    block_size=block_size,
                    source_occurrences=source_occurrences,
                    contiguous_block_occurrences=contiguous,
                ))
                occupied.update(positions)
                index += 2 * block_size
            else:
                index += 1
    return findings


# A quoted lexical term can be copied at a split seam in three shapes: its own
# short narrator row, the head of the following narrator row, or twice inside
# one narrator row. The adjacent-block check cannot see a short copy, and at
# book chunk size the recall/trigram/ratio metrics barely move. Candidate
# phrases come from source provenance (bracketed reference terms and lexical
# quote regions) plus bounded narrator seam fragments, so this never becomes
# an unbounded scan of every word phrase in the chunk.
MAX_SEAM_DUPLICATE_WORDS = 10
MAX_SEAM_DUPLICATE_CHARS = 120
MAX_SEAM_DUPLICATE_CANDIDATES = 128
_BRACKETED_TERM = re.compile(r"\[([^\[\]\n]{1,80})\]")
# Quoted reference terms are lexical-quote evidence too. Scan only the short
# paired-quote contents: dialogue rows are excluded from the finding, so this
# cannot turn a repeated spoken line into a narration duplicate.
_QUOTED_TERM = re.compile(r'["“「『«]([^"”」』»\n]{1,80})["”」』»]')


def _is_narration_row(entry):
    if not isinstance(entry, dict):
        return False
    role = str(entry.get("speaker") or entry.get("type") or "")
    return not role or role.casefold() in {"narrator", "narration"}


def _phrase_near_edge(words, phrase_words, side):
    """Whole-phrase match within the bounded window of an entry edge."""
    if not phrase_words or not words:
        return False
    region = words[-MAX_SEAM_DUPLICATE_WORDS:] if side == "end" else words[:MAX_SEAM_DUPLICATE_WORDS]
    size = len(phrase_words)
    return any(region[i:i + size] == phrase_words for i in range(len(region) - size + 1))


def _iter_seam_source_terms(source_text, quote_analysis):
    """Yield the source's bracketed and quoted terms and lexical quote regions."""
    for match in _BRACKETED_TERM.finditer(str(source_text or "")):
        yield match.group(1)
    for match in _QUOTED_TERM.finditer(str(source_text or "")):
        yield match.group(1)
    if not quote_analysis:
        return
    for region in as_chunk_analysis(quote_analysis).regions:
        if region.get("quote_role") and region.get("type") == "NARRATOR":
            yield region.get("text")


def get_seam_duplicate_candidates(source_text, entries, *, quote_analysis=None):
    """Bounded short phrases grounded in source quotes or narrator row edges."""
    candidates = []

    def add(value):
        phrase = _normalize_words(value)
        if (phrase and phrase not in candidates
                and len(phrase.split()) <= MAX_SEAM_DUPLICATE_WORDS
                and len(phrase) <= MAX_SEAM_DUPLICATE_CHARS
                and len(candidates) < MAX_SEAM_DUPLICATE_CANDIDATES):
            candidates.append(phrase)

    for term in _iter_seam_source_terms(source_text, quote_analysis):
        add(term)
    for entry in entries:
        if not _is_narration_row(entry):
            continue
        words = _normalize_words(entry.get("text")).split()
        if words:
            add(" ".join(words[:MAX_SEAM_DUPLICATE_WORDS]))
            add(" ".join(words[-MAX_SEAM_DUPLICATE_WORDS:]))
    return candidates


def _narrator_texts_excluding_source_quotes(source_text, source_narration_text,
                                            entries, narration):
    """Strip source-excluded paired quotes from narration entries within budget.

    When `role_specific` counts the source allowance on `source_narration_text`,
    a quoted span excluded from narration in the source (such as `Exhibit "A"`)
    must not also be counted as extra narration if a narrator row carried it
    verbatim (#2558). Subtracting spoken-row occurrences first keeps any true
    duplicate emitted in both a spoken row and a narrator row, or repeated twice
    inside narration, counted and blocked.
    """
    def quoted_keys(text):
        return Counter(
            key for start, stop in spoken_spans(
                str(text or ""), "paired_quotes", strip_edges=False)
            if (key := _normalize_words(str(text or "")[start:stop]))
        )

    excluded = quoted_keys(source_text) - quoted_keys(source_narration_text)
    if not excluded:
        return None
    for index, entry in enumerate(entries):
        if not narration[index] and isinstance(entry, dict):
            key = _normalize_words(entry.get("text"))
            if key and excluded[key]:
                excluded[key] -= 1
    if not any(excluded.values()):
        return None
    filtered = []
    for index, entry in enumerate(entries):
        raw = entry.get("text") if isinstance(entry, dict) else ""
        if not narration[index] or not isinstance(raw, str) or not raw:
            filtered.append(_normalize_words(raw))
            continue
        spans = spoken_spans(raw, "paired_quotes", strip_edges=False)
        if not spans:
            filtered.append(_normalize_words(raw))
            continue
        parts = []
        cursor = 0
        for start, stop in spans:
            key = _normalize_words(raw[start:stop])
            if key and excluded[key] > 0:
                excluded[key] -= 1
                parts.append(raw[cursor:start])
                parts.append(" ")
                cursor = stop
        parts.append(raw[cursor:])
        filtered.append(_normalize_words("".join(parts)))
    return filtered


def find_seam_duplicate_narration(source_text, entries, *, quote_analysis=None,
                                  role_specific=True, source_narration_text=None,
                                  source_normalized=None, count_phrase=None):
    """Find a short narration quote copied near a split, with source support.

    Pass 1 sometimes splits a sentence at a quoted lexical term (a title, a
    skill, a name) and emits that term a second time: as its own NARRATOR row,
    at the head of the next row, or twice inside one row. ``find_adjacent_
    duplicate_blocks`` starts at two repeated rows and the aggregate fidelity
    metrics stay clean at chunk size, so none of them see the extra copy
    (issue #2143).

    Candidates are short phrases with verified source provenance, not every
    word in the output. A finding needs both a locally duplicated shape and a
    strictly greater whole-token output count than the source. A phrase the
    source itself repeats that many times is faithful transcription and is
    left alone. Dialogue rows (SPOKEN or a character speaker) are excluded
    when ``role_specific`` is true: their contained-quote provenance is
    ``find_contained_source_duplicates``'s job. When a permissive quote policy
    allows a quoted source occurrence to be emitted inside a narrator row,
    source and output roles are not comparable, so both sides are counted in
    full. No fidelity threshold is changed here.
    """
    # Role-specific accounting is only sound when the run's quote policy
    # forces source and output roles to agree.
    use_narration_roles = role_specific and source_narration_text is not None
    allowance_text = source_narration_text if use_narration_roles else source_text
    if use_narration_roles or source_normalized is None:
        source_normalized = _normalize_words(allowance_text)
    count_phrase = count_phrase or get_source_phrase_counter(source_normalized)
    narration = [_is_narration_row(entry) for entry in entries] if role_specific else [True] * len(entries)
    texts = (
        _narrator_texts_excluding_source_quotes(
            source_text, source_narration_text, entries, narration)
        if use_narration_roles else None
    )
    if texts is None:
        texts = [_normalize_words(entry.get("text")) if isinstance(entry, dict) else ""
                 for entry in entries]
    word_lists = [text.split() for text in texts]
    findings = []
    source_terms = None
    for phrase in get_seam_duplicate_candidates(source_text, entries,
                                                quote_analysis=quote_analysis):
        source_count = count_phrase(phrase)
        if source_count < 1:
            # No verified source correspondence: abstain rather than invent
            # a duplicate verdict from a phrase the source cannot confirm.
            continue
        counts = [get_source_phrase_occurrences(text, phrase) if narration[i] else 0
                  for i, text in enumerate(texts)]
        emitted = sum(counts)
        if emitted <= source_count:
            continue
        phrase_words = phrase.split()
        numbers = {number for number, count in enumerate(counts, 1) if count >= 2}
        for index in range(len(texts) - 1):
            if (counts[index] and counts[index + 1]
                    and _phrase_near_edge(word_lists[index], phrase_words, "end")
                    and _phrase_near_edge(word_lists[index + 1], phrase_words, "start")):
                numbers.update((index + 1, index + 2))
        if not numbers:
            continue
        if source_terms is None:
            source_terms = {}
            for term in _iter_seam_source_terms(source_text, quote_analysis):
                key = _normalize_words(term)
                if key and key not in source_terms:
                    source_terms[key] = " ".join(str(term).split())
        display = _source_phrase_surface(allowance_text, phrase, source_terms)
        # #2807: say what was counted, in source casing. A phrase from a row's
        # edge is not a quoted term, and nothing quoted was copied.
        findings.append(_finding(
            "blocking", "seam_duplicate_narration",
            f'The {"quoted term" if phrase in source_terms else "phrase"} "{display}" appears '
            f'{_count_times(emitted)} in {"narration rows" if role_specific else "the rows"} '
            f'but {_count_times(source_count)} in '
            f'{"the source narration" if use_narration_roles else "the source"}; '
            f'remove the extra copy near a split seam or inside one entry.',
            sorted(numbers),
            phrase=phrase, display_phrase=display, source_occurrences=source_count,
            output_occurrences=emitted))
    return findings


def _source_phrase_surface(text, phrase, source_terms):
    """-> `phrase` in the casing `text` holds, falling back to `phrase` (#2807)."""
    if phrase in source_terms:
        return source_terms[phrase]
    phrase_words = phrase.split()
    size = len(phrase_words)
    if not size:
        return phrase
    source = str(text or "")
    word_pattern = ensure_combining_mark_word_pattern(source).pattern
    token_pattern = re.compile(
        rf"(?:{word_pattern})(?:[{re.escape(_APOSTROPHE_VARIANTS)}](?:{word_pattern}))*")
    raw_spans = []
    norm_tokens = []
    for match in token_pattern.finditer(source):
        norm = _normalize_words(match.group())
        if not norm:
            continue
        for piece in norm.split():
            raw_spans.append((match.start(), match.end()))
            norm_tokens.append(piece)
    for idx in range(len(norm_tokens) - size + 1):
        if norm_tokens[idx:idx + size] == phrase_words:
            start = raw_spans[idx][0]
            end = raw_spans[idx + size - 1][1]
            return " ".join(source[start:end].split())
    return phrase


def _count_times(count):
    return "once" if count == 1 else f"{count} times"


def find_adjacent_near_duplicate_entries(texts, source_text, minimum_ratio=0.90, *, exact_findings=None, source_normalized=None, count_phrase=None):
    """Adjacent entry pairs that are near-duplicates of each other but not
    supported by the source - likely model re-generation at a seam.

    Non-blocking evidence only: findings are always ``manual_review``, never
    a rejection - a fallback net for paraphrased seam repeats that slip past
    the exact ``find_adjacent_duplicate_blocks`` check. Deliberately NOT
    wired into ``chunk_quality.validate_chunk_quality`` - any finding there
    sets ``passed: False`` and triggers a retry, which would turn this
    non-blocking net into a blocking gate.
    """
    findings = []
    occupied = set()
    if source_normalized is None:
        source_normalized = _normalize_words(source_text)
    count_phrase = count_phrase or get_source_phrase_counter(source_normalized)
    if exact_findings is None:
        exact_findings = find_adjacent_duplicate_blocks(
            texts, source_text, source_normalized=source_normalized, count_phrase=count_phrase)
    for finding in exact_findings:
        occupied.update(number - 1 for number in finding["entry_numbers"])

    for index in range(len(texts) - 1):
        if index in occupied or (index + 1) in occupied:
            continue
        first, second = texts[index], texts[index + 1]
        if len(first) < 8 or len(second) < 8:
            continue
        first_words = _normalize_words(first).split()
        second_words = _normalize_words(second).split()
        if len(first_words) < 5 or len(second_words) < 5:
            continue
        matcher = difflib.SequenceMatcher(None, first_words, second_words, autojunk=False)
        # Both quick ratios are upper bounds; preserve candidates at the threshold.
        if matcher.real_quick_ratio() < minimum_ratio or matcher.quick_ratio() < minimum_ratio:
            continue
        ratio = matcher.ratio()
        if ratio < minimum_ratio:
            continue

        if source_text:
            # Identical text used twice needs two occurrences in the source to be
            # "genuinely repeated prose"; one occurrence can't back both uses.
            required_occurrences = 2 if first_words == second_words else 1
            first_supported = count_phrase(_normalize_words(first)) >= required_occurrences
            second_supported = count_phrase(_normalize_words(second)) >= required_occurrences
            if first_supported and second_supported:
                continue
            source_checked = True
            source_supported = [first_supported, second_supported]
        else:
            source_checked = False
            source_supported = None

        findings.append(_finding(
            "manual_review", "adjacent_near_duplicate",
            f"Entries {index + 1}-{index + 2} are near-duplicates of each other.",
            [index + 1, index + 2],
            similarity=round(ratio, 4),
            source_checked=source_checked,
            source_supported=source_supported,
        ))
    return findings
