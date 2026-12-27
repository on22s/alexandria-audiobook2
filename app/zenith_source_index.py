"""Whole-token source phrase occurrence counting and indexed lookup.

Extracted from :mod:`script_preflight` (#4261).
"""

import re

from zenith_text_normalization import _normalize_words


def get_source_phrase_occurrences(source_normalized, phrase_normalized):
    """Count literal whole-token phrases in word-normalized source text."""
    if not source_normalized or not phrase_normalized:
        return 0
    pattern = r"(?<!\S)" + re.escape(phrase_normalized) + r"(?!\S)"
    return sum(1 for _match in re.finditer(pattern, source_normalized))


def get_source_phrase_counter(source_normalized):
    """Return a counter bound to this immutable source; index only when queried."""
    positions = None

    def ensure_occurrence_count(phrase_normalized):
        nonlocal positions
        if not source_normalized or not phrase_normalized:
            return 0
        if phrase_normalized != " ".join(phrase_normalized.split()):
            return get_source_phrase_occurrences(source_normalized, phrase_normalized)
        if positions is None:
            positions = {}
            for match in re.finditer(r"\S+", source_normalized):
                positions.setdefault(match.group(), []).append(match.start())
        count = 0
        next_start = 0
        first_word = phrase_normalized.split(" ", 1)[0]
        for start in positions.get(first_word, []):
            end = start + len(phrase_normalized)
            if (start >= next_start and source_normalized.startswith(phrase_normalized, start)
                    and (end == len(source_normalized) or source_normalized[end].isspace())):
                count += 1
                next_start = end
        return count

    return ensure_occurrence_count


def source_occurrences_for_text(source_normalized, text_normalized,
                                minimum_tokens=5, *, count_phrase=None):
    """How many times the source carries this entry's content.

    WHY NOT A PLAIN `count`. Two things break exact matching, and both are
    normal rather than defects:

      * Entries are not contiguous spans - narration sits between two spoken
        lines, so joining them finds nothing.
      * The model modernises archaic orthography. Carroll writes "ca'n't";
        the model emits "can't", so Alice's line matches her own book zero
        times while being an obviously faithful rendering.

    Exact matching therefore reports 0 - "the model invented this" - for text
    that is plainly in the book. Alice in Wonderland generated all 25 chunks
    and was discarded, all 919 entries, over two lines that differ from the
    source by one apostrophe.

    So: use the LONGEST window of the entry that the source actually
    contains, and report how often that window occurs. Longest is the most
    distinctive, which keeps the count meaningful - a short common phrase
    would appear everywhere and make a duplication look faithful.

    Entries shorter than `minimum_tokens` require their complete exact phrase;
    longer entries require a matching window of at least `minimum_tokens` words.
    """
    count_phrase = count_phrase or get_source_phrase_counter(source_normalized)
    tokens = text_normalized.split()
    if not tokens or not source_normalized:
        return 0
    joined = " ".join(tokens)
    if len(tokens) <= minimum_tokens:
        return count_phrase(joined)
    whole = count_phrase(joined)
    if whole:
        return whole
    starts = []
    ends = []
    offset = 0
    for token in tokens:
        starts.append(offset)
        offset += len(token)
        ends.append(offset)
        offset += 1
    cache = {}

    def count_window(start, size):
        window = joined[starts[start]:ends[start + size - 1]]
        count = cache.get(window)
        if count is None:
            count = count_phrase(window)
            cache[window] = count
        return count

    # Monotonicity (#3926): any matching window of length L > minimum_tokens
    # contains a matching prefix of every shorter length. Sweep one start
    # cursor and extend ``size`` only on matches (exponential + binary search)
    # so unmatched lines scan in O(len(tokens)) instead of O(len(tokens)^3).
    best_size = 0
    best_count = 0
    size = minimum_tokens
    n_tokens = len(tokens)
    max_size = n_tokens - 1
    for start in range(n_tokens - minimum_tokens + 1):
        if start + size > n_tokens:
            break
        count = count_window(start, size)
        if not count:
            continue
        if size > best_size:
            best_size = size
            best_count = count
        elif count > best_count:
            best_count = count
        limit = min(max_size, n_tokens - start)
        if size < limit and count_window(start, size + 1):
            lo = size + 1
            step = 1
            hi = min(limit, lo + step)
            while hi < limit and count_window(start, hi):
                lo = hi
                step *= 2
                hi = min(limit, lo + step)
            if hi > lo and count_window(start, hi):
                lo = hi
            else:
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    if count_window(start, mid):
                        lo = mid
                    else:
                        hi = mid
            size = lo
            best_size = size
            best_count = count_window(start, size)
    return best_count


def get_source_block_occurrences(source_normalized, block, *, count_phrase=None):
    """Count contiguous support, then require support for every emitted line."""
    count_phrase = count_phrase or get_source_phrase_counter(source_normalized)
    contiguous = count_phrase(_normalize_words(" ".join(block)))
    if source_normalized and not contiguous:
        return min((source_occurrences_for_text(
            source_normalized, _normalize_words(text), count_phrase=count_phrase)
                    for text in block), default=0)
    return contiguous
