"""Contained-source duplicate detection and quotation-boundary guards.

Extracted from :mod:`script_preflight` (#4261).
"""

import re
import unicodedata
from bisect import bisect_left, bisect_right, insort
from collections import Counter
from heapq import heappop, heappush
from itertools import pairwise

from alexandria_alignment import is_same_number, is_spelled_number
from dialogue_spans import (BLANK_LINE, PAIRED, classify_german_high_marks,
                            is_inch_mark, spoken_spans)
from silent_word_characters import WORD_BOUNDARIES
from zenith_source_index import get_source_phrase_occurrences
from zenith_text_normalization import (
    _HORIZONTAL_GAP_SPACES,
    _INTRAWORD_APOSTROPHE_VARIANT_RE,
    _NUMERAL_GAP_MARKS,
    _boundary_insensitive_key,
    _build_boundary_insensitive_matcher,
    _cf_as_space,
    _comparison_offset_map,
    _comparison_text,
    _comparison_word_pattern,
    _emitted_sentence_offsets,
    _finding,
    _fused_run_gap_joins,
    _gap_is_one_paragraph,
    _number_gap_line_breaks,
    _raw_number_gap,
    get_comparison_tokens_and_gaps,
    get_comparison_word_view,
)


def _build_number_spelling_digit_index(tokens, whole_number):
    """Index whole digit tokens by the words beside them.

    A source window that spells a needle with one digit differs at exactly that
    token: every other token matches. So its start is the digit's position
    minus the needle's offset, and the digit sits beside the needle words that
    surround it. Keyed by one neighbour (a digit at the window's first or last
    position) or both (an interior digit), this derives candidate starts in time
    proportional to the needle's spelled positions instead of scanning every
    position of its first word (#2304 P1). Acceptance still walks every indexed
    digit beside a matching needle word, so it also grows with how common that
    neighbour word is in the book. The candidate set is identical to
    "every source start plus every digit": an accepted window contains exactly
    one digit, at a needle word that ``is_spelled_number`` accepts, so the
    index yields it and adds nothing that can pass the exact-window check.
    """
    by_next, by_previous, by_pair = {}, {}, {}
    for index, token in enumerate(tokens):
        if not token.isdigit() or not whole_number[index]:
            continue
        previous = tokens[index - 1] if index else None
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if following is not None:
            by_next.setdefault(following, []).append(index)
        if previous is not None:
            by_previous.setdefault(previous, []).append(index)
        if previous is not None and following is not None:
            by_pair.setdefault((previous, following), []).append(index)
    return by_next, by_previous, by_pair


def _number_spelling_digit_lines(tokens, fusable, words, digit_index):
    """Non-overlapping source windows that spell ``words`` with one whole digit.

    ``words`` must carry no digit: the number rule only asks for a digit-free
    needle, so the one difference is always the source digit. Ordering and the
    non-overlap rule are the caller's: starts are taken in source order, and an
    accepted window consumes its span so copies cannot overlap.
    """
    lines = Counter()
    if len(words) < 2:
        return lines
    last = len(words) - 1
    by_next, by_previous, by_pair = digit_index
    starts = set()
    # Only a spelled-number word can be the one difference. Asking for its
    # neighbours' digit positions keeps the work independent of how often the
    # needle's first word occurs in the book.
    for position, word in enumerate(words):
        if not is_spelled_number([word]):
            continue
        if position == 0:
            starts.update(by_next.get(words[1], ()))
        elif position == last:
            starts.update(index - position for index
                          in by_previous.get(words[position - 1], ()))
        else:
            starts.update(index - position for index in by_pair.get(
                (words[position - 1], words[position + 1]), ()))
    next_free = 0
    span = len(words)
    for start in sorted(starts):
        if start < next_free or start + span > len(tokens):
            continue
        window = tokens[start:start + span]
        differences = [index for index, (left, right)
                       in enumerate(zip(words, window)) if left != right]
        if (len(differences) != 1
                or not all(fusable[position]
                           for position in range(start + 1, start + span))):
            continue
        digits = window[differences[0]]
        spelled = words[differences[0]]
        if (digits.isdigit() and is_spelled_number([spelled])
                and is_same_number([spelled], [digits])):
            next_free = start + span
            lines[" ".join(window)] += 1
    return lines


def _trusted_quotation_range(text, start, stop, high_mark_roles=((), ()), *, limit=None):
    """Return the supported quotation body, or None when no body is proven.

    Self-paired marks need the shape of an opener and closer at the two ends.
    Distinct marks can close later nested quotes after an earlier unclosed
    opener. Match closing marks to the most recent openings within the
    parser span. Adjacent copies of a closer are one closing event for
    duplicate counting. Paragraph reopenings do not start another body.
    The caller sets `limit` to the start of the next recognized quotation
    when one exists, so the closing scan stops before that opener.
    """
    if start <= 0 or stop >= len(text):
        return None
    opener = text[start - 1]
    closer = text[stop]
    if (opener, closer) not in PAIRED:
        return None
    if opener == closer:
        before = text[start - 2] if start >= 2 else "\n"
        after = text[stop + 1] if stop + 1 < len(text) else "\n"
        return (start, stop) if not before.isalnum() and not after.isalnum() else None

    high_closers, high_openers = high_mark_roles
    openings = [start]
    previous_opening = start
    position = text.find(opener, start, stop)
    while position != -1:
        if position not in high_closers:
            if not BLANK_LINE.search(text, previous_opening, position):
                openings.append(position + 1)
            previous_opening = position + 1
        position = text.find(opener, position + 1, stop)
    if len(openings) == 1:
        return start, stop

    limit = len(text) if limit is None else limit
    next_opening = text.find(opener, stop + 1, limit)
    while next_opening in high_closers:
        next_opening = text.find(opener, next_opening + 1, limit)
    if next_opening != -1:
        limit = next_opening
    paragraph_break = BLANK_LINE.search(text, stop + 1, limit)
    if paragraph_break is not None:
        limit = paragraph_break.start()

    matched = 1
    body_end = previous_closer = stop
    extra_closer = text.find(closer, stop + 1, limit)
    while extra_closer != -1 and matched < len(openings):
        if (extra_closer not in high_openers
                and not is_inch_mark(text, extra_closer, closer, True, opener=opener)):
            if extra_closer != previous_closer + 1:
                matched += 1
                body_end = extra_closer
            previous_closer = extra_closer
        extra_closer = text.find(closer, extra_closer + 1, limit)
    body_start = openings[-matched]
    return (body_start, body_end) if body_start < body_end else None


def _claim_crosses_source_boundary(span_start, span_stop, hard_boundaries,
                                   quotation_ranges, sentence_breaks=(), first=0):
    """Whether source tokens [start, stop) may not be claimed as one copy.

    `hard_boundaries` are the paragraph gaps no claim may cross.
    `quotation_ranges` are the token ranges of the recognized source quotation
    bodies, ordered by start and non-overlapping. `spoken_spans` merges any
    overlapping or touching body, so its ranges cannot nest; a nested range is
    still tolerated and counted once, because this predicate is also called
    directly. An overlapping-but-not-nested pair is not produced by that
    parser and is not supported.

    A claim is a copy when it is disjoint from every body, sits inside one body,
    or contains whole bodies: a source line that embeds a quotation is still one
    line, and that quotation's own edges are inside the claimed span (#2462 r9
    F1). A claim that takes only part of a body and spills past its edge is not
    a copy, because the part is not a unit the author repeated.

    A claim may contain several bodies, and does when the line it spells has
    narration around or between its quotations: `"go home," she said, "wait
    here."` is one source copy whose claim contains two bodies plus `she said`
    (#2462 review 10 F1). Adjacent bodies with no narration between them are
    separate fragments (`"Go home!" "Go" "home!"`, #2462 gate 5 B1) unless a
    sentence end in `sentence_breaks` separates every adjacent pair of bodies,
    making a complete adjacent-quote line such as `"Go home!" "Wait here."`
    (#2510).

    `first` is the index of the first body to read. A caller that checks
    thousands of runs passes the count of leading bodies that all end at or
    before `span_start`, so it does not rescan them for every run (#2715).
    """
    if hard_boundaries:
        index = bisect_right(hard_boundaries, span_start)
        if index < len(hard_boundaries) and hard_boundaries[index] < span_stop:
            return True
    if not quotation_ranges:
        return False
    bodies = covered = 0
    covered_start = covered_stop = 0
    adjacent_complete = True
    for index in range(first, len(quotation_ranges)):
        begin, stop = quotation_ranges[index]
        if stop <= span_start:
            continue
        if span_stop <= begin:
            break
        if span_start <= begin and stop <= span_stop:
            if begin >= covered_start and stop <= covered_stop:
                # Nested in a body already counted: one body, not two.
                continue
            if bodies and adjacent_complete:
                gap = bisect_left(sentence_breaks, begin)
                if not (gap < len(sentence_breaks)
                        and sentence_breaks[gap] == begin):
                    adjacent_complete = False
            bodies += 1
            covered += stop - begin
            covered_start, covered_stop = begin, stop
        elif not (begin <= span_start and span_stop <= stop):
            return True
    # Bodies that cover the whole claim are adjacent fragments of one written
    # line unless a sentence end separates every adjacent body (#2510). One word
    # outside them - the line's narration - also makes the claim a line again.
    return (bodies > 1 and covered == span_stop - span_start
            and not adjacent_complete)


def find_contained_source_duplicates(entries, source_text, *, source_normalized=None):
    """Reject proven excess quotation copies; never delete or trust greedy mapping.

    Compare distinct whole-token source occurrences with quoted occurrences in
    larger entries plus separate character entries. Plain narrative rendering
    can introduce words, so other containment is review-only. Known expansions
    add conservative capacity; unknown number/sound rendering cannot prove loss.
    Span coordinates below are word-normalized, not raw source offsets.
    """
    canonical = get_comparison_word_view

    source_text = str(source_text or "")
    source_is_ascii = source_text.isascii()
    # A boundary character is non-ASCII, so only a non-ASCII source can carry
    # one; an ASCII source keeps the old single key (and the old output key).
    source_has_boundaries = (
        not source_is_ascii
        and any(character in source_text for character in WORD_BOUNDARIES))
    # When the source treats a boundary character as a word break, an output
    # that keeps it does too. Otherwise the output keeps the previous treatment
    # of deleting it, so an ASCII source's behaviour is unchanged. (#2293)
    output_boundaries = "space" if source_has_boundaries else "fused"
    if len(source_text) + sum(len(e.get("text", "")) for e in entries
                              if isinstance(e, dict) and isinstance(e.get("text"), str)) > 4000000:
        return [_finding("manual_review", "contained_duplicate_budget_exhausted",
                         "Quotation provenance input exceeded its size budget; review without deleting text.",
                         [], character_budget=4000000)]
    texts = [canonical(e.get("text"), word_boundaries=output_boundaries)
             if isinstance(e, dict) else "" for e in entries]
    character_rows = {i for i, e in enumerate(entries) if isinstance(e, dict)
                      and str(e.get("speaker") or e.get("type") or "").casefold()
                      not in {"", "narrator", "narration"}}
    quoted = [[canonical(e["text"][a:b], word_boundaries=output_boundaries)
               for a, b in spoken_spans(e["text"], "paired_quotes",
                                        strip_edges=False)]
              if isinstance(e, dict) and isinstance(e.get("text"), str) else [] for e in entries]
    # Token Aho-Corasick: scan each source/output region once, not once per
    # character phrase. Suffix matches have a fixed budget; exhaustion abstains.
    from collections import deque
    needles = list(dict.fromkeys(texts[i] for i in sorted(character_rows) if texts[i]))
    if not needles:
        return []
    # A line may be spelled more than one way in the source itself ("the cat"
    # and "thecat" in one book), so no single source key sees every copy. The
    # spelling-independent matcher is built lazily on the first needle that
    # exceeds its per-view capacity, so clean books pay nothing for it.
    match_boundary_copies = None
    needle_starts = {needle.split()[0] for needle in needles}
    # The audit word view was tokenized with the mark-dropping _WORD_RE, so it
    # is only trustworthy for an ASCII source with no apostrophe variant: there
    # casefold cannot add a mark, NFKC cannot change an ASCII character, and the
    # apostrophe guard covers the one other difference. Any other source is
    # rebuilt through canonical so a mark casefold produced ("İ" -> "i\u0307")
    # or typography is not dropped from the source while the needle keeps it.
    source_comparison_text = None
    if (source_normalized is not None
            and source_is_ascii
            and not _INTRAWORD_APOSTROPHE_VARIANT_RE.search(source_text)):
        source = source_normalized
    else:
        source_comparison_text = _comparison_text(source_text)
        source = " ".join(
            _comparison_word_pattern(source_comparison_text).findall(
                source_comparison_text))
    # A boundary character may be rendered either way by the model: the source
    # "Go\u200bhome" is the same single line as "Go home" and as "Gohome". Count
    # support under both keys and, per needle, keep the larger count as its
    # capacity, so a duplicate is proven whichever spelling was written and a
    # faithful single copy stays clean. A source without a boundary character
    # has one key and skips the extra scan entirely.
    source_keys = [source]
    if source_has_boundaries:
        fused_source = canonical(source_text, word_boundaries="fused")
        if fused_source != source:
            source_keys.append(fused_source)
    unspent_counts = output_words = output_positions = run_groups = total_runs = None
    run_begins = max_run_words = output_word_counts = None
    out_flat = output_starts = offset_to_word = None
    source_tokens = source_positions = None
    normalized_source_tokens = normalized_source_origins = None
    normalized_source_positions = None
    normalized_source_changed = False
    source_run_gaps = source_run_paragraphs = None
    source_sentence_breaks = ()
    source_numeric_breaks = ()
    source_numeral_edge = None
    source_hard_boundaries = None
    source_quotation_ranges = ()
    source_quotation_reach = None
    source_body_starts = source_adjacent_body_starts = None
    source_interruptions = None
    normalized_source_joinable = normalized_source_paragraphs = None
    normalized_source_hard = normalized_source_numeric_break = None
    digit_words_unemitted = None
    number_line_view = None

    def ensure_unspent():
        """Tokenize the output once and index every unemitted-source-word run.

        A run is a span of consecutive output words whose concatenation equals
        an unemitted source word exactly ("somit" explains "mit" only where
        "so" and "mit" are adjacent). Only a word that is a prefix of an
        unemitted token can begin a run, so an output that never re-splits a
        source word does no per-token work. For a startable word the candidates
        are the sorted unemitted tokens carrying it as a prefix; each is a run
        when the characters between its word boundaries equal it. The
        concatenation is tested as one string slice, never grown word by word,
        so a very long unspaced token stays a single comparison instead of a
        quadratic walk.
        """
        nonlocal unspent_counts, output_words, output_positions, run_groups, total_runs
        nonlocal run_begins, max_run_words, output_word_counts
        nonlocal out_flat, output_starts, offset_to_word
        if unspent_counts is not None:
            return
        output_words = " ".join(texts).split()
        output_word_counts = Counter(output_words)
        unspent_counts = Counter(source.split()) - output_word_counts
        output_positions = {}
        for position, word in enumerate(output_words):
            if word in needle_starts:
                output_positions.setdefault(word, []).append(position)
        tokens = sorted(unspent_counts)
        run_groups, total_runs, max_run_words = [], 0, 0
        if not tokens:
            return
        prefix_tokens = {}

        def tokens_with_prefix(word):
            found = prefix_tokens.get(word)
            if found is None:
                found = []
                index = bisect_left(tokens, word)
                while index < len(tokens) and tokens[index].startswith(word):
                    found.append(tokens[index])
                    index += 1
                prefix_tokens[word] = found
            return found

        startable = {word for word in output_word_counts if tokens_with_prefix(word)}
        if not startable:
            return
        output_starts = [0]
        total = 0
        for word in output_words:
            total += len(word)
            output_starts.append(total)
        offset_to_word = {offset: index for index, offset in enumerate(output_starts)}
        out_flat = "".join(output_words)
        for begin, word in enumerate(output_words):
            if word not in startable:
                continue
            start = output_starts[begin]
            remaining = len(out_flat) - start
            row = []
            for token in tokens_with_prefix(word):
                size = len(token)
                if size > remaining:
                    continue
                stop = offset_to_word.get(start + size)
                if stop is None or stop - begin < 2:
                    continue
                if out_flat.startswith(token, start):
                    row.append((stop, token))
            if row:
                row.sort()
                run_groups.append((begin, row))
                total_runs += len(row)
                max_run_words = max(max_run_words, row[-1][0] - begin)
        run_begins = [begin for begin, _row in run_groups]

    def ensure_source_tokens():
        nonlocal source_tokens, source_positions
        if source_tokens is not None:
            return
        source_tokens = source.split()
        source_positions = {}
        for index, token in enumerate(source_tokens):
            source_positions.setdefault(token, []).append(index)

    def ensure_normalized_source_tokens():
        """Tokenize the source through the same invisible-character normalizer.

        The union claim compares a `_cf_as_space` phrase with source tokens, so
        the source has to run through the same function: a ZWNJ inside a source
        token ("cd\\u200cef") otherwise leaves its copy unclaimable while the
        needle's normalized words reach it (#2462). One character becomes one
        space, so a token can split into several words; each word is mapped
        back to its original token index, and a matched phrase claims the whole
        original tokens it came from, so `claimed` stays in primary-key space.
        """
        nonlocal normalized_source_tokens, normalized_source_origins
        nonlocal normalized_source_positions, normalized_source_changed
        if normalized_source_tokens is not None:
            return
        assert source_tokens is not None
        tokens, origins = [], []
        for index, token in enumerate(source_tokens):
            for piece in _cf_as_space(token).split():
                tokens.append(piece)
                origins.append(index)
        positions = {}
        for index, piece in enumerate(tokens):
            positions.setdefault(piece, []).append(index)
        normalized_source_tokens = tokens
        normalized_source_origins = origins
        normalized_source_positions = positions
        normalized_source_changed = (
            len(tokens) != len(source_tokens)
            or any(piece != token
                   for piece, token in zip(tokens, source_tokens)))

    def ensure_source_run_gaps_and_paragraphs():
        """Fill the gap-before-each-token lists: joinable and paragraph-only.

        The fused-run pass credits a run of `source_tokens` whose concatenation
        equals the group key, so it needs the gap between each pair of tokens -
        which `source.split()` has thrown away. The comparison tokenizer is the
        one definition of those gaps; a token list that does not line up with
        `source_tokens` withholds the pass (the sentinel empty list) rather than
        guess. Built lazily: only a group whose emissions exceed their capacity
        reads it.

        Two parallel lists are kept: `source_run_gaps` applies the whole
        joinability rule, and `source_run_paragraphs` applies only the paragraph
        (one line) part. The sentence part may be relaxed by an emitted
        spelling (see the group loop), the paragraph part never is.
        """
        nonlocal source_run_gaps, source_run_paragraphs, source_sentence_breaks
        nonlocal source_numeric_breaks, source_numeral_edge
        if source_run_gaps is not None:
            return
        matcher = match_boundary_copies
        if matcher is not None:
            comparison = matcher.source_comparison
            tokens = matcher.source_tokens
            token_spans = matcher.source_token_spans
        else:
            comparison = source_comparison_text
            if comparison is None:
                comparison = _comparison_text(source_text)
            token_spans = []
            tokens, _fusable = get_comparison_tokens_and_gaps(
                source_text, comparison_text=comparison,
                token_spans=token_spans)
        if tokens != source_tokens:
            source_run_gaps = source_run_paragraphs = []
            source_numeric_breaks = ()
            return
        gaps = [True]
        paragraphs = [True]
        numeric_breaks = []
        # NFKC folds a Roman numeral character to Latin letters ("\u2165" ->
        # "vi"), so its digit status is read from the source character the
        # comparison offset came from. Only a source carrying one pays for
        # the offset map (#2701).
        numeral_positions = (
            _comparison_offset_map(source_text, comparison, "space")
            if re.search("[\u2160-\u2188]", source_text) else None)

        def is_numeral(offset, character):
            if character.isdigit():
                return True
            return (numeral_positions is not None
                    and "\u2160" <= source_text[numeral_positions[offset]] <= "\u2188")

        def is_numeral_edge(index, last):
            """Whether token `index` starts, or with `last` ends, with a numeral."""
            if last:
                return is_numeral(token_spans[index][1] - 1, tokens[index][-1])
            return is_numeral(token_spans[index][0], tokens[index][0])

        for index, ((_, previous_stop), (start, _stop)) in enumerate(
                pairwise(token_spans), start=1):
            gap = comparison[previous_stop:start]
            gaps.append(_fused_run_gap_joins(gap))
            paragraphs.append(_gap_is_one_paragraph(gap))
            # Punctuation between two digit tokens ("5-6", "5:30", "5/6",
            # "5, 6", "\u2165-\u2166") is a numeral separator, never word
            # hyphenation (#2484).
            if (is_numeral_edge(index - 1, True)
                    and is_numeral_edge(index, False)
                    and not all(character.isspace()
                                or unicodedata.category(character) == "Cf"
                                for character in gap)):
                numeric_breaks.append(index)
        source_run_gaps = gaps
        source_run_paragraphs = paragraphs
        source_sentence_breaks = tuple(
            index for index, (joins, one_paragraph) in
            enumerate(zip(gaps, paragraphs)) if one_paragraph and not joins)
        source_numeric_breaks = tuple(numeric_breaks)
        source_numeral_edge = is_numeral_edge

    def ensure_hard_source_boundaries():
        """Source tokens a mixed-spelling claim may not cross (#2462 gate 5 B1).

        A paragraph break is hard for a raw or normalized claim: a phrase that
        straddles two source lines is not a copy of either, and crediting it can
        spend the two tokens the real copies need. The recognized quotation
        bodies are collected instead of their edges, so a claim can contain
        complete bodies - a source line that embeds its quotations is still one
        line (#2462 r9 F1, review 10 F1) - while a claim that takes part of a
        body and spills past its edge, or consists of nothing but adjacent
        bodies, is rejected by `_claim_crosses_source_boundary` (#2462 gate 5
        B1). The boundaries and ranges are derived once from the existing
        quotation span parser and the comparison offset map, so both claim
        passes and the fused run share one definition (Rule 15). A body whose
        own marks do not pair (a mismatched OCR quote) is dropped first, so the
        narration it swallowed stays claimable (#2462 review 10 F2). A paragraph
        break that lies inside one recognized
        quotation is not a boundary between source spans - the quotation parser
        already decided the speech continues across it - so only a break outside
        every recognized span is hard. A fold whose offsets cannot be mapped
        keeps the paragraph list and no ranges rather than guess at a quotation.
        """
        nonlocal source_hard_boundaries, source_quotation_ranges
        if source_hard_boundaries is not None:
            return
        ensure_source_run_gaps_and_paragraphs()
        assert source_run_paragraphs is not None
        paragraph_breaks = {index for index, one_paragraph
                            in enumerate(source_run_paragraphs) if not one_paragraph}
        matcher = match_boundary_copies
        parsed_spans = (spoken_spans(source_text, "paired_quotes", strip_edges=False)
                        if source_run_gaps and matcher is not None else [])
        # German closing high marks share a glyph with English opening marks.
        # Use the same roles as the parser when checking for a repeated opener.
        high_mark_roles = (classify_german_high_marks(source_text)[:2]
                           if parsed_spans and "„" in source_text else ((), ()))
        quotation_spans = []
        for index, (parsed_start, parsed_stop) in enumerate(parsed_spans):
            limit = parsed_spans[index + 1][0] - 1 if index + 1 < len(parsed_spans) else None
            trusted = _trusted_quotation_range(
                source_text, parsed_start, parsed_stop, high_mark_roles, limit=limit)
            if trusted is not None:
                quotation_spans.append(trusted)
        # Single-quoted speech is read by the one apostrophe-aware parser
        # (#2331), so `don't`, `'tis` and `the Smiths'` never open or close a
        # body. Nested speech belongs to its outer body (#2887): a span that
        # opens or closes inside a double-quoted one is left as it was, and a
        # span that holds whole double-quoted ones is kept.
        if (source_run_gaps and matcher is not None
                and ("'" in source_text or "‘" in source_text)):
            from pass_quality import get_unambiguous_single_quoted_speech_spans
            parsed_starts = [start for start, _stop in parsed_spans]
            for opener, start, stop, closer in (
                    get_unambiguous_single_quoted_speech_spans(
                        source_text, paired_openers=[start - 1 for start, _ in quotation_spans])):
                before = bisect_right(parsed_starts, opener)
                last = bisect_right(parsed_starts, closer)
                if ((not before or parsed_spans[before - 1][1] < opener)
                        and (not last or parsed_spans[last - 1][1] < closer)):
                    quotation_spans.append((start, stop))
        positions = None
        if quotation_spans and matcher is not None:
            if (source_is_ascii
                    and len(source_text) == len(matcher.source_comparison)
                    and not _INTRAWORD_APOSTROPHE_VARIANT_RE.search(source_text)):
                positions = range(len(source_text) + 1)
            else:
                positions = _comparison_offset_map(
                    source_text, matcher.source_comparison, "space")
        if positions is None or matcher is None:
            # Without the offset map or any quotation body, the paragraph list
            # is the only boundary needed.
            source_hard_boundaries = tuple(sorted(paragraph_breaks))
            source_quotation_ranges = ()
            return
        token_spans = matcher.source_token_spans
        starts = [start for start, _stop in token_spans]
        ends = [stop for _start, stop in token_spans]
        quotation_spans.sort()
        ranges = []
        for span_start, span_stop in quotation_spans:
            low = bisect_left(positions, span_start)
            if low >= len(positions) or positions[low] != span_start:
                continue
            high = bisect_left(positions, span_stop)
            if high >= len(positions) or positions[high] != span_stop:
                continue
            begin = bisect_right(ends, low)
            stop = bisect_left(starts, high)
            if begin < stop:
                ranges.append((begin, stop))
        boundaries = set(paragraph_breaks)
        # A paragraph break inside one recognized source quotation is not a
        # boundary between source spans: the quotation parser already decided
        # that the speech continues across it, so the claim stays inside one
        # source unit. A break outside every recognized span is still hard.
        for index in paragraph_breaks:
            gap_start = positions[token_spans[index - 1][1]]
            gap_stop = positions[token_spans[index][0]]
            if any(start <= gap_start and gap_stop <= stop
                   for start, stop in quotation_spans):
                boundaries.discard(index)
        source_hard_boundaries = tuple(sorted(boundaries))
        source_quotation_ranges = tuple(ranges)

    def get_quotation_scan_start(span_start):
        """Count the leading source bodies that all end at or before `span_start`.

        The count is the `first` argument of `_claim_crosses_source_boundary`.
        It reads the running furthest body end, built once per source, so a
        nested body is never skipped while it can still reach the span.
        """
        nonlocal source_quotation_reach
        if source_quotation_reach is None:
            reach = []
            furthest = 0
            for _begin, stop in source_quotation_ranges:
                furthest = max(furthest, stop)
                reach.append(furthest)
            source_quotation_reach = reach
        return bisect_right(source_quotation_reach, span_start)

    def get_source_body_starts():
        """Start of every source quotation body, built once per source."""
        nonlocal source_body_starts
        if source_body_starts is None:
            source_body_starts = [begin for begin, _stop in source_quotation_ranges]
        return source_body_starts

    def get_source_adjacent_body_starts():
        """Starts of bodies that open right where the previous body ends."""
        nonlocal source_adjacent_body_starts
        if source_adjacent_body_starts is None:
            source_adjacent_body_starts = {
                begin for (_previous_begin, previous_stop), (begin, _stop)
                in pairwise(source_quotation_ranges)
                if previous_stop == begin}
        return source_adjacent_body_starts

    def get_source_interruptions():
        """Bodies that narration interrupts, built once per source (#2724).

        Maps a body's end, as an original token index, to the next body, as
        `(begin, stop, sentence, numeric, inner)`, when narration in the same
        paragraph separates the two: `"Go," she said, "home."` is one line
        that the narration interrupts. `sentence` says whether a sentence end
        closes the first body or the narration before the next: one inside the
        narration (`"Now," proceeds Mr. Brown, "go."`) belongs to the narration
        and does not split the spoken line. `numeric` says whether the first
        body ends and the next begins with a numeral, read by the same rule as
        the run's numeric breaks (#2484, #2701). `inner` says whether a
        sentence ends inside the narration: the story has moved on, perhaps to
        another speaker, so only whole bodies on both sides are one line.
        Adjacent bodies are not in the map: the fused pass reads them as one
        body cut by its marks.
        """
        nonlocal source_interruptions
        if source_interruptions is None:
            # Only runs with aligned source gaps can reach the interruption pass.
            assert source_hard_boundaries is not None
            assert source_run_gaps is not None and source_numeral_edge is not None
            jumps = {}
            pairs = []
            open_ranges = []
            last_child = {}
            for begin, stop in source_quotation_ranges:
                while open_ranges and open_ranges[-1][1] <= begin:
                    open_ranges.pop()
                parent = (open_ranges[-1] if open_ranges and stop <= open_ranges[-1][1]
                          else None)
                if parent in last_child:
                    pairs.append((last_child[parent], (begin, stop)))
                last_child[parent] = (begin, stop)
                open_ranges.append((begin, stop))
            for (_previous_begin, previous_stop), (begin, stop) in pairs:
                if previous_stop >= begin:
                    continue
                hard = bisect_left(source_hard_boundaries, previous_stop)
                if (hard < len(source_hard_boundaries)
                        and source_hard_boundaries[hard] <= begin):
                    continue
                jumps[previous_stop] = (
                    begin, stop,
                    not (source_run_gaps[previous_stop] and source_run_gaps[begin]),
                    source_numeral_edge(previous_stop - 1, True)
                    and source_numeral_edge(begin, False),
                    not all(source_run_gaps[gap]
                            for gap in range(previous_stop + 1, begin)))
            source_interruptions = jumps
        return source_interruptions

    def ensure_normalized_source_joinable():
        """Whether the gap before each normalized source word may join a run.

        A word split out of one primary-key token is joined to its siblings by
        the one Cf normalizer, so that boundary is joinable; across two original
        tokens, every primary-key gap between them must be joinable. The list is
        parallel to `normalized_source_tokens`, so the fused-run pass can stop at
        a paragraph break or a sentence end (#2462 gate B1). A second list holds
        the paragraph part alone, because the sentence part is relaxed where an
        emitted spelling carries a sentence mark at the same key offset. A third
        holds the hard boundaries - a paragraph break - that no emitted mark may
        relax (#2462 gate 5 B1). Recognized quotation bodies are not hard gaps: a
        run may contain one whole body, and `_claim_crosses_source_boundary`
        judges the run once its span is known (#2462 r9).
        """
        nonlocal normalized_source_joinable, normalized_source_paragraphs
        nonlocal normalized_source_hard, normalized_source_numeric_break
        if normalized_source_joinable is not None:
            return
        ensure_source_run_gaps_and_paragraphs()
        ensure_hard_source_boundaries()
        if not source_run_gaps:
            normalized_source_joinable = normalized_source_paragraphs = []
            normalized_source_hard = normalized_source_numeric_break = []
            return
        assert source_run_paragraphs is not None and source_hard_boundaries is not None
        assert normalized_source_tokens is not None and normalized_source_origins is not None
        if not normalized_source_changed:
            # Every normalized word is its original token, so the two gap
            # lists line up one to one.
            hard_set = set(source_hard_boundaries)
            numeric_set = set(source_numeric_breaks)
            normalized_source_joinable = list(source_run_gaps)
            normalized_source_paragraphs = list(source_run_paragraphs)
            normalized_source_hard = [index in hard_set
                                      for index in range(len(normalized_source_tokens))]
            normalized_source_numeric_break = [
                index in numeric_set
                for index in range(len(normalized_source_tokens))]
            return
        joinable = [True]
        paragraphs = [True]
        hard = [False]
        numeric_break = [False]
        for index in range(1, len(normalized_source_tokens)):
            left = normalized_source_origins[index - 1]
            right = normalized_source_origins[index]
            if left == right:
                joinable.append(True)
                paragraphs.append(True)
                hard.append(False)
                numeric_break.append(False)
            else:
                span = range(left + 1, right + 1)
                joinable.append(all(source_run_gaps[gap] for gap in span))
                paragraphs.append(all(source_run_paragraphs[gap] for gap in span))
                first = bisect_right(source_hard_boundaries, left)
                hard.append(
                    first < len(source_hard_boundaries)
                    and source_hard_boundaries[first] <= right)
                first_num = bisect_right(source_numeric_breaks, left)
                numeric_break.append(
                    first_num < len(source_numeric_breaks)
                    and source_numeric_breaks[first_num] <= right)
        normalized_source_joinable = joinable
        normalized_source_paragraphs = paragraphs
        normalized_source_hard = hard
        normalized_source_numeric_break = numeric_break

    def claim_source_copies(phrase, tokens, positions, claimed, deferred, *,
                            origins=None):
        """Credit every contiguous, unclaimed occurrence of `phrase`.

        `positions` indexes the first word and `tokens` holds the words.
        `claimed` is the shared set of source positions already spent; this call
        reads it and does NOT modify it. Returns `(count, claimed_positions)`,
        where `claimed_positions` is the set of positions this call credited, so
        the caller merges them into `claimed` (Rule 17). With `origins`, `tokens`
        is the normalized view and each word maps back to its original token
        index, so an occurrence claims whole original tokens and no copy is
        credited twice. `source_hard_boundaries` and `source_quotation_ranges`
        keep paragraph gaps and recognized quotation bodies in view.

        Defer matches that cross sentence breaks. The fused pass can admit
        a break at the same key offset as a mark in the emitted line. After
        that pass, an unmatched break can still supply a copy if its tokens
        are free.
        """
        count = 0
        credited = set()
        length = len(phrase)
        last = 0
        for start in positions.get(phrase[0], ()):
            if start < last or tokens[start:start + length] != phrase:
                continue
            stop = start + length
            span = (range(start, stop) if origins is None
                    else range(origins[start], origins[stop - 1] + 1))
            # One original token cannot carry two copies. A normalized phrase
            # can match several times inside one Cf-split source token, so the
            # local `credited` set is checked beside the caller's `claimed`:
            # both are read-only here (gate 5 B2).
            if any(index in claimed or index in credited for index in span):
                continue
            if _claim_crosses_source_boundary(
                    span.start, span.stop, source_hard_boundaries,
                    source_quotation_ranges):
                continue
            first_break = bisect_right(source_sentence_breaks, span.start)
            if (first_break < len(source_sentence_breaks)
                    and source_sentence_breaks[first_break] < span.stop):
                deferred.add((span.start, span.stop))
                continue
            count += 1
            credited.update(span)
            last = stop
        return count, credited

    def expand_run(begin, stop, index, occurrence_start, occurrence_stop):
        """Render one occurrence through consecutive source tokens.

        The run pins output words [begin, stop) to source token `index`. Each
        further unit consumes whole output words equal to the next source token
        exactly; a unit of two or more words is a fused token the word scan
        cannot see. A needle may straddle two fused tokens or a fused token and
        a whole word, so the window grows from the first touched unit to cover
        the occurrence. Returns (start, stop, fused tokens, fused spans, unit
        boundaries) or None when the surrounding output does not reproduce the
        source tokens in order.
        """
        # A straddling run needs both the source index and the output offsets.
        assert source_tokens is not None and out_flat is not None
        assert output_starts is not None and offset_to_word is not None
        start_word, stop_word = begin, stop
        left_index = right_index = index
        fused, spans, units = [], [], [(begin, stop, index)]
        if stop - begin >= 2:
            fused.append(source_tokens[index])
            spans.append((begin, stop))
        while start_word > occurrence_start:
            if left_index == 0:
                return None
            target = source_tokens[left_index - 1]
            end = output_starts[start_word]
            previous = offset_to_word.get(end - len(target))
            if previous is None or previous >= start_word:
                return None
            if not out_flat.startswith(target, output_starts[previous]):
                return None
            left_index -= 1
            units.append((previous, start_word, left_index))
            if start_word - previous >= 2:
                fused.append(target)
                spans.append((previous, start_word))
            start_word = previous
        while stop_word < occurrence_stop:
            if right_index + 1 >= len(source_tokens):
                return None
            target = source_tokens[right_index + 1]
            start = output_starts[stop_word]
            following = offset_to_word.get(start + len(target))
            if following is None or following <= stop_word:
                return None
            if not out_flat.startswith(target, start):
                return None
            right_index += 1
            units.append((stop_word, following, right_index))
            if following - stop_word >= 2:
                fused.append(target)
                spans.append((stop_word, following))
            stop_word = following
        units.sort()
        return start_word, stop_word, tuple(fused), tuple(spans), units

    def unspent_token_support(needle, *, counted_whole_tokens=None,
                              capacity_claimed=None):
        """Copies of a needle that an unemitted source word explains.

        A needle fused into a longer source word is invisible to the word scan.
        An unemitted source word explains the needle only where consecutive
        output words concatenate to it exactly ("somit" explains "mit" beside
        "so" and nothing else); a word emitted elsewhere cannot. A whole-word
        occurrence may also straddle two unemitted tokens, or an unemitted token
        and a whole word: the window covering it must reproduce a consecutive
        source-token sequence, with every fused token rendered by adjacent
        output words and every whole word by itself. Windows may not overlap and
        each unemitted source copy is used once, so reuse cannot hide a genuine
        repeat. Source tokens already counted into capacity are excluded, so a
        fused whole-token copy is never counted twice: `capacity_claimed` is
        every token span the capacity arithmetic already spent, from the
        primary-key scan or from the spelling-independent boundary matcher.
        """
        ensure_unspent()
        if not unspent_counts or not run_groups:
            return 0
        assert output_words is not None and output_positions is not None
        assert total_runs is not None and run_begins is not None
        available_counts = (unspent_counts - counted_whole_tokens
                            if counted_whole_tokens else unspent_counts)
        if not available_counts:
            return 0
        words = output_words
        phrase = needle.split()
        length = len(phrase)
        occurrences, last = [], 0
        for position in output_positions.get(phrase[0], ()):
            if position >= last and words[position:position + length] == phrase:
                occurrences.append(position)
                last = position + length
        if not occurrences:
            return 0
        ends = [position + length for position in occurrences]
        # Each run is worth the occurrences fully inside it. A dense occurrence
        # array costs two lookups per run; when occurrences are sparse, two
        # bisects are cheaper than building one. Choose per needle.
        if total_runs * 4 > len(words):
            ends_at = [0] * (len(words) + 2)
            for end in ends:
                ends_at[end] += 1
            for position in range(1, len(ends_at)):
                ends_at[position] += ends_at[position - 1]

            def value_of(begin, stop):
                return ends_at[stop] - ends_at[begin + length - 1]
        else:
            def value_of(begin, stop):
                return (bisect_right(ends, stop)
                        - bisect_right(ends, begin + length - 1))
        raw = []
        # Only a run whose span covers an occurrence can be worth anything. A
        # run is at most max_run_words long, so its begin lies in this window;
        # bisecting the sorted begins keeps a many-needle book linear in the
        # runs near each needle, not in the whole book.
        lo = bisect_left(run_begins, occurrences[0] - max_run_words)
        hi = bisect_right(run_begins, occurrences[-1] + length - 1)
        for index in range(lo, hi):
            begin, row = run_groups[index]
            for stop, token in row:
                # A short run cannot contain a whole occurrence. It may
                # still support a straddling occurrence in the pass below.
                if stop - begin < length or not available_counts[token]:
                    continue
                value = value_of(begin, stop)
                if value:
                    raw.append((begin, stop, (token,), value))
        if length >= 2:
            # A multi-word occurrence can straddle a source token boundary, where
            # no single run contains it. A run can also be straddled on both
            # sides at once, so one fused copy explains the occurrence before it
            # and the occurrence after it. Grow one window from each run that is
            # straddled, covering every such occurrence, and keep the windows
            # that reproduce consecutive source tokens.
            windows = {}
            claimed = None
            for index in range(lo, hi):
                begin, row = run_groups[index]
                for stop, token in row:
                    if not available_counts[token]:
                        continue
                    first = bisect_right(ends, begin)
                    after = bisect_left(occurrences, stop)
                    cover_start = cover_stop = None
                    for other in range(first, after):
                        other_start, other_end = occurrences[other], ends[other]
                        if begin <= other_start and other_end <= stop:
                            continue
                        if cover_start is None or other_start < cover_start:
                            cover_start = other_start
                        if cover_stop is None or other_end > cover_stop:
                            cover_stop = other_end
                    if cover_start is None:
                        continue
                    if source_tokens is None:
                        ensure_source_tokens()
                    assert source_tokens is not None and source_positions is not None
                    if claimed is None:
                        # Source copies already counted into capacity (either
                        # by the primary-key scan or by the spelling-independent
                        # counter when it raised capacity) must not be credited
                        # a second time through a straddle window.
                        if capacity_claimed is not None:
                            claimed = set(capacity_claimed)
                        else:
                            claimed = set()
                            source_last = 0
                            for source_start in source_positions.get(phrase[0], ()):
                                if (source_start >= source_last
                                        and source_tokens[source_start:source_start + length] == phrase):
                                    claimed.update(range(source_start, source_start + length))
                                    source_last = source_start + length
                    for position in source_positions.get(token, ()):
                        expanded = expand_run(begin, stop, position,
                                              cover_start, cover_stop)
                        if expanded is None:
                            continue
                        window_start, window_stop, fused, spans, units = expanded
                        if not fused or (window_start, window_stop, fused) in windows:
                            continue
                        value = 0
                        window_low = bisect_left(occurrences, window_start)
                        window_high = bisect_right(occurrences, window_stop - length)
                        for other in range(window_low, window_high):
                            other_start, other_end = occurrences[other], ends[other]
                            if not any(unit_start < other_end and unit_stop > other_start
                                       for unit_start, unit_stop in spans):
                                continue
                            touched = {source_index for unit_start, unit_stop, source_index
                                       in units
                                       if unit_start < other_end and unit_stop > other_start}
                            if touched & claimed:
                                continue
                            value += 1
                        if value:
                            windows[(window_start, window_stop, fused)] = value
            for (begin, stop, fused), value in windows.items():
                raw.append((begin, stop, fused, value))
        raw.sort(key=lambda item: (item[0], item[1]))
        candidates, groups = [], []
        for item in raw:
            if groups and groups[-1][0] == item[0]:
                groups[-1][1].append(len(candidates))
            else:
                groups.append((item[0], [len(candidates)]))
            candidates.append(item)

        def tokens_fit(usage, tokens):
            return all(usage[token] + count <= available_counts[token]
                       for token, count in Counter(tokens).items())

        def add_usage(usage, tokens):
            for token, count in Counter(tokens).items():
                usage[token] += count

        def exact():
            suffix = [0] * (len(candidates) + 1)
            for index in range(len(candidates) - 1, -1, -1):
                suffix[index] = suffix[index + 1] + candidates[index][3]
            best = 0

            def search(index, next_free, usage, covered):
                nonlocal best
                if covered + suffix[index] <= best:
                    return
                if covered > best:
                    best = covered
                if index == len(candidates):
                    return
                begin, stop, tokens, value = candidates[index]
                if begin >= next_free and tokens_fit(usage, tokens):
                    add_usage(usage, tokens)
                    search(index + 1, stop, usage, covered + value)
                    for token, count in Counter(tokens).items():
                        usage[token] -= count
                search(index + 1, next_free, usage, covered)

            search(0, 0, Counter(), 0)
            return best

        if len(candidates) <= 16:
            return exact()

        def solve(excluded_indices=frozenset(), excluded_tokens=frozenset()):
            """Best coverage ignoring token counts, and the runs that give it.

            Candidates arrive in position order, so pushing each to its stop and
            draining a stop-ordered heap answers "best coverage ending at or
            before this word" without sorting every candidate.
            """
            heap, best_before, pick_before = [], 0, -1
            predecessor = {}
            for begin, group in groups:
                while heap and heap[0][0] <= begin:
                    _stop, covered, index = heappop(heap)
                    if covered > best_before:
                        best_before, pick_before = covered, index
                for index in group:
                    if index in excluded_indices or any(
                            token in excluded_tokens for token in candidates[index][2]):
                        continue
                    predecessor[index] = pick_before
                    heappush(heap, (candidates[index][1],
                                    best_before + candidates[index][3], index))
            best, pick = 0, -1
            while heap:
                _stop, covered, index = heappop(heap)
                if covered > best:
                    best, pick = covered, index
            chain = []
            while pick != -1:
                chain.append(pick)
                pick = predecessor[pick]
            return best, chain

        def over_used(chain):
            usage = Counter()
            for index in chain:
                usage.update(candidates[index][2])
            return {token for token, count in usage.items()
                    if count > available_counts[token]}

        total, chain = solve()
        excess = over_used(chain)
        if not excess:
            return total
        best_valid = 0
        # Dropping copies from the DP selection leaves a valid, disjoint set.
        kept, remaining = [], Counter()
        for index in sorted(chain, key=lambda index: -candidates[index][3]):
            tokens = candidates[index][2]
            if tokens_fit(remaining, tokens):
                add_usage(remaining, tokens)
                kept.append(index)
        best_valid = sum(candidates[index][3] for index in kept)
        # A greedy in position order: longest run first at each free position.
        next_free, usage, covered = 0, Counter(), 0
        for begin, group in groups:
            if begin < next_free:
                continue
            chosen = None
            for index in group:
                if tokens_fit(usage, candidates[index][2]):
                    chosen = index
            if chosen is None:
                continue
            add_usage(usage, candidates[chosen][2])
            covered += candidates[chosen][3]
            next_free = candidates[chosen][1]
        best_valid = max(best_valid, covered)
        if len(candidates) <= 200000:
            # A greedy by descending coverage, latest position first.
            buckets = {}
            for index, (_begin, _stop, _tokens, value) in enumerate(candidates):
                buckets.setdefault(value, []).append(index)
            chosen_stops, usage, covered = [], Counter(), 0
            for value in sorted(buckets, reverse=True):
                for index in reversed(buckets[value]):
                    begin, stop, tokens, _value = candidates[index]
                    if not tokens_fit(usage, tokens):
                        continue
                    slot = bisect_left(chosen_stops, (begin, -1))
                    if (slot and chosen_stops[slot - 1][1] > begin) or (
                            slot < len(chosen_stops) and chosen_stops[slot][0] < stop):
                        continue
                    add_usage(usage, tokens)
                    insort(chosen_stops, (begin, stop))
                    covered += value
            best_valid = max(best_valid, covered)
            # Retry the DP without one over-used run, then without every run of
            # every over-used token; either can recover a shorter correct
            # assignment that the unconstrained DP's first answer hid.
            tried = 0
            for index in chain:
                if tried >= 4:
                    break
                if any(token in excess for token in candidates[index][2]):
                    tried += 1
                    recovered, recovered_chain = solve(frozenset((index,)))
                    if not over_used(recovered_chain):
                        best_valid = max(best_valid, recovered)
            recovered, recovered_chain = solve(excluded_tokens=frozenset(excess))
            if not over_used(recovered_chain):
                best_valid = max(best_valid, recovered)
        return best_valid
    transitions, failure, terminal, suffix = [{}], [0], [None], [0]
    lengths = []
    for ident, needle in enumerate(needles):
        words = needle.split()
        lengths.append(len(words))
        state = 0
        for word in words:
            if word not in transitions[state]:
                if len(transitions) >= 50000:
                    return [_finding("manual_review", "contained_duplicate_budget_exhausted",
                                     "Quotation provenance index exceeded its node budget; review without deleting text.",
                                     [], node_budget=50000)]
                transitions[state][word] = len(transitions)
                transitions.append({}); failure.append(0); terminal.append(None); suffix.append(0)
            state = transitions[state][word]
        terminal[state] = ident
    queue = deque(transitions[0].values())
    while queue:
        state = queue.popleft()
        for word, child in transitions[state].items():
            queue.append(child)
            fallback = failure[state]
            while fallback and word not in transitions[fallback]:
                fallback = failure[fallback]
            failure[child] = transitions[fallback].get(word, 0)
            parent = failure[child]
            suffix[child] = parent if terminal[parent] is not None else suffix[parent]
    source_counts = [0] * len(needles)
    output_counts = [0] * len(needles)
    quote_counts = [0] * len(needles)
    source_spans = [[] for _ in needles]
    carriers = [set() for _ in needles]
    separate = [[] for _ in needles]
    needle_ids = {needle: i for i, needle in enumerate(needles)}
    for row in sorted(character_rows):
        if texts[row]:
            separate[needle_ids[texts[row]]].append(row)
    remaining = 200000
    longest = max(lengths)
    offsets = [0] * longest

    def scan(text, counts, row=None, quotation=False, spans=None):
        nonlocal remaining
        state = 0
        last_end = {}
        # Shared offset ring bounds memory by longest phrase, not book size.
        for position, word_match in enumerate(re.finditer(r"\S+", text)):
            word = word_match.group()
            offsets[position % longest] = word_match.start()
            while state and word not in transitions[state]:
                state = failure[state]
            state = transitions[state].get(word, 0)
            hit = state
            while hit:
                ident = terminal[hit]
                if ident is not None:
                    remaining -= 1
                    if remaining < 0:
                        return False
                    start = position - lengths[ident] + 1
                    if start >= last_end.get(ident, 0):
                        last_end[ident] = position + 1
                        # Only strictly larger entries can carry a nested copy.
                        if row is None or len(texts[row]) > len(needles[ident]):
                            counts[ident] += 1
                            if row is None:
                                span_rows = source_spans if spans is None else spans
                                if len(span_rows[ident]) < 8:
                                    span_rows[ident].append([offsets[start % longest], word_match.end()])
                            elif not quotation:
                                carriers[ident].add(row)
                        elif not quotation:
                            counts[ident] += 1
                hit = suffix[hit]
        return True

    complete = scan(source_keys[0], source_counts)
    for variant in source_keys[1:]:
        if not complete:
            break
        variant_counts = [0] * len(needles)
        variant_spans = [[] for _ in needles]
        complete = scan(variant, variant_counts, spans=variant_spans)
        for ident, count in enumerate(variant_counts):
            if count > source_counts[ident]:
                source_counts[ident] = count
                # Spans stay indexed to the PRIMARY key: a variant key is a
                # different string, so its offsets would point into the wrong
                # text when reported as source_word_normalized_spans. The
                # throwaway list above keeps the variant scan from writing them.
    for row, text in enumerate(texts):
        if not complete:
            break
        complete = scan(text, output_counts, row)
        for part in quoted[row]:
            if not complete:
                break
            complete = scan(part, quote_counts, row, True)
    if not complete:
        return [_finding("manual_review", "contained_duplicate_budget_exhausted",
                         "Quotation provenance scan exceeded its match budget; review without deleting text.",
                         [], match_budget=200000)]
    expansions = (
        (r"\bchapter\s+i\b", "one"), (r"\bdr\.", "doctor"),
        (r"\bmr\.", "mister"), (r"&", "and"), (r"\b3rd\b", "third"),
    )
    expansion_sites = [(word, len(re.findall(pattern, source_text, re.I)))
                       for pattern, word in expansions]
    # Both of these are needle-independent, so scan the whole source once.
    source_has_bracket = bool(re.search(r"[\[<]", source_text))
    unknown_rendering = bool(re.search(r"\d+", re.sub(r"\b3rd\b", "", source_text, flags=re.I))
                             or re.search(r"\bchapter\s+(?!i\b)[ivxlcdm]+\b", source_text, re.I)
                             or source_has_bracket)

    def get_digit_words_unemitted():
        """True when a source number may have been spoken instead of written."""
        nonlocal digit_words_unemitted
        if digit_words_unemitted is not None:
            return digit_words_unemitted
        ensure_unspent()
        assert output_words is not None and output_word_counts is not None
        # Find digits first, then widen to the whole source word: scanning
        # every word for a digit costs more than the rest of this call on a
        # large book, and a word without a digit can never be one of these.
        spans = set()
        for match in re.finditer(r"\d", source):
            start, end = match.start(), match.end()
            while start and not source[start - 1].isspace():
                start -= 1
            while end < len(source) and not source[end].isspace():
                end += 1
            spans.add((start, end))
        digit_words = Counter(source[start:end] for start, end in spans)
        digit_words.pop("3rd", None)
        unknown = any(output_word_counts[word] < count
                      for word, count in digit_words.items())
        if not unknown:
            source_words = " ".join(source.split())
            output_text = " ".join(output_words)
            for numeral in set(re.findall(
                    r"\bchapter\s+((?!i\b)[ivxlcdm]+)\b", source_text, re.I)):
                phrase = "chapter " + numeral.casefold()
                if get_source_phrase_occurrences(output_text, phrase) < get_source_phrase_occurrences(source_words, phrase):
                    unknown = True
                    break
        digit_words_unemitted = unknown
        return unknown

    def number_rendering_unknown(needle):
        """True when this needle could be the words a number was rendered as.

        A bracket has no spelling proof, so it keeps the whole-source rule. A
        digit or Roman chapter numeral can only have become words where its own
        source word was not emitted as written, and it can only explain an extra
        copy of THIS needle when the needle is itself a spelled number, or when
        the source carries this same line with the number written as digits
        (counted into capacity by ``number_spelling_source_copies``, so an extra
        copy beyond those still blocks). A duplicated line of ordinary words
        that the source never writes with a digit is not the rendering of a
        number elsewhere, so it keeps blocking. A known expansion ("3rd" ->
        "third") is not a digit word at all.
        """
        if source_has_bracket:
            return True
        return get_digit_words_unemitted() and is_spelled_number(needle.split())

    def number_spelling_source_copies(needle):
        """Source capacity this line gains from copies with a digit number.

        "Twenty minutes" and "20 minutes" are one line written two ways: when
        the book holds one copy of each, a script that spells both copies out
        ("Twenty minutes" twice) is faithful, and a third copy still exceeds the
        book. Only ONE token may differ; it must be digits on one side and a
        spelled number on the other, both must parse to the same value through
        the number tables that already exist in ``alexandria_alignment``, and
        the words must be one line - the same comparison tokens and gap rule the
        boundary counter uses, so punctuation and a paragraph break still
        separate lines. Copies may not overlap, like every other capacity count.

        The covered spelling is one English cardinal word: zero through
        nineteen and the tens. Spellings that need more than one token
        (hyphenated "twenty-one", "one hundred", "nineteen ninety") and
        ordinals, Roman numerals, decimals and non-English spellings do not
        parse as one token here and still block (documented under Limits).

        The digit must be a WHOLE source number. A tokenizer turns "3.5" into
        "3", "5", "1,000" into "1", "000", "1 000" into "1", "000", and "5-6"
        or "5:30" into two digit tokens; crediting the "5" of "3.5" would let
        it spell "Five minutes" and accept a genuine duplicate, so a digit
        joined to another digit by a numeral separator is not capacity. That
        covers `.`/`,` glued to a far digit, a thousands SPACE (space, NBSP,
        thin or figure space - joined only when the far group is exactly three
        digits, so "1999 5" is a year and a separate number), and a range or
        clock mark glued between digits. A sentence's "5." or a list's "5," is
        a whole number, not a fragment.

        A mark between digits joins ONLY when it touches both digits. Glued
        `5-6`, `5--6`, en dash, em dash, figure dash, minus, ASCII tilde, wave
        dash, fullwidth tilde, `5:30` and `5/6` are one numeral in two tokens,
        so neither piece is whole. A SPACED mark is sentence punctuation, not a
        separator: `1914 — 5`, `12 — 5`, `12: 5` and a spaced slash (`12 / 5`,
        a ratio or quoted verse) keep the far digit whole (#2304 gate 4 L1/L2,
        gate 5 L3 - one glued-only rule for every mark).

        A LINE BREAK IS NEVER A NUMERAL SEPARATOR - for any mark or break
        type. A digit that starts a line after a line ending in a number opens
        a new line, not the far half of a number, so a gap containing `\\n`,
        `\\r`, U+2028, U+2029, `\\x0b`, `\\x0c`, `\\x85`, `\\x1c`, `\\x1d` or
        `\\x1e` never joins. A false block stops the user's audiobook while a
        missed duplicate does not, so a range wrapped across a line break
        (`5-\\n6`) is credited as two whole numbers and a duplicate of it can
        pass (documented under Limits). A faithful book with "Chapter 12"
        above "5 minutes later" stays clean,
        and a blank line keeps a "- 12 -" page number apart for every break
        type (#2304 gate 3; gate 5 governing rule).

        A digit copy the script also emits as digits is already that digit
        needle's own capacity, so only copies beyond the digit line's emissions
        are surplus capacity for the spelled line. Without that, one source copy
        could serve a digit emission and a spelled emission at once and a
        genuine extra copy would be hidden. Per digit line that subtraction is
        clamped at zero: an over-emitted digit line must not erase the spelled
        finding (capacity 0 skips it) or produce a negative count.
        """
        nonlocal number_line_view
        words = needle.split()
        if len(words) < 2:
            return 0
        if not any(is_spelled_number([word]) for word in words):
            # An accepted window needs a needle word that is a spelled number,
            # so a needle without one has no digit spelling at all.
            return 0
        if number_line_view is None:
            # Tokens and gaps come from one comparison view; the spans let the
            # whole-numeral test look at the characters beside each digit.
            comparison_source = (
                source_comparison_text if source_comparison_text is not None
                else _comparison_text(source_text,
                                      word_boundaries=output_boundaries))
            spans = []
            tokens, fusable = get_comparison_tokens_and_gaps(
                source_text, word_boundaries=output_boundaries,
                comparison_text=comparison_source, token_spans=spans)
            whole_number = [True] * len(tokens)
            # The raw-gap rescue needs comparison offsets mapped back to source
            # offsets; build that map lazily, once, and only if a spaced mark is
            # actually found.
            raw_gap_offsets = None
            raw_gap_offsets_ready = False
            for index, token in enumerate(tokens):
                if not token.isdigit():
                    continue
                start, end = spans[index]
                before = comparison_source[start - 1] if start else ""
                after = (comparison_source[end]
                         if end < len(comparison_source) else "")
                before_before = comparison_source[start - 2] if start > 1 else ""
                after_after = (comparison_source[end + 1]
                               if end + 1 < len(comparison_source) else "")
                # A numeral can also split into two digit TOKENS when the
                # separator is not glued to both digits: "1 000" (also NBSP and
                # thin space), "5-6" and "5:30". Either token is a fragment of
                # one numeral, so neither is whole. A separator with a digit on
                # its far side ("3.5", "1,000") is the same case one character
                # in; a trailing "5." or "5," has no far digit and stays whole.
                joined = False
                for other in (index - 1, index + 1):
                    if not (0 <= other < len(tokens)):
                        continue
                    if not tokens[other].isdigit():
                        continue
                    if other < index:
                        gap_start, gap_end = spans[other][1], start
                        right = index
                    else:
                        gap_start, gap_end = end, spans[other][0]
                        right = other
                    gap = comparison_source[gap_start:gap_end]
                    # A line break is never a numeral separator, for any mark
                    # or break type. A digit that opens a line after a line
                    # ending in a number opens a NEW line, not the far half of
                    # one numeral, so a range wrapped across a break ("5-\n6")
                    # is two whole numbers - an accepted under-block, because a
                    # false block stops the audiobook and a missed duplicate
                    # does not (#2304 gate 5 governing rule).
                    if _number_gap_line_breaks(gap):
                        continue
                    stripped = gap.strip()
                    # A range/clock mark joins only when it touches both
                    # digits. A spaced mark is sentence punctuation: "1914 — 5"
                    # is a year and a separate number, "12: 5" a count and a
                    # new sentence, "12 / 5" a ratio or quoted verse (#2304
                    # gate 4 L1/L2, gate 5 L3).
                    if stripped in _NUMERAL_GAP_MARKS:
                        spaced = any(character in _HORIZONTAL_GAP_SPACES
                                     for character in gap)
                        if spaced:
                            # An invisible word boundary is a space in the
                            # comparison key but not on the page: "5\u200b-6"
                            # is a glued range. Decide on the raw gap; folding
                            # may have changed the source length anywhere, so
                            # map the comparison offsets back first.
                            if not raw_gap_offsets_ready:
                                raw_gap_offsets = (
                                    None if source_text == comparison_source
                                    else _comparison_offset_map(
                                        source_text, comparison_source,
                                        output_boundaries))
                                raw_gap_offsets_ready = True
                            raw_gap = _raw_number_gap(
                                source_text, comparison_source, gap_start,
                                gap_end, gap, output_boundaries,
                                raw_gap_offsets)
                            if raw_gap is None or any(
                                    character in _HORIZONTAL_GAP_SPACES
                                    for character in raw_gap):
                                continue
                        joined = True
                        break
                    # Whitespace joins only a thousands group, whose far half
                    # is exactly three digits ("1 000", "12 345 678"); "In
                    # 1999 5 minutes later" is a year and a separate number.
                    if not stripped and len(tokens[right]) == 3:
                        joined = True
                        break
                whole_number[index] = not (
                    before.isdigit() or after.isdigit()
                    or (before in ".," and before_before.isdigit())
                    or (after in ".," and after_after.isdigit())
                    or joined)
            number_line_view = (tokens, fusable, _build_number_spelling_digit_index(
                tokens, whole_number))
        tokens, fusable, digit_index = number_line_view
        digit_lines = _number_spelling_digit_lines(
            tokens, fusable, words, digit_index)
        # A digit copy the script also emits as digits is already capacity for
        # that digit spelling (the digit needle counts its own source copies).
        # Only the copies beyond those emissions can carry a spelled emission;
        # otherwise one source copy serves both a digit and a spelled emission,
        # and a genuine extra copy is hidden. Clamp each line at zero: more
        # emissions than copies is not negative capacity, and letting it reduce
        # the sum would drop the spelled finding or report an impossible count.
        return sum(max(0, copies - output_counts[needle_ids[line]])
                   if line in needle_ids else copies
                   for line, copies in digit_lines.items())

    def count_group_nonoverlapping(text, phrase_words):
        """Count copies of the listed phrases by one left-to-right greedy pass.

        Spellings of one line in the same carrier overlap ("ab a ba" beside "ab
        a" and "a ba"), so summing their separate counts would spend one source
        word twice. This walks the words in order and, at the first position
        where a phrase matches, takes the *first* phrase listed that fits, skips
        that whole span, and continues; otherwise it advances one word. The
        result is a valid non-overlapping count, not in general the maximum one:
        with words "a b c d" and phrases "(a b c)", "(c d)", "(a b)" it returns
        1, though "(a b)" plus "(c d)" would prove 2. Every call here passes
        spellings of one line, whose overlaps are of the same-line form, so the
        order-dependence cannot under-count a real repeat.
        """
        words = text.split()
        count = position = 0
        while position < len(words):
            for phrase in phrase_words:
                end = position + len(phrase)
                if words[position:end] == phrase:
                    count += 1
                    position = end
                    break
            else:
                position += 1
        return count

    findings = []

    def emit_finding(group, capacity, added_capacity, all_emitted,
                     proven_emitted, group_carriers, group_separate,
                     counted_whole_tokens, capacity_claimed):
        """Append the one finding for a needle or spelling group, if it exceeds capacity.

        Capacity is the number of distinct source copies the group can claim and
        `all_emitted` the emissions counted against it; no finding is appended
        when emissions fit, when there is no capacity, or when no carrier and no
        separate entry emitted the line. A proven excess with unknown rendering
        is manual review, and a proven excess with proven rendering is blocking.
        `capacity_claimed` is the token spans already spent on capacity.
        """
        if not capacity or all_emitted <= capacity + added_capacity:
            return
        if not group_carriers and not group_separate:
            return
        # Carrier findings keep the whole-source rendering rule exactly as it
        # was. A separate-entry finding gets the narrower digit proof, except
        # when the needle itself carries a digit: its spoken form may already
        # sit in the source as another copy ("three" beside "3"), so the digit
        # count cannot be trusted to prove an extra copy.
        rendering_unknown = (
            unknown_rendering
            if group_carriers or any(re.search(r"\d", needles[i]) for i in group)
            else any(number_rendering_unknown(needles[i]) for i in group)
        )
        ambiguous = rendering_unknown or proven_emitted <= capacity + added_capacity
        unknown_capacity = ambiguous
        support = 0
        # A source word the output never emitted can squeeze a repetition into
        # one token ("はいはい") that a faithful script splits into separate
        # entries. Only a separate-entry finding is explained this way; the split
        # must appear adjacent in the output, and an extra copy still blocks.
        if not ambiguous and not group_carriers:
            support = sum(
                unspent_token_support(
                    needles[i],
                    counted_whole_tokens=counted_whole_tokens,
                    capacity_claimed=capacity_claimed,
                )
                for i in group
            )
            ambiguous = all_emitted <= capacity + added_capacity + support
        primary = next((i for i in group if source_spans[i]), group[0])
        group_spans = (source_spans[primary] if len(group) == 1
                       else sorted(span for i in group for span in source_spans[i])[:8])
        findings.append(_finding(
            "manual_review" if ambiguous else "blocking", "contained_source_duplicate",
            "Contained phrase repetition needs review of its rendering/source provenance."
            if ambiguous else "A character line exceeds its distinct source support, either "
            "repeated as separate entries or also inside a larger entry. Regenerate losslessly; "
            "do not delete legitimate source repeats.",
            sorted(i + 1 for i in group_carriers.union(group_separate)),
            phrase=needles[primary],
            source_occurrences=capacity, possible_expansion_occurrences=added_capacity,
            output_quotation_occurrences=proven_emitted, all_text_occurrences=all_emitted,
            rendering_capacity_unknown=unknown_capacity,
            unemitted_source_split_support=support,
            source_word_normalized_spans=group_spans,
            source_spans_truncated=capacity > len(group_spans),
        ))

    def count_group_capacity(group, emitted_total, *, boundary_result=None):
        """Count distinct source copies shared by every spelling in `group`.

        ONE capacity rule for both single-needle and multi-needle groups
        (#2484, #2485, #2510): boundary-insensitive matches, raw and
        Cf-normalized word claims, the fused-run pass across non-sentence
        separators, and deferred cross-sentence claims share one `claimed` set
        of original source token positions so no copy is counted twice.
        """
        nonlocal match_boundary_copies
        if boundary_result is None:
            if match_boundary_copies is None:
                match_boundary_copies = _build_boundary_insensitive_matcher(
                    source_text, comparison_text=source_comparison_text)
            boundary_result = match_boundary_copies(needles[group[0]])
        capacity, counted_whole_tokens, boundary_claimed = boundary_result
        # Capacity is the UNION of the copies every spelling can claim, not the
        # boundary-insensitive count alone: a punctuated literal copy ("Now
        # here," beside "No-where,") sits outside that match while a needle's
        # own words still occur, and gating this on the primary-key sum would
        # drop it whenever the two sets are disjoint and the same size (#2353).
        # Each claim spends original token positions so no other copy can use
        # them. Raw and normalized matches across a sentence break wait
        # until the fused pass has claimed the complete copies.
        ensure_source_tokens()
        ensure_hard_source_boundaries()
        claimed = set(boundary_claimed)
        deferred = set()
        rejected_runs = set()
        line_sentence_offsets = None
        common_word_boundaries = None

        def get_line_sentence_offsets():
            """Offsets of sentence marks inside an emitted line in this group."""
            nonlocal line_sentence_offsets
            if line_sentence_offsets is None:
                line_sentence_offsets = set()
                by_text = {}
                for ident in group:
                    for row in separate[ident]:
                        text = str(entries[row].get("text") or "")
                        offsets = by_text.get(text)
                        if offsets is None:
                            offsets = _emitted_sentence_offsets(text, output_boundaries)
                            by_text[text] = offsets
                        line_sentence_offsets.update(offsets)
            return line_sentence_offsets

        def get_common_emitted_word_boundaries():
            """Key offsets where every emitted spelling keeps a word boundary."""
            nonlocal common_word_boundaries
            if common_word_boundaries is None:
                for ident in group:
                    words = _cf_as_space(needles[ident]).split()
                    offsets = set()
                    position = 0
                    for word in words[:-1]:
                        position += len(word)
                        offsets.add(position)
                    if common_word_boundaries is None:
                        common_word_boundaries = offsets
                    else:
                        common_word_boundaries &= offsets
                if common_word_boundaries is None:
                    common_word_boundaries = set()
            return common_word_boundaries

        def is_adjacent_body_cut(index):
            """Whether normalized word `index` opens a body right after another body."""
            assert normalized_source_origins is not None
            return normalized_source_origins[index] in get_source_adjacent_body_starts()

        raw_phrases = [needles[ident].split() for ident in group]
        normalized_phrases = [
            (_cf_as_space(needles[ident]).split(), needles[ident].split())
            for ident in group]
        # Claim every spelling's raw words first, then add the copies the
        # shared invisible-format-character view credits. Both passes share
        # `claimed`, so normalizing can only widen coverage: a ZWNJ spelling
        # claims the hyphen- or space-separated copy of its line. The normalized
        # pass runs for every spelling even when its own words contain no Cf
        # character, because the SOURCE copy may: both sides of the claim run
        # through `_cf_as_space`, and every normalized source word maps back to
        # the token it came from (#2462 gate B1). Neither pass may cross a
        # paragraph break, and neither may split a recognized source quotation
        # body: a phrase that straddles two quotations cannot reserve the tokens
        # both real copies need, while a claim that contains complete bodies is
        # still a copy of its line (#2462 gate 5 B1, r9 F1, review 10 F1).
        #
        # Run the claim for EVERY spelling, not only the ones whose raw words
        # occur in the source. A ZWNJ spelling ("Go\u200chome") has a zero
        # primary-key count while its normalized words still reach the space-
        # and hyphen-separated copies, and skipping it would make the verdict
        # depend on which spelling variant was emitted (#2462).
        for phrase in raw_phrases:
            count, credited = claim_source_copies(
                phrase, source_tokens, source_positions, claimed, deferred)
            capacity += count
            claimed.update(credited)
        ensure_normalized_source_tokens()
        for normalized, raw in normalized_phrases:
            # When neither side gained a word boundary, the normalized claim is
            # the raw claim again: skip it rather than scan the same positions.
            if not normalized_source_changed and normalized == raw:
                continue
            count, credited = claim_source_copies(
                normalized, normalized_source_tokens, normalized_source_positions,
                claimed, deferred, origins=normalized_source_origins)
            capacity += count
            claimed.update(credited)
        # THIRD PASS: a run of unclaimed source words that joins to the group
        # key. The two claims above can only reach a copy whose word sequence
        # equals some emitted spelling's words, and the boundary matcher only
        # fuses across whitespace or ZWNJ. A copy split by a hyphen, dash or
        # comma that EVERY emitted spelling fuses at that spot therefore sat in
        # the group by key while no pass counted it, so two faithful mixed
        # spellings were summed against a capacity of one (#2462 gate B1).
        # The one joinability rule is `_fused_run_gap_joins`: the run stays
        # inside one paragraph and stops at a sentence end. The sentence part is
        # relaxed at a key offset where an emitted spelling of the group itself
        # carries a sentence mark, because then the mark divides the emitted
        # line, not the copy ("Mr. Brown", "Stop. To-day"; gate 3 B1). The
        # paragraph part is never relaxed. So "Now. Here" never becomes the line
        # "Nowhere" unless the script emits that mark. One unclaimed run = one
        # copy, and the shared `claimed` set means no copy is counted twice.
        if emitted_total > capacity:
            group_key = _boundary_insensitive_key(needles[group[0]])
            key_length = len(group_key)
            ensure_normalized_source_joinable()
            if normalized_source_joinable:
                assert normalized_source_tokens is not None and normalized_source_origins is not None
                assert normalized_source_positions is not None and normalized_source_paragraphs is not None
                assert normalized_source_hard is not None and normalized_source_numeric_break is not None
                normalized_tokens = normalized_source_tokens
                normalized_origins = normalized_source_origins

                starts = set()
                for cut in range(1, key_length + 1):
                    positions = normalized_source_positions.get(group_key[:cut])
                    if positions:
                        starts.update(positions)
                interruptions = get_source_interruptions()
                for start in sorted(starts):
                    length = len(normalized_tokens[start])
                    stop = start + 1
                    crossed_unemitted_sentence = False
                    # A run that opens a quotation body may skip the
                    # narration that interrupts its line, so `"Go," she
                    # said, "home."` is one copy of "Go home." in every
                    # spelling (#2724). `body_stop` is the end of the body
                    # the run is in, or None once the run leaves it. Like a
                    # whole copy, the line may start at any word of that
                    # body, never inside one: `"Aye, go," she said, "home."`
                    # holds `Go home.` `first_begin` is where the body begins.
                    origin = first_begin = normalized_origins[start]
                    body_stop = None
                    if not start or normalized_origins[start - 1] != origin:
                        body = bisect_right(get_source_body_starts(), origin) - 1
                        if body >= 0 and origin < source_quotation_ranges[body][1]:
                            first_begin, body_stop = source_quotation_ranges[body]
                    interrupted = whole_only = False
                    jump = retry = None
                    while True:
                        while length < key_length and stop < len(normalized_tokens):
                            if (body_stop is not None
                                    and normalized_origins[stop] >= body_stop):
                                jump = (interruptions.get(body_stop)
                                        if normalized_origins[stop] == body_stop else None)
                                body_stop = None
                                # Narration words the line itself carries are
                                # read first, as before. The skip to the next
                                # body is kept as the fallback if that read
                                # fails, so `"Yes," I said, "I will."` is still a
                                # copy of `Yes I will.`
                                if (jump is not None and group_key.startswith(
                                        normalized_tokens[stop], length)):
                                    retry = (length, stop, crossed_unemitted_sentence,
                                             interrupted, whole_only, jump)
                                    jump = None
                            if jump is not None:
                                begin, body_stop, sentence, numeric, inner = jump
                                jump = None
                                target = (begin if not normalized_source_changed
                                          else bisect_left(normalized_origins, begin))
                                if numeric and length not in get_common_emitted_word_boundaries():
                                    # Two numbers are never fused across
                                    # the narration either (#2484).
                                    break
                                if sentence and length not in get_line_sentence_offsets():
                                    # A sentence end between the bodies is
                                    # read as one inside a run: crossed where
                                    # the line carries a mark here, deferred
                                    # where every spelling keeps a word
                                    # boundary, and never fused otherwise, so
                                    # `"ef." She waited. "ef!"` does not
                                    # become one line `Efef`.
                                    if length not in get_common_emitted_word_boundaries():
                                        break
                                    crossed_unemitted_sentence = True
                                piece = normalized_tokens[target]
                                if (length + len(piece) > key_length
                                        or not group_key.startswith(piece, length)):
                                    break
                                length += len(piece)
                                stop = target + 1
                                interrupted = True
                                whole_only = whole_only or inner
                                continue
                            if normalized_source_hard[stop]:
                                # A paragraph break is hard: no emitted mark
                                # relaxes it (#2462 gate 5 B1).
                                break
                            if (normalized_source_numeric_break[stop]
                                    and length not in get_common_emitted_word_boundaries()):
                                # Never fuse two digit tokens across numeral
                                # punctuation such as "5-6" or "5:30" (#2484).
                                break
                            if not normalized_source_joinable[stop]:
                                # A paragraph break is never crossed. A sentence
                                # end is crossed directly where an emitted line
                                # carries a mark at this offset, or deferred when
                                # every emitted spelling keeps a word boundary
                                # here without fusing across the dropped mark
                                # (#2462 gate 3 B1, #2484, #2485). A mark that
                                # ends one quotation body right before the next
                                # is crossed the same way for every spelling: the
                                # quote marks already split the words, so a
                                # U+200B or fused spelling reaches that fragment
                                # copy as a spaced one does (#2715).
                                if not normalized_source_paragraphs[stop]:
                                    break
                                if length not in get_line_sentence_offsets():
                                    if (length not in get_common_emitted_word_boundaries()
                                            and not is_adjacent_body_cut(stop)):
                                        break
                                    crossed_unemitted_sentence = True
                            piece = normalized_tokens[stop]
                            if (length + len(piece) > key_length
                                    or not group_key.startswith(piece, length)):
                                break
                            length += len(piece)
                            stop += 1
                        # An interrupted copy ends inside its last body, at
                        # any word of it but never inside one, as a whole
                        # copy may: `"Well," he said, "so long. I must go."`
                        # holds `Well so long.` (#2724). Across narration
                        # that holds a sentence of its own, the copy is
                        # whole bodies only: `"That's very important," the
                        # King said. They wrote, when the Rabbit cried:
                        # "Unimportant, sir"` does not hold `Important
                        # unimportant.`
                        copy = length == key_length and not (interrupted and (
                            body_stop is None
                            or (stop < len(normalized_tokens)
                                and normalized_origins[stop] == normalized_origins[stop - 1])
                            or (whole_only and (
                                first_begin != normalized_origins[start]
                                or normalized_origins[stop - 1] + 1 != body_stop))))
                        if copy or retry is None:
                            break
                        # The read through the narration found no copy: go
                        # back to where it started and skip it instead.
                        (length, stop, crossed_unemitted_sentence,
                         interrupted, whole_only, jump) = retry
                        retry = None
                    if not copy:
                        continue
                    span = range(normalized_origins[start],
                                 normalized_origins[stop - 1] + 1)
                    if any(index in claimed for index in span):
                        continue
                    # An interrupted copy that starts or ends inside a body is
                    # judged with its whole first and last bodies, and claims
                    # only the words it spells.
                    judged = (range(first_begin, body_stop) if interrupted and body_stop is not None
                              else span)
                    if _claim_crosses_source_boundary(
                            judged.start, judged.stop,
                            source_hard_boundaries, source_quotation_ranges,
                            () if crossed_unemitted_sentence else source_sentence_breaks,
                            first=get_quotation_scan_start(judged.start)):
                        # The run may contain complete quotation bodies, but
                        # not part of one, and not adjacent fragments unless
                        # every adjacent pair ends a sentence the emitted line
                        # itself keeps (#2462 r9 F1, gate 5 B1, #2510).
                        rejected_runs.add((span.start, span.stop))
                        continue
                    if crossed_unemitted_sentence:
                        deferred.add((span.start, span.stop))
                        continue
                    capacity += 1
                    claimed.update(span)
                    if capacity >= emitted_total:
                        # Every emission already has a copy, and more copies
                        # cannot add a finding. Stop before checking the rest
                        # of a source with thousands of them (#2715).
                        break
        # A sentence break can make the end of one source copy
        # and the start of the next spell the same line. Credit the deferred
        # match only if neither complete copy used its tokens. Among
        # overlapping deferred matches, the earliest ending one leaves the
        # most room for the next.
        if emitted_total > capacity:
            for start, stop in sorted(deferred, key=lambda span: (span[1], span[0])):
                span = range(start, stop)
                if any(index in claimed for index in span):
                    continue
                capacity += 1
                claimed.update(span)
        # A run the quotation rules reject (adjacent fragments, or part of a
        # body spilling into narration) is never a second copy beside a real
        # one (#2462 gate 5 B1, r9 F1). When the group has no other copy,
        # though, a run of whole adjacent bodies is the only place the source
        # carries the line (`"Go home!" "Wait" "here."`), and the per-view key
        # of a spaced spelling already counts it as one. Capacity 0 skips the
        # finding, so without it any number of fused or mixed spellings passed
        # (#2701). A run that splits a body is not such a copy: crediting a
        # spill such as `"r-un" go home` beside one let it hide a duplicated
        # line (#2715).
        #
        # Treating every body start as a sentence end leaves the boundary rule
        # only the paragraph break and the split body to reject. Body ends
        # would do the same: the rule reads the breaks only for a run made of
        # nothing but bodies, where each body starts at the previous one's end.
        if not capacity and rejected_runs:
            spill = None
            for start, stop in sorted(rejected_runs, key=lambda span: (span[1], span[0])):
                span = range(start, stop)
                if any(index in claimed for index in span):
                    continue
                # The hard boundaries are defensive: the fused pass already
                # stops at a paragraph break, so no rejected run crosses one.
                if _claim_crosses_source_boundary(
                        start, stop, source_hard_boundaries,
                        source_quotation_ranges, get_source_body_starts(),
                        first=get_quotation_scan_start(start)):
                    if spill is None:
                        spill = span
                    continue
                capacity += 1
                claimed.update(span)
                if capacity >= emitted_total:
                    # As in the fused pass, more copies cannot add a finding.
                    break
            if not capacity and spill is not None:
                # When every run splits a body, the per-view key of a spaced
                # spelling still counts the spill as a copy (`Ef gh.` against
                # `"Ab cd ef" gh`), so give the fused and mixed spellings that
                # same one copy. Only one: spills never add up, and never
                # count beside a run of whole bodies (#2715).
                capacity = 1
                claimed.update(spill)
        return capacity, counted_whole_tokens, claimed

    def emit_single(ident):
        """Emit the single-needle finding, raising capacity where the source supports it.

        Mutates `match_boundary_copies` (cached across needles) and appends a
        finding through `emit_finding`. The spelling-independent count is read
        only when the needle already exceeds its per-view capacity, because it
        can only raise capacity to the true number of copies.
        """
        nonlocal match_boundary_copies
        needle = needles[ident]
        capacity = source_counts[ident]
        added_capacity = sum(count for word, count in expansion_sites if word in needle.split())
        all_emitted = output_counts[ident]
        counted_whole_tokens = None
        capacity_claimed = None
        # Only an excess count needs the extra scan: the spelling-independent
        # count can raise capacity to the true number of source copies, never
        # above it, so a needle already within its per-view capacity cannot
        # become a finding because of it.
        if all_emitted > capacity + added_capacity and all_emitted > 1:
            # ONE RULE: capacity is the number of non-overlapping source copies
            # that spell this line when a space, a U+200B and a ZWNJ are all
            # optional separators, so every output spelling of one line gets
            # one capacity.
            if match_boundary_copies is None:
                match_boundary_copies = _build_boundary_insensitive_matcher(
                    source_text, comparison_text=source_comparison_text)
            boundary_result = match_boundary_copies(needle)
            boundary_count, whole_tokens, claimed_indices = boundary_result
            if boundary_count > capacity:
                capacity = boundary_count
                counted_whole_tokens = whole_tokens
                capacity_claimed = claimed_indices
            if all_emitted > capacity + added_capacity:
                # Reuse the same group-capacity rule for hyphenation and
                # separator variants (#2484). Run it even when no copy is
                # proven yet, as the multi-spelling loop does: a source that
                # writes every copy hyphenated ("To-day") has no per-view
                # copy of "Today" at all (#2701).
                group_capacity, group_whole, group_claimed = count_group_capacity(
                    [ident], all_emitted, boundary_result=boundary_result)
                if group_capacity > capacity:
                    capacity = group_capacity
                    counted_whole_tokens = group_whole
                    capacity_claimed = group_claimed
        if (all_emitted > capacity + added_capacity
                and not carriers[ident] and not re.search(r"\d", needle)
                and get_digit_words_unemitted()):
            # A line the source also writes with a digit for one of the needle's
            # number words is another copy of the same line, so it is capacity,
            # not an excuse for an unlimited number of emissions. A third copy
            # of "Twenty minutes" still blocks.
            capacity += number_spelling_source_copies(needle)
        # A needle the source does not carry at all has capacity 0 and is
        # skipped inside emit_finding. A wrapped source copy between ordinary
        # characters cannot land there: the spelling-independent count above
        # fuses a soft wrap and raises capacity for it. A wrap immediately
        # before a combining mark is a known limit pinned by its own test.
        emit_finding(
            [ident], capacity, added_capacity, all_emitted,
            quote_counts[ident] + len(separate[ident]),
            carriers[ident], separate[ident],
            counted_whole_tokens, capacity_claimed,
        )

    # Group character needles that share a spelling-independent key so emissions
    # across spelling variants of one line are summed against their shared
    # per-line capacity (#2353). Lines emitted in a single spelling keep the
    # single-needle fast path and pay nothing for the boundary matcher unless
    # they exceed their per-view capacity.
    spelling_groups = {}
    for ident, needle in enumerate(needles):
        if needle:
            spelling_groups.setdefault(
                _boundary_insensitive_key(needle), []).append(ident)

    for group in spelling_groups.values():
        if len(group) == 1:
            emit_single(group[0])
            continue
        emitted_total = sum(output_counts[i] for i in group)
        capacity, counted_whole_tokens, capacity_claimed = count_group_capacity(
            group, emitted_total)
        if not capacity:
            # Neither a spelling-independent copy nor a contiguous primary-key
            # copy exists (a paragraph break separates the words, or the line
            # is absent), so these needles do not share any capacity and each
            # keeps its own single-needle check.
            for ident in group:
                emit_single(ident)
            continue
        group_words = {word for i in group for word in needles[i].split()}
        added_capacity = sum(
            count for word, count in expansion_sites if word in group_words)
        group_carriers = set().union(*(carriers[i] for i in group))
        group_separate = [row for i in group for row in separate[i]]
        all_emitted = sum(output_counts[i] for i in group)
        proven_emitted = sum(quote_counts[i] for i in group) + len(group_separate)
        overlap_rows = Counter(row for i in group for row in carriers[i])
        shared_carrier_rows = [row for row, hits in overlap_rows.items() if hits > 1]
        if shared_carrier_rows:
            for row in shared_carrier_rows:
                row_phrases = [needles[i].split() for i in group if row in carriers[i]]
                all_emitted -= sum(
                    count_group_nonoverlapping(texts[row], [phrase])
                    for phrase in row_phrases)
                all_emitted += count_group_nonoverlapping(texts[row], row_phrases)
                for part in quoted[row]:
                    proven_emitted -= sum(
                        count_group_nonoverlapping(part, [phrase])
                        for phrase in row_phrases)
                    proven_emitted += count_group_nonoverlapping(part, row_phrases)
        if (all_emitted > capacity + added_capacity
                and not group_carriers
                and not any(re.search(r"\d", needles[i]) for i in group)
                and get_digit_words_unemitted()):
            capacity += sum(number_spelling_source_copies(needles[i]) for i in group)
        emit_finding(
            group, capacity, added_capacity, all_emitted, proven_emitted,
            group_carriers, group_separate,
            counted_whole_tokens, capacity_claimed,
        )
    return findings
