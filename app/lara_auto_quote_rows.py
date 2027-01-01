"""Match the rows of a reply to the quotations of its source text.

Part of the roxy_single_quote_spans split (#4403).
"""

import bisect
import re
import unicodedata
from lazy_regex import lazy_compile
from recall_core import tokens
from bracket_roles import is_bracket_system_row, is_model_system_row, is_segment_type_allowed
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    _is_closer_shaped as _is_straight_closer_shaped,
    is_glued_cjk_closer as _is_glued_cjk_closer,
    is_number_char as _is_number_char,
    is_quote_reporting_tag as _is_quote_reporting_tag,
    is_speech_opener_shaped as _is_straight_opener_shaped,
)

from roxy_quote_vocabulary import (
    _AUTO_WORDS,
    _PAIRED_QUOTE_CHARS,
    _PAUSE_HALF,
    _QUOTE_CHARS,
    _SELF_PAIRED,
    _SIGN_BEHIND_CLOSER,
    _SILENT_RANGE_SIGNS,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _SYSTEM_WORDS,
)
from roxy_quote_marks import _contains_paired_quote
from roxy_quote_source_evidence import _is_mixed_sibling_reporting_tag
from lara_single_quote_marks import (
    DashSpeech,
    OpenSpeech,
    ReplyRange,
    _ATTRIBUTION_WINDOW,
    _PAUSE_BODY,
    _is_apostrophe_before_word,
    _is_paragraph_continuation_opener,
    _is_reopen_after_attribution,
    _is_reporting_tag_after,
    get_copy_apostrophes,
    get_range_reach,
    is_apostrophe_shaped,
)
from lara_paired_quotes import _paired_quote_intervals
from lara_quoted_labels import _fold_segment_text
from lara_auto_quote_spans import (
    _INCH_OR_CLOSER_MARK,
    _INCH_OR_CLOSER_OPENERS,
    _get_auto_quote_spans,
    _get_open_speech_roles,
    _get_settled_nested_openers,
)


def _has_inch_or_reopen_mark(text):
    """Can a mark after a number close a speech or continue it? (#2769)

    In `“It was 8” long.\n\n“Then it broke,” Tom said.` the `8”` closes the
    speech opened in its paragraph, or it is an inch mark in a speech the
    next paragraph continues. `is_inch_mark` reads it as a closer, because a
    continued speech looks the same (#2314). The marks have two readings when
    the mark follows a number, an opener of its kind comes before it in the
    paragraph (an odd number of them for a straight mark), no quote mark
    follows it in the paragraph, and the next paragraph opens with that
    opener.
    """
    blanks = None
    for match in _INCH_OR_CLOSER_MARK.finditer(text):
        position, mark = match.start(), match.group()
        opener = _INCH_OR_CLOSER_OPENERS[mark]
        if not position or not _is_number_char(text[position - 1]):
            continue
        if blanks is None:
            blanks = [(match.start(), match.end()) for match in _BLANK_LINE.finditer(text)]
        at = bisect.bisect_right(blanks, (position, len(text)))
        start = blanks[at - 1][1] if at else 0
        if at == len(blanks):
            continue
        end, following = blanks[at]
        before = text[start:position].count(opener)
        if not before or (opener == mark and before % 2 == 0):
            continue
        # Only the first curly opener can isolate a number here (#2931).
        # A later one may nest inside speech. Straight marks have no
        # direction, so parity alone cannot settle that reading.
        left = text.rfind(opener, start, position)
        if (before == 1 and opener != mark
                and all(_is_number_char(char) for char in text[left + 1:position])
                and (position + 1 == end or text[position + 1] in ",.;:!?")):
            continue
        if any(char in _QUOTE_CHARS for char in text[position + 1:end]):
            continue
        while following < len(text) and text[following].isspace():
            following += 1
        if text.startswith(opener, following):
            return True
    return False


_LOW_HIGH_MARK = lazy_compile("[„“”]")


def _has_ambiguous_low_high_pair(text, paired, german_closes):
    """Does the low-high pairing close on a measurement or swallow a tag?"""
    for start, end in paired:
        if text[start] == "„":
            if end == start + 1:
                return True  # An empty German speech can be a lost title closer.
            if _is_number_char(text[end - 1]):
                tail = text[end + 1:end + 1 + _ATTRIBUTION_WINDOW]
                if not (_is_mixed_sibling_reporting_tag(tail)
                        or end in german_closes and _is_quote_reporting_tag(tail)):
                    return True
        # A missing closer can turn the next speech into a nested title
        # or continuation. Check its tag even after a nested closer (#2473).
        low = text[start] == "„"
        for match in _LOW_HIGH_MARK.finditer(text, start + 1, end):
            pos = match.start()
            low |= text[pos] == "„"
            if text[pos] == "”":
                if low and _is_number_char(text[pos - 1]):
                    return True
            elif _is_reopen_after_attribution(text, pos, nested=True):
                return True
    return False


def _is_false_strict_continuation_pairing(text, strict, paired, continuations):
    """True when `strict` only balanced by closing at a self-paired paragraph-continuation opener (#3260)."""
    if not strict or not continuations:
        return False
    paired_set = set(paired)
    conts = {pos for pos in continuations if text[pos] in _SELF_PAIRED and _is_straight_opener_shaped(text, pos)}
    if not conts:
        return False
    return (
        any(b in conts for _, b in strict)
        and all(
            (a, b) in paired_set
            or b in conts
            or (a in conts and any(pa < a and b == pb for pa, pb in paired))
            for a, b in strict
        )
    )


_COPY_MARK = lazy_compile(r"[“”]|\n[^\S\n]*\n\s*(?:[_*]*(“))?")


def _get_copy_speeches(text, continuations, joined_breaks=()):
    """-> the speeches of a copy in the American style, or None if one has no end. There `“` and `”` are outer marks only.

    One that is open where the text ends has its end there. `continuations` gets the marks that open a later paragraph of
    a speech. `joined_breaks` holds blank-line offsets inside proven multi-paragraph joined speeches (#4776).
    """
    speeches, start = [], None
    for match in _COPY_MARK.finditer(text):
        if match.group() == "”" and start is not None:
            speeches.append((start, match.start()))
            start = None
        elif match.group() == "“" and start is None:
            start = match.start()
        elif match[1] and start is None:
            start = match.start(1)
        elif match[1]:
            continuations.append(match.start(1))
        elif (start is not None and match.group() not in "“”"
              and (match.start() in joined_breaks
                   or (match.start() > 0 and text[match.start() - 1] == "\r"
                       and match.start() - 1 in joined_breaks))):
            continue
        elif match.group() in "“”" or start is not None and match.end() < len(text):
            return None
    # Behind an opener at the end of the text no word is left that somebody could say.
    return speeches if start is None or not text[start + 1:].strip() else [*speeches, (start, len(text))]


def _get_auto_quote_reading(text, single_spans, auto_quote_roles, before, after, *, abstention_sink=None,
                            label_hints=(), straight_roles=True, content_marks=(), soft_marks=True, speeches=(),
                            open_ranges=(), adopted=(), is_copy=False, before_asked_her=False,
                            before_paragraph_join=False, joined_breaks=()):
    """-> the analysis keys that carry Auto quote roles for `text` (#2735).

    The strict pairing is the one every build before #2735 used. The
    continuation reading also accepts a speech that runs over several
    paragraphs. It is used only where the strict pairing fails, and then
    `auto_quote_strict_unbalanced` says so, because a checkpoint saved before
    #2735 compared that chunk as plain text. Where both pairings balance and
    differ, the marks have two readings, and a missing closer looks exactly
    like a continued speech. Where neither balances, Auto cannot read the
    chunk. Either way the chunk is `auto_quote_unverified`, so Step 1 asks the
    model, and it keeps the strict pairing's spans for the Pass 1 gate.

    `auto_quote_defaults` lists the spans whose role no rule decided (#2759).
    Every other span's role, or its None, came from a rule.
    `auto_quote_marks_agree` says that only a hint of #2928 sends the chunk to the model. The marks settled such a
    chunk before, so their split still stands when the model fails.

    `speeches` and `open_ranges` come from `_get_single_speeches` and are spans too (#3784). `adopted` are the
    single-quoted speeches that hold a paired quotation. Neither is a term, so no guess makes them narration.
    """
    soft_hints = [] if soft_marks and auto_quote_roles is True and straight_roles else None
    single_options = {}
    if speeches or open_ranges or adopted:
        # A quotation inside a sure speech is content.
        content_marks = {*content_marks, *(at for start, end, _ in speeches for at in range(start, end)
                                           if text[at] in _PAIRED_QUOTE_CHARS)}
        known = {at for start, _, reopened in speeches for at in (start, *reopened)} | {start for start, *_ in open_ranges}
        single_spans = [*(span for span in single_spans if span[0] not in known),
                        *((start, start + 1, end, end) for start, end, _ in speeches)]
        # Behind narration, the only quotation, cut by the chunk edge, can be a passage that the narrator quotes, as a closed one can.
        cut = {start for start, end, reopened in speeches if len(single_spans) == 1 and end >= len(text) and not reopened
               and not _is_paragraph_continuation_opener(text, start)}
        single_options = dict(
            open_ranges=_get_open_speech_roles(
                text, open_ranges, single_spans, after, before_paragraph_join=before_paragraph_join),
            spoken_openers=known.difference(cut).union(_get_settled_nested_openers(text, adopted)),
        )
    reopened_marks = [at for *_, reopened in speeches for at in reopened]
    continuations = []
    if is_copy:
        strict = paired = _get_copy_speeches(text, continuations, joined_breaks=joined_breaks)
    else:
        strict = _paired_quote_intervals(text, 0, len(text), content_marks=content_marks)
        paired = _paired_quote_intervals(text, 0, len(text), continuations, content_marks=content_marks)
    defaults = []
    strict_unbalanced = strict is None or (
        paired is not None and _is_false_strict_continuation_pairing(text, strict, paired, continuations)
    )
    if (paired is not None and (is_copy or strict_unbalanced or (paired == strict and not continuations))
            and not _has_inch_or_reopen_mark(text)):
        continuations.extend(reopened_marks)
        if auto_quote_roles is True and soft_marks and single_spans and len(paired) > 1:
            # A turned apostrophe in one American speech cannot open a quotation
            # that ends on a possessive in another (#4446). Keep other crossings.
            doubles = [(a, b) for a, b in paired if text[a] in '“"']
            reach = get_range_reach(doubles)
            apostrophes = {a + 1 + at for a, b in doubles for at in get_copy_apostrophes(text[a + 1:b])}

            def is_later_apostrophe(at):
                stop = reach(at)
                # Keep the clause test in "boys’ is a title". Before punctuation
                # or a capital ("an’ I"), only a reporting tag rules the mark out.
                if text[at + 1:min(at + 1 + _ATTRIBUTION_WINDOW, stop)].lstrip()[:1].islower():
                    return _is_apostrophe_before_word(text, at, stop)
                return is_apostrophe_shaped(text, at) and not _is_reporting_tag_after(text, at, stop)

            single_spans = [span for span in single_spans if not (
                span[0] in apostrophes and reach(span[0]) < span[3] < reach(span[3])
                and is_later_apostrophe(span[3]))]
        spans = _get_auto_quote_spans(text, paired, single_spans, auto_quote_roles, before, after,
                                      abstention_sink=abstention_sink, default_sink=defaults,
                                      label_hints=label_hints, continuations=continuations,
                                      soft_hint_sink=soft_hints, keeps_defaults=is_copy, is_copy=is_copy,
                                      earlier_reading=not soft_marks, before_asked_her=before_asked_her,
                                      before_paragraph_join=before_paragraph_join,
                                      **single_options)
        if spans is None:
            return {"auto_quote_unverified": True}
        if not spans or soft_hints:
            literal = _get_literal_quote_reading(
                text, paired, auto_quote_roles is True and straight_roles and not continuations and not single_spans,
                reads_glued_cjk=soft_marks)
            if not spans or literal.get("auto_quote_unverified"):
                return literal
        reading = {"auto_quote_spans": spans}
        if soft_hints:
            reading["auto_quote_marks_agree"] = True
        if defaults:
            reading["auto_quote_defaults"] = tuple(defaults)
        if strict_unbalanced:
            reading["auto_quote_strict_unbalanced"] = True
        if continuations:
            reading["auto_quote_continuations"] = tuple(continuations)
        return reading
    spans = None if strict is None else _get_auto_quote_spans(
        text, strict, single_spans, auto_quote_roles, before, after, abstention_sink=abstention_sink,
        default_sink=defaults, label_hints=label_hints, continuations=reopened_marks,
        earlier_reading=not soft_marks, before_asked_her=before_asked_her,
        before_paragraph_join=before_paragraph_join, **single_options)
    return {"auto_quote_unverified": True, **({"auto_quote_spans": spans} if spans else {}),
            **({"auto_quote_continuations": tuple(reopened_marks)} if spans and reopened_marks else {}),
            **({"auto_quote_defaults": tuple(defaults)} if spans and defaults else {})}


def _get_literal_quote_reading(text, paired, checks_straight, *, reads_glued_cjk):
    """-> the analysis keys of a chunk where every quote keeps the ordinary role of its mark.

    `reads_glued_cjk` is off for the earlier reading, so a saved cut and a saved row keep theirs (#3052).
    """
    # Check an unambiguous literal split in Auto even when every
    # role was the ordinary paired-quote default (#2745).
    if not checks_straight:
        return {}
    straight = [(a, b) for a, b in paired if text[a] == '"']
    if any(not (_is_straight_opener_shaped(text, a) and (
               _is_straight_closer_shaped(text, b) or (reads_glued_cjk and _is_glued_cjk_closer(text, b))))
           for a, b in straight):
        return {"auto_quote_unverified": True}
    if not straight or any(_contains_paired_quote(text, a + 1, b) for a, b in straight):
        return {}
    # Only the literal split checks these defaults. The model,
    # forecast and recovery keep the ordinary mechanical gate.
    return {"auto_quote_straight_defaults": [(a, b, "SPOKEN") for a, b in paired]}


def _is_unreadable_auto_row(row, model_system=False):
    """True for a row the Auto gate cannot read, so its row walk stops there:
    not a dict, no text, a source label, or a type outside this run's choices."""
    return (not isinstance(row, dict) or not isinstance(row.get("text"), str)
            or not row["text"].strip() or bool(row.get("source_label"))
            or not is_segment_type_allowed(row.get("type"), model_system=model_system))


def _get_auto_quote_rows_end(source, entries, spans, first, continuations=()):
    """Consume complete rows covering the source in order and return their end index.

    `continuations` are the offsets of the marks that reopen a continued speech
    (`auto_quote_continuations`). A row may drop them with the outer marks.
    """
    return _walk_auto_quote_rows(source, entries, spans, first, continuations)[0]
# Dashes and dots that begin what is told behind a quotation. A dash right before a number can be a minus.
_SILENT_TAIL = lazy_compile(r"((?:(?<!\S)[.…⋯‥]+|(?<![—–―‒-])[—–―‒-]+)\s*)$")
_SILENT_LEAD = lazy_compile(r"\s*(?=[—–―‒…⋯‥-]|\.\s?\.)(?![\s.…⋯‥—–―‒-]*\d)([\s.…⋯‥—–―‒-]+)")


def _is_outer_system_quote(source, start, end, row_words, *, at_row_start, continuations=()):
    """Drop the pair around a whole message, even before the narrator's punctuation."""
    if at_row_start and end is not None and row_words and any(
            row_words == tokens(source[start + 1:stop]) for stop in continuations if start < stop < end):
        return True
    return at_row_start and end is not None and row_words == tokens(source[start + 1:end])


def _is_system_space_optional(previous, word):
    # Allow "HP +", spaced dashes and "Loading ...". A space after
    # the ellipsis or beside a quoted term still separates the words.
    return (word in ("…", "...") or any(unicodedata.category(c) in ("Pd", "Sm", "Sc", "Sk", "So")
                                      for c in (previous[-1:], word[:1]) if c))


def _is_format_piece(text):
    """Is this word piece only format characters, such as ZWSP, a bidi control or a variation selector?"""
    return not tokens(text) and all(unicodedata.category(c) == "Cf" or "\ufe00" <= c <= "\ufe0f" for c in text)


def _get_system_pieces(text):
    text = _fold_segment_text(text)
    pieces = []
    previous = ""
    for match in _SYSTEM_WORDS.finditer(text):
        word = match.group()
        space = bool(previous and text[match.start() - 1].isspace() and not _is_system_space_optional(previous, word))
        pieces.append((word, space))
        previous = word
    return pieces


def _walk_auto_quote_rows(source, entries, spans, first, continuations=(), *, model_system=False, hidden=(),
                          freed_speech=(), joined_breaks=()):
    """-> (end, stop): `_get_auto_quote_rows_end`'s end index, and where the walk stopped (#2792).

    `stop` is None when the rows cover the source. Otherwise it is
    (row index, offset): the row the walk could not match, and the offset of
    the source word it was matching. The offset is None when that row runs
    past the end of the source.

    `hidden` holds the offsets of marks the SYSTEM mask hid
    (`_get_system_hidden_marks`). They quote nothing, so a quote that only
    they precede still starts its SYSTEM row (#3130 round 15).
    """
    from roxy_quote_regions import (
        _crosses_joined_speech,
        _get_joined_speech_breaks,
        get_joined_single_quote_paragraphs,
    )

    words = _SYSTEM_WORDS if model_system else _AUTO_WORDS
    breaks = _get_joined_speech_breaks(source) if model_system else ()
    joined_ranges = (
        [(opener, parts[-1][1] + 1) for opener, parts in get_joined_single_quote_paragraphs(source).items()]
        + ([(s, e + 1) for s, e, _ in spans if any(s < at < e for at in joined_breaks)] if joined_breaks else [])
        if model_system else ()
    )

    def current_is_system():
        return is_model_system_row(entries[current[2]], model_system)

    def output_words():
        for i in range(first, len(entries)):
            row = entries[i]
            if _is_unreadable_auto_row(row, model_system):
                yield "", None, i, False
                return
            text = row["text"]
            for match in words.finditer(text):
                space = match.start() > 0 and text[match.start() - 1].isspace()
                yield match.group(), row["type"], i, space

    output = output_words()
    current = next(output, None)
    previous_row = visible_row = None
    previous_end = 0
    failed_at = None

    def is_pause(start, end):
        """Is this quotation only a pause, or the half of one that a chunk edge cuts?"""
        if 0 <= start and end < len(source):
            return _PAUSE_BODY.fullmatch(source, start + 1, end) is not None
        return re.fullmatch(_PAUSE_HALF, source[start + 1:end]) is not None

    def get_shared_pauses():
        """-> the starts of the pauses that can share the row of the pause right before them (#3344).

        Double quotes let a cut pause and its closed neighbours share one row, so single ones do too.
        """
        runs = [[]]
        for start, end, _ in spans:
            if is_pause(start, end):
                if runs[-1] and source[runs[-1][-1][1] + 1:start].strip():
                    runs.append([])
                runs[-1].append((start, end))
        return {start for run in runs if run and (run[0][0] < 0 or run[-1][1] == len(source)) for start, _ in run[1:]}

    shared_pauses = get_shared_pauses()

    def consume(start, end, role, skip=(), *, any_space=False):
        nonlocal current, previous_row, visible_row, previous_end, failed_at
        for match in words.finditer(source, start, end):
            if match.start() in skip:
                continue
            failed_at = match.start()
            # SYSTEM may replace either role, never the source token or its position.
            if current is None:
                return False
            if current_is_system():
                if (current[2] == previous_row and _crosses_joined_speech(breaks, previous_end, match.start())
                        or any(j_start <= match.start() < j_end for j_start, j_end in joined_ranges)):
                    return False
                if _fold_segment_text(current[0]) != _fold_segment_text(match.group()):
                    return False
            elif current[0] != match.group() or role is not None and role != current[1]:
                return False
            if current[2] == previous_row and not any_space and not (
                    current_is_system() and _is_system_space_optional(source[previous_end - 1], match.group())):
                has_space = any(c.isspace() for c in source[previous_end:match.start()])
                if current[3] != has_space:
                    return False
            any_space = False
            previous_row = current[2]
            if match.start() not in hidden:
                visible_row = current[2]
            previous_end = match.end()
            current = next(output, None)
        return True

    def stopped(offset):
        # Rows that run out stop at the last row; otherwise at the current one.
        row = current[2] if current is not None else len(entries) - 1 if previous_row is None else previous_row
        return None, (row, offset)

    def is_left_out(at):
        return current is None or current[2] != previous_row and (current[0] != source[at] or current[1] == "SPOKEN")

    def consume_narration(pos, stop, is_before_quotation=False):
        # Nobody hears a dash beside a quotation, or dots of their own there (`‘Go.’—‘No.’`, `‘Go!’ … said Mara`, #3784),
        # nor a comma or a full stop that stands behind its closing mark (`„Geh“, sagte er.`).
        for silent in (_SIGN_BEHIND_CLOSER, _SILENT_LEAD):
            lead = silent.match(source, pos, stop) if pos > 0 else None
            if lead and is_left_out(lead.start(1)):
                pos = lead.end()
        tail = _SILENT_TAIL.search(source, pos, stop) if is_before_quotation else None
        if not consume(pos, tail.start(1) if tail else stop, "NARRATOR"):
            return False
        return tail is None or is_left_out(tail.start(1)) or consume(tail.start(1), stop, "NARRATOR")

    def consume_reply_range(start, stop, speech_first):
        """Read a range whose rows can have either role, see `ReplyRange`. -> as `consume_quotations`."""
        for match in words.finditer(source, start, stop):
            sign = match.group()
            if not re.match(r"\w", sign) and (current is None or current[0] != sign) and (
                    sign in _SILENT_RANGE_SIGNS or current is None or current[2] != previous_row):
                continue  # The reply can leave out a mark, a dash, or a sign at the edge of a row.
            if current is None:
                return stopped(match.start())
            if speech_first and re.match(r"\w", sign):
                if current[1] == "NARRATOR" and not current_is_system():
                    return stopped(match.start())
                speech_first = False
            if not consume(match.start(), match.end(), current[1]):
                return stopped(failed_at)
        return None

    def consume_dash_speech(start, stop, body_start, open_end):
        """Read a proven dash-dialogue speech `[body_start, stop)` with optional leading dash in `[start, body_start)`."""
        prefix_pos = start
        for match in words.finditer(source, start, body_start):
            if (current is not None and current[2] == previous_row and current[0] == match.group()
                    and (current_is_system() or current[1] == "NARRATOR")):
                if not consume(match.start(), match.end(), "NARRATOR"):
                    return stopped(failed_at)
                prefix_pos = match.end()
            else:
                break
        if current is None:
            return stopped(start)
        if (previous_row == current[2] and not current_is_system()
                and (open_end is None or source[open_end:start].strip())):
            return stopped(start)
        for match in words.finditer(source, prefix_pos, body_start):
            if current is not None and current[0] == match.group() and (
                    current_is_system() or current[1] == "SPOKEN"):
                if not consume(match.start(), match.end(), "SPOKEN"):
                    return stopped(failed_at)
        if not consume(body_start, stop, "SPOKEN"):
            return stopped(failed_at)
        return None

    def consume_quotations(pos, stop, quotations):
        """Read the narration of `source[pos:stop]` and the quotations in it. -> where the walk stopped, or None."""
        open_end = None
        for start, end, role in quotations:
            if not consume_narration(pos, start, True):
                return stopped(failed_at)
            if start < 0 and role is None:
                # An unmarked prefix before a verified restart has no
                # delimiters to drop. Its words still have to match.
                failure = None if consume(0, end + 1, None) else stopped(failed_at)
            elif isinstance(role, OpenSpeech):
                failure = consume_open_speech(start, end + 1, role)
                open_end = end + 1
            elif isinstance(role, ReplyRange):
                failure = consume_reply_range(start, end + 1, role.speech_first)
            elif isinstance(role, DashSpeech):
                failure = consume_dash_speech(start, end + 1, role.body_start, open_end)
            else:
                failure = consume_quotation(start, end, role, open_end)
            if failure:
                return failure
            pos = end + 1
        return None if consume_narration(pos, stop) else stopped(failed_at)

    def consume_open_speech(start, stop, speech):
        """Read a range of `_get_single_speeches` as the reply does, see `OpenSpeech`. -> as `consume_quotations`."""
        def consume_rest(pos):
            return consume_quotations(pos, stop, [span for span in speech.inner if span[0] >= pos])

        if current is None:
            return stopped(start)
        if current_is_system():
            row = current[2]
            if visible_row == row or _fold_segment_text(current[0]) == _fold_segment_text(source[start]):
                return consume_rest(start)
            # A missing opener needs a matching closer around the entire SYSTEM row (#4383).
            # Read earlier candidates as copied apostrophes without rescanning each prefix.
            pos = start + 1
            for end in speech.ends:
                if not consume(pos, end, "SPOKEN"):
                    return stopped(failed_at)
                pos = end + 1
                if current is not None and current[2] == row and consume(end, pos, "SPOKEN"):
                    continue
                if source[end] == _SINGLE_QUOTE_OPEN_CLOSE.get(source[start]) and _is_outer_system_quote(
                        source, start, end, tokens(entries[row]["text"]), at_row_start=True):
                    return consume_rest(pos)
                return stopped(end)
            return stopped(start)
        if current[1] == "NARRATOR":
            return consume_rest(start) if speech.may_narrate else stopped(start)
        pos = start + 1
        if speech.is_lost:
            openers = {span[0] for span in speech.inner}
            for match in words.finditer(source, pos, stop):
                if current is not None and not current_is_system() and (
                        current[1] == "NARRATOR" or match.start() in openers and current[0] != source[match.start()]):
                    if match.start() in speech.ends and current[0] != source[match.start()]:
                        return consume_rest(match.end())
                    before = match.start() - 1
                    while source[before].isspace():
                        before -= 1
                    if source[before].isalnum() or source[before] in "'’" and is_apostrophe_shaped(source, before):
                        return stopped(match.start())
                    return consume_rest(match.start())
                if match.start() in speech.ends and is_left_out(match.start()):
                    return consume_rest(match.end())  # No row, or the next speech, follows a closer of the wrong kind.
                if not consume(match.start(), match.end(), "SPOKEN"):
                    return stopped(failed_at)
            return None
        for end in speech.ends:
            if not consume(pos, end, "SPOKEN"):
                return stopped(failed_at)
            pos = end + 1
            # The mark of the next word (`boys ’em`) is not this one.
            if (current is None or current[0] != source[end] or current[2] != previous_row
                    or not consume(end, pos, "SPOKEN")):
                return consume_rest(pos)
        return None if consume(pos, stop, "SPOKEN") else stopped(failed_at)

    def consume_quotation(start, end, role, open_end):
        """Read one quotation, whose rows all have the same role. -> as `consume_quotations`."""
        if current is None:
            return stopped(start)
        # A saved bracket SYSTEM row is narration when model SYSTEM is off.
        # Only a speech guess freed by the gate could newly lose its marks (#3214).
        if ((start, end) in freed_speech and not model_system
                and is_bracket_system_row(entries[current[2]]) and current[0] != source[start]):
            return stopped(start)
        role = role or current[1]
        text = entries[current[2]]["text"] if current[1] else ""  # An unreadable row has no type and may have no text.
        # A closed pause drops its own marks in a shared row.
        same_row = role == "SPOKEN" and previous_row == current[2] and not current_is_system()
        joined = same_row and start in shared_pauses and not text.startswith("‘")
        if (same_row and not joined
                and (open_end is None or source[open_end:start].strip())):
            # Only a speech whose paragraph before is left open can go on in the same row (#3784).
            return stopped(start)
        if (role == "SPOKEN" and not joined and 0 <= start < end < len(source) and current[0] == source[start] == "‘"
                and _PAUSE_BODY.fullmatch(source, start + 1, end)):
            # A complete single pause may retain its literal pair. Its
            # empty word list cannot tell the two spellings apart.
            keep_marks = True
        elif current_is_system() and ((start < 0 <= end < len(source) and source[end] == "’")
                                      or (0 <= start < end == len(source) and source[start] == "‘")):
            # A cut leaves one literal SYSTEM delimiter, never an outer pair.
            keep_marks = True
        elif current_is_system():
            keep_marks = (
                visible_row == current[2]
                or (0 <= start < end < len(source)
                    and _fold_segment_text(current[0]) == _fold_segment_text(source[start])
                    and not tokens(source[start + 1:end]))
                or not _is_outer_system_quote(
                    source, start, end, tokens(entries[current[2]]["text"]), at_row_start=True,
                    continuations=continuations)
            )
        elif role == "SPOKEN" and (start < 0 or end == len(source)):
            # A legacy row can keep the delimiter on its exact half, also in a shared row.
            half = source[max(0, start):end + 1]
            keep_marks = text == half or (text.startswith(half) if start < 0 else joined and text.endswith(half))
        else:
            keep_marks = role == "NARRATOR" and current[:2] == (source[start], role)
        if not consume(start if keep_marks else start + 1, end + 1 if keep_marks else end, role,
                       () if keep_marks else continuations, any_space=joined):
            return stopped(failed_at)
        return None

    failure = consume_quotations(0, len(source), spans)
    if failure:
        return failure
    if previous_row is None or (current and current[2] == previous_row):
        return stopped(None)
    return previous_row + 1, None


def matches_auto_quote_roles(source, entries, spans, continuations=()):
    """Allow paired delimiters on mentions and one model-selected role per unresolved span."""
    return isinstance(entries, list) and _get_auto_quote_rows_end(
        source, entries, spans, 0, continuations) == len(entries)
