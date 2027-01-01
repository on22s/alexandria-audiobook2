"""Pair every quote mark in a text into spoken spans."""

from bisect import bisect_left, bisect_right
from collections import Counter
import re

from lucy_quote_marks import (
    HORIZONTAL_SPACE, PAIRED, _LINE_BREAK_RE, _PAIRED_MARK_RE, _get_breaks_before, _get_offsets,
    _has_break_between, _is_unbroken, _paragraph_breaks, _paragraph_end,
)
from lucy_quote_shapes import (
    _CLOSING_STOPS, _DEPTH_CONTRA_COST, _DEPTH_SKIP_COST, _FOOTNOTE_MARK, _INDENT, _REPLY_START,
    _SHAPE_CLOSE, _SHAPE_NEUTRAL, _SHAPE_OPEN, _STRAIGHT_BESIDE_UNSPACED, _UNSPACED,
    _UNSPACED_BEFORE, _UNSPACED_TERM, _UNSPACED_WORD, _get_quote_spacing, _is_closer_shaped,
    _is_glued_opener_shaped, _is_inner_space, _is_word_char, _skip_spaces, get_guillemet_direction,
    is_opener_shaped, is_speech_opener_shaped,
)
from lucy_inch_marks import (
    _ambiguous_mark_roles, _has_non_inch_high_mark, classify_german_high_marks, is_inch_mark,
)
from lucy_quote_pairing import (
    MIN_CONVENTION_PAIRS, _get_convention_pairs, _get_low_high_pairs, _get_unclosed_openers,
    _has_only_reopenings, _is_claimed_by_curly, _join_fixed_width_lines,
)
from lucy_reply_attribution import _get_corroborated_names, _is_mixed_reprise_close


def _paired_spans(text, *, release_mixed=True, speaker_names=None, by_shape=True):
    if by_shape and _STRAIGHT_BESIDE_UNSPACED.search(text):
        joined, offsets = _join_fixed_width_lines(text)
        if len(joined) < len(text):
            return [(offsets[start - 1] + 1, offsets[end]) for start, end in _paired_spans(
                joined, release_mixed=release_mixed, speaker_names=speaker_names)]
    corroborated_names = _get_corroborated_names(speaker_names) if release_mixed else frozenset()
    spans = []
    split_pairs = {}
    used_de = set()  # a `„` consumed by one closer convention is not reused
    guillemet_opener = get_guillemet_direction(text)[0]
    breaks = starts = marks = None
    masks = {}
    # `“` closes „…“, opens “…”, or acts as an inch mark. Resolve each
    # occurrence once through the shared classifier, then skip non-openers when
    # looking for openers and vice versa (#2357).
    closes, opens = _ambiguous_mark_roles(text)
    inches = classify_german_high_marks(text)[2]
    shared = _get_low_high_pairs(text, closes, inches)
    spans.extend((start + 1, end) for start, end in shared.items())
    used_de.update(start for start in shared if text[start] == "„")

    def prepare():
        """-> (breaks, offsets where a paragraph begins), built once per call.

        Lazy on purpose: a text whose openers never close completes no pair and
        so pays no paragraph scan at all, which the unclosed-opener cost test
        pins.
        """
        nonlocal breaks, starts
        if breaks is None:
            breaks = _paragraph_breaks(text)
            starts = {after for _at, after in breaks}
        return breaks, starts

    def get_marks():
        """-> sorted offsets of every paired quote mark, built once per call."""
        nonlocal marks
        if marks is None:
            marks = [found.start() for found in _PAIRED_MARK_RE.finditer(text)]
        return marks

    def narration_breaks(opener):
        """-> offsets of the breaks this opener does NOT re-open."""
        mask = masks.get(opener)
        if mask is None:
            mask = [at for at, after in prepare()[0]
                    if not text.startswith(opener, after)]
            masks[opener] = mask
        return mask

    for opener, closer in PAIRED:
        if opener in ("«", "»") and opener != guillemet_opener:
            continue
        if opener == closer:
            # Straight quotes cannot be told apart, so they can only be paired
            # by position - and in a book that mixes “ ” with " ", one
            # unmatched straight mark shifts every pair after it and the
            # "span" swallows the narration between two unrelated quotes. That
            # is not hypothetical: it marked `The kettle began to hiss.` as spoken in
            # seriesa18 and inflated the misattribution rate.
            #
            # So a straight pair answers the SAME question a distinct-mark pair
            # does: does a narration break sit between these two marks? A break
            # the next paragraph re-opens with this same mark is a continued
            # speech, not a close. The old blanket "no blank line in any
            # straight pair" answered a different question, and lost the first
            # paragraph of every continued speech with it.
            positions = []
            for match in re.finditer(re.escape(opener), text):
                position = match.start()
                # A mark immediately after a number can be an inch mark (5"
                # wide), outside a span or inside one; the predicate answers
                # from the mark's own context. Parity is all this pairing
                # has, so a paragraph-final mark stays a reprise closer while
                # the paragraph holds an unmatched earlier mark.
                if is_inch_mark(text, position, opener,
                                len(positions) % 2 == 1):
                    continue
                positions.append(position)
            if not positions:
                continue
            # A mark that begins a paragraph re-opens this quote, so it can
            # never be a closer, and only an opener-shaped mark may pair
            # across a paragraph break.
            blank_lines = [at for at, _after in prepare()[0]]
            runs = narration_breaks(opener)

            spacing = _get_quote_spacing(text, positions)
            lines = [0, *(found.end() for found in _LINE_BREAK_RE.finditer(text))]
            unspaced = _STRAIGHT_BESIDE_UNSPACED.search(text) is not None

            def can_be_stray(position, *, spacing=spacing, blank_lines=blank_lines, positions=positions):
                # A mark with a reply right behind it opens. With a space inside
                # every quotation, each mark has the shape of the other kind, so
                # shape proves nothing. Where the lines don't show the spacing,
                # a stray mark leaves an odd count of marks in its paragraph.
                if _REPLY_START.match(text, position + 1):
                    return False
                if spacing:
                    return spacing < 0
                paragraph = bisect_right(blank_lines, position)
                start = blank_lines[paragraph - 1] if paragraph else 0
                end = blank_lines[paragraph] if paragraph < len(blank_lines) else len(text)
                return (bisect_left(positions, end) - bisect_left(positions, start)) % 2 == 1

            def ends_speech(position):
                # A mark glued to a colon or a dash looks like a closer too.
                # So does one after a colon or an opening bracket.
                return (_is_closer_shaped(text, position) and not _is_glued_opener_shaped(text, position)
                        and text[position - 1] not in ":([{：（［｛")

            def begins_speech(position):
                # A mark before a stop or a closing bracket ends a speech, also after a space.
                return is_opener_shaped(text, position) and _REPLY_START.match(text, position + 1)

            def has_inner_spaces(start, end, opener=opener):
                # Chinese and Japanese put no space between words, so a space
                # after one mark and before the next lies inside the marks.
                # A hard wrap may place a single line break right beside either
                # mark or its inner space (#3871).
                left = start + 1
                if left < end and text[left] in "\r\n":
                    left += 2 if text.startswith("\r\n", left) else 1
                right = end - 1
                if right > left and text[right] in "\r\n":
                    right -= 2 if right >= 1 and text[right - 1:right + 1] == "\r\n" else 1
                if left >= right or not (_is_inner_space(text[left]) and _is_inner_space(text[right])):
                    return False
                after = end + 1
                if after < len(text) and text[after] in "\r\n":
                    after += 2 if text.startswith("\r\n", after) else 1
                if after < len(text) and _UNSPACED.match(text, after):
                    return True
                prev = start - 1
                min_prev = max(0, start - 4)
                while prev >= min_prev and text[prev] != opener and (
                        text[prev] in "\r\n" or (not text[prev].isalnum() and not text[prev].isspace())):
                    prev -= 1
                if prev >= 0 and _UNSPACED.match(text[prev]):
                    pos = left
                    while pos < right and (_is_inner_space(text[pos]) or text[pos] in "\r\n"):
                        pos += 1
                    return pos <= right and bool(_UNSPACED.match(text, pos))
                return False

            def is_spaced_punct_pair(start, end):
                # Spaced non-CJK quote such as `He said," Come here ".` or `Il dit :" Oui ".`
                if end - start <= 2 or not (_is_inner_space(text[start + 1]) and _is_inner_space(text[end - 1])):
                    return False
                left_ok = start == 0 or text[start - 1] in ":([{,*：（［｛" or text[start - 1].isspace()
                right_ok = (end + 1 == len(text) or text[end + 1] in _CLOSING_STOPS
                            or text[end + 1] in "—–*_[")
                return left_ok and right_ok

            def mark_shape(position, opener=opener):
                # Disjoint opener / closer / neutral shape for the depth solver.
                if position > 0 and position + 1 < len(text):
                    before_ch, after_ch = text[position - 1], text[position + 1]
                    if _UNSPACED.match(after_ch):
                        # Unspaced CJK has no word spaces around marks. A stop
                        # or a comma proves nothing: `"好吧，"李雷說` closes and
                        # `他走了。"你好` opens. A space after text can be a slip
                        # (`"走吧。 "他說`). Only a line start, a colon or a
                        # bracket proves an opener (`："那`).
                        if before_ch in HORIZONTAL_SPACE and position >= 2 and not text[position - 2].isspace():
                            return _SHAPE_NEUTRAL
                        if before_ch.isspace() or before_ch in ":([{：（［｛":
                            return _SHAPE_OPEN
                        return _SHAPE_NEUTRAL
                    if (not after_ch.isspace() and after_ch not in _CLOSING_STOPS
                            and _UNSPACED_BEFORE.search(text, max(0, position - 10), position)):
                        # In unspaced CJK, a mark glued between two signs or words
                        # can close (`"好吧，"——他`, `"倒了』"[4]向导`) or open
                        # (`他走了。"……好`, `他看。"4月"`).
                        return _SHAPE_NEUTRAL
                    if after_ch in "。！？!?" and _UNSPACED_BEFORE.search(text, max(0, position - 10), position):
                        after = position + 1
                        while after < len(text) and text[after] in "。！？!?…":
                            after += 1
                        if text.startswith(opener, after):
                            # `他喊："？！"她笑了。`: a reply that holds only signs.
                            return _SHAPE_OPEN if before_ch in ":：" else _SHAPE_NEUTRAL
                    if _UNSPACED.match(before_ch):
                        if after_ch in HORIZONTAL_SPACE + "\n" and _UNSPACED.match(text, position + 2):
                            # A slip (`指着" 甲"字`) or a hard wrap (`寫著是"⏎賈氏宗祠`).
                            return _SHAPE_NEUTRAL
                        after = position + 1
                        while after < len(text) and text[after] in _CLOSING_STOPS:
                            after += 1
                        if text.startswith(opener, after):
                            # `畫上了一個"？"，`: the marks hold only a sign.
                            return _SHAPE_NEUTRAL
                    if before_ch in "\r\n" and after_ch in HORIZONTAL_SPACE:
                        after = _skip_spaces(text, position + 1)
                        if _REPLY_START.match(text, after) and not text[after].islower():
                            # A slip (`" Never!"`), not a wrapped closer (`"Wait.⏎" she said.`).
                            return _SHAPE_OPEN
                    if before_ch in "\r\n" and after_ch in "—–-":
                        # `"—never"` and the wrapped closer in `"Wait.⏎"—she said.`
                        # look the same.
                        return _SHAPE_NEUTRAL
                    note = _FOOTNOTE_MARK.match(text, position + 1)
                    if not before_ch.isspace():
                        # Trailing ellipsis after closer (`"order"… That's`, `"good."… I`) unless
                        # glued to a reply word (`he said"...no`, `:"…fine"`).
                        if after_ch == "…" or text.startswith("...", position + 1):
                            after_ell = position + (2 if after_ch == "…" else 4)
                            if (after_ell >= len(text) or text[after_ell].isspace()
                                    or text[after_ell] in _CLOSING_STOPS
                                    or text[after_ell] in "—–-"):
                                return _SHAPE_CLOSE
                        # A dash or a footnote mark glued after a closing sign
                        # (`."—he`, `?"—"No"`, `""—`, `."30`, `)"[4]`, `."*`).
                        if (not before_ch.isalnum() and before_ch not in ":([{"
                                and (after_ch in "—–-" or note)):
                            return _SHAPE_CLOSE
                    elif (before_ch in HORIZONTAL_SPACE and note
                            and (not after_ch.isdigit() or text[note.end():note.end() + 1] in "\r\n")):
                        # A slip (`hurt? "[4]`). A number with words behind it opens (`"12 men`).
                        return _SHAPE_NEUTRAL
                    glued = position - 1 if before_ch == opener else position
                    if glued and text[glued - 1] in ".,?!" and after_ch.isalpha():
                        # `"Go home,"he said.` lost a space where the mark closes and
                        # `he said,"Go home."` where it opens. Both look the same.
                        return _SHAPE_NEUTRAL
                if _REPLY_START.match(text, position + 1) and (
                        is_opener_shaped(text, position)
                        or not _is_word_char(text[position - 1]) and text[position + 1] != opener):
                    return _SHAPE_OPEN
                if ends_speech(position):
                    return _SHAPE_CLOSE
                if position + 1 < len(text) and text[position + 1] in _CLOSING_STOPS:
                    after = position + 1
                    while after < len(text) and text[after] in ".?!？！":
                        after += 1
                    if after > position + 1 and is_opener_shaped(text, position) and (
                            text[after:after + 1].isalnum() or text.startswith(opener, after)):
                        # `a ".45 calibre"` or `a "?"`: a sign can begin the words.
                        return _SHAPE_OPEN
                    return _SHAPE_CLOSE
                return _SHAPE_NEUTRAL

            def ends_paragraph(position, opener=opener):
                after = _skip_spaces(text, position + 1)
                if after >= len(text):
                    return True
                if text[after] not in "\r\n":
                    return False
                rest = after
                while rest < len(text) and text[rest].isspace():
                    rest += 1
                return (rest >= len(text) or text[rest] == opener
                        or _paragraph_end(text, position) <= after)

            def is_introduced(position):
                # `he cried, "Come back!"`: the text before a quotation inside
                # a speech does not end a sentence.
                before = position - 1
                while before >= 0 and text[before].isspace():
                    before -= 1
                return before >= 0 and (text[before].isalnum() or text[before] in ",;:")

            def is_soft_wrapped(position, line_starts, paragraph_starts, blank_line_paras):
                # A single line break inside a paragraph wraps a nested quote
                # when the line above ends mid-sentence, or when this text
                # separates paragraphs by blank lines rather than single newlines.
                if not line_starts.get(position) or position in paragraph_starts:
                    return False
                return blank_line_paras or is_introduced(position)

            def pair_segment_by_depth(seg, reopens, stops, paragraph_starts, line_starts,
                                      continued_starts, line_reopens, blank_line_paras=False,
                                      spacing=spacing, blank_lines=blank_lines, opener=opener,
                                      unspaced=unspaced, keep_whole_lines=False):
                """Solve straight-quote nesting depth (0/1/2) on one unbroken segment.

                #3868 (missing closer) and #3870 (nested closer `""`) share one
                rule: track depth 0 (narration), 1 (outer speech) and 2 (nested
                quotation inside speech), starting and ending at depth 0, and
                pick the reading of minimum penalty. Skipping a stray/unclosed
                mark is allowed only at depth 0 (never inside open speech, so
                narration between speeches is not swallowed).
                """
                def continues_line_above(mark, speech_start):
                    # Where every paragraph is one line, a speech runs on only from
                    # a line that holds its first mark or opens with a mark itself.
                    # A stray mark (`起来" 她坐下。`) must not swallow the next line.
                    above = line_reopens.get(mark)
                    return above is not None and (speech_start in opening or not text[speech_start + 1].isspace()) and (
                        above <= speech_start
                        or ((indent := _INDENT.match(text, above)) is not None and text[indent.end()] == opener))

                def opens_term(i):
                    # `他說的"自由"，你信嗎`: no space or colon shows where a term inside
                    # a Chinese or Japanese speech opens, but words stand on both sides
                    # of its first mark. A comma before its second mark ends a tag, and
                    # so does a stop with no other sign behind that mark (not
                    # `他說"走吧！"，我說"好。"，`).
                    p = seg[i]
                    if i + 1 == len(seg) or not p or not _UNSPACED_WORD.match(text[p - 1]):
                        return False
                    end = seg[i + 1]
                    stop = text[end - 1] in "。！？!?" and text[end + 1:end + 2] in _CLOSING_STOPS
                    return bool(_UNSPACED_TERM.fullmatch(text, p + 1, end - stop))

                n = len(seg)
                if n < 2:
                    return []
                if (spacing == 0 and n % 2 == 0
                        and all(
                            _is_inner_space(text[seg[k] + 1]) and _is_inner_space(text[seg[k + 1] - 1])
                            and (is_spaced_punct_pair(seg[k], seg[k + 1])
                                 or (seg[k] > 0 and seg[k + 1] + 1 < len(text)
                                     and not (text[seg[k] - 1].isascii() and text[seg[k + 1] + 1].isascii())))
                            for k in range(0, n, 2)
                        )):
                    # Spaced-quote segment with no edge signal (e.g. Thai/CJK/French).
                    out = []
                    for k in range(0, n, 2):
                        a, b = seg[k], seg[k + 1]
                        if b - a > 1 and (is_opener_shaped(text, a) or _is_unbroken(stops, a, b)):
                            out.append((a + 1, b))
                    return out

                shapes = [mark_shape(p) for p in seg]
                # Marks at a line start, also the second one of a text that begins with two.
                begins_line = {p for p in seg if not p or line_starts.get(p) or p == 1 and text[0] == opener}
                # A speech runs on for free only from a mark that surely opens.
                opening = begins_line | {p for p, shape in zip(seg, shapes, strict=True) if shape == _SHAPE_OPEN}

                # Precompute boundary crossings between adjacent marks in O(n).
                crossed_stop = [False] * n
                crossed_blank = [False] * n
                crossed_nl = [False] * n
                si = bisect_right(stops, seg[0])
                bi = bisect_right(blank_lines, seg[0])
                n_stops, n_blanks = len(stops), len(blank_lines)
                for idx in range(1, n):
                    prev_p, cur_p = seg[idx - 1], seg[idx]
                    while si < n_stops and stops[si] <= prev_p:
                        si += 1
                    if si < n_stops and stops[si] < cur_p:
                        crossed_stop[idx] = True
                    while bi < n_blanks and blank_lines[bi] <= prev_p:
                        bi += 1
                    if bi < n_blanks and blank_lines[bi] < cur_p:
                        crossed_blank[idx] = True
                    if _LINE_BREAK_RE.search(text, prev_p + 1, cur_p):
                        crossed_nl[idx] = True

                # A Chinese or Japanese line with an even count of marks holds whole
                # speeches. A speech from the lines above that runs into it costs as
                # much as a dropped mark. Otherwise one slip could swap the roles in
                # all the lines below.
                enters_whole_line = [False] * n
                first = 0
                for idx in range(1, n + 1) if keep_whole_lines else ():
                    if idx == n or crossed_nl[idx]:
                        enters_whole_line[first] = (idx - first) % 2 == 0 and bool(
                            _STRAIGHT_BESIDE_UNSPACED.search(text, seg[first], seg[idx - 1] + 2))
                        first = idx

                # States:
                # 0=out
                # 1=d1(opener-shaped, clean), 2=d1(plain, clean)
                # 3=d2(opener-shaped), 4=d2(plain)
                # 5=d1(opener-shaped, nested), 6=d1(plain, nested)
                # 7=d1(opened by closer-shaped mark; cannot nest or cross stops)
                inf = 1 << 60
                # The small costs of all marks together stay below one stride.
                stride = 8 * n + 8
                costs = [[inf] * 8 for _ in range(n + 1)]
                opens = [[-1] * 8 for _ in range(n + 1)]
                back = [[None] * 8 for _ in range(n + 1)]
                costs[0][0] = 0

                def relax(dst_i, dst_s, cand_cost, open_pos, prev_i, prev_s, span):
                    if cand_cost < costs[dst_i][dst_s]:
                        costs[dst_i][dst_s] = cand_cost
                        opens[dst_i][dst_s] = open_pos
                        back[dst_i][dst_s] = (prev_i, prev_s, span)

                for i in range(n):
                    cur = costs[i]
                    cur_open = opens[i]
                    p = seg[i]
                    shape = shapes[i]
                    is_reopen = p in reopens
                    opener_ok = is_opener_shaped(text, p)

                    # Invalidate depth states that cannot cross the boundary before seg[i].
                    stop_cut = bool(i and crossed_stop[i])
                    blank_cut = bool(i and crossed_blank[i])
                    c0 = cur[0]
                    enter_cost = _DEPTH_SKIP_COST * stride if enters_whole_line[i] else 0
                    c1 = cur[1] + enter_cost
                    c2 = inf if stop_cut else cur[2] + enter_cost
                    c3 = inf if blank_cut else cur[3] + enter_cost
                    c4 = cur[4] + enter_cost
                    c5 = cur[5] + enter_cost
                    c6 = inf if stop_cut else cur[6] + enter_cost
                    c7 = inf if stop_cut else cur[7] + enter_cost

                    if c0 < inf:
                        # 1. Open outer speech (0 -> d1), tried before skip to break ties
                        # left-to-right. An unsure opener loses a tie against a sure one.
                        if shape == _SHAPE_CLOSE:
                            relax(i + 1, 7, c0 + _DEPTH_CONTRA_COST * stride, p, i, 0, None)
                        else:
                            dst = 1 if opener_ok or p in begins_line else 2
                            relax(i + 1, dst, c0 + (2 if shape == _SHAPE_NEUTRAL else 0), p, i, 0, None)
                            if shape == _SHAPE_OPEN and not opener_ok:
                                # `he cried—"put it down.` may run on into the next
                                # paragraph, but `"Go home,"he said.` only lost a
                                # space. With this cost, a stray mark before it
                                # is dearer than reading that mark as a closer.
                                relax(i + 1, 1, c0 + 5 * stride // 4, p, i, 0, None)
                        # 2. Inner-spaced CJK pair (i -> i + 2 at depth 0, cost 0).
                        if i + 1 < n and seg[i + 1] - p > 1 and has_inner_spaces(p, seg[i + 1]):
                            relax(i + 2, 0, c0, -1, i, 0, (p + 1, seg[i + 1]))
                        # 3. Skip stray / unclosed mark at depth 0. A doubled mark is one
                        # slip: where neither a space nor a word shows which of the two
                        # is right (`走吧。""他說`), dropping one costs half, and a little
                        # more than a speech that runs on (`"好。""走吧。⏎"快點。"`).
                        doubled = (shape == _SHAPE_NEUTRAL and i > 0 and p - seg[i - 1] == 1
                                   or i + 1 < n and seg[i + 1] - p == 1 and shapes[i + 1] == _SHAPE_NEUTRAL)
                        relax(i + 1, 0, c0 + (stride + 4 if doubled else _DEPTH_SKIP_COST * stride + 1), -1, i, 0, None)

                    for state, c_val, d2_state, nested_outer in (
                        (1, c1, 3, False),
                        (2, c2, 4, False),
                        (5, c5, 3, True),
                        (6, c6, 4, True),
                    ):
                        if c_val >= inf:
                            continue
                        op = cur_open[state]
                        soft_wrap = is_soft_wrapped(p, line_starts, paragraph_starts, blank_line_paras)
                        # 1. Reopen outer speech across paragraph / verse / CRLF line break.
                        # After a nested quote already closed inside this speech, only
                        # outer text before the break lets it run on, not a paragraph
                        # that ended on a closing quote (#3868). At a single line break
                        # a new speech is likelier, so there it costs half a skipped mark,
                        # and a hard wrap is no paragraph at all. A mark that reopens the
                        # speech explains why it runs into a whole line.
                        if shape != _SHAPE_CLOSE and (is_reopen or p in line_reopens) and (
                                not nested_outer or text[seg[i - 1] + 1:p].strip()):
                            if p in continued_starts or is_reopen and not nested_outer and op in opening:
                                relax(i + 1, state, c_val - enter_cost, op, i, state, None)
                            elif (is_reopen or not soft_wrap) and continues_line_above(p, op):
                                line_cost = 0 if is_reopen and op in opening else stride
                                relax(i + 1, state, c_val - enter_cost + line_cost, op, i, state, None)
                        # 2. Open nested quotation inside speech (d1 -> d2). A line-start
                        # opener can nest only when both its closer and the outer closer
                        # sit on the same line (not when a line break intervenes, which is
                        # a continuation or a new speaker turn, #3868).
                        if shape == _SHAPE_NEUTRAL and opens_term(i):
                            # Only a tie-breaker, dearer than one more plain pair. A cost
                            # in strides adds up over a page with many such terms, until
                            # it is cheaper to swap speech and narration from the first
                            # mark to the last one.
                            relax(i + 1, d2_state, c_val + 8, op, i, state, None)
                        if shape == _SHAPE_OPEN and (not is_reopen or soft_wrap):
                            line_nest_ok = (
                                not line_starts.get(p)
                                or (not nested_outer and i + 2 < n
                                    and not _LINE_BREAK_RE.search(text, p, seg[i + 2]))
                            )
                            if line_nest_ok and not is_reopen:
                                # Immediately adjacent `""Word` is usually a doubled
                                # opening mark rather than a nested quote starting on
                                # the first character; still cheaper than dropping both
                                # marks of a real `""Never!" he cried."` speech.
                                adj_cost = 5 * stride // 2 if p - op == 1 else 0
                                relax(i + 1, d2_state, c_val + adj_cost, op, i, state, None)
                            elif soft_wrap:
                                # A line that breaks inside a sentence is a hard
                                # wrap, so its first mark can open a quotation.
                                # Only the first one costs: two would cost more
                                # than dropping both marks of the outer speech.
                                wrap_cost = 0 if nested_outer else _DEPTH_CONTRA_COST * stride
                                relax(i + 1, d2_state, c_val + wrap_cost, op, i, state, None)
                        # 3. Close outer speech (d1 -> 0) when non-empty. A mark in `reopens`
                        # reopens a continued speech and can never close it; a speech that
                        # already nested depth 2 must close on a real closer.
                        if not is_reopen and p - op > 1:
                            if nested_outer:
                                if shape == _SHAPE_CLOSE:
                                    relax(i + 1, 0, c_val, -1, i, state, (op + 1, p))
                                elif shape == _SHAPE_NEUTRAL:
                                    # `"他说："走吧。"我就走了。"她说`: only when the
                                    # flat reading contradicts a mark's shape.
                                    relax(i + 1, 0, c_val + stride, -1, i, state, (op + 1, p))
                            else:
                                close_pen = _DEPTH_CONTRA_COST if shape == _SHAPE_OPEN else 0
                                tie_pen = (1 if shape == _SHAPE_NEUTRAL else 0) + (3 if crossed_nl[i] else 0)
                                relax(i + 1, 0, c_val + close_pen * stride + tie_pen, -1, i, state, (op + 1, p))

                    if c7 < inf:
                        op = cur_open[7]
                        if not is_reopen and p - op > 1:
                            close_pen = _DEPTH_CONTRA_COST if shape == _SHAPE_OPEN else 0
                            tie_pen = (1 if shape == _SHAPE_NEUTRAL else 0) + (3 if crossed_nl[i] else 0)
                            relax(i + 1, 0, c7 + close_pen * stride + tie_pen, -1, i, 7, (op + 1, p))

                    for state, c_val, d1_state in ((3, c3, 5), (4, c4, 6)):
                        if c_val >= inf:
                            continue
                        # Close nested quotation (d2 -> d1_nested); never close depth 2 on an opener.
                        if shape != _SHAPE_OPEN:
                            relax(i + 1, d1_state, c_val, cur_open[state], i, state, None)
                        # One mark can close both quotations at the end of a
                        # paragraph (`he cried, "Come back!"`), also after a full
                        # stop when the next paragraph opens with a mark.
                        if (shape == _SHAPE_CLOSE and ends_paragraph(p)
                                and (is_introduced(seg[i - 1])
                                     or (i + 1 < n and (seg[i + 1] in paragraph_starts
                                                        or continues_line_above(seg[i + 1], cur_open[state]))))):
                            # Dearer than half a skip pair, so a normal pair before
                            # `,"--narration` stays cheaper; cheaper than a lost opener.
                            relax(i + 1, 0, c_val + 3 * stride // 2, -1, i, state,
                                  (cur_open[state] + 1, p))

                if unspaced and not keep_whole_lines and costs[n][0] >= stride:
                    # Only a text with a slip needs that cost. Where every mark fits, a
                    # speech may close and another one open in a line (`走。⏎好，"他說，"你⏎留下。"`).
                    # There the cost would add up until it is cheaper to swap the whole page.
                    return pair_segment_by_depth(
                        seg, reopens, stops, paragraph_starts, line_starts, continued_starts,
                        line_reopens, blank_line_paras, keep_whole_lines=True)

                out = []
                idx, st_now = n, 0
                while idx > 0:
                    step = back[idx][st_now]
                    if step is None:
                        break
                    prev_i, prev_s, span = step
                    if span is not None:
                        out.append(span)
                    idx, st_now = prev_i, prev_s
                out.reverse()
                return out

            def pair(positions, reopens, stops, narration, paragraph_starts, line_starts,
                     continued_starts, line_reopens, spacing=spacing, blank_lines=blank_lines):
                """-> straight pairs, reading each mark in `reopens` as a reopening.

                Only an opener-shaped mark may pair across a break in `stops`,
                and no pair crosses a break in `narration`. Precompute the next
                non-reopening mark once; the old inner scan restarted at every
                opener and was quadratic on a straight-quote reprise chain.
                """
                if by_shape and spacing <= 0 and positions:
                    blank_line_paras = (bool(blank_lines)
                                        and len(blank_lines) >= sum(
                                            1 for pos, br in line_starts.items()
                                            if br and pos not in paragraph_starts))
                    pairs = []
                    seg_start = 0
                    ni = bisect_right(narration, positions[0])
                    n_narr = len(narration)
                    for idx in range(1, len(positions)):
                        prev_p, cur_p = positions[idx - 1], positions[idx]
                        while ni < n_narr and narration[ni] <= prev_p:
                            ni += 1
                        if ni < n_narr and narration[ni] < cur_p:
                            pairs.extend(pair_segment_by_depth(
                                positions[seg_start:idx], reopens, stops,
                                paragraph_starts, line_starts, continued_starts, line_reopens,
                                blank_line_paras))
                            seg_start = idx
                    pairs.extend(pair_segment_by_depth(
                        positions[seg_start:], reopens, stops,
                        paragraph_starts, line_starts, continued_starts, line_reopens,
                        blank_line_paras))
                    return pairs

                next_plain = [len(positions)] * len(positions)
                last = len(positions)
                for candidate_index in range(len(positions) - 1, -1, -1):
                    next_plain[candidate_index] = last
                    if positions[candidate_index] not in reopens:
                        last = candidate_index
                pairs, index, nested = [], 0, False
                while index + 1 < len(positions):
                    start = positions[index]
                    if (by_shape and not nested and index + 2 < len(positions) and ends_speech(start)
                            and begins_speech(positions[index + 1])
                            and not has_inner_spaces(start, positions[index + 1])
                            and ends_speech(positions[index + 2]) and can_be_stray(start)):
                        # A stray closing mark before a whole quotation. Pairing
                        # it would swap speech and narration from here on (#3691).
                        index += 1
                        continue
                    candidate_index = next_plain[index]
                    while candidate_index < len(positions) and positions[candidate_index] - start <= 1:
                        candidate_index = next_plain[candidate_index]
                    if candidate_index >= len(positions):
                        index += 1
                        continue
                    end = positions[candidate_index]
                    if not _is_unbroken(narration, start, end):
                        # Every later mark crosses that same break too.
                        index += 1
                        if (index + 1 < len(positions) and _is_closer_shaped(text, end)
                                and not (by_shape and _is_glued_opener_shaped(text, end))
                                and is_opener_shaped(text, positions[index + 1])
                                and text[end + 1:positions[index + 1]].strip()):
                            # This mark closes the speech and the next one opens
                            # another. The text between them is a reporting tag
                            # or narration, not a quotation (#3667).
                            index += 1
                        continue
                    if (not is_opener_shaped(text, start)
                            and not _is_unbroken(stops, start, end)):
                        # A reprise break looks the same after a real opener and
                        # after a stray mark in narration (`a " thing.\n\n"Go,"`).
                        # Only an opener-shaped mark may carry a pair across one;
                        # otherwise the narration up to the next speech is spoken.
                        index += 1
                        continue
                    pairs.append((start + 1, end))
                    # That mark may open a quotation inside this speech instead.
                    nested = is_speech_opener_shaped(text, end)
                    index = candidate_index + 1
                return pairs

            curly = [at for at in get_marks() if text[at] in "“”"]
            claimed = {position for position in positions if curly and _is_claimed_by_curly(
                text, position, get_marks(), curly, closes)}

            # Chinese and Japanese paragraphs begin with ideographic spaces.
            indents = " \t\r\n\u3000" if by_shape else " \t\r\n"
            line_starts = {at: _get_breaks_before(text, at, indents)[1] for at in positions}

            def count_failures(pairs, positions, unit, owned=claimed, line_starts=line_starts):
                """-> {unit: its marks the pairs fail}.

                A mark fails when no pair covers it, unless an unpaired curly
                mark owns it: dropping it is the repair. An owned mark fails
                when a pair covers it. A pair also fails when it closes on a mark
                that begins a reply at the start of a line.
                """
                opens = [start for start, _end in pairs]
                failed = Counter()
                for position in positions:
                    covering = bisect_right(opens, position + 1) - 1
                    covered = covering >= 0 and pairs[covering][1] >= position
                    if covered == (position in owned):
                        failed[unit(position)] += 1
                for _start, end in pairs:
                    if by_shape and line_starts.get(end) and mark_shape(end) == _SHAPE_OPEN:
                        failed[unit(end)] += 1
                return failed

            def get_unit(*readings, blank_lines=blank_lines):
                """-> (mark offset -> its group of paragraphs).

                Paragraphs that a pair of any reading joins form one group, so
                every reading's pairs lie wholly inside one group.
                """
                firsts, lasts = [], []
                for first, last in sorted(
                        (bisect_right(blank_lines, start - 1), bisect_right(blank_lines, end))
                        for reading in readings for start, end in reading):
                    if lasts and first <= lasts[-1]:
                        lasts[-1] = max(lasts[-1], last)
                    elif first < last:
                        firsts.append(first)
                        lasts.append(last)

                def get_group(mark_offset):
                    paragraph = bisect_right(blank_lines, mark_offset)
                    index = bisect_right(firsts, paragraph) - 1
                    return firsts[index] if index >= 0 and paragraph <= lasts[index] else paragraph
                return get_group

            def is_nested_line_term(index, crlf_wrap, positions=positions):
                # Both the term and its speech close on this line. In
                # damaged text require a later opener on the same line,
                # or unrelated lines can look like nesting (#2943, #2944).
                if not 0 < index < len(positions) - 2:
                    return False
                previous, at, inner, outer = positions[index - 1:index + 3]
                if not (is_opener_shaped(text, previous) and is_opener_shaped(text, at)
                        and _is_closer_shaped(text, inner) and _is_closer_shaped(text, outer)
                        and not _LINE_BREAK_RE.search(text, at, outer)):
                    return False
                return crlf_wrap or (index + 3 < len(positions)
                                     and is_opener_shaped(text, positions[index + 3])
                                     and not _LINE_BREAK_RE.search(text, outer, positions[index + 3]))

            paragraphs, paragraph_starts = prepare()
            reopens = paragraph_starts.copy()
            # Each later mark at the start of a line -> where the line above starts.
            line_reopens = {}
            verse = []
            for index, at in enumerate(positions):
                if line_starts[at] and at not in paragraph_starts:
                    crlf_wrap = "\r\n" in line_starts[at]
                    if is_nested_line_term(index, crlf_wrap):
                        verse.clear()
                        continue
                    line_reopens[at] = lines[bisect_right(lines, _get_breaks_before(text, at, indents)[0]) - 1]
                    if crlf_wrap:
                        reopens.add(at)
                    if is_opener_shaped(text, at):
                        verse.append(at)
                        continue
                # Consecutive line openers after an opener and before a
                # mid-line closer keep the middle lines spoken (#2947).
                first = index - len(verse) - 1
                if (len(verse) >= 2 and first >= 0 and _is_closer_shaped(text, at)
                        and (is_opener_shaped(text, positions[first])
                             or (by_shape and first >= 2 and is_opener_shaped(text, positions[first - 2])
                                 and not _LINE_BREAK_RE.search(text, positions[first - 2], positions[first])
                                 and bool(text[positions[first] + 1:verse[0]].strip())
                                 and not _LINE_BREAK_RE.search(
                                     text, positions[first] + 1,
                                     verse[0] - len(line_starts.get(verse[0], "")))))):
                    reopens.update(verse)
                verse.clear()
            crlf = [found.start() for found in re.finditer("\r\n", text)]
            reopened = re.compile("[ \t\r\n]*" + re.escape(opener))
            stops = sorted(blank_lines + crlf)
            pairs = pair(positions, reopens, stops,
                         sorted(runs + [at for at in crlf if not reopened.match(text, at)]),
                         paragraph_starts, line_starts, reopens, line_reopens)
            if release_mixed and claimed:
                for index, (start, end) in enumerate(pairs):
                    if end in claimed and _is_mixed_reprise_close(
                            text, pairs, index, get_marks(), paragraph_starts,
                            corroborated_names):
                        # Save the two turns. Let the normal repairs and the
                        # low-high vote see exactly the original pairs.
                        split_pairs[start, pairs[index + 1][1]] = pairs[index:index + 2]
            if count_failures(pairs, positions, lambda position: 0):
                # #2507 repairs only a paragraph whose marks main cannot all
                # pair, or where an unpaired curly mark owns a straight one.
                # Reopen at line starts outside nested terms and drop owned
                # marks unless they close an earlier speech. Repair only groups of
                # paragraphs where it leaves fewer marks failing, and never
                # where it re-reads a mark of paragraphs main pairs fully.
                kept = [position for position in positions if position not in claimed]
                again = reopens | line_reopens.keys()
                # A mismatched continuation still ends at its own closer
                # even without a nested term before the speech (#2945).
                if claimed:
                    plain = [at for at in positions if at not in paragraph_starts or at in claimed]
                    ends = [end for _start, end in pairs]
                    extra_closers, continued = set(), set()
                    for damaged in claimed:
                        paragraph = bisect_right(blank_lines, damaged)
                        index = bisect_left(plain, damaged)
                        if not paragraph or not index:
                            continue
                        boundary, after = paragraphs[paragraph - 1]
                        tail = plain[index - 1]
                        if (tail >= boundary or tail in claimed or not is_opener_shaped(text, tail)
                                or _has_break_between(runs, tail, boundary)):
                            continue
                        last = bisect_left(ends, tail) - 1
                        if last >= 0 and line_starts[ends[last]]:
                            continue
                        if damaged == after and not text.startswith("”", after + 1):
                            extra_closers.add(get_marks()[bisect_right(get_marks(), damaged)])
                        elif (text.startswith("“", after) and _is_closer_shaped(text, damaged)
                              and get_marks()[bisect_left(get_marks(), damaged) - 1] == after):
                            extra_closers.add(damaged)
                            continued.add(boundary)
                    if extra_closers:
                        kept = sorted(kept + list(extra_closers))
                        runs = [at for at in runs if at not in continued]
                repaired = pair(kept, again, stops, runs, paragraph_starts, line_starts, reopens, line_reopens)
                unit, own_unit = get_unit(pairs, repaired), get_unit(pairs)
                failing = count_failures(pairs, positions, unit)
                left = count_failures(repaired, kept, unit, owned=())
                own = count_failures(pairs, positions, own_unit)
                sound = {unit(at) for at in again - reopens if not own[own_unit(at)]}
                fixed = {group for group, count in failing.items()
                         if left[group] < count and group not in sound}
                pairs = sorted(
                    [found for found in pairs if unit(found[0] - 1) not in fixed]
                    + [found for found in repaired if unit(found[0] - 1) in fixed])
            spans.extend(pairs)
        else:
            # One rule for every pair, short or long: a blank line inside it
            # must be followed by the same mark and nothing else. A long speech
            # is fine (#1533, 9 of Dorian Gray's speeches run past 2,000
            # characters), and so is a speech whose paragraphs each re-open the
            # quotation. A break followed by narration is a separate speech, so
            # a pair reaching across it has swallowed narration - and its length
            # says nothing about that, which is why no pair is exempt. A
            # rejected pair advances to the next opener, as the old bounded
            # regex did.
            def next_any_opener(search_from, opener=opener):
                candidate = text.find(opener, search_from)
                while candidate != -1 and (
                        candidate in closes or candidate in inches):
                    candidate = text.find(opener, candidate + 1)
                return candidate

            def next_opener(search_from):
                candidate = next_any_opener(search_from)
                while candidate != -1 and (candidate in shared or candidate in used_de):
                    candidate = next_any_opener(candidate + 1)
                return candidate

            def next_closer(search_from, opener=opener, closer=closer):
                """-> the next closer offset that neither opens English nor is an inch mark, or -1.

                A mark the role classifier calls an English opener (`opens`,
                populated only for `“`) is skipped. Number-preceded inch marks
                are skipped via `is_inch_mark`, which shares
                `classify_german_high_marks` for German low-high (`„…“`, #2357).
                """
                candidate = text.find(closer, search_from)
                while candidate != -1 and (
                        candidate in opens
                        or is_inch_mark(text, candidate, closer, True,
                                        opener=opener)):
                    candidate = text.find(closer, candidate + 1)
                return candidate

            position = next_opener(0)
            end, bad_breaks, unclosed = 0, None, None
            while position != -1:
                # Rejected openers can share one distant closer. Cache that
                # forward search and inspect offsets without copying every
                # remaining interior substring.
                if end <= position:
                    end = next_closer(position + 1)
                if end == -1:
                    break
                if (opener == "„" and closer == "”"
                        and _has_non_inch_high_mark(text, position + 1, end,
                                                    inches)):
                    # A `“` that the shared classifier does not call an inch
                    # mark before this `”` means the mark belongs to English
                    # or German speech, not to a Polish low-high pair. An inch
                    # mark is measurement text and never a delimiter, so it
                    # does not cancel the pair (#2463 L6).
                    position = next_opener(position + 1)
                    continue
                if bad_breaks is None:
                    bad_breaks = narration_breaks(opener)
                if position + 1 < end and _is_unbroken(bad_breaks, position, end):
                    if unclosed is None and not _has_only_reopenings(text, position, end):
                        unclosed = _get_unclosed_openers(
                            text, _get_offsets(next_any_opener),
                            _get_offsets(next_closer), bad_breaks, get_marks())
                    # An unclosed opener here always has a later opener: with
                    # none, its closer lies past a narration break.
                    if unclosed and position in unclosed and _LINE_BREAK_RE.search(
                            text, position, next_any_opener(position + 1)):
                        # No closer of its own: main's pair would run across a
                        # line into the next quotation's closer (#2507).
                        position = next_opener(position + 1)
                        continue
                    spans.append((position + 1, end))
                    if opener == "„":
                        used_de.add(position)
                    position = next_opener(end + 1)
                else:
                    position = next_opener(position + 1)
    if used_de and len(spans) >= MIN_CONVENTION_PAIRS:
        votes = list(_get_convention_pairs(spans))
        low_high = [pair for pair in votes if pair[0] - 1 in used_de]
        count = len(low_high)
        others = len(votes) - count
        if len(votes) >= MIN_CONVENTION_PAIRS and count < others:
            # A lone low-high quote in a book whose dialogue uses another mark
            # is usually a sign, foreign term or title — not speech. Surface it
            # as other speech instead of giving it a character voice.
            # Drop its nested quotes with it. Keep the raw delimiters
            # inside other speeches for get_other_speech_spans.
            def is_excluded(pair):
                index = bisect_right(low_high, pair) - 1
                return index >= 0 and pair[1] <= low_high[index][1]

            spans = [pair for pair in spans if not is_excluded(pair)]
    if split_pairs:
        # Only split a range that actually swallowed this report (#3092).
        return [part for pair in spans for part in split_pairs.get(pair, (pair,))]
    return spans
