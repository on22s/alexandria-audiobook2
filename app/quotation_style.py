"""One quotation style for each book.

Books mark speech in many ways: `‘…’`, `‚…‘`, `›…‹`, `”…”`, `『…』`. `find_quotation_style` finds the marks of the whole book
once. The reader of Step 1 then gets a copy in which they are `“…”` and the quotations inside a speech are `‘…’`, so one set
of rules reads every style. One sign stands for one sign, so each place in the copy is the same place in the book. The
model, the saved rows and the text of the book keep the marks of the book.
"""
import bisect
import difflib
import itertools
import re
from collections import Counter, defaultdict
from typing import NamedTuple

from dialogue_spans import MIN_CONVENTION_PAIRS, PAIRED
from lazy_regex import lazy_compile

# Each mark that can open a speech, with the marks that can close it. `《》` and `〈〉` hold a title or a reading aid.
STYLE_CLOSERS = {
    "“": "”\"", "‘": "’'", "„": "“”\"", "‚": "‘’'", "«": "»", "»": "«»", "‹": "›", "›": "‹›", "”": "”„“", "’": "’", '"': '"', "＂": "＂", "'": "'",
    "‟": "”", "「": "」", "『": "』", "｢": "｣", "〝": "〟〞", "﹁": "﹂", "﹃": "﹄", "″": "″"}
# The reader pairs these marks itself, so a book that uses them needs no copy.
KNOWN_STYLES = frozenset(map("".join, PAIRED))
STYLE_SHARE = 0.8
QUOTATION_STYLE_KEY = "quotation_style"  # In the params of a run, in its receipt and in its checkpoint.
_APOSTROPHES = "’'"
_ALSO_CLOSERS = "’'\"＂”″›»"  # An opener that is also a closer somewhere counts only where an opener stands.
_CLOSERS = frozenset("".join(STYLE_CLOSERS.values()))
_MARKS = frozenset("".join(STYLE_CLOSERS) + "".join(STYLE_CLOSERS.values()))
# Disjoint single-pass tokenizer for middle-row alignment (linear time; no nested or overlapping quantifiers).
_MIDDLE_MARK_TOKEN = lazy_compile(
    rf"([{re.escape(''.join(sorted(_MARKS)))}])"
    r"|([.．…⋯‥](?:[^\S\r\n]*[.．…⋯‥])*)"
    r"|([—–―‒─-](?:[^\S\r\n]*[—–―‒─-])*)"
    r"|(\S)"
)
# What can stand right before an opener: a space, a dash, a bracket, italics or another opener.
_BEFORE_OPENER = frozenset(" \t\r\n\u00a0\u202f\u2009([—–-/_*“‘\"„«‹「")
_MIDDLE_BEFORE_OPENER = _BEFORE_OPENER | frozenset("…―:：『")
_CJK = lazy_compile(r"[\u3001-\u30ff\u3400-\u9fff\uac00-\ud7a3\uff01-\uff1f]")
_PARAGRAPH = lazy_compile(r"\S(?:[^\r\n]|\r?\n(?![^\S\n]*\r?\n))*")
_PADDED_OPENER = lazy_compile(r"['’]\s[“\"]\w")  # `' "Go," he said.'`
_DIALOGUE_DASH = lazy_compile(r"[—–―]|--?\s")
_ELISION = lazy_compile(r"(?:tis|twas|twere|twill|em|er|im|is|e|cause|cos|round|bout|til|till|neath|un|n|[st]|\d\ds?)\b", re.I)


class Doubt(NamedTuple):
    """A speech whose end the marks of the book do not prove. The reply decides, but only between the readings they allow.

    It opens at `start`, and `stop` ends its paragraph. It ends at one of `ends`. With `runs_on` it can also go on into the
    next paragraph. Where the closer `is_lost`, it can end behind any punctuation mark. With `may_narrate` the mark at
    `start` can be no quotation mark. `inner` holds the quotations in the range, which count behind the end of the speech.
    """

    start: int
    stop: int
    ends: tuple
    runs_on: bool
    is_lost: bool
    may_narrate: bool
    inner: tuple


class BookMarks(NamedTuple):
    """A piece of the book, its `copy` in the American style, and the `doubts` that only the reply can settle.

    `single` is the text as the reader of single marks saw it, with `‘` or `'` for each opener.
    `joined_breaks` holds offsets of paragraph breaks inside proven multi-paragraph joined speeches (#4776).
    """

    text: str
    copy: str
    doubts: tuple = ()
    single: str = ""
    joined_breaks: tuple = ()

    def get_part(self, start, stop):
        """-> the `BookMarks` of `text[start:stop]`."""
        return BookMarks(self.text[start:stop], self.copy[start:stop], tuple(
            doubt._replace(start=doubt.start - start, stop=min(doubt.stop, stop) - start,
                           ends=tuple(at - start for at in doubt.ends if at < stop), runs_on=doubt.runs_on or doubt.stop > stop,
                           inner=tuple((first - start, last - start) for first, last in doubt.inner if last < stop))
            for doubt in self.doubts if start <= doubt.start < stop), self.single[start:stop],
            tuple(at - start for at in self.joined_breaks if start < at < stop))


def _is_opener_shaped(text, at):
    return (not at or text[at - 1] in _BEFORE_OPENER or _CJK.match(text[at - 1]) is not None) and not text[at + 1:at + 2].isspace()


def find_quotation_style(text, fewest=MIN_CONVENTION_PAIRS):
    """-> the opener and the closer of the book's speeches as one string, or "" when no style is clear.

    The first mark of each paragraph votes for the opener, and the next mark that can close it for the closer. A paragraph
    that starts with a dialogue dash votes against every style. The style needs `fewest` paragraphs and `STYLE_SHARE` of the
    votes.
    """
    votes, voters, closers, dashes = Counter(), Counter(), defaultdict(Counter), 0
    for paragraph in _PARAGRAPH.finditer(text):
        start, stop = paragraph.span()
        dashes += _DIALOGUE_DASH.match(text, start) is not None
        for at in range(start, stop):
            mark = text[at]
            if mark not in STYLE_CLOSERS or not text[at + 1:at + 2].strip("\n"):
                continue
            if mark in _ALSO_CLOSERS and not (_is_opener_shaped(text, at) or at == start and (
                    mark == "»" or _PADDED_OPENER.match(text, at))):
                continue
            if mark in _APOSTROPHES and _ELISION.match(text, at + 1):
                continue
            voters[mark] += 1
            votes[mark] += 2 if at == start else 1  # Inside a paragraph the mark can also open a term or a title.
            closer = next((text[end] for end in range(at + 1, stop) if text[end] in STYLE_CLOSERS[mark] and not (
                text[end] in _APOSTROPHES and text[end + 1:end + 2].isalnum() and not _CJK.match(text[end + 1]))), None)
            if closer:
                closers[mark][closer] += 1
            break
    if not votes:
        return ""
    opener, count = votes.most_common(1)[0]
    if voters[opener] < fewest or count < STYLE_SHARE * (sum(votes.values()) + 2 * dashes):
        return ""
    return opener + (closers[opener].most_common(1)[0][0] if closers[opener] else STYLE_CLOSERS[opener][0])


def get_book_style(text):
    """-> what a run saves about the marks of its book: the style that Step 1 reads through a copy, or ""."""
    style = find_quotation_style(text)
    return "" if style in KNOWN_STYLES else style


def is_book_style(value):
    """True for a style that `get_book_style` can give."""
    return isinstance(value, str) and len(value) == 2 and value[1] in STYLE_CLOSERS.get(value[0], "") and value not in KNOWN_STYLES


def has_style_opener(chunk, style, *, counts_elisions=True):
    """True when a chunk has a mark that opens a speech in `style`. A letter or a foreword can have other marks than its book.

    Without `counts_elisions` the apostrophe of `’tis` is no such mark. But it can be one: `’Is it late?’`
    """
    return any((style[0] not in _ALSO_CLOSERS or _is_opener_shaped(chunk, match.start())) and (
        counts_elisions or style[0] not in _APOSTROPHES or not _ELISION.match(chunk, match.end()))
        for match in re.finditer(re.escape(style[0]), chunk))


def is_apostrophe_style(style):
    """True when the closer of `style` is also the apostrophe."""
    return style[1:] in ("’", "'")


def _is_edge(text, at, step):
    """True when the space before (`step` -1) or behind (1) the mark at `at` shows that a speech opens or ends there."""
    outside, inside = text[at + step:at + step + 1], text[at - step:at - step + 1]
    return outside.isspace() and not inside.isspace() and not (
        outside in "\r\n" and _CJK.match(inside))  # A line of Chinese or Japanese text can break beside any mark.


def _get_plain_places(text, start, stop, style, is_open):
    """-> ({place: mark}, fit): the marks of a paragraph in the copy, and how many of them stand where such a mark stands."""
    (opener, closer), places, inner, fit = style, {}, None, 0
    for at in range(start, stop):
        mark = text[at]
        if mark in _APOSTROPHES and re.match(r"[^\W\d_].[^\W\d_]", text[max(at - 1, 0):at + 2]) and not (
                _CJK.match(text[at - 1]) or _CJK.match(text[at + 1])):
            continue  # The apostrophe of a Latin word in a Chinese or Japanese book: `Tom's`
        # Where one mark does both, one between a space and a word opens a speech, also when the one before lost its closer.
        if mark == opener and (opener != closer or not is_open or at > start and _is_edge(text, at, -1)):
            places[at], is_open, inner = "“", True, None
            fit += at == start or text[at - 1] in ":：" or _is_edge(text, at, -1)
        elif mark == closer:
            if places.get(at - 1) == "“":  # Two marks around nothing.
                del places[at - 1]
            else:
                places[at] = "”"
                fit += at == stop - 1 or at > start and _is_edge(text, at, 1)
            is_open, inner = False, None
        elif is_open and mark in _MARKS and mark not in _APOSTROPHES + "‘":
            places[at] = "’" if inner else "‘"
            inner = not inner
    return places, fit


def get_plain_copy(text, style, is_open=False, is_mid_sentence=False):
    """-> `text` with the marks of a `style` whose marks have no other use as `“ ”`, and the marks inside a speech as `‘ ’`.

    With `is_open` a speech goes on where `text` starts, and with `is_mid_sentence` its sentence too. Where one mark both
    opens and closes, a lost mark would turn every later speech into narration, so the paragraph itself can overrule that.
    """
    copy = list(text)
    for paragraph in _PARAGRAPH.finditer(text):
        places, fit = _get_plain_places(text, *paragraph.span(), style, is_open)
        if style[0] == style[1]:
            others, other_fit = _get_plain_places(text, *paragraph.span(), style, not is_open)
            is_closer_first = is_mid_sentence or not text[paragraph.start() + 1:paragraph.start() + 2].isalnum()
            if is_open and is_closer_first and paragraph.start() in others and [
                    mark for mark in others.values() if mark in "“”"][-1:] == ["“"]:
                other_fit -= 1  # The cut can also stand right before the closer, and then nothing stays open.
            places = others if other_fit > fit else places
        for at, mark in places.items():
            copy[at] = mark
        is_open = False
    return "".join(copy)


def _get_letter_places(rows, text):
    """-> {(row, offset): place}: where each letter or digit of the rows stands in `text`."""
    said = [(number, at, char) for number, row in enumerate(rows) for at, char in enumerate(row["text"]) if char.isalnum()]
    places = [at for at, char in enumerate(text) if char.isalnum()]
    if [char for *_, char in said] == [text[at] for at in places]:
        return {(number, at): place for (number, at, _), place in zip(said, places, strict=True)}
    words = [(match.group().casefold(), match.start()) for match in re.finditer(r"\w+", text)]
    typed = [(match.group().casefold(), number, match.start()) for number, row in enumerate(rows)
             for match in re.finditer(r"\w+", row["text"])]
    result = {}
    for first, second, size in difflib.SequenceMatcher(
            None, [word for word, _ in words], [word for word, *_ in typed], autojunk=False).get_matching_blocks():
        for (word, place), (_, number, at) in zip(words[first:first + size], typed[second:second + size], strict=True):
            result.update({(number, at + step): place + step for step in range(len(word))})
    return result


def _tokenize_middle(text, start=0, end=None):
    """-> [(kind, offset)]: linear-time spelling-folded tokens for `_get_mark_places`."""
    tokens = []
    for tok in _MIDDLE_MARK_TOKEN.finditer(text, start, len(text) if end is None else end):
        if tok.group(1):
            kind = "M"
        elif tok.group(2):
            raw = tok.group(2)
            kind = raw if raw in (".", "．") else "DOTS"
        elif tok.group(3):
            kind = "DASH"
        else:
            kind = tok.group(4)
        tokens.append((kind, tok.start()))
    return tokens


def _find_token_subseq(seq, pat, start, end, *, accept=None, last=False):
    """-> index `i` in `[start, end - len(pat)]` with `seq[i:i + len(pat)] == pat`, in O(N + M) time."""
    m = len(pat)
    if m == 0 or end - start < m:
        return None
    lps = [0] * m
    length = 0
    for idx in range(1, m):
        while length and pat[idx] != pat[length]:
            length = lps[length - 1]
        if pat[idx] == pat[length]:
            length += 1
            lps[idx] = length
    found, j = None, 0
    for idx in range(start, end):
        while j and seq[idx] != pat[j]:
            j = lps[j - 1]
        if seq[idx] == pat[j]:
            j += 1
            if j == m:
                pos = idx - m + 1
                if accept is None or accept(pos):
                    if not last:
                        return pos
                    found = pos
                j = lps[j - 1]
    return found


def _is_middle_opener(text, at):
    """True when `text[at]` sits at an opening quotation boundary rather than a closing mark."""
    ch = text[at]
    if ch not in STYLE_CLOSERS:
        return False
    if text[at + 1:at + 2].isspace() and not (ch in "«‹" or (ch in "»›" and (not at or text[at - 1].isspace()))):
        return False
    if not at:
        return True
    prev = text[at - 1]
    return prev in _MIDDLE_BEFORE_OPENER or (ch not in _ALSO_CLOSERS and prev in _MARKS) or _CJK.match(prev) is not None


def _get_closer_flags(text, toks):
    """-> [bool]: True at mark tokens that close an earlier open mark in `toks`."""
    flags, stack = [False] * len(toks), []
    for idx, (kind, at) in enumerate(toks):
        if kind != "M":
            continue
        ch = text[at]
        if stack and ch in STYLE_CLOSERS.get(stack[-1], "") and not (ch == stack[-1] and _is_edge(text, at, -1)):
            flags[idx] = True
            stack.pop()
        elif _is_middle_opener(text, at) or (
            ch in "“‘" and text[at + 1:at + 2].isspace() and (not at or text[at - 1] in _MIDDLE_BEFORE_OPENER)
        ):
            stack.append(ch)
    return flags


def _get_mark_places(rows, text, letters):
    """-> {(row, offset): place}: the mark of `text` that each quotation mark of the rows stands for."""
    result, typed, left, prev_row, row_open = {}, [], -1, None, {}

    def place_marks(right, row, row_at=None):
        marks = [at for at in range(left + 1, right) if text[at] in _MARKS]
        if len(marks) != len(typed):
            # The first ones end what was said before, and the ones before the next word open it.
            row_leading = [spot for spot in typed if spot[0] == row] if row is not None and row != prev_row else []
            if row_leading and any(spot[2] for spot in row_leading):
                ahead = row_leading
                lead_matched = False
                if marks and row_at is not None:
                    lead_toks = _tokenize_middle(text, left + 1, right)
                    lead_kinds = [kind for kind, _ in lead_toks]
                    lead_closers = _get_closer_flags(text, lead_toks)
                    lead_prefix = list(itertools.accumulate((kind == "M" for kind in lead_kinds), initial=0))
                    row_pat = [kind for kind, _ in _tokenize_middle(rows[row]["text"], 0, row_at)]
                    min_other = min(len(typed) - len(row_leading), max(0, len(marks) - len(row_leading)))
                    matched_lead = _find_token_subseq(
                        lead_kinds, row_pat, 0, len(lead_kinds),
                        accept=lambda pos: (
                            lead_prefix[pos] >= min_other
                            and (
                                row_pat[0] != "M"
                                or (not lead_closers[pos] and _is_middle_opener(text, lead_toks[pos][1]))
                            )
                        ),
                        last=True,
                    ) if row_pat else None
                    if matched_lead is not None:
                        found = [
                            lead_toks[idx][1]
                            for idx in range(matched_lead, matched_lead + len(row_pat))
                            if lead_kinds[idx] == "M"
                        ]
                        if len(found) == len(row_leading):
                            for spot, at in zip(row_leading, found, strict=True):
                                result[spot[:2]] = at
                            marks = [at for at in marks if at < found[0]]
                            lead_matched = True
                if not lead_matched:
                    ahead = row_leading[-len(marks):] if marks else []
                    for spot, at in zip(ahead, marks[-len(ahead):] if ahead else (), strict=False):
                        result[spot[:2]] = at
                    marks = marks[:len(marks) - len(ahead)]
            else:
                ahead = [spot for spot in typed if not spot[2] and spot[0] == row][-len(marks):] if marks else []
                for spot, at in zip(ahead, marks[-len(ahead):] if ahead else (), strict=False):
                    result[spot[:2]] = at
                marks = marks[:len(marks) - len(ahead)]
            trailing = [spot for spot in typed if spot[0] == prev_row and (spot[0] != row or spot[2])]
            middle = [spot for spot in typed if spot[0] != prev_row and spot[0] != row]
            if middle:
                for spot, at in zip(trailing, marks, strict=False):
                    result[spot[:2]] = at
                marks = marks[len(trailing):]
                gap_cursor = (result[trailing[-1][:2]] + 1) if trailing and trailing[-1][:2] in result else left + 1
                gap_end = marks[-1] + 1 if marks else gap_cursor
                by_row = {}
                for spot in middle:
                    by_row.setdefault(spot[0], []).append(spot)
                first_mid = (prev_row + 1) if prev_row is not None else 0
                last_mid = max(by_row)
                end_mid = max(last_mid, (row - 1) if row is not None else len(rows) - 1)
                total_mid_marks = sum(len(spots) for spots in by_row.values())
                if prev_row is not None and not trailing:
                    prev_text = rows[prev_row]["text"]
                    last_alnum = max((i for i, ch in enumerate(prev_text) if ch.isalnum()), default=-1)
                    if last_alnum >= 0:
                        probe = gap_cursor
                        for ch in prev_text[last_alnum + 1:]:
                            if ch.isspace():
                                continue
                            while probe < gap_end and text[probe].isspace() and text[probe] not in "\r\n":
                                probe += 1
                            if probe < gap_end and text[probe] == ch:
                                probe += 1
                            else:
                                probe = gap_cursor
                                break
                        gap_cursor = probe
                    open_ch = row_open.get(prev_row)
                    if (rows[prev_row].get("type") != "NARRATOR" and len(marks) > total_mid_marks
                            and marks[0] >= gap_cursor
                            and (text[marks[0]] in STYLE_CLOSERS[open_ch] if open_ch is not None else text[marks[0]] in _CLOSERS)
                            and "\n" not in text[gap_cursor:marks[0]] and not text[gap_cursor:marks[0]].strip()
                            and (marks[0] == gap_cursor or open_ch in ("«", "‹") or text[marks[0]] not in STYLE_CLOSERS)
                            and (text[marks[0] + 1].isspace() or text[marks[0] + 1] in _MARKS)):
                        gap_cursor = marks[0] + 1
                        marks = marks[1:]
                gap_toks = _tokenize_middle(text, gap_cursor, gap_end)
                gap_kinds = [kind for kind, _ in gap_toks]
                tok_is_closer = _get_closer_flags(text, gap_toks)
                prefix_marks = list(itertools.accumulate((kind == "M" for kind in gap_kinds), initial=0))
                mark_tok_pos = [idx for idx, kind in enumerate(gap_kinds) if kind == "M"]
                tok_cursor, tok_end = 0, len(gap_toks)
                if (row is not None and not ahead and tok_end > 0
                        and rows[row].get("type") != "NARRATOR"
                        and gap_kinds[tok_end - 1] == "M" and len(mark_tok_pos) > total_mid_marks
                        and not tok_is_closer[tok_end - 1]
                        and _is_middle_opener(text, gap_toks[tok_end - 1][1])
                        and "\n" not in text[gap_toks[tok_end - 1][1] + 1:right]
                        and (not (lead_tail := text[gap_toks[tok_end - 1][1] + 1:right].strip())
                             or rows[row]["text"].lstrip().startswith(lead_tail))):
                    tok_end -= 1
                    mark_tok_pos.pop()

                def is_wrapped(pos, body_len):
                    open_at = gap_toks[pos][1]
                    close_at = gap_toks[pos + body_len + 1][1]
                    return (
                        not tok_is_closer[pos]
                        and _is_middle_opener(text, open_at)
                        and text[close_at] in STYLE_CLOSERS.get(text[open_at], "")
                    )

                for r_idx in range(end_mid, last_mid, -1):
                    if len(mark_tok_pos) <= total_mid_marks:
                        break
                    # Narration never drops outer quote marks; do not trim neighbouring marks around a divider.
                    if rows[r_idx].get("type") == "NARRATOR":
                        continue
                    body = [kind for kind, _ in _tokenize_middle(rows[r_idx]["text"])]
                    if not body:
                        continue
                    body_len = len(body)
                    w_pos = _find_token_subseq(
                        gap_kinds, ["M", *body, "M"], 0, tok_end,
                        accept=lambda pos, bl=body_len: prefix_marks[pos] >= total_mid_marks and is_wrapped(pos, bl),
                        last=True,
                    )
                    if w_pos is not None:
                        tok_end = w_pos
                        mark_tok_pos = [idx for idx in mark_tok_pos if idx < tok_end]
                remaining_by_row = {}
                needed = 0
                for r_idx in range(last_mid, first_mid - 1, -1):
                    remaining_by_row[r_idx] = needed
                    needed += len(by_row.get(r_idx, ()))
                for r_idx in range(first_mid, last_mid + 1):
                    if not mark_tok_pos:
                        break
                    row_spots = by_row.get(r_idx)
                    remaining_needed = remaining_by_row[r_idx]
                    if not row_spots:
                        if len(mark_tok_pos) < remaining_needed:
                            continue
                        body = [kind for kind, _ in _tokenize_middle(rows[r_idx]["text"])]
                        if body:
                            limit = mark_tok_pos[-remaining_needed]
                            # Speech can drop its own marks; marks around a narrator divider belong to neighbours.
                            is_narrator = rows[r_idx].get("type") == "NARRATOR"
                            body_len = len(body)
                            w_pos = None if is_narrator else _find_token_subseq(
                                gap_kinds, ["M", *body, "M"], tok_cursor, limit,
                                accept=lambda pos, bl=body_len: is_wrapped(pos, bl),
                            )
                            b_limit = min(limit, w_pos + len(body) - 1) if w_pos is not None else limit
                            b_pos = _find_token_subseq(
                                gap_kinds, body, tok_cursor, b_limit,
                                accept=None if is_narrator else (
                                    lambda pos, cur=tok_cursor: (prefix_marks[pos] - prefix_marks[cur]) % 2 == 0
                                ),
                            )
                            if b_pos is not None:
                                tok_cursor = b_pos + len(body)
                                mark_tok_pos = [idx for idx in mark_tok_pos if idx >= tok_cursor]
                            elif w_pos is not None:
                                tok_cursor = w_pos + len(body) + 2
                                mark_tok_pos = [idx for idx in mark_tok_pos if idx >= tok_cursor]
                        continue
                    matched_pos = None
                    pat = []
                    if len(mark_tok_pos) >= len(row_spots) + remaining_needed:
                        search_end = mark_tok_pos[-remaining_needed] if remaining_needed else tok_end
                        pat = [kind for kind, _ in _tokenize_middle(rows[r_idx]["text"])]
                        if pat:
                            matched_pos = _find_token_subseq(gap_kinds, pat, tok_cursor, search_end)
                    if matched_pos is not None:
                        found = [gap_toks[idx][1] for idx in range(matched_pos, matched_pos + len(pat)) if gap_kinds[idx] == "M"]
                        if len(found) == len(row_spots):
                            for spot, at in zip(row_spots, found, strict=True):
                                result[spot[:2]] = at
                            tok_cursor = matched_pos + len(pat)
                            mark_tok_pos = [idx for idx in mark_tok_pos if idx >= tok_cursor]
                            continue
                    assigned = list(zip(row_spots, mark_tok_pos, strict=False))
                    for spot, tok_idx in assigned:
                        result[spot[:2]] = gap_toks[tok_idx][1]
                    if assigned:
                        tok_cursor = assigned[-1][1] + 1
                    mark_tok_pos = mark_tok_pos[len(row_spots):]
                typed.clear()
                return
            typed[:] = trailing
        result.update((spot[:2], at) for spot, at in zip(typed, marks, strict=False))
        typed.clear()

    for number, row in enumerate(rows):
        for at, char in enumerate(row["text"]):
            place = letters.get((number, at))
            if place is not None:
                if typed:
                    place_marks(place, number, at)
                if number not in row_open:
                    line_floor = max(left, text.rfind("\n", left + 1, place))
                    open_at = next((m for m in range(place - 1, line_floor, -1) if text[m] in _MARKS), None)
                    if open_at is not None and _is_middle_opener(text, open_at):
                        while open_at > line_floor + 1:
                            prev_m = open_at - 1
                            while prev_m > line_floor and text[prev_m].isspace():
                                prev_m -= 1
                            if (
                                prev_m > line_floor
                                and text[prev_m] in _MARKS
                                and text[prev_m] not in _ALSO_CLOSERS
                                and _is_middle_opener(text, prev_m)
                            ):
                                open_at = prev_m
                            else:
                                break
                        row_open[number] = text[open_at]
                    else:
                        row_open[number] = None
                left, prev_row = place, number
            elif char in _MARKS:
                typed.append((number, at, bool(row["text"][:at].strip()) and not row["text"][at + 1:at + 2].isalnum()))
    if typed:
        place_marks(len(text), None)
    return result


def respell_marks(rows, text, *, places=None):
    """-> `rows` with each quotation mark as `text` has it, a string or a list with what stands for each of its signs."""
    if not rows or not any(char in _MARKS for row in rows for char in row["text"]):
        return rows
    places = _get_mark_places(rows, text, _get_letter_places(rows, text)) if places is None else places
    signs = [list(row["text"]) for row in rows]
    for (number, at), place in places.items():
        signs[number][at] = text[place]
    return [row if row["text"] == said else {**row, "text": said} for row, said in zip(rows, map("".join, signs), strict=True)]


class _Word(NamedTuple):
    start: int
    stop: int
    row: int
    is_spoken: bool


def _get_chosen_end(doubt, text, words, kept):
    """-> (end, row): where the reply ends the speech of `doubt`, or None and the first row that the marks do not allow.

    The end is the place of the mark, or of the last sign before a lost closer. `doubt.stop` stands for the end of the
    paragraph, and `doubt.start` for "no speech". `kept` maps the place of each mark that the reply kept to its row.
    """
    def check(end):
        wrong = next((word.row for word in words if word.start > end and word.is_spoken and not any(
            first < word.start < last for first, last in doubt.inner)), None)
        return (end, None) if wrong is None else (None, wrong)

    def check_lost(stop, row):
        end = next(at for at in range(stop - 1, -1, -1) if not text[at].isspace())
        if (not doubt.is_lost or text[end].isalnum() or text[end] in _APOSTROPHES and text[end - 1].isalnum()
                or any(first < end < last and text[first] not in "‘'" for first, last in doubt.inner)):
            return None, row
        return check(end)

    if not words[0].is_spoken:
        return check(doubt.start) if doubt.may_narrate and doubt.start in kept else (None, words[0].row)
    is_marked, openers, before = doubt.start in kept, {start for start, _ in doubt.inner}, words[0]
    if doubt.is_lost and any(at in openers and at not in kept for at in range(doubt.start, before.start)):
        return check(doubt.start)  # The first words belong to the quotation inside.
    for word in [*words[1:], None]:
        is_next_row = word is None or word.row != before.row
        for at in range(before.stop, word.start if word else doubt.stop):
            if at in doubt.ends:
                if at not in kept or is_marked and is_next_row and (word or not doubt.runs_on):
                    return check(at)
            elif at not in kept and word:
                if at in openers and doubt.is_lost and (is_next_row or text[at] in "‘'"):
                    return check_lost(at, word.row)
                if text[at] in "‘'" and is_next_row and text[at - 1].isspace():
                    return None, word.row
        if word is None:
            return doubt.stop, None
        if not word.is_spoken:
            return check_lost(next((at for at in range(before.stop, word.start) if at in openers and kept[at] == word.row), word.start), word.row)
        before = word


def _settle_doubt(doubt, text, copy, words, kept, following):
    """Write the end that the reply gives the speech of `doubt` into `copy`, a list. -> the first row that is wrong, or None.

    `following` is the first word behind the paragraph.
    """
    if not words:
        return None
    end, wrong = _get_chosen_end(doubt, text, words, kept)
    if end is None:
        return wrong
    for at in doubt.ends:
        copy[at] = text[at]
    if end == doubt.start:
        copy[end] = "'" if text[end] == "'" else "’"
    elif end in doubt.ends:
        copy[end] = "”"
    elif end < doubt.stop:
        # The closer takes the place of the space behind the sign, so the places in the copy stay the same.
        copy[end + 1] = "”" if text[end + 1] == " " else "”" + text[end + 1]
    elif not doubt.runs_on or following and not following.is_spoken:
        copy[len(text[:doubt.stop].rstrip()) - 1] += "”"
    for start, last in doubt.inner:
        if start > end:
            copy[start], copy[last] = ("“", "”") if text[start] in "‘'" else (text[start], text[last])
    return None


def _strip_outer_marks(row):
    """-> `row` without the `“` or `”` that a speech kept at its edge (#3786)."""
    text = row["text"].strip()
    body = text.removeprefix("“").removesuffix("”").strip()
    if row.get("type") != "SPOKEN" or body == text or not any(map(str.isalnum, body)) and text[0] + text[-1] == "“”":
        return row  # The check compares the marks of a whole pause.
    return {**row, "text": body}


def _drop_added_closer(row, number, places, starts):
    """-> `row` without the closer that the reply gave a speech whose own closer the book lost.

    `starts` are the places where the doubtful speeches of the chunk open.
    """
    text = row["text"].rstrip()
    if (row.get("type") == "SPOKEN" and len(text) > 1 and text[-1] in _MARKS and (number, len(text) - 1) not in places
            and places.get((number, len(text) - len(text.lstrip()))) in starts):
        return {**row, "text": text[:-1]}
    return row


def _get_reply_reading_with_breaks(marks, rows):
    """-> (copy, rows, wrong, joined_breaks) with `marks.joined_breaks` remapped across any inserted closers."""
    if not isinstance(rows, list) or not all(isinstance(row, dict) and isinstance(row.get("text"), str) for row in rows):
        return marks.copy, rows, None, marks.joined_breaks
    copy, wrong = list(marks.copy), None
    letters = _get_letter_places(rows, marks.text)
    places = _get_mark_places(rows, marks.text, letters)
    if marks.doubts:
        words = sorted(
            _Word(place, place + len(match.group()), number, row.get("type") == "SPOKEN") for number, row in enumerate(rows)
            for match in re.finditer(r"[^\W_]+", row["text"]) for place in [letters.get((number, match.start()))] if place is not None)
        kept = {place: row for (row, _), place in places.items()}
        for doubt in marks.doubts:
            first, stop = (bisect.bisect(words, (at,)) for at in (doubt.start, doubt.stop))
            found = _settle_doubt(doubt, marks.single, copy, words[first:stop], kept, words[stop] if stop < len(words) else None)
            wrong = found if wrong is None else wrong
        if wrong is None and "“" not in copy:
            wrong = next((word.row for word in words if word.is_spoken), None)
        starts = {doubt.start for doubt in marks.doubts}
        rows = [_drop_added_closer(row, number, places, starts) for number, row in enumerate(rows)]
    rows, last = respell_marks(rows, copy, places=places), len("".join(copy).rstrip()) - 1
    if rows and copy[last:last + 1] == ["“"]:
        # The chunk ends behind an opener. The words of that speech are in the next chunk, so a reply needs no mark for it.
        copy[last] = " "
        rows = [*rows[:-1], {**rows[-1], "text": rows[-1]["text"].rstrip().removesuffix("“")}]
    if marks.joined_breaks and marks.doubts:
        offsets = list(itertools.accumulate(map(len, copy), initial=0))
        joined_breaks = tuple(offsets[at] for at in marks.joined_breaks if at < len(copy))
    else:
        joined_breaks = marks.joined_breaks
    return "".join(copy), rows if wrong is not None else [_strip_outer_marks(row) for row in rows], wrong, joined_breaks


def get_reply_reading(marks, rows):
    """-> (copy, rows, wrong): `marks.copy` with the ends that the reply gives the doubtful speeches, and the reply in its marks.

    A speech row of the result has no outer marks. `wrong` is the first row that ends such a speech where the marks of the
    book do not allow it, or None.
    """
    return _get_reply_reading_with_breaks(marks, rows)[:3]


def get_saved_reading(chunks, marks, rows, counts=None):
    """-> (copies, rows): the saved `rows` of `chunks` in the marks of the copies. A chunk that needs no copy has none.

    None if a speech ends where the marks of the book do not allow it. `counts` holds the number of rows for each chunk.
    Without it the letters tell where the rows of a chunk end.
    """
    if any(not isinstance(row, dict) or not isinstance(row.get("text"), str) for row in rows):
        return None
    letters = list(itertools.accumulate((sum(map(str.isalnum, row["text"])) for row in rows), initial=0))
    copies, result, start = [], [], 0
    for index, (chunk, found) in enumerate(zip(chunks, marks, strict=True)):
        if counts is not None:
            stop = start + counts[index]
        elif index == len(marks) - 1:
            stop = len(rows)
        else:
            goal = letters[start] + sum(map(str.isalnum, chunk))
            stop = bisect.bisect_left(letters, goal, start)
            if stop > len(rows) or stop > start and goal - letters[stop - 1] < letters[stop] - goal:
                stop -= 1
        copy, read, wrong, joined_breaks = (
            _get_reply_reading_with_breaks(found, rows[start:stop]) if found else (None, rows[start:stop], None, ()))
        if wrong is not None:
            return None
        copies.append(copy and BookMarks(copy, copy, joined_breaks=joined_breaks))
        result += read
        start = stop
    return copies, result
