"""Decide what the narrator voices when the source contains unspeakable marks.

The script keeps the source's characters for fidelity; this module decides what
actually reaches TTS. Split by class because the classes need different
handling: a scene break is a pause, an arrow is a word, a music note is a
delivery cue, and a pictographic kana needs a human.

Sizing comes from a scan of 4,195 novels: scene breaks are 105,897 occurrences
against 17,115 for verbalization, and U+2500 alone outweighs every other symbol
combined. See docs/superpowers/specs/2026-07-25-unspeakable-passthrough-design.md.
"""

import re
import unicodedata

SPEECH_BREAKS = "•·▪◦‣∙■□◆●▲─━―◇○█△▫✧❄*_"
SPEECH_WORDS = {
    "©": "copyright", "®": "registered trademark", "™": "trademark",
    "&": "and", "@": "at", "%": "percent", "°": "degrees",
    "№": "number", "§": "section", "†": "", "‡": "",
}

# Symbols with a genuine spoken form. Kept apart from SPEECH_WORDS because
# these are swept up by the catch-all below if they are not named here, and
# the distinction matters: a named symbol is spoken, an unnamed one is
# dropped. Goal 5.1.
VERBALIZED_SYMBOLS = {
    "∞": "infinity", "→": "right arrow", "←": "left arrow", "≈": "approximately",
    "↑": "up arrow", "↓": "down arrow", "★": "star", "☆": "star", "♥": "heart",
    "≠": "not equal to", "≤": "at most", "≥": "at least",
    "±": "plus or minus", "×": "times", "÷": "divided by",
    "√": "the square root of", "∑": "the sum of", "µ": "micro",
}

# Shared with source chunk classification. Maintain renderings only here;
# chunk splitting and direct TTS must not independently choose the words.
SPOKEN_SYMBOLS = {**SPEECH_WORDS, **VERBALIZED_SYMBOLS}

def get_spoken_symbol(char):
    """Return the shared rendering, including deliberate silence, or None."""
    return SPOKEN_SYMBOLS.get(char)


def get_spoken_word_text(word):
    """Keep a symbol's known rendering separate from adjacent source words."""
    return f" {word} " if word else " "


def get_spoken_text_spacing(text):
    """Return speech text and the count of spaces removed before punctuation."""
    return re.subn(r"(?<![ \t])[ \t]+(?=[,;:.!?])", "", text)


# Quotation marks that close speech in one language and open it in another, as in
# „Ja.“ ‚Ja.‘ »Ja.« ›Ja.‹ ‹Oui.› (#3905).
TWO_WAY_QUOTES = '“‘«‹›'


def has_trailing_punctuation(text, marks, also_closing=''):
    """Recognize a final mark inside supported closing marks and whitespace."""
    end = len(text)
    while end and (text[end - 1] in '\"\'”’»」』)）]】' or text[end - 1] in also_closing
                   or text[end - 1].isspace()):
        end -= 1
    return bool(end) and text[end - 1] in marks


def is_sentence_terminated(text, also_closing=''):
    """Recognize a sentence end inside supported closing marks and whitespace.

    `project` cuts a book into lines with it. There `TWO_WAY_QUOTES` do not count: a line
    that is cut in another place loses its finished audio.
    """
    return has_trailing_punctuation(text, '.!?。！？', also_closing)


_CJK_CLOSING_BRACKETS = "」』】"
_CJK_LETTER_NAMES = (
    "HIRAGANA LETTER ", "KATAKANA LETTER ", "HALFWIDTH KATAKANA LETTER ",
    "CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-",
)


def has_cjk_closing_bracket(text):
    """Recognize CJK text ending in a Japanese closing bracket without a period.

    Standard Japanese light-novel punctuation omits ``。`` before ``」``, ``』``,
    or ``】``. Pure Latin/ASCII text in those brackets still takes a terminal
    period, and ``is_sentence_terminated`` stays unchanged for line splitting.
    """
    trimmed = text.rstrip()
    return (bool(trimmed) and trimmed[-1] in _CJK_CLOSING_BRACKETS
            and any(unicodedata.name(char, "").startswith(_CJK_LETTER_NAMES)
                    for char in trimmed))


UNSPEAKABLE_CATEGORIES = frozenset({"So", "Sm", "Sk", "Co", "Cn", "Cs", "Cc"})
REPLACEMENT_CHARACTER = "�"


def is_unspeakable_character(char):
    """Classify unknown glyphs consistently, preserving whitespace and currency."""
    return char == REPLACEMENT_CHARACTER or (
        not char.isspace() and unicodedata.category(char) in UNSPEAKABLE_CATEGORIES)


# Scene / section breaks: silence, never speech. Ordered by measured frequency.
SCENE_BREAK_CHARS = frozenset(SPEECH_BREAKS.replace("*", "").replace("_", ""))

# The same renderings reach chunk preparation and direct TTS.
VERBALIZE = SPOKEN_SYMBOLS

# Delivery cues, NOT words. A music note is deliberately absent from VERBALIZE:
# it usually brackets sung dialogue, and "music note la la la music note" is
# worse than leaving it in place.
ELONGATION_CHARS = frozenset("~～")
# Between two numbers it draws out no word: "3~5 days", "$3~$5", "3%~5%",
# and spaced "3 ~ 5 days" are ranges rather than drawn-out cues (#4441, #4654).
_RANGE_HSPACE = frozenset(
    " \t\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
)
_RANGE_HSPACE_CLASS = r"[ \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
_RANGE_TILDE_RUN_RE = re.compile(rf"[{''.join(sorted(ELONGATION_CHARS))}]+")
_RANGE_CURRENCY_PREFIX_RE = re.compile(r"(?:CAD|US|CA|AU|HK|NZ|SG|NT|MX|[CASR])\$")
_RANGE_UNIT_TAIL_RE = re.compile(
    r"(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
    r"(?:" + _RANGE_HSPACE_CLASS + r"+(?:(?P<word>percent|degrees)\b|(?P<sym_ws>[%°]))|(?P<sym>[%°]))"
)
MUSIC_CHARS = frozenset("♪♫")

# Appended to an entry's existing instruct when a cue is removed from the text,
# so the signal survives instead of being silently deleted.
ELONGATION_HINT = "Drawn-out, elongated delivery."
SUNG_HINT = "Sung rather than spoken."
SET_APART_HINT = "Set apart from the surrounding narration - a distinct voice."

# Angle brackets wrap a span that is delivered differently: a precognition
# vision in seriesa16 ("<I heard the bell of a ship.>"), a public
# announcement elsewhere in the library ("<The north gate closes at
# nine...>"). The brackets themselves are never spoken. Requires real content
# between them so a stray comparison or an emoticon is not mistaken for a span.
_BRACKETED_SPAN = re.compile(r"<([^<>]{4,300})>")

# Publishers use a run of repeated emoji as a section divider, exactly like a
# row of box-drawing characters: "...sinking into a murky swamp. 🐉 🐉 🐉 Her
# memories of the next few days were a blur." Across the library these are
# decorative separators rather than content, so they become scene breaks. A run
# is required: a lone emoji mid-sentence may carry meaning and is reported for
# review instead of guessed at.
_EMOJI = r"[\U0001F300-\U0001FAFF\u2728\u2727\u2605\u2606]"
_EMOJI_RUN = re.compile(rf"(?:{_EMOJI}\s*){{2,}}")

# Folding a run to one scene-break glyph reuses the existing pause handling
# rather than adding a second path for the same idea.
SCENE_BREAK_MARKER = "\u25a0"

_KANA_START, _KANA_END = "぀", "ヿ"


def is_kana(char):
    return isinstance(char, str) and len(char) == 1 and _KANA_START <= char <= _KANA_END


def is_pictographic_kana(char, neighbours):
    """Whether a kana is used as a picture rather than as language.

    Detects the manga convention where a kana describes a shape, as in
    "her mouth へ". A lone kana with no kana neighbours is a drawing; kana
    among kana is Japanese text.
    """
    if not is_kana(char):
        return False
    return not any(is_kana(c) for c in neighbours)


def classify(char):
    """Return scene_break, verbalize, elongation, music, review, or speakable."""
    if not isinstance(char, str) or len(char) != 1:
        raise ValueError("classify expects exactly one character")
    if char in SCENE_BREAK_CHARS:
        return "scene_break"
    if get_spoken_symbol(char) is not None:
        return "verbalize"
    if char in ELONGATION_CHARS:
        return "elongation"
    if char in MUSIC_CHARS:
        return "music"
    if is_unspeakable_character(char):
        return "review"
    return "speakable"


# Paired ASCII markdown strikethrough (``~~text~~``). Opening ``~~`` must not
# follow a word character or precede whitespace/tilde so paired Japanese or
# English elongations (``あ~~もう~~!``, ``No~~ Wait~~``) are preserved. Fullwidth
# ``～`` (U+FF5E) and wave dash ``〜`` (U+301C) are never treated as strikethrough.
_STRIKETHROUGH_RE = re.compile(
    r"(?<![\w~])~~(?![\s~])(?:(?!~~)[^\n])+?(?<![\s~])~~(?!~)"
)
_STRIKETHROUGH_OPENERS = frozenset("「『【([{“‘«\"")
_STRIKETHROUGH_CLOSERS = frozenset(",.;:!?)]}」』】”’»\"")


def _is_backslash_escaped(text, offset):
    start = offset
    while start and text[start - 1] == "\\":
        start -= 1
    return (offset - start) % 2 == 1


def strip_strikethrough(text):
    """Drop paired ASCII markdown strikethrough spans and tidy splice spacing."""
    if "~~" not in text:
        return text
    parts = []
    cursor = 0
    for match in _STRIKETHROUGH_RE.finditer(text):
        if (_is_backslash_escaped(text, match.start())
                or _is_backslash_escaped(text, match.end() - 2)):
            continue
        chunk = text[cursor:match.start()]
        if chunk:
            parts.append(chunk)
        end = match.end()
        left_ch = parts[-1][-1] if parts else ""
        right_ch = text[end] if end < len(text) else ""
        left_ws = left_ch in " \t"
        right_ws = right_ch in " \t"
        if left_ws and (not right_ch or right_ch == "\n" or right_ch in _STRIKETHROUGH_CLOSERS):
            while parts:
                trimmed = parts[-1].rstrip(" \t")
                if trimmed:
                    parts[-1] = trimmed
                    break
                parts.pop()
        elif right_ws and (left_ws or not left_ch or left_ch == "\n" or left_ch in _STRIKETHROUGH_OPENERS):
            while end < len(text) and text[end] in " \t":
                end += 1
        cursor = end
    tail = text[cursor:]
    if tail:
        parts.append(tail)
    return "".join(parts)


def _classify_range_tilde_left(text, left_end):
    """Return left-endpoint kind for a candidate range tilde, or None."""
    if left_end <= 0:
        return None
    prev = text[left_end - 1]
    if prev.isdecimal():
        return "digit"
    if prev in ("%", "°"):
        num_end = left_end - 1
        while num_end > 0 and text[num_end - 1] in _RANGE_HSPACE:
            num_end -= 1
        if num_end > 0 and text[num_end - 1].isdecimal():
            return "percent" if prev == "%" else "degrees"
    if prev == "％" and left_end >= 2 and text[left_end - 2].isdecimal():
        return "fullwidth_percent"
    if unicodedata.category(prev) == "Sc" and left_end >= 2 and text[left_end - 2].isdecimal():
        return "postfix_currency"
    # orsted_chunk_builder verbalizes '%'/'°' before extract_delivery_cues runs.
    for unit in ("percent", "degrees"):
        unit_start = left_end - len(unit)
        if unit_start > 0 and text[unit_start:left_end] == unit:
            num_end = unit_start
            while num_end > 0 and text[num_end - 1] in _RANGE_HSPACE:
                num_end -= 1
            if num_end < unit_start and num_end > 0 and text[num_end - 1].isdecimal():
                return unit
    return None


def _is_keycap_digit(text, pos):
    nxt = pos + 1
    if nxt < len(text) and text[nxt] in "\ufe0e\ufe0f":
        nxt += 1
    return nxt < len(text) and text[nxt] == "\u20e3"


def has_numeric_decimal_at(text, pos):
    """True when ``text[pos:]`` opens an ordinary decimal digit or ``.digit`` (not a keycap emoji)."""
    if pos >= len(text):
        return False
    if text[pos].isdecimal():
        return not _is_keycap_digit(text, pos)
    return (
        text[pos] == "."
        and pos + 1 < len(text)
        and text[pos + 1].isdecimal()
        and not _is_keycap_digit(text, pos + 1)
    )


def has_currency_number_at(text, pos):
    """True when ``text[pos:]`` opens a currency symbol or supported code+``$`` before a number."""
    if pos >= len(text):
        return False
    code = _RANGE_CURRENCY_PREFIX_RE.match(text, pos)
    if code is not None:
        return has_numeric_decimal_at(text, code.end())
    if unicodedata.category(text[pos]) == "Sc":
        return has_numeric_decimal_at(text, pos + 1)
    return False


def _is_range_tilde_right(text, right_start, left_kind):
    """Whether ``text[right_start:]`` opens a valid right endpoint for ``left_kind``."""
    if right_start >= len(text):
        return False
    if text[right_start] in "-\u2212":
        right_start += 1
        if right_start >= len(text):
            return False
    if left_kind in ("percent", "degrees"):
        if not has_numeric_decimal_at(text, right_start):
            return False
        tail = _RANGE_UNIT_TAIL_RE.match(text, right_start)
        if tail is None:
            return False
        sym = tail.group("sym") or tail.group("sym_ws")
        right_unit = ("percent" if sym == "%" else "degrees") if sym else tail.group("word")
        return right_unit == left_kind
    if has_numeric_decimal_at(text, right_start):
        return True
    if left_kind != "digit":
        return False
    return has_currency_number_at(text, right_start)


def _replace_range_tildes(text):
    """Replace tilde runs acting as numeric, currency, or unit range separators."""
    if not any(char in ELONGATION_CHARS for char in text):
        return text
    parts = []
    cursor = 0
    changed = False
    for match in _RANGE_TILDE_RUN_RE.finditer(text):
        start, end = match.span()
        if start < cursor:
            continue
        left_end = start
        while left_end > cursor and text[left_end - 1] in _RANGE_HSPACE:
            left_end -= 1
        left_kind = _classify_range_tilde_left(text, left_end)
        if left_kind is None:
            continue
        right_start = end
        while right_start < len(text) and text[right_start] in _RANGE_HSPACE:
            right_start += 1
        if not _is_range_tilde_right(text, right_start, left_kind):
            continue
        right_signed = text[right_start] in "-\u2212"
        parts.append(text[cursor:left_end])
        parts.append(" - " if left_kind in ("percent", "degrees") or right_signed else "-")
        cursor = right_start
        changed = True
    if not changed:
        return text
    parts.append(text[cursor:])
    return "".join(parts)


def has_number_range_tilde(text):
    """Whether text has a tilde range that keep_number_ranges=True turns into a hyphen."""
    return _replace_range_tildes(text) != text


def extract_delivery_cues(text, *, strip_struck_text=True, keep_number_ranges=True):
    """Strip delivery cues from text, returning (text, instruct_hints).

    Bracketing music notes mark sung dialogue and become a hint. A lone
    mid-sentence note has no safe interpretation, so it is left in place and
    reported for review rather than guessed at. Paired ASCII markdown
    strikethrough (``~~text~~``) is dropped without emitting an elongation hint.
    A tilde between numbers (including currency, percent, and spaced forms)
    becomes a hyphen, also without a hint. Takes from before #4441 say "35"
    for "3~5", which keep_number_ranges=False still reads.
    """
    hints = []
    stripped = text.strip()
    if (len(stripped) > 1 and stripped[0] in MUSIC_CHARS
            and stripped[-1] in MUSIC_CHARS):
        text = stripped.strip("".join(MUSIC_CHARS)).strip()
        hints.append(SUNG_HINT)
    if strip_struck_text:
        text = strip_strikethrough(text)
    if keep_number_ranges:
        text = _replace_range_tildes(text)
    if any(char in ELONGATION_CHARS for char in text):
        text = "".join(c for c in text if c not in ELONGATION_CHARS)
        hints.append(ELONGATION_HINT)
    return text, hints


def split_bracketed_spans(text):
    """Split text into (fragment, is_set_apart) parts on angle-bracketed spans.

    The bracketed content is a different delivery mode rather than words to
    read aloud, and it usually sits mid-paragraph, so it has to become its own
    part to carry its own instruct. Text with no complete bracket pair comes
    back as a single plain part.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    parts, cursor = [], 0
    for match in _BRACKETED_SPAN.finditer(text):
        lead = text[cursor:match.start()].strip()
        if lead:
            parts.append((lead, False))
        inner = match.group(1).strip()
        if inner:
            parts.append((inner, True))
        cursor = match.end()
    trailing = text[cursor:].strip()
    if trailing or not parts:
        parts.append((trailing or text.strip(), False))
    return parts


def strip_emoji_dividers(text):
    """Replace runs of decorative emoji with a scene-break marker.

    Returns (text, runs_replaced). A lone emoji is left untouched: it may carry
    meaning, and reporting it for review beats guessing at it.
    """
    return _EMOJI_RUN.subn(SCENE_BREAK_MARKER, text)


# Marks that belong to the text before them (see get_marks_end).
WIDE_STOP_MARKS = "。．，、；：！？"
STOP_MARKS = ".,;:!?…" + WIDE_STOP_MARKS
CLOSING_MARKS = r"”’»)\]}）」』】》"
# Right after the text, a stop or a closing mark. `"` and German `“` can open too, unless the word ends there.
ATTACHED_MARKS_RE = re.compile(rf"""(?<=\S)(?:[{STOP_MARKS}{CLOSING_MARKS}]|["'“‘«](?!\S))+""")
# After a space, as in French "Va !" or ". . .and", but not the dots of "...and" or ".5". A wide mark never opens a text.
SPACED_MARKS_RE = re.compile(rf"""(?:\s*[{STOP_MARKS}][{CLOSING_MARKS}"'“‘«]*)+(?:(?!\S)|(?<=\.\s\.\s\.))
                                 |(?:\s*[{WIDE_STOP_MARKS}][{CLOSING_MARKS}]*)+""", re.VERBOSE)
ELLIPSIS_RE = re.compile(r"\s*(?:…+|\.\.+)")
FINISHED_SENTENCE_RE = re.compile(rf"""[.!?…。！？][{CLOSING_MARKS}"'“‘«]*\s*$""")


def get_marks_end(text, cut):
    """Return the end of the marks after ``cut`` that belong to the text before it, or ``cut``."""
    attached = ATTACHED_MARKS_RE.match(text, cut)
    if attached:
        return attached.end()
    spaced = SPACED_MARKS_RE.match(text, cut)
    # "He left. … She stayed." An ellipsis after a finished sentence opens the next one.
    if spaced and not (ELLIPSIS_RE.fullmatch(spaced[0]) and FINISHED_SENTENCE_RE.search(text[:cut])):
        return spaced.end()
    return cut


# Books write the usual dash with these signs too: "It was─a lamp", "“No──” she said." (#3768).
DASH_SIGNS = "─━―"
_DASH_RE = re.compile(f"[{DASH_SIGNS}]+")
_SIGN = "[" + re.escape(SPEECH_BREAKS.replace("*", "").replace("_", "")) + "]"
_SCENE_BREAK_RE = re.compile(rf"(?:(?<!\s)\s+)?(?:{_SIGN}+|(?<![\w*_])[*_]+(?![\w*_]))\s*")
# The same signs and emoji rows, but a run like "* * *" as a whole, with the spaces before it.
# The spaces after it are only read.
_ROW = rf"(?:{_EMOJI}(?:\s*{_EMOJI})+|{_SIGN})"
_SIGN_RUN_RE = re.compile(rf"((?:(?<!\s)\s+)?)({_ROW}(?:\s*{_ROW})*"
                          r"|(?<![\w*_])[*_]+(?:\s+[*_]+)*(?![\w*_]))(?=(\s*))")
_CONTEXT_CHARS = 64
# Outside the dashes of "──No──", these marks belong to speech. Inside them, a comma does.
_SPEECH_MARKS = STOP_MARKS + "\"'“”‘’«»„‚‹›「」『』"
_COMMA_RE = re.compile("[,;!?…，、；。！？]")
_NUMERALS = r"\d〇零一二三四五六七八九十百千两兩"
_NUMBER_RE = re.compile(rf"\d|第[{_NUMERALS}]")
# "3.", "III.", "Chapter 3." and "第三章。" are titles. "Not I." and "第二天他就走了。" are speech.
_NUMBERED_TITLE_RE = re.compile(rf"(?:(?:[^\W\d_]+\s+)?(?:\d+|[IVXLC]{{2,}}|第[{_NUMERALS}]+\w)|[IVXLC])[.。]")
_EMOJI_PAIR_RE = re.compile(_EMOJI * 2)
_OPENED_TEXT_RE = re.compile(r"[^\w\s]*[^\W_]")
# What sets a star or an underscore off from the text: a space, a sign, or a bracket around it alone, as in "* 3 *",
# "~*~Emma~*~" and "[*] 3 [*]". In "*“Emma!”*" and "_— Emma!_" nothing does on both sides, so they are italics.
# The ranges hold arrows, "⏳" and drawn signs such as "═", "♥", "❖" and "⭐", but no music note: "*♪ La la! ♪*" is a song.
# U+FE0F after a sign draws it in color, as in "⚔️" (#3880).
_FRAME_SIGN = (r"(?:[-~～〜=+:|\u2190-\u21FF\u231A\u231B\u23E9-\u23FA\u2500-\u2668\u2670-\u27BF\u2B00-\u2BFF]"
               rf"|{_EMOJI}|{_SIGN})[\uFE0E\uFE0F]?")
_FRAME_START_RE = re.compile(rf"\.*(?:{_FRAME_SIGN})|[)\]}}>】]|[—–]*\s")
_FRAME_END_RE = re.compile(rf"(?:(?:{_FRAME_SIGN})\.*|[(\[{{<【]|\s[—–]*)$")
# Italics have none of these at both ends: "*.*" and "* *", "°*°", "****". But "*“_Emma!_”*" and "(*(Emma!)*)" are italics.
_ENCLOSING = "\"'“”‘’«»„‚‹›「」『』" + r"()\[\]{}<>（）［］【】《》〈〉"
_ORNAMENT_RE = re.compile(rf"[*_][^\w*_{_ENCLOSING}]+[*_]|([^\w\s*_{_ENCLOSING}])[*_]+\1|([*_])\2{{3}}")


def _is_dash_run(run):
    return not _DASH_RE.sub("", run[2]).strip()


def _get_title_dashes(line):
    """Return where the two runs of dashes around a title start, or nothing: "─ 3 ─", "──Prologue──".

    Speech between dashes ends like a sentence. Without a number, a dash inside
    the text shows speech too, and so does a comma if only one or two signs
    touch it: "──Wait, he said──", but "──London, 1932──" and "── Rome, Italy ──".
    """
    runs = [run for run in _SIGN_RUN_RE.finditer(line) if _is_dash_run(run)]
    if len(runs) < 2:
        return ()
    first, last = runs[0], runs[-1]
    around, title = line[:first.start(2)] + line[last.end(2):], line[first.end(2):last.start(2)]
    if (any(char.isalnum() or char in _SPEECH_MARKS for char in around)
            or FINISHED_SENTENCE_RE.search(title) and not _NUMBERED_TITLE_RE.fullmatch(title.strip())):
        return ()
    is_set_off = all(space or len(run[2]) > 2 for run, space in ((first, first[3]), (last, last[1])))
    if (_DASH_RE.search(title) or not is_set_off and _COMMA_RE.search(title)) and not _NUMBER_RE.search(title):
        return ()
    return first.start(2), last.start(2)


def _get_title_signs(line):
    """Return where the runs in the frame of a title start, or nothing: "[◆ The Gate ◆]", "~*~ 3 ~*~", "─*─ 3 ─*─"."""
    every_run = list(_SIGN_RUN_RE.finditer(line))
    runs = [run for run in every_run if not _is_dash_run(run)]
    if len(runs) < 2:
        return ()
    first, last = runs[0], runs[-1]
    around, title = line[:first.start(2)] + line[last.end(2):], line[first.end(2):last.start(2)]
    if any(char.isalnum() or char in _SPEECH_MARKS for char in around):
        return ()
    letters = [index for index, char in enumerate(line) if char.isalnum()]
    is_set_off = all(map(_ORNAMENT_RE.search, (line[:letters[0]], line[letters[-1] + 1:])))
    if not is_set_off and (first[2][-1] in "*_" and not _FRAME_START_RE.match(title)
                           or last[2][0] in "*_" and not _FRAME_END_RE.search(title)):
        return ()
    return tuple(run.start(2) for run in every_run if not letters[0] < run.start(2) < letters[-1])


def _has_opener(line, marks, end):
    """Whether the last ``marks`` before ``end`` open a text, as in "***Stop"."""
    start = line.rfind(marks, 0, end)
    return start >= 0 and bool(_OPENED_TEXT_RE.match(line, start + len(marks)))


# Everything from here to `_get_sign_reading` came after #3768. A book that was saved before it keeps its layout and its
# audio, so `get_inline_sign_text` can leave these rules out. This names that reading, beside True and False.
# If you change these rules after a release, add a reading for the rules as they are now. Otherwise the books that they
# cut lose their layout.
SIGNS_OF_3768 = "3768"

# "○" as a zero (#3831). After one sign the text goes on in any way, as in "三○公里". Two signs can also hide a name, as
# in "第一○○中学", so a number, a unit or nothing follows them. After "十" only a digit shows a zero: "百○三", but "二十○个".
_ZERO_RE = re.compile(
    r"(?<=[〇零一二三四五六七八九])(?:○(?!○)|○+(?=[〇零一二三四五六七八九十百千万萬億年号號番室回話话章节節条條页頁月日時时分秒"
    r"円元块塊歳岁代階层層度世人名个個本冊册米公里斤克吨多餘余幾几％%、。，．；：！？）」』】》\s]|[至到][〇零一二三四五六七八九]|$))"
    r"|(?<=[十百千万萬億])○+(?=[〇零一二三四五六七八九])")
_PICTURE = r"[\u2600-\u2668\u2670-\u27BF\u2B00-\u2BFF\U0001F300-\U0001FAFF][\uFE0E\uFE0F]?"
# A line without a word divides with a drawn ornament, two emoji, or three signs such as "—" (#3832, #3834, #3877, #3878).
# With a quotation mark, "…", "?" or "!" it is a reply.
_ORNAMENT_LINE_RE = re.compile(
    r"(?=.*[※⁂＊\u2500-\u25FF★☆☙♠-♧⚜✠-❋❖❣-❧⭐ﾞﾟ]|\s*(?:[-—–−－・･~～〜=≡]\s*){3,}$"
    rf"|\s*(?:{_PICTURE}\s*){{2,}}$)(?:[ﾞﾟ_]|(?![…?!？！⁇⁈⁉‼\"'“”‘’«»„‚‹›「」『』])\W)+")
_ROW_OR_HEART_RE = re.compile(r"((?:[\U0001F300-\U0001FAFF✨✧★☆⭐❤][\uFE0E\uFE0F]?\s*){2,})"
                              r"|[❤♥](?![\uFE0E\uFE0F]?\u200D)[\uFE0E\uFE0F]?")
_INITIAL_RE = re.compile(r"(?<![\w.])\w[^\w\s]*\.\s*$")  # One letter with its marks, as in "J." or "डॉ.", ends no sentence.
_SILENT_ROW_SIGN_RE = re.compile(r"[⭐❤][\uFE0E\uFE0F]?")
# These set off a title only as a whole (#3880). A colon shows a message, as in "**[ System: Level up ]**".
_RARE_FRAME_RE = re.compile(r"\s*(?:>([*_]+)<([^*_<>]+)>\1<|([*_])'\3(\s[^*_]+\s)\3'\3"
                            r"|\*\*※([^*※]+)※\*\*|\*\*\[(\s[^*:：\[\]]+\s)\]\*\*)\s*")
_NAME_SIGNS = "○●█_"
# "Mr. ***" hides a name, but "Elm St. *** The next day" does not. "5 P.M." is no "M."
_NAME_TITLE_RE = re.compile(
    r"(?<![\w.])(?:M|MM|Mr|Mrs|Ms|Mme|Mlle|Dr|Prof|Rev|Hon|Col|Gen|Capt|Lt|Sgt|Maj|(St|Sr))\.$")
_OTHER_STOPS = "⁇⁈⁉‼‥؟،؛۔।॥"
# The ends of a sentence that FINISHED_SENTENCE_RE misses: other scripts, and "« Non ! »" with its spaces.
_OTHER_FINISHED_RE = re.compile(rf"""(?:[⁇⁈⁉‼؟۔।॥][{CLOSING_MARKS}"'“‘«]*|[.!?…]\s»)\s*$""")
_CLOSER_OF = {"“": "”", "”": "”", "„": "“”", "«": "»", "»": "«»", "「": "」", "『": "』", '"': '"'}
_QUOTES = "“”„«»「」『』\""
_OPEN_QUOTE_RE = re.compile(
    rf"""([“„「『]|(?:^|(?<=[\s(（—–]))(?:«|[»”"](?=[^\s,.;:!?])))[^{_QUOTES}]*$""")
_NEXT_QUOTE_RE = re.compile(rf"[^{_QUOTES}]*([{_QUOTES}])")
_QUOTE_CONTEXT_CHARS = 1000
_CJK_NAME_DOT_RE = re.compile(r"[\u3040-\u30FF\u3400-\u9FFF\uF900-\uFAFF]·[\u3040-\u30FF\u3400-\u9FFF\uF900-\uFAFF]")


def has_word(text):
    return any(char.isalnum() and char not in "ﾞﾟ" for char in text)  # "*:･ﾟ✧" holds no word


def _is_sentence_finished(text):
    return bool(FINISHED_SENTENCE_RE.search(text) or _OTHER_FINISHED_RE.search(text))


def _is_open_quotation(line, start, end):
    """Whether one quotation holds the text on both sides of a sign: "“Wait! ─── No!”"."""
    opener = _OPEN_QUOTE_RE.search(line[max(0, start - _QUOTE_CONTEXT_CHARS):start])
    closer = _NEXT_QUOTE_RE.match(line, end, end + _QUOTE_CONTEXT_CHARS)
    return bool(opener and closer) and closer[1] in _CLOSER_OF.get(opener[1], "")


def _get_song_after_3768(text):
    """Drop the spaces between the notes around a sung text (#3935): "♪ ♪ La la ♪ ♪"."""
    song = text.strip()
    if song[:1] in MUSIC_CHARS and song[-1:] in MUSIC_CHARS:
        sung = [index for index, char in enumerate(song) if char not in MUSIC_CHARS and not char.isspace()]
        if sung and song.strip("♪♫").strip() != song[sung[0]:sung[-1] + 1]:
            return f"♪ {song[sung[0]:sung[-1] + 1]} ♪"
    return text


def _get_line_after_3768(line):
    """Rewrite what the rules of #3768 misread: a zero, a line without a word, a rare frame, a heart, an emoji row."""
    line = _ZERO_RE.sub(lambda zeros: "〇" * len(zeros[0]), line)
    if not has_word(line):
        return SCENE_BREAK_MARKER + line[len(line.rstrip()):] if _ORNAMENT_LINE_RE.fullmatch(line) else line
    frame = _RARE_FRAME_RE.fullmatch(line)
    if frame:
        title = (frame[2] or frame[4] or frame[5] or frame[6]).strip()
        if has_word(title) and (not FINISHED_SENTENCE_RE.search(title) or _NUMBERED_TITLE_RE.fullmatch(title)):
            return f"{SCENE_BREAK_MARKER} {title} {SCENE_BREAK_MARKER}" + line[len(line.rstrip()):]

    def get_text(signs):
        if not signs[1]:
            return "♥"
        letter = next(filter(str.isalnum, line[signs.end():signs.end() + _CONTEXT_CHARS]), "")
        before = line[max(0, signs.start() - _CONTEXT_CHARS):signs.start()]
        if (letter and not letter.islower() and _is_sentence_finished(before) and not _INITIAL_RE.search(before)
                and not _is_open_quotation(line, signs.start(), signs.end())):
            return f" {SCENE_BREAK_MARKER} "
        return _SILENT_ROW_SIGN_RE.sub(" ", signs[0])

    return _ROW_OR_HEART_RE.sub(get_text, line)


def _get_title_after_3768(line, title_signs):
    """Return a framed line and its title signs. Stars and hearts in the frame are silent (#3877).

    Hidden names in brackets are no frame: "（○○と○○）", "[██████ was killed by ██]" (#3879).
    """
    inner = line.strip()[1:-1]
    title = inner.strip(_NAME_SIGNS)
    first, last = len(inner) - len(inner.lstrip(_NAME_SIGNS)), len(inner) - len(inner.rstrip(_NAME_SIGNS))
    if (first and last and line.strip()[0] in "([{（［【" and not _NUMBER_RE.search(title)
            and (first != last or title.lstrip()[0].islower() or is_unspeakable_character(title[0])
                 or first > 1 and (title[0].isalnum() or title[-1].isalnum()))):
        return line, ()
    letters = [index for index, char in enumerate(line) if char.isalnum()]
    start, end = letters[0], letters[-1] + 1
    quiet = re.sub("[★☆♥]", " ", line[:start]) + line[start:end] + re.sub("[★☆♥]", " ", line[end:])
    quiet_signs = {*_get_title_dashes(quiet), *_get_title_signs(quiet)}
    return (quiet, quiet_signs) if quiet_signs else (line, title_signs)


def _is_sentence_continued(line, run, before, after):
    """Whether a sign that divides under #3768 belongs to its sentence, as #3833 lists them."""
    signs, letter = "".join(run[2].split()), next(filter(str.isalnum, after), "")
    title = _NAME_TITLE_RE.search(before)
    if title and len(run[2].split()) == 1:  # "* * *" hides no name
        return not title[1] or letter.islower()
    if _is_dash_run(run):
        return _is_open_quotation(line, run.start(), run.end())
    if set(signs) == {"█"}:
        return len(signs) > 1 and (letter.islower() or bool(before) and not _is_sentence_finished(before))
    if signs == "·":  # "哈利 · 波特", but not "第一章 · 风起" or "Home · About"
        return bool(_CJK_NAME_DOT_RE.fullmatch(before[-1:] + signs + after[:1])
                    and not _NUMBERED_TITLE_RE.fullmatch(before.strip() + "."))
    if signs[0] not in "*_" or len(signs) > 2:
        return False
    if (signs == "*" and before[-1:].isdigit() and after[:1].isdigit()  # "5 * 3 = 15."
            or signs[0] == "*" and before[-1:] in tuple("”»」』\"") and letter.islower()):  # "“How kind!” * he said."
        return True
    opener = line.rfind(signs, 0, run.start(2))  # "He read _Emma! _ and left."
    return (opener >= 0 and bool(_OPENED_TEXT_RE.match(line, opener + len(signs)))
            and not (line[opener - 1:opener].isalnum() or line[opener - 1:opener] in tuple(STOP_MARKS)))


def _get_sign_reading(line, run, title_signs, contextual_breaks):
    """Return what to write for a run of signs in a line with words, or None when it is a divider.

    A sign is no divider when a stop or a closing mark after it belongs to the
    text before it (#3793). Otherwise it depends on the sign:

    - The runs around a title are dividers.
    - Books write a dash with one or two drawn signs. A longer row is a divider
      when it stands free at a line edge or after a finished sentence.
    - Stars and underscores that touch text open or close italics, or point to
      a note (#3794). Free ones divide unless the sentence runs on after them.
    - Every other sign divides, unless it stands inside a word or a name.
    """
    if run.start(2) in title_signs:
        return None
    space, signs, gap = run.groups()
    is_dash, is_mark = _is_dash_run(run), signs[0] in "*_"
    before = line[max(0, run.start() - _CONTEXT_CHARS):run.start()].rstrip("*_")  # "_He left!_" ends a sentence
    after = line[run.end(3):run.end(3) + _CONTEXT_CHARS]
    if not is_dash and _EMOJI_PAIR_RE.match(before[-1:] + after[:1]):
        return None  # Without the sign, "★·★" is a row of emoji, and the voice loses both stars.
    is_free_before, is_free_after = bool(space or not before), bool(gap or not after)
    is_current = contextual_breaks is True
    is_joined = (get_marks_end(before + gap + after, len(before)) > len(before)
                 or is_current and after.startswith(tuple(_OTHER_STOPS)))
    is_finished = _is_sentence_finished if is_current else FINISHED_SENTENCE_RE.search
    is_between = not before or not after or bool(is_finished(before))
    is_row = len("".join(signs.split())) > 2
    if is_dash:
        is_divider = is_row and is_free_before and is_free_after and is_between and not is_joined
    elif is_mark:
        # In "_No!_ * * * _Yes!_" the outer marks belong to the italics, and the row between them is free.
        parts = signs.split()
        if len("".join(parts[not is_free_before:len(parts) - (not is_free_after)])) > 2:
            is_free_before = is_free_after = True
        # "He left.***" closes nothing. "_**" and "**He said *stop!***" close marks that opened at different places.
        is_closing = (not is_row or "*" in signs and "_" in signs
                      or _has_opener(line, signs, run.start(2)) or _has_opener(line, signs[0], run.start(2)))
        is_divider = (is_free_after and not is_joined
                      and (is_between or not next(filter(str.isalnum, after), "").islower())
                      and (is_free_before or is_between and not is_closing))
    else:
        is_divider = (is_free_before or is_between) and not is_joined
    if is_divider and not (is_current and _is_sentence_continued(line, run, before, after)):
        return None
    if is_dash:
        return space + _DASH_RE.sub("—", signs)
    # Every reader joins repeated spaces. "Jean·Luc" stays two words.
    return "" if is_joined else space or ("" if is_mark else " ")


def get_inline_sign_text(text, contextual_breaks=True):
    """Read the signs that belong to a sentence, and leave the dividers.

    A drawn dash becomes the usual dash. The other signs are silent. On a line
    without a letter or a digit every sign is a divider, and the marks around
    it, as in "[──✦──]", are part of the ornament.

    ``contextual_breaks=SIGNS_OF_3768`` gives the reading from before #3831, to
    recognise a saved book. New text never takes it.
    """
    is_current = contextual_breaks is True
    if is_current:
        text = _get_song_after_3768(text)
    lines = []
    for line in text.splitlines(keepends=True):
        line = _get_line_after_3768(line) if is_current else line
        letters = [char for char in line if char.isalnum()]
        if has_word(line):
            title_signs = {*_get_title_dashes(line), *_get_title_signs(line)}
            if is_current and title_signs:
                line, title_signs = _get_title_after_3768(line, title_signs)

            def get_text(run, line=line, title_signs=title_signs):
                reading = _get_sign_reading(line, run, title_signs, contextual_breaks)
                return run[0] if reading is None else reading

            line = _SIGN_RUN_RE.sub(get_text, line)
        elif _SCENE_BREAK_RE.search(line) and not letters and not any(map(get_spoken_symbol, line)):
            line = "".join(char for char in line if char in SPEECH_BREAKS or char.isspace())
        lines.append(line)
    return "".join(lines)


def has_scene_break(text):
    """Whether text holds a sign that can be a divider."""
    return bool(_SCENE_BREAK_RE.search(text) or _EMOJI_RUN.search(text))


def has_former_scene_break(text):
    """Whether the rule before #3768 divides text at a sign that belongs to a sentence."""
    return get_inline_sign_text(text, SIGNS_OF_3768) != text


def is_read_as_in_3768(text):
    """Whether the rules after #3768 leave a text as it was."""
    return get_scene_break_text(text) == get_scene_break_text(text, SIGNS_OF_3768)


def get_divider_text(text):
    """Fold every sign to one shared marker. Alone, this is the rule before #3768."""
    value, _ = strip_emoji_dividers(text)
    return _SCENE_BREAK_RE.sub(" " + SCENE_BREAK_MARKER + " ", value)


def get_scene_break_text(text, contextual_breaks=True):
    """Read the signs inside sentences, then fold each divider to one shared marker."""
    return get_divider_text(get_inline_sign_text(text, contextual_breaks))


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
