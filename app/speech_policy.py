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
    "↑": "up arrow", "↓": "down arrow", "★": "star", "☆": "star", "♥": "heart", "❤": "heart",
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


UNSPEAKABLE_CATEGORIES = frozenset({"So", "Sm", "Sk", "Co", "Cn", "Cs", "Cc"})
REPLACEMENT_CHARACTER = "�"


VARIATION_SELECTORS = frozenset("\ufe0e\ufe0f")


def is_unspeakable_character(char):
    """Classify unknown glyphs consistently, preserving whitespace and currency."""
    return char == REPLACEMENT_CHARACTER or char in VARIATION_SELECTORS or (
        not char.isspace() and unicodedata.category(char) in UNSPEAKABLE_CATEGORIES)


# Scene / section breaks: silence, never speech. Ordered by measured frequency.
SCENE_BREAK_CHARS = frozenset(SPEECH_BREAKS.replace("*", "").replace("_", ""))

# The same renderings reach chunk preparation and direct TTS.
VERBALIZE = SPOKEN_SYMBOLS

# Delivery cues, NOT words. A music note is deliberately absent from VERBALIZE:
# it usually brackets sung dialogue, and "music note la la la music note" is
# worse than leaving it in place.
ELONGATION_CHARS = frozenset("~～")
MUSIC_CHARS = frozenset("♪♫")

# Appended to an entry's existing instruct when a cue is removed from the text,
# so the signal survives instead of being silently deleted.
ELONGATION_HINT = "Drawn-out, elongated delivery."
SUNG_HINT = "Sung rather than spoken."
SET_APART_HINT = "Set apart from the surrounding narration - a distinct voice."

# Angle brackets wrap a span that is delivered differently: a precognition
# vision in seriesa16 ("<I saw the figure of a person.>"), a public
# announcement elsewhere in the library ("<Today's temperature stands at
# -7C...>"). The brackets themselves are never spoken. Requires real content
# between them so a stray comparison or an emoticon is not mistaken for a span.
_BRACKETED_SPAN = re.compile(r"<([^<>]{4,300})>")

# Publishers use a run of repeated emoji as a section divider, exactly like a
# row of box-drawing characters: "...sinking into a murky swamp. 🐉 🐉 🐉 Her
# memories of the next few days were a blur." Across the library these are
# decorative separators rather than content, so they become scene breaks. A run
# is required: a lone emoji mid-sentence may carry meaning and is reported for
# review instead of guessed at.
_EMOJI = r"[\U0001F300-\U0001FAFF\u2728\u2727\u2605\u2606\u2B50\u2764\u2665][\uFE0E\uFE0F]?"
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


def extract_delivery_cues(text):
    """Strip delivery cues from text, returning (text, instruct_hints).

    Bracketing music notes mark sung dialogue and become a hint. A lone
    mid-sentence note has no safe interpretation, so it is left in place and
    reported for review rather than guessed at.
    """
    hints = []
    stripped = text.strip()
    if (len(stripped) > 1 and stripped[0] in MUSIC_CHARS
            and stripped[-1] in MUSIC_CHARS):
        start, end = 0, len(stripped)
        while start < end and (stripped[start] in MUSIC_CHARS or stripped[start].isspace()):
            start += 1
        while end > start and (stripped[end - 1] in MUSIC_CHARS or stripped[end - 1].isspace()):
            end -= 1
        text = stripped[start:end]
        hints.append(SUNG_HINT)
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
STOP_MARKS = ".,;:!?…⁉‼‥؟،।" + WIDE_STOP_MARKS
CLOSING_MARKS = r"”’»)\]}）」』】》"
# Right after the text, a stop or a closing mark. `"` and German `“` can open too, unless the word ends there.
ATTACHED_MARKS_RE = re.compile(rf"""(?<=\S)(?:[{STOP_MARKS}{CLOSING_MARKS}]|["'“‘«](?!\S))+""")
# After a space, as in French "Va !" or ". . .and", but not the dots of "...and" or ".5". A wide mark never opens a text.
SPACED_MARKS_RE = re.compile(rf"""(?:\s*[{STOP_MARKS}][{CLOSING_MARKS}"'“‘«]*)+(?:(?!\S)|(?<=\.\s\.\s\.))
                                 |(?:\s*[{WIDE_STOP_MARKS}][{CLOSING_MARKS}]*)+""", re.VERBOSE)
ELLIPSIS_RE = re.compile(r"\s*(?:…+|\.\.+)")
FINISHED_SENTENCE_RE = re.compile(rf"""[.!?…。！？⁉‼؟।][{CLOSING_MARKS}"'“‘«]*\s*$""")
_SENTENCE_END_STOPS = frozenset(".!?…。！？⁉‼؟।")
_SENTENCE_END_CLOSERS = frozenset("”’»)]}）」』】》\"'“‘«")
_TITLE_ABBREVIATIONS = frozenset({
    "Mr", "Mrs", "Ms", "Miss", "Dr", "Prof", "Rev", "Hon",
    "Col", "Gen", "Capt", "Lt", "Sgt", "Maj", "Sr", "Jr", "St",
    "M", "Mme", "Mlle", "MM",
})
_QUOTE_PAIRS = (("“", "”"), ("«", "»"), ("「", "」"), ("『", "』"), ("„", "“"))


def _ends_with_title_abbreviation(text):
    """Whether ``text`` ends with an honorific/title abbreviation such as 'Mr.' or 'M.' (#3833)."""
    end = len(text)
    while end and text[end - 1].isspace():
        end -= 1
    if not end or text[end - 1] != "." or (end >= 2 and text[end - 2] == "."):
        return False
    word_end = end - 1
    word_start = word_end
    while word_start and text[word_start - 1].isalpha():
        word_start -= 1
    if word_start == word_end:
        return False
    if word_start and (text[word_start - 1].isalnum() or text[word_start - 1] == "_"):
        return False
    return text[word_start:word_end] in _TITLE_ABBREVIATIONS


def _ends_with_finished_sentence(text):
    """Linear-time check for a sentence-ending stop, excluding title abbreviations (#3833)."""
    end = len(text)
    while end and text[end - 1].isspace():
        end -= 1
    while end and text[end - 1] in _SENTENCE_END_CLOSERS:
        end -= 1
    if not end or text[end - 1] not in _SENTENCE_END_STOPS:
        return False
    if text[end - 1] == "." and _ends_with_title_abbreviation(text[:end]):
        return False
    return True


def _is_inside_open_quote(before, after):
    """Whether a sign sits between an unclosed opening quote in ``before`` and its closer in ``after``."""
    for open_q, close_q in _QUOTE_PAIRS:
        open_pos = before.rfind(open_q)
        if open_pos >= 0 and open_pos > before.rfind(close_q):
            close_pos = after.find(close_q)
            next_open = after.find(open_q)
            if close_pos >= 0 and (next_open < 0 or close_pos < next_open):
                return True
    return before.count('"') % 2 == 1 and '"' in after


def _has_unclosed_opener(line, marks, pos):
    """Whether ``marks`` ('*', '**', '_', '__') has an odd number of matching runs before ``pos``."""
    if not _has_opener(line, marks, pos):
        return False
    ch = marks[0]
    target_len = len(marks)
    runs = 0
    index = 0
    while index < pos:
        if line[index] == ch:
            run_start = index
            while index < pos and line[index] == ch:
                index += 1
            if index - run_start == target_len:
                runs += 1
        else:
            index += 1
    return runs % 2 == 1


def get_marks_end(text, cut):
    """Return the end of the marks after ``cut`` that belong to the text before it, or ``cut``."""
    attached = ATTACHED_MARKS_RE.match(text, cut)
    if attached:
        return attached.end()
    spaced = SPACED_MARKS_RE.match(text, cut)
    # "He left. … She stayed." An ellipsis after a finished sentence opens the next one.
    if spaced and not (ELLIPSIS_RE.fullmatch(spaced[0]) and _ends_with_finished_sentence(text[:cut])):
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
_FRAME_SIGN = (r"(?:[-~～〜=+:|\u203B\u2042\u30FB\uFF0A\u2190-\u21FF\u231A\u231B\u23E9-\u23FA\u2500-\u2668\u2670-\u27BF\u2B00-\u2BFF]"
               rf"|{_EMOJI}|{_SIGN})[\uFE0E\uFE0F]?")
_FRAME_START_RE = re.compile(rf"\.*(?:{_FRAME_SIGN})|[)\]}}>】]|\[\s|[—–]*\s")
_FRAME_END_RE = re.compile(rf"(?:(?:{_FRAME_SIGN})\.*|[(\[{{<【]|\s\]|\s[—–]*)$")
# Italics have none of these at both ends: "*.*" and "* *", "°*°", "****". But "*“_Emma!_”*" and "(*(Emma!)*)" are italics.
_ENCLOSING = "\"'“”‘’«»„‚‹›「」『』" + r"()\[\]{}<>（）［］【】《》〈〉"
_BOWTIE_FRAME_RE = re.compile(r">([*_]+)<")
_ORNAMENT_RE = re.compile(
    rf"[*_][^\w*_{_ENCLOSING}]+[*_]|([^\w\s*_{_ENCLOSING}])[*_]+\1|([*_])\2{{3}}"
    r"|>[*_]+<|([*_])'\3(?=\s)|(?<=\s)([*_])'\4"
)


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
            or _ends_with_finished_sentence(title) and not _NUMBERED_TITLE_RE.fullmatch(title.strip())):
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
    if (around.strip() and set(around.strip()) <= set("()[]{}（）［］【】")
            and set(first[2]) <= set("○●█_") and set(last[2]) <= set("○●█_")
            and (len(first[2]) != len(last[2]) or len(first[2]) >= 2 or not (first[3] and last[1]))):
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


def _get_sign_reading(line, run, title_signs):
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
    is_joined = get_marks_end(before + gap + after, len(before)) > len(before)
    is_after_abbrev = _ends_with_title_abbreviation(before)
    is_between = (not before or not after or _ends_with_finished_sentence(before)) and not is_after_abbrev
    is_row = len("".join(signs.split())) > 2
    next_alnum = next(filter(str.isalnum, after), "")
    if is_dash:
        is_divider = (is_row and is_free_before and is_free_after and is_between and not is_joined
                      and not _is_inside_open_quote(before, after))
    elif is_mark:
        # In "_No!_ * * * _Yes!_" the outer marks belong to the italics, and the row between them is free.
        parts = signs.split()
        if len("".join(parts[not is_free_before:len(parts) - (not is_free_after)])) > 2:
            is_free_before = is_free_after = True
        # "He left.***" closes nothing. "_**" and "**He said *stop!***" close marks that opened at different places.
        is_closing = (not is_row or "*" in signs and "_" in signs
                      or _has_opener(line, signs, run.start(2)) or _has_opener(line, signs[0], run.start(2)))
        is_math = signs == "*" and before.rstrip()[-1:].isdigit() and after.lstrip()[:1].isdigit()
        is_note_in_sentence = signs == "*" and bool(before) and next_alnum.islower()
        is_spaced_italic_closer = signs in ("*", "**", "_", "__") and _has_unclosed_opener(line, signs, run.start(2))
        is_divider = (is_free_after and not is_joined and not is_after_abbrev
                      and not is_math and not is_note_in_sentence and not is_spaced_italic_closer
                      and (is_between or not next_alnum.islower())
                      and (is_free_before or is_between and not is_closing))
    else:
        is_redacted = set(signs) <= {"█", "○", "●"} and bool(before and after) and not is_between
        is_middle_dot = signs == "·" and bool(before and after) and not is_between
        is_divider = (is_free_before or is_between) and not is_joined and not is_after_abbrev and not is_redacted and not is_middle_dot
    if is_divider:
        return None
    if is_dash:
        return space + _DASH_RE.sub("—", signs)
    # Every reader joins repeated spaces. "Jean·Luc" stays two words.
    return "" if is_joined else space or ("" if is_mark else " ")


# ○ (U+25CB) written as zero in Chinese/Japanese years and room numbers (#3831).
_CJK_ZERO_RE = re.compile(
    r"(?<=[〇零一二三四五六七八九十百千万萬億])○+"
    r"(?=[〇零一二三四五六七八九十百千万萬億年号號番室回話章節条條月日時分秒円元歳代階度世。、，；：！？）」』】\s]|$)")

# Halfwidth kana voicing marks count as Lm (isalnum() is True) yet carry no word
# on their own (e.g. "*:･ﾟ✧*:･ﾟ✧", #3878).
_HALFWIDTH_VOICING_MARKS = frozenset("ﾞﾟ")
_PURE_SPEECH_BREAKS = frozenset(SPEECH_BREAKS)
_DASH_DIVIDER_RE = re.compile(r"^[\s—–\-−－]+$")
_NAMED_ORNAMENT_CHARS = frozenset(
    "＊※⁂❦❧✦❖◎▼▽═★☆♥♡❤♦♢♣♠✿❀❁✽✾❂❃❈✱✲✳✴✵✶✷✸✹✺✻✼❇❉❊❋❅❆✨⭐")
_ORNAMENT_LINE_ALLOWED = frozenset(
    "—–-−－─━―＊※⁂・･❦❧✦❖◎▼▽═~～〜=★☆♥♡❤♦♢♣♠✿❀❁✽✾❂❃❈✱✲✳✴✵✶✷✸✹✺✻✼❇❉❊❋❅❆✨⭐"
    "✧❄()[]{}<>（）［］【】《》〈〉*:｡。･ﾟﾞ.·•▪◦‣∙■□◆●▲△▫+\ufe0e\ufe0f")
_REPEATED_ORNAMENT_CHARS = frozenset("・･~～〜=")
_TITLE_SPOKEN_ORNAMENT_RE = re.compile(r"[★☆♥❤][\uFE0E\uFE0F]?")
_PURE_EMOJI_LINE_RE = re.compile(rf"^\s*(?:{_EMOJI}\s*){{2,}}$")


def _is_standalone_ornament_line(line):
    """Whether a wordless line is a decorative divider rather than silent speech (#3832,#3834,#3877,#3878,#3934)."""
    stripped = line.strip()
    if not stripped:
        return False
    if _SCENE_BREAK_RE.search(line) or _EMOJI_RUN.search(line):
        return True
    compact = "".join(char for char in stripped if not char.isspace())
    if _DASH_DIVIDER_RE.match(stripped) and len(compact) >= 3:
        return True
    if all(char in _ORNAMENT_LINE_ALLOWED or char.isspace() for char in stripped):
        if any(char in _NAMED_ORNAMENT_CHARS for char in compact):
            return True
        if len(compact) >= 3 and set(compact) <= _REPEATED_ORNAMENT_CHARS:
            return True
    return False


def _line_ending(line):
    if line.endswith("\r\n"):
        return "\r\n"
    if line.endswith("\n"):
        return "\n"
    return ""


def get_inline_sign_text(text):
    """Read the signs that belong to a sentence, and leave the dividers.

    A drawn dash becomes the usual dash. The other signs are silent. On a line
    without a letter or a digit every ornament line becomes a divider pause and
    is never spoken.
    """
    lines = []
    for line in text.splitlines(keepends=True):
        if "○" in line:
            line = _CJK_ZERO_RE.sub(lambda match: "〇" * len(match.group(0)), line)
        letters = [char for char in line if char.isalnum() and char not in _HALFWIDTH_VOICING_MARKS]
        if letters:
            title_signs = {*_get_title_dashes(line), *_get_title_signs(line)}
            if title_signs and (any(char in "★☆♥❤" for char in line) or ">" in line):
                first_l = next(i for i, c in enumerate(line) if c.isalnum() and c not in _HALFWIDTH_VOICING_MARKS)
                last_l = max(i for i, c in enumerate(line) if c.isalnum() and c not in _HALFWIDTH_VOICING_MARKS)
                prefix = _TITLE_SPOKEN_ORNAMENT_RE.sub(" ", line[:first_l])
                suffix = _TITLE_SPOKEN_ORNAMENT_RE.sub(" ", line[last_l + 1:])
                if _BOWTIE_FRAME_RE.search(prefix) and _BOWTIE_FRAME_RE.search(suffix):
                    prefix = _BOWTIE_FRAME_RE.sub(r" \1 ", prefix)
                    suffix = _BOWTIE_FRAME_RE.sub(r" \1 ", suffix)
                updated = prefix + line[first_l:last_l + 1] + suffix
                if updated != line:
                    line = updated
                    title_signs = {*_get_title_dashes(line), *_get_title_signs(line)}

            def get_text(run, line=line, title_signs=title_signs):
                reading = _get_sign_reading(line, run, title_signs)
                return run[0] if reading is None else reading

            line = _SIGN_RUN_RE.sub(get_text, line)
        elif _is_standalone_ornament_line(line):
            has_spoken = any(get_spoken_symbol(char) is not None for char in line)
            is_plain_breaks = all(char in _PURE_SPEECH_BREAKS or char.isspace() for char in line)
            is_plain_emoji = not has_spoken and bool(_PURE_EMOJI_LINE_RE.match(line))
            if not is_plain_breaks and not is_plain_emoji:
                line = SCENE_BREAK_MARKER + _line_ending(line)
        lines.append(line)
    return "".join(lines)


def has_scene_break(text):
    """Whether text holds a sign that can be a divider."""
    return bool(_SCENE_BREAK_RE.search(text) or _EMOJI_RUN.search(text))


def has_former_scene_break(text):
    """Whether the rule before #3768 divides text at a sign that belongs to a sentence."""
    return get_inline_sign_text(text) != text


def get_divider_text(text):
    """Fold every sign to one shared marker. Alone, this is the rule before #3768."""
    value, _ = strip_emoji_dividers(text)
    return _SCENE_BREAK_RE.sub(" " + SCENE_BREAK_MARKER + " ", value)


def get_scene_break_text(text):
    """Read the signs inside sentences, then fold each divider to one shared marker."""
    return get_divider_text(get_inline_sign_text(text))


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
