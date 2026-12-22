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
    return re.subn(r"[ \t]+(?=[,;:.!?])", "", text)


def has_trailing_punctuation(text, marks):
    """Recognize a final mark inside supported closing marks and whitespace."""
    end = len(text)
    while end and (text[end - 1] in '\"\'”’»」』)）]】' or text[end - 1].isspace()):
        end -= 1
    return bool(end) and text[end - 1] in marks


def is_sentence_terminated(text):
    """Recognize a sentence end inside supported closing marks and whitespace."""
    return has_trailing_punctuation(text, '.!?。！？')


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
        text = stripped.strip("".join(MUSIC_CHARS)).strip()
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
_SCENE_BREAK_RE = re.compile(rf"\s*(?:{_SIGN}+|(?<![\w*_])[*_]+(?![\w*_]))\s*")
# The same signs and emoji rows, but a run like "* * *" as a whole, with the spaces before it.
# The spaces after it are only read.
_ROW = rf"(?:{_EMOJI}(?:\s*{_EMOJI})+|{_SIGN})"
_SIGN_RUN_RE = re.compile(rf"((?:(?<!\s)\s+)?)({_ROW}(?:\s*{_ROW})*"
                          r"|(?<![\w*_])[*_]+(?:\s+[*_]+)*(?![\w*_]))(?=(\s*))")
# "─ 3 ─" or "───The Gate───".
_FRAMED_LINE_RE = re.compile(rf"\s*(?:[{DASH_SIGNS}]+\s+|[{DASH_SIGNS}]{{3,}})([^{DASH_SIGNS}]+)"
                             rf"(?:\s[{DASH_SIGNS}]+|[{DASH_SIGNS}]{{3,}})\s*")
# "―３―" or "──Chapter 3──": a short title with a number, in signs that touch it.
_NUMBERED_LINE_RE = re.compile(rf"\s*[{DASH_SIGNS}]+([^{DASH_SIGNS}{STOP_MARKS}]{{1,40}})[{DASH_SIGNS}]+\s*")
_CONTEXT_CHARS = 64
# "“──”", "「――」", "……──" or "（――）": a reply or an aside without a word. Any other sign on the line is an ornament.
_SILENT_REPLY_RE = re.compile(rf"""[\s{DASH_SIGNS}—{STOP_MARKS}{CLOSING_MARKS}"'“‘«„‚‹›「『（(\[【《〈〉〝〟]+""")


def _get_sign_reading(line, run, has_words):
    """Return what to write for a run of signs, or None when it is a divider.

    A sign is no divider when a stop or a closing mark after it belongs to the
    text before it (#3793). Otherwise it depends on the sign:

    - Books write a dash with one or two drawn signs. A longer row is a divider
      when it stands free at a line edge or after a finished sentence, and so
      are the rows around a title. Speech between dashes ends like a sentence.
    - Stars and underscores that touch text open or close italics, or point to
      a note (#3794). Free ones divide unless the sentence runs on after them.
    - Every other sign divides, unless it stands inside a word or a name.
    """
    space, signs, gap = run.groups()
    is_dash, is_mark = not _DASH_RE.sub("", signs).strip(), signs[0] in "*_"
    before = line[max(0, run.start() - _CONTEXT_CHARS):run.start()].rstrip("*_")  # "_He left!_" ends a sentence
    after = line[run.end(3):run.end(3) + _CONTEXT_CHARS]
    is_free_before, is_free_after = bool(space or not before), bool(gap or not after)
    is_joined = get_marks_end(before + gap + after, len(before)) > len(before)
    is_between = not before or not after or bool(FINISHED_SENTENCE_RE.search(before))
    is_row = len("".join(signs.split())) > 2
    if not has_words:
        is_divider = not is_dash or is_free_before and is_free_after or not _SILENT_REPLY_RE.fullmatch(line)
    elif is_dash:
        framed = numbered = None
        if not before or not after.strip().strip("*_"):
            title = " ".join(line.split()).strip("*_")  # "*── The Gate ──*"
            framed, numbered = _FRAMED_LINE_RE.fullmatch(title), _NUMBERED_LINE_RE.fullmatch(title)
        is_divider = (framed and not FINISHED_SENTENCE_RE.search(framed[1])
                      or numbered and any(map(str.isnumeric, numbered[1]))
                      or is_row and is_free_before and is_free_after and is_between and not is_joined)
    elif is_mark:
        # "**_stop!_**" closes in reverse order.
        opener = max(line.rfind(marks, 0, run.start(2)) for marks in (signs, signs[::-1]))
        is_closing = not is_row or opener >= 0 and not line[opener + len(signs)].isspace()
        is_divider = (is_free_after and not is_joined
                      and (is_between or not next(filter(str.isalnum, after), "").islower())
                      and (is_free_before or is_between and not is_closing))
    else:
        is_divider = (is_free_before or is_between) and not is_joined
    if is_divider:
        return None
    if is_dash:
        return space + _DASH_RE.sub("—", signs)
    # Every reader joins repeated spaces. "Jean·Luc" stays two words.
    return "" if is_joined else space or ("" if is_mark else " ")


def get_inline_sign_text(text):
    """Read the signs that belong to a sentence, and leave the dividers.

    A drawn dash becomes the usual dash. The other signs are silent.
    """
    lines = []
    for line in text.splitlines(keepends=True):
        has_words = any(char.isalnum() or get_spoken_symbol(char) for char in line)

        def get_text(run, line=line, has_words=has_words):
            reading = _get_sign_reading(line, run, has_words)
            return run[0] if reading is None else reading

        value = _SIGN_RUN_RE.sub(get_text, line)
        if not has_words and _SCENE_BREAK_RE.search(value):
            # "(* * *)": the brackets are part of the ornament.
            value = "".join(char for char in value if char in SPEECH_BREAKS or char.isspace())
        lines.append(value)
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
