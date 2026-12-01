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
# vision in local_series_0016 ("<I saw the figure of a person.>"), a public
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
_EMOJI_RUN = re.compile(
    r"(?:[\U0001F300-\U0001FAFF\u2728\u2727\u2605\u2606]\s*){2,}")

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


_SCENE_BREAK_RE = re.compile(
    r"\s*(?:[" + re.escape(SPEECH_BREAKS.replace("*", "").replace("_", ""))
    + r"]+|(?<![\w*_])[*_]+(?![\w*_]))\s*")


def has_scene_break(text):
    """Whether the scene-break fold would find a divider in text."""
    return bool(_SCENE_BREAK_RE.search(text) or _EMOJI_RUN.search(text))


def get_scene_break_text(text):
    """Fold decorative runs and contextual dividers to one shared marker."""
    value, _ = strip_emoji_dividers(text)
    return _SCENE_BREAK_RE.sub(" " + SCENE_BREAK_MARKER + " ", value)


from loaded_module_code import get_current_loaded_module_code_sha256 as _get_loaded_recovery_code
_LOADED_RECOVERY_CODE_SHA256 = _get_loaded_recovery_code()
