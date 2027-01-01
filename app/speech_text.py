"""Conservative speech preparation and non-prose risk classification."""
import functools
import re
import logging
import unicodedata


from silent_word_characters import (SILENT_WORD_CHARACTERS,
                                    remove_silent_word_characters)
from speech_numbers import get_book_date_order, verbalize_numbers
from speech_policy import (SPEECH_BREAKS, SPEECH_WORDS, VERBALIZED_SYMBOLS,
                           SPOKEN_SYMBOLS, get_spoken_symbol, get_spoken_word_text,
                           get_spoken_text_spacing, get_scene_break_text, get_inline_sign_text,
                           extract_delivery_cues, has_word, has_numeric_decimal_at,
                           has_currency_number_at, SCENE_BREAK_MARKER, SIGNS_OF_3768,
                           is_unspeakable_character, UNSPEAKABLE_CATEGORIES,
                           REPLACEMENT_CHARACTER, TWO_WAY_QUOTES, has_trailing_punctuation,
                           has_cjk_closing_bracket, is_sentence_terminated)

# Unicode categories with no spoken form at all: symbols, private use,
# unassigned, surrogates and non-whitespace controls. Currency (Sc) is deliberately excluded - "$" and
# "£" are speakable and belong in a table, not in a silent drop.
#
# WHY A CATCH-ALL AND NOT A LIST. The named tables above can only cover
# symbols someone thought of. An audiobook meets whatever the source file
# contains, and the failure is silent: the engine receives a character with no
# pronunciation and its behaviour is undefined - it may skip it, or emit noise,
# or mispronounce the surrounding words. Dropping the unknown is the
# conservative choice, because a dropped symbol is a symbol the listener was
# never going to hear correctly anyway.
_UNSPEAKABLE_CATEGORIES = UNSPEAKABLE_CATEGORIES

_SPACE_RE = re.compile(r"[ \t]{2,}")
# The invisible parts of an emoji (#3881): the color selectors, the box of "1️⃣", and U+200D, which some scripts
# need inside a word and so goes only beside an emoji.
_EMOJI_JOINER_RE = re.compile("[\uFE0E\uFE0F\u20E3]|(?<=[\uFE0F\u2190-\u2BFF\U0001F000-\U0001FAFF])\u200D"
                              "|\u200D(?=[\u2190-\u2BFF\U0001F000-\U0001FAFF])")
_MINUS_OPENERS = frozenset("([{<\"'“‘«„‚‹「『【（［｛《〈,;:，；：—–")
_UNICODE_MINUS_RE = re.compile(r"\u2212")
# A dot with a space before it and a digit right after it is a decimal point, as in
# "Colt. .45", and stays (#3904). Three spaced dots before a digit are an ellipsis.
_ORPHAN_PUNCT_RE = re.compile(r"\.(?:\s+\.){2,}(?=\d)|(?:\.\s*){2,}(?!(?<=\s\.)\d)")
_LEADING_DOTS_RE = re.compile(r"\A(?:[ \t\r\n]|\.(?!\d))+")
# Try each chain of nonempty domain labels once, never inside a label or
# after a label and dot. A second dot starts a new chain. Skip to the first
# word boundary within the chain (as in "-site.org" or "éabc.site.org").
# Any domain starting later would also match there. Only presence matters.
_URL_RE = re.compile(
    r"(?:https?://|https?//|www\.)\S+|"
    r"(?<![a-z0-9-])(?<![a-z0-9-]\.)(?:\B[a-z0-9-]\.?)*"
    r"\b(?:[a-z0-9-]+\.)+"
    r"(?:[a-z]{2,63}|xn--[a-z0-9-]+)(?![a-z0-9-])"
    r"(?:/[a-z0-9._~:/?#\[\]@!$&'()*+,;=%-]*)?",
    re.IGNORECASE)
_LABELLED_IDENTIFIER_RE = re.compile(
    r"\b(?:isbn(?:-1[03])?|issn|lccn|lcc|ddc|doi|sku|catalog(?:ue)?|serial|model|account|"
    r"reference|ref|id)\s*(?:no\.?|number|#|:)?\s*[a-z0-9][a-z0-9._:/-]*",
    re.IGNORECASE)
_ISBN_RE = re.compile(r"\b97[89](?:-?\d){10}\b")
_CONTENTS_RE = re.compile(r"^\s*(?:contents|navigation|table of contents)\b",
                          re.IGNORECASE)
_COMPACT_IDENTIFIER_RE = re.compile(
    r"\b(?=[a-z0-9._:/-]{5,}\b)(?=[a-z0-9._:/-]*[a-z])"
    r"(?=[a-z0-9._:/-]*\d)[a-z0-9]+(?:[._:/-][a-z0-9]+)+\b",
    re.IGNORECASE)

_COMPACT_TOKEN_RE = re.compile(r"\b[a-z0-9]+(?:[._:/-][a-z0-9]+)+\b", re.IGNORECASE)
_COMPACT_RUN_RE = re.compile(r"[a-z0-9._:/-]+", re.IGNORECASE)


def _has_compact_identifier(text):
    """Whether _COMPACT_IDENTIFIER_RE matches anywhere in text, with one try for each run of its characters.

    Its conditions look ahead to the end of the run, so a later start in the
    same run never meets one that the first start does not.
    """
    run_end = 0
    for token in _COMPACT_TOKEN_RE.finditer(text):
        if token.start() >= run_end:
            if _COMPACT_IDENTIFIER_RE.match(text, token.start()):
                return True
            run_end = _COMPACT_RUN_RE.match(text, token.start()).end()
    return False


def get_speech_risks(text, contextual_breaks=True):
    """Return evidence-backed categories that merit review, without mutation."""
    value = str(text or "")
    risks = []
    if _URL_RE.search(value):
        risks.append("url")
    if (_LABELLED_IDENTIFIER_RE.search(value) or _has_compact_identifier(value)
            or _ISBN_RE.search(value)):
        risks.append("identifier")
    structural = re.sub(r"(?<!\w)(\*{1,3}|_{1,3})(?=\S)([^\n]*?\S)\1(?!\w)", r"\2", value)
    structural = get_inline_sign_text(structural, contextual_breaks)  # a dash drawn as "─" makes no list
    break_count = sum(structural.count(mark) for mark in SPEECH_BREAKS)
    if (break_count >= 2 or (value.count("|") >= 2 and "\n" in value)
            or (_CONTENTS_RE.search(value) and value.count(".") >= 3)):
        risks.append("list_or_table")
    return risks


@functools.lru_cache(maxsize=65536)
def _get_symbol_rendering(ch):
    """-> (kind, replacement) for one character: kind is "spoken", "dropped"
    or None (left as is). Pure in the character - the symbol tables and
    Unicode categories are fixed for the process - so each distinct
    character is classified once, not once per chunk."""
    word = get_spoken_symbol(ch)
    if word:
        return "spoken", get_spoken_word_text(word)
    if is_unspeakable_character(ch):
        return "dropped", " "
    return None, ch


def verbalize_symbols(text):
    """-> (text, transformations). Named symbols spoken, unknown ones dropped.

    Runs after SPEECH_WORDS and the structural-break pass so anything those
    already handle keeps its existing behaviour - `■` stays a sentence break
    rather than becoming a silent drop.
    """
    if type(text) is not str:
        text = "".join(text)
    spoken, dropped, table = [], [], {}
    for ch in dict.fromkeys(text):
        kind, replacement = _get_symbol_rendering(ch)
        if kind == "spoken":
            spoken.append(ch)
        elif kind == "dropped":
            dropped.append(ch)
        else:
            continue
        table[ord(ch)] = replacement
    transformations = []
    if spoken:
        transformations.append({"type": "verbalized_symbol",
                                "symbols": sorted(spoken)})
    if dropped:
        # Recorded, not silent: a character removed without a trace is
        # indistinguishable from one that was never in the source, and this
        # list is the evidence for goal 5.1's count - every occurrence, not
        # every distinct glyph.
        transformations.append({"type": "dropped_unspeakable",
                                "symbols": sorted(dropped),
                                # One pass however many distinct glyphs were
                                # dropped: delete them all and compare lengths.
                                "count": len(text) - len(text.translate(
                                    dict.fromkeys(map(ord, dropped))))})
    return (text.translate(table) if table else text), transformations


def _is_ascii_minus_position(text, pos):
    """True when U+2212 at ``pos`` is a unary negative sign on a number or currency amount."""
    after = pos + 1
    if after >= len(text):
        return False
    prev = text[pos - 1] if pos > 0 else ""
    if prev and unicodedata.category(prev) == "Sc":
        return has_numeric_decimal_at(text, after)
    if prev and not (prev.isspace() or prev in _MINUS_OPENERS or prev in VERBALIZED_SYMBOLS):
        return False
    return has_numeric_decimal_at(text, after) or has_currency_number_at(text, after)


def _get_ascii_money_signs(text):
    """Write U+2212 negative signs on numbers and currency amounts as ASCII '-' (#4526, #4654)."""
    if "\u2212" not in text:
        return text
    return _UNICODE_MINUS_RE.sub(
        lambda match: "-" if _is_ascii_minus_position(text, match.start()) else match[0], text
    )


# Takes from before #4020, #4441 and #4526 say "35" for "3~5" and "£ 500" for "£−500", and they read out numbers of more
# than 18 digits. So does every older reading. This one has today's rules for everything else.
SPEECH_BEFORE_TCI3 = "before-4020-4441-4526"
# Books cut after #3831 but before #4343 have today's signs and still say struck words.
SPEECH_BEFORE_4343 = "before-4343"
SAVED_SPEECH_READINGS = (SPEECH_BEFORE_TCI3, SPEECH_BEFORE_4343, SIGNS_OF_3768)


def get_prelexicon_speech_normalization(text, contextual_breaks=True):
    """Return the exact prepared coordinate space before pronunciation substitution.

    Older takes can use a saved speech reading.
    """
    if not text:
        return {"text": text, "changed": False, "transformations": [],
                "risk_categories": get_speech_risks(text)}
    original = str(text)
    if not has_word(original) and any(map(str.isalnum, original)):
        contextual_breaks = SIGNS_OF_3768  # Only a book from before #3878 has a take of "･ﾟ". It stays as it was.
    normalized = remove_silent_word_characters(original)
    transformations = []
    removed = len(original) - len(normalized)
    if removed:
        transformations.append({
            "type": "removed_silent_word_characters",
            "symbols": sorted({char for char in original
                               if char in SILENT_WORD_CHARACTERS}),
            "count": removed,
        })
    before_cues = normalized
    read_current_numbers = contextual_breaks is True
    strip_struck_text = read_current_numbers or contextual_breaks == SPEECH_BEFORE_TCI3
    normalized, hints = extract_delivery_cues(normalized, strip_struck_text=strip_struck_text,
                                              keep_number_ranges=read_current_numbers)
    if contextual_breaks in (SPEECH_BEFORE_TCI3, SPEECH_BEFORE_4343):
        contextual_breaks = True
    if hints or normalized != before_cues:
        transformations.append({"type": "delivery_cues", "hints": hints})
    scene_text = get_scene_break_text(normalized, contextual_breaks)
    if scene_text != normalized:
        normalized = scene_text
        transformations.append({"type": "structural_break"})
    for symbol in SPEECH_WORDS:
        word = get_spoken_symbol(symbol)
        if symbol == "©":
            # Avoid adding a second spoken "copyright" from its symbol,
            # without deleting repeated words that were authored in the text.
            normalized, redundant = re.subn(
                r"(\bcopyright\s*)©|©(\s*copyright\b)",
                lambda match: match.group(1) or match.group(2), normalized, flags=re.IGNORECASE)
            if redundant:
                transformations.append({"type": "dropped_redundant_symbol",
                                        "symbol": symbol, "replacement": ""})
        if symbol in normalized:
            normalized = normalized.replace(symbol, get_spoken_word_text(word))
            transformations.append({"type": "spoken_symbol" if word else "dropped_reference_mark",
                                    "symbol": symbol, "replacement": word})
    normalized = re.sub(rf"(?:(?<!\s)\s+)?{SCENE_BREAK_MARKER}\s*", ". ", normalized)
    if read_current_numbers:
        signed = _get_ascii_money_signs(normalized)
        if signed != normalized:
            normalized = signed
            transformations.append({"type": "normalized_minus_sign"})
    # Money with cents, rising ranges and slash dates (#1546), before symbols.
    normalized, number_transformations = verbalize_numbers(
        normalized, get_book_date_order(), read_legacy_amounts=not read_current_numbers)
    transformations.extend(number_transformations)
    if contextual_breaks is True:
        joiners = _EMOJI_JOINER_RE.findall(normalized)
        if joiners:
            normalized = _EMOJI_JOINER_RE.sub("", normalized)
            transformations.append({"type": "dropped_emoji_joiners", "symbols": sorted(set(joiners)),
                                    "count": len(joiners)})
    normalized, symbol_transformations = verbalize_symbols(normalized)
    transformations.extend(symbol_transformations)
    normalized, count = _ORPHAN_PUNCT_RE.subn(". ", normalized)
    if count:
        transformations.append({"type": "collapsed_periods", "count": count})
    normalized, count = _SPACE_RE.subn(" ", normalized)
    if count:
        transformations.append({"type": "collapsed_spacing", "count": count})
    if any(change["type"] in {"spoken_symbol", "verbalized_symbol", "dropped_reference_mark"}
           for change in transformations):
        normalized, count = get_spoken_text_spacing(normalized)
        if count:
            transformations.append({"type": "normalized_punctuation_spacing", "count": count})
    return {"text": normalized, "changed": normalized != original,
            "transformations": transformations,
            "risk_categories": get_speech_risks(original, contextual_breaks)}


def get_speech_normalization(text, contextual_breaks=True):
    """Return normalized text and every applied transformation as new data."""
    prepared = get_prelexicon_speech_normalization(text, contextual_breaks)
    if not text:
        return prepared
    original = str(text)
    normalized = prepared["text"]
    transformations = prepared["transformations"]
    # Proper-noun respellings, applied LAST so a lexicon entry is never
    # mangled by symbol or break handling. Recorded as a transformation like
    # everything else: a silent respelling would be untraceable, with the
    # listener hearing one thing and the script saying another.
    pronunciation_decisions = []
    try:
        from pronunciation import ensure_speech_pronunciation_result, get_pronunciation_text_digest
        resolution = ensure_speech_pronunciation_result(normalized)
        spoken, applied = resolution["text"], resolution["substitutions"]
        pronunciation_decisions = resolution["decisions"]
        if applied:
            normalized = spoken
            transformations.append({"type": "pronunciation_lexicon",
                                    "substitutions": applied})
    except Exception as error:                          # noqa: BLE001
        # A broken lexicon must never stop a book generating.
        logging.getLogger(__name__).warning(
            "Pronunciation processing failed; continuing without substitutions: %s", error)
    stripped = _LEADING_DOTS_RE.sub("", normalized.strip(" \t\r\n"))
    # A clause separator is an authored continuation cue. Adding a full stop
    # after it creates malformed TTS input (",." / ";." / ":."). At the end of a damaged
    # line a two-way quote opens nothing, so the words before it decide here too.
    current_punctuation = contextual_breaks is True or contextual_breaks == SPEECH_BEFORE_TCI3
    appended_period = (bool(stripped) and not is_sentence_terminated(stripped, TWO_WAY_QUOTES)
                       and not has_trailing_punctuation(stripped, ',;:…', TWO_WAY_QUOTES)
                       and not (current_punctuation and has_cjk_closing_bracket(stripped)))
    bounded = stripped + "." if appended_period else stripped
    if bounded != normalized:
        transformations.append({"type": "normalized_sentence_boundary",
                                "trimmed_characters": len(normalized) - len(stripped),
                                "appended_period": appended_period})
    normalized = bounded
    # The prelexicon step may switch wordless marks to a still older reading.
    # Keep the risk categories of the requested sign rules in the final proof.
    signs = True if current_punctuation or contextual_breaks == SPEECH_BEFORE_4343 else contextual_breaks
    result = {"text": normalized, "changed": normalized != original,
              "transformations": transformations,
              "risk_categories": get_speech_risks(original, signs)}
    if pronunciation_decisions:
        result["pronunciation_decisions"] = pronunciation_decisions
        result["pronunciation_prepared_sha256"] = get_pronunciation_text_digest(prepared["text"])
    return result


def normalize_for_speech(text):
    """Return only the prepared text for existing TTS callers."""
    return get_speech_normalization(text)["text"]


def get_speech_preparation(text, instruct=None):
    """Return new text/instruction values with shared, deduplicated cues."""
    normalized = get_speech_normalization(text)
    hints = [hint for change in normalized["transformations"]
             if change["type"] == "delivery_cues" for hint in change["hints"]]
    instruction = instruct
    if hints:
        existing = str(instruct or "").strip()
        additions = [hint for hint in hints if hint not in existing]
        instruction = " ".join(filter(None, [existing] + additions))
    return {"text": normalized["text"], "instruct": instruction}


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
