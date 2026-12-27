"""Validation shared by generated and manually recovered persona payloads.

Indexed candidate selection and passage ordering adapt ideas from
bohdan-natsevych/alexandria-audiobook (drama3, MIT, Copyright (c) 2026
Finrandojin).
"""

import re
import unicodedata
from bisect import bisect_left, bisect_right
from functools import lru_cache

from audio_validation import _count_speech_units
from qwen_align import (CLOSERS, _RANK_IS_CONTRACTION, _RANK_PRONOUN_CONTRACTION, _RANK_PRONOUNS, _get_sentence_starter,
                        _has_rank_progressive_complement, _is_abbreviation,
                        _is_confident_tts_sentence_start, _is_terminal_acronym)
from utils import get_unsafe_text_controls


def _get_ref_choice(payload, candidates):
    """Return a validated 1-based candidate index, or None when absent."""
    value = payload.get("ref_choice")
    if "ref_choice" not in payload or value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ValueError("persona ref_choice must be a positive integer")
    if isinstance(value, int):
        choice = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        stripped = value.strip()
        if not candidates:
            raise ValueError("persona ref_choice requires supplied reference candidates")
        try:
            choice = int(stripped)
        except ValueError:
            raise ValueError(
                f"persona ref_choice must be between 1 and {len(candidates)}") from None
    else:
        raise ValueError("persona ref_choice must be a positive integer")
    if not candidates:
        raise ValueError("persona ref_choice requires supplied reference candidates")
    if not 1 <= choice <= len(candidates):
        raise ValueError(f"persona ref_choice must be between 1 and {len(candidates)}")
    return choice


def validate_persona_payload(payload, ref_candidates=None):
    """Return normalized persona text or raise ``ValueError``.

    A payload may name a 1-based ``ref_choice`` among ``ref_candidates`` instead
    of copying ``ref_text``; Python then copies the exact candidate text.
    """
    if not isinstance(payload, dict):
        raise ValueError("persona output must be a JSON object")
    description = payload.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("persona description is required and must be a string")
    candidates = list(ref_candidates or [])
    try:
        choice = _get_ref_choice(payload, candidates)
    except ValueError:
        # The prompt lets a model copy a passage when no number suits it, and a
        # pasted recovery answer has no numbered list: usable text beats a bad number.
        text = payload.get("ref_text")
        stripped = text.strip() if isinstance(text, str) else ""
        if not stripped or (candidates and stripped not in candidates):
            raise
        choice = None
    if choice is not None:
        ref_text = candidates[choice - 1]
    else:
        ref_text = payload.get("ref_text")
    if not isinstance(ref_text, str) or not ref_text.strip():
        raise ValueError("persona ref_text is required and must be a string")
    for field, text in (("description", description), ("ref_text", ref_text)):
        controls = get_unsafe_text_controls(text)
        if controls:
            raise ValueError(f"persona {field} contains unsafe controls: {', '.join(controls)}")
    description = description.strip()
    ref_text = ref_text.strip()
    if len(description) > 4000 or len(ref_text) > 2000:
        raise ValueError("persona description or ref_text is too long")
    return {"description": description, "ref_text": ref_text}


def get_reference_samples(character_ref, max_chars=2000):
    """Return exact, bounded dialogue samples; long lines use a source prefix."""
    lines = list(character_ref.get("sample_lines", [])) if isinstance(character_ref.get("sample_lines"), list) else []
    for observation in character_ref.get("observations", []):
        if isinstance(observation, dict) and isinstance(observation.get("sample_lines"), list):
            lines.extend(observation["sample_lines"])
    samples = []
    for line in lines:
        if not isinstance(line, str) or not line.strip():
            continue
        text = get_bounded_sample(line.strip(), max_chars)
        if text and not get_unsafe_text_controls(text) and text not in samples:
            samples.append(text)
    return samples


_STRONG_REFERENCE_STOPS = "。！？"
_REFERENCE_STOPS = ".!?…" + _STRONG_REFERENCE_STOPS
# A placeholder retains one source offset per mark without breaking a stop run.
_STOP_EXTEND = "\u034f"
_REFERENCE_END = re.compile(
    rf"(?P<stop>[{_REFERENCE_STOPS}][{_REFERENCE_STOPS}{_STOP_EXTEND}]*)[{re.escape(CLOSERS)}]*")
_NEXT_NONSPACE = re.compile(r"\S")
_DISCOURSE_STARTERS = {"Then", "However", "Meanwhile", "Later", "Now", "Still", "Yes", "No", "So"}
_COMMA_STARTERS = _DISCOURSE_STARTERS | {"If", "When", "While"}
_IS_OR_HAS_STARTERS = {"He", "She", "It", "That", "There", "Here", "What", "Who", "Where", "How", "When", "Why"}
_IS_OR_HAS_CONTRACTION = re.compile(r"['’ʼ]s\b", re.IGNORECASE)
_INVERTED_STOPS = "¿¡"
_STRAIGHT_QUOTES = "\"'＂＇"
_REFERENCE_BRACKETS = {"(": ")", "[": "]", "{": "}", "（": "）", "【": "】", "［": "］", "｛": "｝"}
_REFERENCE_QUOTES = {
    "«": "»", "‹": "›", "“": "”", "‘": "’", "„": "“”", "‚": "‘’",
    "「": "」", "『": "』", "《": "》", "〈": "〉",
    **{mark: mark for mark in _STRAIGHT_QUOTES},
}
_REFERENCE_PAIRS = _REFERENCE_BRACKETS | _REFERENCE_QUOTES
_REFERENCE_QUOTE_CLOSERS = frozenset("".join(_REFERENCE_QUOTES.values()))
_REFERENCE_CLOSERS = _REFERENCE_QUOTE_CLOSERS.union(_REFERENCE_BRACKETS.values())
_REFERENCE_RUSSIAN_TITLES = ("проф", "доц", "акад")
_REFERENCE_ABBREVIATIONS = (*_REFERENCE_RUSSIAN_TITLES, "κ", "κα")
_RUSSIAN_PRONOUN = r"(?:он[аи]?|я|ты|мы|вы)"
_RUSSIAN_PREDICATE_LINK = r"(?:стал[аи]?|был[аи]?|—)"
_RUSSIAN_DETERMINER = r"(?:(?:М|Тв)о[йяеёи]|[НВ]аш[аеи]?|Его|Е[её]|Их|Этот|Эт[аои]|Тот|Т[аое])"
_REFERENCE_RUSSIAN_PREDICATE = re.compile(
    # A bare verb or dash can introduce a person: "На встрече был проф. Там".
    rf"(?:\b(?i:{_RUSSIAN_PRONOUN})\s+(?:(?i:давно|уже|теперь|ещ[её])\s+)*"
    rf"(?:(?i:{_RUSSIAN_PREDICATE_LINK})\s+)?"
    rf"|(?:\A|[.!?]\s+)(?!(?i:{_RUSSIAN_PRONOUN})\b)"
    rf"(?P<possible_subject>[А-ЯЁ][а-яё]+|{_RUSSIAN_DETERMINER}\s+[а-яё]+)"
    rf"\s+(?i:{_RUSSIAN_PREDICATE_LINK})\s+)"
    rf"(?i:{'|'.join(_REFERENCE_RUSSIAN_TITLES)})\Z")
_REFERENCE_RUSSIAN_START = re.compile(
    # A time or place and one word can form a complete clause, as in "Завтра лекция."
    rf"(?P<clause>[А-ЯЁ][а-яё]+\s+(?:тоже|{_RUSSIAN_PRONOUN})\s+[а-яё]"
    r"|(?:Завтра|Вчера|Сегодня|Скоро|Потом|Там|Здесь)\s+[а-яё]+(?=[.!?]))"
    r"|(?:Потом|Затем|После|Теперь|Сейчас|Сегодня|Завтра|Вчера|Тогда|Однако|Он|Она|Они|Я|Ты|Мы|Вы|Это|Там|Здесь|Скоро"
    r"|Почему|Зачем|Кто|Что|Где|Когда|Как|Куда|Откуда)(?=[\s,!?])")
_TOKEN_POINTS = ".．․﹒"
_URL_DELIMITERS = '，、。！？；：｡「」『』【】（）《》〈〉“”‘’«»<>)[]{}"＂＇'
_URL_START = re.compile(r"(?<![a-z0-9+.-])(?:[a-z][a-z0-9+.-]*://|www\.)", re.IGNORECASE | re.ASCII)
_URL_IP_LITERAL = re.compile(r"\[(?:[a-fA-F0-9:.]+|v[0-9a-fA-F]+\.[a-zA-Z0-9._~!$&'()*+,;=:-]+)\]")
_URL_QUOTE_AHEAD = re.compile(r"[^'\s]*'")
_URL_VALUE_END = _URL_DELIMITERS.replace(")", "")
_URL_PART_END = _URL_VALUE_END + "/?!#"
_URL_PART_CHAR = rf"[^\s{re.escape(_URL_PART_END)}]"
# Query keys can include slashes. Keep each run disjoint from '?' and '='.
_URL_QUERY_KEY_CHAR = rf"[^=?#!\s{re.escape(_URL_VALUE_END)}]"
_URL_ESCAPE = r"%[0-9a-fA-F]{2}"
_URL_VALUE_CHARS = r"[\da-zA-Z_./:@+~?-]*"
_URL_QUERY_START = (
    rf"(?:[^\W\d]|~|{_URL_ESCAPE}|{_URL_QUERY_KEY_CHAR}+(?:\?+{_URL_QUERY_KEY_CHAR}+)*="
    # A digit-led value must end at a URL boundary, unlike compact prose after "A?3/4".
    rf"|\d{_URL_VALUE_CHARS}(?:{_URL_ESCAPE}{_URL_VALUE_CHARS})*(?=$|[#&')\s{re.escape(_URL_VALUE_END)}]))")
# A simple value can run to the end of the URL. At a slash, query or
# fragment, check that what follows continues the URL. A/B! can be prose.
_URL_COMPACT_TAIL = re.compile(
    rf"{_URL_PART_CHAR}+(?:/(?!{_URL_PART_CHAR}*(?:!|\?(?!{_URL_QUERY_START})))"
    rf"|[?#](?={_URL_QUERY_START}))"
    rf"|[\w'()&=%-]+(?=$|[\s{re.escape(_URL_VALUE_END)}])")
_KEYCAP_EMOJI = re.compile(r"[0-9#*]\ufe0f?\u20e3")
_EMPHASIZED_START = re.compile(r"\*[A-Z][a-z]+\*(?=\s)")
_QUESTION_CONTEXT_WORD = re.compile(r"[^\W_]+")
# Unicode 17 SentenceBreakProperty.txt, STerm except ! ? 。 ！ ？ (handled
# directly above). Map each strong terminator to one stop at its source offset.
_OTHER_SENTENCE_STOPS = frozenset(
    "\u0589\u061D\u061E\u061F\u06D4\u0700\u0701\u0702\u07F9\u0837\u0839\u083D\u083E\u0964\u0965\u104A\u104B"
    "\u1362\u1367\u1368\u166E\u1735\u1736\u17D4\u17D5\u1803\u1809\u1944\u1945\u1AA8\u1AA9\u1AAA\u1AAB\u1B4E"
    "\u1B4F\u1B5A\u1B5B\u1B5E\u1B5F\u1B7D\u1B7E\u1B7F\u1C3B\u1C3C\u1C7E\u1C7F\u203C\u203D\u2047\u2048\u2049"
    "\u2CF9\u2CFA\u2CFB\u2E2E\u2E3C\u2E53\u2E54\uA4FF\uA60E\uA60F\uA6F3\uA6F7\uA876\uA877\uA8CE\uA8CF\uA92F"
    "\uA9C8\uA9C9\uAA5D\uAA5E\uAA5F\uAAF0\uAAF1\uABEB\uFE12\uFE15\uFE16\uFE56\uFE57\uFF61\U00010A56"
    "\U00010A57\U00010F55\U00010F56\U00010F57\U00010F58\U00010F59\U00010F86\U00010F87\U00010F88\U00010F89"
    "\U00011047\U00011048\U000110BE\U000110BF\U000110C0\U000110C1\U00011141\U00011142\U00011143\U000111C5"
    "\U000111C6\U000111CD\U000111DE\U000111DF\U00011238\U00011239\U0001123B\U0001123C\U000112A9\U000113D4"
    "\U000113D5\U0001144B\U0001144C\U000115C2\U000115C3\U000115C9\U000115CA\U000115CB\U000115CC\U000115CD"
    "\U000115CE\U000115CF\U000115D0\U000115D1\U000115D2\U000115D3\U000115D4\U000115D5\U000115D6\U000115D7"
    "\U00011641\U00011642\U0001173C\U0001173D\U0001173E\U00011944\U00011946\U00011A42\U00011A43\U00011A9B"
    "\U00011A9C\U00011C41\U00011C42\U00011EF7\U00011EF8\U00011F43\U00011F44\U00016A6E\U00016A6F\U00016AF5"
    "\U00016B37\U00016B38\U00016B44\U00016D6E\U00016D6F\U00016E98\U0001BC9F\U0001DA88"
)
_REFERENCE_SUFFIX = re.compile(r"(?<![\w.])(?:[^\W\d_]|(?i:jr|sr|ft|hr|min|sec))\Z")
_APOSTROPHES = "'‘’ʼ＇"
_NUMBER_POINTS = _TOKEN_POINTS + "٫"
_NUMBER_GROUP_SPACES = "\u00a0\u2007\u2008\u2009\u202f"
_NUMBER_AFFIX_SPACES = " " + _NUMBER_GROUP_SPACES
_NUMBER_SIGNS = "+-−＋﹢﹣－"
_PERCENT = "%٪％﹪‰‱؉؊"
_PRIMES = "′″‴‵‶‷⁗"
# WB11–WB12 (MidNum and MidNumLet), plus ratios, ranges and fractions.
_NUMBER_INFIX = ",;;։،؍٬߸⁄﹐﹔，；:：∶−/／∕" + _APOSTROPHES + _PRIMES
# Unicode Sc through 13.0, plus the symbols assigned in 14.0 and 17.0 when
# the runtime knows them. Avoid a scan of the entire Unicode range at import.
_SC_CLASS = (
    r"[$\u00a2-\u00a5\u058f\u060b\u07fe-\u07ff\u09f2-\u09f3\u09fb\u0af1\u0bf9\u0e3f\u17db"
    r"\u20a0-\u20bf\ua838\ufdfc\ufe69\uff04\uffe0-\uffe1\uffe5-\uffe6\U00011fdd-\U00011fe0\U0001e2ff\U0001ecb0"
    + "".join(c for c in "\u20c0\u20c1" if unicodedata.category(c) == "Sc") + "]"
)
_DECIMAL_MARKS = _NUMBER_POINTS + ",，﹐"
_EXPONENT = rf"[eE][{re.escape(_NUMBER_SIGNS)}]?\d+"
_DIGITS = rf"\d+(?:[{_NUMBER_POINTS}{_NUMBER_INFIX}{_NUMBER_GROUP_SPACES}]\d+)*"
_SPACE_GROUPS = rf"\d{{1,3}}(?:[{_NUMBER_AFFIX_SPACES}]\d{{3}})+(?!\d)"
_NUMBER_RUN = rf"(?:{_SPACE_GROUPS}|{_DIGITS})"
_FRACTION = rf"[{_DECIMAL_MARKS}]\d+"
_QUALIFIED_NUMBER = (
    rf"(?:{_SPACE_GROUPS}{_FRACTION}(?:{_EXPONENT})?|{_NUMBER_RUN}(?:{_EXPONENT}|[{_DECIMAL_MARKS}][-–—]))"
)
_AMOUNT = rf"(?:{_QUALIFIED_NUMBER}|{_NUMBER_RUN}|{_FRACTION}(?:{_EXPONENT})?)"
_AFFIX_GAP = rf"[{_NUMBER_AFFIX_SPACES}]?"
_SIGN = rf"[{re.escape(_NUMBER_SIGNS)}]{_AFFIX_GAP}"
_UNIT_END = r"(?![^\W\d_])"
_CURRENCY = rf"(?:{_SC_CLASS}|(?:USD|EUR|GBP|JPY|CNY|INR|CAD|AUD|CHF){_UNIT_END})"
_PREFIX_SYMBOL = rf"(?:[A-Z]{{1,3}}{_SC_CLASS}|{_CURRENCY}|[{_PERCENT}])"
_PREFIX = rf"{_PREFIX_SYMBOL}{_AFFIX_GAP}"
_AMOUNT_PREFIX = rf"(?:{_SIGN}(?:{_PREFIX})?|{_PREFIX}(?:{_SIGN})?)"
# Match whole unit symbols, never the first letter of a word like "more".
_UNIT = r"(?:[μµnumcdkMGT]?(?:Hz|Pa|mol|Wh|[mglLsAWVJKNΩΩ])|min|h|ft|lb|oz|mph)[²³]?"
_CURRENCY_LETTERS = "元圆圓円"
# In "100 $−.59" the attached symbol starts the second number. In
# "100 € 1234" the space after the symbol lets it finish the first.
_NEXT_AMOUNT = re.compile(rf"{_PREFIX_SYMBOL}?[{re.escape(_NUMBER_SIGNS)}]?[{_DECIMAL_MARKS}]?\d")
_AMOUNT_SUFFIX = (
    rf"{_AFFIX_GAP}(?:[{_PRIMES}{_CURRENCY_LETTERS}℃℉\u3380-\u33df]|°(?:{_AFFIX_GAP}[CFK]{_UNIT_END})?"
    rf"|{_UNIT}(?:/{_UNIT})?{_UNIT_END}|(?:[{_PERCENT}]|{_CURRENCY})(?!{_NEXT_AMOUNT.pattern}))"
)
_PAREN_AMOUNT = rf"\({_AFFIX_GAP}(?:{_AMOUNT_PREFIX})?{_AMOUNT}(?:{_AMOUNT_SUFFIX})?{_AFFIX_GAP}\)"
# Plain "123 456" can be two numbers. Only protect ordinary spaces when
# punctuation, an exponent or an affix indicates a formatted amount.
_FORMATTED_AMOUNT = re.compile(
    rf"(?<!\d)(?:(?:(?:{_AMOUNT_PREFIX})?{_PAREN_AMOUNT}|{_AMOUNT_PREFIX}{_AMOUNT}"
    rf"|{_QUALIFIED_NUMBER})(?:{_AMOUNT_SUFFIX})?|{_NUMBER_RUN}{_AMOUNT_SUFFIX})"
)

# WordBreakProperty.txt (Unicode 17), plus geresh and the vertical two-dot leader.
_MID_LETTER = ":··՟״‧︓﹕：׳︰"
_HEBREW_LETTER = re.compile(r"[\u05d0-\u05ea\u05ef-\u05f2\ufb1d\ufb1f-\ufb4f]")
_HANGUL_NEXT = {"L": ("L", "V", "LV", "LVT"), "LV": ("V", "T"), "V": ("V", "T"),
                "LVT": ("T",), "T": ("T",)}
# Unicode 17 GraphemeBreakProperty.txt (Prepend) and DerivedCoreProperties.txt
# (Indic_Conjunct_Break). General categories alone cannot distinguish these.
_PREPEND = re.compile(
    r"[\u0600-\u0605\u06DD\u070F\u0890-\u0891\u08E2\u0D4E\U000110BD\U000110CD\U000111C2-\U000111C3"
    r"\U000113D1\U0001193F\U00011941\U00011A84-\U00011A89\U00011D46\U00011F02]"
)
_INDIC_LINKERS = (
    "\u094D\u09CD\u0ACD\u0B4D\u0C4D\u0D4D\u1039\u17D2\u1A60\u1B44\u1BAB\uA9C0\uAAF6\U00010A3F\U00011133"
    "\U000113D0\U0001193E\U00011A47\U00011A99\U00011F42"
)
_INDIC_CONSONANT = re.compile(
    r"[\u0915-\u0939\u0958-\u095F\u0978-\u097F\u0995-\u09A8\u09AA-\u09B0\u09B2\u09B6-\u09B9\u09DC-\u09DD"
    r"\u09DF\u09F0-\u09F1\u0A95-\u0AA8\u0AAA-\u0AB0\u0AB2-\u0AB3\u0AB5-\u0AB9\u0AF9\u0B15-\u0B28"
    r"\u0B2A-\u0B30\u0B32-\u0B33\u0B35-\u0B39\u0B5C-\u0B5D\u0B5F\u0B71\u0C15-\u0C28\u0C2A-\u0C39"
    r"\u0C58-\u0C5A\u0D15-\u0D3A\u1000-\u102A\u103F\u1050-\u1055\u105A-\u105D\u1061\u1065-\u1066"
    r"\u106E-\u1070\u1075-\u1081\u108E\u1780-\u17B3\u1A20-\u1A54\u1B0B-\u1B0C\u1B13-\u1B33\u1B45-\u1B4C"
    r"\u1B83-\u1BA0\u1BAE-\u1BAF\u1BBB-\u1BBD\uA989-\uA98B\uA98F-\uA9B2\uA9E0-\uA9E4\uA9E7-\uA9EF"
    r"\uA9FA-\uA9FE\uAA60-\uAA6F\uAA71-\uAA73\uAA7A\uAA7E-\uAA7F\uAAE0-\uAAEA\uABC0-\uABDA\U00010A00"
    r"\U00010A10-\U00010A13\U00010A15-\U00010A17\U00010A19-\U00010A35\U00011103-\U00011126\U00011144"
    r"\U00011147\U00011380-\U00011389\U0001138B\U0001138E\U00011390-\U000113B5\U00011900-\U00011906"
    r"\U00011909\U0001190C-\U00011913\U00011915-\U00011916\U00011918-\U0001192F\U00011A00"
    r"\U00011A0B-\U00011A32\U00011A50\U00011A5C-\U00011A83\U00011F04-\U00011F10\U00011F12-\U00011F33]"
)
# Read past the cut without parsing a whole book.
_REFERENCE_LOOKAHEAD = 256
# One extra character distinguishes a cut inside a word from a complete word.
_STARTER_CHUNKS = re.compile(rf"\s+|\S{{1,{_REFERENCE_LOOKAHEAD + 1}}}")


def _get_hangul_type(char):
    code = ord(char)
    if 0x1100 <= code <= 0x115F or 0xA960 <= code <= 0xA97C:
        return "L"
    if 0x1160 <= code <= 0x11A7 or 0xD7B0 <= code <= 0xD7C6:
        return "V"
    if 0x11A8 <= code <= 0x11FF or 0xD7CB <= code <= 0xD7FB:
        return "T"
    if 0xAC00 <= code <= 0xD7A3:
        return "LV" if (code - 0xAC00) % 28 == 0 else "LVT"
    return None


@lru_cache(maxsize=512)
def _is_reference_extend(char):
    # Cf includes ZWJ and all emoji tag characters. M includes variation selectors.
    category = unicodedata.category(char)
    return category.startswith("M") or category == "Cf" or char in "ﾞﾟ" or "🏻" <= char <= "🏿"


def _get_reference_cluster_ends(text, limit):
    """Collect source offsets through the cut in one pass, using UAX #29 GB6–GB13."""
    ends = {0}
    previous_hangul = None
    regional_count = 0
    base = ""
    linked = False
    for index, char in enumerate(text[:limit + 1]):
        hangul = _get_hangul_type(char)
        regional = "\U0001f1e6" <= char <= "\U0001f1ff"
        if char in _INDIC_LINKERS:
            linked = True
        elif char == "\u200c":
            # A non-joiner stays with the preceding marks but ends a conjunct.
            linked = False
        elif not _is_reference_extend(char):
            if index and not (
                hangul in _HANGUL_NEXT.get(previous_hangul, ())
                or text[index - 1] == "\u200d" or _PREPEND.fullmatch(text[index - 1])
                or (linked and _INDIC_CONSONANT.fullmatch(base) and _INDIC_CONSONANT.fullmatch(char))
                or (regional and regional_count % 2)
            ):
                ends.add(index)
            base, linked = char, False
        regional_count = regional_count + 1 if regional else 0
        previous_hangul = hangul
    return ends


@lru_cache(maxsize=512)
def _is_reference_token_char(char):
    # The modifier letter apostrophe (U+02BC) acts as a joiner here.
    if char == "ʼ" or (is_unspaced_char(char) and unicodedata.east_asian_width(char) != "F"):
        return False
    # Han, kana and Hangul can fill the budget character by character.
    # Other letters and digits, including fullwidth forms, count as one unit.
    return _count_speech_units(char) == 1 or unicodedata.category(char).startswith("M")


def _get_reference_amount_spans(window):
    """Match formatted amounts across marks, then return their original source offsets."""
    if not any(c.isdecimal() for c in window):
        return
    offsets = []
    chars = []
    for index, char in enumerate(window):
        if _is_reference_extend(char):
            continue
        # These small and fullwidth forms each map to one code point.
        if "！" <= char <= "～" or "\ufe50" <= char <= "\ufe6b":
            char = unicodedata.normalize("NFKC", char)
        # A compact script can immediately follow a unit. Other letters
        # continue the word, e.g. the m in "123 mañana" is not a metre.
        if (not char.isascii() and char.isalpha() and char not in _CURRENCY_LETTERS
                and not _is_reference_token_char(char)):
            char = "\0"
        chars.append(char)
        offsets.append(index)
    offsets.append(len(window))
    for amount in _FORMATTED_AMOUNT.finditer("".join(chars)):
        yield offsets[amount.start()], offsets[amount.end()]


def _get_reference_base_end(text, end):
    """Back over the marks after a base character, retaining its source offset."""
    while end and _is_reference_extend(text[end - 1]):
        end -= 1
    return end


def _is_reference_joiner(text, index):
    """Recognize internal punctuation and the point in a leading decimal like .59."""
    if index + 1 >= len(text):
        return False
    char = text[index]
    # A clause dash separates words even when neither side has a space.
    internal = (char in _TOKEN_POINTS or char in _APOSTROPHES
                or (unicodedata.category(char) in {"Pd", "Pc"} and char not in "—–―"))
    if not internal and char not in ('"＂' + _MID_LETTER + _NUMBER_POINTS + _NUMBER_SIGNS
                                     + _NUMBER_INFIX + _NUMBER_GROUP_SPACES):
        return False
    # WB4: inspect the bases around the punctuation, without changing source offsets.
    before, after = _get_reference_base_end(text, index) - 1, index + 1
    while after < len(text) and _is_reference_extend(text[after]):
        after += 1
    if after == len(text):
        return False
    right = text[after]
    if char in _NUMBER_POINTS and right.isdecimal():
        return True
    if before < 0:
        return False
    left = text[before]
    if (char in _NUMBER_SIGNS and left in "eE" and before > 0
            and text[before - 1].isdecimal() and right.isdecimal()):
        return True
    if (char in _NUMBER_INFIX or char in _NUMBER_GROUP_SPACES) and left.isdecimal() and right.isdecimal():
        return True
    if char in '"＂' or char in _MID_LETTER:
        if not (left.isalpha() and right.isalpha()):
            return False
        if char in '"＂':
            # The alphabetic check excludes gaps and punctuation in the presentation block.
            return bool(_HEBREW_LETTER.fullmatch(left) and _HEBREW_LETTER.fullmatch(right))
        internal = True
    return internal and _is_reference_token_char(left) and _is_reference_token_char(right)


def _is_number_affix(char):
    return char in _NUMBER_SIGNS or char in _PERCENT or unicodedata.category(char) == "Sc"


def _get_number_end_before_suffix(text, index):
    """Find the last digit before a suffix, preferring a directly attached prefix in '100 $20'."""
    if index >= len(text) or not _is_number_affix(text[index]):
        return None
    end = index - bool(index and text[index - 1] in _NUMBER_AFFIX_SPACES)
    if not end or not text[end - 1].isdecimal():
        return None
    if end < index and _NEXT_AMOUNT.match(text, index + 1):
        return None
    # A hyphen before whitespace can finish a phrase even after a number.
    if text[index] == "-" and index + 1 < len(text) and text[index + 1].isspace():
        return None
    return end


def _get_reference_word_cut(text, limit, cluster_ends):
    """Back up to the start of a word or number that crosses the cut."""
    prefix = text[:limit]
    start = limit
    # The next character can continue the token directly or through a joiner.
    # A final period can also belong to an abbreviation such as U.S.A.
    continues = _is_reference_token_char(text[limit]) or _is_reference_joiner(text, limit)
    # A percent or currency mark can follow the last digit, with or without a space.
    number_end = _get_number_end_before_suffix(text, limit + (text[limit] in _NUMBER_AFFIX_SPACES))
    if number_end is not None:
        start = number_end
        continues = True
    if continues or text[limit] in _TOKEN_POINTS:
        while start:
            if prefix.endswith("..", 0, start):
                return prefix[:start]
            previous = start - 1
            while previous not in cluster_ends:
                previous -= 1
            # A grouped amount can start with a digit but end with a suffix
            # that separates it from the next word, as in "1 000 €net".
            if not _is_reference_joiner(text, previous) and (
                    not _is_reference_token_char(text[previous]) or (
                        text[previous].isdecimal() and _is_number_affix(text[start - 1]))):
                break
            start = previous
        if not continues:
            # Only a dotted initialism needs the pending point to finish the token.
            bases = "".join(char for char in prefix[start:] if not _is_reference_extend(char))
            parts = re.split(rf"[{re.escape(_TOKEN_POINTS)}]", bases)
            if len(parts) < 2 or not all(len(part) == 1 and part.isalpha() for part in parts):
                return prefix.rstrip()

    if start < limit or prefix[-1].isspace() or (not continues and not text[limit].isspace()):
        return prefix[:start].rstrip()
    left = next((c for c in reversed(prefix) if not _is_reference_extend(c)), " ")
    right = _NEXT_NONSPACE.search(text, limit)
    if not right or any(unicodedata.category(c).startswith("P") for c in (left, right[0])):
        return prefix.rstrip()
    # Fall back to a space only if it does not split an amount like "$ 100" or "100 %".
    space = prefix.rfind(" ")
    if (space > 0 and space in cluster_ends and not prefix[-1].isdecimal() and not _is_number_affix(prefix[-1])
            and _get_number_end_before_suffix(text, space + 1) is None):
        return prefix[:space].rstrip()
    return prefix.rstrip()


def _is_compact_reference_char(char):
    """Recognize scripts that can meet a stop without a space, independently of speech weights."""
    return _count_speech_units(char) == 4 or (char.isalpha() and (
        unicodedata.east_asian_width(char) == "H"
        or unicodedata.name(char, "").startswith(("THAI ", "LAO ", "MYANMAR ", "KHMER ", "TAI THAM "))))


def _is_reference_opening_mark(char):
    return char in _STRAIGHT_QUOTES or unicodedata.category(char) in {"Ps", "Pi"}


def _get_reference_url_spans(text, window_end):
    """Find URI spans without treating balanced path parentheses as prose delimiters."""
    end = 0
    for match in _URL_START.finditer(text, 0, window_end):
        if match.start() < end:
            continue
        start = end = match.end()
        if match[0].endswith("://"):
            host = _URL_IP_LITERAL.match(text, start)
            if host:
                end = host.end()
        single_quoted = match.start() > 0 and text[match.start() - 1] == "'"
        in_resource = False
        compact_end = end
        parentheses = 0
        opener = end
        # Only an open parenthesis needs a decision beyond the sentence window.
        while end < len(text) and (end < window_end or parentheses):
            char = text[end]
            if char == "(":
                if not parentheses:
                    opener = end
                parentheses += 1
            elif char == ")" and parentheses:
                parentheses -= 1
            elif char.isspace() or char in _URL_DELIMITERS:
                break
            elif char in "/?#":
                in_resource = True
            elif char == "'":
                if single_quoted and not _URL_QUOTE_AHEAD.match(text, end + 1):
                    break
                if end >= compact_end and _is_compact_reference_char(text[end + 1:end + 2]):
                    if not in_resource:
                        break
                    if not parentheses:
                        # Reuse the same evidence for every apostrophe in this part.
                        tail = _URL_COMPACT_TAIL.match(text, end + 1, window_end)
                        if not tail:
                            break
                        compact_end = tail.end()
            end += 1
        if parentheses:
            end = opener
        yield start, end


def _is_reference_possessive(window, opener, pos, end):
    """In ‘the dogs’ coats’, look for the actual closer before the stop."""
    if (window[pos] not in "'’" or window[pos - 1] not in "sS" or pos + 1 >= end
            or not window[pos + 1].isspace()):
        return False
    for later in range(pos + 1, end):
        char = window[later]
        if char in _REFERENCE_QUOTES[opener]:
            if not _is_reference_joiner(window, later):
                return not window[later - 1].isspace()
        elif char == opener:
            break
    return False


def _get_closed_reference_pairs(window, mapped_prefix, start, marks):
    """Find closed quotes and asides in the bounded clause context."""
    openings = []
    quotes = []
    pairs = {}
    for pos in marks[bisect_left(marks, start):]:
        char = window[pos]
        if char in _REFERENCE_CLOSERS and openings:
            # A closing quote can enclose an unmatched literal bracket.
            quote = char in _REFERENCE_QUOTE_CLOSERS
            index = quotes[-1] if quote and quotes else len(openings) - 1
            opening = openings[index]
            opener = window[opening]
            opens_quote = False
            if (opener in "„‚" and char in "“‘"
                    and (window[pos - 1].isspace() or mapped_prefix[pos - 1] == "(")):
                gap = pos
                while gap > opening + 1 and mapped_prefix[gap - 1].isspace():
                    gap -= 1
                following = window[pos + 1:pos + 2]
                # Compact narration can attach directly to a spaced closer.
                closes_stop = (mapped_prefix[gap - 1] in CLOSERS + _REFERENCE_STOPS + _STOP_EXTEND
                               and _is_compact_reference_char(following))
                opens_quote = ((following.isalnum() and not closes_stop)
                               or window.find(_REFERENCE_QUOTES[char], pos + 2, len(mapped_prefix)) >= 0)
            if char in _REFERENCE_PAIRS[opener] and not opens_quote and not _is_reference_joiner(window, pos):
                if _is_reference_possessive(window, opener, pos, len(mapped_prefix)):
                    continue
                if quote:
                    quotes.pop()
                pairs[pos] = opening
                del openings[index:]
                continue
        if mapped_prefix[pos] == "(" and char in _REFERENCE_PAIRS:
            if char in _REFERENCE_QUOTES:
                quotes.append(len(openings))
            openings.append(pos)
    return pairs


def _is_reference_greek_question(window, mapped_prefix, marks):
    """Read the semicolon as a question mark in a Greek clause."""
    index = len(mapped_prefix)
    start = max(0, index - _REFERENCE_LOOKAHEAD)
    pairs = None
    clause = []
    pos = index
    while pos > start:
        pos -= 1
        # Most clauses end before we reach a closing mark.
        if window[pos] in _REFERENCE_CLOSERS:
            if pairs is None:
                pairs = _get_closed_reference_pairs(window, mapped_prefix, start, marks)
            if pos in pairs:
                pos = pairs[pos]
                clause.append(" ")
                continue
        char = mapped_prefix[pos]
        # A heading can meet its text at a colon without a space. Keep
        # numeric separators such as the colon in a time inside the clause.
        if char == "(" or (char in ":：" and window[pos + 1].isalpha()):
            break
        if (char in _REFERENCE_STOPS + ";;:：" and not _is_reference_joiner(window, pos)
                and (char != "." or not _is_abbreviation(window, pos, _REFERENCE_ABBREVIATIONS, None))):
            break
        clause.append(window[pos])
    # Count accented words once without changing the source offsets.
    words = _QUESTION_CONTEXT_WORD.findall(unicodedata.normalize("NFC", "".join(reversed(clause))))
    scripts = [
        unicodedata.name(word[0], "").startswith("GREEK ") for word in words if word.isalpha()
    ]
    if not scripts:
        return False
    greek = sum(scripts)
    return greek * 2 > len(scripts) or (greek * 2 == len(scripts) and scripts[0])


def _get_reference_sentence_window(text, window_end, limit):
    """Map punctuation to its role without moving source offsets."""
    window = text[:window_end]
    chars = []
    marks = []
    quoted = set()
    for i, char in enumerate(window):
        previous = chars[-1] if chars else " "
        # Recheck only delimiters when a later mark resolves a nested quote.
        if char in _REFERENCE_PAIRS or char in _REFERENCE_CLOSERS:
            marks.append(i)
        if char in _STRAIGHT_QUOTES and not _is_reference_joiner(window, i):
            # Close an existing quotation first. Otherwise a bare mark before a
            # word opens it. After a stop a later matching mark can distinguish
            # an attached opener from a lone closer, even if the quote is long.
            following = window[i + 1:i + 2]
            attached = following and (following.isalnum() or _is_reference_extend(following)
                                      or _is_reference_opening_mark(following) or following in _INVERTED_STOPS)
            if char in quoted:
                quoted.remove(char)
            elif (previous.isspace() or previous in "(,:;，：；—–" or _is_compact_reference_char(following)
                  or (attached and (previous not in CLOSERS + _REFERENCE_STOPS + _STOP_EXTEND
                                    or text.find(char, i + 2) != -1))):
                quoted.add(char)
                char = "("
        if (char in _INVERTED_STOPS or unicodedata.category(char) in {"Ps", "Pi"}
                or (previous == "(" and _is_reference_extend(char))):
            char = "("
        elif previous in _REFERENCE_STOPS + _STOP_EXTEND and _is_reference_extend(char):
            char = _STOP_EXTEND
        elif (char in _OTHER_SENTENCE_STOPS or (char in ";;" and _is_reference_greek_question(window, chars, marks))) and (
                not _is_reference_joiner(window, i)):
            char = "。"
        elif char in _TOKEN_POINTS:
            char = "."
        elif char in "⋯︙‥":
            char = "…"
        elif (previous in CLOSERS + _REFERENCE_STOPS + _STOP_EXTEND and
              (unicodedata.category(char) in {"Pe", "Pf"} or char in "＂＇" or _is_reference_extend(char))):
            char = ")"
        chars.append(char)
        # A word past the cut ends any stop run and its trailing closers.
        # Keep the full source window for deciding the roles of earlier marks.
        if i >= limit and char.isalnum():
            break
        # Keep a paired closer and any space before it with the stop.
        if window[i] in _REFERENCE_CLOSERS and (char == "(" or previous.isspace()):
            gap = i
            while gap and chars[gap - 1].isspace():
                gap -= 1
            if (gap and chars[gap - 1] in CLOSERS + _REFERENCE_STOPS + _STOP_EXTEND
                    and i in _get_closed_reference_pairs(window, chars, max(0, i - _REFERENCE_LOOKAHEAD), marks)):
                chars[gap:] = ")" * (i - gap + 1)
    return "".join(chars)


def _is_reference_starter(text, end, quoted):
    """Require a separate sentence starter, not another initial or a compound surname."""
    starter = _get_sentence_starter(text, end)
    if not starter or starter.end() == len(text):
        return False
    word, index = starter[1], starter.end()
    adjacent = text[index]
    if (adjacent.isspace() or adjacent in "!?" or (adjacent == "," and word in _COMMA_STARTERS)
            or (adjacent == "." and word in _DISCOURSE_STARTERS)
            or (word in _RANK_PRONOUNS and _RANK_PRONOUN_CONTRACTION.match(text, index))):
        return True
    # A bare possessive surname can begin with a pronoun, as in "He's deputy".
    if word not in _IS_OR_HAS_STARTERS:
        return False
    predicate = _RANK_IS_CONTRACTION.match(text, index)
    if predicate and (not predicate[0].endswith("ing") or _has_rank_progressive_complement(
            text, predicate.end(), "progressive", starter.start(1))):
        return True
    contraction = _IS_OR_HAS_CONTRACTION.match(text, index)
    if not contraction or not (quoted or word == "It"):
        return False
    if contraction.end() == len(text):
        return True
    after = text[contraction.end()]
    return after.isspace() or unicodedata.category(after) in {"Pe", "Pf", "Po"}


def _has_compact_reference_neighbor(text, index, step):
    """Check for compact text adjoining an attached number or capital-letter code."""
    while 0 <= index < len(text):
        char = text[index]
        if _is_compact_reference_char(char):
            return True
        if not (char.isdecimal() or (char.isascii() and char.isupper()) or _is_reference_extend(char)
                or (char == "/" and _is_reference_joiner(text, index))):
            break
        index += step
    return False


def _get_reference_starter_context(text, start):
    """Read bounded sentence evidence even if a source line has large gaps."""
    chunks = []
    remaining = _REFERENCE_LOOKAHEAD
    for match in _STARTER_CHUNKS.finditer(text, start):
        first, end = match.span()
        space = text[first].isspace()
        chunk = " " if space else text[first:min(end, first + remaining)]
        chunks.append(chunk)
        remaining -= len(chunk)
        if not remaining:
            # Keep an unfinished word or clause from looking complete at the cap.
            consumed = end if space else first + len(chunk)
            if consumed < len(text):
                chunks.append("x" if consumed < end else "\0")
            break
    return "".join(chunks)


def _get_reference_option_anchor(text, left):
    """Find the word before padding, brackets, or emoji at a compact stop."""
    closers = []
    option = None
    while left >= 0:
        char = text[left]
        if closers and closers[-1] in _REFERENCE_PAIRS.get(char, ""):
            closers.pop()
        elif char in _REFERENCE_CLOSERS:
            closers.append(char)
        elif "A" <= char <= "Z":
            # A/B and ( A ) can both follow compact text. Keep the option
            # itself as the anchor if the brackets do not enclose it.
            if left >= 2 and text[left - 1] == "/" and "A" <= text[left - 2] <= "Z":
                left -= 1
            elif not closers:
                break
            elif option is None:
                option = left
        elif not (char.isspace() or _is_reference_extend(char) or unicodedata.category(char) == "So"
                  or _KEYCAP_EMOJI.match(text, left)):
            break
        left -= 1
    if option is not None and (closers or left < 0 or not _is_compact_reference_char(text[left])):
        return option
    return left


def _is_terminal_reference_stop(text, match, window, stop):
    """Check the source on both sides of a possible sentence end."""
    dot, end = _get_reference_base_end(text, match.start("stop")), match.end()
    # A symbol can follow a closed quote or an explicit question or exclamation.
    # A period still needs the abbreviation check below.
    before_symbol = (end > match.end("stop") or stop.endswith(("!", "?"))) and (
        unicodedata.category(text[end]) == "So" or "ARROW" in unicodedata.name(text[end], "")
        or _KEYCAP_EMOJI.match(text, end) is not None
        or _EMPHASIZED_START.match(text, end, end + _REFERENCE_LOOKAHEAD) is not None)
    if not text[end].isspace() and window[end] != "(" and not before_symbol:
        if not dot or not text[end].isalnum():
            return False
        before, after = text[dot - 1], text[end]
        # A fullwidth point can join a dotted code or introduce a fraction like ．５９.
        if stop.endswith(("!", "?", "…", "..")) or (
                text[match.start()] == "．" and not _is_reference_joiner(text, match.start())):
            left = _get_reference_option_anchor(text, dot - 1) if stop.endswith(("!", "?")) else dot - 1
            return left >= 0 and text[left].isalnum() and (
                _has_compact_reference_neighbor(text, left, -1)
                or _has_compact_reference_neighbor(text, end, 1))
        # An attached Latin initial can complete a compact sentence. Keep
        # periods before digits and inside dotted tokens out of this rule.
        left = _get_reference_base_end(text, dot - 1)
        return (stop == "." and before.isascii() and before.isupper() and left > 0
                and _is_compact_reference_char(text[left - 1]) and _is_compact_reference_char(after))
    if stop != "." or not _is_abbreviation(text, dot, _REFERENCE_ABBREVIATIONS, None):
        return True
    # A quoted starter can follow a long gap. Leave the abbreviation at its source offset.
    start, quoted = end, False
    while start < len(text):
        char = text[start]
        if _is_reference_opening_mark(char):
            quoted = True
        elif not char.isspace() and not _is_reference_extend(char):
            break
        start += 1
    terminal_suffix = _REFERENCE_SUFFIX.search(text, max(0, dot - 3), dot) is not None
    russian_start = _REFERENCE_RUSSIAN_START.match(text, start, start + _REFERENCE_LOOKAHEAD)
    if russian_start:
        predicate = _REFERENCE_RUSSIAN_PREDICATE.search(text, max(0, dot - _REFERENCE_LOOKAHEAD), dot)
        # A capitalized subject can also introduce a title and surname.
        if predicate and (not predicate["possible_subject"] or russian_start["clause"]):
            return True
    if terminal_suffix and start < len(text) and (
            text[start] in _INVERTED_STOPS or (text[end].isspace() and text[start].isdecimal())):
        return True
    # A modifier letter apostrophe otherwise hides the word boundary from the shared starter check.
    starter_context = _get_reference_starter_context(text, start).replace("ʼ", "’")
    text = text[:end] + " " + starter_context
    if not _is_reference_starter(text, end, quoted):
        return False
    return (terminal_suffix or _is_terminal_acronym(text, dot, end)
            or _is_confident_tts_sentence_start(text, dot, end, accept_terminal_abbreviations=True, explicit_stop=False))


def get_bounded_sample(text, max_chars, latest_boundary=False):
    """Return ``text`` cut to at most ``max_chars``, at a sentence end when possible.

    The first sentence end is used unless ``latest_boundary`` asks for the last
    one that fits, which keeps as much of a long line as the limit allows.
    Return an empty string if avoiding a partial token leaves no text.
    """
    if len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""
    cluster_ends = _get_reference_cluster_ends(text, max_chars)
    window = text[:max_chars + _REFERENCE_LOOKAHEAD]
    # The last-space fallback can land inside an amount even when all of it fits.
    for start, end in _get_reference_amount_spans(window):
        if start >= max_chars:
            break
        cluster_ends.difference_update(range(start + 1, end))
    while max_chars not in cluster_ends:
        max_chars -= 1
    if not max_chars:
        return ""
    prefix = text[:max_chars]
    boundary = None
    rejected_ending = None
    sentence_window = _get_reference_sentence_window(text, len(window), max_chars)
    url_spans = tuple(_get_reference_url_spans(text, len(window)))
    for match in _REFERENCE_END.finditer(sentence_window):
        start, end = match.span()
        if start >= max_chars:
            break
        if any(left <= start and match.end("stop") < right for left, right in url_spans):
            continue
        if end > match.end("stop"):
            following_mark = _NEXT_NONSPACE.search(window, end)
            if following_mark and following_mark[0] in ";;,:—–":
                # Leave the boundary to the outer clause, including a Greek question.
                continue
        stop = match["stop"].replace(_STOP_EXTEND, "")
        # The lookahead lets us fit the run and its closers as one span.
        if end > max_chars:
            source_marks = text[start:match.end("stop")]
            # The original CJK stops may end before optional closing marks.
            # Repeated ideographic periods may also fill the available range.
            if (len(stop) == 1 and source_marks[0] in _STRONG_REFERENCE_STOPS
                    and match.end("stop") <= max_chars) or source_marks == "。" * len(stop):
                end = max_chars
            else:
                if len(stop) > 1 or stop == "…":
                    rejected_ending = (start, end)
                break
        if end not in cluster_ends:
            continue
        strong = any(char in _STRONG_REFERENCE_STOPS for char in stop)
        if not strong and stop.endswith(("..", "…")):
            following = _NEXT_NONSPACE.search(text, end)
            if following and following[0].islower():
                rejected_ending = (start, end)
                continue
        if not strong and not _is_terminal_reference_stop(text, match, sentence_window, stop):
            continue
        boundary = end
        if not latest_boundary:
            break
    if boundary is not None:
        return prefix[:boundary]
    sample = _get_reference_word_cut(text, max_chars, cluster_ends)
    if rejected_ending is not None:
        start, end = rejected_ending
        if len(sample) <= end:
            sample = prefix[:start].rstrip()
    # A word or ellipsis cut can leave nested openers, including their combining marks.
    end = len(sample)
    while end and (end not in cluster_ends or sentence_window[end - 1] == "(" or text[end - 1].isspace()):
        end -= 1
    return sample[:end]


DESIGN_TEXT_MIN_CHARS = 12
DESIGN_TEXT_MAX_CHARS = 500
# How many voices one Design click may make from a chosen line (#1313).
DESIGN_COUNT_MAX = 100


def get_design_text_range(config):
    """-> (min_chars, max_chars) for Voice Design text from an app config dict (#1232)."""
    tts = (config or {}).get("tts") or {}
    def bounded(key, default):
        try:
            return max(1, min(int(tts.get(key, default)), DESIGN_TEXT_MAX_CHARS))
        except (TypeError, ValueError):
            return default
    max_chars = bounded("design_text_max_chars", DESIGN_TEXT_MAX_CHARS)
    return min(bounded("design_text_min_chars", DESIGN_TEXT_MIN_CHARS), max_chars), max_chars


def get_design_text_candidates(lines, min_chars=DESIGN_TEXT_MIN_CHARS, max_chars=DESIGN_TEXT_MAX_CHARS,
                               *, spoken_limit=False):
    """Return the lines a voice may be designed from (#1232).

    Lines longer than ``max_chars`` are cut at a sentence end. Lines inside the
    range are returned in source order. When none are, the result is the one
    longest line below ``min_chars``, never a longer one.
    Automatic personas also use the spoken budget for numbered passages.
    """
    bounded = []
    for line in lines or []:
        if not isinstance(line, str) or not line.strip():
            continue
        text = (_get_bounded_passage(line.strip(), min_chars, max_chars) if spoken_limit
                else get_bounded_sample(line.strip(), max_chars, latest_boundary=True))
        if text and not get_unsafe_text_controls(text) and text not in bounded:
            bounded.append(text)
    in_range = [text for text in bounded if min_chars <= len(text) <= max_chars]
    if in_range:
        return in_range
    shorter = [text for text in bounded if len(text) < min_chars]
    return [max(shorter, key=len)] if shorter else []


def get_selectable_design_texts(lines):
    """Every distinct line, cut to the design cap, in source order: the texts a
    user may pick to design a voice from (#1232)."""
    return get_design_text_candidates(lines, 1, DESIGN_TEXT_MAX_CHARS)


REF_CANDIDATES_MAX = 12
REF_TEXT_MIN_CHARS = 260
REF_TEXT_MAX_CHARS = 340
REF_NARRATION_REACH = 30
REF_CANDIDATES_NOT_LISTED = (
    "(No numbered list in this request: copy 'ref_text' exactly from one character line.)"
)
_LATIN = re.compile(r"[A-Za-z]")


def is_unspaced_char(char):
    """True for Chinese and Japanese text and punctuation. Korean puts spaces between words."""
    if not char:
        return False
    code = ord(char)
    return (0x3000 <= code <= 0x30FF or 0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFF9F
            or 0x20000 <= code <= 0x2FA1F)


def join_reference_lines(first, second):
    """Join two passages; Chinese and Japanese boundaries need no inserted space."""
    if not first:
        return second
    if not second:
        return first
    separator = "" if is_unspaced_char(first[-1]) or is_unspaced_char(second[0]) else " "
    return first + separator + second


def is_hard_to_hear(passage):
    """True for text with digits (ASCII or Unicode) or Latin mixed with another alphabet."""
    if not isinstance(passage, str):
        return False
    if any(char.isdigit() for char in passage):
        return True
    if _LATIN.search(passage):
        # A modifier letter such as the apostrophe U+02BC belongs to the word it is in.
        return any(char.isalpha() and unicodedata.category(char) != "Lm"
                   and "LATIN" not in unicodedata.name(char, "") for char in passage)
    return False


def _get_spread_items(items, limit):
    if limit <= 0:
        return []
    if len(items) <= limit:
        return list(items)
    if limit == 1:
        return [items[0]]
    step = len(items) - 1
    indices = [index * step // (limit - 1) for index in range(limit)]
    return [items[index] for index in indices]


def get_spoken_length(text):
    """Length of ``text`` with Han, kana and Hangul counted as four characters.

    260 Latin letters are about 20 seconds of speech and 260 Han characters over
    a minute, so the target length uses the weights of the audio duration checks.
    """
    text = unicodedata.normalize("NFC", text)
    return len(text) + _count_speech_units(text) - sum(char.isalnum() for char in text)


def _is_target_length(text, min_chars, max_chars):
    """True when a passage inside the design range is long enough for a good reference clip."""
    return len(text) >= min_chars and (
        len(text) >= max_chars or get_spoken_length(text) >= REF_TEXT_MIN_CHARS)


def _is_over_target(text, min_chars, max_chars):
    """True when a join is past the design range or speaks longer than the target.

    A larger configured minimum gets the same slack, so whole lines can still reach it.
    """
    return len(text) > max_chars or (
        len(text) * REF_TEXT_MIN_CHARS > min_chars * REF_TEXT_MAX_CHARS
        and get_spoken_length(text) > REF_TEXT_MAX_CHARS)


def _get_bounded_passage(line, min_chars, max_chars):
    """Cut a line to the design range, and to the speech length that range allows a Latin line."""
    # Choose one cut against the original line so both limits see the same next sentence.
    limit = min(len(line), max_chars)
    longest = max(max_chars, DESIGN_TEXT_MAX_CHARS)
    if get_spoken_length(line[:limit]) > longest:
        # Measure source prefixes so NFC composition never changes the cut offset.
        spoken = bisect_right(range(1, limit + 1), longest,
                              key=lambda end: get_spoken_length(line[:end].rstrip()))
        limit = min(limit, max(min_chars, spoken))
    return get_bounded_sample(line, limit, latest_boundary=True)


def _order_ref_candidates(candidates, max_candidates, min_chars, max_chars):
    """Fill the list from target-length passages before shorter ones within clean and hard groups.

    Each tier is spread over the book by itself so a main character's many short
    lines cannot push out longer passages.
    """
    selected = []
    for hard in (False, True):
        group = [text for text in candidates if is_hard_to_hear(text) is hard]
        for target in (True, False):
            tier = [text for text in group if _is_target_length(text, min_chars, max_chars) is target]
            remaining = max_candidates - len(selected)
            if remaining <= 0:
                return selected
            selected.extend(_get_spread_items(tier, remaining))
    return selected


def _build_ref_passages(lines, min_chars, max_chars):
    ordered = []
    for line in lines or []:
        if not isinstance(line, str) or not line.strip():
            continue
        text = _get_bounded_passage(line.strip(), min_chars, max_chars)
        if text and not get_unsafe_text_controls(text):
            ordered.append(text)
    seen = set()
    preferred = []
    short_singles = []
    for pos, text in enumerate(ordered):
        if min_chars <= len(text) <= max_chars and text not in seen:
            seen.add(text)
            if _is_target_length(text, min_chars, max_chars):
                preferred.append((pos, text))
            else:
                short_singles.append(text)
    short_joined = []
    index = 0
    while index < len(ordered):
        if _is_target_length(ordered[index], min_chars, max_chars):
            index += 1
            continue
        total = ordered[index]
        end = index + 1
        while end < len(ordered) and not _is_target_length(total, min_chars, max_chars):
            merged = join_reference_lines(total, ordered[end])
            if _is_over_target(merged, min_chars, max_chars):
                break
            total = merged
            end += 1
        if end - index >= 2 and min_chars <= len(total) <= max_chars:
            if total not in seen:
                seen.add(total)
                if _is_target_length(total, min_chars, max_chars):
                    preferred.append((index, total))
                else:
                    short_joined.append(total)
            index = end
        else:
            index += 1
    preferred.sort(key=lambda item: item[0])
    candidates = [text for _, text in preferred] + short_singles + short_joined
    if not candidates:
        shorter = [text for text in ordered if len(text) < min_chars]
        if shorter:
            candidates = [max(shorter, key=len)]
    return candidates


def get_ref_choice_candidates(lines, min_chars=DESIGN_TEXT_MIN_CHARS, max_chars=DESIGN_TEXT_MAX_CHARS,
                              *, narration_lines=None, max_candidates=REF_CANDIDATES_MAX):
    """Return candidate passages for index-based persona reference selection.

    Target-length passages (single lines or adjacent joins toward 260-340 chars,
    fewer in compact scripts: see get_spoken_length) fill the list first, spread
    over the book. Shorter single lines and shorter joins only take remaining
    slots, and hard-to-hear passages (digits, codes, mixed scripts) follow in
    the same two-tier order. Clean nearby narration is
    used only when the speaker has no clean dialogue candidate in the configured
    design range.
    """
    limit = REF_CANDIDATES_MAX if max_candidates is None else max(1, int(max_candidates))
    dialogue = _build_ref_passages(lines, min_chars, max_chars)
    clean_dialogue = [text for text in dialogue
                      if min_chars <= len(text) <= max_chars and not is_hard_to_hear(text)]
    if clean_dialogue:
        return _order_ref_candidates(dialogue, limit, min_chars, max_chars)
    if narration_lines:
        narration = _build_ref_passages(narration_lines, min_chars, max_chars)
        clean_narration = [text for text in narration
                           if min_chars <= len(text) <= max_chars and not is_hard_to_hear(text)]
        if clean_narration:
            return _order_ref_candidates(clean_narration, limit, min_chars, max_chars)
    return _order_ref_candidates(dialogue, limit, min_chars, max_chars)


def format_ref_choice_candidates(candidates):
    """Render candidates as a 1-based numbered list for a persona prompt."""
    return "\n".join(f"{number}. {text}" for number, text in enumerate(candidates or [], 1))


def validate_compiled_persona_payload(payload, samples, ref_candidates=None):
    """Reject fabricated, paraphrased, or stitched reference dialogue."""
    candidates = list(ref_candidates) if ref_candidates is not None else None
    result = validate_persona_payload(payload, ref_candidates=candidates)
    allowed = list(samples)
    if candidates:
        allowed.extend(text for text in candidates if text not in allowed)
    if result["ref_text"] not in allowed:
        raise ValueError("ref_text must exactly copy one supplied reference sample")
    return result
