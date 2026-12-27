"""Shared constants, dot-prefix scanner, and language helpers for Qwen alignment.

Pure builtins leaf extracted from ``qwen_align`` (#4261 Linia).
"""

MAX_ALIGN_SECONDS = 180.0
# Proven sequential scheduling (parent diagnostics v4/v6): an estimated
# 20-second text target with a 3-second audio tail, grown in 3-second
# steps by the worker against the measured previous-end cursor. These
# values only *schedule* inference; clips come from actual model tokens.
DEFAULT_WINDOW_TARGET_SECONDS = 20.0
WINDOW_TAIL_SECONDS = 3.0
WINDOW_GROWTH_SECONDS = 3.0
MAX_SEQUENTIAL_CALLS_PER_WINDOW = 64
MAX_TOKENS_PER_SLICE = 20000
MAX_TEXT_CHARS = 20000

# The forced aligner covers 11 languages (HF model card); the ASR models
# support more, but only these are valid for forced alignment here.
SUPPORTED_ALIGNER_LANGUAGES = (
    "Chinese", "English", "Cantonese", "French", "German", "Italian",
    "Japanese", "Korean", "Portuguese", "Russian", "Spanish",
)

_LANGUAGE_NAMES = {
    "en": "English", "eng": "English",
    "de": "German", "deu": "German", "ger": "German",
    "fr": "French", "fra": "French", "fre": "French",
    "es": "Spanish", "spa": "Spanish",
    "it": "Italian", "ita": "Italian",
    "pt": "Portuguese", "por": "Portuguese",
    "ru": "Russian", "rus": "Russian",
    "zh": "Chinese", "zho": "Chinese", "chi": "Chinese",
    "ja": "Japanese", "jpn": "Japanese",
    "ko": "Korean", "kor": "Korean",
    "yue": "Cantonese", "cantonese": "Cantonese",
}

TERMINATORS = ".!?…。！？"
CLOSERS = "\"'”’)]}）」』»"

DOTTED_TITLE_PREFIXES = frozenset({"mr", "mrs", "ms", "dr"})
_ABBREVIATIONS = DOTTED_TITLE_PREFIXES | frozenset(
    ("prof", "sr", "jr", "st", "vs", "etc",
     "fig", "no", "vol", "ch", "chap", "ed", "al", "inc", "ltd", "co",
     "corp", "dept", "univ", "approx", "est", "min", "max", "sec", "hr",
     "mt", "ft", "ave", "blvd", "rd", "gen", "col", "capt", "lt", "sgt")
)

# The aligner treats these as abbreviations because a missed split there only
# coarsens highlighting. A TTS chunk boundary is different: missing one cuts
# the audio mid-sentence (#2465). A caller may therefore accept "no." and
# "etc." as sentence ends when a high-confidence opener follows, while every
# other abbreviation stays protected (St. John, No. 3, Dr. Vale, decimals and
# dotted acronyms never qualify).
_TTS_AMBIGUOUS_ABBREVIATIONS = frozenset({"no", "etc"})

# #2495: these abbreviations can also end a sentence, but only in one narrow
# position. A clock mark has to follow a numeral ("5 p.m."), so a lowercase
# inline use or an unclocked mark gains no new TTS promotion. A company suffix
# has to follow another token and be followed by a high-confidence opener;
# "Vale Co. supplies" and "Vale Co. Ltd." both stay together, and a suffix at
# the start of a bounded continuation is not promoted. Titles, numbers and
# dotted acronyms are deliberately absent and retain their existing
# protections.
_TTS_TIME_ABBREVIATIONS = frozenset({"a.m", "p.m"})
_TTS_COMPANY_SUFFIXES = frozenset({"co", "inc", "ltd", "corp"})
_MAX_ABBREVIATION_LEN = max(len(item) for item in _ABBREVIATIONS)
_MAX_TTS_ABBREVIATION_LEN = max(
    len(item)
    for item in (_TTS_COMPANY_SUFFIXES | _TTS_AMBIGUOUS_ABBREVIATIONS | _TTS_TIME_ABBREVIATIONS)
)

# Single-pass DFA tables for token and acronym prefixes ending before a period.
# _DOTTED_* tracks whether text[tok_start:dot_index].strip(".") matches
# (?:[A-Za-z]\.)+[A-Za-z] inside an [isalnum/./-] run:
#   0=empty, 1=A, 2=A., 3=(A.)+A, 4=(A.)+A., 5=(A.)+A.{2,}, 6=dead.
# _ACRO_* tracks whether text[acro_start:dot_index + 1] matches (?:[A-Z]\.){2,}
# inside an [isalpha/.] run (state 3 before the dot means exact match):
#   0=empty, 1=A, 2=(A.)+, 3=(A.)+A, 4=dead.
_DOTTED_ON_DOT = (0, 2, 6, 4, 5, 5, 6)
_DOTTED_ON_ASCII_LETTER = (1, 6, 3, 6, 3, 6, 6)
_ACRO_ON_DOT = (4, 2, 4, 2, 4)
_ACRO_ON_ASCII_UPPER = (1, 4, 3, 4, 4)


def _get_max_abbreviation_len(additional_abbreviations):
    if type(additional_abbreviations) not in (tuple, list, set, frozenset, dict):
        return None
    max_len = _MAX_ABBREVIATION_LEN
    for item in additional_abbreviations:
        if type(item) is not str:
            return None
        if len(item) > max_len:
            max_len = len(item)
    return max_len


class _DotPrefixScanner:
    """Single-pass tracker for token and acronym prefixes before each period."""

    __slots__ = (
        "_text", "_pos", "tok_start", "raw_start", "raw_end", "raw_len",
        "_last_non_dot", "_dotted", "_acro", "is_dotted_letters", "is_acronym_prefix",
    )

    def __init__(self, text):
        self._text = text
        self._pos = 0
        self.tok_start = 0
        self.raw_start = -1
        self.raw_end = 0
        self.raw_len = 0
        self._last_non_dot = -1
        self._dotted = 0
        self._acro = 0
        self.is_dotted_letters = False
        self.is_acronym_prefix = False

    def advance(self, limit):
        text = self._text
        pos = self._pos
        tok_start = self.tok_start
        raw_start = self.raw_start
        last_non_dot = self._last_non_dot
        dotted = self._dotted
        acro = self._acro
        dotted_dot = _DOTTED_ON_DOT
        dotted_letter = _DOTTED_ON_ASCII_LETTER
        acro_dot = _ACRO_ON_DOT
        acro_upper = _ACRO_ON_ASCII_UPPER
        while pos < limit:
            ch = text[pos]
            if ch == ".":
                dotted = dotted_dot[dotted]
                acro = acro_dot[acro]
            elif "A" <= ch <= "Z":
                if raw_start < 0:
                    raw_start = pos
                last_non_dot = pos
                dotted = dotted_letter[dotted]
                acro = acro_upper[acro]
            elif "a" <= ch <= "z":
                if raw_start < 0:
                    raw_start = pos
                last_non_dot = pos
                dotted = dotted_letter[dotted]
                acro = 4
            elif ch == "-":
                if raw_start < 0:
                    raw_start = pos
                last_non_dot = pos
                dotted = 6
                acro = 0
            elif ch.isalnum():
                if raw_start < 0:
                    raw_start = pos
                last_non_dot = pos
                dotted = 6
                acro = 4 if ch.isalpha() else 0
            else:
                tok_start = pos + 1
                raw_start = -1
                last_non_dot = -1
                dotted = 0
                acro = 0
            pos += 1
        self._pos = pos
        self.tok_start = tok_start
        self.raw_start = raw_start
        self._last_non_dot = last_non_dot
        self._dotted = dotted
        self._acro = acro
        if raw_start >= 0:
            self.raw_end = last_non_dot + 1
            self.raw_len = last_non_dot - raw_start + 1
        else:
            self.raw_end = 0
            self.raw_len = 0
        self.is_dotted_letters = dotted in (3, 4, 5)
        self.is_acronym_prefix = acro == 3
# The #2495 company rule as PR #2543 shipped it, without the #2546 guards.
# Only grouping profiles use it, to reconstruct chunk layouts saved with it.
TTS_UNGUARDED_COMPANY_SUFFIXES = "unguarded_company_suffixes"

# Float rounding guard only: the aligner rounds times to milliseconds, so
# a token ending exactly at the slice end is valid to within 5 ms.
_TIME_TOLERANCE_SECONDS = 0.005


def get_aligner_language_name(value, available_languages=None):
    """Map an EPUB language tag or name to an aligner language name."""
    if isinstance(value, str) and value.strip():
        cleaned = value.strip().replace("_", "-").split("-")[0].lower()
        canonical = None
        for name in SUPPORTED_ALIGNER_LANGUAGES:
            if cleaned == name.lower():
                canonical = name
                break
        if canonical is None:
            canonical = _LANGUAGE_NAMES.get(cleaned)
        if canonical is not None:
            if available_languages is not None and (
                    not isinstance(available_languages, (list, tuple))
                    or canonical not in available_languages):
                raise ValueError("The selected Qwen model does not list support for %s." % canonical)
            return canonical
    reported = value[:128] + "..." if isinstance(value, str) and len(value) > 128 else value
    raise ValueError(
        "Qwen3-ForcedAligner does not support language %r. Supported: %s"
        % (reported, ", ".join(SUPPORTED_ALIGNER_LANGUAGES)))


def is_aligner_language_supported(value):
    try:
        get_aligner_language_name(value)
        return True
    except ValueError:
        return False
