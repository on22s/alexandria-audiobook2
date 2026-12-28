"""Quote style detection, pairing, and line-level conventions for dialogue_spans.

The code is in the lucy_* modules (#4403). This module keeps every name callers read or replace.
"""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import accumulate
import re
import sys as _sys
from types import ModuleType as _ModuleType
import unicodedata

from lazy_regex import lazy_compile
from speaker_identity import get_speaker_identity_key, is_speaker_merge_allowed
from source_normalization import PARAGRAPH_BREAK as BLANK_LINE
from silent_word_characters import remove_silent_word_characters
import lucy_quote_marks as _marks
import lucy_quote_shapes as _shapes
import lucy_inch_marks as _inches
import lucy_quote_pairing as _pairing
import lucy_reply_attribution as _replies
import lucy_paired_spans as _scan
from lucy_quote_marks import (
    HORIZONTAL_SPACE, LINE_BREAK, PAIRED, QUOTE_MARKS, QUOTE_OPENERS, is_number_char,
)
from lucy_quote_shapes import (
    get_guillemet_direction, is_glued_cjk_closer, is_opener_shaped, is_speech_opener_shaped,
)
from lucy_inch_marks import (
    classify_german_high_marks, digit_ended_german_speech_closes, is_inch_mark,
    is_measurement_continuation, low_high_closes_with_polish_quote,
)
from lucy_quote_pairing import MIN_CONVENTION_PAIRS

__all__ = (
    "BLANK_LINE",
    "Counter",
    "HORIZONTAL_SPACE",
    "LINE_BREAK",
    "MIN_CONVENTION_PAIRS",
    "PAIRED",
    "QUOTE_MARKS",
    "QUOTE_OPENERS",
    "accumulate",
    "bisect_left",
    "bisect_right",
    "classify_german_high_marks",
    "defaultdict",
    "digit_ended_german_speech_closes",
    "get_guillemet_direction",
    "get_speaker_identity_key",
    "is_glued_cjk_closer",
    "is_inch_mark",
    "is_measurement_continuation",
    "is_number_char",
    "is_opener_shaped",
    "is_speaker_merge_allowed",
    "is_speech_opener_shaped",
    "lazy_compile",
    "low_high_closes_with_polish_quote",
    "re",
    "remove_silent_word_characters",
    "unicodedata",
)

# Private names that callers and tests read here.
_BOOK_DASH_SPACE = _marks._BOOK_DASH_SPACE
_CLOSERS_BY_OPENER = _marks._CLOSERS_BY_OPENER
_DASH_SENTENCE_END = _marks._DASH_SENTENCE_END
_LINE_BREAK_RE = _marks._LINE_BREAK_RE
_NON_WHITESPACE = _marks._NON_WHITESPACE
_NO_BREAK_SPACES = _marks._NO_BREAK_SPACES
_NUMBER_CATEGORIES = _marks._NUMBER_CATEGORIES
_PAIRED_MARKS = _marks._PAIRED_MARKS
_PAIRED_MARK_RE = _marks._PAIRED_MARK_RE
_QUOTE_MARKS_RE = _marks._QUOTE_MARKS_RE
_closer_marks = _marks._closer_marks
_ends_paragraph = _marks._ends_paragraph
_get_breaks_before = _marks._get_breaks_before
_get_offsets = _marks._get_offsets
_has_break_between = _marks._has_break_between
_is_unbroken = _marks._is_unbroken
_mark_index = _marks._mark_index
_next_any_mark = _marks._next_any_mark
_next_blank_line = _marks._next_blank_line
_next_mark = _marks._next_mark
_next_plain_mark = _marks._next_plain_mark
_odd_earlier_marks = _marks._odd_earlier_marks
_pair_closer = _marks._pair_closer
_pair_opener = _marks._pair_opener
_paragraph_break_offsets = _marks._paragraph_break_offsets
_paragraph_breaks = _marks._paragraph_breaks
_paragraph_end = _marks._paragraph_end
_paragraph_start = _marks._paragraph_start
_CJK_OR_HANGUL_FOLLOW = _shapes._CJK_OR_HANGUL_FOLLOW
_CLOSER_SENTENCE_END = _shapes._CLOSER_SENTENCE_END
_CLOSE_FOLLOW = _shapes._CLOSE_FOLLOW
_CLOSING_STOPS = _shapes._CLOSING_STOPS
_DEPTH_CONTRA_COST = _shapes._DEPTH_CONTRA_COST
_DEPTH_SKIP_COST = _shapes._DEPTH_SKIP_COST
_FOOTNOTE_MARK = _shapes._FOOTNOTE_MARK
_INDENT = _shapes._INDENT
_INNER_SPACE = _shapes._INNER_SPACE
_LINE_BREAK_CHARS = _shapes._LINE_BREAK_CHARS
_PARAGRAPH_BEGIN = _shapes._PARAGRAPH_BEGIN
_REPLY_START = _shapes._REPLY_START
_SHAPE_CLOSE = _shapes._SHAPE_CLOSE
_SHAPE_NEUTRAL = _shapes._SHAPE_NEUTRAL
_SHAPE_OPEN = _shapes._SHAPE_OPEN
_STRAIGHT_BESIDE_UNSPACED = _shapes._STRAIGHT_BESIDE_UNSPACED
_UNSPACED = _shapes._UNSPACED
_UNSPACED_BEFORE = _shapes._UNSPACED_BEFORE
_UNSPACED_TERM = _shapes._UNSPACED_TERM
_UNSPACED_WORD = _shapes._UNSPACED_WORD
_chevron_direction = _shapes._chevron_direction
_count_guillemet_shapes = _shapes._count_guillemet_shapes
_get_quote_spacing = _shapes._get_quote_spacing
_is_closer_shaped = _shapes._is_closer_shaped
_is_glued_opener_shaped = _shapes._is_glued_opener_shaped
_is_inner_space = _shapes._is_inner_space
_is_word_char = _shapes._is_word_char
_skip_spaces = _shapes._skip_spaces
_CLAUSE_SEPARATORS = _inches._CLAUSE_SEPARATORS
_CLEAR_GERMAN_LOW_HIGH = _inches._CLEAR_GERMAN_LOW_HIGH
_CLEAR_POLISH_LOW_HIGH = _inches._CLEAR_POLISH_LOW_HIGH
_MEASURE_LINKS = _inches._MEASURE_LINKS
_MEASURE_UNITS = _inches._MEASURE_UNITS
_SENTENCE_ENDS = _inches._SENTENCE_ENDS
_WORD_CHARACTER = _inches._WORD_CHARACTER
_ambiguous_mark_roles = _inches._ambiguous_mark_roles
_clause_separator_outside_the_final_run = _inches._clause_separator_outside_the_final_run
_final_run_start = _inches._final_run_start
_has_measured_word_before = _inches._has_measured_word_before
_has_non_inch_high_mark = _inches._has_non_inch_high_mark
_has_word_character = _inches._has_word_character
_number_ends_at = _inches._number_ends_at
_number_ends_at_a_mark = _inches._number_ends_at_a_mark
_sentence_end_outside_the_final_run = _inches._sentence_end_outside_the_final_run
_unit_word_ends_measurement = _inches._unit_word_ends_measurement
_content_span = _pairing._content_span
_get_convention_pairs = _pairing._get_convention_pairs
_get_low_high_pairs = _pairing._get_low_high_pairs
_get_unclosed_openers = _pairing._get_unclosed_openers
_has_only_reopenings = _pairing._has_only_reopenings
_is_claimed_by_curly = _pairing._is_claimed_by_curly
_is_reopening = _pairing._is_reopening
_join_fixed_width_lines = _pairing._join_fixed_width_lines
_LABEL_COMBINING_MARKS = _replies._LABEL_COMBINING_MARKS
_REPLY_ATTRIBUTIONS = _replies._REPLY_ATTRIBUTIONS
_REPLY_BARE_NAME_RE = _replies._REPLY_BARE_NAME_RE
_REPLY_ENGLISH_VERBS = _replies._REPLY_ENGLISH_VERBS
_REPLY_ENGLISH_VERB_ALT = _replies._REPLY_ENGLISH_VERB_ALT
_REPLY_FRENCH_VERBS = _replies._REPLY_FRENCH_VERBS
_REPLY_HONORIFICS = _replies._REPLY_HONORIFICS
_REPLY_NAME_PART = _replies._REPLY_NAME_PART
_REPLY_NAME_TOKEN = _replies._REPLY_NAME_TOKEN
_REPLY_OTHER_LANG_PAIRS = _replies._REPLY_OTHER_LANG_PAIRS
_REPLY_PAIR_RE = _replies._REPLY_PAIR_RE
_REPLY_ROLE_INVERTED_RE = _replies._REPLY_ROLE_INVERTED_RE
_REPLY_ROLE_SUBJECT_RE = _replies._REPLY_ROLE_SUBJECT_RE
_REPLY_STACKED_HONORIFICS = _replies._REPLY_STACKED_HONORIFICS
_REPLY_STATELESS_ROLE_NOUNS = _replies._REPLY_STATELESS_ROLE_NOUNS
_REPLY_TERMINAL_RE = _replies._REPLY_TERMINAL_RE
_REPLY_TITLED_SUBJECT_RE = _replies._REPLY_TITLED_SUBJECT_RE
_fold_speaker_label_key = _replies._fold_speaker_label_key
_get_corroborated_names = _replies._get_corroborated_names
_is_capitalized_name = _replies._is_capitalized_name
_is_corroborated_reply_role = _replies._is_corroborated_reply_role
_is_independent_quote_turn = _replies._is_independent_quote_turn
_is_mixed_reprise_close = _replies._is_mixed_reprise_close
_is_turn_opener_char = _replies._is_turn_opener_char
_match_reply_core = _replies._match_reply_core
_read_reply_attribution = _replies._read_reply_attribution
_paired_spans = _scan._paired_spans

_PARTS = (_marks, _shapes, _inches, _pairing, _replies, _scan)
# The functions rebind these, so a copy here would go stale. Read and write them in their module.
_CACHE_OWNERS: dict[str, _ModuleType] = {
    "_blank_line_cache": _marks,
    "_german_high_mark_cache": _inches,
    "_low_high_convention_cache": _inches,
    "_mark_index_cache": _marks,
}
# Every name that a part binds, with the parts that bind it. Fixed at import, so a name that
# was deleted here can be set again. A reload sets __spec__ and __file__ here, and those must
# not reach the parts.
_FORWARDED_OWNERS: dict[str, tuple[_ModuleType, ...]] = {
    name: tuple(part for part in _PARTS if name in vars(part))
    for name in {name for part in _PARTS for name in vars(part)}
    if not name.startswith("__")
}


class _QuoteConventionsFacade(_ModuleType):
    """Send a name replaced or deleted here on to the lucy_* modules.

    Their functions look names up in their own module. Without this, a mock or a cache
    reset on this module would change nothing.
    """

    def __dir__(self):
        return sorted({*super().__dir__(), *_CACHE_OWNERS})

    def __getattr__(self, name):
        owner = _CACHE_OWNERS.get(name)
        if owner is None:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
        return getattr(owner, name)

    def __setattr__(self, name, value):
        for part in _FORWARDED_OWNERS.get(name, ()):
            setattr(part, name, value)
        if name not in _CACHE_OWNERS:
            super().__setattr__(name, value)

    def __delattr__(self, name):
        if name not in _CACHE_OWNERS:
            super().__delattr__(name)
        for part in _FORWARDED_OWNERS.get(name, ()):
            delattr(part, name)


# None when the file is run from a spec that nobody registered.
_mod = _sys.modules.get(__name__)
if _mod is not None:
    _mod.__class__ = _QuoteConventionsFacade
