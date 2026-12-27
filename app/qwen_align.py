"""Qwen3-ForcedAligner pure core (#1844) — bounded, fail-closed alignment helpers.

Pure standard library only; no torch/qwen_asr import here. Sentence
splitting and token mapping are adapted from ReadAloudMaker
(https://github.com/REFLEXGAMING007/ReadAloudMaker, MIT License, pinned
commit 8ba70a83383e8a5bddd8b859016ffbbcefccba18, Copyright (c) 2026
ReadAloudMaker contributors): the sentence boundary logic,
punctuation-free token mapping and window planner were re-derived over
AA2's own normalization. Two deliberate divergences from the donor:

* Times are never clamped, stretched or repaired. A non-monotonic,
  overlapping, saturating, out-of-bounds or text-mismatched aligner
  result raises instead of being made plausible (AA2's 1 ms SMIL
  quantum rule has the same shape in epub_readaloud). A zero-length
  word [t, t] is kept as the point in time the model reported (a known
  upstream defect, see get_validated_aligner_tokens); a sentence whose
  words give it no duration still raises.
* Casefold expansions are tracked per normalized character instead of
  being truncated to the first character.

Nothing here proves acoustic accuracy or that a worker's reported
intervals were produced by the claimed model: token times are model
estimates, and parent validation is structural consistency (bounds,
text scopes, frame offsets, cursor continuity) plus preserved
provenance. Actual-model inference on known PCM is separate bounded
evidence; no all-language or device accuracy is claimed. The callers
validate exact normalized text correspondence, ordering and bounds
before any time is used as a clip.
"""
from linia_align_core import (
    CLOSERS,
    DEFAULT_WINDOW_TARGET_SECONDS,
    DOTTED_TITLE_PREFIXES,
    MAX_ALIGN_SECONDS,
    MAX_SEQUENTIAL_CALLS_PER_WINDOW,
    MAX_TEXT_CHARS,
    MAX_TOKENS_PER_SLICE,
    SUPPORTED_ALIGNER_LANGUAGES,
    TERMINATORS,
    TTS_UNGUARDED_COMPANY_SUFFIXES,
    WINDOW_GROWTH_SECONDS,
    WINDOW_TAIL_SECONDS,
    get_aligner_language_name,
    is_aligner_language_supported,
)
from linia_sentence_boundaries import (
    RANK_NAME_POLICIES,
    _COMPANY_COMMON_CLAUSE as _COMPANY_COMMON_CLAUSE,
    _RANK_FINITE_PAST as _RANK_FINITE_PAST,
    _RANK_IRREGULAR_PAST as _RANK_IRREGULAR_PAST,
    _SENTENCE_STARTERS as _SENTENCE_STARTERS,
    _is_abbreviation as _is_abbreviation,
    _is_confident_tts_sentence_start as _is_confident_tts_sentence_start,
    _is_terminal_acronym as _is_terminal_acronym,
    cover_ranges,
    is_rank_name_join,
    is_scene_quote_policy,
    split_sentences,
)
from linia_token_windows import (
    count_units,
    derive_fragment_times,
    get_absolute_token_time,
    get_aligner_windows,
    get_normalized_stream,
    get_stream_chars,
    get_token_key,
    get_validated_aligner_tokens,
    map_tokens_to_text,
    require_exact_coverage,
    require_slice_within_limit,
    validate_sequential_windows,
)

__all__ = (
    "CLOSERS",
    "DEFAULT_WINDOW_TARGET_SECONDS",
    "DOTTED_TITLE_PREFIXES",
    "MAX_ALIGN_SECONDS",
    "MAX_SEQUENTIAL_CALLS_PER_WINDOW",
    "MAX_TEXT_CHARS",
    "MAX_TOKENS_PER_SLICE",
    "RANK_NAME_POLICIES",
    "SUPPORTED_ALIGNER_LANGUAGES",
    "TERMINATORS",
    "TTS_UNGUARDED_COMPANY_SUFFIXES",
    "WINDOW_GROWTH_SECONDS",
    "WINDOW_TAIL_SECONDS",
    "count_units",
    "cover_ranges",
    "derive_fragment_times",
    "get_absolute_token_time",
    "get_aligner_language_name",
    "get_aligner_windows",
    "get_normalized_stream",
    "get_stream_chars",
    "get_token_key",
    "get_validated_aligner_tokens",
    "is_aligner_language_supported",
    "is_rank_name_join",
    "is_scene_quote_policy",
    "map_tokens_to_text",
    "require_exact_coverage",
    "require_slice_within_limit",
    "split_sentences",
    "validate_sequential_windows",
)
