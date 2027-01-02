"""Validators for the three-pass generation flow (segment / attribute /
instruct). Segment reuses recall_core for source-fidelity scoring; attribute and
instruct enforce a hard per-entry text freeze (they may only add fields)."""

# Import the fidelity thresholds and introduced-character check from the
# single-pass gate so pass 1 tracks any recalibration there automatically
# (e.g. the 0.84->0.82 near-miss floor history) instead of drifting.
# Derive every quote-mark set from dialogue_spans' single PAIRED table so the
# source-map and the generator's segmenter cannot drift apart.
import bisect
import copy
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from english_noun_heads import HUMAN_ROLE_NOUNS as _HUMAN_ROLE_NOUNS
from lazy_regex import lazy_compile
from recall_core import tokens
from quotation_style import QUOTATION_STYLE_KEY, get_book_style
from qwen_align import DOTTED_TITLE_PREFIXES, is_rank_name_join
from cliff_review_source_order import normalize_text
from silent_word_characters import (
    SILENT_WORD_CHARACTERS,
    remove_silent_word_characters,
    remove_silent_word_characters_with_offsets,
)
from speech_policy import get_scene_break_text
from chunk_quality import (
    MIN_ORDERED_TRIGRAM_RECALL,
    get_output_length_findings,
    get_token_diff_spans,
    is_segment_near_miss,
)
from script_preflight import find_adjacent_duplicate_blocks
from bracket_roles import (
    BRACKET_SHAPES,
    SYSTEM_SPEAKER,
    is_bracket_system_row,
    is_model_system_row,
)
from dialogue_spans import (
    BLANK_LINE as _BLANK_LINE,
    LINE_BREAK as _LINE_BREAK,
    PAIRED as _PAIRED,
    _BOOK_DASH_SPACE,
    get_dash_line_reading as _get_dash_line_reading,
    get_guillemet_direction as _get_guillemet_direction,
    is_glued_cjk_closer as _is_glued_cjk_closer,
    is_inch_mark as _is_inch_mark,
)

from roxy_quote_vocabulary import (
    ADJACENT_AUTO_QUOTE_ROLES,
    ASIDE_SPAN_AUTO_QUOTE_ROLES,
    ASSERTION_AUTO_QUOTE_ROLES,
    ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES,
    BOUND_AUTO_QUOTE_ROLES,
    CONTEXT_AUTO_QUOTE_ROLES,
    DEVICE_AUTO_QUOTE_ROLES,
    EVENT_AUTO_QUOTE_ROLES,
    GROUNDED_AUTO_QUOTE_ROLES,
    HOST_PREDICATE_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    MATRIX_REPORT_AUTO_QUOTE_ROLES,
    NAME_ATTESTATION_UNATTESTED,
    ORDERED_ASIDE_AUTO_QUOTE_ROLES,
    QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES,
    QUOTE_FORCED,
    QUOTE_MARKS,
    QUOTE_PRESEGMENTED,
    QUOTE_PRESEGMENTED_CONTINUATION,
    QUOTE_PRESEGMENTED_REPAIRED,
    READER_EVENT_AUTO_QUOTE_ROLES,
    REFERENCE_AUTO_QUOTE_ROLES,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES,
    SCOPED_AUTO_QUOTE_ROLES,
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES,
    TIME_AUTO_QUOTE_ROLES,
    UTTERANCE_AUTO_QUOTE_ROLES,
    _ALIAS_TITLES,
    _AUTO_GROUNDED_LEAD,
    _AUTO_GROUNDED_TAIL,
    _AUTO_SENTENCE_BREAK,
    _AUTO_SPEECH_TAIL,
    _CHUNK_EDGE,
    _COMMA_ADJUNCT_RE,
    _CONTINUATION_LINE_WRAP,
    _CONTINUATION_TAG_PRONOUNS,
    _DEFER_UNMARKED_QUOTE_PARAGRAPHS,
    _DOUBLE_QUOTE_PAIRS,
    _GENDER_NOUN_PRONOUNS,
    _MARRIED_WOMAN_TITLES,
    _PARAGRAPH_BREAK,
    _PERSONAL_PRONOUNS,
    _PRINTED_LABEL,
    _QUOTE_CHARS,
    _REPORTING_VERBS,
    _SELF_PAIRED,
    _SENTENCE_END,
    _SIBLING_TAG_INV_SUBJECT_SPLIT,
    _SINGLE_QUOTE_MAX_SPAN,
    _SINGLE_QUOTE_OPEN_CLOSE,
    _SOURCE_PREP_STOPS,
    _SUBJECT_MODAL_RE,
    _SUBJECT_PRONOUNS,
    _TAG_ABBREVIATIONS,
    _TAG_OBJECT_PRONOUNS,
    _TAG_OTHER_TITLE_START,
    _TAG_PERIOD,
)
from roxy_quote_marks import (
    _ELIDED_WORDS,
    _contains_paired_quote,
    _find_single_quote_closer,
    _get_open_pairs_after_mark,
    _get_pairs_open_at,
    _is_elided_word_before,
    _is_nested_english_opener,
    _is_possessive_shaped_mark,
    _iter_single_quote_paragraph_ends,
    _record_possessive_continuation,
    _record_single_quote_closer,
    _record_single_quote_opener_between,
    _single_quote_span_limit,
    _walk_single_quote_closer,
)
from roxy_alias_identity import (
    NAME_ATTESTATION_ATTESTED,
    NAME_ATTESTATION_UNVERIFIABLE,
    UNCASED_MIN_NAME_ATTESTATIONS,
    _BARE_CONTINUATION_TAG,
    _COMBINING_MARK_CHARS,
    _DIFFERENT_PERSON_EXTRA_WORDS,
    _TAG_WORD,
    _count_uncased_occurrences,
    _get_speaker_title_and_words,
    _get_st_surname_words,
    _get_title_key,
    _has_cased_letter,
    _is_dotted_title_name,
    _is_same_tag_identity,
    _is_single_letter_uncased_name,
    _is_uncased_letter_name,
    _is_valid_tag_name,
    _resolve_alias_canonical,
    _resolve_dotted_tag_speaker,
    _uses_title_lookup,
    get_name_attestation_threshold,
    get_name_attestation_verdict,
    get_uncased_name_attestation_verdict,
    is_attested_name,
    strip_roster_alias_echo,
)
from roxy_speaker_phrases import (
    _DOTTED_SPEECH_TAG,
    _LOCAL_GLOSSED_OBJECT_RE,
    _PassageIdentityState,
    _SOURCE_SPEECH_TAG,
    _build_passage_identity_state,
    _collapse_lead_in_adjuncts,
    _extract_clause_subject_np,
    _extract_governing_np,
    _fold_continuation_line_wraps,
    _get_continuation_action_beat_subject,
    _get_continuation_guard_text,
    _get_continuation_inverted_tag_subject,
    _get_continuation_named_clause_subject,
    _get_continuation_tag_verb,
    _get_device_antecedent,
    _get_direct_speech_tag,
    _get_direct_tag_tail,
    _get_plural_role_subject,
    _has_continuation_own_tag,
    _has_role_identity,
    _quote_ends_with_question,
    _split_nested_quote_segments,
)
from roxy_quote_source_evidence import (
    _DEVICE_IN_PLACE,
    _DEVICE_MOVE,
    _DEVICE_RESTART_ACTIVE,
    _DEVICE_RESUMED,
    _DEVICE_STOPPED,
    _HEARER_FOR_ADJUNCT_RE,
    _LEADING_COMMA_ADJUNCT_RE,
    _POSSESSIVE_PRONOUNS,
    _RELATIVE_SOURCE_CLAUSE_RE,
    _REST_OF_LINE,
    _SHUTDOWN_ACTIVE,
    _SHUTDOWN_PASSIVE,
    _SOURCE_CONTRAST_RE,
    _SPEAKING_STEP,
    _TO_GAP,
    _TRAILING_CONCESSION_RE,
    _TRAILING_COORD_RE,
    _WORDS_TO_GAP,
    _PassageAttributionRecord,
    _build_passage_attribution_record,
    _classify_explicit_quote_source_arg,
    _evaluate_single_clause_quote_source,
    _extract_postposed_appositive_np,
    _get_governing_role_report,
    _get_playback_transition,
    _is_mixed_sibling_reporting_tag,
    _quote_source_matches_tag,
)
from roxy_auto_quote_roles import (
    ATTACHED_AUTO_QUOTE_ROLES,
    AutoQuoteRoleAbstention,
    CLAUSE_AUTO_QUOTE_ROLES,
    EMISSION_FRAME_QUALIFIER,
    GOVERNING_AUTO_QUOTE_ROLES,
    READING_AUTO_QUOTE_ROLES,
    _ACTIVE_CALLED_QUOTE_PREFIX,
    _AUTO_CONJUNCTION,
    _AUTO_DISPLAY_CLAUSES,
    _AUTO_DISPLAY_LEAD,
    _AUTO_DISPLAY_TAIL,
    _AUTO_FRESH_QUALIFIER_VERB,
    _AUTO_LABEL_RELATIVE,
    _AUTO_PAST_DAY,
    _AUTO_QUALIFIER_VERB,
    _AUTO_READER_PRONOUNS,
    _AUTO_READING_GRAMMARS,
    _AUTO_REPORTING_CLAUSES,
    _AUTO_SPEECH_LEAD,
    _CALLED_QUOTE_PREFIX,
    _DIALOGUE_QUOTE_PREFIX,
    _DIALOGUE_QUOTE_SUFFIX,
    _MIMICRY_NAMED_PREFIX,
    _MIMICRY_PRONOUN_PREFIX,
    _TRAILING_QUOTE_PUNCT,
    _WRITTEN_MIMIC_PREFIX,
    _get_auto_bound_confirmation,
    _get_auto_event_prefix,
    _get_auto_predicate_qualifier_reading,
    _get_auto_reader_confirmation,
    _get_grounded_auto_quote_role,
    _get_quote_role,
    _has_internal_clause_break,
    _is_auto_plain_speaker_subject,
    _is_auto_predicate_qualifier,
    _is_auto_quoted_noun_modifier,
    _is_auto_utterance_noun,
    _mask_auto_abbreviation_dots,
    _singular_auto_noun,
    classify_lexical_quote_regions,
    is_attached_auto_quote_policy,
)
from roxy_single_quote_spans import (
    DashSpeech,
    LEGACY_AUTO_QUOTE_ROLES,
    OpenSpeech,
    ReplyRange,
    _ATTRIBUTION_WINDOW,
    _AUTO_BARE_READ,
    _AUTO_HINT_LEAD_COMMAS,
    _AUTO_HINT_SPEECH_VERB,
    _AUTO_TERM_MODIFIER_LEAD,
    _DISPLAYED_OBJECT,
    _PAUSE_BODY,
    _PAUSE_CANDIDATE,
    _REPORTING_VERB_TAIL,
    _ends_on_speech_punctuation,
    _get_auto_quote_reading,
    _get_auto_quote_spans,
    _get_chunk_turns,
    _get_clippable_destination,
    _get_cut_word_regions,
    _get_double_quoted_ranges,
    _get_mixed_sibling_evidence,
    _get_original_analysis,
    _get_outer_quote_intervals,
    _get_pause_bounds,
    _get_pause_elisions,
    _get_reopened_turn_start,
    _get_reporting_verb_tail,
    _get_single_closer_level,
    _get_single_turn_marks,
    _get_single_turn_source,
    _get_single_turns,
    _get_split_pause_reading,
    _get_unpaired_quote_stretches,
    _has_balanced_inner_quotes,
    _has_certain_double_end,
    _has_clause_word,
    _has_inch_or_reopen_mark,
    _has_lower_case_word,
    _has_unsettled_possessive_closer,
    _has_worded_paired_quote,
    _is_auto_quote_hint,
    _is_credit_line,
    _is_cut_clause,
    _is_display_lead_in_tag,
    _is_false_strict_continuation_pairing,
    _is_nested_straight_term,
    _is_open_worded_cut_tail,
    _is_paragraph_continuation_opener,
    _is_possessive_shaped_closer,
    _is_quotation_framed_by_cjk,
    _is_quoted_letter_span,
    _is_reopen_after_attribution,
    _is_tagged_speech,
    _is_title_shaped_single_span,
    _matches_region_partition,
    _merge_dash_speeches,
    _merge_reply_ranges,
    _opens_sentence,
    _paired_quote_intervals,
    _scan_single_quoted_speech_spans,
    _text_outside_nested_quotes,
    _walk_auto_quote_rows,
    get_auto_quote_reply_spans,
    get_range_reach,
    get_single_quoted_speech_spans,
    get_unambiguous_single_quoted_speech_spans,
    is_apostrophe_shaped,
    is_displayed_object_narrator_row,
    is_paragraph_final_closer,
    is_paragraph_initial_opener,
    is_speech_shaped_single_span,
    is_turn_after_pause,
    matches_auto_quote_roles,
)
from roxy_quote_regions import (
    _iter_single_quote_regions,
    analyze_outer_quote_regions,
    split_outer_quote_regions,
)
from roxy_system_quotes import (
    UNCLOSED_REGIONS_KEY,
    _SYSTEM_MASK_SEARCH_BUDGET,
    _SYSTEM_MASK_TIE_LIMIT,
    _SYSTEM_PAIR_MARKS,
    _get_carried_paragraph_reading,
    _get_earlier_analyses,
    _get_pre_carry_analysis,
    _get_system_forced_marks,
    _get_system_literal_marks,
    _get_system_mark_reading,
    get_auto_role_question,
    get_book_marks,
    get_earlier_quote_analysis,
    get_lexical_question,
    get_marks_reading,
    get_system_mask_views,
    get_system_quote_analysis,
    get_system_stray_marks,
    get_unasked_analysis,
    is_same_quote_reading,
    is_segment_quality_accepted,
    is_system_reading_consistent,
    iter_chunk_quote_analyses,
)
from roxy_quote_region_match import (
    _build_region_run,
    _find_earliest_run_place,
    _get_narrator_outside_with_letters,
    _get_reopened_letter_ranges,
    _get_unverified_entry_numbers,
    _index_region_tokens,
    _make_region_check,
    _quote_region_findings,
    _region_contains_entry,
    _run_char_to_pos,
)
from roxy_divider_rows import (
    _get_german_cut_boundary_marks,
    _get_silent_marks,
    get_book_spelled_rows,
    get_divider_reconciled_rows,
)
from roxy_segment_quality import (
    SEGMENT_EVIDENCE_SPAN_CHARS,
    _ROW_QUOTE_CODES,
    _find_row_offset,
    _get_auto_span_words,
    _get_first_role_divergence,
    _get_pause_mismatch,
    _get_source_label_mismatch,
    _introduced_character_findings,
    _report,
    get_auto_quote_gate_policy,
    get_segment_finding_evidence,
    validate_segment_quality,
)
from roxy_checkpoint_legacy import (
    _are_exact_system_rows_matching,
    _are_legacy_region_roles_matching,
    _are_unspaced_checkpoint_marks_matching,
    _check_legacy_range,
    _check_ordinary_range_labels,
    _get_checkpoint_regions,
    _get_checkpoint_word_end,
    _get_exact_chunk_end,
    _get_ordinary_checkpoint_end,
    _get_ordinary_range_end,
    _get_region_checkpoint_match,
    _get_saved_range_end,
    _get_single_closer_checkpoint_words,
    _get_system_checkpoint_end,
    _iter_checkpoint_word_variants,
    _matches_accepted_completed_prefix,
    _matches_accepted_segment_chunk,
    _matches_exact_completed_prefix,
    _row_matches_slice_role,
    get_checkpoint_source_words,
)
from roxy_checkpoint_prefix import (
    ParagraphCutEvidence,
    SEAM_PUNCTUATION,
    _EXPLICIT_NAME,
    _PRINTED_POST,
    _QUOTED_ASSIGNMENT,
    _TITLE_FRAME_STARTS,
    _contrasts_same_inscription,
    get_admitted_segment_cut,
    get_checkpoint_segment_cut,
    get_risky_destination_cut,
    get_segment_chunk_quality,
    is_attested_destination_cut,
    is_completed_prefix_matching,
    validate_segment_for_controls,
)

__all__ = (
    "ADJACENT_AUTO_QUOTE_ROLES",
    "ASIDE_SPAN_AUTO_QUOTE_ROLES",
    "ASSERTION_AUTO_QUOTE_ROLES",
    "ATTACHED_AUTO_QUOTE_ROLES",
    "ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES",
    "AutoQuoteRoleAbstention",
    "BOUND_AUTO_QUOTE_ROLES",
    "BRACKET_SHAPES",
    "CLAUSE_AUTO_QUOTE_ROLES",
    "CONTEXT_AUTO_QUOTE_ROLES",
    "Counter",
    "DELIVERY_DIRECTIONS",
    "DEVICE_AUTO_QUOTE_ROLES",
    "DashSpeech",
    "EMISSION_FRAME_QUALIFIER",
    "ENTRY_TYPE_NAMES",
    "EVENT_AUTO_QUOTE_ROLES",
    "GAP_LABELS",
    "GOVERNING_AUTO_QUOTE_ROLES",
    "GROUNDED_AUTO_QUOTE_ROLES",
    "HOST_PREDICATE_AUTO_QUOTE_ROLES",
    "LEGACY_AUTO_QUOTE_ROLES",
    "MAIN_CLAUSE_AUTO_QUOTE_ROLES",
    "MATRIX_REPORT_AUTO_QUOTE_ROLES",
    "MIN_ORDERED_TRIGRAM_RECALL",
    "NAME_ATTESTATION_ATTESTED",
    "NAME_ATTESTATION_UNATTESTED",
    "NAME_ATTESTATION_UNVERIFIABLE",
    "ORDERED_ASIDE_AUTO_QUOTE_ROLES",
    "OpenSpeech",
    "ParagraphCutEvidence",
    "QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES",
    "QUOTATION_STYLE_KEY",
    "QUOTE_FORCED",
    "QUOTE_MARKS",
    "QUOTE_PRESEGMENTED",
    "QUOTE_PRESEGMENTED_CONTINUATION",
    "QUOTE_PRESEGMENTED_REPAIRED",
    "READER_EVENT_AUTO_QUOTE_ROLES",
    "READING_AUTO_QUOTE_ROLES",
    "REFERENCE_AUTO_QUOTE_ROLES",
    "REPORT_SUBJECT_AUTO_QUOTE_ROLES",
    "ReplyRange",
    "SCOPED_AUTO_QUOTE_ROLES",
    "SEAM_PUNCTUATION",
    "SEGMENT_EVIDENCE_SPAN_CHARS",
    "SYSTEM_SPEAKER",
    "SequenceMatcher",
    "TIMED_QUALIFIER_AUTO_QUOTE_ROLES",
    "TIME_AUTO_QUOTE_ROLES",
    "UNCASED_MIN_NAME_ATTESTATIONS",
    "UNCLOSED_REGIONS_KEY",
    "UTTERANCE_AUTO_QUOTE_ROLES",
    "_ACTIVE_CALLED_QUOTE_PREFIX",
    "_ATTRIBUTION_WINDOW",
    "_AUTO_BARE_READ",
    "_AUTO_CONJUNCTION",
    "_AUTO_DISPLAY_CLAUSES",
    "_AUTO_DISPLAY_LEAD",
    "_AUTO_DISPLAY_TAIL",
    "_AUTO_FRESH_QUALIFIER_VERB",
    "_AUTO_GROUNDED_LEAD",
    "_AUTO_GROUNDED_TAIL",
    "_AUTO_HINT_LEAD_COMMAS",
    "_AUTO_HINT_SPEECH_VERB",
    "_AUTO_LABEL_RELATIVE",
    "_AUTO_PAST_DAY",
    "_AUTO_QUALIFIER_VERB",
    "_AUTO_READER_PRONOUNS",
    "_AUTO_READING_GRAMMARS",
    "_AUTO_REPORTING_CLAUSES",
    "_AUTO_SENTENCE_BREAK",
    "_AUTO_SPEECH_LEAD",
    "_AUTO_SPEECH_TAIL",
    "_AUTO_TERM_MODIFIER_LEAD",
    "_BLANK_LINE",
    "_CALLED_QUOTE_PREFIX",
    "_CHUNK_EDGE",
    "_COMBINING_MARK_CHARS",
    "_COMMA_ADJUNCT_RE",
    "_CONTINUATION_TAG_PRONOUNS",
    "_DEFER_UNMARKED_QUOTE_PARAGRAPHS",
    "_DEVICE_IN_PLACE",
    "_DEVICE_MOVE",
    "_DEVICE_RESTART_ACTIVE",
    "_DEVICE_RESUMED",
    "_DEVICE_STOPPED",
    "_DIALOGUE_QUOTE_PREFIX",
    "_DIALOGUE_QUOTE_SUFFIX",
    "_DIFFERENT_PERSON_EXTRA_WORDS",
    "_DISPLAYED_OBJECT",
    "_DOUBLE_QUOTE_PAIRS",
    "_ELIDED_WORDS",
    "_EXPLICIT_NAME",
    "_GENDER_NOUN_PRONOUNS",
    "_HEARER_FOR_ADJUNCT_RE",
    "_HUMAN_ROLE_NOUNS",
    "_LEADING_COMMA_ADJUNCT_RE",
    "_LOCAL_GLOSSED_OBJECT_RE",
    "_MARRIED_WOMAN_TITLES",
    "_MIMICRY_NAMED_PREFIX",
    "_MIMICRY_PRONOUN_PREFIX",
    "_PAUSE_BODY",
    "_PAUSE_CANDIDATE",
    "_PERSONAL_PRONOUNS",
    "_POSSESSIVE_PRONOUNS",
    "_PRINTED_LABEL",
    "_PRINTED_POST",
    "_QUOTED_ASSIGNMENT",
    "_QUOTE_CHARS",
    "_RELATIVE_SOURCE_CLAUSE_RE",
    "_REPORTING_VERBS",
    "_REPORTING_VERB_TAIL",
    "_REST_OF_LINE",
    "_ROW_QUOTE_CODES",
    "_SELF_PAIRED",
    "_SHUTDOWN_ACTIVE",
    "_SHUTDOWN_PASSIVE",
    "_SINGLE_QUOTE_MAX_SPAN",
    "_SOURCE_CONTRAST_RE",
    "_SOURCE_SPEECH_TAG",
    "_SPEAKING_STEP",
    "_SUBJECT_MODAL_RE",
    "_SUBJECT_PRONOUNS",
    "_SYSTEM_MASK_SEARCH_BUDGET",
    "_SYSTEM_MASK_TIE_LIMIT",
    "_SYSTEM_PAIR_MARKS",
    "_TAG_OBJECT_PRONOUNS",
    "_TITLE_FRAME_STARTS",
    "_TO_GAP",
    "_TRAILING_CONCESSION_RE",
    "_TRAILING_COORD_RE",
    "_TRAILING_QUOTE_PUNCT",
    "_WORDS_TO_GAP",
    "_WRITTEN_MIMIC_PREFIX",
    "_are_exact_system_rows_matching",
    "_are_legacy_region_roles_matching",
    "_are_unspaced_checkpoint_marks_matching",
    "_build_region_run",
    "_check_legacy_range",
    "_check_ordinary_range_labels",
    "_classify_explicit_quote_source_arg",
    "_collapse_lead_in_adjuncts",
    "_contains_paired_quote",
    "_contrasts_same_inscription",
    "_count_uncased_occurrences",
    "_ends_on_speech_punctuation",
    "_evaluate_single_clause_quote_source",
    "_extract_clause_subject_np",
    "_extract_governing_np",
    "_extract_postposed_appositive_np",
    "_find_earliest_run_place",
    "_find_row_offset",
    "_find_single_quote_closer",
    "_fold_continuation_line_wraps",
    "_get_auto_bound_confirmation",
    "_PassageAttributionRecord",
    "_PassageIdentityState",
    "_build_passage_attribution_record",
    "_build_passage_identity_state",
    "_get_auto_event_prefix",
    "_get_auto_predicate_qualifier_reading",
    "_get_auto_quote_reading",
    "_get_auto_quote_spans",
    "_get_auto_reader_confirmation",
    "_get_auto_span_words",
    "_get_carried_paragraph_reading",
    "_get_checkpoint_regions",
    "_get_checkpoint_word_end",
    "_get_chunk_turns",
    "_get_clippable_destination",
    "_get_continuation_action_beat_subject",
    "_get_cut_word_regions",
    "_get_dash_line_reading",
    "_get_device_antecedent",
    "_get_direct_speech_tag",
    "_get_double_quoted_ranges",
    "_get_earlier_analyses",
    "_get_exact_chunk_end",
    "_get_first_role_divergence",
    "_get_german_cut_boundary_marks",
    "_get_governing_role_report",
    "_get_grounded_auto_quote_role",
    "_get_guillemet_direction",
    "_get_mixed_sibling_evidence",
    "_get_narrator_outside_with_letters",
    "_get_open_pairs_after_mark",
    "_get_ordinary_checkpoint_end",
    "_get_ordinary_range_end",
    "_get_original_analysis",
    "_get_outer_quote_intervals",
    "_get_pairs_open_at",
    "_get_pause_bounds",
    "_get_pause_elisions",
    "_get_pause_mismatch",
    "_get_playback_transition",
    "_get_plural_role_subject",
    "_get_pre_carry_analysis",
    "_get_quote_role",
    "_get_region_checkpoint_match",
    "_get_reopened_letter_ranges",
    "_get_reopened_turn_start",
    "_get_reporting_verb_tail",
    "_get_saved_range_end",
    "_get_silent_marks",
    "_get_single_closer_checkpoint_words",
    "_get_single_closer_level",
    "_get_single_turn_marks",
    "_get_single_turn_source",
    "_get_single_turns",
    "_get_source_label_mismatch",
    "_get_speaker_title_and_words",
    "_get_split_pause_reading",
    "_get_system_checkpoint_end",
    "_get_system_forced_marks",
    "_get_system_literal_marks",
    "_get_system_mark_reading",
    "_get_title_key",
    "_get_unpaired_quote_stretches",
    "_get_unverified_entry_numbers",
    "_has_balanced_inner_quotes",
    "_has_cased_letter",
    "_has_certain_double_end",
    "_has_clause_word",
    "_has_inch_or_reopen_mark",
    "_has_internal_clause_break",
    "_has_lower_case_word",
    "_has_role_identity",
    "_has_unsettled_possessive_closer",
    "_has_worded_paired_quote",
    "_index_region_tokens",
    "_introduced_character_findings",
    "_is_auto_plain_speaker_subject",
    "_is_auto_predicate_qualifier",
    "_is_auto_quote_hint",
    "_is_auto_quoted_noun_modifier",
    "_is_auto_utterance_noun",
    "_is_credit_line",
    "_is_cut_clause",
    "_is_display_lead_in_tag",
    "_is_elided_word_before",
    "_is_false_strict_continuation_pairing",
    "_is_glued_cjk_closer",
    "_is_inch_mark",
    "_is_mixed_sibling_reporting_tag",
    "_is_nested_english_opener",
    "_is_nested_straight_term",
    "_is_open_worded_cut_tail",
    "_is_paragraph_continuation_opener",
    "_is_possessive_shaped_closer",
    "_is_possessive_shaped_mark",
    "_is_quotation_framed_by_cjk",
    "_is_quoted_letter_span",
    "_is_reopen_after_attribution",
    "_is_single_letter_uncased_name",
    "_is_tagged_speech",
    "_is_title_shaped_single_span",
    "_iter_checkpoint_word_variants",
    "_iter_single_quote_paragraph_ends",
    "_iter_single_quote_regions",
    "_make_region_check",
    "_mask_auto_abbreviation_dots",
    "_matches_accepted_completed_prefix",
    "_matches_accepted_segment_chunk",
    "_matches_exact_completed_prefix",
    "_matches_region_partition",
    "_merge_dash_speeches",
    "_merge_reply_ranges",
    "_opens_sentence",
    "_paired_quote_intervals",
    "_quote_region_findings",
    "_quote_source_matches_tag",
    "_record_possessive_continuation",
    "_record_single_quote_closer",
    "_record_single_quote_opener_between",
    "_region_contains_entry",
    "_report",
    "_resolve_alias_canonical",
    "_row_matches_slice_role",
    "_run_char_to_pos",
    "_scan_single_quoted_speech_spans",
    "_single_quote_span_limit",
    "_singular_auto_noun",
    "_split_nested_quote_segments",
    "_text_outside_nested_quotes",
    "_walk_auto_quote_rows",
    "_walk_single_quote_closer",
    "analyze_outer_quote_regions",
    "bisect",
    "classify_lexical_quote_regions",
    "coerce_index",
    "defaultdict",
    "find_adjacent_duplicate_blocks",
    "get_admitted_segment_cut",
    "get_aligned_preceding_entries",
    "get_alignment_counts",
    "get_attribution_identity_digest",
    "get_attribution_shift_feedback_report",
    "get_attribution_snapshot_digest",
    "get_attribution_source_digest",
    "get_attribution_tag_evidence",
    "get_attribution_tag_evidence_projection",
    "get_attribution_tag_proofs",
    "get_auto_quote_gate_policy",
    "get_auto_quote_reply_spans",
    "get_auto_role_question",
    "get_book_marks",
    "get_book_spelled_rows",
    "get_book_style",
    "get_checkpoint_segment_cut",
    "get_checkpoint_source_words",
    "get_divider_reconciled_rows",
    "get_earlier_quote_analysis",
    "get_exact_attribution_shift_repair",
    "get_lexical_question",
    "get_marks_reading",
    "get_name_attestation_verdict",
    "get_output_length_findings",
    "get_preceding_entries",
    "get_range_reach",
    "get_risky_destination_cut",
    "get_scene_break_text",
    "get_segment_chunk_quality",
    "get_segment_finding_evidence",
    "get_single_quoted_speech_spans",
    "get_system_mask_views",
    "get_system_quote_analysis",
    "get_system_stray_marks",
    "get_token_diff_spans",
    "get_unambiguous_single_quoted_speech_spans",
    "get_unasked_analysis",
    "get_uncased_name_attestation_verdict",
    "index_head_check",
    "is_apostrophe_shaped",
    "is_attached_auto_quote_policy",
    "is_attested_destination_cut",
    "is_attested_name",
    "is_bracket_system_row",
    "is_completed_prefix_matching",
    "is_displayed_object_narrator_row",
    "is_model_system_row",
    "is_paragraph_final_closer",
    "is_paragraph_initial_opener",
    "is_same_quote_reading",
    "is_segment_near_miss",
    "is_segment_quality_accepted",
    "is_speech_shaped_single_span",
    "is_system_reading_consistent",
    "is_turn_after_pause",
    "iter_chunk_quote_analyses",
    "matches_auto_quote_roles",
    "normalize_text",
    "split_outer_quote_regions",
    "strip_roster_alias_echo",
    "tokens",
    "validate_attribution",
    "validate_instruct",
    "validate_segment_for_controls",
    "validate_segment_quality",
)



def get_alignment_counts(frozen_entries, response_entries):
    """Expected and returned row counts, recorded on an alignment finding so the
    retry policy can tell an overlong response from a truncated one."""
    return {"expected_entries": len(frozen_entries),
            "returned_entries": (len(response_entries)
                                 if isinstance(response_entries, list) else None)}


def coerce_index(value):
    """Return an unambiguous JSON index as int, matching model transport (#623).

    Integral floats and digit strings are accepted where an index is required;
    bools stay bool so callers can reject them explicitly.
    """
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdecimal():
            try:
                return int(stripped)
            except ValueError:
                return value
    return value


def index_head_check(frozen_entries, response_entries):
    """Return (ok, reason, ordered) for the immutable-index contract.

    Passes 2 and 3 provide a locally assigned integer ``n`` and accept exactly
    one response for every index. Text is never accepted back from the model.
    Older responses may still include ``head``; it is ignored because requiring
    the model to reproduce an anchor made otherwise-correct attribution fail on
    punctuation and repeated line openings."""
    k = len(frozen_entries)
    if not isinstance(response_entries, list) or len(response_entries) != k:
        got = len(response_entries) if isinstance(response_entries, list) else "non-list"
        return False, f"expected {k} entries, got {got}", None
    by_index = {}
    for item in response_entries:
        if not isinstance(item, dict):
            return False, "entry is not a JSON object", None
        n = coerce_index(item.get("n"))
        if isinstance(n, bool) or not isinstance(n, int) or not (0 <= n < k):
            from validation_reporting import get_log_safe_value
            # A model index is never a speaker label, even if it looks like one.
            shown = get_log_safe_value(n, allow_label=False)
            return False, f"entry has a missing or out-of-range index n={shown}", None
        if n in by_index:
            return False, f"duplicate index n={n}", None
        by_index[n] = item
    ordered = [by_index[i] for i in range(k)]
    return True, "", ordered


def get_attribution_shift_feedback_report(frozen_entries, response_entries, report):
    """Copy a failed native report, explaining a possible adjacent label shift.

    This is retry wording only. Neither the returned narration label nor an
    apparent speech tag establishes the quote's speaker; acceptance is unchanged.
    """
    result = copy.deepcopy(report)
    if report.get("passed") is not False:
        return result
    aligned, _, _ = index_head_check(frozen_entries, response_entries)
    if not aligned:
        return result
    failures = {(finding.get("code"), finding.get("entry_number"))
                for finding in report.get("findings", [])}
    for index in range(len(frozen_entries) - 1):
        if (frozen_entries[index].get("type") != "SPOKEN"
                or frozen_entries[index + 1].get("type") != "NARRATOR"
                or ("spoken_not_named", index + 1) not in failures
                or ("narrator_renamed", index + 2) not in failures):
            continue
        hint = (f"Possible adjacent-row label displacement: output n={index} labels "
                f"the spoken line; output n={index + 1} labels narration and must "
                f"stay NARRATOR. Re-evaluate who speaks n={index} from the passage "
                f"and put that answer on n={index}. Do not assume the previously "
                "proposed narration label is correct. Keep all other fields "
                "under the existing schema.")
        for finding in result["findings"]:
            if (finding.get("code") == "spoken_not_named"
                    and finding.get("entry_number") == index + 1
                    and hint not in finding["message"]):
                finding["message"] += " " + hint
    return result


_VALIDATION_EXPECTED = {
    "speaker_not_in_source": "an attested character name from the source text",
    "speaker_is_entry_type": "a character name, not the entry type",
    "spoken_not_named": "a character name, not NARRATOR or an empty value",
    "narrator_renamed": "NARRATOR",
    "missing_instruct": "a non-empty delivery instruction",
    "invalid_gap": "one of normal, beat, cut_off, trailing",
    "missing_action": "a non-empty playable verb",
    "missing_delivery": "a non-empty acoustic delivery note",
    "invalid_answers": "null or the index of an earlier entry in this request",
}

# Pass 3 delivery-direction modes (#1258); "off" is the shipped instruct-only contract.
DELIVERY_DIRECTIONS = ("off", "gaps", "directed", "action_only")
GAP_LABELS = ("normal", "beat", "cut_off", "trailing")


# Entry-type tokens the model must never return as a speaker name. NARRATOR is
# absent on purpose: it is both a type and a legitimate speaker.
ENTRY_TYPE_NAMES = frozenset({"SPOKEN", "NARRATION", "NARRATIVE", "DIALOGUE"})
_COMPARABLE_TAG_TITLES = DOTTED_TITLE_PREFIXES.union(_ALIAS_TITLES.values())
_TAG_QUOTE_PAIRS = frozenset(_PAIRED).union(_SINGLE_QUOTE_OPEN_CLOSE.items())
# Openers the next-quote guard recognises after a subject-first tag. ‘ is not
# a PAIRED convention (’ is also the apostrophe), but Gutenberg texts use it
# for the next quotation.
_TAG_NEXT_QUOTE_OPENERS = frozenset(QUOTE_MARKS).union(_SINGLE_QUOTE_OPEN_CLOSE)
_TAG_STOP = lazy_compile(r"[ \t]*(?:(?P<ellipsis>…+|\.{3,})|[.。])")
_TAG_ELLIPSIS_CLOSERS = frozenset(close for _, close in _TAG_QUOTE_PAIRS).union(")]}!?。")
# Gutenberg texts are hard-wrapped, so the tag's comma and the next quotation
# can be separated by one line break or by one blank line (#2388 gate 3).
_TAG_NEXT_QUOTE_LEAD = lazy_compile(
    rf"[ \t]*[,:][ \t]*(?:(?:{_LINE_BREAK}[ \t]*){{1,2}})?")
# A quotation that ends in one of these was cut off (#4546).
_TAG_INTERRUPTION_MARKS = frozenset("-–—―")
# The end of a sentence. An ellipsis or a decimal point is not one.
_TAG_CLAUSE_STOP = lazy_compile(rf"(?P<word>{_TAG_WORD})?(?:(?<!\.)\.(?![.\d])|[!?。！？])")
# A bare reply after a question is very often the other speaker, so a
# continuation that follows a question abstains instead of inheriting.
_CONTINUATION_QUESTION_VERBS = frozenset({
    "asked", "asks", "inquired", "inquires", "enquired", "enquires",
    "demanded", "demands",
})
_CONTINUATION_TRAILING_LINE_BREAK = lazy_compile(rf"{_LINE_BREAK}[ \t]*$")


def get_attribution_source_digest(source_text):
    """Bind UTF-8 source, abstaining from repair for unencodable strings."""
    try:
        return hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    except UnicodeError:
        return None


def get_attribution_snapshot_digest(value):
    """A strict JSON snapshot identity, or None when repair cannot bind it."""
    active = set()
    remaining = 100000

    def is_json(item, depth=0):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 64:
            return False
        kind = type(item)
        if item is None or kind in (bool, int, str):
            return True
        if kind is float:
            return math.isfinite(item)
        if kind not in (list, dict) or id(item) in active:
            return False
        active.add(id(item))
        try:
            if kind is dict:
                return all(type(key) is str and is_json(child, depth + 1)
                           for key, child in item.items())
            return all(is_json(child, depth + 1) for child in item)
        finally:
            active.remove(id(item))

    if not is_json(value):
        return None
    try:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        return None
    return hashlib.sha256(raw).hexdigest()


def get_attribution_identity_digest(entry):
    return get_attribution_snapshot_digest({key: entry.get(key)
                                            for key in ("type", "text")})


def _get_silent_folded_source_spans(source_text, needle_text):
    """Raw source spans of every needle, folding only the silent characters.

    Comparison ignores U+00AD/U+2060 (#2316); the returned offsets still point
    into the untouched source, because attribution proofs bind a raw-source
    digest and exact-shift repairs write offsets that must index it.
    """
    from dialogue_spans import get_source_match_positions
    folded, offsets = remove_silent_word_characters_with_offsets(source_text)
    needle = remove_silent_word_characters(needle_text)
    if not needle:
        return []
    positions = get_source_match_positions(folded, [needle]).get(needle, [])
    return [(offsets[position], offsets[position + len(needle) - 1] + 1)
            for position in positions]


def _get_attribution_name_resolution(established_names, aliases, alias_index):
    """Build the form/identity index shared by tag and answer lookup.

    Each established label and alias source contributes its own form and
    the short forms that can safely identify the same speaker.
    `form_index` answers with main's pre-#2378 key first, so a roster holding
    both `JOSÉ` and `JOSE` resolves `Jose` to main's `JOSE` (#2464 F1).

    `established_forms` keeps only the forms a directly established label (a
    cast canonical or roster label, not an alias source) supplies. An undotted
    tag whose spelling only folds onto an alias's bare form must keep the
    source-attested spelling rather than taking the alias target (#2509); a
    fold onto a directly established spelling still resolves that speaker
    (the #2464 unique fallback).
    """
    from speaker_identity import (get_speaker_identity_key,
                                  get_speaker_label_index)
    aliases = aliases or {}
    # Identity keys already owned by another label or alias target. A
    # title-stripped form is indexed only when it does not claim a different
    # character's key: "Lady John Vale" is John's wife, so indexing "JOHN VALE"
    # for her would make his own tag abstain (#2388 gate 1). The comparison is
    # by resolved identity, so another spelling of the same character is safe.
    claimed_keys = {}
    for other in sorted(set(established_names) | set(aliases)
                        | set(aliases.values()), key=str):
        other_key = get_speaker_identity_key(other)
        if other_key:
            claimed_keys.setdefault(
                other_key,
                get_speaker_identity_key(
                    _resolve_alias_canonical(other, aliases, alias_index)))
    alias_sources = set(aliases)
    form_canonicals = []
    established_form_canonicals = []
    for label in set(established_names) | alias_sources:
        canonical = _resolve_alias_canonical(label, aliases, alias_index)
        canonical_key = get_speaker_identity_key(canonical)
        titles, words = _get_speaker_title_and_words(label, compare_aliases=True)
        forms = [label]
        if words:
            forms.append(words[-1])
            # "John" in "Mrs. John Vale" can name her husband. Block
            # other short forms and source attestation unless an explicit
            # alias already resolves the name to this same person.
            if (len(words) > 1 and _MARRIED_WOMAN_TITLES.intersection(titles)
                    and claimed_keys.get(get_speaker_identity_key(words[0])) != canonical_key):
                form_canonicals.append((words[0], None))
            # Neither "John" nor "John Vale" establishes Mrs. John Vale
            # or St. John Vale. Keep the titled first name below.
            if (len(words) > 1 and "st" not in titles
                    and not _MARRIED_WOMAN_TITLES.intersection(titles)):
                forms.append(words[0])
                stripped = " ".join(words)
                claimed = claimed_keys.get(get_speaker_identity_key(stripped))
                if claimed is None or claimed == canonical_key:
                    forms.append(stripped)
            # Keep the title with the first personal component (Lord Henry),
            # but never treat a title alone as a character identity.
            title_count = len(label.split()) - len(words)
            if title_count:
                first = 2 if _get_title_key(words[0], compare_aliases=True) == "st" else 1
                forms.append(" ".join(label.split()[:title_count + first]))
        form_canonicals.extend((form, canonical) for form in forms)
        if label in established_names and label not in alias_sources:
            established_form_canonicals.extend((form, canonical) for form in forms)
    # Build the canonical sets through the one ordered index, and key them by
    # the form that index resolves to, so the tag lookup below asks the same
    # question (main's key first, the folded key only when main's key names
    # nothing).
    form_index = get_speaker_label_index(form for form, _ in form_canonicals)
    identities = {}
    for form, canonical in form_canonicals:
        matched = form_index.resolve(form)
        if matched is not None:
            identities.setdefault(matched, set()).add(canonical)
    established_forms = {form_index.resolve(form)
                         for form, _ in established_form_canonicals}
    established_forms.discard(None)
    # The title fallback also considers established alias targets.
    identity_labels = sorted(set(established_names) | set(aliases)
                             | set(aliases.values()), key=str)
    return form_index, identities, established_forms, identity_labels


def _resolve_attribution_answer(name, aliases, alias_index, established_names):
    """Resolve an answer label through the tag's exact personal-name evidence.

    The alias graph alone follows a fold-only edge such as `MR. JOSÉ -> ANNA`
    for the answer `MR. JOSE`, while the source tag `Mr. Jose` keeps the exact
    personal name JOSE (#2509). Dotted and spelled-out titles use the same
    personal lookup as the tag before the fold-only alias hop. Exact
    whole-form aliases keep their saved targets.
    """
    from speaker_identity import get_main_speaker_identity_key
    resolved = _resolve_alias_canonical(name, aliases, alias_index)
    if not _uses_title_lookup(name):
        return resolved
    form_index, identities, _established_forms, identity_labels = (
        _get_attribution_name_resolution(established_names, aliases, alias_index))
    matched_form = form_index.resolve(name)
    if (matched_form is not None
            and get_main_speaker_identity_key(matched_form)
            == get_main_speaker_identity_key(name)):
        return resolved
    candidates = identities.get(matched_form, ())
    personal = _resolve_dotted_tag_speaker(
        name, identity_labels, candidates, aliases, alias_index)
    return resolved if personal is None else personal


@lru_cache(maxsize=1)
def _get_tag_attestation_memo(source_digest):
    """-> the tag-name attestation verdicts for one source; callers fill it.

    Every attribution batch of a book passes the whole book as its source, and
    a book repeats few tag names, so each name is scanned once per source, not
    once per tag (#2511). The memo is keyed by the source digest, so another
    source never reads a stale verdict, and only the latest source is kept.
    """
    return {}


@lru_cache(maxsize=1)
def _get_tag_source_index(source_text):
    """Reuse one book's quote positions. Names and occurrence counts depend on the batch."""
    from dialogue_spans import spoken_spans
    spans = spoken_spans(source_text, "paired_quotes", strip_edges=False)
    if "‘" in source_text or "'" in source_text:
        paired = [(start - 1, end) for start, end in spans]
        singles = get_unambiguous_single_quoted_speech_spans(
            source_text, paired_openers=[start for start, _ in paired], joins_paragraphs=True)
        if singles:
            outer = _get_outer_quote_intervals(paired, singles, skip_crossings=True)
            spans = [(start + 1, end) for start, end in outer]
    span_index = {}
    for span_pos, (start, end) in enumerate(spans):
        content = source_text[start:end]
        # Typographic spaces (U+2000-U+200A, U+205F) stay part of the quotation here.
        content_start = start + len(content) - len(content.lstrip(_BOOK_DASH_SPACE))
        content_end = end - len(content) + len(content.rstrip(_BOOK_DASH_SPACE))
        span_index[content_end] = (content_start, span_pos)
    if any(char in source_text for char in SILENT_WORD_CHARACTERS):
        from array import array
        folded, offsets = remove_silent_word_characters_with_offsets(source_text)
        # Avoid retaining a Python integer for every character of the book.
        offsets = array("Q", offsets)
    else:
        folded, offsets = source_text, range(len(source_text))
    # Scan whole words once per book. A prefix of a longer word cannot
    # establish an undotted name. A lone letter can also name the letter
    # itself, so an initial always needs a roster match (#2918).
    undotted = {unicodedata.normalize("NFC", word[0]).casefold() for word in re.finditer(rf"\b{_TAG_WORD}", folded)
                if sum(1 for ch in word[0] if unicodedata.category(ch) not in ("Mn", "Mc", "Me")) > 1
                and word[0][0].isupper()
                and not _TAG_PERIOD.match(folded, word.end())}
    return spans, span_index, folded, offsets, undotted


class _AttributionTags(dict):
    """Keep unresolved titles and the earlier rows of a tagged quotation out of
    speaker proofs and exact-shift repairs."""

    def __init__(self, *args, unresolved_titles=None):
        super().__init__(*args)
        self.unresolved_titles = unresolved_titles or {}
        self.fragment_speakers = {}


class _PrecedingScriptRow(dict):
    """Keep the script position with the row through batch slices and votes."""

    def __init__(self, script, index):
        super().__init__(script[index])
        self.script = script
        self.index = index


class _PrecedingScriptRows(list):
    """Keep the script position of every row, also of the first, which has None before it.

    A slice keeps them. get_aligned_preceding_entries restores them after any
    other copy, as long as one row in it knows its script.
    """

    def __init__(self, rows, script, positions):
        super().__init__(rows)
        self.script = script
        self.positions = positions

    def __getitem__(self, key):
        rows = super().__getitem__(key)
        if isinstance(key, slice):
            return _PrecedingScriptRows(rows, self.script, self.positions[key])
        return rows


def get_preceding_entries(entries, indices):
    """The row just before each indexed row of `entries`, or None for the first."""
    preceding = []
    positions = []
    for index in indices:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"a row index must be an int, not {type(index).__name__}")
        if not 0 <= index < len(entries):
            raise IndexError(f"row index {index} is out of range for {len(entries)} rows")
        row = entries[index - 1] if index else None
        if isinstance(row, dict):
            row = _PrecedingScriptRow(entries, index - 1)
        preceding.append(row)
        positions.append(index)
    return _PrecedingScriptRows(preceding, entries, positions)


def get_aligned_preceding_entries(entries, preceding_entries=None):
    """`preceding_entries` as a list with one row for each of `entries`.

    A list, because Pass 2 slices the rows for each half and rereads them for
    each vote. A half can hold only the first row of the script, so the
    positions must be known before the split (#4554). Without rows, `entries`
    must be consecutive script rows.
    """
    if preceding_entries is None:
        return get_preceding_entries(entries, range(len(entries)))
    if isinstance(preceding_entries, _PrecedingScriptRows):
        preceding = preceding_entries[:]
    else:
        rows = list(preceding_entries)
        script = next((row.script for row in rows if isinstance(row, _PrecedingScriptRow)), [])
        preceding = _PrecedingScriptRows(
            rows, script, [row.index + 1 if isinstance(row, _PrecedingScriptRow) else 0 for row in rows])
    if len(preceding) != len(entries):
        raise ValueError(f"{len(preceding)} preceding rows for {len(entries)} entries")
    return preceding


def _iter_preceding_rows(previous):
    yield previous
    if isinstance(previous, _PrecedingScriptRow):
        for index in range(previous.index - 1, -1, -1):
            yield previous.script[index]


def _find_embedded_continuation_opener(text, start, end, open_mark):
    """-> last index in [start, end) of a paragraph-continuation `open_mark`, or -1."""
    pos = text.rfind(open_mark, start, end)
    while pos != -1:
        if _is_paragraph_continuation_opener(text, pos):
            return pos
        pos = text.rfind(open_mark, start, pos)
    return -1


def _count_spoken_prefix_rows(source, spans, span_pos, content_start, start, previous):
    """Match consecutive script rows back to this opener, never across a missing word.

    -> how many of them the closing tag speaks for, or None when they do not match.
    A repeated opening mark ends that count. It goes on with the same speech or,
    where the closing mark before it was lost, starts another character's (#4554, #4736).
    """
    raw_start, close = spans[span_pos]
    opener = raw_start - 1
    open_mark = source[opener]
    prefix = remove_silent_word_characters(source[content_start:start])
    end = len(prefix)
    tagged = None
    tail = remove_silent_word_characters(source[start:close])
    if open_mark in tail:
        full = prefix + tail
        if _find_embedded_continuation_opener(full, len(prefix), len(full), open_mark) != -1:
            tagged = 0
    for matched, row in enumerate(_iter_preceding_rows(previous)):
        if (not isinstance(row, dict) or row.get("type") != "SPOKEN"
                or not isinstance(row.get("text"), str)):
            return None
        # Step 1 omits the repeated opening mark of a continued paragraph.
        boundary = end
        while end and prefix[end - 1].isspace():
            end -= 1
        if end and prefix[end - 1] == open_mark and _is_paragraph_continuation_opener(prefix, end - 1):
            tagged = matched if tagged is None else tagged
            end -= 1
            while end and prefix[end - 1].isspace():
                end -= 1
        part = remove_silent_word_characters(row["text"].strip())
        if end == boundary or not part or not prefix.endswith(part, 0, end):
            return None
        part_start = end - len(part)
        if tagged is None and open_mark in part:
            at = _find_embedded_continuation_opener(prefix, part_start, end, open_mark)
            if at > part_start:
                tagged = matched
            elif at == part_start:
                tagged = matched + 1
        end = part_start
        if not end:
            # An adjacent quote can supply the first words of a split prefix
            # if Step 1 dropped their repetition in this speech (#3225).
            if row is not previous and span_pos:
                left, right = spans[span_pos - 1]
                other = remove_silent_word_characters(source[left:right].strip())
                if (not source[right + 1:opener].strip() and prefix.startswith(other)
                        and prefix[len(other):len(other) + 1].isspace()):
                    return None
            return matched + 1 if tagged is None else tagged
    return None


def _get_script_positions(entries, preceding):
    """-> (script, {script position: batch index}) for the rows whose place in the script is known."""
    script = preceding.script
    positions = {}
    for index, (entry, at) in enumerate(zip(entries, preceding.positions, strict=True)):
        # A neighbor from another place proves nothing about this row.
        if at < len(script) and isinstance(script[at], dict) and script[at].get("text") == entry.get("text"):
            positions[at] = index
    return script, positions


def _get_later_quote_rows(script, positions, folded_source, source_offsets, span_index):
    """-> the positions of the script rows that finish a quotation this batch leaves open.

    The tag after the last row names the speaker of the earlier rows too, so
    a batch that ends inside a quotation has to read on (#4554).
    """
    def is_spoken(row):
        return isinstance(row, dict) and row.get("type") == "SPOKEN" and isinstance(row.get("text"), str)

    def may_run_on(row):
        """Can this row end anywhere but at the end of a quotation?"""
        needle = remove_silent_word_characters(row["text"].strip())
        at = folded_source.find(needle) if needle else -1
        while at != -1:
            if source_offsets[at + len(needle) - 1] + 1 not in span_index:
                return True
            at = folded_source.find(needle, at + 1)
        return False

    later = []
    for position in positions:
        while (position + 1 < len(script) and position + 1 not in positions and is_spoken(script[position])
               and is_spoken(script[position + 1]) and may_run_on(script[position])):
            position += 1
            later.append(position)
    return later


def get_attribution_tag_proofs(entries, source_text, established_names=(),
                               speaker_aliases=None, preceding_entries=None):
    """Map batch indexes to uniquely resolved tags on the quotations they follow.

    A unique final fragment can carry a direct tag if consecutive spoken
    rows supply the rest of the quote. `preceding_entries` holds, for each
    entry, the row before it in the script. A batch can start inside a quote
    or skip rows, so its own previous entry is not always that row (#3225).
    Use get_preceding_entries for splits across batches. Without it, `entries`
    must be consecutive script rows.
    Repeated text stays uncheckable.
    Source matching is one shared traversal per batch, outside the retry loop.

    Returns ``(proofs, continuation_evidence)``. A continuation entry receives
    only the speaker name for a quotation that continues a paragraph's bare
    speech tag (``“Go,” Nita said. “Now.”``). Continuations never produce a
    full proof: they cannot feed the exact-shift repair, which needs
    reporting-tag/name offsets. Callers that need them pass both maps to
    get_attribution_tag_evidence_projection.
    """
    preceding_entries = get_aligned_preceding_entries(entries, preceding_entries)
    if not source_text:
        return {}, {}
    from dialogue_spans import get_source_match_positions
    from speaker_identity import (get_alias_resolution_index,
                                  get_main_speaker_identity_key,
                                  get_person_key)
    aliases = speaker_aliases or {}
    established_names = set(established_names)
    # One ordered index over the registry's sources and targets plus every
    # established/cast label. It is the same lookup every hop below makes, and a
    # target or cast label main's key finds stops the walk (#2464 r6 B1/B2).
    alias_index = get_alias_resolution_index(aliases, established_names)
    # The tag and answer paths share one form/identity index (#2509, Rule 15).
    form_index, identities, established_forms, identity_labels = (
        _get_attribution_name_resolution(established_names, aliases, alias_index))
    roster_keys = {
        unicodedata.normalize("NFC", remove_silent_word_characters(label)).casefold()
        for label in established_names
    }
    # Preserve spaces and punctuation so a short form or a dotted label
    # cannot establish a whole name. Only direct cast labels can supply
    # a new accent match. Keep the older identity rule for stress marks.
    roster_main_keys = set()
    roster_folded_labels = {}
    for label in established_names:
        person_key = get_person_key(label)
        if person_key:
            roster_main_keys.add((person_key, get_main_speaker_identity_key(label)))
            if alias_index.get_next_source(label) is None:
                roster_folded_labels.setdefault(person_key, set()).add(label)
    spans, span_index, folded_source, source_offsets, undotted = _get_tag_source_index(
        source_text)
    batch_size = len(entries)
    script, positions_in_batch = _get_script_positions(entries, preceding_entries)
    later = _get_later_quote_rows(script, positions_in_batch, folded_source, source_offsets, span_index)
    entries = [*entries, *(script[position] for position in later)]
    preceding_entries = [*preceding_entries, *get_preceding_entries(script, later)]
    # One folded traversal for the whole batch (#2316), so repeated retries do
    # not rescan the source and an occurrence count still spans every entry.
    folded_needles = [remove_silent_word_characters(entry.get("text", "").strip())
                      for entry in entries if entry.get("type") == "SPOKEN"]
    positions = get_source_match_positions(
        folded_source, [needle for needle in folded_needles if needle])
    source_digest = get_attribution_source_digest(source_text)
    context_digest = get_attribution_snapshot_digest([sorted(established_names), aliases])
    # An unencodable source has no digest, so it gets a memo of its own.
    attestation_memo = ({} if source_digest is None
                        else _get_tag_attestation_memo(source_digest))

    def resolve_name_speaker(name):
        """Speaker a tag or beat name resolves to, or None when unsure."""
        name = remove_silent_word_characters(name)
        if not _is_valid_tag_name(name):
            return None
        matched_form = form_index.resolve(name)
        candidates = identities.get(matched_form, ())
        titled = _uses_title_lookup(name)
        if None in candidates:
            return None
        exact_form = (
            matched_form is not None
            and get_main_speaker_identity_key(matched_form)
            == get_main_speaker_identity_key(name)
        )
        if not titled and len(candidates) == 1:
            if exact_form or matched_form in established_forms:
                return next(iter(candidates))
            # A fold-only match must not take its evidence from an alias's
            # bare form when main's key finds no spelling of the tag itself.
            # Fall through to the source-attested spelling (#2509).
        if titled:
            # #2386 / F4: source attestation cannot invent a titled identity.
            if exact_form:
                return next(iter(candidates)) if len(candidates) == 1 else None
            return _resolve_dotted_tag_speaker(
                name, identity_labels, candidates, aliases, alias_index)
        if not exact_form:
            attested = attestation_memo.get(name)
            if attested is None:
                attested = attestation_memo[name] = is_attested_name(name, source_text)
            if attested:
                # An ambiguous accent fallback cannot erase proof for the spelling
                # the source actually uses. Ambiguity on that spelling still abstains.
                return name.upper()
        return None

    def has_complete_tag_ending(match, span_pos, after):
        stop = _TAG_STOP.match(match.string, match.end())
        if stop is None or stop["ellipsis"] is None:
            return True
        suffix = match.string[stop.end():]
        rest = suffix.lstrip(" \t")
        if not rest:
            return (spans[span_pos][1] + len(after) == len(source_text)
                    or _PARAGRAPH_BREAK.search(after, 1) is not None)
        # A medial ellipsis can be followed by the rest of the same clause.
        return (rest[0] in _TAG_ELLIPSIS_CLOSERS
                or (rest != suffix and (rest[0].isupper() or rest[0] in _TAG_NEXT_QUOTE_OPENERS)))

    def is_complete_tag_tail(span_pos, period, after):
        """The period ends a paragraph or precedes an explicitly tagged quote."""
        if after is None:
            # A bare continuation may be a reply or part of the tag subject.
            return False
        close = spans[span_pos][1]
        if (period["ellipsis"] or "").startswith("."):
            # Keep #3914's abstention for a folded name before ASCII dots.
            return False
        tail = period.string
        rest = tail[period.end():]
        if tail[period.end() - 1] in "…。":
            rest = rest.lstrip("」』")
        rest = rest.lstrip()
        if not rest:
            # The end of a clipped 160-character window proves nothing.
            return (close + len(after) == len(source_text)
                    or _PARAGRAPH_BREAK.search(after, 1) is not None)
        opener = close + 1 + len(tail) - len(rest)
        if span_pos + 1 >= len(spans) or spans[span_pos + 1][0] != opener + 1:
            return False
        start, end = spans[span_pos + 1]
        if not _ends_on_speech_punctuation(source_text, start, end):
            return False
        # A quoted nickname can end in punctuation too. Read the neighboring
        # reporting clause before using the quote as a sentence boundary.
        next_after = source_text[end:end + 160]
        next_tail = _get_direct_tag_tail(next_after[1:])
        next_tag = _get_direct_speech_tag(next_tail, roster_keys)
        if next_tag is None or not has_complete_tag_ending(next_tag, span_pos + 1, next_after):
            return False
        # A surname like "Al Said" or "Said Ali" can match the tag pattern.
        # Require a lowercase verb before using a second quote to end this tag.
        verb = next_tag["verb_before"] or next_tag["verb_told"] or next_tag["verb_after"]
        return verb.islower()

    def is_abbreviation(word):
        word = unicodedata.normalize("NFC", remove_silent_word_characters(word))
        return is_rank_name_join(word + ".", len(word), _TAG_ABBREVIATIONS, rank_boundary_policy=None)

    def resolve_dotted_subject(name):
        # Use only whole established spellings (dots optional). The form
        # index alone also accepts short forms and ignores word boundaries.
        matched = form_index.resolve(name)
        candidates = identities.get(matched, ())
        if len(candidates) != 1:
            return None
        speaker = next(iter(candidates))
        if speaker is None or speaker not in established_names:
            return None
        if get_person_key(name.replace(".", "")) == get_person_key(speaker.replace(".", "")):
            return speaker
        return None

    def get_direct_tag(tail, span_pos, after):
        """Read through a possible abbreviation before accepting a shorter name."""
        tag = _get_direct_speech_tag(tail, roster_keys)
        rest = ""
        if tag:
            if not has_complete_tag_ending(tag, span_pos, after):
                return tag, None
            period = tag["after"] and _TAG_PERIOD.match(tail, tag.end("after"))
            if period:
                rest = tail[period.end():].lstrip(" \t")
            if (not rest or tag.end() != tag.end("after")
                    or not (rest[0].isupper() or rest[0].isdecimal())):
                return tag, resolve_tag_speaker(tag, span_pos, after)
        longer = _DOTTED_SPEECH_TAG.match(tail) if "." in tail else None
        name = longer["after" if tag else "before"] if longer is not None else None
        if longer is not None and name and (not tag or longer.end("after") > tag.end("after")):
            clean = unicodedata.normalize("NFC", remove_silent_word_characters(name))
            words = clean.split()
            letters = words[:-1] if words[-1].isdecimal() else words
            # Cast punctuation cannot turn a sentence stop into part of a name.
            if (_is_valid_tag_name(" ".join(letters))
                    and all(is_abbreviation(w[:-1]) for w in words if w.endswith("."))):
                # An unestablished leading initial in a series cannot
                # bypass the period guard (#3914).
                if (tag and len(words[0]) == 2 and words[0].endswith(".") and words[1].endswith(".")
                        and words[0][0].casefold() not in roster_keys):
                    return longer, None
                # An unresolved tag still blocks inheritance in either word order.
                speaker = None
                if has_complete_tag_ending(longer, span_pos, after):
                    speaker = resolve_dotted_subject(clean)
                return longer, speaker
        if not tag or not rest:
            return None, None
        # A new sentence ("Mira laughed.") leaves the short name intact.
        # An initial or abbreviation followed by a possible surname, even
        # one with a modifier outside the direct grammar, proves neither.
        if is_abbreviation(tag["after"].split()[-1]):
            subject = _SIBLING_TAG_INV_SUBJECT_SPLIT.split(rest, 1)[0].strip()
            modifier = next((w for w in subject.split() if w[:1].islower()), "")
            if rest[0].isdecimal() or not modifier or modifier in _SOURCE_PREP_STOPS:
                return tag, None
        return tag, resolve_tag_speaker(tag, span_pos, after)

    def resolve_tag_speaker(match, span_pos, after):
        """Speaker named by a direct or continuation tag, or None when unsure."""
        name = match["before"] or match["after"]
        if match["after"] and _TAG_OTHER_TITLE_START.match(name) and not _is_dotted_title_name(name):
            # A complete roster label such as MLLE ANNE still identifies
            # the speaker. Never infer a new identity across this period.
            label = " ".join(name.replace(".", "", 1).split())
            if form_index.resolve(label) is None:
                return None
            return resolve_name_speaker(label)
        if (match["after"] and len(name.split()) == 1
                and (period := _TAG_STOP.match(match.string, match.end("after")))):
            # Source attestation alone would let "said J. P. Huddle."
            # prove J. Neither a partial roster name nor an alias suffices.
            clean_name = remove_silent_word_characters(name)
            key = unicodedata.normalize("NFC", clean_name).casefold()
            if key not in roster_keys and (key not in undotted or key in _TAG_ABBREVIATIONS):
                if not is_complete_tag_tail(span_pos, period, after):
                    return None
                # Check the same spelling on both sides of the accent fold
                # (#3914). Neither "É. March" nor "Gén. Ben" proves a speaker.
                if sum(char.isalnum() for char in clean_name) < 2:
                    return None
                person_key = get_person_key(clean_name)
                word = person_key[0] if len(person_key) == 1 else ""
                if word.isalpha() and is_rank_name_join(
                        word + ".", len(word), _TAG_ABBREVIATIONS, rank_boundary_policy=None):
                    return None
                main_key = get_main_speaker_identity_key(clean_name)
                if (person_key, main_key) not in roster_main_keys:
                    labels = roster_folded_labels.get(person_key)
                    if not labels:
                        return None
                    speaker = resolve_name_speaker(name)
                    return speaker if speaker in labels else None
        return resolve_name_speaker(name)

    established_pool = established_names | set(aliases.values())

    def is_own_tag_subject(subject, speaker):
        """Whether a quotation's own tag subject names the continuation speaker.

        The resolved subject must join `speaker` the way validation joins an
        answer to tag evidence (`_is_same_tag_identity`), so the continuation
        never contradicts an answer that names the own tag's subject (#2387
        F1). A dotted title the cast does not establish ("Mr. Vholes" with
        no cast) does not resolve, so it is compared as written.
        """
        label = resolve_name_speaker(subject)
        if label is None and _uses_title_lookup(subject):
            label = remove_silent_word_characters(subject).upper()
        return label is not None and _is_same_tag_identity(
            label, speaker, established_pool)

    def get_following_tag_speaker(span_pos):
        """Speaker named by the tag immediately after a span, or None."""
        span_end = spans[span_pos][1]
        # Raw pair bounds already include the padding inside the closer.
        after_span = source_text[span_end:span_end + 160]
        if not after_span:
            return None
        direct, speaker = get_direct_tag(
            _get_direct_tag_tail(after_span[1:]), span_pos, after_span)
        if not direct:
            return None
        if direct.group("adv_before") and (direct.group("adv_after")
                                           or direct.group("adv_after_t")):
            return None
        obj = (direct.group("obj_b") or direct.group("obj_a")
               or direct.group("obj_t"))
        if obj is not None:
            obj_clean = remove_silent_word_characters(obj)
            if (obj_clean not in _TAG_OBJECT_PRONOUNS
                    and not _is_valid_tag_name(obj_clean)):
                return None
        return speaker

    def may_introduce_next_quote(text, span_pos, tag_end):
        """Can the tag after this quotation belong to the next one instead?

        The first quotation is over: it ends its sentence (#2388) or was cut
        off (#4546). The tag then runs on into the next quotation, straight
        after a comma or colon, or after a clause that ends in one:
        `"I won't go." Mara replied, turning to the door, "Then stay."`
        """
        ended = text[-1:] in _SENTENCE_END
        if not ended and text[-1:] not in _TAG_INTERRUPTION_MARKS:
            return False
        # Read past the tag from the source, not from the line-truncated
        # tail, so a single hard line wrap can be seen (#2388 gate 2).
        lead = _TAG_NEXT_QUOTE_LEAD.match(source_text, tag_end)
        if not lead:
            return False
        if source_text[lead.end():lead.end() + 1] in _TAG_NEXT_QUOTE_OPENERS:
            # Lower case goes on with the sentence that was cut off.
            return ended or not source_text[lead.end() + 1:lead.end() + 2].islower()
        if span_pos + 1 >= len(spans):
            return False
        following = spans[span_pos + 1][0]
        clause = source_text[lead.end():following - 1].rstrip()
        return (clause.endswith((",", ":")) and not _PARAGRAPH_BREAK.search(clause)
                and not source_text[following:following + 1].islower()
                and all(stop["word"] and is_abbreviation(stop["word"])
                        for stop in _TAG_CLAUSE_STOP.finditer(clause)))

    evidence = _AttributionTags()
    continuation_evidence = {}
    for index, (entry, previous) in enumerate(zip(entries, preceding_entries, strict=True)):
        if entry.get("type") != "SPOKEN":
            continue
        text = entry.get("text", "").strip()
        needle = remove_silent_word_characters(text)
        matches = positions.get(needle, [])
        if len(matches) != 1:
            continue
        start = source_offsets[matches[0]]
        end = source_offsets[matches[0] + len(needle) - 1] + 1
        if end not in span_index:
            continue
        content_start, span_pos = span_index[end]
        raw_start, close = spans[span_pos]
        opener = raw_start - 1
        earlier_rows = []
        if start != content_start:
            count = _count_spoken_prefix_rows(
                source_text, spans, span_pos, content_start, start, previous)
            if count is None:
                continue
            # The tag after the last row names the speaker of these rows too.
            if isinstance(previous, _PrecedingScriptRow):
                earlier_rows = [positions_in_batch[at] for at in range(previous.index - count + 1, previous.index + 1)
                                if at in positions_in_batch]
        after = source_text[close:close + 160]
        if not after or (source_text[opener], after[0]) not in _TAG_QUOTE_PAIRS:
            continue
        # The direct tag reads the paragraph with each single hard line wrap
        # as spaces of the same length, so a tag split by a wrap ("said Anna
        # / Vale.") is read and its offsets stay raw-source offsets for the
        # exact-shift repair (#2387). A paragraph break still ends it. The
        # continuation guards below get the same paragraph folded to single
        # spaces (#2391 r5).
        line_tail = _get_direct_tag_tail(after[1:])
        tail = _fold_continuation_line_wraps(after[1:])
        tag, speaker = get_direct_tag(line_tail, span_pos, after)
        if tag:
            # At most one optional -ly adverb, before or after the verb.
            if tag.group("adv_before") and (tag.group("adv_after")
                                            or tag.group("adv_after_t")):
                continue
            if (tag.group("before") and not line_tail.lstrip(" \t").startswith((",", ";"))
                    and may_introduce_next_quote(text, span_pos, close + 1 + tag.end())):
                continue
            obj = tag.group("obj_b") or tag.group("obj_a") or tag.group("obj_t")
            if obj is not None:
                obj_clean = remove_silent_word_characters(obj)
                if (obj_clean not in _TAG_OBJECT_PRONOUNS
                        and not _is_valid_tag_name(obj_clean)):
                    continue
            if speaker is None:
                subject = remove_silent_word_characters(tag["before"] or tag["after"])
                if _is_valid_tag_name(subject) and _uses_title_lookup(subject):
                    evidence.unresolved_titles.update(dict.fromkeys([*earlier_rows, index], subject))
                continue
            # Identity uses only fields the original evidence decision reads.
            # Opaque unrelated row metadata must not break the legacy projection.
            base = close + 1
            group = "before" if tag.group("before") else "after"
            evidence[index] = {
                "speaker": speaker, "source_sha256": source_digest,
                "entry_identity_sha256": get_attribution_identity_digest(entry),
                "quote_bounds": [start, end], "opener_offset": opener,
                "closing_offset": close,
                "reporting_tag_bounds": [base + tag.start(), base + tag.end()],
                "name_bounds": [base + tag.start(group), base + tag.end(group)],
                "resolver_context_sha256": context_digest,
            }
            evidence.fragment_speakers.update(dict.fromkeys(earlier_rows, speaker))
            # The quotation carries its own tag, even when its name did not
            # resolve: it must never inherit the previous quotation's speaker.
            continue
        # No direct tag after this quotation. A dash-attached tag or a
        # clause-shaped tag ("Kit began.", "Kit went on.") is still the
        # quotation's own tag, so it abstains instead of inheriting one.
        # An inverted tag that names one person ("says Mr. Ben with the air
        # of a tired man,") is kept, and the quotation inherits only when that
        # person is the continuation's speaker (#2387 F1).
        own_subject = None
        if _has_continuation_own_tag(tail):
            own_subject = _get_continuation_inverted_tag_subject(tail)
            if own_subject is None:
                continue
        # Otherwise a bare tag between this quotation and the previous one in
        # the same paragraph (``"Go," Nita said. "Now."``) names this
        # continuation's speaker. This is validation-only name evidence: it
        # never produces a proof, so it cannot reach the exact-shift repair.
        if (span_pos == 0 or start != content_start
                or source_text[opener] in _SINGLE_QUOTE_OPEN_CLOSE):
            continue
        prev_start, prev_end = spans[span_pos - 1]
        cur_start = spans[span_pos][0]
        if (prev_start <= 0 or prev_end >= len(source_text) or cur_start <= 0
                or (source_text[prev_start - 1], source_text[prev_end])
                not in _PAIRED):
            continue
        between = source_text[prev_end + 1:cur_start - 1]
        # A paragraph break is two line breaks with only horizontal whitespace
        # between. So is a line break with only whitespace after it before this
        # quotation: the quotation starts its own line, so it is a new turn and
        # must not inherit the tag before it (#2391 r6 BLOCKER 1). A line break
        # with the tag text after it is only a space inside the paragraph
        # (#2391 r5). CRLF is one line break here, not CR + LF (#2391 r7).
        if _PARAGRAPH_BREAK.search(between):
            continue
        if _CONTINUATION_TRAILING_LINE_BREAK.search(between):
            continue
        cont_tag = _BARE_CONTINUATION_TAG.match(
            _CONTINUATION_LINE_WRAP.sub(" ", between))
        if not cont_tag:
            continue
        # A bare reply after a question is very often the other speaker. A
        # question quotation (including ?! and a closing mark that follows the
        # ?) or a question tag verb therefore abstains instead of inheriting.
        if _quote_ends_with_question(source_text[prev_start:prev_end]):
            continue
        if _get_continuation_tag_verb(cont_tag) in _CONTINUATION_QUESTION_VERBS:
            continue
        speaker = resolve_tag_speaker(cont_tag, span_pos - 1, after=None)
        if speaker is None:
            continue
        if own_subject is not None and not is_own_tag_subject(own_subject, speaker):
            continue
        beat = _get_continuation_action_beat_subject(tail)
        if beat is not None and resolve_name_speaker(beat) != speaker:
            # The quotation is followed by a clause about another character, so
            # it is an action beat, not evidence that it continues the tag.
            continue
        # A paragraph that already carries two different tagged speakers is
        # the textbook unsure case: this quotation's bare tag may belong to
        # either of them. Abstain rather than guess the nearer one (LOW 3).
        paragraph_speakers = {speaker}
        earlier = span_pos - 1
        while earlier >= 0:
            gap = source_text[spans[earlier][1] + 1:spans[earlier + 1][0] - 1]
            if _PARAGRAPH_BREAK.search(gap):
                break
            tag_speaker = get_following_tag_speaker(earlier)
            if tag_speaker is not None:
                paragraph_speakers.add(tag_speaker)
            elif _has_continuation_own_tag(_fold_continuation_line_wraps(gap)):
                # A tag the direct read cannot resolve (a dotted title, a long
                # subject) still marks another speaker. The paragraph holds two
                # tagged speakers, so the nearer tag may be either: abstain
                # (#2391 r6 LOW 1). A named clause ("Kit asked herself.")
                # names its speaker, so its subject is resolved first. It
                # abstains only when it names someone else or cannot be
                # resolved (#2454). An inverted tag that names one person
                # ("says Mr. Ben with the air of a tired man,") is read the
                # same way (#2387 F1).
                gap_tail = _fold_continuation_line_wraps(gap)
                subject = (_get_continuation_named_clause_subject(
                    _get_continuation_guard_text(gap_tail))
                           or _get_continuation_inverted_tag_subject(gap_tail))
                paragraph_speakers.add(
                    speaker if subject is not None
                    and is_own_tag_subject(subject, speaker) else None)
            earlier -= 1
        if len(paragraph_speakers) >= 2:
            continue
        continuation_evidence[index] = speaker
    for rows in (evidence, evidence.unresolved_titles, continuation_evidence):
        for index in range(batch_size, len(entries)):
            rows.pop(index, None)
    return evidence, continuation_evidence


def get_attribution_tag_evidence_projection(proofs, continuation_evidence=None):
    """Legacy name evidence from proofs plus continuation-only speakers.

    Continuations deliberately carry no proof record, so their speakers can
    only be merged here. Keeping the merge in one place stops each caller from
    rebuilding it, and keeps a continuation out of the proof map the
    exact-shift repair consumes (Rule 15).
    """
    evidence = _AttributionTags(
        {**getattr(proofs, "fragment_speakers", {}),
         **{index: proof["speaker"] for index, proof in proofs.items()}},
        unresolved_titles=getattr(proofs, "unresolved_titles", None))
    evidence.update(continuation_evidence or {})
    return evidence


def get_attribution_tag_evidence(entries, source_text, established_names=(),
                                 speaker_aliases=None, preceding_entries=None):
    """Legacy name evidence, projected from the shared source proof."""
    proofs, continuations = get_attribution_tag_proofs(
        entries, source_text, established_names, speaker_aliases, preceding_entries)
    return get_attribution_tag_evidence_projection(proofs, continuations)


_ATTRIBUTION_REPAIR_UNSAFE_FIELDS = frozenset({
    "gender", "age_group", "ageless", "speaker_gender", "speaker_age_group",
    "speaker_ageless", "traits", "speaker_traits", "reason", "reasoning",
    "explanation", "confidence", "evidence", "judge", "judgement", "why",
})


def get_exact_attribution_shift_repair(frozen_entries, response_entries, source_text,
                                      proofs, tag_evidence, snapshot_digest,
                                      known_names=(), established_names=(),
                                      speaker_aliases=None, speaker_traits=False):
    """Prepare copied exact adjacent shifts; acceptance still needs the full provider gate.

    The caller computes proofs/projection once per batch and retains the raw
    answer. No pending correction survives a failed whole native gate.
    """
    aliases = speaker_aliases or {}
    context = [frozen_entries, sorted(established_names), sorted(known_names), aliases]
    unchanged = {"entries": response_entries}
    if (speaker_traits or not source_text or snapshot_digest is None
            or get_attribution_snapshot_digest(context) != snapshot_digest):
        return unchanged
    ok, _reason, ordered = index_head_check(frozen_entries, response_entries)
    if not ok or get_attribution_snapshot_digest(response_entries) is None:
        return unchanged
    from speaker_identity import (get_alias_resolution_index,
                                  get_normalized_speaker_label,
                                  resolve_speaker_label)
    source_digest = get_attribution_source_digest(source_text)
    if source_digest is None:
        return unchanged
    alias_index = get_alias_resolution_index(
        aliases, set(established_names) | set(known_names))
    answer_established = set(established_names) | set(known_names)
    resolver_digest = get_attribution_snapshot_digest([
        sorted(set(established_names) | set(known_names)), aliases])
    proposed = copy.deepcopy(ordered)
    changes = []
    for index, proof in proofs.items():
        if (type(index) is not int or not 0 <= index < len(frozen_entries) - 1
                or frozen_entries[index].get("type") != "SPOKEN"
                or frozen_entries[index + 1].get("type") != "NARRATOR"):
            continue
        left, right = ordered[index:index + 2]
        if (left.get("speaker") != "NARRATOR"
                or not isinstance(right.get("speaker"), str)
                or (set(left) | set(right) | set(frozen_entries[index])
                    | set(frozen_entries[index + 1])) & _ATTRIBUTION_REPAIR_UNSAFE_FIELDS
                or proof.get("source_sha256") != source_digest
                or proof.get("entry_identity_sha256") != get_attribution_identity_digest(frozen_entries[index])
                or proof.get("resolver_context_sha256") != resolver_digest):
            continue
        name = get_normalized_speaker_label(right["speaker"]).upper()
        expected = _resolve_alias_canonical(proof["speaker"], aliases, alias_index)
        if (name in ("", "UNKNOWN", "NARRATOR")
                or not resolve_speaker_label(
                    _resolve_attribution_answer(
                        name, aliases, alias_index, answer_established), [expected])):
            continue
        text = frozen_entries[index + 1].get("text", "")
        if not isinstance(text, str) or not text or text != text.strip(" \t"):
            continue
        begin = proof["closing_offset"] + 1
        while begin < len(source_text) and source_text[begin] in " \t":
            begin += 1
        end = proof["reporting_tag_bounds"][1]
        while end < len(source_text) and source_text[end] in " \t":
            end += 1
        matches = _get_silent_folded_source_spans(source_text, text)
        if (end >= len(source_text) or source_text[end] not in ",.!?:;"
                or len(matches) != 1 or matches[0][0] != begin
                or matches[0][1] < end + 1):
            continue
        proposed[index]["speaker"] = expected
        proposed[index + 1]["speaker"] = "NARRATOR"
        changes.append({"code": "exact_adjacent_attribution_shift", "indexes": [index, index + 1],
                        "speaker": expected, "source_sha256": source_digest,
                        "snapshot_sha256": snapshot_digest, "quote_bounds": proof["quote_bounds"],
                        "reporting_tag_bounds": proof["reporting_tag_bounds"],
                        "closing_offset": proof["closing_offset"],
                        "resolver_context_sha256": proof["resolver_context_sha256"],
                        "name_bounds": proof["name_bounds"],
                        "narration_bounds": [begin, matches[0][1]]})
    if not changes:
        return unchanged
    quality = validate_attribution(frozen_entries, proposed, source_text,
        known_names=known_names, established_names=established_names,
        speaker_aliases=aliases, tag_evidence=tag_evidence)
    if not quality["passed"]:
        return unchanged
    return {"entries": proposed, "accepted_metadata": {
        "repairs": changes, "answer_sha256": get_attribution_snapshot_digest(proposed)}}


def _has_conflicting_tag_title(subject, speaker, established_names):
    """An unresolved title can rule out an answer without naming a speaker."""
    from speaker_identity import get_main_speaker_identity_key, get_speaker_identity_key
    titles, words = _get_speaker_title_and_words(subject, compare_aliases=True)
    answer_titles, answer_words = _get_speaker_title_and_words(speaker, compare_aliases=True)
    titles = [title for title in titles if title in _COMPARABLE_TAG_TITLES]
    answer_titles = [title for title in answer_titles if title in _COMPARABLE_TAG_TITLES]
    if not titles or not words:
        return False
    # An extra word in St. John Rivers leaves St. John possible. A different
    # word in the same position (St. Clare) excludes it.
    surname = _get_st_surname_words(titles, words)
    answer_surname = _get_st_surname_words(answer_titles, answer_words)
    # The reader can stop at the J in St. J. Rivers. An initial on either
    # side leaves the surname uncertain, but outer titles can still conflict.
    if not any(len(get_speaker_identity_key(parts[0])) == 1
               for parts in (surname, answer_surname) if parts):
        if any(get_speaker_identity_key(a) != get_speaker_identity_key(b)
               for a, b in zip(surname, answer_surname, strict=False)):
            return True
    # A titled Saint John can fit St. John without proving they are the same person.
    if _is_dotted_title_name(subject) and titles == ["st"] and answer_surname:
        return False
    if answer_titles and not (answer_titles == ["st"] and surname):
        return answer_titles != titles
    # Mrs. Ada Vale may be Ada Vale herself. Only separate roster labels
    # for the same full name distinguish the two people here.
    if not (_MARRIED_WOMAN_TITLES.intersection(titles) and len(words) > 1):
        return False
    personal_key = get_main_speaker_identity_key(" ".join(words))
    if get_main_speaker_identity_key(speaker) != personal_key:
        return False
    if not any(get_main_speaker_identity_key(label) == personal_key for label in established_names):
        return False
    for label in established_names:
        label_titles, label_words = _get_speaker_title_and_words(label, compare_aliases=True)
        if (_MARRIED_WOMAN_TITLES.intersection(label_titles)
                and get_main_speaker_identity_key(" ".join(label_words)) == personal_key):
            return True
    return False


def validate_attribution(frozen_entries, response_entries, source_text=None,
                         known_names=None, tag_evidence=None, speaker_aliases=None,
                         established_names=None, preceding_entries=None):
    """Pass 2 gate. Verifies the index+head alignment, then requires every SPOKEN
    span to have a non-empty speaker other than NARRATOR, and every NARRATOR span
    to stay NARRATOR. `known_names` (a supplied cast, upper-case) skips only the
    speaker_not_in_source check: a cast list may name a character the text never
    capitalises ("THE STRANGER") or names once ("SILAS DURGAN").
    `preceding_entries` is only read when `tag_evidence` is not supplied; see
    get_attribution_tag_proofs."""
    known_names = known_names or frozenset()
    ok, reason, ordered = index_head_check(frozen_entries, response_entries)
    if not ok:
        return {"passed": False,
                "findings": [{"code": "alignment_violated", "message": reason,
                              **get_alignment_counts(frozen_entries, response_entries)}]}
    established_names = set(established_names or ()) | set(known_names)
    if tag_evidence is None:
        tag_evidence = get_attribution_tag_evidence(
            frozen_entries, source_text, established_names, speaker_aliases, preceding_entries)
    aliases = speaker_aliases or {}
    alias_index = None
    established_pool = None
    from speaker_identity import get_normalized_speaker_label
    findings = []
    for i, (frozen, item) in enumerate(zip(frozen_entries, ordered), 1):
        source_line = frozen.get("text", "")
        raw_speaker = strip_roster_alias_echo(item.get("speaker"))
        speaker = (raw_speaker.strip()
                   if isinstance(raw_speaker, str) and get_normalized_speaker_label(raw_speaker)
                   else "")
        if frozen.get("type") == "SPOKEN":
            # The prompt shows each entry as {"n", "type", "text"}, so the model
            # sometimes echoes the type back as the speaker. "SPOKEN" is
            # non-empty and is not NARRATOR, so it satisfied the checks below
            # and shipped as a character name - 326 entries in one book, and
            # present in 8 of 9 books measured. UNKNOWN is deliberately not
            # rejected here: it is the placeholder stabilize_speaker_identities
            # assigns for genuinely unresolved speakers.
            if (source_text and speaker
                    and speaker.upper() not in ("UNKNOWN", "NARRATOR")
                    and speaker.upper() not in known_names
                    and get_name_attestation_verdict(speaker, source_text)
                    == NAME_ATTESTATION_UNATTESTED):
                # The roster gate filters what goes IN; nothing filtered what
                # came OUT. The model invented FUTURE_ME - the protagonist's
                # future self, a phrase the book never capitalises - and
                # shipped it on 250 entries, 13% of one book. With MAILMAN,
                # ARUMANFI and SWORD_GOD_GARU_FARION that was 279 entries,
                # 14.6% of the book, attributed to names not in the text.
                message = (
                    "The speaker does not appear in the source text."
                    if _is_uncased_letter_name(remove_silent_word_characters(speaker))
                    else ("The speaker does not appear as a name in the source text "
                          "(a name must be written capitalised at least "
                          f"{'once' if get_name_attestation_threshold(source_text) == 1 else 'twice'}, "
                          "or be a full name the text writes whose personal name is).")
                )
                findings.append({"code": "speaker_not_in_source",
                                 "entry_number": i,
                                 "value": speaker,
                                 "source_line": source_line,
                                 "expected": _VALIDATION_EXPECTED["speaker_not_in_source"],
                                 "message": message})
                continue
            if speaker.upper() in ENTRY_TYPE_NAMES:
                findings.append({"code": "speaker_is_entry_type",
                                 "entry_number": i,
                                 "value": speaker,
                                 "source_line": source_line,
                                 "expected": _VALIDATION_EXPECTED["speaker_is_entry_type"],
                                 "message": "The speaker repeats the entry type "
                                            "instead of naming a character."})
                continue
            expected_speaker = tag_evidence.get(i - 1)
            subject = getattr(tag_evidence, "unresolved_titles", {}).get(i - 1)
            named = speaker.upper() not in ("UNKNOWN", "NARRATOR", "")
            if (subject and named
                    and _has_conflicting_tag_title(subject, speaker, established_names)):
                findings.append({"code": "speaker_contradicts_source_tag",
                                 "entry_number": i, "value": speaker,
                                 "source_line": source_line,
                                 "message": f"The title in {subject} conflicts with {speaker}."})
            if expected_speaker and named:
                from speaker_identity import (get_alias_resolution_index,
                                              resolve_speaker_label)
                if alias_index is None:
                    alias_index = get_alias_resolution_index(
                        aliases, established_names)
                    established_pool = established_names | set(aliases.values())
                canonical = _resolve_attribution_answer(
                    speaker.upper(), aliases, alias_index, established_names)
                expected_canonical = _resolve_alias_canonical(expected_speaker, aliases, alias_index)
                if (resolve_speaker_label(canonical, established_pool)
                        and not _is_same_tag_identity(canonical, expected_canonical, established_pool)):
                    findings.append({"code": "speaker_contradicts_source_tag",
                                     "entry_number": i, "value": speaker,
                                     "source_line": source_line,
                                     "expected": expected_speaker,
                                     "message": "The source speech tag "
                                                f"names {expected_speaker}, not {speaker}."})
            if not speaker or speaker.upper() == "NARRATOR":
                findings.append({"code": "spoken_not_named", "entry_number": i,
                                 "returned": speaker,
                                 "source_line": source_line,
                                 "expected": _VALIDATION_EXPECTED["spoken_not_named"],
                                 "message": "A spoken line was not assigned a character name."})
        else:  # NARRATOR (or any non-SPOKEN)
            if speaker.upper() != "NARRATOR":
                findings.append({"code": "narrator_renamed", "entry_number": i,
                                 "value": speaker,
                                 "source_line": source_line,
                                 "expected": _VALIDATION_EXPECTED["narrator_renamed"],
                                 "message": "A narrator line must keep the speaker NARRATOR."})
    return {"passed": not findings, "findings": findings}


def validate_instruct(prior_entries, response_entries, delivery_direction="off"):
    """Pass 3 gate. Verifies the index+head alignment (speaker/text are supplied
    by the frozen entry, not the model, so they cannot change), and requires a
    non-empty instruct on every entry. A delivery-direction mode (#1258) also
    requires its fields: a known gap, and in the directed modes an action, a
    delivery note (directed only; action_only discards it) and an `answers`
    that is null or an earlier entry of this request, in place of the instruct."""
    ok, reason, ordered = index_head_check(prior_entries, response_entries)
    if not ok:
        return {"passed": False,
                "findings": [{"code": "alignment_violated", "message": reason,
                              **get_alignment_counts(prior_entries, response_entries)}]}
    if delivery_direction not in DELIVERY_DIRECTIONS:
        raise ValueError(f"unknown delivery direction {delivery_direction!r}")
    directed = delivery_direction in ("directed", "action_only")
    findings = []

    def add(code, i, prior, message):
        findings.append({"code": code, "entry_number": i,
                         "source_line": prior.get("text", ""),
                         "expected": _VALIDATION_EXPECTED[code], "message": message})

    def is_text(value):
        return isinstance(value, str) and any(ch.isalnum() for ch in value)

    for i, (prior, item) in enumerate(zip(prior_entries, ordered), 1):
        if not directed and not is_text(item.get("instruct")):
            add("missing_instruct", i, prior, "Every entry needs a non-empty instruct.")
        if delivery_direction != "off" and item.get("gap") not in GAP_LABELS:
            add("invalid_gap", i, prior, "Every entry needs a gap from the allowed set.")
        if not directed:
            continue
        if not is_text(item.get("action")):
            add("missing_action", i, prior, "Every entry needs an action.")
        if delivery_direction == "directed" and not is_text(item.get("delivery")):
            add("missing_delivery", i, prior, "Every entry needs a delivery note.")
        if "answers" not in item:
            add("invalid_answers", i, prior,
                "Every directed entry needs an answers key (null when there is no reply).")
            continue
        answers = coerce_index(item.get("answers"))
        if answers is not None and (isinstance(answers, bool) or not isinstance(answers, int)
                                    or not 0 <= answers < i - 1):
            add("invalid_answers", i, prior,
                "answers must be null or the index of an earlier entry in this request.")
    return {"passed": not findings, "findings": findings}
