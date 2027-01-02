"""Three-pass script generation orchestrator (segment -> attribute -> instruct).
See docs/superpowers/specs/2026-07-21-three-pass-script-generation-design.md."""

if __name__ == '__main__':
    from review_startup import install_path_free_excepthook
    install_path_free_excepthook()

import argparse
from script_recovery_facts import get_saved_source_proof, three_pass_checkpoint_path, three_pass_manifest_path
import hashlib
import json
from generation_checkpoint_deltas import (
    GenerationCheckpointDeltas,
    get_generation_checkpoint_snapshot,
    load_generation_delta_checkpoint,
)
from run_spec_receipt import CHECKPOINT_DIGEST, get_checkpoint_spec_digest
from quote_role_parser import get_parser_identity
from chunk_status_journal import is_active_script_output
import os
import re
import sys
import time
import uuid
from pathlib import Path
from collections import Counter
from dataclasses import replace
from http import HTTPStatus
from types import MappingProxyType
from core import llm_timeout_seconds
from cast_list_settings import has_cast_build_choice
from source_encoding import read_source_text, get_normalized_source_newlines
from llm_provider import (
    FailoverClient,
    make_run_client,
    get_effective_authorization,
    apply_script_split_policy,
    is_transport_failure,
    get_run_model_binding,
    get_run_fingerprint_identity,
)
from llm_request_budget import get_prompt_token_estimate
from judge_reason_log import record_judge_run
from generate_script import (
    split_into_chunk_records,
    get_preprocessed_source,
    LLMGenParams,
    split_failed_chunk,
    is_trigram_only_near_miss,
    ensure_run_request_params,
    validate_generation_output_path,
    print_pronunciation_rule_losses,
)
from dialogue_spans import apply_dialogue_map
from bracket_roles import (
    BRACKET_ROLES_KEY,
    MODEL_SYSTEM_KEY,
    get_bracket_paragraphs,
    get_bracket_role_rows,
    get_bracket_choice_fields,
    get_updated_bracket_metadata,
    is_bracket_system_row,
    get_model_system_prompt,
    get_model_system_rows,
    is_model_system_allowed,
)
from script_preflight import (
    audit_unicode_text,
    replacement_load_is_acceptable,
    replacement_repair_hint,
)
from silent_word_characters import remove_silent_word_characters
from speaker_traits import get_established_traits
from repair_source_encoding import preflight_source
from script_repair import build_deterministic_repair
from compact_pass1 import segment_chunk_compact
from narrator_prompt import get_valid_narrator_name, is_narrator_attested, normalize_narrator_name
from json_depth import loads_bounded
from sara_pov_context import (
    get_pov_cuts,
    get_pov_sections,
    get_row_narrators,
    get_rows_with_pov,
    get_valid_pov_map,
    iter_pov_batches,
    iter_pov_chunk_cuts,
    split_rows_at_pov_cuts,
)
from pass_quality import (
    get_checkpoint_segment_cut,
    is_completed_prefix_matching,
    ParagraphCutEvidence,
    get_admitted_segment_cut,
    get_name_attestation_verdict,
    get_preceding_entries,
    classify_lexical_quote_regions,
    validate_segment_for_controls,
    iter_chunk_quote_analyses,
    LEGACY_AUTO_QUOTE_ROLES,
    GROUNDED_AUTO_QUOTE_ROLES,
    MATRIX_REPORT_AUTO_QUOTE_ROLES,
    REPORT_SUBJECT_AUTO_QUOTE_ROLES,
    TIMED_QUALIFIER_AUTO_QUOTE_ROLES,
    ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES,
    QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES,
    HOST_PREDICATE_AUTO_QUOTE_ROLES,
    ORDERED_ASIDE_AUTO_QUOTE_ROLES,
    ASIDE_SPAN_AUTO_QUOTE_ROLES,
    MAIN_CLAUSE_AUTO_QUOTE_ROLES,
    ASSERTION_AUTO_QUOTE_ROLES,
    TIME_AUTO_QUOTE_ROLES,
    validate_segment_quality,
    validate_attribution,
    DELIVERY_DIRECTIONS,
    analyze_outer_quote_regions,
    split_outer_quote_regions,
)
from roxy_quote_vocabulary import get_step1_reading_version, update_step1_reading
from language_prompt_packs import PROMPT_LANGUAGE_MODES, detect_book_language
from lilia_turn_slip import (
    build_recheck_plan,
    build_saved_record,
    build_slice_passage,
    get_answer_key,
    get_matching_annotations,
    get_rechecked_speakers,
    get_record_with_hand_rows,
    get_restored_rows,
    get_rows_with_speakers,
    get_saved_record,
)
from review_script import normalize_text
from config_settings import load_app_config, get_generation_config, is_turn_slip_recheck_on
from lmstudio_settings import (
    ensure_ideal_settings,
    get_active_llm_config,
    get_effective_max_tokens,
    get_failover_llm_config,
    TokenBudgetError,
)
from utils import (
    backup_file_with_timestamp,
    get_runtime_data_dir,
    get_app_config_path,
    atomic_json_write,
    is_nonverbal_text,
    file_lock,
)
from review_startup import (
    get_safe_file_name,
    get_safe_load_error,
    get_path_free_text,
    record_run_refusal,
    RunRefusal,
)

from sylphiette_three_pass_settings import (
    ATTRIBUTE_TOKENS_PER_ENTRY,
    BATCH_SIZE,
    CHARACTER_DEFAULT_INSTRUCT,
    DEFAULT_MODEL_PROFILES_PATH,
    GENERATION_SETUP_FIELDS,
    INSTRUCT_TOKENS_PER_ENTRY,
    LARGE_CONTEXT_CHARS,
    MAX_REPLACEMENT_DENSITY,
    MODEL_PROFILE_SETTINGS,
    REASONING_ALLOWANCE_FLOOR,
    ReasoningAllowance,
    _get_saved_reasoning_allowance,
    _record_resolution,
    as_profile_mapping,
    bound_index_request_params,
    copy_run_params,
    get_batch_config_digest,
    get_book_language_params,
    get_generation_setting_sources,
    get_indexed_reasoning_request_params,
    get_initial_reasoning_allowance,
    get_three_pass_run_params,
    get_unspaced_output_token_estimate,
    get_unspaced_reply_rows,
    is_speaker_traits_prompt,
    is_three_pass_context_required,
    load_default_model_profiles,
    resolve_attribute_prompt,
    resolve_chunk_size,
    resolve_completion_ceiling,
    resolve_delivery_direction,
    resolve_hard_max_tokens,
    resolve_index_output_ceiling,
    resolve_model_profile,
    resolve_three_pass_generation_settings,
    resolve_three_pass_prompt,
    validate_instruct_context_chars,
)
from sylphiette_cast_context import (
    MIN_ROSTER_ATTESTATIONS,
    attested_new_speakers,
    build_instruct_surround,
    build_roster,
    build_window_surround,
    get_cast_alias_pairs,
    get_cast_from_data,
    get_entry_window_bounds,
    get_missing_attribute_contexts,
    get_missing_entry_contexts,
    is_cast_alias_allowed,
    iter_entry_windows,
    iter_unique_entry_batches,
    load_cast,
)
from sylphiette_segment_step import (
    ASIDE_SPAN_NATIVE_QUOTE_PLAN,
    ASIDE_SPAN_QUOTE_CUT_PLAN,
    ASSERTION_NATIVE_QUOTE_PLAN,
    ASSERTION_QUOTE_CUT_PLAN,
    ATTACHED_NATIVE_QUOTE_PLAN,
    ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN,
    ATTACHED_QUALIFIER_QUOTE_CUT_PLAN,
    ATTACHED_QUOTE_CUT_PLAN,
    AUTO_QUOTE_CUT_PLAN,
    BINARY_TAIL_AUTO_CUT_PLAN,
    BOUND_NATIVE_QUOTE_PLAN,
    BOUND_QUOTE_CUT_PLAN,
    CLAUSE_NATIVE_QUOTE_PLAN,
    CLAUSE_QUOTE_CUT_PLAN,
    CONTEXT_BINARY_AUTO_CUT_PLAN,
    EVENT_NATIVE_QUOTE_PLAN,
    EVENT_QUOTE_CUT_PLAN,
    GOVERNING_NATIVE_QUOTE_PLAN,
    GOVERNING_QUOTE_CUT_PLAN,
    GROUNDED_NATIVE_QUOTE_PLAN,
    GROUNDED_QUOTE_CUT_PLAN,
    HOST_PREDICATE_NATIVE_QUOTE_PLAN,
    HOST_PREDICATE_QUOTE_CUT_PLAN,
    MAIN_CLAUSE_NATIVE_QUOTE_PLAN,
    MAIN_CLAUSE_QUOTE_CUT_PLAN,
    MATRIX_REPORT_NATIVE_QUOTE_PLAN,
    MATRIX_REPORT_QUOTE_CUT_PLAN,
    NATIVE_AUTO_QUOTE_PLAN,
    ORDERED_ASIDE_NATIVE_QUOTE_PLAN,
    ORDERED_ASIDE_QUOTE_CUT_PLAN,
    PARSE_AGREEMENT_NATIVE_QUOTE_PLAN,
    PASS1_FORMATS,
    QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN,
    QUALIFIED_PREDICATE_QUOTE_CUT_PLAN,
    READER_EVENT_NATIVE_QUOTE_PLAN,
    READER_EVENT_QUOTE_CUT_PLAN,
    READING_NATIVE_QUOTE_PLAN,
    READING_QUOTE_CUT_PLAN,
    REPORT_SUBJECT_NATIVE_QUOTE_PLAN,
    REPORT_SUBJECT_QUOTE_CUT_PLAN,
    SEGMENTATION_MODES,
    STEP_NAMES,
    TAIL_AUTO_CUT_PLAN,
    TIMED_QUALIFIER_NATIVE_QUOTE_PLAN,
    TIMED_QUALIFIER_QUOTE_CUT_PLAN,
    TIME_NATIVE_QUOTE_PLAN,
    TIME_QUOTE_CUT_PLAN,
    UTTERANCE_QUOTE_CUT_PLAN,
    apply_segment_gate_controls,
    does_request_fit_context,
    drop_whitespace_entries,
    get_auto_quote_policy,
    get_auto_segment_prompt,
    get_blocking_codes,
    get_context_bleed_entry_number,
    get_context_rescue_settings,
    get_context_rescue_windows,
    get_missing_resolutions,
    get_missing_run_warning,
    get_segment_analysis,
    get_segment_auto_quote_policy,
    get_segment_request_prompts,
    get_segment_stop_reason,
    get_segment_user_prompt,
    get_settled_marks_regions,
    get_step1_quote_decisions,
    get_step1_quote_resolutions,
    has_voiced_label,
    is_marks_split_unvouched,
    is_missing_resolutions,
    is_permanent_script_failure,
    is_single_quote_split_unvouched,
    is_speech_end_doubtful,
    quote_regions_decision,
    rescue_chunk_with_context,
    segment_chunk,
    segment_chunk_adaptively,
    segment_chunk_with_context,
    select_preflight_chunks,
    should_rescue_with_context,
    validate_segment_for_params,
)
from sylphiette_annotate_steps import (
    ATTRIBUTION_RESPONSE_SCHEMA,
    GAP_PAUSE_MS,
    PASS2_KEEP_SCOPES,
    PassExhausted,
    SPEAKER_MAX_CHARS,
    SURROUND_AFTER_HEADER,
    SURROUND_BEFORE_HEADER,
    _pair_answers,
    append_cast_alias_evidence,
    apply_gap_pauses,
    attribute_batch,
    attribute_batch_voted,
    build_attribute_request,
    build_instruct_request,
    check_deterministic_instruct_budget,
    default_instruct,
    does_instruct_batch_fit_context,
    get_attribute_pending_entries,
    get_attribute_sizing_request,
    get_attribution_response_schema,
    get_cast_speaker,
    get_delivery_review_info,
    get_deterministic_named_entry,
    get_directed_entry,
    get_exact_index_schema,
    get_gap_counts,
    get_named_from_answer,
    instruct_batch,
    is_attribution_outage,
    keep_exhausted_answer,
    majority_vote,
    retry_delivery_instructions,
    validate_attribution_vote_settings,
    vote_seeds,
)
from sylphiette_segment_cut_plan import (
    ATTACHMENT_RANK_CUT_PLAN,
    BINARY_TAIL_RANK_CUT_PLAN,
    CLAUSE_RANK_CUT_PLAN,
    CONFERRED_RANK_CUT_PLAN,
    CONTEXTUAL_RANK_CUT_PLAN,
    CONTEXT_BINARY_RANK_CUT_PLAN,
    DIRECTIONAL_RANK_CUT_PLAN,
    EVENT_PHRASE_RANK_CUT_PLAN,
    EXECUTION_CUT_PLAN,
    EXECUTION_SPLIT_CUT_PLAN,
    FRONTED_PERSON_CUT_PLAN,
    GOAL_RANK_CUT_PLAN,
    GROUNDED_RANK_CUT_PLAN,
    LEGACY_CUT_PLAN,
    NATIVE_CONTEXT_CUT_PLAN,
    NATIVE_CUT_PLAN_KEY,
    NATIVE_QUOTE_PLANS,
    OUTPUT_ESTIMATE_KEY,
    POSSESSIVE_DATIVE_RANK_CUT_PLAN,
    PREDICATE_RANK_CUT_PLAN,
    PROGRESSIVE_RANK_CUT_PLAN,
    RANK_NAME_CUT_PLAN,
    RECIPIENT_RANK_CUT_PLAN,
    RELIEF_COMPLEMENT_RANK_CUT_PLAN,
    SCULPTURAL_RELIEF_RANK_CUT_PLAN,
    SourceCutError,
    TAIL_RANK_CUT_PLAN,
    TERMINAL_RANK_CUT_PLAN,
    TITLE_AWARE_CUT_PLAN,
    UNSPACED_OUTPUT_ESTIMATE,
    UnreadableCutPlanError,
    VERIFIED_SPLIT_CUT_PLAN,
    does_attribute_layout_fit,
    get_checkpoint_cut_plan,
    get_context_cut_plan,
    get_forecast_quote_entries,
    get_fresh_native_cut_plan,
    get_inert_parser_fields,
    get_initial_three_pass_artifacts,
    get_layout_output_estimate,
    get_output_estimate_fields,
    get_output_source_cut_plan,
    get_quotation_style_fields,
    get_quote_coverage_refusal,
    get_receipt_checkpoint_fingerprint,
    get_run_quotation_style,
    get_saved_cut_plan,
    get_saved_plan_fields,
    get_seeded_attribution_roster,
    get_segment_chunk_records,
    get_source_cut_plan,
    get_source_quote_coverage,
    is_checkpoint_bound_to_spec,
    is_spec_literal_source_preserving,
    is_valid_three_pass_segment_cursor,
    is_verified_split_plan,
    iter_planned_attribute_requests,
    validate_checkpoint_fingerprint,
    validate_three_pass_checkpoint,
)
from sylphiette_three_pass_checkpoint import (
    _load_three_pass_checkpoint,
    _refuse_checkpoint_replay_over_edited_publication,
    _save_three_pass_checkpoint,
    _verify_unmarked_checkpoint_layout,
    _write_manifest,
    get_attribution_prompt_params,
    get_section_attribution_prompt,
    get_auto_segment_prompt_fields,
    get_interrupted_checkpoint_cut,
    get_native_three_pass_fingerprint,
    get_pasted_entries,
    get_segment_chunk_digests,
    get_three_pass_manifest_snapshot,
    get_three_pass_publication_blocker,
    get_three_pass_unchecked_count,
    load_three_pass_completion_manifest,
    three_pass_fingerprint,
    validate_auto_segment_prompt,
)
from sylphiette_three_pass_preflight import (
    build_three_pass_request_preflight,
    get_accepted_chunk_size,
    get_largest_segment_completion,
    get_preflight_sample_info,
    get_three_pass_planned_calls,
    get_three_pass_planning_entries,
    get_three_pass_preflight_capacity,
    planned_calls_from_preflight,
)

__all__ = (
    "ASIDE_SPAN_AUTO_QUOTE_ROLES",
    "ASIDE_SPAN_NATIVE_QUOTE_PLAN",
    "ASIDE_SPAN_QUOTE_CUT_PLAN",
    "ASSERTION_AUTO_QUOTE_ROLES",
    "ASSERTION_NATIVE_QUOTE_PLAN",
    "ASSERTION_QUOTE_CUT_PLAN",
    "ATTACHED_NATIVE_QUOTE_PLAN",
    "ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES",
    "ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN",
    "ATTACHED_QUALIFIER_QUOTE_CUT_PLAN",
    "ATTACHED_QUOTE_CUT_PLAN",
    "ATTACHMENT_RANK_CUT_PLAN",
    "ATTRIBUTE_TOKENS_PER_ENTRY",
    "ATTRIBUTION_RESPONSE_SCHEMA",
    "AUTO_QUOTE_CUT_PLAN",
    "BATCH_SIZE",
    "BINARY_TAIL_AUTO_CUT_PLAN",
    "BINARY_TAIL_RANK_CUT_PLAN",
    "BOUND_NATIVE_QUOTE_PLAN",
    "BOUND_QUOTE_CUT_PLAN",
    "CHARACTER_DEFAULT_INSTRUCT",
    "CHECKPOINT_DIGEST",
    "CLAUSE_NATIVE_QUOTE_PLAN",
    "CLAUSE_QUOTE_CUT_PLAN",
    "CLAUSE_RANK_CUT_PLAN",
    "CONFERRED_RANK_CUT_PLAN",
    "CONTEXTUAL_RANK_CUT_PLAN",
    "CONTEXT_BINARY_AUTO_CUT_PLAN",
    "CONTEXT_BINARY_RANK_CUT_PLAN",
    "DEFAULT_MODEL_PROFILES_PATH",
    "DIRECTIONAL_RANK_CUT_PLAN",
    "EVENT_NATIVE_QUOTE_PLAN",
    "EVENT_PHRASE_RANK_CUT_PLAN",
    "EVENT_QUOTE_CUT_PLAN",
    "EXECUTION_CUT_PLAN",
    "EXECUTION_SPLIT_CUT_PLAN",
    "FRONTED_PERSON_CUT_PLAN",
    "GAP_PAUSE_MS",
    "GENERATION_SETUP_FIELDS",
    "GOAL_RANK_CUT_PLAN",
    "GOVERNING_NATIVE_QUOTE_PLAN",
    "GOVERNING_QUOTE_CUT_PLAN",
    "GROUNDED_AUTO_QUOTE_ROLES",
    "GROUNDED_NATIVE_QUOTE_PLAN",
    "GROUNDED_QUOTE_CUT_PLAN",
    "GROUNDED_RANK_CUT_PLAN",
    "HOST_PREDICATE_AUTO_QUOTE_ROLES",
    "HOST_PREDICATE_NATIVE_QUOTE_PLAN",
    "HOST_PREDICATE_QUOTE_CUT_PLAN",
    "INSTRUCT_TOKENS_PER_ENTRY",
    "LARGE_CONTEXT_CHARS",
    "LEGACY_AUTO_QUOTE_ROLES",
    "LEGACY_CUT_PLAN",
    "MAIN_CLAUSE_AUTO_QUOTE_ROLES",
    "MAIN_CLAUSE_NATIVE_QUOTE_PLAN",
    "MAIN_CLAUSE_QUOTE_CUT_PLAN",
    "MATRIX_REPORT_AUTO_QUOTE_ROLES",
    "MATRIX_REPORT_NATIVE_QUOTE_PLAN",
    "MATRIX_REPORT_QUOTE_CUT_PLAN",
    "MAX_REPLACEMENT_DENSITY",
    "MIN_ROSTER_ATTESTATIONS",
    "MODEL_PROFILE_SETTINGS",
    "NATIVE_AUTO_QUOTE_PLAN",
    "NATIVE_CONTEXT_CUT_PLAN",
    "NATIVE_CUT_PLAN_KEY",
    "NATIVE_QUOTE_PLANS",
    "ORDERED_ASIDE_AUTO_QUOTE_ROLES",
    "ORDERED_ASIDE_NATIVE_QUOTE_PLAN",
    "ORDERED_ASIDE_QUOTE_CUT_PLAN",
    "OUTPUT_ESTIMATE_KEY",
    "PARSE_AGREEMENT_NATIVE_QUOTE_PLAN",
    "PASS1_FORMATS",
    "PASS2_KEEP_SCOPES",
    "POSSESSIVE_DATIVE_RANK_CUT_PLAN",
    "PREDICATE_RANK_CUT_PLAN",
    "PROGRESSIVE_RANK_CUT_PLAN",
    "PassExhausted",
    "QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES",
    "QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN",
    "QUALIFIED_PREDICATE_QUOTE_CUT_PLAN",
    "RANK_NAME_CUT_PLAN",
    "READER_EVENT_NATIVE_QUOTE_PLAN",
    "READER_EVENT_QUOTE_CUT_PLAN",
    "READING_NATIVE_QUOTE_PLAN",
    "READING_QUOTE_CUT_PLAN",
    "REASONING_ALLOWANCE_FLOOR",
    "RECIPIENT_RANK_CUT_PLAN",
    "RELIEF_COMPLEMENT_RANK_CUT_PLAN",
    "REPORT_SUBJECT_AUTO_QUOTE_ROLES",
    "REPORT_SUBJECT_NATIVE_QUOTE_PLAN",
    "REPORT_SUBJECT_QUOTE_CUT_PLAN",
    "ReasoningAllowance",
    "SCULPTURAL_RELIEF_RANK_CUT_PLAN",
    "SEGMENTATION_MODES",
    "SPEAKER_MAX_CHARS",
    "STEP_NAMES",
    "SURROUND_AFTER_HEADER",
    "SURROUND_BEFORE_HEADER",
    "SourceCutError",
    "TAIL_AUTO_CUT_PLAN",
    "TAIL_RANK_CUT_PLAN",
    "TERMINAL_RANK_CUT_PLAN",
    "TIMED_QUALIFIER_AUTO_QUOTE_ROLES",
    "TIMED_QUALIFIER_NATIVE_QUOTE_PLAN",
    "TIMED_QUALIFIER_QUOTE_CUT_PLAN",
    "TIME_AUTO_QUOTE_ROLES",
    "TIME_NATIVE_QUOTE_PLAN",
    "TIME_QUOTE_CUT_PLAN",
    "TITLE_AWARE_CUT_PLAN",
    "UNSPACED_OUTPUT_ESTIMATE",
    "UTTERANCE_QUOTE_CUT_PLAN",
    "UnreadableCutPlanError",
    "VERIFIED_SPLIT_CUT_PLAN",
    "analyze_outer_quote_regions",
    "append_cast_alias_evidence",
    "apply_gap_pauses",
    "apply_segment_gate_controls",
    "as_profile_mapping",
    "attested_new_speakers",
    "attribute_batch",
    "attribute_batch_voted",
    "bound_index_request_params",
    "build_attribute_request",
    "build_deterministic_repair",
    "build_instruct_request",
    "build_instruct_surround",
    "build_roster",
    "build_three_pass_request_preflight",
    "build_window_surround",
    "check_deterministic_instruct_budget",
    "classify_lexical_quote_regions",
    "copy_run_params",
    "default_instruct",
    "does_attribute_layout_fit",
    "does_instruct_batch_fit_context",
    "does_request_fit_context",
    "drop_whitespace_entries",
    "get_accepted_chunk_size",
    "get_attribute_pending_entries",
    "get_attribute_sizing_request",
    "get_attribution_prompt_params",
    "get_attribution_response_schema",
    "get_auto_quote_policy",
    "get_auto_segment_prompt",
    "get_batch_config_digest",
    "get_blocking_codes",
    "get_book_language_params",
    "get_cast_alias_pairs",
    "get_cast_from_data",
    "get_cast_speaker",
    "get_checkpoint_cut_plan",
    "get_context_bleed_entry_number",
    "get_context_cut_plan",
    "get_context_rescue_settings",
    "get_context_rescue_windows",
    "get_delivery_review_info",
    "get_deterministic_named_entry",
    "get_directed_entry",
    "get_effective_max_tokens",
    "get_entry_window_bounds",
    "get_exact_index_schema",
    "get_forecast_quote_entries",
    "get_fresh_native_cut_plan",
    "get_gap_counts",
    "get_generation_setting_sources",
    "get_indexed_reasoning_request_params",
    "get_inert_parser_fields",
    "get_initial_reasoning_allowance",
    "get_initial_three_pass_artifacts",
    "get_interrupted_checkpoint_cut",
    "get_largest_segment_completion",
    "get_layout_output_estimate",
    "get_missing_attribute_contexts",
    "get_missing_entry_contexts",
    "get_missing_resolutions",
    "get_missing_run_warning",
    "get_model_system_prompt",
    "get_name_attestation_verdict",
    "get_named_from_answer",
    "get_native_three_pass_fingerprint",
    "get_output_estimate_fields",
    "get_output_source_cut_plan",
    "get_preflight_sample_info",
    "get_prompt_token_estimate",
    "get_quotation_style_fields",
    "get_quote_coverage_refusal",
    "get_receipt_checkpoint_fingerprint",
    "get_run_quotation_style",
    "get_saved_cut_plan",
    "get_saved_plan_fields",
    "get_seeded_attribution_roster",
    "get_segment_analysis",
    "get_segment_auto_quote_policy",
    "get_segment_chunk_digests",
    "get_segment_chunk_records",
    "get_segment_request_prompts",
    "get_segment_stop_reason",
    "get_segment_user_prompt",
    "get_settled_marks_regions",
    "get_source_cut_plan",
    "get_source_quote_coverage",
    "get_step1_quote_decisions",
    "get_step1_quote_resolutions",
    "get_three_pass_manifest_snapshot",
    "get_three_pass_planned_calls",
    "get_three_pass_planning_entries",
    "get_three_pass_preflight_capacity",
    "get_three_pass_publication_blocker",
    "get_three_pass_run_params",
    "get_three_pass_unchecked_count",
    "get_unspaced_output_token_estimate",
    "get_unspaced_reply_rows",
    "has_voiced_label",
    "instruct_batch",
    "is_attribution_outage",
    "is_cast_alias_allowed",
    "is_checkpoint_bound_to_spec",
    "is_marks_split_unvouched",
    "is_missing_resolutions",
    "is_permanent_script_failure",
    "is_single_quote_split_unvouched",
    "is_speaker_traits_prompt",
    "is_spec_literal_source_preserving",
    "is_speech_end_doubtful",
    "is_three_pass_context_required",
    "is_trigram_only_near_miss",
    "is_valid_three_pass_segment_cursor",
    "is_verified_split_plan",
    "iter_entry_windows",
    "iter_planned_attribute_requests",
    "iter_unique_entry_batches",
    "keep_exhausted_answer",
    "load_cast",
    "load_default_model_profiles",
    "load_generation_delta_checkpoint",
    "load_three_pass_completion_manifest",
    "majority_vote",
    "normalize_text",
    "planned_calls_from_preflight",
    "quote_regions_decision",
    "read_source_text",
    "rescue_chunk_with_context",
    "resolve_attribute_prompt",
    "resolve_chunk_size",
    "resolve_completion_ceiling",
    "resolve_delivery_direction",
    "resolve_hard_max_tokens",
    "resolve_index_output_ceiling",
    "resolve_model_profile",
    "resolve_three_pass_generation_settings",
    "resolve_three_pass_prompt",
    "retry_delivery_instructions",
    "segment_chunk",
    "segment_chunk_adaptively",
    "segment_chunk_with_context",
    "select_preflight_chunks",
    "should_rescue_with_context",
    "split_failed_chunk",
    "split_into_chunk_records",
    "split_outer_quote_regions",
    "three_pass_fingerprint",
    "validate_attribution",
    "validate_attribution_vote_settings",
    "validate_checkpoint_fingerprint",
    "validate_instruct_context_chars",
    "validate_segment_for_controls",
    "validate_segment_for_params",
    "validate_segment_quality",
    "validate_three_pass_checkpoint",
    "vote_seeds",
)


def announce_step(step, unit, number, total, part=1):
    """part > 1: a window too large for one request is sent in pieces, and a
    Manual LLM user answers each piece, so each says which one it is (#1925)."""
    piece = f" (part {part})" if part > 1 else ""
    print(f"Step {step} ({STEP_NAMES[step]}): {unit} {number} of {total}{piece} - asking the model",
          flush=True)


def finish_step(step, unit, number, total, note):
    print(f"Step {step} ({STEP_NAMES[step]}): {unit} {number}/{total} done - {note}", flush=True)


def plan_line(planned):
    return (f"Plan: Step 1 ~ {planned[1]} chunks, Step 2 ~ {planned[2]} windows, "
            f"Step 3 ~ {planned[3]} windows")


def format_duration(seconds):
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60}s"
    return f"{seconds // 3600}h {(seconds % 3600) // 60}m"


class RunProgress:
    """Where the run is, and the ETA it prints after every finished unit.
    One estimate for the whole job (Rule 15): the pipeline is the only thing
    that knows the plan, the actual counts as each pass starts, and when each
    step's first request went out. A unit is a Step 1 chunk or a Step 2/3
    window, not a provider request: a retried unit is still one unit, so the
    line reports this run's provider requests as a separate number (#3337).

    Each step has its own rate, seconds per unit measured on units finished
    in this run, because a Step 3 window costs a different amount than a
    Step 2 window. A step with no measured unit yet borrows the rate of the
    step being reported: an estimate, and the line says "about". Restored
    work counts toward completion but never toward a rate.

    `planned` = {step: predicted units} from the preflight; each step's actual
    total replaces its estimate when known (set_total). Quote-mark chunks are
    not units. The machine-readable tail is what core._compute_eta reads."""

    UNITS = {1: ("chunk", "chunks"), 2: ("window", "windows"), 3: ("window", "windows")}

    def __init__(self, planned):
        self.planned = dict(planned)
        self.totals = {}
        self.done = {1: 0, 2: 0, 3: 0}
        self.restored_done = {1: 0, 2: 0, 3: 0}
        self.step_started = {}
        self.last_done_at = {}

    def set_total(self, step, total):
        self.totals[step] = total

    def restore_done(self, step, count):
        self.done[step] = count
        self.restored_done[step] = count

    def note_call_started(self, step):
        self.step_started.setdefault(step, time.time())

    def note_done(self, step):
        self.done[step] += 1
        self.last_done_at[step] = time.time()

    def note_dropped(self, step):
        """A unit this run gave up on: neither done nor left to do (#3297)."""
        self.totals[step] = self.totals.get(step, self.planned.get(step, 0)) - 1

    def total_for(self, step):
        return max(self.totals.get(step, self.planned.get(step, 0)), self.done[step])

    def total_calls(self):
        return sum(self.total_for(step) for step in (1, 2, 3))

    def get_step_rate(self, step, now, current):
        """Seconds per unit finished in this run, or None before the first.
        The current step is timed to now; any other to its last finished unit."""
        measured = self.done[step] - self.restored_done[step]
        if not measured or step not in self.step_started:
            return None
        until = now if step == current else self.last_done_at[step]
        return max(0.0, until - self.step_started[step]) / measured

    def eta_line(self, step, now=None, requests=None):
        now = now if now is not None else time.time()
        done = sum(self.done.values())
        total = max(self.total_calls(), done)
        fraction = done / total if total else 1.0
        rates = {s: self.get_step_rate(s, now, step) for s in (1, 2, 3)}
        # Every line follows a unit finished in this run, except the final
        # one, which has nothing left to price.
        fallback = rates[step] if rates[step] is not None else 0.0
        remaining = sum((rates[s] if rates[s] is not None else fallback)
                        * (self.total_for(s) - self.done[s]) for s in (1, 2, 3))
        singular, plural = self.UNITS[step]
        step_total = self.total_for(step)
        counts = f"{self.done[step]} of {step_total} {singular if step_total == 1 else plural} done"
        if requests is not None:
            counts += f", {requests} provider request{'' if requests == 1 else 's'} this run"
        return (f"ETA: about {format_duration(remaining)} left "
                f"(Step {step} of 3, {counts}) "
                f"[eta_seconds={int(round(remaining))} fraction={fraction:.3f}]")


def ask_turn_slip_slice(client, model_name, params, segmented, targets, request, roster, *, source_text, cast,
                        record_attempt):
    """One second-look question through the normal Pass 2 call, so the same checks and retries apply."""
    batch = [segmented[index] for index in targets]

    def get_slice_params(request_params, profile_bound=False):
        return get_indexed_reasoning_request_params(
            request_params, params, lambda _params: [request], allow_retry_growth=True,
            profile_bound=profile_bound)

    request_params = ensure_run_request_params(client, replace(
        params, request_params_resolver=get_slice_params,
        reasoning_reservation={"entry_count": len(batch), "per_entry_tokens": ATTRIBUTE_TOKENS_PER_ENTRY}))
    if not does_request_fit_context(*request, request_params, max(256, 24 * len(batch)), allow_retry_growth=True):
        raise TokenBudgetError("the passage does not fit the model's context")
    from attribution_prompt_variants import make_turn_slip_provider
    return [row["speaker"] for row in attribute_batch(
        client, model_name, batch, request_params, roster, max_retries=2, on_exhaustion="fail",
        attempt_observer=lambda attempt: record_attempt("turn_slip", attempt),
        source_text=source_text, cast=cast,
        entries_provider=make_turn_slip_provider(request, len(batch)),
        preceding_entries=get_preceding_entries(segmented, targets))]


# A server that answers nothing ends the second look at once; other errors get this many passages in a row.
TURN_SLIP_FAILURE_LIMIT = 3


def try_turn_slip_step(step, *args, **kwargs):
    """-> (result, None) or (None, the problem). The second look is an extra, so no problem in it stops the book."""
    try:
        return step(*args, **kwargs), None
    except Exception as exc:                                   # noqa: BLE001
        return None, exc


def get_turn_slip_questions(segmented, speakers, source_text, cast, narrator, by_hand, asks, *,
                            teller_excluded=()):
    """-> (the recheck plan, the roster, one (system, user) request per slice, one answer key per slice)."""
    from attribution_prompt_variants import build_turn_slip_request
    aliases = (cast or {}).get("alias_groups") or ()
    settled = {index for index, entry in enumerate(segmented)
               if index in by_hand or get_deterministic_named_entry(entry, cast) is not None}
    plan = build_recheck_plan(segmented, speakers, source_text, settled, aliases, narrator, asks=asks,
                              teller_excluded=teller_excluded)
    roster = get_seeded_attribution_roster(build_roster(
        [{"speaker": speaker} for speaker in plan["found"]["speakers"]], source_text), cast, narrator)
    requests = [build_turn_slip_request(*build_slice_passage(plan["page"], plan["found"], piece),
                                        roster, aliases, narrator) for piece in plan["slices"]]
    keys = [get_answer_key(piece["targets"], request)
            for piece, request in zip(plan["slices"], requests, strict=True)]
    return plan, roster, requests, keys


def recheck_turn_slips(client, model_name, params, segmented, named, source_text, *, cast, narrator, asks,
                       answers, attempts, record_attempt, save_answers, by_hand=(), progress=None,
                       teller_excluded=()):
    """The focused second look between Pass 2 and Pass 3 (#4627, #4633; lilia_turn_slip has the rules).

    The repair of split paragraphs is free and always runs; `asks` says whether the model may be asked
    about the rest. `named` holds Pass 2's own speakers and `answers` what an earlier run
    already asked. Each new answer goes to save_answers, so that no question is paid for twice. The
    entries in `by_hand` keep the speaker that the user gave them.
    -> {"speakers", "answers", "summary"}. Whatever goes wrong here, the book goes on with the speakers
    that Pass 2 gave; only a failed save stops the run, as everywhere else.
    """
    speakers, answers = [row["speaker"] for row in named], dict(answers)

    def get_result(status, speakers=speakers, **summary):
        return {"speakers": speakers, "answers": answers, "summary": {"status": status, **summary}}

    def get_failed_result(problem):
        print(f"Second look at the speakers FAILED ({type(problem).__name__}: {get_path_free_text(problem)}); "
              "every line keeps its Step 2 speaker", flush=True)
        return get_result("failed")

    language, problem = try_turn_slip_step(detect_book_language, source_text)
    if problem is not None:
        return get_failed_result(problem)
    if language != "en":
        print("Second look at the speakers: skipped. It reads English only, and this book reads as "
              f"{language or 'no known language'}.", flush=True)
        return get_result("not_english")
    questions, problem = try_turn_slip_step(
        get_turn_slip_questions, segmented, speakers, source_text, cast, narrator, by_hand, asks,
        teller_excluded=teller_excluded)
    if questions is None:
        return get_failed_result(problem)
    plan, roster, requests, keys = questions
    repaired = len(plan["repairs"])
    if not asks:
        print(f"Second look at the speakers: {repaired} lines corrected from their own speech tags; asking the "
              "model about other passages is off", flush=True)
        return get_result("repair_only", plan["found"]["speakers"], repaired=repaired, changed=repaired)
    for piece, key in zip(plan["slices"], keys, strict=True):
        if answers.get(key) is not None and len(answers[key]) != len(piece["targets"]):
            del answers[key]            # damaged in the checkpoint: ask this one again and keep the others
    lines = sum(len(piece["targets"]) for piece in plan["slices"])
    waiting = sum(key not in answers for key in keys)
    print(f"Second look at the speakers: {repaired} lines corrected from their own speech tags; "
          f"{len(keys)} passages ({lines} lines) do not fit the page, {waiting} still to ask", flush=True)
    if progress:
        progress.set_total(2, progress.total_for(2) + waiting)
    unanswered, failures = 0, 0
    for number, (piece, request, key) in enumerate(zip(plan["slices"], requests, keys, strict=True), 1):
        if key in answers:
            continue
        attempt_start = len(attempts)
        announce_step(2, "second look", number, len(keys))
        if progress:
            progress.note_call_started(2)
        answer, problem = try_turn_slip_step(
            ask_turn_slip_slice, client, model_name, params, segmented, piece["targets"], request, roster,
            source_text=source_text, cast=cast, record_attempt=record_attempt)
        tried = attempts[attempt_start:]
        last = tried[-1] if tried else {}
        # A reply that breaks the rules, or a passage that is too long, would only repeat itself, so it
        # counts as asked. A server error says nothing about the question.
        if (problem is None or isinstance(problem, TokenBudgetError)
                or last.get("error_category") == "context_budget"
                or (isinstance(problem, PassExhausted) and last and last.get("outcome") != "api_error")):
            answers[key] = answer
            failures = 0
            save_answers(answers)
        else:
            unanswered, failures = unanswered + 1, failures + 1
        if problem is not None:
            print(f"  Second look {number} of {len(keys)} gave no usable answer ({type(problem).__name__}: "
                  f"{get_path_free_text(problem)}); its {len(piece['targets'])} lines keep their speakers", flush=True)
        if progress:
            (progress.note_done if key in answers else progress.note_dropped)(2)
            print(progress.eta_line(2, requests=len(attempts)), flush=True)
        if is_attribution_outage(tried) or failures >= TURN_SLIP_FAILURE_LIMIT:
            break
    missing = sum(key not in answers for key in keys)
    if progress:
        progress.set_total(2, progress.total_for(2) - (missing - unanswered))
    judged, problem = try_turn_slip_step(
        get_rechecked_speakers, plan, [answers.get(key) for key in keys], roster,
        (cast or {}).get("alias_groups") or (), narrator)
    if judged is None:
        return get_failed_result(problem)
    checked, taken = judged
    changed = sum(before != after for before, after in zip(speakers, checked, strict=True))
    print(f"Second look at the speakers: {changed} lines have a new speaker; {taken} of {len(keys)} answers "
          "fit the page better and were used", flush=True)
    if missing:
        print(f"  No answer came for {missing} passages, so they keep their speakers. They are asked again only "
              "if this run stops before the script is finished. Generate and Retry cannot reopen a finished script. "
              "Start over repeats all three steps.", flush=True)
    return get_result("incomplete" if missing else "complete", checked,
                      passages=len(keys), lines=lines, repaired=repaired, answers_used=taken,
                      refused=sum(answers.get(key, ()) is None for key in keys), unanswered=missing, changed=changed)


def require_nonempty_source(source_text):
    if not source_text or not source_text.strip():
        raise ValueError("prepared source contains no text to generate")


def _get_worker_checkpoint_fingerprint(source_text, model_name, chunk_size, params, settings, *,
                                       scope, plan, count_unspaced_scripts, binding):
    native = get_native_three_pass_fingerprint(
        source_text, model_name, chunk_size, params, settings,
        keep_scope=scope, cast_sha256=(settings["cast"] or {}).get("sha256"),
        **{name: settings[name] for name in (
            "on_exhaustion", "context_windows", "context_rescue_retries", "endpoint",
            "collect_all_failures", "attribute_prompt_variant", "attribute_prompt_texts",
            "attribution_votes", "vote_temperature", "first_person_narrator", "speaker_traits")},
        pov_map=settings.get("pov_map"))
    native.update(get_saved_plan_fields(plan, params=params))
    native.update(get_output_estimate_fields(count_unspaced_scripts, source_text))
    native.update(get_quotation_style_fields(params))
    if binding is not None and binding["failover_model"] is not None:
        native["model_binding"] = binding
    return native


def has_failed_segment_chunk(state):
    counts = state.get("segment_chunk_counts")
    return ((isinstance(counts, list) and 0 in counts)
            or "fail" in state.get("resolutions", [])[:state["chunks_done"]])


def _restore_attribution_memory(provider, saved, batches, segmented, named, deterministic, cast):
    """Replay only accepted rows before the first pending target, in call order."""
    previous = []
    indices = saved.get("indices") if isinstance(saved, dict) else None
    if indices == []:
        return {"indices": [], "summary": ""}
    if not isinstance(indices, list) or not all(type(i) is int for i in indices):
        indices = None
    summary = ""
    for batch in batches:
        # Source labels never enter a request. Narration and System rows
        # occupy positions in one, but cannot start a window on their own.
        prefix = []
        for index, row in batch:
            if named[index] is None:
                break
            if index in deterministic or get_deterministic_named_entry(row, cast) is None:
                prefix.append(index)
        # A budget split, partial-batch resume, or unchecked-line retry can
        # save a contiguous or non-contiguous ordered subsequence of a batch.
        prefix_iter = iter(prefix)
        if indices and all(index in prefix_iter for index in indices):
            previous = indices
            summary = saved.get("summary")
            break
        # Older checkpoints have rows but no subdivision boundary or summary.
        if any(i not in deterministic for i in prefix):
            previous = prefix
        if any(named[i] is None for i, _ in batch):
            break
    if previous:
        provider.restore_memory([segmented[i] for i in previous], [named[i] for i in previous], summary)
    return {"indices": previous, "summary": provider.get_summary()}


@record_judge_run()
def run_three_pass(client, model_name, source_text, params, chunk_size,
                   on_exhaustion="fail", output_path=None,
                   context_windows=None, context_rescue_retries=None, endpoint=None,
                   collect_all_failures=False, thinking_mode=None,
                   unicode_report=None, attribution_votes=1,
                   vote_temperature=0.3, first_person_narrator=None,
                   attribute_batch_size=BATCH_SIZE, attribute_context_chars=0,
                   attribute_prompt_variant="default", attribute_prompt_texts=None,
                   planned_calls=None, cast=None, keep_scope="line", speaker_traits=False,
                    attribute_target_chars=0, instruct_target_chars=0, instruct_context_chars=0,
                    defer_final_publication=False, require_matching_checkpoint=False,
                    run_id=None, run_spec_receipt=None, source_normalizations=None,
                    attribution_attempt_sink=None, on_completed_checkpoint=None,
                    relocate_source_cuts=None, on_run_start=None, count_unspaced_scripts=True,
                    turn_slip_recheck=False, runtime_available=None, batch_inputs=None, pov_map=None):
    """Full flow. Returns the assembled [{speaker,text,instruct}] list, or raises
    RuntimeError if pass 1 exhausts a chunk. first_person_narrator optionally
    seeds that exact character into the pass-2 roster, and pov_map names other
    narrators for single sections (sara_pov_context). When output_path is given, saves a
    checkpoint after each pass-1 chunk and each pass-2/3 batch and resumes from
    it; when None, runs purely in memory. context_windows / context_rescue_retries
    override the context-rescue defaults (finding #12). attribute_batch_size
    is the pass-2 window (entries per request); attribute_context_chars is how
    much of the book either side of the window is shown as evidence (0 = the
    window alone, the measured default); attribute_prompt_variant names one
    of attribution_prompt_variants.VARIANTS ("default" = the shipped prompt)
    and attribute_prompt_texts is the active preset's {"system", "user",
    "example"} (None = the variant's builtin texts). A preset with edited
    text is sent through the variant provider for every variant, default
    included, so what Setup shows is what the model gets. turn_slip_recheck
    lets the second look after pass 2 ask the model (recheck_turn_slips); it
    is no part of the run's identity, so a resumed run may change it. A finished
    script keeps its speakers whatever it says."""
    require_nonempty_source(source_text)
    pov_sections = get_pov_sections(pov_map, source_text)
    # Rule 17: observed_calls and reasoning_allowance are run-local counters,
    # not outputs the caller asked us to write into its params. The nested
    # observers below mutate them, so work on a copy: the caller keeps its
    # input/default values and each call (e.g. each --preflight sample) starts
    # its own budget. replace() preserves every field, so unusual flags and
    # intentionally seeded input values still apply to this run; only the
    # in-run learning is local.
    plan = get_source_cut_plan(run_spec_receipt["spec"]) if run_spec_receipt else relocate_source_cuts
    if run_spec_receipt:
        count_unspaced_scripts = get_layout_output_estimate(run_spec_receipt["spec"])
    plan, saved = get_context_cut_plan(plan, chunk_size, params), None
    if plan is None:
        if output_path and get_segment_auto_quote_policy(params):
            try:
                plan, saved, _ = get_output_source_cut_plan(output_path, source_text, NATIVE_AUTO_QUOTE_PLAN)
            except UnreadableCutPlanError as error:
                raise RuntimeError(str(error)) from error
            if saved is not None:
                count_unspaced_scripts = get_layout_output_estimate(saved['fingerprint'])
        else:
            fresh_native = get_fresh_native_cut_plan(chunk_size, params)
            if fresh_native and output_path:
                try:
                    plan, saved, _ = get_output_source_cut_plan(output_path, source_text, fresh_native)
                except (OSError, ValueError):
                    plan = fresh_native
            elif fresh_native:
                plan = fresh_native
    if (run_spec_receipt is not None and get_segment_auto_quote_policy(params, plan) is True
            and "auto_quote_parser" in run_spec_receipt["spec"]
            and run_spec_receipt["spec"]["auto_quote_parser"] != get_parser_identity()):
        # Auto's parse gate would now decide quotes differently from admission.
        raise RuntimeError('The quote-role parser changed after admission; saved progress was preserved.')
    if run_spec_receipt:
        validate_auto_segment_prompt(run_spec_receipt["fingerprint"],
                                     get_auto_segment_prompt_fields(params.segmentation))
        style = get_run_quotation_style(source_text, plan, params, run_spec_receipt["spec"])
    elif saved is not None or params.quotation_style is None:
        style = get_run_quotation_style(source_text, plan, params, saved and saved["fingerprint"])
    else:
        style = params.quotation_style
    params = copy_run_params(get_book_language_params(params, source_text), quotation_style=style, auto_quote_roles=(
        get_auto_quote_policy(plan) if plan is not None else params.auto_quote_roles))
    if getattr(params, "cast_aliases", False):
        params = copy_run_params(params, cast_alias_groups=(cast or {}).get("alias_groups"))
        if not params.cast_alias_groups:
            print("Step 2 alias evidence unavailable: no cast aliases loaded.", flush=True)
    validate_instruct_context_chars(instruct_context_chars, params)
    for target in (attribute_target_chars, instruct_target_chars):
        list(iter_entry_windows([], attribute_batch_size, target))
    if is_three_pass_context_required(chunk_size, attribute_context_chars,
                                      attribute_target_chars, instruct_target_chars, instruct_context_chars):
        if not params.context_length or params.context_length <= 0:
            raise TokenBudgetError("Character batching and larger targets require a known model context length. Set Total context budget (tokens) in Setup for this LLM profile, or use a server exposing its loaded context.")
    # Preserve None in checkpoint identity while validating explicit controls.
    get_context_rescue_windows(context_windows)
    validate_attribution_vote_settings(attribution_votes, vote_temperature)
    unavailable_passes = set()
    entries_provider = None
    if (attribute_prompt_variant and attribute_prompt_variant != "default") or attribute_prompt_texts:
        from attribution_prompt_variants import make_provider
        texts = dict(attribute_prompt_texts or {})
        if params.attribute_system_prompt and not texts.get("system"):
            # the narrator prior was folded into params by main(); keep it
            texts["system"] = params.attribute_system_prompt
        entries_provider = make_provider(attribute_prompt_variant or "default",
                                         alias_groups=(cast or {}).get("alias_groups"),
                                         texts=texts or None)
    narrator = normalize_narrator_name(first_person_narrator)
    chunk_records = get_segment_chunk_records(
        source_text, chunk_size, params,
        relocate_source_cuts=plan, count_unspaced_scripts=count_unspaced_scripts,
        context_windows=context_windows)
    chunks = [record["text"] for record in chunk_records]
    pov_cuts = get_pov_cuts(pov_sections, narrator, len(source_text))
    chunk_pov_cuts = list(iter_pov_chunk_cuts(source_text, chunks, pov_cuts)) if pov_cuts else []
    if run_spec_receipt is not None and (
            len(chunks) != run_spec_receipt['chunk_count']
            or get_segment_chunk_digests(chunk_records) != run_spec_receipt['spec']['chunk_digests']):
        raise RuntimeError('The loaded chunk plan differs from admission; saved progress was preserved.')
    quote_analyses = list(iter_chunk_quote_analyses(
        chunks, auto_quote_roles=get_segment_auto_quote_policy(params), bracket_roles=params.bracket_roles,
        style=params.quotation_style))
    # The quotes Auto's parse gate left to the Step 1 model (#2625), for the manifest.
    quote_abstentions = [{"chunk": index + 1, **abstention}
                         for index, analysis in enumerate(quote_analyses)
                         for abstention in analysis.auto_quote_abstentions]
    fingerprint_settings = {
        "attribute_batch_size": attribute_batch_size, "attribute_context_chars": attribute_context_chars,
        "attribute_target_chars": attribute_target_chars, "instruct_target_chars": instruct_target_chars,
        "instruct_context_chars": instruct_context_chars, "on_exhaustion": on_exhaustion,
        "context_windows": context_windows, "context_rescue_retries": context_rescue_retries,
        "endpoint": endpoint, "collect_all_failures": collect_all_failures,
        "attribute_prompt_variant": attribute_prompt_variant, "attribute_prompt_texts": attribute_prompt_texts,
        "cast": cast, "attribution_votes": attribution_votes, "vote_temperature": vote_temperature,
        "first_person_narrator": narrator, "speaker_traits": speaker_traits, "pov_map": pov_map,
    }
    initial_binding = get_run_model_binding(client, model_name)

    def make_fingerprint(scope, *, binding=initial_binding):
        return _get_worker_checkpoint_fingerprint(
            source_text, model_name, chunk_size, params, fingerprint_settings,
            scope=scope, plan=plan, count_unspaced_scripts=count_unspaced_scripts, binding=binding)

    if run_spec_receipt is not None:
        fingerprint = dict(run_spec_receipt['fingerprint'])
        if run_spec_receipt['spec'].get('legacy_runtime'):
            current_fingerprint = make_fingerprint(keep_scope, binding=None)
            current_fingerprint.update(get_inert_parser_fields(fingerprint, plan, params))
            if current_fingerprint != fingerprint:
                raise RuntimeError('The native recovery settings changed; saved progress was preserved.')
        scope_fingerprints = {scope: dict(fingerprint) for scope in PASS2_KEEP_SCOPES}
        legacy_fingerprint = dict(fingerprint)
    else:
        fingerprint = make_fingerprint(keep_scope)
        scope_fingerprints = {scope: make_fingerprint(scope) for scope in PASS2_KEEP_SCOPES}
        legacy_fingerprint = make_fingerprint(None)
    if run_spec_receipt is not None and initial_binding["failover_model"] is not None:
        fingerprint["model_binding"] = initial_binding
        for other in scope_fingerprints.values():
            other["model_binding"] = initial_binding
        legacy_fingerprint["model_binding"] = initial_binding
    checkpoint_spec_digest = (get_checkpoint_spec_digest(run_spec_receipt)
                              if run_spec_receipt is not None else None)
    state = (_load_three_pass_checkpoint(
        output_path, fingerprint, len(chunks), keep_scope=keep_scope,
        scope_fingerprints=scope_fingerprints, legacy_fingerprint=legacy_fingerprint,
        receipt=run_spec_receipt)
        if output_path else None)
    if require_matching_checkpoint and state is None:
        raise RuntimeError('The saved checkpoint does not match this source and settings; it was preserved.')
    if attribution_attempt_sink is not None and state is not None and (
            state["stage"] != "segment" or state["chunks_done"] != len(chunks)
            or state["named"] or state["annotated"] or state.get("diagnostic_failures")):
        raise RuntimeError("Usage capture requires a complete Pass 1 checkpoint with no later progress.")
    resumed_manifest = None
    if state is not None:
        resumed_manifest = _refuse_checkpoint_replay_over_edited_publication(output_path)
        # A durable admission without accepted work still needs fresh-run
        # preflight and must start at the first chunk.
        if state['stage'] == 'segment' and state['chunks_done'] == 0:
            state = None
        elif run_spec_receipt is None and not plan:
            try:
                _verify_unmarked_checkpoint_layout(
                    source_text, chunk_size, params, chunk_records, state,
                    count_unspaced_scripts=count_unspaced_scripts,
                    context_windows=context_windows)
            except ValueError as error:
                raise RuntimeError(str(error)) from error
        if state is not None:
            has_segment_failure = any(
                failure.get("pass") == "segment" for failure in state.get("diagnostic_failures", []))
            if not has_segment_failure:
                if has_failed_segment_chunk(state):
                    raise RuntimeError(
                        "Invalid three-pass checkpoint: saved chunk counts or resolutions record a failed "
                        "segment chunk without diagnostic_failures; saved progress was preserved.")
            else:
                resume = state.get("diagnostic_segment_resume")
                if (resume is not None and "segment_chunk_counts" not in state
                        and resume["chunks_done"] > 0):
                    resume_chunks = resume["chunks_done"]
                    resume_entries = resume["segmented_entries"]
                    controls = vars(params)
                    quote_resolutions = get_step1_quote_resolutions(chunks, controls, resume_chunks)
                    saved_resolutions = state.get("resolutions")
                    effective_resolutions = (
                        get_missing_resolutions(quote_resolutions)
                        if is_missing_resolutions(state)
                        else saved_resolutions[:resume_chunks]
                        if isinstance(saved_resolutions, list) else saved_resolutions)
                    saved_reading = state.get("step1_reading")
                    effective_reading = (
                        saved_reading[:resume_chunks]
                        if isinstance(saved_reading, list) else saved_reading)
                    if not is_completed_prefix_matching(
                            state["segmented"][:resume_entries], chunks, resume_chunks,
                            auto_quote_roles=get_segment_auto_quote_policy(controls),
                            bracket_roles=controls.get("bracket_roles"),
                            model_system=is_model_system_allowed(controls),
                            segment_controls=controls,
                            quote_resolutions=quote_resolutions,
                            resolutions=effective_resolutions,
                            segment_chunk_counts=None,
                            step1_reading=effective_reading):
                        raise RuntimeError(
                            "Invalid three-pass checkpoint: saved diagnostic_segment_resume "
                            "prefix does not match completed source chunks; saved progress was preserved.")
    if on_run_start is not None:
        # The checkpoint and cut plan this run actually uses (#2729). Failures
        # an earlier attempt left in the checkpoint are retried, below.
        on_run_start('fresh' if state is None else 'recovered' if (
            state.get('diagnostic_failures') or state.get('diagnostic_segment_resume')) else 'resumed', plan)
    if instruct_context_chars and not state and not collect_all_failures:
        # A later pass may switch to a more permissive serving profile. Do not
        # refuse that run using only the primary endpoint's current budget.
        if not isinstance(client, FailoverClient):
            deterministic = []
            for chunk, analysis in zip(chunks, quote_analyses):
                regions, _ = quote_regions_decision(
                    params.segmentation, chunk, analysis,
                    params.quoted_must_be_spoken, params.unquoted_must_be_narrator,
                    auto_quote_roles=params.auto_quote_roles, model_system=is_model_system_allowed(params))
                if regions is None:
                    break
                deterministic.extend(regions)
            else:
                check_deterministic_instruct_budget(
                    deterministic, params, instruct_target_chars, instruct_context_chars)
    checkpoint_writer = (GenerationCheckpointDeltas(three_pass_checkpoint_path(output_path))
                         if output_path else None)
    resumed_binding = (state or {}).get("model_binding")
    segmented = state["segmented"] if state else []
    chunks_done = state["chunks_done"] if state else 0
    segment_chunk_counts = (list(state["segment_chunk_counts"])
                            if state and isinstance(state.get("segment_chunk_counts"), list)
                            else ([] if chunks_done == 0 else None))
    step1_reading = (list(state["step1_reading"])
                     if state and isinstance(state.get("step1_reading"), list)
                     else (state["step1_reading"]
                           if state and isinstance(state.get("step1_reading"), str)
                           else None))
    if state:
        # Say so: a run that silently picks up mid-book reads as "it skipped
        # the start" to someone who cancelled and pressed Generate again (#597).
        print(f"Resuming saved progress for this text and these settings: "
              f"{chunks_done}/{len(chunks)} chunks already split, stage '{state.get('stage')}'. "
              "Use 'Start over' to begin at chunk 1.", flush=True)
    named = state["named"] if state else []
    annotated = state["annotated"] if state else []
    legacy_resume = bool(state and "resolutions" not in state)
    resolutions = (list(state.get("resolutions", [])) if state
                   else [])
    # A failed chunk may have been checkpointed for timing. It is retried on
    # resume, so discard its provisional resolution and replace it with the
    # eventual outcome instead of emitting two manifest rows for one chunk.
    resolutions = resolutions[:chunks_done]
    if len(resolutions) < chunks_done:
        # The next resume checks the labels saved here (#3645).
        resolutions.extend(get_missing_resolutions(
            get_step1_quote_resolutions(chunks, params, chunks_done))[len(resolutions):])
    elapsed_s = dict(state.get("elapsed_s", {})) if state else {}
    diagnostic_failures = list(state.get("diagnostic_failures", [])) if state else []
    if state:
        # A kept, quality-rejected attribution is flagged, not verified. Leave it
        # pending so the scheduler retries it instead of skipping a populated row
        # and trapping the run in an incomplete checkpoint (#2158 follow-up).
        retry_attribution = {index for index, entry in enumerate(named)
                             if isinstance(entry, dict)
                             and entry.get("attribution_unchecked")}
        # Diagnostic fallback writes UNKNOWN without an unchecked flag.
        # Older diagnostics can include context whose speaker was already
        # resolved from the source. Its instruction is still valid.
        retry_attribution.update(failure["entry"] for failure in diagnostic_failures
                                 if failure.get("pass") == "attribute"
                                 and type(failure.get("entry")) is int
                                 and 0 <= failure["entry"] < len(named)
                                 and get_deterministic_named_entry(segmented[failure["entry"]], cast) is None)
        diagnostic_failures = [failure for failure in diagnostic_failures
                               if failure.get("pass") != "attribute"]
        for index in retry_attribution:
            named[index] = None
        retry_instructions = {index for index, entry in enumerate(annotated)
                              if isinstance(entry, dict)
                              and entry.get("instruct_unchecked") is True}
        # An instruction written for a rejected attribution depends on its
        # speaker, so redo those too; accepted rows and instructions stay as-is.
        retry_instructions.update(retry_attribution)
        # Older diagnostic writers recorded the failed index without marking
        # the fallback row. Those rows also remain pending on resume.
        retry_instructions.update(failure["entry"] for failure in diagnostic_failures
                                  if failure.get("pass") == "instruct"
                                  and type(failure.get("entry")) is int
                                  and 0 <= failure["entry"] < len(annotated))
        for index in retry_instructions:
            if index < len(annotated):
                annotated[index] = None
        diagnostic_failures = [failure for failure in diagnostic_failures
                               if not (failure.get("pass") == "instruct"
                                       and type(failure.get("entry")) is int
                                       and failure.get("entry") in retry_instructions)]
    if (state is not None and get_run_fingerprint_identity(state.get("fingerprint"))
            == get_run_fingerprint_identity(legacy_fingerprint)
            and state.get("pass2_keep_scope") != keep_scope):
        # A pre-binding checkpoint has no scope identity. Reuse its pass-2/3
        # output only when evidence bound to that checkpoint proves the same
        # scope; otherwise keep verified segmentation and redo the later passes.
        named, annotated = [], []
        diagnostic_failures = [failure for failure in diagnostic_failures
                               if failure.get("pass") == "segment"]
        print("Saved progress cannot prove this pass-2 keep scope; retaining "
              "verified segmentation and repeating attribution and instructions.",
              flush=True)
    diagnostic_segment_resume = None
    if any(failure.get("pass") == "segment" for failure in diagnostic_failures):
        resume = state.get("diagnostic_segment_resume")
        if resume is None:
            print("Incomplete legacy checkpoint cannot identify an accepted segmentation prefix; "
                  "retrying segmentation from chunk 1.", flush=True)
            chunks_done, segmented = 0, []
        else:
            chunks_done = resume["chunks_done"]
            segmented = segmented[:resume["segmented_entries"]]
            print(f"Retrying diagnostic segmentation from failed chunk {chunks_done + 1}; "
                  f"retaining {chunks_done} accepted source chunks.", flush=True)
        # Repairing missing source changes downstream batch context and indices.
        named, annotated = [], []
        resolutions = resolutions[:chunks_done]
        if segment_chunk_counts is not None:
            segment_chunk_counts = segment_chunk_counts[:chunks_done]
        if isinstance(step1_reading, list):
            step1_reading = step1_reading[:chunks_done]
        diagnostic_failures = []
    if state and run_spec_receipt is None and state['stage'] in ('segment', 'attribute', 'instruct'):
        try:
            source_cut = get_interrupted_checkpoint_cut(chunk_records, state, vars(params))
        except ValueError as error:
            raise RuntimeError(str(error)) from error
    else:
        source_cut = get_checkpoint_segment_cut(
            chunk_records, chunks_done, state.get('stage') if state else None,
            quoted_must_be_spoken=params.quoted_must_be_spoken,
            unquoted_must_be_narrator=params.unquoted_must_be_narrator)
    if source_cut is not None:
        raise RuntimeError(source_cut['message'])
    # Latest attempt seen by call_llm_for_entries, so a failure record can say
    # why the batch failed instead of only which entry it was.
    last_attempts = {}
    attempts = []
    attempt_passes = {}

    reasoning_allowance = ReasoningAllowance(
        initial=get_initial_reasoning_allowance(params, state))
    saved_allowance = _get_saved_reasoning_allowance(params, state)
    if saved_allowance:
        reasoning_allowance.observe(saved_allowance)
    params.reasoning_allowance = reasoning_allowance.current()

    def observe_reasoning(attempt):
        # Size the next call from what this model has actually shown. Stays at
        # zero for a model that never reports reasoning_tokens, so a
        # non-reasoning model keeps exactly today's ceiling.
        reasoning_allowance.observe(
            attempt.get("reasoning_tokens"),
            truncated=attempt.get("finish_reason") == "length")
        params.reasoning_allowance = reasoning_allowance.current()

    def record_attempt(pass_name, attempt):
        # The shared helper completes this record after notifying observers.
        # Keep its reference so final outcomes reach diagnostics and manifests.
        attempts.append(attempt)
        if pass_name == "attribute" and attribution_attempt_sink is not None:
            attribution_attempt_sink.append(attempt)
        attempt_passes[id(attempt)] = pass_name
        last_attempts["latest"] = attempt
        observe_reasoning(attempt)
        if attempt.get("finish_reason") is not None:
            params.observed_calls += 1

    def last_attempt_for(_index):
        return last_attempts.get("latest")
    def save(stage, failed=None):
        if output_path:
            _save_three_pass_checkpoint(output_path, fingerprint, stage,
                                        segmented, chunks_done, named, annotated,
                                        resolutions, elapsed_s, diagnostic_failures,
                                        failed=failed,
                                        model_binding=get_run_model_binding(
                                            client, model_name, resumed_binding),
                                         diagnostic_segment_resume=diagnostic_segment_resume,
                                         checkpoint_writer=checkpoint_writer,
                                         pass2_keep_scope=keep_scope,
                                         pass2_memory=pass2_memory,
                                         checkpoint_spec_digest=checkpoint_spec_digest,
                                         segment_chunk_counts=segment_chunk_counts,
                                         step1_reading=step1_reading,
                                         turn_slip=turn_slip,
                                         reasoning_allowance=(reasoning_allowance.current()
                                                              if reasoning_allowance.has_observations
                                                              else None))
    passes = {}
    rolling = hasattr(entries_provider, "restore_memory")
    pass2_memory = state.get("pass2_memory") if rolling and state and named else None
    # What the second look asked and changed so far (#4627, lilia_turn_slip.build_saved_record).
    turn_slip = state.get("turn_slip") if state else None
    if state and (pasted := get_pasted_entries(resumed_manifest, state["fingerprint"])):
        # Older checkpoints list manual answers only in the manifest. Keep them across an interruption
        # before the first new answer, even if a later manifest no longer lists the recovered units.
        pasted = {i for i in pasted if 0 <= i < len(named) and named[i] is not None}
        if pasted and (recovered := get_record_with_hand_rows(turn_slip, pasted)) != turn_slip:
            turn_slip = recovered
            save(state["stage"], failed=state.get("failed"))
    # Every line of a finished script has its speaker. Only Start over may change it.
    is_finished = bool(state and state["stage"] == "done" and named and all(named))
    narration_resets = None            # set once the dialogue map has run (#1534)

    def emit_manifest(status, failed_pass=None, failed_chunk=None):
        failure_counts = Counter(
            code for attempt in attempts
            for code in (attempt.get("failure_codes") or []))
        completion = None
        if status in ("publishing", "complete"):
            # Bind the completion record to the exact staged script bytes, so a
            # manifest copied from another run or receipt cannot authorize it.
            staged = [entry for entry in annotated if isinstance(entry, dict)]
            staged_bytes = json.dumps(staged, ensure_ascii=False, indent=2,
                                      allow_nan=False).encode('utf-8')
            completion = {'status': status, 'run_id': run_id,
                          'script_sha256': hashlib.sha256(staged_bytes).hexdigest(),
                          'entries': len(staged)}
        _write_manifest(output_path, fingerprint, resolutions, passes, status,
                        delivery_review=get_delivery_review_info(annotated),
                        model_binding=get_run_model_binding(client, model_name, resumed_binding),
                        telemetry={
                            "model_name": model_name,
                            "context_length": params.context_length,
                            **({"batch_inputs": batch_inputs, "runtime_available": runtime_available}
                               if batch_inputs is not None else {}),
                            "first_person_narrator": narrator or None,
                            **({"pov_sections": len(pov_sections)} if pov_sections else {}),
                            "thinking_mode": thinking_mode or "default",
                            "pass2_keep_scope": keep_scope,
                            "instruct_context_chars": instruct_context_chars,
                            "cast": ({"sha256": cast["sha256"], "names": len(cast["names"])}
                                     if cast else None),
                            "unicode": dict(unicode_report or {}),
                            **({"auto_quote_abstentions": quote_abstentions} if quote_abstentions else {}),
                            "failure_reasons": dict(Counter(
                                f.get("reason") or "unknown"
                                for f in diagnostic_failures)),
                            "truncations": sum(
                                f.get("finish_reason") == "length"
                                for f in diagnostic_failures),
                            "narration_speaker_resets": narration_resets,
                        },
                        failed_pass=failed_pass, failed_chunk=failed_chunk,
                        legacy_resume=legacy_resume, progress={
                            "source_words": len(source_text.split()),
                            "source_words_total": len(source_text.split()),
                            "source_words_completed": sum(
                                len(chunks[j].split()) for j, resolution in
                                enumerate(resolutions) if resolution != "fail"),
                            "chunks_total": len(chunks),
                            "chunks_attempted": chunks_done,
                            "chunks_completed": sum(
                                resolution != "fail" for resolution in resolutions),
                            "segmented_entries": len(segmented),
                            "attributed_entries": sum(isinstance(e, dict) for e in named),
                            "instructed_entries": sum(isinstance(e, dict) for e in annotated),
                            "llm_calls": len(attempts),
                            "repeated_responses": sum(
                                a.get("response_repeat_count", 0) > 1 for a in attempts),
                            "completion_tokens": sum(
                                a.get("completion_tokens") or 0 for a in attempts),
                            "failure_codes": dict(sorted(failure_counts.items())),
                            "response_fingerprints": len({
                                a.get("response_fingerprint") for a in attempts
                                if a.get("response_fingerprint")}),
                        }, diagnostic_failures=diagnostic_failures, run_id=run_id,
                        completion=completion,
                        run_spec_sha256=(run_spec_receipt or {}).get('sha256'),
                        source_normalizations=source_normalizations)

    # Pass 1 — resume from chunks_done.
    seg_start = time.time()
    seg_base = elapsed_s.get("segment", 0)
    # resolve_completion_ceiling is consumed ONLY by pass 1, so pass 1 has to be
    # what feeds the allowance. Wiring it to the pass-2/3 observers alone left it
    # at zero for the pass that uses it, and thinking-on segmentation kept
    # reporting "cannot grow beyond 2700" - the visible-output budget with no
    # room for reasoning at all.
    observed_attempts = 0
    progress = RunProgress(planned_calls) if planned_calls else None
    quote_decisions = get_step1_quote_decisions(chunks, params, quote_analyses)
    # The reason each chunk was or was not sent goes to the log (#2729).
    quote_reasons = [reason for _, _, reason in quote_decisions]
    quote_decisions = [(regions, resolution) for regions, resolution, _ in quote_decisions]
    needs_model = [regions is None for regions, _ in quote_decisions]
    # The cut plan holds a chunk ahead of its quote decision. Read in chunk
    # order, as the loop below reads them, so the paragraph evidence is reused.
    evidence = ParagraphCutEvidence(chunk_records)
    source_cuts = {i: get_admitted_segment_cut(
        chunk_records, i, paragraph_evidence=evidence, quoted_must_be_spoken=params.quoted_must_be_spoken,
        unquoted_must_be_narrator=params.unquoted_must_be_narrator) for i in range(chunks_done, len(chunks))}
    if on_run_start is not None:
        # Beside the run_info record this run wrote (#2729). A held chunk is
        # neither sent nor resolved (#2743).
        from review_startup import record_run_event
        held = {i for i, cut in source_cuts.items() if cut}
        record_run_event("step1_summary", {
            "chunks_total": len(chunks),
            "sent_to_model": sum(needs and i not in held for i, needs in enumerate(needs_model)),
            "resolved_from_quote_marks": sum(not needs and i not in held for i, needs in enumerate(needs_model)),
            "held_by_cut_plan": len(held),
            "auto_skipped": quote_reasons.count("auto_quote_roles_skipped_no_auto_quote_spans"),
            "auto_unverified": quote_reasons.count("auto_quote_unverified"),
            "chunks_already_done": chunks_done}, title="Step 1 summary")
    # "chunk x of n" counts only chunks that ask the model, as the ETA does (#1925).
    model_total = sum(needs_model)
    if progress:
        progress.set_total(1, model_total)
        progress.restore_done(1, sum(needs_model[:chunks_done]))
    model_number = sum(needs_model[:chunks_done])
    bracket_totals = {"applied": 0, "unapplied": 0}
    for i in range(chunks_done, len(chunks)):
        chunk_start = time.time()
        sink = []
        failures = []
        blockers = []
        attempts_before = len(attempts)
        source_cut = source_cuts[i]
        by_marks = not needs_model[i]
        model_number += needs_model[i]
        print(f"Step 1 decision for chunk {i + 1} (of {len(chunks)}): " + (
            f"held by the cut plan (reason: {source_cut['code']})" if source_cut else
            f"{'resolved from quote marks' if by_marks else 'sent to the model'} (reason: {quote_reasons[i]})"),
              flush=True)
        if not source_cut and not by_marks:
            announce_step(1, "chunk", model_number, model_total)
            if progress:
                progress.note_call_started(1)
        seg = []
        if source_cut:
            failures.append({source_cut["code"]})
            blockers.append({"failure_codes": [source_cut["code"]], "stop_reason": "source_cut"})
        elif params.pass1_format == "compact" and not by_marks:
            # #744: try compact labels only at the top level. An ordinary
            # prompt can repair a bad answer but not a permanent API refusal.
            with apply_script_split_policy():
                seg = segment_chunk_compact(client, model_name, chunks[i], params,
                                            attempt_sink=attempts, quote_analysis=quote_analyses[i])
            for attempt in attempts[attempts_before:]:
                observe_reasoning(attempt)
            if seg:
                _record_resolution(sink, "compact")
            elif is_permanent_script_failure(attempts[attempts_before:]):
                blockers.append(attempts[-1])
            else:
                print(f"  chunk {i + 1}/{len(chunks)}: compact labels not accepted; "
                      "using full-text Pass 1")
        if not seg and not blockers:
            seg = segment_chunk_adaptively(client, model_name, chunks[i], params,
                                           resolution_sink=sink, failure_sink=failures, blocker_sink=blockers,
                                           attempt_sink=attempts,
                                           quote_analysis=quote_analyses[i],
                                           quote_decision=quote_decisions[i],
                                           # #1249: live, so each split piece of the
                                           # first model chunk gets the thinking room
                                           # the attempt before it showed.
                                           attempt_observer=observe_reasoning)
        if abstained := Counter(item["reason"] for item in quote_analyses[i].auto_quote_abstentions):
            print(f"Step 1: chunk {i + 1}: Auto left {sum(abstained.values())} quote(s) to the Step 1 model "
                  f"(parse gate: {', '.join(f'{reason} {count}' for reason, count in sorted(abstained.items()))})",
                  flush=True)
        if source_cut:
            print(f"Step 1 (split): chunk {i + 1}: {source_cut['message']}", flush=True)
        for attempt in attempts[observed_attempts:]:
            attempt.setdefault("pass", "segment")
        observed_attempts = len(attempts)
        if not seg and should_rescue_with_context(failures[0] if failures else set()):
            # Last resort: retry with escalating surrounding-source context.
            print(f"  chunk {i + 1}/{len(chunks)} failed normal segmentation; "
                  "trying escalating surrounding-source context")
            seg = rescue_chunk_with_context(client, model_name, chunks, i, params,
                                            resolution_sink=sink,
                                            windows=context_windows,
                                            max_retries=context_rescue_retries,
                                            quote_analysis=quote_analyses[i],
                                            attempt_observer=lambda attempt: record_attempt(
                                                "segment_context_rescue", attempt))
            if not seg and len(attempts) > observed_attempts:
                blockers = [attempts[-1]]
            # Rescue observers already updated the reasoning allowance live.
            observed_attempts = len(attempts)
        # A chunk is done only once its rows are accepted, after any rescue (#3297).
        if source_cut:
            pass  # The cut plan's message above already says why.
        elif not seg:
            print(f"Step 1 ({STEP_NAMES[1]}): chunk {f'{model_number}/{model_total}' if not by_marks else i + 1} "
                  f"failed after {time.time() - chunk_start:.1f}s; not counted as done", flush=True)
        elif by_marks:
            print(f"Step 1 ({STEP_NAMES[1]}): chunk {i + 1} resolved from quote marks", flush=True)
        else:
            finish_step(1, "chunk", model_number, model_total, "from the model")
            if progress:
                progress.note_done(1)
                print(progress.eta_line(1, requests=len(attempts)), flush=True)
        resolutions.append(sink[-1] if sink else ("clean" if seg else "fail"))
        if not seg:
            if not blockers:
                blockers = [{"failure_codes": sorted(failures[0]) if failures else [],
                             "stop_reason": "split_exhausted"}]
            codes = sorted(get_blocking_codes(blockers))
            details = {
                "failure_codes": codes,
                "stop_reason": get_segment_stop_reason(blockers[-1]),
                "rejection_evidence": [item for blocker in blockers
                                       for item in blocker.get("rejection_evidence", ())],
                "attempts_omitted": max(0, len(attempts) - attempts_before - 20),
                "attempts": [{**attempt, "pass": attempt_passes.get(
                    id(attempt), attempt.get("pass", "segment"))}
                    for attempt in attempts[max(attempts_before, len(attempts) - 20):]]}
            seams = [b["split_seam"] for b in blockers if "split_seam" in b]
            if seams:
                details["split_seams"] = seams
            if collect_all_failures:
                if diagnostic_segment_resume is None:
                    diagnostic_segment_resume = {
                        "chunks_done": i, "segmented_entries": len(segmented)}
                diagnostic_failures.append({**build_segment_failure_record(i + 1, chunks[i], codes),
                                            "source": chunks[i], **details})
                if segment_chunk_counts is not None:
                    segment_chunk_counts.append(0)
                step1_reading = update_step1_reading(step1_reading, chunks_done, None)
                if progress and not by_marks:
                    progress.note_dropped(1)
                chunks_done = i + 1
                elapsed_s["segment"] = seg_base + time.time() - seg_start
                save("segment_incomplete")
                continue
            elapsed_s["segment"] = seg_base + time.time() - seg_start
            passes["segment"] = {"elapsed_s": round(elapsed_s["segment"], 3),
                                 "status": "failed"}
            save("segment_failed", failed={
                "pass": "segment", "chunk": i + 1, "chunks_total": len(chunks),
                "source": chunks[i],
                **({MODEL_SYSTEM_KEY: True} if is_model_system_allowed(params) else {}),
                **({"html_hints": lines} if (lines := list(quote_analyses[i].html_hints)) else {}),
                **({"auto_quote_roles": True} if get_segment_auto_quote_policy(params)
                   and quote_analyses[i].auto_quote_spans else {}),
                "quoted_must_be_spoken": params.quoted_must_be_spoken,
                "unquoted_must_be_narrator": params.unquoted_must_be_narrator,
                **details})
            emit_manifest("failed", failed_pass="segment", failed_chunk=i + 1)
            cause = ", ".join(codes)
            if key := blockers[-1].get("message_key"):
                cause += f" ({key})"
            status = blockers[-1].get("http_status") if is_permanent_script_failure(blockers) else None
            if isinstance(status, int):
                cause += f" (HTTP {status}"
                try:
                    cause += " " + HTTPStatus(status).phrase
                except ValueError:
                    pass  # Nonstandard provider status.
                cause += ")"
            raise RuntimeError(f"pass 1 (segment) failed on chunk {i + 1}/{len(chunks)}: {cause}")
        # The run-wide counters need only the original attempt metadata.
        for attempt in attempts[attempts_before:]:
            attempt.pop("rejected_reply", None)
            attempt.pop("rejection_evidence", None)
        if params.bracket_roles:
            # The book's bracket choice (#2808), after the chunk's rows are
            # final, the same way for model and quote-mark chunks.
            seg, bracket_counts = get_bracket_role_rows(chunks[i], seg, get_bracket_paragraphs(
                chunks[i], quote_analyses[i], params.bracket_roles,
                system_rows=seg if is_model_system_allowed(params) else (),
                auto_quote_roles=get_segment_auto_quote_policy(params)), origin="marks" if by_marks else "model")
            for key, count in bracket_counts.items():
                bracket_totals[key] += count
            if any(bracket_counts.values()):
                reason = "" if is_model_system_allowed(params) else " (no row holds them whole)"
                print(f"Step 1: chunk {i + 1}: bracketed paragraphs: {bracket_counts['applied']} given "
                      f"the book's choice, {bracket_counts['unapplied']} left as the rows read{reason}", flush=True)
        if is_model_system_allowed(params):
            seg = get_model_system_rows(seg)
        if chunk_pov_cuts:
            # No row may hold two narrators (#4258).
            seg = split_rows_at_pov_cuts(seg, chunks[i], chunk_pov_cuts[i])
        segmented.extend(seg)
        if segment_chunk_counts is not None:
            segment_chunk_counts.append(len(seg))
        chunk_reading = get_step1_reading_version(quote_analyses[i])
        step1_reading = update_step1_reading(step1_reading, chunks_done, chunk_reading)
        chunks_done = i + 1
        elapsed_s["segment"] = seg_base + time.time() - seg_start
        save("segment")
    if params.bracket_roles:
        print(f"Step 1: bracketed paragraphs in this run: {bracket_totals['applied']} given the "
              f"book's choice, {bracket_totals['unapplied']} left as the rows read", flush=True)
    elapsed_s["segment"] = seg_base + time.time() - seg_start
    passes["segment"] = {"elapsed_s": round(elapsed_s["segment"], 3),
                         "status": ("incomplete" if any(
                             f["pass"] == "segment" for f in diagnostic_failures)
                             else "complete")}
    # Pass 2 — deterministic duplicate-free batches, restored to source order.
    # Maintain a running roster (set for O(1) membership + list for order) updated
    # per batch, instead of rescanning the whole `named` prefix every batch.
    row_narrators = (get_row_narrators(segmented, source_text, pov_sections, narrator)
                     if pov_sections else None)
    section_systems = {section_narrator: get_section_attribution_prompt(
        params, attribute_prompt_variant, attribute_prompt_texts, narrator, section_narrator)
        for section_narrator in set(row_narrators or ()) if section_narrator != (narrator or None)}
    if row_narrators is not None:
        print(f"Section narrators: {len(pov_sections)} sections, "
              f"{sum(name in section_systems for name in row_narrators)} rows outside the book's own narrator",
              flush=True)

    def iter_attribute_batches():
        """Never put two narrators in one request (#4258)."""
        return iter_pov_batches(
            iter_unique_entry_batches(segmented, attribute_batch_size, attribute_target_chars), row_narrators)

    restore_memory = rolling and bool(named)
    named.extend([None] * (len(segmented) - len(named)))
    deterministic = {}
    for index, entry in enumerate(segmented):
        resolved = get_deterministic_named_entry(entry, cast)
        # Narration needs no LLM to resolve, but it is where the dialogue tags
        # live ("Lilia spoke up quietly"), and pass 2 used to drop it from the
        # batch entirely - the model saw a wall of bare quotes. Measured on the
        # seriesa16 gold set, keeping it in the batch moved attribution from
        # 29.9% to 37.0%. It is sent for company, not for an answer: whatever
        # the model says about these lines is discarded below.
        #
        # Resolved for every index, not just unnamed ones. A resumed run has
        # `named` already populated for the entries it finished, and the old
        # `if named[index] is not None: continue` would skip them - leaving
        # `deterministic` empty on resume, so the narration silently stopped
        # being sent as context for exactly the runs that were restarted.
        if resolved is not None and (resolved.get("speaker") == "NARRATOR"
                                     or is_bracket_system_row(resolved)):
            deterministic[index] = resolved
        if named[index] is None:
            named[index] = resolved

    if restore_memory:
        pass2_memory = _restore_attribution_memory(
            entries_provider, pass2_memory, iter_attribute_batches(),
            segmented, named, deterministic, cast)

    eligible = set(build_roster(
        (entry for entry in named if isinstance(entry, dict)), source_text))
    roster_positions = {}
    for index, entry in enumerate(named):
        if not isinstance(entry, dict) or entry.get("attribution_unchecked"):
            continue
        speaker = remove_silent_word_characters(
            (entry.get("speaker") or "").strip()).upper()
        if speaker in eligible:
            roster_positions.setdefault(speaker, index)

    def get_attribution_roster(section_narrator=narrator):
        current = sorted(roster_positions, key=roster_positions.get)
        return get_seeded_attribution_roster(current, cast, section_narrator)

    roster = get_attribution_roster()
    attr_start = time.time()
    attr_base = elapsed_s.get("attribute", 0)
    # The batch in flight, so a fail-fast can record exactly what failed for
    # the recovery panel (issue #522 s23 / s4.4).
    in_flight = {"current": None, "attempt_start": 0}
    attribute_bounds = (get_entry_window_bounds(segmented, attribute_batch_size, attribute_target_chars)
                        if attribute_target_chars else None)
    # "window x of n" counts only windows that ask the model - the same windows
    # the ETA counts - so a narration-only window is neither numbered nor
    # totalled (#1925). Done windows still count, so a resumed run keeps its place.
    def needs_attribution_model(indexed_batch):
        return any(get_deterministic_named_entry(entry, cast) is None for _, entry in indexed_batch)

    window_total, window_number, model_done = 0, 0, 0
    for indexed_batch in iter_attribute_batches():
        if not needs_attribution_model(indexed_batch):
            continue
        window_total += 1
        if progress:
            pending = get_attribute_pending_entries(
                indexed_batch, named, deterministic, diagnostic_failures)
            model_done += not any(index not in deterministic for index, _ in pending)
    if progress:
        progress.set_total(2, window_total)
        progress.restore_done(2, model_done)
    try:
        for indexed_batch in iter_attribute_batches():
            window_number += needs_attribution_model(indexed_batch)
            pending = get_attribute_pending_entries(
                indexed_batch, named, deterministic, diagnostic_failures)
            # Narration alone is not work - without a line to attribute there is
            # nothing to give it context for.
            if not any(index not in deterministic for index, _ in pending):
                continue
            section_narrator = row_narrators[indexed_batch[0][0]] if row_narrators else narrator
            section_system = section_systems.get(section_narrator)
            # The same prompt inputs as the run's own, with this section's narrator.
            section_texts = ({**(attribute_prompt_texts or {}), "system": section_system}
                             if section_system is not None and entries_provider is not None
                             else attribute_prompt_texts)
            if row_narrators:
                roster = get_attribution_roster(section_narrator)
                if entries_provider is not None:
                    entries_provider.apply_section_system(section_system)
            # Each accepted subdivision rebuilds roster. Size the next request with its new speakers.
            def get_attribute_singletons(request_params, window=tuple(pending), section_texts=section_texts):
                traits = get_established_traits(named) if speaker_traits else None
                for index, entry in window:
                    contexts = get_missing_attribute_contexts(
                        segmented, [index], attribute_batch_size, attribute_bounds)
                    surround = build_window_surround(segmented, [index], attribute_context_chars)
                    if hasattr(entries_provider, "build_request"):
                        yield entries_provider.build_request(
                            [entry], request_params, roster, contexts, surround, traits)  # noqa: B023
                    else:
                        yield get_attribute_sizing_request(
                            [entry], request_params, roster, contexts, surround,  # noqa: B023
                            attribute_prompt_variant, section_texts, cast, traits)

            def get_attribute_params(request_params, profile_bound=False):
                return get_indexed_reasoning_request_params(
                    request_params, params, get_attribute_singletons, allow_retry_growth=True,
                    profile_bound=profile_bound)

            work = [pending]
            part = 0
            while work:
                current = work.pop(0)
                batch = [entry for _, entry in current]
                # Duplicate coloring, resume and subdivision can omit adjacent
                # entries. Include only missing neighbors inside this source
                # window; outer evidence remains controlled by the context knob.
                contexts = get_missing_attribute_contexts(
                    segmented, [index for index, _ in current], attribute_batch_size, attribute_bounds)
                surround = build_window_surround(
                    segmented, [index for index, _ in current], attribute_context_chars)
                request_params = ensure_run_request_params(client, replace(
                    params, request_params_resolver=get_attribute_params,
                    **({} if section_system is None else {"attribute_system_prompt": section_system}),
                    reasoning_reservation={"entry_count": len(current),
                                           "per_entry_tokens": ATTRIBUTE_TOKENS_PER_ENTRY}))
                # Admission considers bounded retry growth, not just the starting allowance.
                system_prompt, user_prompt = get_attribute_sizing_request(
                    batch, request_params, roster, contexts, surround,
                    attribute_prompt_variant, section_texts, cast,
                    get_established_traits(named) if speaker_traits else None)
                if hasattr(entries_provider, "build_request"):
                    system_prompt, user_prompt = entries_provider.build_request(
                        batch, request_params, roster, contexts, surround,
                        get_established_traits(named) if speaker_traits else None)
                if not does_request_fit_context(system_prompt, user_prompt, request_params,
                                                max(256, (128 if speaker_traits else 24) * len(batch)),
                                                allow_retry_growth=True):
                    if len(current) == 1:
                        raise TokenBudgetError("One attribution entry plus context/output does not fit; reduce extra context or use a capable endpoint.")
                    midpoint = len(current) // 2
                    print(f"  Attribution request exceeds budget; subdividing {len(current)} entries")
                    work[0:0] = [current[:midpoint], current[midpoint:]]
                    continue
                part += 1
                announce_step(2, "window", window_number, window_total, part)
                if progress:
                    progress.note_call_started(2)
                try:
                    attempt_start = len(attempts)
                    in_flight["current"], in_flight["attempt_start"] = current, attempt_start
                    exhausted = []
                    new_named, vote_confidences = attribute_batch_voted(
                        client, model_name, batch, request_params, roster=roster,
                        votes=attribution_votes,
                        vote_temperature=vote_temperature,
                        on_exhaustion=on_exhaustion, keep_scope=keep_scope,
                        speaker_traits=speaker_traits,
                        roster_traits=(get_established_traits(named) if speaker_traits else None),
                        attempt_observer=lambda attempt: record_attempt(
                            "attribute", attempt),
                        exhaustion_sink=exhausted,
                        source_text=source_text, surround=surround,
                        neighbor_contexts=contexts,
                        preceding_entries=get_preceding_entries(
                            segmented, [index for index, _ in current]),
                        entries_provider=entries_provider, cast=cast)
                except PassExhausted as exc:
                    failure = exc
                else:
                    failure = None
                if failure or exhausted:
                    batch_attempts = attempts[attempt_start:]
                    api_only = batch_attempts and all(a.get("outcome") == "api_error" for a in batch_attempts)
                    # A raised vote stops the remaining votes; only a history
                    # from every configured vote can prove an outage.
                    unavailable = (is_attribution_outage(batch_attempts)
                                   and getattr(failure, "votes_observed",
                                               attribution_votes) >= attribution_votes)
                    if (failure and len(current) > 1 and not unavailable
                            and not is_permanent_script_failure(batch_attempts)):
                        midpoint = len(current) // 2
                        print(f"  Attribution batch exhausted; subdividing "
                              f"{len(current)} -> {midpoint} + {len(current) - midpoint}")
                        work[0:0] = [current[:midpoint], current[midpoint:]]
                        continue
                    if collect_all_failures:
                        # Preserve the incomplete pass when every attempt failed at the API.
                        # Returned fallback rows need new diagnostics only for
                        # disconnected leaves. Raised failures have no rows.
                        if not failure and api_only:
                            unavailable_passes.add("attribute")
                        if failure:
                            last = batch_attempts[-1] if batch_attempts else None
                            exhausted = [(i, last) for i in range(len(current))]
                        for position, attempt in exhausted:
                            index, entry = current[position]
                            if index in deterministic or (not failure and attempt is None):
                                continue
                            if (not failure and on_exhaustion == "keep"
                                    and not new_named[position].get("attribution_unchecked")):
                                continue
                            diagnostic_failures.append(build_failure_record(
                                "attribute", index, entry["text"], attempt))
                        if failure:
                            save("attribute_incomplete")
                            continue
                    elif unavailable:
                        raise PassExhausted("attribute LLM unavailable; refusing fallback output") from failure
                    elif failure:
                        raise failure
                    elif api_only:
                        raise PassExhausted(f"attribution failed for a {len(current)}-entry batch")
                for position, ((index, _), entry) in enumerate(
                        _pair_answers(current, new_named, "The speaker step")):
                    if attribution_votes > 1 and position < len(vote_confidences):
                        # Only present when voting, so a default run's output
                        # shape is unchanged.
                        entry = {**entry,
                                 "attribution_confidence": round(
                                     vote_confidences[position], 3)}
                    # Narration was sent as context only; its speaker is known
                    # without asking, so the model's answer never overwrites it.
                    named[index] = deterministic.get(index, entry)
                # Coloring/subdivision accepts entries out of source order.
                # Use the same earliest-source-position order as resume, for
                # every exhaustion policy, without rescanning the named prefix.
                admitted = set(attested_new_speakers(
                    (named[index] for index, _ in current), set(), source_text))
                for index, _ in current:
                    speaker = remove_silent_word_characters(
                        (named[index].get("speaker") or "").strip()).upper()
                    if speaker in admitted and not named[index].get("attribution_unchecked"):
                        roster_positions[speaker] = min(index, roster_positions.get(speaker, index))
                roster = get_attribution_roster(section_narrator)
                elapsed_s["attribute"] = attr_base + time.time() - attr_start
                if rolling and not exhausted and entries_provider.advances_memory(batch):
                    if any(index in deterministic and row["type"] == "SPOKEN" for index, row in current):
                        entries_provider.restore_memory(
                            batch, [named[index] for index, _ in current], entries_provider.get_summary())
                    pass2_memory = {"indices": [index for index, _ in current],
                                    "summary": entries_provider.get_summary()}
                elif rolling and pass2_memory is None:
                    pass2_memory = {"indices": []}
                # Each accepted subdivision is durable; a later single-entry
                # failure resumes after this work instead of replaying the batch.
                save("attribute")
            finish_step(2, "window", window_number, window_total, "speakers assigned")
            if progress:
                progress.note_done(2)
                print(progress.eta_line(2, requests=len(attempts)), flush=True)
    except PassExhausted as exc:
        elapsed_s["attribute"] = attr_base + time.time() - attr_start
        passes["attribute"] = {"elapsed_s": round(elapsed_s["attribute"], 3),
                               "status": "failed"}
        batch = in_flight["current"] or []
        save("attribute_failed", failed={
            "pass": "attribute",
            "indices": [index for index, _ in batch],
            "entries": [{"type": entry.get("type"), "text": entry.get("text")}
                        for _, entry in batch],
            "roster": list(roster),
            "cast_sha256": (cast or {}).get("sha256"),
            "reason": str(exc),
            "attempts": attempts[in_flight["attempt_start"]:][-20:]})
        emit_manifest("failed", failed_pass="attribute")
        if on_exhaustion != "fail" and "LLM unavailable" in str(exc):
            raise RuntimeError(str(exc)) from exc
        raise
    elapsed_s["attribute"] = attr_base + time.time() - attr_start
    unchecked_entries = sum(
        1 for entry in named if entry and entry.get("attribution_unchecked"))
    passes["attribute"] = {"elapsed_s": round(elapsed_s["attribute"], 3),
                           "status": ("incomplete" if any(
                               f["pass"] == "attribute" for f in diagnostic_failures)
                               else "complete"),
                           "unchecked_entries": unchecked_entries}
    if is_finished:
        print("Second look at the speakers: skipped, because this script is already finished. Use Start over in "
              "Generate to begin again.", flush=True)
        passes["attribute"]["turn_slip"] = {"status": "already_finished"}
    elif passes["attribute"]["status"] != "complete" or unchecked_entries:
        print("Second look at the speakers: waits until Step 2 has a checked speaker for every line", flush=True)
        passes["attribute"]["turn_slip"] = {"status": "waiting"}
    else:
        saved_look = get_saved_record(turn_slip)

        def save_turn_slip(answers, changed=saved_look["changed"]):
            nonlocal turn_slip
            record = build_saved_record(answers, changed, saved_look["by_hand"])
            elapsed_s["attribute"] = attr_base + time.time() - attr_start
            if record != (turn_slip or build_saved_record({}, {})):
                turn_slip = record
                save("attribute")

        # It starts from Pass 2's own speakers each time, so the saved answers belong to the same questions.
        # Until it is over, the checkpoint keeps the rows and the delivery notes that belong together.
        step_2_rows = get_restored_rows(named, saved_look["changed"])
        other_pov = frozenset(index for index, name in enumerate(row_narrators or ()) if name in section_systems)
        result = recheck_turn_slips(
            client, model_name, params, segmented, step_2_rows, source_text, cast=cast, narrator=narrator,
            asks=turn_slip_recheck, answers=saved_look["answers"], attempts=attempts, record_attempt=record_attempt,
            save_answers=save_turn_slip, progress=progress,
            # It knows one first-person teller, the book's. Lines of another narrator keep their Step 2 speaker
            # and never vote for the book's own teller (#4258).
            by_hand=saved_look["by_hand"].union(other_pov), teller_excluded=other_pov)
        checked_rows, changed_rows = get_rows_with_speakers(step_2_rows, result["speakers"])
        annotated = get_matching_annotations(annotated, named, checked_rows)
        named = checked_rows
        save_turn_slip(result["answers"], changed_rows)
        passes["attribute"].update(elapsed_s=round(elapsed_s["attribute"], 3), turn_slip=result["summary"])
    # Pass 3 uses the same duplicate-free scheduling so ambiguous heads cannot
    # slip through there either (finding #5).
    annotated.extend([None] * (len(named) - len(annotated)))
    for index, entry in enumerate(named):
        if (annotated[index] is None and isinstance(entry, dict)
                and is_nonverbal_text(entry.get("text"))):
            annotated[index] = {**entry, "instruct": default_instruct(entry)}
    inst_start = time.time()
    inst_base = elapsed_s.get("instruct", 0)
    # As in pass 2, only windows that ask the model are numbered (#1925).
    def get_instruct_model_indices(indexed_batch):
        return [index for index, entry in indexed_batch if not is_nonverbal_text(entry.get("text"))]

    window_total, window_number, model_done = 0, 0, 0
    instruction_progress_reported = False
    for indexed_batch in iter_unique_entry_batches(named, target_chars=instruct_target_chars):
        model_indices = get_instruct_model_indices(indexed_batch)
        if not model_indices:
            continue
        window_total += 1
        if progress:
            model_done += all(annotated[index] is not None for index in model_indices)
    if progress:
        progress.set_total(3, window_total)
        progress.restore_done(3, model_done)
    for indexed_batch in iter_unique_entry_batches(named, target_chars=instruct_target_chars):
        window_number += bool(get_instruct_model_indices(indexed_batch))
        pending = [(index, entry) for index, entry in indexed_batch
                   if annotated[index] is None]
        if not pending:
            continue
        def get_instruct_singletons(request_params, window=tuple(pending)):
            for index, entry in window:
                yield build_instruct_request(
                    [entry], request_params, get_missing_entry_contexts(named, [index]),
                    build_instruct_surround(named, [index], instruct_context_chars))

        def get_instruct_params(request_params, profile_bound=False):
            return get_indexed_reasoning_request_params(
                request_params, params, get_instruct_singletons, allow_retry_growth=False,
                profile_bound=profile_bound)

        work = [pending]
        part = 0
        while work:
            current = work.pop(0)
            batch = [entry for _, entry in current]
            contexts = get_missing_entry_contexts(
                named, [index for index, _ in current])
            request_params = ensure_run_request_params(client, replace(
                params, request_params_resolver=get_instruct_params,
                reasoning_reservation={"entry_count": len(current),
                                       "per_entry_tokens": INSTRUCT_TOKENS_PER_ENTRY}))
            validate_instruct_context_chars(instruct_context_chars, request_params)
            indices = [index for index, _ in current]
            surround = build_instruct_surround(named, indices, instruct_context_chars)
            if (len(current) > 1
                    and not does_instruct_batch_fit_context(batch, request_params, contexts, surround)):
                midpoint = len(current) // 2
                print(f"  Instruction batch exceeds context budget; subdividing "
                      f"{len(current)} -> {midpoint} + {len(current) - midpoint}")
                work[0:0] = [current[:midpoint], current[midpoint:]]
                continue
            if (instruct_target_chars or instruct_context_chars) and not does_instruct_batch_fit_context(batch, request_params, contexts, surround):
                raise TokenBudgetError("One instruction entry plus context/output does not fit; use a capable endpoint.")
            exhausted = []
            attempt_start = len(attempts)
            part += 1
            announce_step(3, "window", window_number, window_total, part)
            if progress:
                progress.note_call_started(3)
            new_annotated = instruct_batch(
                client, model_name, batch, request_params, neighbor_contexts=contexts,
                exhaustion_sink=exhausted,
                attempt_observer=lambda attempt: record_attempt(
                    "instruct", attempt),
                **({"source_entries": named, "source_indices": indices,
                    "instruct_context_chars": instruct_context_chars} if instruct_context_chars else {}))
            batch_attempts = attempts[attempt_start:]
            if (exhausted and batch_attempts
                    and all(attempt.get("outcome") == "api_error"
                            for attempt in batch_attempts)):
                unavailable_passes.add("instruct")
                if not collect_all_failures:
                    elapsed_s["instruct"] = inst_base + time.time() - inst_start
                    passes["instruct"] = {
                        "elapsed_s": round(elapsed_s["instruct"], 3),
                        "status": "failed"}
                    save("instruct_failed", failed={
                        "pass": "instruct",
                        "indices": [index for index, _ in current],
                        "entries": [{"speaker": entry.get("speaker"), "text": entry.get("text")}
                                    for _, entry in current],
                        "reason": "instruct LLM unavailable; refusing fallback output",
                        "delivery_direction": getattr(params, "delivery_direction", "off"),
                        "attempts": batch_attempts[-20:]})
                    emit_manifest("failed", failed_pass="instruct")
                    raise RuntimeError(
                        "instruct LLM unavailable; refusing fallback output")
            if exhausted and collect_all_failures and len(current) > 1:
                midpoint = len(current) // 2
                print(f"  Instruction batch exhausted; subdividing "
                      f"{len(current)} -> {midpoint} + {len(current) - midpoint}")
                work[0:0] = [current[:midpoint], current[midpoint:]]
                continue
            if exhausted and collect_all_failures:
                index, entry = current[0]
                diagnostic_failures.append(build_failure_record(
                    "instruct", index, entry["text"], last_attempt_for(index)))
            for (index, _), entry in _pair_answers(current, new_annotated, "The delivery step"):
                annotated[index] = entry
            elapsed_s["instruct"] = inst_base + time.time() - inst_start
            save("instruct")
        finish_step(3, "window", window_number, window_total, "delivery notes written")
        if progress:
            progress.note_done(3)
            print(progress.eta_line(3, requests=len(attempts)), flush=True)
            instruction_progress_reported = True
    if progress and not instruction_progress_reported:
        print(progress.eta_line(3, requests=len(attempts)), flush=True)
    elapsed_s["instruct"] = inst_base + time.time() - inst_start
    passes["instruct"] = {"elapsed_s": round(elapsed_s["instruct"], 3),
                          "status": ("incomplete" if any(
                              f["pass"] == "instruct" for f in diagnostic_failures)
                              else "complete")}
    if getattr(params, "delivery_direction", "off") != "off":
        # #1258: performed gaps become pause_after on the line before them. The
        # counts make a mode that only ever says "normal" visible in the manifest.
        annotated = apply_gap_pauses(annotated)
        passes["instruct"]["gaps"] = get_gap_counts(annotated)
    if unavailable_passes:
        failed_pass = next(pass_name for pass_name in ("attribute", "instruct")
                           if pass_name in unavailable_passes)
        if collect_all_failures:
            # Diagnostic mode deliberately returns partial output so callers
            # can inspect every recorded failure. Keep it visibly incomplete;
            # production mode below still refuses fallback-only publication.
            passes[failed_pass]["status"] = "incomplete"
        else:
            passes[failed_pass]["status"] = "failed"
            save(f"{failed_pass}_unavailable")
            emit_manifest("failed", failed_pass=failed_pass)
            raise RuntimeError(
                f"{failed_pass} LLM unavailable; refusing to publish fallback-only output")
    # Passes 2 and 3 can replace a row (including during manual recovery).
    # The accepted Pass 1 row owns the decision, even for a narrated tag.
    for index, row in enumerate(segmented):
        if row.get("html_choice") and annotated[index] is not None:
            annotated[index] = {**annotated[index], "html_choice": row["html_choice"]}
            if row.get("bracket_role"):
                annotated[index]["bracket_role"] = row["bracket_role"]
    if row_narrators is not None:
        annotated = get_rows_with_pov(annotated, row_narrators)
    map_error = None
    try:
        dialogue = apply_dialogue_map(annotated, source_text)
        annotated = dialogue["entries"]
        narration_resets = len(dialogue["narration_changes"])
        if dialogue["convention"]:
            print(f"Dialogue map: {dialogue['convention']}, "
                  f"{dialogue['spoken']} spoken lines, "
                  f"{dialogue['located']}/{len(annotated)} entries located in the source")
            if dialogue["speaker_changes"]:
                print(f"Source speaker labels applied to "
                      f"{len(dialogue['speaker_changes'])} entries")
            if dialogue["narration_changes"]:
                print(f"Source narration: {len(dialogue['narration_changes'])} entries "
                      "had a character speaker and were set to NARRATOR")
        else:
            print("Dialogue map: convention could not be determined; entries "
                  "carry no `spoken` key rather than a guessed one")
    except Exception as exc:                                   # noqa: BLE001
        map_error = exc
    # The map re-runs unconditionally on every attempt, so its previous verdict
    # must be replaced by this attempt's once the map has returned: a success
    # retires the recorded failure (#2295) and a repeated failure replaces it
    # instead of stacking a duplicate. Only the save() below persists this, so
    # a run that dies mid-map keeps the old failure on disk.
    diagnostic_failures = [failure for failure in diagnostic_failures
                           if failure.get("pass") != "dialogue_map"]
    if map_error is not None:
        print(f"Dialogue map FAILED ({map_error}); entries carry no `spoken` key")
        diagnostic_failures.append({
            "pass": "dialogue_map", "reason": type(map_error).__name__,
            "error": str(map_error)[:500]})
    if getattr(params, "literal_source_preserving", False) and not diagnostic_failures:
        from literal_policy import bind_literal_policy
        annotated = bind_literal_policy(
            source_text, annotated,
            input_sha256=getattr(params, "literal_input_sha256", None),
            strip_front_matter=getattr(params, "literal_strip_front_matter", None))
    save("done")
    if on_completed_checkpoint is not None and checkpoint_writer is not None:
        on_completed_checkpoint(checkpoint_writer.current)
    # #2158: a kept, quality-rejected attribution is flagged, not verified.
    # Keep it out of the published script while preserving the checkpoint,
    # manifest and diagnostic evidence for review/resume.
    emit_manifest("incomplete" if diagnostic_failures or unavailable_passes or unchecked_entries
                  else "publishing" if defer_final_publication else "complete")
    return [entry for entry in annotated if isinstance(entry, dict)]


def build_segment_failure_record(chunk_number, chunk_text, failure_codes):
    """Build a pass-1 failure record.

    Pass 1 fails per source chunk rather than per entry, so it cannot reuse
    build_failure_record's entry shape. It carries the same "reason" key so the
    manifest's failure_reasons rollup counts pass-1 failures instead of
    bucketing them all as unknown.
    """
    codes = sorted(failure_codes or [])
    return {"pass": "segment", "chunk": chunk_number,
            "source_sha256": hashlib.sha256(chunk_text.encode()).hexdigest(),
            "source_characters": len(chunk_text),
            "source_preview": chunk_text[:500],
            "failure_codes": codes,
            "reason": codes[0] if codes else "segment_exhausted"}


def build_failure_record(pass_name, index, text, last_attempt=None):
    """Build a diagnostic failure record carrying why the batch failed.

    The earlier record shape (pass/entry/text_sha256/text_preview) said which
    entry failed but never why, so causes had to be recovered by grepping run
    logs. last_attempt is the final observed attempt dict from
    generate_script's attempt_observer, or None when no attempt was recorded.
    """
    attempt = last_attempt or {}
    codes = attempt.get("failure_codes") or []
    return {
        "pass": pass_name,
        "entry": index,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "text_preview": text[:500],
        "reason": codes[0] if codes else (attempt.get("outcome") or "unknown"),
        "finish_reason": attempt.get("finish_reason"),
        "prompt_tokens": attempt.get("prompt_tokens"),
        "completion_tokens": attempt.get("completion_tokens"),
        "reasoning_tokens": attempt.get("reasoning_tokens"),
        **{key: attempt[key] for key in ('request_id', 'response_id', 'reasoning_tokens_source')
           if key in attempt},
        "effective_max_tokens": attempt.get("effective_max_tokens"),
        "attempt": attempt.get("attempt"),
    }




def prepare_source_text(book):
    """Apply the shared conservative source repair and audit before LLM calls.

    Mirrors production's gate in generate_script.main (audit_unicode_text then
    hard failure) so the diagnostic CLI cannot spend hours on a source that
    production would reject outright. Raises ValueError rather than exiting so
    the behaviour is testable; main() turns it into a non-zero exit.
    """
    damaged = book.count("�")
    if damaged and damaged / max(len(book), 1) > MAX_REPLACEMENT_DENSITY:
        raise ValueError(
            f"source replacement-character density "
            f"{damaged / len(book):.1%} exceeds the "
            f"{MAX_REPLACEMENT_DENSITY:.0%} ceiling; refusing to process it")
    # Inspect destroyed characters with the same engine as single-pass before
    # any fallback can consume the evidence and invent a different punctuation.
    preflight = preflight_source(book)
    for line in preflight["messages"]:
        print(line)
    book = preflight["text"]
    report = audit_unicode_text(book)
    if report["unsafe_controls"]:
        raise ValueError("source contains unsafe control characters: "
                         f"{report['unsafe_controls']}")
    # Same policy as the single-pass path, from one definition. These two
    # used to disagree: a repaired book generated single-pass and was refused
    # here, for the same input.
    if not replacement_load_is_acceptable(
            report["replacement_character_count"], len(book)):
        raise ValueError(
            f"source is {report['replacement_character_count'] / max(1, len(book)):.2%} "
            "replacement characters, above the shared limit.\n"
            + replacement_repair_hint())
    unresolved = report["replacement_character_count"]
    residual = preflight["applied"].get("last_resort_dash", 0)
    return book, {"repaired": max(0, damaged - unresolved - residual),
                  "residual": residual, "unresolved": unresolved,
                  "scripts": report["scripts"], "is_nfc": report["is_nfc"]}


def get_output_paths(data_dir, requested_output=None):
    """Resolve output and stale-chunk paths for CLI and application runs."""
    chunks = os.path.join(data_dir, "chunks.json")
    if requested_output is not None:
        return (requested_output, chunks if is_active_script_output(
            data_dir, requested_output) else None)
    return (os.path.join(data_dir, "annotated_script.json"), chunks)


def get_generation_source_decoding(raw, strip_front_matter, recovery_proof=None):
    """Replay a previous decoder only when the same capture proves both hashes.

    Rebuild the candidate through the worker's normal preparation and damage
    checks. The caller still verifies the full receipt and checkpoint identity.
    """
    from source_encoding import get_decoded_source_text, get_legacy_source_text
    current = get_decoded_source_text(raw)
    if recovery_proof is None:
        return current
    expected_raw, expected_prepared = recovery_proof
    if hashlib.sha256(raw).hexdigest() != expected_raw:
        return current
    # Before #4674, Windows-1252 letters could also pass through the mojibake
    # repair. It changed pairs that Romanian has, such as the start of "Îşi".
    for previous in (get_legacy_source_text(raw), get_decoded_source_text(raw, central_european=False)):
        if previous[0] == current[0]:
            continue
        normalized = get_normalized_source_newlines(previous[0])
        if strip_front_matter is None:
            candidate = normalized
        else:
            try:
                candidate, _, _ = get_prepared_generation_text(normalized, strip_front_matter)
            except ValueError:
                continue
        if hashlib.sha256(candidate.encode('utf-8')).hexdigest() == expected_prepared:
            return previous
    return current


def get_prepared_source_from_bytes(raw, digest, path, strip_front_matter=True,
                                   report=lambda message: None,
                                   expected_source_sha256=None,
                                   recovery_proof=None):
    """Prepare already-snapshotted raw source bytes through the shared pipeline."""
    from script_selection_binding import _digest
    if expected_source_sha256 is not None and digest != _digest(expected_source_sha256):
        raise ValueError('Selected source changed before it was read for generation')
    book, source_encoding = get_generation_source_decoding(raw, strip_front_matter, recovery_proof)
    book = get_normalized_source_newlines(book)
    if source_encoding not in ("utf-8", "utf-8-sig"):
        report(f"Read {get_safe_file_name(path)} as {source_encoding} (not valid UTF-8)")
    return get_prepared_generation_text(book, strip_front_matter, report)


def get_prepared_source_with_preprocessing(path, strip_front_matter=True,
                                          report=lambda message: None,
                                          expected_source_sha256=None,
                                          owning_root=None, recovery_proof=None):
    """-> (text, unicode_report, preprocessing): the source as generation sees it.

    The explicit three-value form for callers that need the recorded
    preprocessing evidence (three-pass generation itself). Every other caller
    uses :func:`get_prepared_source`, so a two-value read never has to know
    about a shape-changing flag.

    One sequence for every caller that sends the book to a model - generation
    and the whole-book cast list (cast_list.py) - so a cast is never built from
    text pass 2 does not receive (front matter, repaired encoding). `report`
    receives the same notices main() has always printed. Raises ValueError for
    a source the shared gate refuses.
    """
    # One raw capture/decoding authority for BOTH branches: the confined
    # snapshot refuses aliased/hardlinked sources exactly as the bound
    # generation path does, so cast-list and speaker-review callers
    # (which pass no expected digest) can never build a cast from
    # outside bytes generation would refuse. The expected digest is
    # compared only when supplied.
    from script_selection_binding import _read_source_snapshot
    digest, raw = _read_source_snapshot(path, include_bytes=True,
                                        owning_root=owning_root)
    return get_prepared_source_from_bytes(
        raw, digest, path, strip_front_matter, report=report,
        expected_source_sha256=expected_source_sha256, recovery_proof=recovery_proof)


def get_prepared_generation_text(book, strip_front_matter, report=lambda message: None):
    """Prepare normalized decoded text from either a worker or a batch capture."""
    book, preprocessing = get_preprocessed_source(
        book, strip_front_matter=strip_front_matter)
    if preprocessing["source_normalizations"]:
        report(f"Normalized {len(preprocessing['source_normalizations'])} known source "
               "corruption(s) in memory; the upload was not modified.")
    publisher = preprocessing["publisher_matter"]
    if publisher["front_paragraphs"] or publisher["back_paragraphs"]:
        report(f"Stripped publisher matter: {publisher['front_paragraphs']} "
               f"paragraph(s) from the front, {publisher['back_paragraphs']} "
               "from the back (copyright page / colophon, not narration)")
    book, unicode_report = prepare_source_text(book)
    require_nonempty_source(book)
    if unicode_report["repaired"] or unicode_report["residual"]:
        report(f"Repaired {unicode_report['repaired']} destroyed character(s); "
               f"neutralized {unicode_report['residual']} unrecoverable one(s). "
               "The source file was not modified.")
    if unicode_report["unresolved"]:
        report(f"Retained {unicode_report['unresolved']} unresolved replacement character(s); "
               "the shared source gate admits this remaining load.")
    return book, unicode_report, preprocessing


def get_prepared_source(path, strip_front_matter=True, report=lambda message: None,
                        expected_source_sha256=None, owning_root=None, recovery_proof=None):
    """-> (text, unicode_report): the source exactly as generation sees it."""
    book, unicode_report, _preprocessing = get_prepared_source_with_preprocessing(
        path, strip_front_matter, report=report,
        expected_source_sha256=expected_source_sha256, owning_root=owning_root,
        recovery_proof=recovery_proof)
    return book, unicode_report


def is_batch_provider_offline(client):
    """Check one provider with a bounded read-only request."""
    from openai import APIConnectionError, APIStatusError
    with apply_script_split_policy():
        _, problem = try_turn_slip_step(
            lambda: client.with_options(timeout=3, max_retries=0).models.with_raw_response.list())
        # The SDK can wrap a body-read error after HTTP headers have arrived.
        if isinstance(problem, APIConnectionError) and is_transport_failure(problem):
            return True
    if problem is not None and not isinstance(problem, APIStatusError):
        print(f"Could not check the model list ({type(problem).__name__}). Continuing with replacement.")
    return False


def is_finished_batch_current(output_path, book, model_name, chunk_size, params, options, client, batch_inputs):
    """Can this batch keep the completed book without replacing it or removing its sound design?"""
    from project_scope_files import MAX_SCRIPT_BYTES, capture_scope_file

    manifest = _refuse_checkpoint_replay_over_edited_publication(output_path)
    if not manifest or manifest.get("status") != "complete":
        return False
    # Only a missing field identifies a legacy run. A partial or damaged record cannot prove a match.
    telemetry = manifest.get("telemetry")
    if not isinstance(telemetry, dict):
        telemetry = {}
    saved_inputs = telemetry.get("batch_inputs")
    if "batch_inputs" in telemetry and (
            not isinstance(saved_inputs, dict) or type(saved_inputs.get("strip_front_matter")) is not bool
            or saved_inputs != batch_inputs):
        return False
    # Some working APIs never expose a native runtime. The same negative probe as on their
    # successful run is no evidence of an outage. Keep normal replacement and crash recovery.
    if telemetry.get("runtime_available") is False:
        return False
    # The server may have capped a declared context. Use the saved limit only to reproduce
    # the fingerprint, never to size a request or override a different profile.
    context = telemetry.get("context_length")
    if type(context) is int and context > 0:
        if params.context_length is None or (isinstance(saved_inputs, dict) and saved_inputs.get("config_sha256")):
            params = copy_run_params(params, context_length=min(context, params.context_length or context))
    if params.cast_aliases:
        params = copy_run_params(params, cast_alias_groups=(options["cast"] or {}).get("alias_groups"))
    plan = get_context_cut_plan(options["relocate_source_cuts"], chunk_size, params)
    fingerprint = _get_worker_checkpoint_fingerprint(
        book, model_name, chunk_size, params, options, scope=options["keep_scope"], plan=plan,
        count_unspaced_scripts=options["count_unspaced_scripts"], binding=get_run_model_binding(client, model_name))
    if get_run_fingerprint_identity(manifest.get("fingerprint")) != get_run_fingerprint_identity(fingerprint):
        return False
    records = get_segment_chunk_records(
        book, chunk_size, params, relocate_source_cuts=plan,
        count_unspaced_scripts=options["count_unspaced_scripts"], context_windows=options["context_windows"])
    checkpoint = _load_three_pass_checkpoint(output_path, fingerprint, len(records), receipt=None)
    if (not checkpoint or checkpoint["stage"] != "done" or checkpoint.get("failed") or checkpoint.get("diagnostic_failures")
            or has_failed_segment_chunk(checkpoint)
            or len(checkpoint["annotated"]) != len(checkpoint["segmented"])
            or any(not row or row.get("instruct_unchecked") for row in checkpoint["annotated"])
            or any(row.get("attribution_unchecked") for row in checkpoint["named"])):
        return False
    if not plan:
        _verify_unmarked_checkpoint_layout(
            book, chunk_size, params, records, checkpoint,
            count_unspaced_scripts=options["count_unspaced_scripts"], context_windows=options["context_windows"])
    script = Path(output_path)
    current, _ = capture_scope_file(script.parent, script.name, limit=MAX_SCRIPT_BYTES)
    staged = json.dumps(checkpoint["annotated"], ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    if not current["exists"] or get_three_pass_publication_blocker(
            manifest, staged_script_sha256=current["sha256"], staged_script_bytes=staged, require_receipt_free=True):
        return False
    # The runtime check in main covers only the primary, even on a run with saved
    # runtime history. An HTTP answer from either provider keeps replacement available.
    if isinstance(client, FailoverClient):
        return all(is_batch_provider_offline(provider) for provider in client.get_profile_clients())
    return telemetry.get("runtime_available") is True or is_batch_provider_offline(client)


def publish_batch_replacement(data_dir, output_path, script_bytes, manifest_bytes, *,
                              params, strip_front_matter, source_normalizations, before_replace):
    """Publish a saved book and its paired backups under the library journal.

    The batch dispatcher holds the output file lock throughout generation.
    Restore all siblings with the same timestamp. An absent marker means
    remove that live companion when restoring the old script. Identity-bound
    sound-design companions are backed up and removed so the replacement does
    not inherit stale cues or fail book-identity validation on load.
    """
    from book_state_transaction import apply_book_state_locked, ensure_saved_book_state
    from project_scope_files import MAX_SCOPE_METADATA_BYTES, MAX_SCRIPT_BYTES, capture_scope_file
    from readalong_export import get_saved_script_normalization_metadata
    from sound_design_registry import MAX_REGISTRY_BYTES, get_saved_sound_design_path
    from sound_design_renditions import MAX_RENDITION_BYTES, get_saved_sound_renditions_path
    from utils import get_timestamped_backup_path

    script = Path(output_path)
    root = script.parent
    meta = script.with_suffix(".meta.json")
    sound_design = Path(get_saved_sound_design_path(output_path))
    sound_renditions = Path(get_saved_sound_renditions_path(output_path))
    metadata = {"strip_front_matter": strip_front_matter}
    if params.bracket_roles:
        metadata[BRACKET_ROLES_KEY] = params.bracket_roles
    if is_model_system_allowed(params):
        metadata[MODEL_SYSTEM_KEY] = True
    metadata.update(get_saved_script_normalization_metadata(source_normalizations, script_bytes))

    companions = (
        (meta, MAX_SCOPE_METADATA_BYTES, False),
        (sound_design, MAX_REGISTRY_BYTES, True),
        (sound_renditions, MAX_RENDITION_BYTES, True),
    )

    with ensure_saved_book_state(data_dir, root), file_lock(meta), \
            file_lock(sound_design), file_lock(sound_renditions):
        script_info, old_script = capture_scope_file(
            root, script.name, limit=MAX_SCRIPT_BYTES, include_bytes=True)
        if old_script is None:
            raise ValueError("Saved script disappeared before batch replacement")
        captured = [
            (path, limit, remove_live, *capture_scope_file(root, path.name, limit=limit, include_bytes=True))
            for path, limit, remove_live in companions
        ]
        backup = get_timestamped_backup_path(script.name)
        suffix = backup[len(script.name):]
        replacements = {
            backup: old_script,
            script.name: script_bytes,
            meta.name: json.dumps(metadata, allow_nan=False).encode("utf-8"),
            Path(three_pass_manifest_path(output_path)).name: manifest_bytes,
        }
        removals = []
        backup_names = [backup]
        for path, _limit, remove_live, _info, old_bytes in captured:
            companion_backup = path.name + suffix
            absent = companion_backup + ".absent"
            backup_names.extend((companion_backup, absent))
            replacements[companion_backup if old_bytes is not None else absent] = (
                old_bytes if old_bytes is not None else b"")
            if remove_live:
                removals.append(path.name)

        checked = False

        def require_current_backup():
            nonlocal checked
            before_replace()
            # On the first call staging has pinned all targets. Close the gap
            # between reading the backup bytes and the journal's own checks.
            if not checked:
                if any(os.path.lexists(root / name) for name in backup_names):
                    raise ValueError("Batch backup already exists")
                if (capture_scope_file(root, script.name, limit=MAX_SCRIPT_BYTES)[0] != script_info
                        or any(capture_scope_file(root, path.name, limit=limit)[0] != info
                               for path, limit, _remove_live, info, _old_bytes in captured)):
                    raise ValueError("Saved book changed before batch replacement")
                checked = True

        apply_book_state_locked(root, replacements, removals, before_replace=require_current_backup)
    return backup


def save_batch_output(output_path, entries, *, params, before_replace):
    """Save a new batch book with the bracket choice it ran with (#3403).

    The book exists once its script is renamed into place. The choice goes in
    just before that, so no error, cancel or crash of this child can leave a
    saved script with a missing choice or an earlier book's. The dispatcher
    holds the output lock. Metadata that cannot be read or written never stops
    the script from being saved; it is left as found and reported (#2987).
    """
    meta = str(Path(output_path).with_suffix(".meta.json"))

    def save_choice_first():
        before_replace()
        try:
            with file_lock(meta):
                updated = get_updated_bracket_metadata(
                    meta, params.bracket_roles, is_model_system_allowed(params))
                if updated is not None:
                    atomic_json_write(updated, meta, allow_nonatomic_fallback=False)
        except (OSError, ValueError, RecursionError) as error:
            print(f"The bracket choice of {get_safe_file_name(output_path)} was not recorded: "
                  f"{get_path_free_text(error)}")
        # Waiting for the lock takes time, so the caller's check still comes last.
        before_replace()

    atomic_json_write(entries, output_path, allow_nonatomic_fallback=False,
                      newline="\n", before_replace=save_choice_first)


def _get_older_cast_warning(cast_path, source_path, *, owning_root=None, expected_source_sha256=None):
    """Advisory startup notice when ``cast_path`` came from an older builder or older source reading (#4790).

    Never modifies the cast file and never blocks generation if reading fails."""
    from cast_list import is_cast_from_older_builder
    from json_depth import SCRIPT_MAX_JSON_DEPTH
    from json_metadata import safe_load_json
    from script_selection_binding import _read_source_snapshot
    from sylphiette_cast_context import is_cast_from_older_reading

    try:
        document = safe_load_json(cast_path, max_depth=SCRIPT_MAX_JSON_DEPTH, default=None, raise_on_recursion=True)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(document, dict):
        return None
    provenance = document.get("provenance")
    older_builder = is_cast_from_older_builder(provenance)
    older_reading = False
    if isinstance(provenance, dict) and isinstance(provenance.get("prepared_source_sha256"), str):
        try:
            digest, raw = _read_source_snapshot(source_path, owning_root=owning_root, include_bytes=True)
            if isinstance(raw, bytes) and (expected_source_sha256 is None or digest == expected_source_sha256):
                older_reading = is_cast_from_older_reading(document, raw)
        except (OSError, ValueError, RecursionError):
            older_reading = False
    if not older_builder and not older_reading:
        return None
    reasons = []
    if older_builder:
        reasons.append("built by an older app version")
    if older_reading:
        reasons.append("built from an older source decoding")
    return (f"Warning: cast list {get_safe_file_name(cast_path)} was {' and '.join(reasons)}; "
            "rebuilding it on the Script tab may fix merged rows or mis-decoded names.")


@record_run_refusal
def main(client_factory=None, *, attribution_attempt_sink=None, on_completed_checkpoint=None):
    parser = argparse.ArgumentParser(description="Three-pass annotated script generation.")
    parser.add_argument("input_file")
    parser.add_argument("--output", default=None)
    parser.add_argument("--relocate-source-cuts", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--batch-source-snapshot", nargs=2, metavar=("PATH", "SHA256"), help=argparse.SUPPRESS)
    parser.add_argument("--batch-config-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--batch-backup-output", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--active-book-token", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--active-source-sha256", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--active-run-id", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--require-matching-checkpoint", action="store_true", help=argparse.SUPPRESS)
    # Retry continues a failed run; its run_info says recovered (#2729).
    parser.add_argument("--run-intent", choices=("generate", "retry"), default="generate", help=argparse.SUPPRESS)
    parser.add_argument("--run-spec-receipt", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--run-spec-digest", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--model", default=None, help="Generation model for this run; config.json is unchanged.")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--attribute-batch-size", type=int, default=None,
                        help="Override generation.three_pass_attribute_batch_size "
                             "(entries per pass-2 request)")
    parser.add_argument("--attribute-target-chars", type=int, default=None,
                        help="Pass-2 source character target; 0 retains line batching")
    parser.add_argument("--instruct-target-chars", type=int, default=None,
                        help="Pass-3 source character target; 0 retains line batching")
    parser.add_argument("--instruct-context-chars", type=int, default=None,
                        help="Extra text around each Step 3 request (0-1000000 characters per side)")
    parser.add_argument("--attribute-context-chars", type=int, default=None,
                        help="Override generation.three_pass_attribute_context_chars "
                             "(characters of the book shown either side of each pass-2 window)")
    parser.add_argument("--prompt-variant", default=None,
                        help="Override generation.three_pass_attribute_prompt_variant "
                             "(one of attribution_prompt_variants.VARIANTS)")
    parser.add_argument("--pass1-format", choices=PASS1_FORMATS, default=None,
                        help="Override generation.three_pass_pass1_format: ordinary "
                             "(full text, the default) or compact (numbered units in, "
                             "labels out; falls back to ordinary per chunk, #744)")
    parser.add_argument("--delivery-direction", choices=DELIVERY_DIRECTIONS, default=None,
                        help="Override generation.three_pass_delivery_direction (#1258): off "
                             "(the default instruct notes), gaps (adds performed gaps), "
                             "directed (action + delivery + gap) or action_only")
    parser.add_argument("--prompt-language", choices=PROMPT_LANGUAGE_MODES, default=None,
                        help="Override prompts.prompt_language (#3406): opt-in dialogue-convention "
                             "pack ('off' default, 'auto', or a supported language code)")
    parser.add_argument("--segmentation", choices=SEGMENTATION_MODES, default=None,
                        help="Override generation.three_pass_segmentation: auto "
                             "(shown to users as 'Quote marks first, model for the rest'; "
                             "quote marks where unambiguous, else the model), quotes "
                             "(never the model), lexical (quoted terms as narration), "
                             "llm (always the model)")
    parser.add_argument("--strip-front-matter", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--cast-aliases", action=argparse.BooleanOptionalAction, default=None,
                        help="Explicit Pass 2 cast aliases; saved incremental-cast setting by default")
    parser.add_argument("--turn-slip-recheck", action=argparse.BooleanOptionalAction, default=None,
                        help="After Pass 2, ask again about short English passages whose speakers do "
                             "not fit the page (#4627); generation.three_pass_turn_slip_recheck, on by default")
    parser.add_argument("--cast-file", default=None,
                        help="JSON cast list [{name, aliases}] put on the pass-2 roster "
                             "ahead of attested names (experiments/build_cast_list.py).")
    parser.add_argument("--pass2-keep-scope", choices=PASS2_KEEP_SCOPES, default=None,
                        help="With --pass2-on-exhaustion keep: 'line' subdivides an exhausted "
                             "batch down to the failing line before keeping it; 'batch' keeps a "
                             "batch whose only failures are keepable checks whole, flagging just "
                             "those lines (#668). Default: the Setup switch "
                             "(generation.three_pass_keep_whole_batch), else 'line'.")
    parser.add_argument("--pass2-on-exhaustion", choices=["fail", "fallback", "keep"],
                        default="fail",
                        help="testing default 'fail' surfaces pass-2 failures; "
                             "'fallback' degrades gracefully; 'keep' (the app's) "
                             "keeps a single line's last answer when only a "
                             "keepable check refused it, flagged unchecked.")
    parser.add_argument("--preflight", action="store_true",
                        help="Run first/middle/dialogue-heavy samples only.")
    parser.add_argument("--attribution-votes", type=int, default=1,
                        help="Attribute each batch this many times with fixed "
                             "seeds and take the majority (default 1 = greedy). "
                             "Greedy commits to one path and cannot recover; "
                             "measured on seriesa16 it chose a speaker no "
                             "sample agreed with in 61%% of disagreements.")
    parser.add_argument("--vote-temperature", type=float, default=0.3,
                        help="Sampling temperature for voted attribution "
                             "(default 0.3). At 0.7 the samples abstain to "
                             "UNKNOWN instead of committing.")
    parser.add_argument("--reasoning-effort", default=None,
                        help="Pass through to the model (e.g. 'none' to "
                             "disable thinking on a reasoning model).")
    parser.add_argument(
        "--first-person-narrator", default=None,
        help="Exact character name of this book's first-person narrator.")
    parser.add_argument(
        "--pov-map", type=loads_bounded, default=None,
        help='Sections that another character tells (#4258), as a JSON list: [{"chapter_index" or '
             '"char_offset": N, "pov_speaker": "NAME" or null, "source": "explicit" or "detected"}]. '
             "The book's narrator applies everywhere else.")
    parser.add_argument("--collect-all-failures", action="store_true",
                        help="Diagnostic mode: record exhausted work, continue, "
                             "write only a .partial.json result, and exit nonzero.")
    parser.add_argument("--literal-source-preserving", action="store_true",
                        help="Preserve ordered source words; keep speech expansion in speech preparation.")
    parser.add_argument("--model-system", action="store_true",
                        help="Let the Step 1 model label any line SYSTEM.")
    parser.add_argument("--bracket-roles", type=json.loads, default=None,
                        help='The book\'s choice for whole-bracket paragraphs (#2808), as JSON: '
                             '{"square"|"angle"|"double_angle"|"lenticular": '
                             '"narration"|"speech"|"system"}. Default: narration for all.')
    args = parser.parse_args()
    from review_startup import bind_run_context, get_safe_model_name
    if not args.preflight:
        bind_run_context("batch_script" if args.batch_source_snapshot else "script")
    admitted_receipt = None
    if args.run_spec_receipt:
        import run_spec_receipt as receipt_module
        try:
            admitted_receipt = receipt_module.load_receipt_file(args.run_spec_receipt)
        except ValueError as exc:
            parser.error(str(exc))
        if admitted_receipt is None or admitted_receipt.get('sha256') != args.run_spec_digest:
            parser.error('Run-spec receipt does not match the admitted digest')
    if args.preflight and args.collect_all_failures:
        parser.error("--collect-all-failures cannot be combined with --preflight")

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app_dir = os.path.dirname(__file__)
    data_dir = get_runtime_data_dir(root)
    output_path, chunks_path = get_output_paths(data_dir, args.output)
    if chunks_path is not None and args.active_book_token is None and not args.preflight:
        from book_state_transaction import get_book_operation_token
        cli_token = get_book_operation_token(data_dir)
    if (len({args.active_book_token is None, args.active_source_sha256 is None, args.active_run_id is None}) != 1
            or (args.active_book_token is not None and (args.output is not None or args.preflight))
            or (args.require_matching_checkpoint and args.active_book_token is None
                and not args.batch_source_snapshot)):
        parser.error('Active generation identity requires both digests and the active output')
    if args.batch_config_sha256 is not None and not args.batch_source_snapshot:
        parser.error("A batch configuration digest requires a batch source snapshot")
    if args.batch_backup_output and not args.batch_source_snapshot:
        parser.error("A batch output backup requires a batch source snapshot")
    if args.batch_source_snapshot and (not args.output or args.active_book_token or args.preflight):
        parser.error('A batch source snapshot requires a saved generation output')
    if args.output and not args.batch_source_snapshot and admitted_receipt is None:
        # Direct CLI outputs allow a directory alias. Use the same parent for
        # checkpoint lookup and writes, while keeping the output leaf spelling.
        parent, filename = os.path.split(output_path)
        output_path = os.path.join(os.path.realpath(parent or os.curdir), filename)
    if args.active_book_token is not None:
        from script_selection_binding import _digest
        try:
            _digest(args.active_book_token)
            _digest(args.active_source_sha256)
            if not re.fullmatch(r'[0-9a-f]{32}', args.active_run_id):
                raise ValueError('Invalid generation attempt')
        except ValueError:
            parser.error('Invalid active generation identity')
    try:
        validate_generation_output_path(args.input_file, output_path)
    except ValueError as exc:
        parser.error(str(exc))

    # HTTP generation (active-book identity present) runs with the known
    # owning book root; an explicit CLI source keeps its parent authority.
    owning_root = data_dir if args.active_book_token is not None else None
    # Capture the raw source digest for every run: it is the identity checked
    # again at the publication boundary (not just the literal-mode branch).
    from script_selection_binding import _read_source_snapshot
    if args.batch_source_snapshot:
        # The output claim sized this private capture. The upload path stays
        # authoritative for the final publication guard, including retries.
        source_to_prepare, input_source_sha256 = args.batch_source_snapshot
    else:
        source_to_prepare = args.input_file
        input_source_sha256, _ = _read_source_snapshot(args.input_file, owning_root=owning_root)
    try:
        expected_source_sha256 = (args.active_source_sha256
                                  if args.active_book_token is not None
                                  else input_source_sha256)
        recovery_proof = None
        if args.require_matching_checkpoint:
            checkpoint = None
            if admitted_receipt is None:
                checkpoint, _ = get_generation_checkpoint_snapshot(three_pass_checkpoint_path(output_path))
            recovery_proof = get_saved_source_proof(
                {'source_sha256': args.active_source_sha256}, admitted_receipt, checkpoint)
        book, unicode_report, preprocessing = get_prepared_source_with_preprocessing(
            source_to_prepare, args.strip_front_matter, report=print,
            owning_root=owning_root, recovery_proof=recovery_proof,
            **({'expected_source_sha256': expected_source_sha256}
               if expected_source_sha256 is not None else {}))
    except ValueError as exc:
        print(f"Error: {get_path_free_text(exc)}")
        sys.exit(1)
    try:
        narrator = get_valid_narrator_name(args.first_person_narrator)
    except ValueError as exc:
        parser.error(str(exc))
    if narrator and not is_narrator_attested(narrator, book):
        parser.error(
            "first-person narrator must appear by name at least three times "
            "in the prepared source")
    try:
        pov_map = get_valid_pov_map(args.pov_map)
        get_pov_sections(pov_map, book)
    except ValueError as exc:
        parser.error(str(exc))
    if admitted_receipt is not None and pov_map != admitted_receipt['spec']['options'].get('pov_map'):
        raise RunRefusal('pov_map_changed',
                         'The section narrators changed after this run was admitted; saved progress was preserved.')

    try:
        config = load_app_config(get_app_config_path(data_dir, root, app_dir))
        batch_inputs = None
        if args.batch_source_snapshot:
            config_sha256 = get_batch_config_digest(config)
            if args.batch_config_sha256 is not None and config_sha256 != args.batch_config_sha256:
                raise ValueError("Batch generation settings changed after sizing. Run preflight again.")
            batch_inputs = {"source_sha256": input_source_sha256, "config_sha256": config_sha256,
                            "strip_front_matter": args.strip_front_matter}
        config = get_generation_config(config, args.model)
    except (OSError, ValueError) as exc:
        parser.error(get_path_free_text(exc))
    llm = get_active_llm_config(config)
    bind_run_context(config=config, llm=llm)
    gen = config.get("generation") or {}
    if args.batch_config_sha256 and args.reasoning_effort is None:
        args.reasoning_effort = llm.get("reasoning_effort") or None
    model_name = llm.get("model_name")
    if admitted_receipt is not None:
        admitted_spec = admitted_receipt['spec']
        from three_pass_run_spec import get_provider_request_digest, safe_endpoint
        admitted_llm = admitted_spec.get('llm_profile') or {}
        if (admitted_llm.get('base_url')
                and safe_endpoint(llm.get('base_url')) != admitted_llm['base_url']):
            raise RunRefusal(
                'admitted_endpoint_changed',
                'The active LLM endpoint changed after this run was admitted; '
                'start a new generation so credentials and limits match the endpoint.')
        if admitted_spec.get('model_name') and model_name != admitted_spec['model_name']:
            raise RunRefusal('admitted_model_changed', 'The active LLM model changed after this run was admitted')
        failover_profile = get_failover_llm_config(config) or {}
        configured_secondary = failover_profile.get('model_name')
        if configured_secondary != admitted_spec.get('secondary_model'):
            raise RunRefusal('failover_model_changed',
                             'The configured failover model changed after this run was admitted')
        if (admitted_spec.get('secondary_endpoint') is not None
                and safe_endpoint(failover_profile.get('base_url'))
                != admitted_spec['secondary_endpoint']):
            raise RunRefusal('failover_endpoint_changed',
                             'The configured failover endpoint changed after this run was admitted')
        if (get_provider_request_digest(llm, failover_profile)
                != admitted_spec.get('provider_request_sha256')):
            raise RunRefusal('provider_request_changed',
                             'Provider request settings changed after admission; saved progress was preserved.')
    cast = None
    if args.cast_file:
        try:
            cast = load_cast(args.cast_file)
        except (OSError, ValueError) as exc:
            parser.error(f"--cast-file: {get_safe_load_error(exc)}")
        if admitted_receipt is not None and cast is not None:
            admitted_cast = admitted_receipt['spec'].get('cast_sha256')
            if admitted_cast is not None and cast['sha256'] != admitted_cast:
                parser.error('The admitted cast changed after this run was accepted')
        print(f"Cast list: {len(cast['names'])} characters from {get_safe_file_name(args.cast_file)} "
              f"(sha256 {cast['sha256'][:12]})")
        if not args.preflight:
            older_cast_warning = _get_older_cast_warning(
                args.cast_file, source_to_prepare,
                owning_root=owning_root, expected_source_sha256=input_source_sha256)
            if older_cast_warning:
                print(older_cast_warning)
    try:
        generation_settings = (dict(admitted_spec['settings']) if admitted_receipt is not None
                               else resolve_three_pass_generation_settings(
                                   config, args.chunk_size, segmentation_override=args.segmentation,
                                   pass1_format_override=args.pass1_format,
                                   delivery_direction_override=args.delivery_direction,
                                   bracket_roles=args.bracket_roles, model_system=args.model_system,
                                   prompt_language_override=args.prompt_language))
    except ValueError as exc:
        print(f"Error: {get_path_free_text(exc)}")
        sys.exit(1)
    model_profile = generation_settings["model_profile"]
    chunk_size = generation_settings["chunk_size"]
    attribute_batch_size = (args.attribute_batch_size if args.attribute_batch_size is not None
                            else generation_settings["attribute_batch_size"])
    attribute_context_chars = (args.attribute_context_chars if args.attribute_context_chars is not None
                               else generation_settings["attribute_context_chars"])
    attribute_target_chars = (generation_settings["attribute_target_chars"] if args.attribute_target_chars is None else args.attribute_target_chars)
    instruct_target_chars = (generation_settings["instruct_target_chars"] if args.instruct_target_chars is None else args.instruct_target_chars)
    instruct_context_chars = (generation_settings["instruct_context_chars"] if args.instruct_context_chars is None else args.instruct_context_chars)
    validate_instruct_context_chars(instruct_context_chars)
    for target in (attribute_target_chars, instruct_target_chars):
        list(iter_entry_windows([], attribute_batch_size, target))
    if attribute_batch_size < 1 or not 0 <= attribute_context_chars <= 1000000:
        raise RunRefusal("invalid_attribute_batch", "attribute batch size must be >= 1 and context chars >= 0")
    try:
        rescue_settings = admitted_spec.get('context_rescue', {}) if admitted_receipt is not None else gen
        context_windows, context_rescue_retries = get_context_rescue_settings(rescue_settings)
        validate_attribution_vote_settings(args.attribution_votes, args.vote_temperature)
    except ValueError as exc:
        parser.error(str(exc))
    base_url = llm.get("base_url", "http://localhost:1234/v1")
    llm_mode = config.get("llm_mode", "local")
    # Check saved instructions before even asking the provider for its context.
    # A fresh native layout still needs the live context, resolved below.
    saved_checkpoint = None
    relocate = get_source_cut_plan(admitted_spec) if admitted_receipt else args.relocate_source_cuts
    if admitted_receipt is None:
        strict = args.output is not None or get_segment_auto_quote_policy(generation_settings, True)
        try:
            saved_plan, saved_checkpoint, _ = get_output_source_cut_plan(output_path, book, relocate)
        except (OSError, ValueError) as error:
            if strict:
                raise RunRefusal("saved_layout_unreadable",
                                 f"Cannot read saved generation layout: {get_path_free_text(error)}") from error
            # A pre-receipt app run leaves this decision to the checkpoint loader.
        else:
            if strict or (saved_checkpoint is not None and not relocate):
                relocate = saved_plan
    saved_run = admitted_receipt or saved_checkpoint
    if saved_run is not None and not args.preflight:
        try:
            validate_auto_segment_prompt(
                saved_run["fingerprint"],
                get_auto_segment_prompt_fields(generation_settings["segmentation"]),
                None if admitted_receipt else output_path)
        except RuntimeError as error:
            raise RunRefusal("auto_segment_prompt_changed", str(error)) from error
    # Self-heal LM Studio: load model_name at its verified context if nothing is
    # loaded / settings are stale, mirroring generate_script.py. Without this a
    # fresh `lms unload` leaves no model loaded and every call 400s.
    _, lm_status, heal_msg = ensure_ideal_settings(
        llm_mode, base_url, model_name, ssh_alias=config.get("llm_remote_ssh"), api_key=llm.get("api_key"),
        authorization=get_effective_authorization(llm), llm_config=llm)
    print(heal_msg)
    params = get_three_pass_run_params(config, lm_status, args.reasoning_effort, generation_settings)
    params.literal_source_preserving = args.literal_source_preserving
    params.literal_input_sha256 = input_source_sha256
    params.literal_strip_front_matter = args.strip_front_matter
    generation_settings.update({
        "segment_system_prompt": params.segment_system_prompt,
        "segment_user_prompt_template": params.segment_user_prompt_template,
        "instruct_system_prompt": params.instruct_system_prompt,
        "instruct_user_prompt_template": params.instruct_user_prompt_template,
    })
    if admitted_receipt is not None:
        if admitted_spec.get('model_name'):
            llm = dict(llm, model_name=admitted_spec['model_name'])
        native_params = params
        params = LLMGenParams(**admitted_spec['params'])
        if admitted_spec.get('legacy_runtime'):
            if native_params.context_length != params.context_length:
                raise RunRefusal('native_context_changed',
                                 'The native recovery context changed; saved progress was preserved.')
            params.provider_extra_body = native_params.provider_extra_body
        elif native_params.context_length is not None and (
                params.context_length is None or native_params.context_length < params.context_length):
            raise RunRefusal('context_below_admission',
                             'The loaded context cannot serve the admitted chunk plan; saved progress was preserved.')
        params.literal_source_preserving = is_spec_literal_source_preserving(admitted_spec)
        params.literal_input_sha256 = input_source_sha256
        params.literal_strip_front_matter = admitted_spec['options'].get('strip_front_matter')
        model_name = admitted_spec['model_name']
        chunk_size = admitted_spec['chunk_size']
        keep_scope = admitted_spec['keep_scope']
        admitted_attribution = admitted_spec.get('attribution') or {}
        for name in ('attribute_batch_size', 'attribute_context_chars',
                     'attribute_target_chars', 'instruct_target_chars',
                     'instruct_context_chars'):
            if name in admitted_attribution:
                if name == 'attribute_batch_size':
                    attribute_batch_size = admitted_attribution[name]
                elif name == 'attribute_context_chars':
                    attribute_context_chars = admitted_attribution[name]
                elif name == 'attribute_target_chars':
                    attribute_target_chars = admitted_attribution[name]
                elif name == 'instruct_target_chars':
                    instruct_target_chars = admitted_attribution[name]
                else:
                    instruct_context_chars = admitted_attribution[name]
        admitted_prompts = admitted_spec.get('prompts') or {}
        for field, key in (('segment_system_prompt', 'segment_system'),
                           ('segment_user_prompt_template', 'segment_user'),
                           ('instruct_system_prompt', 'instruct_system'),
                           ('instruct_user_prompt_template', 'instruct_user')):
            if admitted_prompts.get(key) is not None:
                setattr(params, field, admitted_prompts[key])
                generation_settings[field] = admitted_prompts[key]
    attribute_prompt_variant, attribute_prompt_texts = resolve_attribute_prompt(
        config, args.prompt_variant)
    if admitted_receipt is not None:
        attributed = admitted_spec.get('attribution') or {}
        if 'attribute_prompt_variant' in attributed:
            attribute_prompt_variant = attributed['attribute_prompt_variant']
        attribute_prompt_texts = attributed.get('attribute_prompt_texts')
    if args.cast_aliases is not None:
        params = copy_run_params(params, cast_aliases=args.cast_aliases)
    from attribution_prompt_variants import GROUP_RULE_7, VARIANTS, validate_preset_texts
    if (config.get("generation") or {}).get("three_pass_group_rule") is True:
        print("Group rule: on" if GROUP_RULE_7 in ((attribute_prompt_texts or {}).get("system") or "")
              else "Group rule: on, but this prompt has no standard rule 7 to replace; not applied")
    speaker_traits = is_speaker_traits_prompt(attribute_prompt_texts)
    if (config.get("generation") or {}).get("three_pass_speaker_traits") is True:
        print("Speaker gender/age per line: on" if speaker_traits else
              "Speaker gender/age per line: on, but this prompt has no standard answer shape "
              "to extend; not applied")
    if attribute_prompt_variant not in VARIANTS:
        raise RunRefusal("unknown_prompt_variant",
                         f"unknown prompt variant {attribute_prompt_variant!r}; expected one of {VARIANTS}")
    problem = validate_preset_texts(attribute_prompt_variant, attribute_prompt_texts)
    if problem:
        raise RunRefusal("invalid_attribution_preset", f"attribution preset: {problem}")
    params, attribute_prompt_texts = get_attribution_prompt_params(
        params, attribute_prompt_variant, attribute_prompt_texts, narrator)
    client = (client_factory(config, llm, llm_timeout_seconds())
              if client_factory is not None
              else make_run_client(config, llm, llm_timeout_seconds()))

    # The CLI flag overrides the Setup switch; neither set means 'line'.
    keep_scope = (admitted_spec['keep_scope'] if admitted_receipt is not None
                  else args.pass2_keep_scope or generation_settings["keep_scope"])
    print(f"Three-pass generation: {len(book)} chars, chunk_size={chunk_size}, "
          f"attribute_batch_size={attribute_batch_size}, "
          f"attribute_context_chars={attribute_context_chars}, "
          f"instruct_context_chars={instruct_context_chars}, "
          f"attribute_prompt_variant={attribute_prompt_variant}, "
          f"model={get_safe_model_name(model_name)}, pass2_on_exhaustion={args.pass2_on_exhaustion}, "
          f"pass2_keep_scope={keep_scope}")
    # The Step 1 estimate that plans this run's layout: the receipt's or saved
    # checkpoint's when one is replayed, else the new run's (#3433).
    count_unspaced = get_layout_output_estimate(admitted_receipt['spec']) if admitted_receipt else True
    if saved_checkpoint is not None:
        count_unspaced = get_layout_output_estimate(saved_checkpoint['fingerprint'])
    elif not admitted_receipt and not relocate:
        relocate = get_fresh_native_cut_plan(chunk_size, params)
    # The samples that preflight reads can be too short to detect the book's language.
    params = get_book_language_params(params, book)
    params.auto_quote_roles = get_auto_quote_policy(relocate)
    try:
        params.quotation_style = get_run_quotation_style(
            book, relocate, params, admitted_receipt['spec'] if admitted_receipt else saved_checkpoint and saved_checkpoint['fingerprint'])
    except ValueError as error:
        raise RunRefusal("saved_layout_unreadable",
                         f"Cannot read saved generation layout: {get_path_free_text(error)}") from error
    # Resolve execution controls once; samples and full runs share this policy.
    run_options = MappingProxyType({
        **({"relocate_source_cuts": relocate, "count_unspaced_scripts": count_unspaced}
           if not admitted_receipt else {}),
        "on_exhaustion": args.pass2_on_exhaustion,
        "keep_scope": keep_scope,
        "speaker_traits": speaker_traits,
        "context_windows": context_windows,
        "context_rescue_retries": context_rescue_retries,
        "endpoint": base_url,
        "collect_all_failures": args.collect_all_failures,
        "unicode_report": unicode_report,
        "thinking_mode": args.reasoning_effort,
        "attribution_votes": args.attribution_votes,
        "vote_temperature": args.vote_temperature,
        "first_person_narrator": narrator,
        "pov_map": pov_map,
        "attribute_batch_size": attribute_batch_size,
        "attribute_context_chars": attribute_context_chars,
        "attribute_target_chars": attribute_target_chars,
        "instruct_target_chars": instruct_target_chars,
        "instruct_context_chars": instruct_context_chars,
        "attribute_prompt_variant": attribute_prompt_variant,
        "attribute_prompt_texts": attribute_prompt_texts,
        "cast": cast,
        # Never from a receipt: a resumed run follows the current setting (#4627).
        "turn_slip_recheck": (is_turn_slip_recheck_on(config) if args.turn_slip_recheck is None
                              else args.turn_slip_recheck),
    })
    resumes_legacy_cast_default = False
    if (saved_checkpoint is not None and saved_checkpoint["chunks_done"] > 0 and not args.preflight
            and params.cast_aliases and args.cast_aliases is None and not has_cast_build_choice(config)):
        # Progress saved while the option was off by default (#3781) resumes with it off.
        old_params = copy_run_params(params, cast_aliases=False, cast_alias_groups=None)
        saved_identity = get_run_fingerprint_identity(saved_checkpoint["fingerprint"])
        # Match every keep scope: the loader decides what another scope may
        # reuse, and without a match it would start over on the saved file.
        if any(saved_identity == get_run_fingerprint_identity(_get_worker_checkpoint_fingerprint(
                book, model_name, chunk_size, old_params, run_options, scope=scope,
                plan=get_context_cut_plan(relocate, chunk_size, old_params),
                count_unspaced_scripts=count_unspaced, binding=get_run_model_binding(client, model_name)))
               for scope in (*PASS2_KEEP_SCOPES, None)):
            # A different checkpoint at worker admission must not become a fresh run in the old mode.
            params = old_params
            resumes_legacy_cast_default = True
    planning_settings = MappingProxyType({
        **generation_settings, **run_options,
        'saved_layout': admitted_receipt is not None or saved_checkpoint is not None,
        'relocate_source_cuts': relocate, 'count_unspaced_scripts': count_unspaced,
    })

    # Preflight samples can contain only narration even when the book qualifies.
    # Apply the fresh planner's admission once to the whole prepared source.
    if params.segmentation == 'quotes' and is_verified_split_plan(relocate):
        refusal = get_quote_coverage_refusal(get_source_quote_coverage(book, chunk_size), 'the source')
        if refusal:
            raise RunRefusal('quote_coverage_refused', refusal)
    try:
        # An explicit output (CLI or batch) refuses a sealed bad cut anywhere
        # in the source before any provider call, as its preview does. App runs
        # keep the in-loop refusal, which saves the checkpoint recovery reads.
        planned_calls = get_three_pass_planned_calls(
            book, planning_settings, params,
            check_source_cuts=args.preflight or (admitted_receipt is None
                                                 and args.active_book_token is None))
    except ValueError as error:
        if not args.preflight:
            if isinstance(error, SourceCutError):
                print(f"Error: {error}")
                sys.exit(1)
            raise
        atomic_json_write({"status": "failed", "samples": [], "error": str(error)},
                          output_path + ".preflight_manifest.json", allow_nonatomic_fallback=False)
        print(f"Preflight failed: {error}")
        sys.exit(1)
    print(plan_line(planned_calls), flush=True)
    if args.preflight:
        summary = {"status": "complete", "model_name": model_name,
                   "planned_calls": dict(planned_calls), "samples": []}
        # The map's places belong to the whole book, not to a sample cut from it.
        sample_options = {**run_options, "pov_map": None}
        sample_settings = MappingProxyType({**planning_settings, "pov_map": None})
        for label, index, sample in select_preflight_chunks(book, chunk_size):
            sample_out = f"{output_path}.preflight_{label}.json"
            sample_plan = get_three_pass_planned_calls(sample, sample_settings, params)
            try:
                sample_entries = run_three_pass(
                    client, model_name, sample, params, chunk_size,
                    output_path=sample_out,
                    planned_calls=sample_plan, **sample_options)
                atomic_json_write(sample_entries, sample_out, allow_nonatomic_fallback=False)
                info = get_preflight_sample_info(label, index, sample_out,
                                                 sample_plan, entries=sample_entries)
            except (RuntimeError, PassExhausted) as exc:
                print(f"Preflight failed: {get_path_free_text(exc)}")
                info = get_preflight_sample_info(label, index, sample_out,
                                                 sample_plan, error=str(exc))
            summary["samples"].append(info)
            if info["status"] != "complete":
                summary["status"] = "failed"
                break
        atomic_json_write(summary, output_path + ".preflight_manifest.json", allow_nonatomic_fallback=False)
        sys.exit(0 if summary["status"] == "complete" else 1)
    active_run_id = args.active_run_id if args.active_book_token is not None else None
    if active_run_id is not None:
        from book_state_transaction import finish_book_worker_handoff
        finish_book_worker_handoff(data_dir, active_run_id)
    run_id = active_run_id if active_run_id is not None else uuid.uuid4().hex
    defer_publication = active_run_id is not None or chunks_path is not None or args.batch_backup_output
    if args.batch_backup_output and chunks_path is None:
        # Recover any interrupted saved-book journal before run_three_pass
        # reads or rewrites the completion manifest, then release it before
        # model calls begin.
        from book_state_transaction import ensure_saved_book_state
        with ensure_saved_book_state(data_dir, Path(output_path).parent):
            pass

    def record_generation_run_info(resume, plan):
        from review_startup import record_run_info
        # The policy this run applies, not the one its layout was issued with:
        # Quotes, LLM and a gate turned off never use the Auto classifier (#2756).
        settings = {
            'quote_mode': params.segmentation,
            'auto_quote_classifier': get_segment_auto_quote_policy(params, plan),
            **get_saved_plan_fields(plan, params=params), 'quote_parser': get_parser_identity(),
            'quoted_must_be_spoken': params.quoted_must_be_spoken,
            'unquoted_must_be_narrator': params.unquoted_must_be_narrator,
            'pass1': 'model' if planned_calls[1] else 'skipped', 'pass1_planned_calls': planned_calls[1],
            'pass1_format': getattr(params, 'pass1_format', 'ordinary'),
            'chunk_size': chunk_size, 'keep_scope': keep_scope, 'pass2_on_exhaustion': args.pass2_on_exhaustion,
            'attribute_batch_size': attribute_batch_size, 'attribute_context_chars': attribute_context_chars,
            'attribute_target_chars': attribute_target_chars, 'attribute_prompt_variant': attribute_prompt_variant,
            'instruct_target_chars': instruct_target_chars, 'instruct_context_chars': instruct_context_chars,
            'delivery_direction': generation_settings.get('delivery_direction'),
            'reasoning_effort': args.reasoning_effort, 'attribution_votes': args.attribution_votes,
            'speaker_traits': speaker_traits, 'cast_list': cast is not None,
            'first_person_narrator_set': bool(narrator), 'strip_front_matter': args.strip_front_matter,
            'literal_source_preserving': bool(params.literal_source_preserving),
            **({'bracket_roles': params.bracket_roles} if params.bracket_roles else {}),
            **({MODEL_SYSTEM_KEY: True} if is_model_system_allowed(params) else {}),
            'turn_slip_recheck': run_options['turn_slip_recheck'],
            **get_generation_setting_sources(model_profile, {
                **({} if admitted_receipt is not None else {
                    'chunk_size': args.chunk_size, 'quote_mode': args.segmentation,
                    'pass1_format': args.pass1_format, 'delivery_direction': args.delivery_direction}),
                'attribute_batch_size': args.attribute_batch_size,
                'attribute_context_chars': args.attribute_context_chars,
                'attribute_target_chars': args.attribute_target_chars,
                'instruct_target_chars': args.instruct_target_chars,
                'instruct_context_chars': args.instruct_context_chars})}
        if resume == 'resumed' and args.run_intent == 'retry':
            # 'recovered' means the user chose Retry. Generate on a failed run's
            # checkpoint stays 'resumed' (owner decision on #2743).
            resume = 'recovered'
        record_run_info('batch_script' if args.batch_source_snapshot else 'script', resume,
                        config=config, llm=llm, settings=settings, setup_fields=GENERATION_SETUP_FIELDS)

    if (args.batch_backup_output and chunks_path is None and saved_checkpoint and saved_checkpoint["stage"] == "done"
            and lm_status.get("available") is False and llm.get("transport") != "manual"
            and is_finished_batch_current(output_path, book, model_name, chunk_size, params, run_options,
                                          client, batch_inputs)):
        from script_selection_binding import require_unchanged_source
        require_unchanged_source(args.input_file, input_source_sha256, owning_root=owning_root)
        record_generation_run_info("resumed", relocate)
        print("Kept the finished script and its companion files unchanged. The model server could not be verified.")
        return
    try:
        entries = run_three_pass(client, model_name, book, params, chunk_size,
                                 output_path=output_path,
                                 planned_calls=planned_calls,
                                 run_id=run_id,
                                 **({"runtime_available": lm_status.get("available"), "batch_inputs": batch_inputs}
                                    if batch_inputs is not None else {}),
                                 source_normalizations=preprocessing["source_normalizations"],
                                 **({'defer_final_publication': True}
                                    if defer_publication else {}),
                                 **({'require_matching_checkpoint': True}
                                    if args.require_matching_checkpoint or resumes_legacy_cast_default else {}),
                                 **({'run_spec_receipt': admitted_receipt}
                                    if admitted_receipt is not None else {}),
                                 **({'attribution_attempt_sink': attribution_attempt_sink}
                                    if attribution_attempt_sink is not None else {}),
                                 **({'on_completed_checkpoint': on_completed_checkpoint}
                                    if on_completed_checkpoint is not None else {}),
                                 on_run_start=record_generation_run_info,
                                 **run_options)
    except (RuntimeError, PassExhausted) as exc:
        # A checkpoint or profile path keeps only its file name (#2870).
        print(f"Error: {get_path_free_text(exc)}")
        sys.exit(1)

    def refuse(blocker):
        partial_path = output_path + ".partial.json"
        atomic_json_write(entries, partial_path, allow_nonatomic_fallback=False)
        print(f"Refusing publication: {blocker}; "
              f"wrote {len(entries)} entries to {get_safe_file_name(partial_path)}")
        sys.exit(1)

    # Re-verify source identity at the publication boundary. The same guard is
    # re-run at the final replacement boundary (and on every retry) by the
    # guarded commit below, so an edit in either window cannot publish stale text.
    from script_selection_binding import require_unchanged_source
    publish_source_sha256 = (args.active_source_sha256 if active_run_id is not None
                             else input_source_sha256)

    def require_source_unchanged():
        require_unchanged_source(args.input_file, publish_source_sha256,
                                 owning_root=owning_root)

    require_source_unchanged()
    if args.literal_source_preserving:
        from literal_policy import bind_literal_policy
        entries = bind_literal_policy(book, entries,
            input_sha256=input_source_sha256,
            strip_front_matter=args.strip_front_matter)
        require_source_unchanged()
    # Stage the final bytes only after literal binding. The completion record
    # must match these bytes, so no manifest can authorize a different script.
    script_bytes = json.dumps(entries, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    try:
        manifest = load_three_pass_completion_manifest(three_pass_manifest_path(output_path))
    except ValueError as exc:
        refuse(str(exc))
    blocker = get_three_pass_publication_blocker(
        manifest, expected_run_id=run_id, staged_script_bytes=script_bytes,
        require_publishing=defer_publication,
        require_receipt_free=active_run_id is None)
    if blocker:
        refuse(blocker)
    if active_run_id is not None:
        from script_selection_binding import publish_generated_script
        published = publish_generated_script(data_dir, args.active_book_token, args.input_file,
                                             args.active_source_sha256, script_bytes,
                                             expected_run_id=args.active_run_id,
                                             complete_manifest=True,
                                             before_replace=require_source_unchanged)
        print_pronunciation_rule_losses(published['pronunciation_rule_losses'])
    else:
        # script_bytes above is the exact byte sequence the manifest is bound
        # to. Pin the text writer's newline so a native-CRLF platform cannot
        # emit different bytes than the digest that was validated.
        if chunks_path is not None:
            from script_selection_binding import get_completed_three_pass_manifest, publish_active_cli_generation
            if args.batch_backup_output and os.path.exists(output_path):
                backup = backup_file_with_timestamp(output_path)
                print(f"Backed up existing script as '{os.path.basename(backup)}'.")
            manifest_rel = os.path.basename(three_pass_manifest_path(output_path))
            manifest_bytes = json.dumps(
                get_completed_three_pass_manifest(manifest, run_id, script_bytes),
                ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
            published = publish_active_cli_generation(
                data_dir, script_bytes, args.input_file, publish_source_sha256,
                expected_token=cli_token, before_replace=require_source_unchanged,
                extra_replacements={manifest_rel: manifest_bytes},
                bracket_choice=get_bracket_choice_fields(
                    params.bracket_roles, is_model_system_allowed(params)))
            print_pronunciation_rule_losses(published['pronunciation_rule_losses'])
        elif args.batch_backup_output:
            # Batch recovery requires a complete manifest without an active-book receipt.
            manifest["status"] = manifest["completion"]["status"] = "complete"
            manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
            backup = publish_batch_replacement(
                data_dir, output_path, script_bytes, manifest_bytes, params=params,
                strip_front_matter=args.strip_front_matter,
                source_normalizations=preprocessing["source_normalizations"],
                before_replace=require_source_unchanged)
            print(f"Backed up existing script as '{backup}'.")
        elif args.batch_source_snapshot:
            save_batch_output(output_path, entries, params=params, before_replace=require_source_unchanged)
        else:
            atomic_json_write(entries, output_path, allow_nonatomic_fallback=False,
                              newline="\n", before_replace=require_source_unchanged)
    print(f"Wrote {len(entries)} entries to {get_safe_file_name(output_path)}")


if __name__ == "__main__":
    main()
