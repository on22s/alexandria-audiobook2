"""Cut plan constants, source cut errors, layout planning, and quote coverage checks.

Layer 5 of the three_pass_generate split (#4261); depends on layers 1-4.
"""

from script_recovery_facts import three_pass_checkpoint_path
import hashlib
import json
import math
from run_spec_receipt import CHECKPOINT_DIGEST, get_checkpoint_spec_digest
from quote_role_parser import get_parser_identity
from chunk_status_journal import is_active_script_output
import os
import re
from dataclasses import replace
from itertools import islice
from qwen_align import is_scene_quote_policy
from generate_script import split_into_chunk_records
from roxy_quote_vocabulary import STEP1_READING_POLICIES
from roxy_system_quotes import _LOOSE_MARK, AdmittedSpeechStart
from dialogue_spans import _PAIRED_MARK_RE
from bracket_roles import (
    get_bracket_paragraphs,
    get_bracket_role_rows,
    is_bracket_system_row,
    is_model_system_allowed,
)
from default_prompts import load_segment_prompts
from pass_quality import (
    ParagraphCutEvidence,
    get_admitted_segment_cut,
    get_auto_quote_reply_spans,
    is_same_quote_reading,
    iter_chunk_quote_analyses,
    analyze_outer_quote_regions,
    QUOTE_MARKS,
)
from quotation_style import get_book_style, is_book_style, QUOTATION_STYLE_KEY
from lmstudio_settings import TokenBudgetError
from utils import get_runtime_data_dir
from review_startup import get_path_free_text, get_safe_file_name

from sylphiette_three_pass_settings import (
    BATCH_SIZE,
    _UNSPACED_SCRIPT_CHARACTER,
    get_book_language_params,
    get_initial_reasoning_allowance,
    resolve_completion_ceiling,
)
from sylphiette_cast_context import (
    build_roster,
    build_window_surround,
    get_entry_window_bounds,
    get_missing_attribute_contexts,
    iter_unique_entry_batches,
)
from sylphiette_segment_step import (
    ADJACENT_NATIVE_QUOTE_PLAN,
    ADJACENT_QUOTE_CUT_PLAN,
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
    CONTEXT_NATIVE_QUOTE_PLAN,
    CONTEXT_QUOTE_CUT_PLAN,
    DEVICE_NATIVE_QUOTE_PLAN,
    DEVICE_QUOTE_CUT_PLAN,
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
    MIXED_QUOTE_CUT_PLAN,
    NATIVE_AUTO_QUOTE_PLAN,
    NOTE_BUDGET_CUT_PLANS,
    OPEN_SPEECH_AUTO_CUT_PLAN,
    OPEN_SPEECH_CONTEXT_AUTO_PLAN,
    OPEN_SPEECH_CUT_PLANS,
    ORDERED_ASIDE_NATIVE_QUOTE_PLAN,
    ORDERED_ASIDE_QUOTE_CUT_PLAN,
    PARSE_AGREEMENT_NATIVE_QUOTE_PLAN,
    PREVIOUS_AUTO_CUT_PLAN,
    PREVIOUS_CONTEXT_AUTO_PLAN,
    PREVIOUS_NATIVE_AUTO_PLAN,
    QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN,
    QUALIFIED_PREDICATE_QUOTE_CUT_PLAN,
    READER_EVENT_NATIVE_QUOTE_PLAN,
    READER_EVENT_QUOTE_CUT_PLAN,
    READING_NATIVE_QUOTE_PLAN,
    READING_QUOTE_CUT_PLAN,
    REFERENCE_NATIVE_QUOTE_PLAN,
    REFERENCE_QUOTE_CUT_PLAN,
    REPORT_SUBJECT_NATIVE_QUOTE_PLAN,
    REPORT_SUBJECT_QUOTE_CUT_PLAN,
    SCOPED_NATIVE_QUOTE_PLAN,
    SCOPED_QUOTE_CUT_PLAN,
    SPEECH_AUTO_CUT_PLAN,
    SPEECH_CONTEXT_AUTO_PLAN,
    SPEECH_CUT_PLANS,
    SPEECH_NATIVE_AUTO_PLAN,
    TAIL_AUTO_CUT_PLAN,
    TIMED_QUALIFIER_NATIVE_QUOTE_PLAN,
    TIMED_QUALIFIER_QUOTE_CUT_PLAN,
    TIME_NATIVE_QUOTE_PLAN,
    TIME_QUOTE_CUT_PLAN,
    UTTERANCE_NATIVE_QUOTE_PLAN,
    UTTERANCE_QUOTE_CUT_PLAN,
    _PREVIOUS_OPEN_SPEECH_CUT_PLANS,
    _get_rescue_request_budget,
    _get_unasked_marks_split,
    _is_grounded_quote_policy,
    _iter_layout_rescue_windows,
    apply_segment_gate_controls,
    does_request_fit_context,
    get_auto_quote_policy,
    get_question_params,
    get_segment_auto_quote_policy,
    get_segment_request_prompts,
    get_segment_user_prompt,
    quote_regions_decision,
)
from sylphiette_annotate_steps import (
    SURROUND_AFTER_HEADER,
    SURROUND_BEFORE_HEADER,
    get_attribute_pending_entries,
    get_attribute_sizing_request,
    get_deterministic_named_entry,
)


# True in an older receipt selects its original all-or-nothing relocation.
# Fresh planners check the provider budget for each proposed move and may split
# an overflowing right chunk at a safe sentence cut past the opening word.
LEGACY_CUT_PLAN = 'whole_layout'
BOUNDED_CUT_PLAN = 'bounded_pairs'
EXECUTION_CUT_PLAN = 'execution_bounded_pairs'
EXECUTION_SPLIT_CUT_PLAN = 'execution_bounded_splits'
VERIFIED_SPLIT_CUT_PLAN = 'verified_bounded_splits'
TITLE_AWARE_CUT_PLAN = 'title_aware_bounded_splits'
TERMINAL_RANK_CUT_PLAN = 'terminal_rank_bounded_splits'
CONTEXTUAL_RANK_CUT_PLAN = 'contextual_rank_bounded_splits'
APPOINTMENT_RANK_CUT_PLAN = 'appointment_rank_bounded_splits'
CLAUSE_RANK_CUT_PLAN = 'clause_rank_bounded_splits'
PREDICATE_RANK_CUT_PLAN = 'predicate_rank_bounded_splits'
RANK_NAME_CUT_PLAN = 'rank_name_bounded_splits'
PROGRESSIVE_RANK_CUT_PLAN = 'progressive_rank_bounded_splits'
GROUNDED_RANK_CUT_PLAN = 'grounded_rank_bounded_splits'
CONFERRED_RANK_CUT_PLAN = 'conferred_rank_bounded_splits'
RECIPIENT_RANK_CUT_PLAN = 'recipient_rank_bounded_splits'
GOAL_RANK_CUT_PLAN = 'goal_rank_bounded_splits'
ATTACHMENT_RANK_CUT_PLAN = 'attachment_rank_bounded_splits'
FRONTED_PERSON_CUT_PLAN = 'fronted_person_bounded_splits'
DIRECTIONAL_RANK_CUT_PLAN = 'directional_rank_bounded_splits'
HEADED_DATIVE_RANK_CUT_PLAN = 'headed_dative_rank_bounded_splits'
COMPOUND_DATIVE_RANK_CUT_PLAN = 'compound_dative_rank_bounded_splits'
POSSESSIVE_DATIVE_RANK_CUT_PLAN = 'possessive_dative_rank_bounded_splits'
SCULPTURAL_RELIEF_RANK_CUT_PLAN = 'sculptural_relief_rank_bounded_splits'
RELIEF_COMPLEMENT_RANK_CUT_PLAN = 'relief_complement_rank_bounded_splits'
ATTACHED_ARTWORK_RANK_CUT_PLAN = 'attached_artwork_rank_bounded_splits'
SPATIAL_RECIPIENT_RANK_CUT_PLAN = 'spatial_recipient_rank_bounded_splits'
ROLE_CLAUSE_RANK_CUT_PLAN = 'role_clause_rank_bounded_splits'
PLACEMENT_RANK_CUT_PLAN = 'placement_rank_bounded_splits'
COMPLETE_PLACEMENT_RANK_CUT_PLAN = 'complete_placement_rank_bounded_splits'
TIMED_PLACEMENT_RANK_CUT_PLAN = 'timed_placement_rank_bounded_splits'
TEMPORAL_HEAD_RANK_CUT_PLAN = 'temporal_head_rank_bounded_splits'
EVENT_PHRASE_RANK_CUT_PLAN = 'event_phrase_rank_bounded_splits'
TAIL_RANK_CUT_PLAN = 'tail_event_phrase_rank_bounded_splits'
BINARY_TAIL_RANK_CUT_PLAN = 'binary_tail_event_phrase_rank_bounded_splits'
_PREVIOUS_CONTEXT_RANK_PLAN = 'context_binary_tail_event_phrase_rank_bounded_splits'
CONTEXT_BINARY_RANK_CUT_PLAN = 'speech_context_binary_tail_event_phrase_rank_bounded_splits'
_INPUT_RANK_PLAN = 'speech_tail_event_phrase_rank_bounded_splits'
NATIVE_CUT_PLAN_KEY = 'native_cut_plan'
NATIVE_CONTEXT_CUT_PLAN = 'context_original_cuts'
NATIVE_QUOTE_PLANS = (PREVIOUS_NATIVE_AUTO_PLAN, GROUNDED_NATIVE_QUOTE_PLAN, ATTACHED_NATIVE_QUOTE_PLAN,
                      GOVERNING_NATIVE_QUOTE_PLAN, CLAUSE_NATIVE_QUOTE_PLAN,
                      READING_NATIVE_QUOTE_PLAN, BOUND_NATIVE_QUOTE_PLAN,
                      READER_EVENT_NATIVE_QUOTE_PLAN, ADJACENT_NATIVE_QUOTE_PLAN, REFERENCE_NATIVE_QUOTE_PLAN, SCOPED_NATIVE_QUOTE_PLAN, CONTEXT_NATIVE_QUOTE_PLAN, UTTERANCE_NATIVE_QUOTE_PLAN, DEVICE_NATIVE_QUOTE_PLAN, EVENT_NATIVE_QUOTE_PLAN, TIME_NATIVE_QUOTE_PLAN, ASSERTION_NATIVE_QUOTE_PLAN, MAIN_CLAUSE_NATIVE_QUOTE_PLAN, ASIDE_SPAN_NATIVE_QUOTE_PLAN, ORDERED_ASIDE_NATIVE_QUOTE_PLAN, HOST_PREDICATE_NATIVE_QUOTE_PLAN, QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN, ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN, TIMED_QUALIFIER_NATIVE_QUOTE_PLAN, MATRIX_REPORT_NATIVE_QUOTE_PLAN, REPORT_SUBJECT_NATIVE_QUOTE_PLAN, PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, SPEECH_NATIVE_AUTO_PLAN, NATIVE_AUTO_QUOTE_PLAN)
NATIVE_CONTEXT_PLANS = (NATIVE_CONTEXT_CUT_PLAN, NATIVE_AUTO_QUOTE_PLAN, SPEECH_NATIVE_AUTO_PLAN, PREVIOUS_NATIVE_AUTO_PLAN)
_CONTEXT_BINARY_PLANS = (CONTEXT_BINARY_AUTO_CUT_PLAN, OPEN_SPEECH_CONTEXT_AUTO_PLAN, SPEECH_CONTEXT_AUTO_PLAN,
                         CONTEXT_BINARY_RANK_CUT_PLAN, PREVIOUS_CONTEXT_AUTO_PLAN, _PREVIOUS_CONTEXT_RANK_PLAN)
_BINARY_CUT_PLANS = (BINARY_TAIL_AUTO_CUT_PLAN, BINARY_TAIL_RANK_CUT_PLAN, *_CONTEXT_BINARY_PLANS)
_CONTEXT_SIZED_PLANS = (*_CONTEXT_BINARY_PLANS, *NATIVE_CONTEXT_PLANS)
_RANK_BOUNDARY_POLICIES = {
    PREVIOUS_AUTO_CUT_PLAN: 'event_phrase',
    PREVIOUS_CONTEXT_AUTO_PLAN: 'event_phrase',
    SPEECH_AUTO_CUT_PLAN: 'event_phrase',
    SPEECH_CONTEXT_AUTO_PLAN: 'event_phrase',
    OPEN_SPEECH_AUTO_CUT_PLAN: 'event_phrase',
    OPEN_SPEECH_CONTEXT_AUTO_PLAN: 'event_phrase',
    _PREVIOUS_CONTEXT_RANK_PLAN: 'event_phrase',
    _INPUT_RANK_PLAN: 'event_phrase',
    DEVICE_QUOTE_CUT_PLAN: 'event_phrase',
    MATRIX_REPORT_QUOTE_CUT_PLAN: 'event_phrase',
    REPORT_SUBJECT_QUOTE_CUT_PLAN: 'event_phrase',
    TIMED_QUALIFIER_QUOTE_CUT_PLAN: 'event_phrase',
    ATTACHED_QUALIFIER_QUOTE_CUT_PLAN: 'event_phrase',
    QUALIFIED_PREDICATE_QUOTE_CUT_PLAN: 'event_phrase',
    HOST_PREDICATE_QUOTE_CUT_PLAN: 'event_phrase',
    ORDERED_ASIDE_QUOTE_CUT_PLAN: 'event_phrase',
    ASIDE_SPAN_QUOTE_CUT_PLAN: 'event_phrase',
    MAIN_CLAUSE_QUOTE_CUT_PLAN: 'event_phrase',
    ASSERTION_QUOTE_CUT_PLAN: 'event_phrase',
    TIME_QUOTE_CUT_PLAN: 'event_phrase',
    EVENT_QUOTE_CUT_PLAN: 'event_phrase',
    UTTERANCE_QUOTE_CUT_PLAN: 'event_phrase',
    AUTO_QUOTE_CUT_PLAN: 'event_phrase',
    TAIL_AUTO_CUT_PLAN: 'event_phrase',
    TAIL_RANK_CUT_PLAN: 'event_phrase',
    BINARY_TAIL_AUTO_CUT_PLAN: 'event_phrase',
    BINARY_TAIL_RANK_CUT_PLAN: 'event_phrase',
    CONTEXT_BINARY_AUTO_CUT_PLAN: 'event_phrase',
    CONTEXT_BINARY_RANK_CUT_PLAN: 'event_phrase',
    CONTEXT_QUOTE_CUT_PLAN: 'event_phrase',
    SCOPED_QUOTE_CUT_PLAN: 'event_phrase',
    REFERENCE_QUOTE_CUT_PLAN: 'event_phrase',
    ADJACENT_QUOTE_CUT_PLAN: 'event_phrase',
    READER_EVENT_QUOTE_CUT_PLAN: 'event_phrase',
    BOUND_QUOTE_CUT_PLAN: 'event_phrase',
    READING_QUOTE_CUT_PLAN: 'event_phrase',
    CLAUSE_QUOTE_CUT_PLAN: 'event_phrase',
    GOVERNING_QUOTE_CUT_PLAN: 'event_phrase',
    ATTACHED_QUOTE_CUT_PLAN: 'event_phrase',
    GROUNDED_QUOTE_CUT_PLAN: 'event_phrase',
    MIXED_QUOTE_CUT_PLAN: 'event_phrase',
    TERMINAL_RANK_CUT_PLAN: 'legacy',
    CONTEXTUAL_RANK_CUT_PLAN: 'contextual',
    APPOINTMENT_RANK_CUT_PLAN: 'appointment',
    CLAUSE_RANK_CUT_PLAN: 'clause_v1',
    PREDICATE_RANK_CUT_PLAN: 'clause',
    RANK_NAME_CUT_PLAN: 'rank_name',
    PROGRESSIVE_RANK_CUT_PLAN: 'progressive',
    GROUNDED_RANK_CUT_PLAN: 'grounded',
    CONFERRED_RANK_CUT_PLAN: 'conferred',
    RECIPIENT_RANK_CUT_PLAN: 'recipient',
    GOAL_RANK_CUT_PLAN: 'goal',
    ATTACHMENT_RANK_CUT_PLAN: 'attachment',
    FRONTED_PERSON_CUT_PLAN: 'fronted_person',
    DIRECTIONAL_RANK_CUT_PLAN: 'directional',
    HEADED_DATIVE_RANK_CUT_PLAN: 'headed_dative',
    COMPOUND_DATIVE_RANK_CUT_PLAN: 'compound_dative',
    POSSESSIVE_DATIVE_RANK_CUT_PLAN: 'possessive_dative',
    SCULPTURAL_RELIEF_RANK_CUT_PLAN: 'sculptural_relief',
    RELIEF_COMPLEMENT_RANK_CUT_PLAN: 'relief_complement',
    ATTACHED_ARTWORK_RANK_CUT_PLAN: 'attached_artwork',
    SPATIAL_RECIPIENT_RANK_CUT_PLAN: 'spatial_recipient',
    ROLE_CLAUSE_RANK_CUT_PLAN: 'role_clause',
    PLACEMENT_RANK_CUT_PLAN: 'placement',
    COMPLETE_PLACEMENT_RANK_CUT_PLAN: 'complete_placement',
    TIMED_PLACEMENT_RANK_CUT_PLAN: 'timed_placement',
    TEMPORAL_HEAD_RANK_CUT_PLAN: 'temporal_head',
    EVENT_PHRASE_RANK_CUT_PLAN: 'event_phrase',
}
_SAVED_CUT_PLANS = (BOUNDED_CUT_PLAN, EXECUTION_CUT_PLAN, EXECUTION_SPLIT_CUT_PLAN,
                    VERIFIED_SPLIT_CUT_PLAN, TITLE_AWARE_CUT_PLAN, *_RANK_BOUNDARY_POLICIES)


def is_spec_literal_source_preserving(spec):
    """True when the admitted run asked for literal source-preserving Step 1.

    The run's options carry the choice, not its params: the worker and
    recovery both read it here (Rule 15)."""
    return bool((spec.get("options") or {}).get("literal_source_preserving", False))


class UnreadableCutPlanError(ValueError):
    """A saved run names a cut plan this build does not know, or two at once."""


def get_source_cut_plan(spec):
    if spec and "auto_quote_policy" in spec:
        if (spec["auto_quote_policy"] not in NATIVE_QUOTE_PLANS
                or "relocate_source_cuts" in spec or NATIVE_CUT_PLAN_KEY in spec):
            raise UnreadableCutPlanError("Saved generation checkpoint has an unknown or conflicting quote policy.")
        return spec["auto_quote_policy"]
    if spec and NATIVE_CUT_PLAN_KEY in spec:
        if spec[NATIVE_CUT_PLAN_KEY] != NATIVE_CONTEXT_CUT_PLAN or "relocate_source_cuts" in spec:
            raise UnreadableCutPlanError("Saved generation checkpoint has an unknown or conflicting cut plan.")
        return spec[NATIVE_CUT_PLAN_KEY]
    value = (spec or {}).get('relocate_source_cuts')
    if value is True:
        return LEGACY_CUT_PLAN
    return value if value in _SAVED_CUT_PLANS else False


def get_checkpoint_cut_plan(identity):
    """-> the cut plan a saved checkpoint names, for every route that may resume it (#3646).

    A plan this build cannot read raises: read as "no plan", it would look
    like another job, and that job would start over the saved work."""
    stored = identity.get('relocate_source_cuts')
    if not (stored is None or isinstance(stored, bool)
            or stored in _SAVED_CUT_PLANS):
        raise UnreadableCutPlanError('Saved generation checkpoint has an unknown cut plan.')
    return get_source_cut_plan(identity)


def is_verified_split_plan(plan):
    return plan is True or plan in (VERIFIED_SPLIT_CUT_PLAN, TITLE_AWARE_CUT_PLAN, *_RANK_BOUNDARY_POLICIES)


def get_saved_cut_plan(plan, *, params=None):
    if plan == LEGACY_CUT_PLAN:
        return True
    if plan is True:
        if params is not None and get_segment_auto_quote_policy(params, plan) is not True:
            return EVENT_PHRASE_RANK_CUT_PLAN
        return AUTO_QUOTE_CUT_PLAN
    return plan


def get_saved_plan_fields(plan, *, params=None):
    if plan in NATIVE_QUOTE_PLANS:
        fields = {"auto_quote_policy": plan}
    elif plan == NATIVE_CONTEXT_CUT_PLAN:
        fields = {NATIVE_CUT_PLAN_KEY: plan}
    else:
        fields = {"relocate_source_cuts": get_saved_cut_plan(plan, params=params)} if plan else {}
    policy = get_segment_auto_quote_policy(params, plan) if params is not None else get_auto_quote_policy(plan)
    if plan and policy is True:
        # The parse gate's decisions depend on the parser, so its versions
        # are part of the policy: a different parser is a different job.
        fields["auto_quote_parser"] = get_parser_identity()
    return fields


# Which Step 1 reply estimate planned a saved chunk layout (#3433). A new run
# plans with the Chinese/Japanese-aware estimate; a layout saved without this
# field was planned with characters / 3 and is replayed with it.
OUTPUT_ESTIMATE_KEY = "segment_output_estimate"
UNSPACED_OUTPUT_ESTIMATE = "unspaced_v1"


def get_layout_output_estimate(saved):
    """-> True when the saved run's chunk layout was planned with the unspaced estimate.

    `saved` is a receipt spec or checkpoint fingerprint. This is the one place
    that decides which estimate replays a saved layout (Rule 15); a new run
    passes True itself.
    """
    value = (saved or {}).get(OUTPUT_ESTIMATE_KEY)
    if value is None:
        return False
    if value != UNSPACED_OUTPUT_ESTIMATE:
        raise ValueError("Saved generation layout has an unknown output estimate.")
    return True


def get_output_estimate_fields(count_unspaced_scripts, source_text):
    """-> the field a saved layout records, or {} when both estimates agree.

    Text without a counted character gets the same estimate either way, so its
    receipts and checkpoints stay exactly what they were before #3433.
    """
    if count_unspaced_scripts and _UNSPACED_SCRIPT_CHARACTER.search(source_text):
        return {OUTPUT_ESTIMATE_KEY: UNSPACED_OUTPUT_ESTIMATE}
    return {}


def get_run_quotation_style(source_text, plan, params, saved=None):
    """-> the style in which a run reads the quotation marks of its book (`quotation_style.get_book_style`).

    `saved` is the receipt spec or the checkpoint fingerprint of a run that has started. It names its style. Without one
    the book keeps the reading that it had before there were styles, so a saved book never changes its voices.
    """
    if saved is None:
        return get_book_style(source_text) if get_segment_auto_quote_policy(params, plan) is True else ""
    style = saved.get(QUOTATION_STYLE_KEY, "")
    if style and not is_book_style(style):
        raise ValueError("Saved generation has an unknown quotation style.")
    return style


def get_quotation_style_fields(params):
    """-> the field that a saved run records. A run from before there were styles has none, and gets none."""
    return {QUOTATION_STYLE_KEY: params.quotation_style} if getattr(params, QUOTATION_STYLE_KEY, None) else {}


def get_inert_parser_fields(saved, plan, params):
    """Return the parser field that a pre-#2733 record saved for a mode that never parses.

    Before #2733, receipts recorded `auto_quote_parser` in their spec. Native
    checkpoints and `legacy_runtime` receipts also recorded it in their
    fingerprint. The field does not affect the job, so it is carried over
    unchanged, and the record still verifies after a parser change. A mode
    that uses the parser gets {}.
    """
    if (get_auto_quote_policy(plan) is True and get_segment_auto_quote_policy(params, plan) is not True
            and isinstance(saved.get("auto_quote_parser"), str)):
        return {"auto_quote_parser": saved["auto_quote_parser"]}
    return {}


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def get_checkpoint_display_name(path):
    """A partial name can point to another file. Show it only if both log filters keep it intact."""
    name = get_safe_file_name(path)
    if name != os.path.basename(path) or get_path_free_text(name) != name:
        return None
    return name


def get_start_over_advice(output_path):
    """-> what a refusal says after its reason: the work is safe, and how to begin again on purpose.

    Start over replaces only the app's active book, so no other output is sent
    there. That book needs it: once the file of a run with a receipt is gone,
    Generate and Retry refuse."""
    data_dir = get_runtime_data_dir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    app = "use Start over in the app. From the command line, " if is_active_script_output(
        data_dir, str(output_path)) else ""
    path = three_pass_checkpoint_path(output_path)
    name = get_checkpoint_display_name(path)
    action = f"It was preserved. To begin again, {app}move or delete "
    if name is None:
        suffix = path.removeprefix(output_path)
        return (f"{action}the checkpoint next to the output file, and run again. "
                f"Look for the full output file name with {suffix} added at the end.")
    return f"{action}{name}, next to the output file, and run again."


def validate_checkpoint_fingerprint(identity, output_path):
    """Refuse a saved identity that no build writes (#3645, #3646).

    Another job may write over the saved work only after this passes: a
    damaged identity, or a cut plan or size estimate this build does not know,
    may still belong to this book."""
    try:
        if isinstance(identity, dict):
            get_checkpoint_cut_plan(identity)
            get_layout_output_estimate(identity)
        if not (isinstance(identity, dict) and identity.get("pipeline") == "three_pass"
                and _is_sha256(identity.get("source_sha256"))
                # The first build saved its chunk size and no settings hash.
                and (_is_sha256(identity.get("settings_sha256")) or (
                    "settings_sha256" not in identity and type(identity.get("chunk_size")) is int))
                and "model_name" in identity and isinstance(identity["model_name"], (str, type(None)))
                and isinstance(identity.get("model_binding", {}), dict)
                and isinstance(identity.get("auto_quote_parser", ""), str)
                and not any(value is None for key, value in identity.items() if key != "model_name")):
            raise ValueError("Saved generation checkpoint has an invalid fingerprint.")
    except ValueError as error:
        raise type(error)(f"{error} {get_start_over_advice(output_path)}") from error


def get_output_source_cut_plan(output_path, source_text, default_plan):
    """Resolve the native output's cut policy against the worker-prepared source."""
    from generation_checkpoint_deltas import get_generation_checkpoint_snapshot

    checkpoint, digest = get_generation_checkpoint_snapshot(three_pass_checkpoint_path(output_path))
    if checkpoint is None:
        return default_plan, None, None
    if not is_checkpoint_bound_to_spec(checkpoint, None):
        raise ValueError("Saved progress belongs to an admitted run spec; it was preserved.")
    identity = checkpoint.get('fingerprint')
    if (not isinstance(identity, dict) or identity.get('pipeline') != 'three_pass'
            or any(not _is_sha256(identity.get(key)) for key in ('source_sha256', 'settings_sha256'))):
        raise ValueError('Saved generation checkpoint has an invalid fingerprint. '
                         + get_start_over_advice(output_path))
    if identity['source_sha256'] != hashlib.sha256(source_text.encode('utf-8')).hexdigest():
        return default_plan, None, None
    validate_checkpoint_fingerprint(identity, output_path)
    plan = get_checkpoint_cut_plan(identity)
    validate_three_pass_checkpoint(checkpoint)
    return plan, checkpoint, digest


def get_fresh_native_cut_plan(chunk_size, params):
    """Return the cut policy for a fresh native (unrelocated) run."""
    if get_segment_auto_quote_policy(params):
        return NATIVE_AUTO_QUOTE_PLAN
    if params.context_length and params.segmentation != "quotes" and (
            chunk_size <= 30000 or get_initial_reasoning_allowance(params)):
        return NATIVE_CONTEXT_CUT_PLAN
    return False


def get_context_cut_plan(plan, chunk_size, params):
    """Version fresh context-sized layouts. Saved plans retain their original cuts."""
    if plan is True and params.context_length and (chunk_size > 30000 or params.segmentation != "quotes"):
        return (CONTEXT_BINARY_AUTO_CUT_PLAN if get_segment_auto_quote_policy(params, plan) is True
                else CONTEXT_BINARY_RANK_CUT_PLAN)
    if (plan is True and chunk_size <= 30000 and params.segmentation != "quotes"
            and params.max_input_tokens and not get_segment_auto_quote_policy(params, plan)):
        return _INPUT_RANK_PLAN
    return plan


# Where a word can touch the mark that opens a speech: Chinese, Japanese and Korean text has no space there.
_UNSPACED_LETTER = "\u3001-\u30ff\u3400-\u9fff\uac00-\ud7a3"


def get_open_speech_marks(style):
    """-> the pattern that `get_open_speech` reads a book in `style` with.

    The cuts of a saved book depend on it. So it is no part of the marks reader, which can change.
    """
    opener, closer = map(re.escape, style)
    if opener == closer:  # Only its place tells what such a mark does.
        opener = rf"(?<![^\s(\[—–\-/_*“‘\"„«‹「'’»›”‚]){opener}(?=\S)"
    else:
        opener = rf"(?<![^\W{_UNSPACED_LETTER}]){opener}(?=\S)"
    if style[1] in "'’":  # No apostrophe inside a word: `don't`
        closer += rf"(?![^\W{_UNSPACED_LETTER}])"
    return re.compile(rf"(?P<gap>\n[^\S\n]*\n\s*)|(?P<opener>{opener})|{closer}")


def get_open_speech(chunk, marks, is_open):
    """-> (runs_on, is_open): can an earlier speech run into `chunk`, and can a speech be open where `chunk` ends?

    `is_open` is the answer for the text before. A speech ends at its closer, not at its paragraph. So the last mark tells
    whether one is open. The next paragraph can repeat the opener of a speech that goes on. Anywhere else, an opener that
    is the first mark of `chunk` starts a new speech.
    """
    runs_on, start, is_first = is_open, 0, True
    for mark in marks.finditer(chunk):
        if mark["gap"]:
            start = mark.end()
            continue
        if is_first and mark["opener"] and (not start or mark.start() != start):
            runs_on = False
        is_open, is_first = bool(mark["opener"]), False
    return runs_on, is_open


def _iter_with_endings(analyses, chunks, continues, previous="", is_marked=False, marks=None, is_open=False):
    """Count the previous ending before each chunk that can start inside a speech.

    This sizes a book with its own marks. The reader of those marks can change, and a saved book must keep its cuts, so
    this asks only for a mark earlier in the paragraph, or for a speech that an earlier paragraph can leave open (#4580).
    `is_marked` says that the paragraph has a mark before the first chunk, and `is_open` that a speech can be open there.
    `marks` is None for a layout from before #4580. Any other chunk keeps its fixed reading, which can hold a speech from
    an earlier paragraph too.
    """
    for analysis, chunk, is_inside in zip(analyses, chunks, continues, strict=True):
        is_marked = is_inside and is_marked
        runs_on, is_open = get_open_speech(chunk, marks, is_open) if marks else (False, False)
        if is_marked or runs_on:
            analysis = {**analysis, "previous_quote_tail": previous[-240:], "unmarked_start": True}
        if runs_on:
            # The run asks the model about this chunk, whatever the fixed reading says of its marks.
            analysis.update(auto_quote_unverified=True, runs_on=True)
        yield analysis
        is_marked = is_marked or _LOOSE_MARK.search(chunk) is not None
        previous = chunk


def _is_single_speech(text, first, *, before_label_doubts=False):
    """A mixed ending such as a reporting tag still needs the model and paste path."""
    marks = list(islice(_PAIRED_MARK_RE.finditer(text), 3))
    if (len(marks) != 2 or (marks[0][0], marks[1][0]) not in (("“", "”"), ('"', '"'))
            or marks[0].start() >= len(first) or marks[1].end() != len(text)
            or len(text.splitlines()) != 1):
        return False
    whole = analyze_outer_quote_regions(text, earlier_reading=False, before_label_doubts=before_label_doubts)
    # With no Auto overrides the outer pair speaks. Written or disputed
    # words (for example the text on a sign) cannot prove a continuation.
    return (not whole["repairs"] and not whole.get("unverified_quote_split")
            and not whole.get("auto_quote_unverified")
            and whole.get("outer_quote_pairs") == [(marks[0].start(), marks[1].start(), ())]
            and all(role == "SPOKEN" for _, _, role in get_auto_quote_reply_spans(text, whole, True) or ()))


def _get_speech_records(source, records):
    """Prove a run of forced cuts lies inside one closed speech on one source line (#3195)."""
    if not any(record.get("cut_inside_quote") for record in records):
        return records
    result = records
    offset = opening = 0
    first = 0
    for index, record in enumerate(records):
        # The splitter strips outside whitespace and joins short paragraphs
        # with two LFs. Match in order, including repeated passages.
        for part in record["text"].split("\n\n"):
            start = source.find(part, offset)
            if start < 0 or source[offset:start].strip():
                return records
            if index == first:
                opening = start
            offset = start + len(part)
        if (record.get("cut_inside_quote") is True and record.get("continues_paragraph_to_next") is True
                and index + 1 < len(records) and records[index + 1].get("cut_inside_quote") is True
                and records[index + 1].get("continues_paragraph_from_previous") is True):
            continue
        if index > first:
            span = source[opening:offset]
            is_current = _is_single_speech(span, records[first]["text"])
            if is_current or _is_single_speech(span, records[first]["text"], before_label_doubts=True):
                head = AdmittedSpeechStart(records[first]["text"])
                head.following = tuple(r["text"] for r in records[first + 1:index + 1])
                head.before_label_doubts = not is_current
                if result is records:
                    result = records.copy()
                result[first] = dict(records[first], text=head)
        first = index + 1
    return records if source[offset:].strip() else result


def get_segment_chunk_records(source_text, chunk_size, params, *, relocate_source_cuts=False,
                              count_unspaced_scripts=True, context_windows=None):
    """Bound Pass-1 targets with the same prompt/output budget.

    count_unspaced_scripts picks the Step 1 reply estimate: True for a new run,
    and get_layout_output_estimate(saved) when replaying a saved layout (#3433).
    """
    return _get_segment_chunk_plan(
        source_text, chunk_size, params, relocate_source_cuts=relocate_source_cuts,
        count_unspaced_scripts=count_unspaced_scripts, context_windows=context_windows)[0]


def _get_segment_chunk_plan(source_text, chunk_size, params, *, relocate_source_cuts=False,
                            count_unspaced_scripts=True, context_windows=None):
    """Return (records, cached_forecast_or_None) for get_segment_chunk_records and planners.

    The speech proof never moves a cut. It is added to the finished layout, and
    the forecast is dropped because it counted the proven pieces as requests."""
    params = get_book_language_params(params, source_text)
    plan = get_context_cut_plan(relocate_source_cuts, chunk_size, params)
    try:
        records, forecast = _get_segment_layout(
            source_text, chunk_size, params, relocate_source_cuts=plan,
            count_unspaced_scripts=count_unspaced_scripts, context_windows=context_windows)
    except TokenBudgetError:
        saved_plan = get_saved_cut_plan(plan, params=params)
        has_own_style = bool(_get_own_style(source_text, params))
        can_drop_open = has_own_style and (
            saved_plan in NOTE_BUDGET_CUT_PLANS
            or (chunk_size <= 30000 and saved_plan in (*OPEN_SPEECH_CUT_PLANS, *_PREVIOUS_OPEN_SPEECH_CUT_PLANS))
        )
        can_drop_note = (
            saved_plan in NOTE_BUDGET_CUT_PLANS
            and get_segment_auto_quote_policy(params, plan) is True
            and params.segmentation == "auto"
            and len(list(islice(_LOOSE_MARK.finditer(source_text), 2))) == 2
        )
        if not (can_drop_open or can_drop_note):
            raise
        # The run splits a chunk that is too long to ask about, so the extra note or open-speech ending is no reason to refuse a book.
        records, forecast = _get_segment_layout(
            source_text, chunk_size, params, relocate_source_cuts=plan,
            count_unspaced_scripts=count_unspaced_scripts, context_windows=context_windows,
            count_open_speech=False, count_auto_note=False)
    if (get_saved_cut_plan(plan, params=params) not in SPEECH_CUT_PLANS
            or get_segment_auto_quote_policy(params, plan) is not True or is_model_system_allowed(params)):
        return records, forecast
    proven = _get_speech_records(source_text, records)
    return (records, forecast) if proven is records else (proven, None)


def _get_own_style(source_text, params):
    """-> the marks of a book that has its own, or "". With None the planner looks for them itself."""
    return get_book_style(source_text) if params.quotation_style is None else params.quotation_style


def _get_segment_layout(source_text, chunk_size, params, *, relocate_source_cuts, count_unspaced_scripts, context_windows,
                        count_open_speech=True, count_auto_note=True):
    """Choose the cuts for a book in its own language.

    Auto quotes are read here as they were before #2928, #3784 and #3803 so a saved book keeps the cuts it was saved with.
    Plans in NOTE_BUDGET_CUT_PLANS (#4588) also reserve the Auto quoted-words system prompt note (~119 tokens) on quoted
    Auto chunks and extend own-marks repeated-ending accounting to large (>30,000) and native plans, falling back to the
    unpadded layout if reserving them would refuse a book that main accepts. Older plan names keep their exact historical cuts."""
    binary_search = relocate_source_cuts in _BINARY_CUT_PLANS
    context_sized_plan = relocate_source_cuts in _CONTEXT_SIZED_PLANS
    small_target = chunk_size <= 30000
    saved_plan = get_saved_cut_plan(relocate_source_cuts, params=params)
    in_note_budget_plan = saved_plan in NOTE_BUDGET_CUT_PLANS
    check_short = small_target and saved_plan in (*SPEECH_CUT_PLANS, _INPUT_RANK_PLAN, CONTEXT_BINARY_RANK_CUT_PLAN)
    count_tail = (check_short or binary_search
                  or relocate_source_cuts in (TAIL_AUTO_CUT_PLAN, TAIL_RANK_CUT_PLAN))
    if relocate_source_cuts:
        params = replace(params, auto_quote_roles=get_auto_quote_policy(relocate_source_cuts))
    if context_sized_plan:
        params = replace(params, reasoning_allowance=get_initial_reasoning_allowance(params))
    if relocate_source_cuts in NATIVE_QUOTE_PLANS or relocate_source_cuts == NATIVE_CONTEXT_CUT_PLAN:
        relocate_source_cuts = False
    relocate = relocate_source_cuts and (params.quoted_must_be_spoken or params.unquoted_must_be_narrator)
    legacy = relocate_source_cuts == LEGACY_CUT_PLAN
    # Old small-target plans (relocated or native) were issued without context
    # sizing. Only versioned context-sized plans shrink <= 30,000 targets.
    size_to_context = params.context_length and (not small_target or context_sized_plan)
    if small_target and size_to_context:
        count_tail = True
    if not size_to_context and (not relocate or legacy):
        return split_into_chunk_records(source_text, max_size=chunk_size,
                                        relocate_source_cuts=relocate, legacy_spelling=legacy,
                                        allow_split=False, verify_relocated_seams=False), None
    size = chunk_size
    fresh = bool(relocate and not legacy and relocate_source_cuts != BOUNDED_CUT_PLAN)
    allow_split = bool(fresh and relocate_source_cuts != EXECUTION_CUT_PLAN)
    reserve_auto_note = (
        count_auto_note
        and in_note_budget_plan
        and get_segment_auto_quote_policy(params) is True
        and params.segmentation == "auto"
    )

    def get_budget_analysis(text, analysis):
        if analysis is None or not (grounded or check_short or in_note_budget_plan):
            return None
        # Only a chunk with at least two loose quote marks can hold a paired
        # quotation that triggers auto_quote_spans and the ~119-token note (#4588).
        if (reserve_auto_note and not analysis.get("auto_quote_spans")
                and len(list(islice(_LOOSE_MARK.finditer(text), 2))) == 2):
            return {**analysis, "auto_quote_spans": True}
        return analysis

    def fits_context(text, analysis=None, *, context_only=False):
        if not count_tail and not in_note_budget_plan and (not relocate or legacy):
            # Preserve the historical large-target plan used by older receipts.
            system_prompt, user_template = load_segment_prompts()
            system_prompt = apply_segment_gate_controls(params.segment_system_prompt or system_prompt, params)
            user_template = params.segment_user_prompt_template or user_template
        else:
            system_prompt, user_template = get_segment_request_prompts(
                params, chunk=text, quote_analysis=get_budget_analysis(text, analysis))
        output_tokens = resolve_completion_ceiling(len(text.split()), params, source_text=text,
                                                   count_unspaced_scripts=count_unspaced_scripts)
        if (fresh and params.request_output_ceiling is not None
                and params.request_output_ceiling < output_tokens + max(0, params.reasoning_allowance or 0)):
            return False
        user_prompt = get_segment_user_prompt(
            user_template.format(chunk=text), analysis if (count_tail or in_note_budget_plan) else None)
        if context_only:
            # Profile output overflow has its own refusal and suggested-size
            # path. Keep the chosen target when only that ceiling is exceeded.
            return does_request_fit_context(system_prompt, user_prompt,
                                            replace(params, hard_max_tokens=params.context_length),
                                            output_tokens, allow_retry_growth=True)
        return does_request_fit_context(system_prompt, user_prompt, params, output_tokens, allow_retry_growth=fresh)

    # Sealed layouts used the quote grammar of their issuing planner.
    rank_policy = _RANK_BOUNDARY_POLICIES.get(get_saved_cut_plan(relocate_source_cuts))
    mixed_siblings = is_scene_quote_policy(rank_policy)

    grounded = _is_grounded_quote_policy(get_segment_auto_quote_policy(params))
    # The fixed reading can miss an open speech in a book with its own marks.
    own_style = (
        get_segment_auto_quote_policy(params) is True
        and ((fresh and check_short) or in_note_budget_plan)
        and _get_own_style(source_text, params)
    )
    # A layout from before #4580 has an earlier plan name, and it keeps its cuts.
    speech_marks = (
        get_open_speech_marks(own_style)
        if own_style and (in_note_budget_plan or saved_plan in (*OPEN_SPEECH_CUT_PLANS, *_PREVIOUS_OPEN_SPEECH_CUT_PLANS)) and count_open_speech
        else None
    )

    def read_quotes(group, *, proposal=False, **context):
        # Replay the quote reading that set these budgets. Earlier planners also omitted bracket roles on proposed cuts.
        return iter_chunk_quote_analyses(
            group, auto_quote_roles=get_segment_auto_quote_policy(params), mixed_siblings=mixed_siblings,
            bracket_roles=params.bracket_roles if check_short or not proposal else None,
            earlier_reading=True, before_label_doubts=True, **context)

    def read_layout(records, chunks):
        read = read_quotes(chunks)
        if not own_style:
            return read
        continues = (record["continues_paragraph_from_previous"] for record in records)
        return _iter_with_endings(read, chunks, continues, marks=speech_marks)

    def fits_pass_one(text, analysis, *, context_only=False):
        regions, _ = quote_regions_decision(params.segmentation, text, analysis,
                                             params.quoted_must_be_spoken, params.unquoted_must_be_narrator,
                                             title_context=mixed_siblings, auto_quote_roles=params.auto_quote_roles,
                                             model_system=is_model_system_allowed(params))
        return regions is not None or fits_context(text, analysis, context_only=context_only)

    def fits_pieces(pieces, index, prior_text, last, paragraph_start=0):
        nonlocal cursor, depth, prior_analysis, last_mark, is_speech_open
        if params.segmentation == 'quotes':
            return True
        if count_tail:
            # Only accepted pieces advance the quote state. A rejected
            # proposal must leave the next candidate the same previous tail.
            def analyses(group, start, final):
                return read_quotes(
                    group, proposal=True, initial_depth=prior_analysis.get("final_depth", 0),
                    initial_outer_opener=prior_analysis.get("final_outer_opener"),
                    unverified_parent=prior_analysis.get("unverified_open_end", False),
                    previous_tail=prior_text(start - 1) if start else "", allow_open_end=not final)

            while cursor < index:
                piece = prior_text(cursor)
                prior_analysis = next(analyses([piece], cursor, False))
                # Count a mark once, even if several moves in this paragraph fail.
                if own_style and cursor >= paragraph_start and _LOOSE_MARK.search(piece):
                    last_mark = cursor
                if speech_marks:
                    is_speech_open = get_open_speech(piece, speech_marks, is_speech_open)[1]
                cursor += 1
            read = analyses(pieces, index, last)
            if own_style:
                read = _iter_with_endings(
                    read, pieces, [True] * len(pieces), prior_text(index - 1) if index else "",
                    last_mark >= paragraph_start, speech_marks, is_speech_open)
            return all(fits_pass_one(piece, analysis) for piece, analysis in zip(pieces, read, strict=True))
        if not grounded and all(fits_context(piece) for piece in pieces):
            return True
        if params.segmentation == 'llm':
            return False
        # Only finalized chunks advance this cursor. A rejected proposal can
        # be tried again at another sentence without changing quote depth.
        while cursor < index:
            depth = analyze_outer_quote_regions(prior_text(cursor), initial_depth=depth,
                                                allow_open_end=True, mixed_siblings=mixed_siblings,
                                                auto_quote_roles=get_segment_auto_quote_policy(params))['final_depth']
            cursor += 1
        piece_depth = depth
        for offset, piece in enumerate(pieces):
            is_last = last and offset + 1 == len(pieces)
            previous = pieces[offset - 1] if offset else prior_text(index - 1) if index else ""
            analysis = analyze_outer_quote_regions(
                piece, initial_depth=piece_depth, allow_open_end=not is_last, mixed_siblings=mixed_siblings,
                auto_quote_roles=get_segment_auto_quote_policy(params), previous_tail=previous,
                next_head=pieces[offset + 1] if offset + 1 < len(pieces) else "")
            if not fits_pass_one(piece, analysis):
                return False
            piece_depth = analysis['final_depth']
        return True

    def eval_layout(records):
        if not count_tail and (not fresh or params.segmentation == 'llm'):
            if in_note_budget_plan and own_style:
                chunks = [record["text"] for record in records]
                analyses = read_layout(records, chunks)
                return len(records) if all(
                    fits_context(text, analysis) for text, analysis in zip(chunks, analyses, strict=True)
                ) else None
            return len(records) if all(
                fits_context(record['text'], {} if in_note_budget_plan else None) for record in records
            ) else None
        if params.segmentation == 'quotes':
            return 0
        chunks = [record["text"] for record in records]
        analyses = read_layout(records, chunks)
        for text, analysis in zip(chunks, analyses, strict=True):
            if not fits_pass_one(text, analysis, context_only=small_target):
                return None
        return len(chunks)

    def fits_layout(records):
        return eval_layout(records) is not None

    cursor = depth = 0
    prior_analysis = {}
    last_mark = -1
    is_speech_open = False
    planned = {}

    def plan_for(target):
        nonlocal cursor, depth, prior_analysis, last_mark, is_speech_open
        cached = planned.get(target)
        if cached is not None:
            return cached
        cursor = depth = 0
        prior_analysis = {}
        last_mark = -1
        is_speech_open = False
        result = split_into_chunk_records(
            source_text, max_size=target, relocate_source_cuts=relocate, legacy_spelling=legacy,
            fits_relocated_chunk=fits_context if relocate_source_cuts == BOUNDED_CUT_PLAN else None,
            fits_relocated_group=fits_pieces if fresh else None,
            allow_split=allow_split,
            verify_relocated_seams=is_verified_split_plan(relocate_source_cuts),
            protect_abbreviated_ranks=relocate_source_cuts != VERIFIED_SPLIT_CUT_PLAN,
            rank_boundary_policy=rank_policy)
        planned[target] = result
        return result

    if binary_search and size_to_context:
        eval_cache = {}

        def eval_target(target):
            cached = eval_cache.get(target)
            if cached is not None:
                return cached
            records = plan_for(target)
            if params.segmentation == 'quotes':
                metrics = {
                    'records': records, 'pass1_ok': True, 'unresolved': 0,
                    'rescue_ok': True, 'rescue_cov': 0, 'step1_tot': 0,
                    'pass2_ok': True, 'chunks': None, 'analyses': None, 'entries': None,
                }
                eval_cache[target] = metrics
                return metrics
            chunks = [record["text"] for record in records]
            # Keep iter_chunk_quote_analyses lazy so failing layouts short-circuit
            # on the first oversized chunk instead of analyzing the whole book (L-E).
            seen_analyses = []

            def lazy_analyses():
                for analysis in read_layout(records, chunks):
                    seen_analyses.append(analysis)
                    yield analysis

            rescue_ok = True
            rescue_cov = 0
            step1_tot = 0

            def on_unresolved(index, chunk, analysis):
                nonlocal rescue_ok, rescue_cov, step1_tot
                if not fits_context(chunk, analysis, context_only=small_target):
                    return False
                step1_tot += len(chunk)
                segment_system, _ = get_segment_request_prompts(
                    params, chunk=chunk, quote_analysis=get_budget_analysis(chunk, analysis))
                has_rescue = False
                for user in _iter_layout_rescue_windows(chunks, index, segment_system, params, context_windows):
                    has_rescue = True
                    if rescue_ok and _get_rescue_request_budget(
                            chunk, len(segment_system), user, params,
                            saved_estimate=True, count_unspaced_scripts=count_unspaced_scripts) is None:
                        rescue_ok = False
                if has_rescue:
                    rescue_cov += len(chunk)
                return True

            # In Model-only mode, defer collecting predicted Pass 2 entries (which runs
            # validate_segment_quality per chunk) until exact Pass 2 verification is needed.
            # In Auto mode, quote_regions_decision already runs per chunk, so collect entries
            # now and reuse the forecast in _get_three_pass_quote_plan (L-E).
            collect_now = params.segmentation != 'llm'
            forecast = _forecast_quote_plan_entries(
                chunks, params, analyses=lazy_analyses(), title_context=mixed_siblings,
                on_unresolved=on_unresolved, collect_entries=collect_now)
            if forecast is None:
                metrics = {
                    'records': records, 'pass1_ok': False, 'unresolved': None,
                    'rescue_ok': False, 'rescue_cov': 0, 'step1_tot': 0,
                    'pass2_ok': False, 'chunks': None, 'analyses': None,
                    'entries': None, 'forecast': None,
                }
            else:
                metrics = {
                    'records': records, 'pass1_ok': True, 'unresolved': len(forecast[1]),
                    'rescue_ok': rescue_ok, 'rescue_cov': rescue_cov, 'step1_tot': step1_tot,
                    'pass2_ok': None, 'chunks': chunks, 'analyses': seen_analyses,
                    'entries': forecast[0] if collect_now else None,
                    'forecast': forecast if collect_now else None,
                }
            eval_cache[target] = metrics
            return metrics

        def get_pass2_ok(metrics):
            if metrics['pass2_ok'] is not None:
                return metrics['pass2_ok']
            entries = metrics['entries']
            if entries is None:
                forecast = _forecast_quote_plan_entries(
                    metrics['chunks'], params, analyses=metrics['analyses'],
                    title_context=mixed_siblings, collect_entries=True)
                entries = forecast[0]
                metrics['entries'] = entries
                metrics['forecast'] = forecast
            # Lower bound: uses default attribution settings (cast=None, narrator=None,
            # attribute_context_chars=0); preflight re-checks with the run's settings.
            ok = does_attribute_layout_fit(source_text, entries, params)
            metrics['pass2_ok'] = ok
            return ok

        def cached_plan_meta(metrics):
            if metrics is None or not mixed_siblings:
                return None
            analyses, forecast = metrics['analyses'], metrics.get('forecast')
            if analyses:
                # The cuts come from the earlier reading, and the run uses the current one.
                chunks = metrics['chunks']
                current = list(iter_chunk_quote_analyses(
                    chunks, auto_quote_roles=get_segment_auto_quote_policy(params), mixed_siblings=mixed_siblings,
                    bracket_roles=params.bracket_roles, style=params.quotation_style))
                if not all(map(is_same_quote_reading, chunks, analyses, current)):
                    analyses, forecast = current, None
            return {
                'analyses': analyses,
                'forecast': forecast,
                'auto_quote_roles': params.auto_quote_roles,
            }

        def passes_checks(metrics, check_rescue_preflight, min_rescue_share, *, check_pass2=True):
            if not metrics['pass1_ok']:
                return False
            if check_rescue_preflight and not metrics['rescue_ok']:
                return False
            if min_rescue_share is not None:
                req_cov, req_tot = min_rescue_share
                if metrics['step1_tot'] and metrics['rescue_cov'] * req_tot < req_cov * metrics['step1_tot']:
                    return False
            return get_pass2_ok(metrics) if check_pass2 else True

        top = eval_target(chunk_size)
        if top['pass1_ok'] and (small_target or (top['rescue_ok'] and get_pass2_ok(top))):
            return top['records'], cached_plan_meta(top)

        # Compute main's Pass-1 halving layout once so binary planning never
        # exceeds main's chunk count, Step 1 calls, or rescue coverage share
        # (M-A, M-C, Rule 9 parity).
        main_metrics = None
        main_size = chunk_size
        if top['pass1_ok']:
            main_metrics = top
        else:
            while main_size > 500:
                main_size = max(500, main_size // 2)
                cand = eval_target(main_size)
                if cand['pass1_ok']:
                    main_metrics = cand
                    break

        main_records = main_metrics['records'] if main_metrics is not None else None
        main_unresolved = main_metrics['unresolved'] if main_metrics is not None else None
        main_pass2_ok = None
        main_rescue_share = (
            (main_metrics['rescue_cov'], main_metrics['step1_tot'])
            if main_metrics is not None and main_metrics['step1_tot'] > 0
            else None
        )

        # Descend a fixed chunk_size-independent anchor ladder so settings above
        # the fitting ceiling share the same [low, high) bracket and converge.
        anchors = [a for a in (500, 1000, 2000, 4000, 8000, 16000, 30001) if a < chunk_size]
        anchor = 60000
        while anchor < chunk_size:
            anchors.append(anchor)
            anchor *= 2

        def search_binary(check_rescue_preflight, min_rescue_share, *, check_pass2=True):
            high = chunk_size
            low = None
            best_metrics = None
            best_size = None

            def consider(candidate_size, metrics):
                nonlocal best_metrics, best_size
                if (best_metrics is None
                        or (metrics['unresolved'], len(metrics['records']), -candidate_size)
                        < (best_metrics['unresolved'], len(best_metrics['records']), -best_size)):
                    best_metrics, best_size = metrics, candidate_size

            for candidate_size in reversed(anchors):
                m = eval_target(candidate_size)
                if passes_checks(m, check_rescue_preflight, min_rescue_share, check_pass2=check_pass2):
                    low = candidate_size
                    consider(low, m)
                    break
                high = candidate_size

            if low is not None:
                step = max(32, low // 32)
                source_len = len(source_text)
                while high - low > step:
                    if math.ceil(source_len / high) >= len(best_metrics['records']):
                        break
                    mid = (low + high) // 2
                    m = eval_target(mid)
                    if passes_checks(m, check_rescue_preflight, min_rescue_share, check_pass2=check_pass2):
                        low = mid
                        consider(mid, m)
                    else:
                        high = mid
            return best_metrics

        def find_best(check_rescue_preflight, min_rescue_share):
            # Fast path (L-E): search Pass 1 + rescue first and verify Pass 2 once
            # on the winning candidate; only re-search with per-step Pass 2 checks
            # when Pass 2 is actually the bottleneck.
            fast = search_binary(check_rescue_preflight, min_rescue_share, check_pass2=False)
            if fast is not None and get_pass2_ok(fast):
                return fast
            return search_binary(check_rescue_preflight, min_rescue_share, check_pass2=True)

        # Preserve main's rescue-preflight fit (L-B) and rescue-coverage share
        # (M-C) whenever main itself is admitted. Avoid evaluating main_pass2_ok
        # when the unconstrained search already produces a rescue-fitting winner (L-E).
        best_metrics = find_best(False, main_rescue_share)
        if main_metrics is not None and main_metrics['rescue_ok']:
            if best_metrics is None or not best_metrics['rescue_ok']:
                main_pass2_ok = get_pass2_ok(main_metrics)
                if main_pass2_ok:
                    best_metrics = find_best(True, main_rescue_share)
        if best_metrics is None and main_rescue_share is not None:
            if main_pass2_ok is None and main_metrics is not None:
                main_pass2_ok = get_pass2_ok(main_metrics)
            if not main_pass2_ok:
                best_metrics = find_best(False, None)

        best_records = best_metrics['records'] if best_metrics is not None else None
        best_unresolved = best_metrics['unresolved'] if best_metrics is not None else None
        if main_records is not None:
            if (best_records is None
                    or len(best_records) > len(main_records)
                    or best_unresolved > main_unresolved):
                if main_pass2_ok is None:
                    main_pass2_ok = get_pass2_ok(main_metrics)
                if main_pass2_ok:
                    return main_records, cached_plan_meta(main_metrics)
        if best_records is not None:
            return best_records, cached_plan_meta(best_metrics)
        if main_records is not None:
            return main_records, cached_plan_meta(main_metrics)
        raise TokenBudgetError("Pass-1 source plus prompt/output does not fit; use a capable endpoint or reduce the prompt.")

    while True:
        records = plan_for(size)
        if not size_to_context or fits_layout(records):
            return records, None
        if legacy:
            original = split_into_chunk_records(source_text, max_size=size)
            if original != records and all(fits_context(record['text']) for record in original):
                return original, None
        if size <= 500:
            raise TokenBudgetError("Pass-1 source plus prompt/output does not fit; use a capable endpoint or reduce the prompt.")
        size = max(500, size // 2)


def _has_quote_mark(chunk):
    return any(mark in chunk for mark in QUOTE_MARKS)


def get_source_quote_coverage(source_text, chunk_size):
    # Measure the source at the selected piece size. A relocation can change
    # how many requests contain the same quote marks.
    pieces = split_into_chunk_records(source_text, max_size=chunk_size)
    return {"chunks": len(pieces),
            "chunks_without_quote_marks": sum(not _has_quote_mark(piece["text"]) for piece in pieces)}


def get_quote_coverage_refusal(coverage, name):
    # The worst quote-marked PDNC book had 15% unmarked pieces. Refuse
    # strictly above half, preserving the original admission threshold.
    unmarked = coverage["chunks_without_quote_marks"]
    total = coverage["chunks"]
    if 2 * unmarked > total:
        return (f'Dialogue detection is set to "Quote marks only", but '
                f'{unmarked} of {total} pieces of {name} '
                'contain no quote marks - this book does not seem to mark its dialogue '
                'with quotes. Switch Dialogue detection to Auto (or Model only) for it.')
    return None


class SourceCutError(ValueError):
    """A sealed chunk boundary splits an attested name; the run must start over."""


def get_forecast_quote_entries(chunk, spans):
    """Estimate one row per outer utterance, retaining the intervening narration."""
    entries = []
    cursor = 0
    for start, end, role in spans:
        if role == "NARRATOR":
            continue
        # An unresolved role can become speech; budget its attribution and
        # direction. The model can choose narration or split a long utterance.
        narration = chunk[cursor:start].strip()
        if narration:
            entries.append({"type": "NARRATOR", "text": narration})
        entries.append({"type": "SPOKEN", "text": chunk[start + 1:end].strip()})
        cursor = end + 1
    if tail := chunk[cursor:].strip():
        entries.append({"type": "NARRATOR", "text": tail})
    return entries


def _forecast_quote_plan_entries(chunks, params, *, analyses=None, records=None,
                                 check_source_cuts=False, segmentation=None,
                                 title_context=True, on_unresolved=None,
                                 collect_entries=True):
    """Forecast Pass 2 entries and unresolved Step 1 chunks from a chunk layout."""
    segmentation = params.segmentation if segmentation is None else segmentation
    predicted_entries = []
    unresolved_analyses = {}
    chunks_without_quote_marks = 0
    evidence = ParagraphCutEvidence(records) if check_source_cuts and records is not None else None
    if analyses is None:
        analyses = iter_chunk_quote_analyses(
            chunks, auto_quote_roles=get_segment_auto_quote_policy(params),
            bracket_roles=params.bracket_roles, style=params.quotation_style)
    for index, (chunk, analysis) in enumerate(zip(chunks, analyses, strict=True)):
        if check_source_cuts and records is not None:
            cut = get_admitted_segment_cut(
                records, index, paragraph_evidence=evidence,
                quoted_must_be_spoken=params.quoted_must_be_spoken,
                unquoted_must_be_narrator=params.unquoted_must_be_narrator)
            if cut:
                raise SourceCutError(cut['message'])
        chunks_without_quote_marks += not _has_quote_mark(chunk)
        regions, _ = quote_regions_decision(
            segmentation, chunk, analysis,
            params.quoted_must_be_spoken, params.unquoted_must_be_narrator,
            title_context=title_context,
            auto_quote_roles=params.auto_quote_roles, model_system=is_model_system_allowed(params))
        if regions is None and not analysis.get("runs_on"):
            regions = _get_unasked_marks_split(chunk, analysis, params) or None
        if regions is None:
            if on_unresolved is not None and not on_unresolved(index, chunk, analysis):
                return None
            unresolved_analyses[index] = analysis
            if not collect_entries:
                continue
            asked, analysis = get_question_params(chunk, params, analysis)
            mode = segmentation if asked is params else asked.segmentation
            # Model-only mode still sends Pass 1. Where both gates enforce
            # the quote boundaries, size later passes with those source rows.
            # So does a chunk Auto could not verify: its marks still split it
            # the way the pre-#2690 rule did (#2735).
            if (mode == "auto" and analysis.get("auto_quote_unverified")
                    and analysis.get("unverified_quote_split") and params.quoted_must_be_spoken
                    and params.unquoted_must_be_narrator):
                # A crossed paragraph blocks certification even with roles off.
                # Keep the marks for sizing only. Pass 1 stays unresolved.
                regions = analysis["regions"] or None
            elif mode == "llm" or analysis.get("auto_quote_unverified"):
                regions, _ = quote_regions_decision(
                    "auto", chunk, analysis, params.quoted_must_be_spoken,
                    params.unquoted_must_be_narrator, auto_quote_roles=False)
            elif (_is_grounded_quote_policy(get_segment_auto_quote_policy(asked))
                  and (spans := analysis.get("auto_quote_spans"))):
                regions = get_forecast_quote_entries(chunk, spans)
        if not collect_entries:
            continue
        if regions is not None and params.bracket_roles:
            # Count the book's bracket choice in the forecast, as the run applies it (#2808).
            regions, _ = get_bracket_role_rows(chunk, regions, get_bracket_paragraphs(
                chunk, analysis, params.bracket_roles))
        predicted_entries.extend(regions if regions is not None else [{"type": "SPOKEN", "text": chunk}])
    return predicted_entries, unresolved_analyses, chunks_without_quote_marks


def iter_planned_attribute_requests(source_text, predicted_entries, params, *,
                                    cast=None, narrator=None, variant="default",
                                    texts=None, attribute_batch_size=BATCH_SIZE,
                                    attribute_context_chars=0, attribute_target_chars=0,
                                    speaker_traits=False, check_only=False):
    """Yield (system_prompt, user_prompt, output_tokens) for Pass 2 preflight,
    or check singleton admission when check_only=True (shared by preflight and planner)."""
    resolved = [get_deterministic_named_entry(entry, cast) for entry in predicted_entries]
    initial_names = build_roster((entry for entry in resolved if entry is not None), source_text)
    established = get_seeded_attribution_roster(initial_names, cast, narrator)
    estimated_roster = established
    narrator_indices = {index for index, entry in enumerate(resolved)
                        if entry is not None and (entry["speaker"] == "NARRATOR"
                                                  or is_bracket_system_row(entry))}
    estimated_names = 0
    attribute_batch_size = int(attribute_batch_size or BATCH_SIZE)
    context_chars = int(attribute_context_chars or 0)
    attribute_bounds = (get_entry_window_bounds(predicted_entries, attribute_batch_size, attribute_target_chars)
                        if attribute_target_chars else None)
    output_per_entry = 128 if speaker_traits else 24

    def build_planned_attribute(current, roster=None):
        contexts = get_missing_attribute_contexts(
            predicted_entries, [index for index, _ in current], attribute_batch_size, attribute_bounds)
        surround = build_window_surround(
            predicted_entries, [index for index, _ in current], context_chars)
        return get_attribute_sizing_request(
            [entry for _, entry in current], params,
            estimated_roster if roster is None else roster,
            contexts, surround, variant, texts, cast)

    if check_only:
        singleton_output = max(256, output_per_entry)
        exact_default_template = (
            variant in (None, "default")
            and not texts
            and not params.attribute_user_prompt_template
            and not params.user_prompt_template
        )
        n_entries = len(predicted_entries)
        text_jlen_cache = {}
        dict_jlen_cache = {}

        def get_text_jlen(idx):
            val = text_jlen_cache.get(idx)
            if val is None:
                e = predicted_entries[idx]
                val = (len(json.dumps(e["type"], ensure_ascii=False))
                       + len(json.dumps(e["text"], ensure_ascii=False)))
                text_jlen_cache[idx] = val
            return val

        def get_dict_jlen(idx):
            val = dict_jlen_cache.get(idx)
            if val is None:
                val = len(json.dumps(predicted_entries[idx], ensure_ascii=False))
                dict_jlen_cache[idx] = val
            return val

        best_candidate = None
        for indexed_batch in iter_unique_entry_batches(predicted_entries, attribute_batch_size, attribute_target_chars):
            if any(resolved[index] is None for index, _ in indexed_batch):
                pending = get_attribute_pending_entries(indexed_batch, resolved, narrator_indices, [])
                if not exact_default_template:
                    for index, entry in pending:
                        system_prompt, user_prompt = build_planned_attribute([(index, entry)], roster=estimated_roster)
                        if not does_request_fit_context(system_prompt, user_prompt, params, singleton_output,
                                                        allow_retry_growth=True):
                            raise TokenBudgetError("One attribute entry plus context/output does not fit; reduce extra context or use a capable endpoint.")
                else:
                    roster_len = len(", ".join(estimated_roster) or "(none yet)")
                    for index, entry in pending:
                        if attribute_bounds is None:
                            win_start = index // attribute_batch_size * attribute_batch_size
                            win_end = min(win_start + attribute_batch_size, n_entries)
                        else:
                            win_start, win_end = attribute_bounds[index]
                        score = get_text_jlen(index) + roster_len
                        if index - 1 >= win_start:
                            score += 22 + get_dict_jlen(index - 1)
                        if index + 1 < win_end:
                            score += 18 + get_dict_jlen(index + 1)
                        if context_chars:
                            surround = build_window_surround(predicted_entries, [index], context_chars)
                            if surround["before"]:
                                score += len(SURROUND_BEFORE_HEADER) + len(surround["before"]) + 3
                            if surround["after"]:
                                score += len(SURROUND_AFTER_HEADER) + len(surround["after"]) + 3
                        if best_candidate is None or score > best_candidate[0]:
                            best_candidate = (score, index, entry, estimated_roster)
                estimated_names += sum(resolved[index] is None for index, _ in pending)
                if estimated_names:
                    estimated_roster = [*established, "R" * min(4096, 32 * estimated_names)]
        if best_candidate is not None:
            _, index, entry, roster_snapshot = best_candidate
            system_prompt, user_prompt = build_planned_attribute([(index, entry)], roster=roster_snapshot)
            if not does_request_fit_context(system_prompt, user_prompt, params, singleton_output,
                                            allow_retry_growth=True):
                raise TokenBudgetError("One attribute entry plus context/output does not fit; reduce extra context or use a capable endpoint.")
        return

    for indexed_batch in iter_unique_entry_batches(predicted_entries, attribute_batch_size, attribute_target_chars):
        if any(resolved[index] is None for index, _ in indexed_batch):
            # The worker retains deterministic narration as evidence in an
            # attribution window. Use the seeded roster on the first request.
            pending = get_attribute_pending_entries(indexed_batch, resolved, narrator_indices, [])
            work = [pending]
            while work:
                current = work.pop(0)
                system_prompt, user_prompt = build_planned_attribute(current)
                output_tokens = max(256, output_per_entry * len(current))
                if not does_request_fit_context(system_prompt, user_prompt, params, output_tokens,
                                                allow_retry_growth=True):
                    if len(current) == 1:
                        raise TokenBudgetError("One attribute entry plus context/output does not fit; reduce extra context or use a capable endpoint.")
                    midpoint = len(current) // 2
                    work[0:0] = [current[:midpoint], current[midpoint:]]
                    continue
                yield system_prompt, user_prompt, output_tokens
            estimated_names += sum(resolved[index] is None for index, _ in pending)
            if estimated_names:
                estimated_roster = [*established, "R" * min(4096, 32 * estimated_names)]


def does_attribute_layout_fit(source_text, predicted_entries, params, **kwargs):
    """Return whether Pass 2 preflight admits every predicted attribution entry."""
    if not params.context_length and not params.max_input_tokens:
        return True
    try:
        for _ in iter_planned_attribute_requests(
                source_text, predicted_entries, params, check_only=True, **kwargs):
            pass
    except TokenBudgetError:
        return False
    return True


def get_seeded_attribution_roster(current, cast, narrator):
    names = list((cast or {}).get("names") or [])
    roster = names + [name for name in current if name not in names]
    if narrator and narrator not in roster:
        roster.insert(0, narrator)
    return roster


def is_valid_three_pass_segment_cursor(stage, chunks_done, chunk_count):
    """Segmentation can be partial only while the run is still in pass one."""
    return (type(chunks_done) is int and 0 <= chunks_done <= chunk_count
            and (stage in ('segment', 'segment_failed', 'segment_incomplete')
                 or chunks_done == chunk_count))


def validate_three_pass_checkpoint(data, chunk_count=None):
    """Validate persisted resume shapes and cursors before consuming state."""
    def require(condition, field):
        if not condition:
            raise ValueError(f"invalid {field}")

    def is_cursor(value, maximum=None):
        return (isinstance(value, int) and not isinstance(value, bool)
                and value >= 0 and (maximum is None or value <= maximum))

    require(isinstance(data, dict), "checkpoint")
    require(isinstance(data.get("stage"), str) and data["stage"] in {
        "segment", "segment_failed", "segment_incomplete", "attribute",
        "attribute_failed", "attribute_incomplete", "attribute_unavailable", "instruct",
        "instruct_failed", "instruct_unavailable", "done"}, "stage")
    require(is_cursor(data.get("chunks_done"), chunk_count), "chunks_done")
    if chunk_count is not None:
        require(is_valid_three_pass_segment_cursor(data['stage'], data['chunks_done'], chunk_count),
                'segmentation cursor for stage')
    segmented, named, annotated = (data.get(key) for key in ("segmented", "named", "annotated"))
    require(isinstance(segmented, list), "segmented")
    for index, entry in enumerate(segmented):
        require(isinstance(entry, dict) and isinstance(entry.get("type"), str)
                and entry["type"] in {"SPOKEN", "NARRATOR"}
                and isinstance(entry.get("text"), str), f"segmented[{index}]")
    require(isinstance(named, list) and len(named) <= len(segmented), "named length")
    for index, entry in enumerate(named):
        require(entry is None or (isinstance(entry, dict)
                and isinstance(entry.get("speaker"), str)
                and entry.get("text") == segmented[index]["text"]), f"named[{index}]")
    require(isinstance(annotated, list) and len(annotated) <= len(named), "annotated length")
    for index, entry in enumerate(annotated):
        require(entry is None or (isinstance(entry, dict) and isinstance(named[index], dict)
                and isinstance(entry.get("speaker"), str) and isinstance(entry.get("instruct"), str)
                and entry.get("text") == named[index]["text"]), f"annotated[{index}]")
    failures = data.get("diagnostic_failures", [])
    require(isinstance(failures, list), "diagnostic_failures")
    failed_chunks = []
    failed_chunk_set = set()
    for index, failure in enumerate(failures):
        require(isinstance(failure, dict) and isinstance(failure.get("pass"), str),
                f"diagnostic_failures[{index}]")
        if failure["pass"] == "segment":
            chunk = failure.get("chunk")
            require(is_cursor(chunk, data["chunks_done"]) and chunk > 0,
                    f"diagnostic_failures[{index}].chunk")
            require(chunk not in failed_chunk_set,
                    f"diagnostic_failures[{index}].chunk")
            failed_chunks.append(chunk)
            failed_chunk_set.add(chunk)
        elif failure["pass"] == "attribute" and "entry" in failure:
            require(is_cursor(failure["entry"]) and failure["entry"] < len(segmented),
                    f"diagnostic_failures[{index}].entry")
        elif failure["pass"] == "instruct" and "entry" in failure:
            require(is_cursor(failure["entry"]) and failure["entry"] < len(annotated),
                    f"diagnostic_failures[{index}].entry")
    require(data["stage"] != "segment_incomplete" or bool(failed_chunks),
            "segment_incomplete without segment diagnostic_failures")
    succeeded_chunks = data["chunks_done"] - len(failed_chunk_set)
    require(succeeded_chunks > 0 or not segmented, "segmented with zero succeeded chunks")
    require(len(segmented) >= succeeded_chunks, "segmented fewer rows than succeeded chunks")
    resolutions = data.get("resolutions", [])
    max_resolutions = data["chunks_done"] + (1 if data["stage"] == "segment_failed" else 0)
    require(isinstance(resolutions, list) and len(resolutions) <= max_resolutions
            and all(isinstance(value, str) for value in resolutions), "resolutions")
    if failed_chunks:
        require(all((label == "fail") == ((index + 1) in failed_chunk_set)
                    for index, label in enumerate(resolutions[:data["chunks_done"]])),
                "resolutions failed chunks")
    if len(resolutions) > data["chunks_done"]:
        require(resolutions[-1] == "fail", "resolutions failed tail")
    has_segment_chunk_counts = "segment_chunk_counts" in data
    segment_chunk_counts = data.get("segment_chunk_counts")
    if has_segment_chunk_counts:
        require(isinstance(segment_chunk_counts, list)
                and len(segment_chunk_counts) == data["chunks_done"]
                and all(is_cursor(value) for value in segment_chunk_counts)
                and sum(segment_chunk_counts) == len(segmented),
                "segment_chunk_counts")
        if failed_chunks:
            require(all((count == 0) == ((index + 1) in failed_chunk_set)
                        for index, count in enumerate(segment_chunk_counts)),
                    "segment_chunk_counts failed chunks")
    if "step1_reading" in data:
        step1_reading = data.get("step1_reading")
        if isinstance(step1_reading, str):
            require(step1_reading in STEP1_READING_POLICIES, "step1_reading")
            require(not failed_chunks, "step1_reading failed chunks")
        else:
            require(
                isinstance(step1_reading, list)
                and len(step1_reading) == data["chunks_done"]
                and all(
                    value is None or (isinstance(value, str) and value in STEP1_READING_POLICIES)
                    for value in step1_reading
                ),
                "step1_reading",
            )
            if failed_chunks:
                require(
                    all(step1_reading[chunk - 1] is None for chunk in failed_chunk_set),
                    "step1_reading failed chunks",
                )
    saved_allowance = data.get("reasoning_allowance")
    if saved_allowance is not None:
        require(is_cursor(saved_allowance), "reasoning_allowance")
    elapsed = data.get("elapsed_s", {})
    require(isinstance(elapsed, dict) and all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and (isinstance(value, int) or math.isfinite(value))
        and value >= 0 for value in elapsed.values()), "elapsed_s")
    for field in ("failed", "model_binding"):
        require(data.get(field) is None or isinstance(data[field], dict), field)
    resume = data.get("diagnostic_segment_resume")
    if resume is not None:
        require(isinstance(resume, dict), "diagnostic_segment_resume")
        require(is_cursor(resume.get("chunks_done"), data["chunks_done"])
                and is_cursor(resume.get("segmented_entries"), len(segmented)),
                "diagnostic_segment_resume cursors")
        require(failed_chunks and min(failed_chunks) == resume["chunks_done"] + 1,
                "diagnostic_segment_resume first failed chunk")
        resume_chunks = resume["chunks_done"]
        resume_entries = resume["segmented_entries"]
        if segment_chunk_counts is not None:
            require(resume_entries == sum(segment_chunk_counts[:resume_chunks]),
                    "diagnostic_segment_resume segmented_entries")
        else:
            succeeded_after = data["chunks_done"] - resume_chunks - len(failed_chunk_set)
            require((resume_chunks > 0 or resume_entries == 0)
                    and (succeeded_after > 0 or resume_entries == len(segmented))
                    and resume_chunks <= resume_entries <= len(segmented) - succeeded_after,
                    "diagnostic_segment_resume segmented_entries")


def get_receipt_checkpoint_fingerprint(receipt):
    """Expected native checkpoint identity for the admitted model pair."""
    fingerprint = dict(receipt['fingerprint'])
    secondary = receipt['spec'].get('secondary_model')
    if secondary is not None:
        fingerprint['model_binding'] = {
            'primary_model': receipt['spec']['model_name'],
            'failover_model': secondary.strip(), 'failover_used': False,
        }
    return fingerprint


def get_initial_three_pass_artifacts(receipt):
    """Native zero-progress recovery for a durably admitted Start Over."""
    fingerprint = get_receipt_checkpoint_fingerprint(receipt)
    checkpoint = {
        'fingerprint': fingerprint, 'stage': 'segment', 'chunks_done': 0,
        CHECKPOINT_DIGEST: get_checkpoint_spec_digest(receipt),
        'segmented': [], 'named': [], 'annotated': [], 'resolutions': [],
        'pass2_keep_scope': receipt['spec']['keep_scope'],
    }
    # The worker can checkpoint its first unit before writing a manifest.
    # This admission marker makes no claim about the worker's progress.
    manifest = {
        'fingerprint': fingerprint, 'run_id': receipt['run_id'], 'status': 'incomplete',
        'chunks': [],
    }
    return checkpoint, manifest


def is_checkpoint_bound_to_spec(checkpoint, receipt, manifest=None):
    """Accept modern progress only with its complete binding or an old empty seed."""
    if receipt is None:
        return CHECKPOINT_DIGEST not in checkpoint
    if CHECKPOINT_DIGEST in checkpoint:
        return checkpoint[CHECKPOINT_DIGEST] == get_checkpoint_spec_digest(receipt)
    legacy_checkpoint = receipt.get('legacy_checkpoint_sha256')
    if legacy_checkpoint is not None:
        from three_pass_run_spec import spec_digest
        return (manifest is not None
                and spec_digest(manifest) == receipt.get('prior_manifest_sha256')
                and spec_digest(checkpoint) == legacy_checkpoint)
    seed, marker = get_initial_three_pass_artifacts(receipt)
    del seed[CHECKPOINT_DIGEST]
    # Before binding was added, only the exact transactional seed proves no
    # earlier execution needs to be trusted. Its marker names this attempt.
    return checkpoint == seed and manifest == marker
