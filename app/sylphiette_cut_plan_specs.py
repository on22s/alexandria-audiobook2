"""Step 1 cut plans, keyed by the exact names written to generation receipts."""

from dataclasses import dataclass, replace
from types import MappingProxyType

from pass_quality import (
    LEGACY_AUTO_QUOTE_ROLES,
    GROUNDED_AUTO_QUOTE_ROLES,
    ATTACHED_AUTO_QUOTE_ROLES,
    GOVERNING_AUTO_QUOTE_ROLES,
    CLAUSE_AUTO_QUOTE_ROLES,
    READING_AUTO_QUOTE_ROLES,
    BOUND_AUTO_QUOTE_ROLES,
    READER_EVENT_AUTO_QUOTE_ROLES,
    ADJACENT_AUTO_QUOTE_ROLES,
    REFERENCE_AUTO_QUOTE_ROLES,
    SCOPED_AUTO_QUOTE_ROLES,
    CONTEXT_AUTO_QUOTE_ROLES,
    DEVICE_AUTO_QUOTE_ROLES,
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
    EVENT_AUTO_QUOTE_ROLES,
    UTTERANCE_AUTO_QUOTE_ROLES,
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
NATIVE_CONTEXT_CUT_PLAN = 'context_original_cuts'

MIXED_QUOTE_CUT_PLAN = 'auto_quote_roles_bounded_splits'
GROUNDED_QUOTE_CUT_PLAN = 'grounded_quote_roles_bounded_splits'
ATTACHED_QUOTE_CUT_PLAN = 'attached_quote_roles_bounded_splits'
GOVERNING_QUOTE_CUT_PLAN = 'governing_quote_roles_bounded_splits'
CLAUSE_QUOTE_CUT_PLAN = 'clause_quote_roles_bounded_splits'
READING_QUOTE_CUT_PLAN = 'reading_quote_roles_bounded_splits'
BOUND_QUOTE_CUT_PLAN = 'bound_quote_roles_bounded_splits'
READER_EVENT_QUOTE_CUT_PLAN = 'reader_event_quote_roles_bounded_splits'
ADJACENT_QUOTE_CUT_PLAN = 'adjacent_clause_quote_roles_bounded_splits'
REFERENCE_QUOTE_CUT_PLAN = 'grounded_reference_quote_roles_bounded_splits'
SCOPED_QUOTE_CUT_PLAN = 'scoped_reference_quote_roles_bounded_splits'
CONTEXT_QUOTE_CUT_PLAN = 'context_reference_quote_roles_bounded_splits'
UTTERANCE_QUOTE_CUT_PLAN = 'utterance_source_quote_roles_bounded_splits'
DEVICE_QUOTE_CUT_PLAN = 'grounded_device_quote_roles_bounded_splits'
EVENT_QUOTE_CUT_PLAN = 'device_event_quote_roles_bounded_splits'
TIME_QUOTE_CUT_PLAN = 'event_time_quote_roles_bounded_splits'
ASSERTION_QUOTE_CUT_PLAN = 'assertion_time_quote_roles_bounded_splits'
MAIN_CLAUSE_QUOTE_CUT_PLAN = 'main_clause_quote_roles_bounded_splits'
ASIDE_SPAN_QUOTE_CUT_PLAN = 'aside_span_quote_roles_bounded_splits'
ORDERED_ASIDE_QUOTE_CUT_PLAN = 'ordered_aside_quote_roles_bounded_splits'
HOST_PREDICATE_QUOTE_CUT_PLAN = 'host_predicate_quote_roles_bounded_splits'
QUALIFIED_PREDICATE_QUOTE_CUT_PLAN = 'qualified_predicate_quote_roles_bounded_splits'
ATTACHED_QUALIFIER_QUOTE_CUT_PLAN = 'attached_qualifier_quote_roles_bounded_splits'
TIMED_QUALIFIER_QUOTE_CUT_PLAN = 'timed_qualifier_quote_roles_bounded_splits'
MATRIX_REPORT_QUOTE_CUT_PLAN = 'matrix_report_quote_roles_bounded_splits'
REPORT_SUBJECT_QUOTE_CUT_PLAN = 'report_subject_quote_roles_bounded_splits'
# #2625: report_subject_v1's grammar, accepted only where a dependency parse
# picks the same matrix report verb. The parser versions are saved beside it.
PREVIOUS_AUTO_CUT_PLAN = 'parse_agreement_quote_roles_bounded_splits'
SPEECH_AUTO_CUT_PLAN = 'speech_parse_agreement_quote_roles_bounded_splits'
OPEN_SPEECH_AUTO_CUT_PLAN = 'open_speech_parse_agreement_quote_roles_bounded_splits'
AUTO_QUOTE_CUT_PLAN = 'note_open_speech_parse_agreement_quote_roles_bounded_splits'
TAIL_AUTO_CUT_PLAN = 'tail_parse_agreement_quote_roles_bounded_splits'
BINARY_TAIL_AUTO_CUT_PLAN = 'binary_tail_parse_agreement_quote_roles_bounded_splits'
PREVIOUS_CONTEXT_AUTO_PLAN = 'context_binary_tail_parse_agreement_quote_roles_bounded_splits'
SPEECH_CONTEXT_AUTO_PLAN = 'speech_context_binary_tail_parse_agreement_quote_roles_bounded_splits'
OPEN_SPEECH_CONTEXT_AUTO_PLAN = 'open_speech_context_binary_tail_parse_agreement_quote_roles_bounded_splits'
CONTEXT_BINARY_AUTO_CUT_PLAN = 'note_open_speech_context_binary_tail_parse_agreement_quote_roles_bounded_splits'
# Native CLI without cut relocation still needs a durable segmentation policy.
GROUNDED_NATIVE_QUOTE_PLAN = 'grounded_quote_roles_original_cuts'
ATTACHED_NATIVE_QUOTE_PLAN = 'attached_quote_roles_original_cuts'
GOVERNING_NATIVE_QUOTE_PLAN = 'governing_quote_roles_original_cuts'
CLAUSE_NATIVE_QUOTE_PLAN = 'clause_quote_roles_original_cuts'
READING_NATIVE_QUOTE_PLAN = 'reading_quote_roles_original_cuts'
BOUND_NATIVE_QUOTE_PLAN = 'bound_quote_roles_original_cuts'
READER_EVENT_NATIVE_QUOTE_PLAN = 'reader_event_quote_roles_original_cuts'
ADJACENT_NATIVE_QUOTE_PLAN = 'adjacent_clause_quote_roles_original_cuts'
REFERENCE_NATIVE_QUOTE_PLAN = 'grounded_reference_quote_roles_original_cuts'
SCOPED_NATIVE_QUOTE_PLAN = 'scoped_reference_quote_roles_original_cuts'
CONTEXT_NATIVE_QUOTE_PLAN = 'context_reference_quote_roles_original_cuts'
UTTERANCE_NATIVE_QUOTE_PLAN = 'utterance_source_quote_roles_original_cuts'
DEVICE_NATIVE_QUOTE_PLAN = 'grounded_device_quote_roles_original_cuts'
EVENT_NATIVE_QUOTE_PLAN = 'device_event_quote_roles_original_cuts'
TIME_NATIVE_QUOTE_PLAN = 'event_time_quote_roles_original_cuts'
ASSERTION_NATIVE_QUOTE_PLAN = 'assertion_time_quote_roles_original_cuts'
MAIN_CLAUSE_NATIVE_QUOTE_PLAN = 'main_clause_quote_roles_original_cuts'
ASIDE_SPAN_NATIVE_QUOTE_PLAN = 'aside_span_quote_roles_original_cuts'
ORDERED_ASIDE_NATIVE_QUOTE_PLAN = 'ordered_aside_quote_roles_original_cuts'
HOST_PREDICATE_NATIVE_QUOTE_PLAN = 'host_predicate_quote_roles_original_cuts'
QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN = 'qualified_predicate_quote_roles_original_cuts'
ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN = 'attached_qualifier_quote_roles_original_cuts'
TIMED_QUALIFIER_NATIVE_QUOTE_PLAN = 'timed_qualifier_quote_roles_original_cuts'
MATRIX_REPORT_NATIVE_QUOTE_PLAN = 'matrix_report_quote_roles_original_cuts'
REPORT_SUBJECT_NATIVE_QUOTE_PLAN = 'report_subject_quote_roles_original_cuts'
PARSE_AGREEMENT_NATIVE_QUOTE_PLAN = 'parse_agreement_quote_roles_original_cuts'
PREVIOUS_NATIVE_AUTO_PLAN = 'context_parse_agreement_quote_roles_original_cuts'
SPEECH_NATIVE_AUTO_PLAN = 'speech_context_parse_agreement_quote_roles_original_cuts'
NATIVE_AUTO_QUOTE_PLAN = 'note_open_speech_context_parse_agreement_quote_roles_original_cuts'


@dataclass(frozen=True, slots=True, kw_only=True)
class CutPlanSpec:
    """Capabilities are fixed when a plan ships. Never infer them from a receipt's spelling."""

    auto_policy: bool | str = False
    counts_open_speech: bool = False
    counts_whole_request: bool = False  # Include the Auto note and large/native endings (#4588).
    binary_search: bool = False
    context_sized: bool = False
    native: bool = False
    rank_policy: str | None = None
    check_short: bool = False  # Count the actual request even for targets up to 30,000.
    counts_tail: bool = False  # The first tail plans predate binary search.


def _get_plan_specs():
    plain = CutPlanSpec()
    ranked = CutPlanSpec(rank_policy="event_phrase")
    auto = replace(ranked, auto_policy=True)
    speech = replace(auto, check_short=True)
    opened = replace(speech, counts_open_speech=True)
    current = replace(opened, counts_whole_request=True)
    native = CutPlanSpec(native=True, auto_policy=True)
    context = replace(native, context_sized=True)
    specs = {
        LEGACY_CUT_PLAN: plain,
        BOUNDED_CUT_PLAN: plain,
        EXECUTION_CUT_PLAN: plain,
        EXECUTION_SPLIT_CUT_PLAN: plain,
        VERIFIED_SPLIT_CUT_PLAN: plain,
        TITLE_AWARE_CUT_PLAN: plain,
        TERMINAL_RANK_CUT_PLAN: CutPlanSpec(rank_policy="legacy"),
        CONTEXTUAL_RANK_CUT_PLAN: CutPlanSpec(rank_policy="contextual"),
        APPOINTMENT_RANK_CUT_PLAN: CutPlanSpec(rank_policy="appointment"),
        CLAUSE_RANK_CUT_PLAN: CutPlanSpec(rank_policy="clause_v1"),
        PREDICATE_RANK_CUT_PLAN: CutPlanSpec(rank_policy="clause"),
        RANK_NAME_CUT_PLAN: CutPlanSpec(rank_policy="rank_name"),
        PROGRESSIVE_RANK_CUT_PLAN: CutPlanSpec(rank_policy="progressive"),
        GROUNDED_RANK_CUT_PLAN: CutPlanSpec(rank_policy="grounded"),
        CONFERRED_RANK_CUT_PLAN: CutPlanSpec(rank_policy="conferred"),
        RECIPIENT_RANK_CUT_PLAN: CutPlanSpec(rank_policy="recipient"),
        GOAL_RANK_CUT_PLAN: CutPlanSpec(rank_policy="goal"),
        ATTACHMENT_RANK_CUT_PLAN: CutPlanSpec(rank_policy="attachment"),
        FRONTED_PERSON_CUT_PLAN: CutPlanSpec(rank_policy="fronted_person"),
        DIRECTIONAL_RANK_CUT_PLAN: CutPlanSpec(rank_policy="directional"),
        HEADED_DATIVE_RANK_CUT_PLAN: CutPlanSpec(rank_policy="headed_dative"),
        COMPOUND_DATIVE_RANK_CUT_PLAN: CutPlanSpec(rank_policy="compound_dative"),
        POSSESSIVE_DATIVE_RANK_CUT_PLAN: CutPlanSpec(rank_policy="possessive_dative"),
        SCULPTURAL_RELIEF_RANK_CUT_PLAN: CutPlanSpec(rank_policy="sculptural_relief"),
        RELIEF_COMPLEMENT_RANK_CUT_PLAN: CutPlanSpec(rank_policy="relief_complement"),
        ATTACHED_ARTWORK_RANK_CUT_PLAN: CutPlanSpec(rank_policy="attached_artwork"),
        SPATIAL_RECIPIENT_RANK_CUT_PLAN: CutPlanSpec(rank_policy="spatial_recipient"),
        ROLE_CLAUSE_RANK_CUT_PLAN: CutPlanSpec(rank_policy="role_clause"),
        PLACEMENT_RANK_CUT_PLAN: CutPlanSpec(rank_policy="placement"),
        COMPLETE_PLACEMENT_RANK_CUT_PLAN: CutPlanSpec(rank_policy="complete_placement"),
        TIMED_PLACEMENT_RANK_CUT_PLAN: CutPlanSpec(rank_policy="timed_placement"),
        TEMPORAL_HEAD_RANK_CUT_PLAN: CutPlanSpec(rank_policy="temporal_head"),
        EVENT_PHRASE_RANK_CUT_PLAN: ranked,
        MIXED_QUOTE_CUT_PLAN: replace(ranked, auto_policy=LEGACY_AUTO_QUOTE_ROLES),
        TAIL_AUTO_CUT_PLAN: replace(auto, counts_tail=True),
        TAIL_RANK_CUT_PLAN: replace(ranked, counts_tail=True),
        BINARY_TAIL_AUTO_CUT_PLAN: replace(auto, binary_search=True),
        BINARY_TAIL_RANK_CUT_PLAN: replace(ranked, binary_search=True),
        AUTO_QUOTE_CUT_PLAN: current,
        CONTEXT_BINARY_AUTO_CUT_PLAN: replace(current, binary_search=True, context_sized=True),
        OPEN_SPEECH_AUTO_CUT_PLAN: opened,
        OPEN_SPEECH_CONTEXT_AUTO_PLAN: replace(opened, binary_search=True, context_sized=True),
        SPEECH_AUTO_CUT_PLAN: speech,
        SPEECH_CONTEXT_AUTO_PLAN: replace(speech, binary_search=True, context_sized=True),
        _INPUT_RANK_PLAN: replace(ranked, check_short=True),
        CONTEXT_BINARY_RANK_CUT_PLAN: replace(ranked, check_short=True, binary_search=True, context_sized=True),
        PREVIOUS_AUTO_CUT_PLAN: auto,
        PREVIOUS_CONTEXT_AUTO_PLAN: replace(auto, binary_search=True, context_sized=True),
        _PREVIOUS_CONTEXT_RANK_PLAN: replace(ranked, binary_search=True, context_sized=True),
        PREVIOUS_NATIVE_AUTO_PLAN: context,
    }
    # Each generation of the classifier shipped with both relocated and original cuts.
    for relocated, original, policy in (
        (GROUNDED_QUOTE_CUT_PLAN, GROUNDED_NATIVE_QUOTE_PLAN, GROUNDED_AUTO_QUOTE_ROLES),
        (ATTACHED_QUOTE_CUT_PLAN, ATTACHED_NATIVE_QUOTE_PLAN, ATTACHED_AUTO_QUOTE_ROLES),
        (GOVERNING_QUOTE_CUT_PLAN, GOVERNING_NATIVE_QUOTE_PLAN, GOVERNING_AUTO_QUOTE_ROLES),
        (CLAUSE_QUOTE_CUT_PLAN, CLAUSE_NATIVE_QUOTE_PLAN, CLAUSE_AUTO_QUOTE_ROLES),
        (READING_QUOTE_CUT_PLAN, READING_NATIVE_QUOTE_PLAN, READING_AUTO_QUOTE_ROLES),
        (BOUND_QUOTE_CUT_PLAN, BOUND_NATIVE_QUOTE_PLAN, BOUND_AUTO_QUOTE_ROLES),
        (READER_EVENT_QUOTE_CUT_PLAN, READER_EVENT_NATIVE_QUOTE_PLAN, READER_EVENT_AUTO_QUOTE_ROLES),
        (ADJACENT_QUOTE_CUT_PLAN, ADJACENT_NATIVE_QUOTE_PLAN, ADJACENT_AUTO_QUOTE_ROLES),
        (REFERENCE_QUOTE_CUT_PLAN, REFERENCE_NATIVE_QUOTE_PLAN, REFERENCE_AUTO_QUOTE_ROLES),
        (SCOPED_QUOTE_CUT_PLAN, SCOPED_NATIVE_QUOTE_PLAN, SCOPED_AUTO_QUOTE_ROLES),
        (CONTEXT_QUOTE_CUT_PLAN, CONTEXT_NATIVE_QUOTE_PLAN, CONTEXT_AUTO_QUOTE_ROLES),
        (UTTERANCE_QUOTE_CUT_PLAN, UTTERANCE_NATIVE_QUOTE_PLAN, UTTERANCE_AUTO_QUOTE_ROLES),
        (DEVICE_QUOTE_CUT_PLAN, DEVICE_NATIVE_QUOTE_PLAN, DEVICE_AUTO_QUOTE_ROLES),
        (EVENT_QUOTE_CUT_PLAN, EVENT_NATIVE_QUOTE_PLAN, EVENT_AUTO_QUOTE_ROLES),
        (TIME_QUOTE_CUT_PLAN, TIME_NATIVE_QUOTE_PLAN, TIME_AUTO_QUOTE_ROLES),
        (ASSERTION_QUOTE_CUT_PLAN, ASSERTION_NATIVE_QUOTE_PLAN, ASSERTION_AUTO_QUOTE_ROLES),
        (MAIN_CLAUSE_QUOTE_CUT_PLAN, MAIN_CLAUSE_NATIVE_QUOTE_PLAN, MAIN_CLAUSE_AUTO_QUOTE_ROLES),
        (ASIDE_SPAN_QUOTE_CUT_PLAN, ASIDE_SPAN_NATIVE_QUOTE_PLAN, ASIDE_SPAN_AUTO_QUOTE_ROLES),
        (ORDERED_ASIDE_QUOTE_CUT_PLAN, ORDERED_ASIDE_NATIVE_QUOTE_PLAN, ORDERED_ASIDE_AUTO_QUOTE_ROLES),
        (HOST_PREDICATE_QUOTE_CUT_PLAN, HOST_PREDICATE_NATIVE_QUOTE_PLAN, HOST_PREDICATE_AUTO_QUOTE_ROLES),
        (QUALIFIED_PREDICATE_QUOTE_CUT_PLAN, QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN, QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES),
        (ATTACHED_QUALIFIER_QUOTE_CUT_PLAN, ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN, ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES),
        (TIMED_QUALIFIER_QUOTE_CUT_PLAN, TIMED_QUALIFIER_NATIVE_QUOTE_PLAN, TIMED_QUALIFIER_AUTO_QUOTE_ROLES),
        (MATRIX_REPORT_QUOTE_CUT_PLAN, MATRIX_REPORT_NATIVE_QUOTE_PLAN, MATRIX_REPORT_AUTO_QUOTE_ROLES),
        (REPORT_SUBJECT_QUOTE_CUT_PLAN, REPORT_SUBJECT_NATIVE_QUOTE_PLAN, REPORT_SUBJECT_AUTO_QUOTE_ROLES),
    ):
        specs[relocated] = replace(ranked, auto_policy=policy)
        specs[original] = replace(native, auto_policy=policy)
    specs[PARSE_AGREEMENT_NATIVE_QUOTE_PLAN] = native
    specs[SPEECH_NATIVE_AUTO_PLAN] = replace(context, check_short=True)
    specs[NATIVE_AUTO_QUOTE_PLAN] = replace(
        context, check_short=True, counts_open_speech=True, counts_whole_request=True)
    specs[NATIVE_CONTEXT_CUT_PLAN] = CutPlanSpec(native=True, context_sized=True)
    return MappingProxyType(specs)


CUT_PLAN_SPECS = _get_plan_specs()
_NO_PLAN = CutPlanSpec()


def get_cut_plan_spec(saved_plan):
    """Look up a saved name. Legacy True and disabled flags have no extra capabilities."""
    return CUT_PLAN_SPECS[saved_plan] if isinstance(saved_plan, str) else _NO_PLAN


# Compatibility views for saved layouts, preflight and the generation facade.
NOTE_BUDGET_CUT_PLANS = tuple(name for name, spec in CUT_PLAN_SPECS.items() if spec.counts_whole_request)
OPEN_SPEECH_CUT_PLANS = tuple(name for name in NOTE_BUDGET_CUT_PLANS if not CUT_PLAN_SPECS[name].native)
_PREVIOUS_OPEN_SPEECH_CUT_PLANS = tuple(
    name for name, spec in CUT_PLAN_SPECS.items() if spec.counts_open_speech and not spec.counts_whole_request)
NATIVE_QUOTE_PLANS = tuple(name for name, spec in CUT_PLAN_SPECS.items() if spec.native and spec.auto_policy)
# Replay lists historically put the newest native context plans first.
NATIVE_CONTEXT_PLANS = tuple(name for name, spec in reversed(CUT_PLAN_SPECS.items()) if spec.native and spec.context_sized)
SPEECH_CUT_PLANS = (
    *(name for name, spec in CUT_PLAN_SPECS.items() if not spec.native and spec.auto_policy is True and spec.check_short),
    *(name for name in NATIVE_CONTEXT_PLANS if CUT_PLAN_SPECS[name].check_short),
)
_CONTEXT_BINARY_PLANS = tuple(name for name, spec in CUT_PLAN_SPECS.items() if spec.binary_search and spec.context_sized)
_BINARY_CUT_PLANS = tuple(name for name, spec in CUT_PLAN_SPECS.items() if spec.binary_search)
_CONTEXT_SIZED_PLANS = tuple(name for name, spec in CUT_PLAN_SPECS.items() if spec.context_sized)
_RANK_BOUNDARY_POLICIES = MappingProxyType(
    {name: spec.rank_policy for name, spec in CUT_PLAN_SPECS.items() if spec.rank_policy is not None})
_SAVED_CUT_PLANS = tuple(name for name, spec in CUT_PLAN_SPECS.items() if not spec.native and name != LEGACY_CUT_PLAN)
