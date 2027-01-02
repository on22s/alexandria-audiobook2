"""Request preflight, planned call counts, capacity, and sample inspection.

Layer 7 of the three_pass_generate split (#4261); depends on layers 1-6.
"""

from script_recovery_facts import three_pass_manifest_path
import math
from dataclasses import replace
from generate_script import LLMGenParams, split_failed_chunk
from bracket_roles import is_model_system_allowed
from narrator_prompt import normalize_narrator_name
from sara_pov_context import (
    get_pov_cuts, get_pov_sections, get_row_narrators, iter_pov_batches, split_rows_at_pov_cuts,
)
from language_prompt_packs import PROMPT_LANGUAGE_KEY
from quotation_style import QUOTATION_STYLE_KEY
from lmstudio_settings import TokenBudgetError
from json_metadata import safe_load_json
from utils import is_nonverbal_text

from sylphiette_three_pass_settings import (
    BATCH_SIZE,
    copy_run_params,
    get_book_language_params,
    get_initial_reasoning_allowance,
    is_three_pass_context_required,
    resolve_completion_ceiling,
    resolve_hard_max_tokens,
    validate_instruct_context_chars,
)
from sylphiette_cast_context import (
    build_instruct_surround,
    get_missing_entry_contexts,
    iter_unique_entry_batches,
)
from sylphiette_segment_step import (
    _iter_planned_rescue_requests,
    does_request_fit_context,
    get_auto_quote_policy,
    get_context_rescue_windows,
    get_question_params,
    get_segment_request_prompts,
    get_segment_user_prompt,
    get_split_part_analyses,
    quote_regions_decision,
    should_presplit_segment_chunk,
)
from sylphiette_annotate_steps import (
    build_instruct_request,
    get_deterministic_named_entry,
    validate_attribution_vote_settings,
)
from sylphiette_segment_cut_plan import (
    SourceCutError,
    _CONTEXT_SIZED_PLANS,
    _forecast_quote_plan_entries,
    _get_segment_chunk_plan,
    get_source_quote_coverage,
    is_verified_split_plan,
    iter_planned_attribute_requests,
)
from sylphiette_three_pass_checkpoint import (
    _verify_unmarked_checkpoint_layout,
    get_attribution_prompt_params,
    get_interrupted_checkpoint_cut,
)


def planned_calls_from_preflight(report):
    """{step: predicted model calls} from build_three_pass_request_preflight's
    request list - one entry per predicted call, context-rescue retries not
    counted (they are the exception, not the plan)."""
    counts = {1: 0, 2: 0, 3: 0}
    for request in report["requests"]:
        step = {"segment": 1, "attribute": 2, "instruct": 3}.get(request["stage"])
        if step:
            counts[step] += 1
    return counts


def _get_planning_context_windows(settings, context_windows=None):
    """Resolve configured rescue windows from an explicit argument or settings dict."""
    if context_windows is not None:
        return context_windows
    if settings:
        if settings.get("context_windows") is not None:
            return settings["context_windows"]
        if settings.get("context_rescue_windows") is not None:
            return settings["context_rescue_windows"]
    return None


def _get_three_pass_quote_plan(source_text, settings, params, *, interrupted_checkpoint=None,
                               check_source_cuts=False, context_windows=None):
    """Predict entries once using the execution quote-boundary policy."""
    chunk_size = settings["chunk_size"]
    plan = settings.get("relocate_source_cuts", True)
    params = replace(params, auto_quote_roles=get_auto_quote_policy(plan))
    context_windows = _get_planning_context_windows(settings, context_windows)
    records, plan_meta = _get_segment_chunk_plan(
        source_text, chunk_size, params, relocate_source_cuts=plan,
        count_unspaced_scripts=settings.get("count_unspaced_scripts", True),
        context_windows=context_windows)
    if interrupted_checkpoint is not None:
        if not plan:
            _verify_unmarked_checkpoint_layout(
                source_text, chunk_size, params, records, interrupted_checkpoint,
                count_unspaced_scripts=settings.get("count_unspaced_scripts", True),
                context_windows=context_windows)
        cut = get_interrupted_checkpoint_cut(records, interrupted_checkpoint, vars(params), sizing_only=True)
        if cut:
            raise SourceCutError(cut['message'])
    chunks = [record["text"] for record in records]
    segmentation = settings["segmentation"]
    can_reuse_meta = (
        plan_meta is not None
        and not check_source_cuts
        and segmentation == params.segmentation
        and plan_meta.get('auto_quote_roles') == params.auto_quote_roles
    )
    if can_reuse_meta and plan_meta.get('forecast') is not None:
        predicted_entries, unresolved_analyses, chunks_without_quote_marks = plan_meta['forecast']
    else:
        cached_analyses = plan_meta.get('analyses') if can_reuse_meta else None
        predicted_entries, unresolved_analyses, chunks_without_quote_marks = _forecast_quote_plan_entries(
            chunks, params, analyses=cached_analyses, records=records,
            check_source_cuts=check_source_cuts, segmentation=segmentation)
    if settings.get("pov_map"):
        sections = get_pov_sections(settings["pov_map"], source_text)
        cuts = get_pov_cuts(sections, settings.get("first_person_narrator"), len(source_text))
        predicted_entries = split_rows_at_pov_cuts(predicted_entries, source_text, cuts)
    return chunks, predicted_entries, unresolved_analyses, chunks_without_quote_marks


def get_three_pass_planning_entries(source_text, settings, params, *, interrupted_checkpoint=None,
                                    check_source_cuts=False, context_windows=None):
    chunks, entries, unresolved, unmarked = _get_three_pass_quote_plan(
        source_text, settings, params, interrupted_checkpoint=interrupted_checkpoint,
        check_source_cuts=check_source_cuts,
        context_windows=_get_planning_context_windows(settings, context_windows))
    return chunks, entries, [chunks[i] for i in unresolved], unmarked


def get_three_pass_planned_calls(source_text, settings, params, *, check_source_cuts=False,
                                 context_windows=None):
    """Count predicted calls without formatting request prompts or token reports."""
    validate_attribution_vote_settings(settings.get("attribution_votes", 1),
                                       settings.get("vote_temperature", 0.3))
    resolved_windows = _get_planning_context_windows(settings, context_windows)
    if (settings.get("attribute_target_chars") or settings.get("instruct_target_chars")
            or is_three_pass_context_required(settings["chunk_size"], settings.get("attribute_context_chars", 0))
            or settings.get("instruct_context_chars", 0)):
        return planned_calls_from_preflight(build_three_pass_request_preflight(
            source_text, settings, params.context_length or 0, 1,
            context_windows=resolved_windows, params=params, check_source_cuts=check_source_cuts))
    _, predicted, unresolved, _ = get_three_pass_planning_entries(
        source_text, settings, params, check_source_cuts=check_source_cuts,
        context_windows=resolved_windows)
    batch_size = int(settings.get("attribute_batch_size") or BATCH_SIZE)
    sections = get_pov_sections(settings.get("pov_map"), source_text)
    row_narrators = (get_row_narrators(predicted, source_text, sections, settings.get("first_person_narrator"))
                     if sections else None)
    attribute_calls = sum(
        any(get_deterministic_named_entry(entry, settings.get("cast")) is None for _, entry in batch)
        for batch in iter_pov_batches(
            iter_unique_entry_batches(predicted, batch_size, settings.get("attribute_target_chars", 0)), row_narrators))
    named = [{"speaker": ("UNKNOWN" if entry.get("type") == "SPOKEN" else "NARRATOR"),
              "text": entry["text"]} for entry in predicted]
    return {1: len(unresolved),
            2: attribute_calls * settings.get("attribution_votes", 1),
            3: sum(any(not is_nonverbal_text(entry["text"]) for _, entry in batch)
                   for batch in iter_unique_entry_batches(
                       named, target_chars=settings.get("instruct_target_chars", 0)))}


def build_three_pass_request_preflight(source_text, settings, context_length,
                                       parallel, context_windows=None,
                                       reserve=512, params=None, *, interrupted_checkpoint=None,
                                       check_source_cuts=False):
    """Estimate the real three-pass prompt shapes for context-slot planning."""
    context_windows = get_context_rescue_windows(_get_planning_context_windows(settings, context_windows))
    validate_attribution_vote_settings(settings.get("attribution_votes", 1),
                                       settings.get("vote_temperature", 0.3))
    chunk_size = settings["chunk_size"]
    from llm_request_budget import get_request_limits
    limits = get_request_limits({"context_length": settings.get("profile_context_length"),
                                 "max_input_tokens": settings.get("max_input_tokens"),
                                 "max_output_tokens": settings.get("profile_output_ceiling")}, context_length)
    context_length = limits["context_length"]
    worker_prompts_resolved = params is not None
    params = params or LLMGenParams(
        cast_aliases=settings.get("cast_aliases", False),
        cast_alias_groups=(settings.get("cast") or {}).get("alias_groups"),
        literal_source_preserving=settings.get("literal_source_preserving", False),
        max_tokens=settings["max_tokens"], context_length=context_length,
        max_input_tokens=limits["max_input_tokens"],
        hard_max_tokens=limits["max_output_tokens"] or resolve_hard_max_tokens(settings["max_tokens"]),
        segment_output_ratio=settings["segment_output_ratio"],
        segmentation=settings["segmentation"],
        quoted_must_be_spoken=settings.get("quoted_must_be_spoken", True),
        unquoted_must_be_narrator=settings.get("unquoted_must_be_narrator", True),
        segment_system_prompt=settings.get("segment_system_prompt"),
        segment_user_prompt_template=settings.get("segment_user_prompt_template"),
        instruct_system_prompt=settings.get("instruct_system_prompt"),
        instruct_user_prompt_template=settings.get("instruct_user_prompt_template"),
        pass1_format=settings.get("pass1_format", "ordinary"),
        delivery_direction=settings.get("delivery_direction", "off"),
        compact_system_prompt=settings.get("compact_system_prompt"),
        compact_user_prompt_template=settings.get("compact_user_prompt_template"),
        reasoning_effort=settings.get("reasoning_effort"),
        reasoning_allowance=settings.get("reasoning_allowance", 0),
        bracket_roles=settings.get("bracket_roles"), model_system=is_model_system_allowed(settings),
        quotation_style=settings.get(QUOTATION_STYLE_KEY),
        prompt_language=settings.get(PROMPT_LANGUAGE_KEY, "off"))
    params = get_book_language_params(params, source_text)
    if "relocate_source_cuts" in settings:
        params = replace(params, auto_quote_roles=get_auto_quote_policy(settings["relocate_source_cuts"]))
    instruct_context_chars = settings.get("instruct_context_chars", 0)
    validate_instruct_context_chars(instruct_context_chars, params)
    chunks, predicted_entries, unresolved_analyses, chunks_without_quote_marks = (
        _get_three_pass_quote_plan(source_text, settings, params,
                                        interrupted_checkpoint=interrupted_checkpoint,
                                        check_source_cuts=check_source_cuts,
                                        context_windows=context_windows))
    layout_params = params
    allowance = get_initial_reasoning_allowance(params, interrupted_checkpoint)
    params = copy_run_params(params, reasoning_allowance=allowance)

    segmentation_report = {
        "mode": settings["segmentation"], "chunks": len(chunks),
        "quote_presegmented": len(chunks) - len(unresolved_analyses),
        "llm_chunks": len(unresolved_analyses),
        "chunks_without_quote_marks": chunks_without_quote_marks}
    if settings["segmentation"] == "quotes" and is_verified_split_plan(settings.get("relocate_source_cuts", True)):
        segmentation_report["quote_coverage"] = get_source_quote_coverage(source_text, chunk_size)

    requests = []

    def add_request(stage, system_prompt, user_prompt, completion_tokens):
        prompt_tokens = math.ceil((len(system_prompt) + len(user_prompt)) / 3)
        completion_tokens = int(completion_tokens) + allowance
        total = prompt_tokens + completion_tokens + reserve
        if params.max_input_tokens and prompt_tokens > params.max_input_tokens:
            raise TokenBudgetError(f"{stage} prompt estimate ({prompt_tokens}) exceeds the input ceiling ({params.max_input_tokens}). Reduce the source/context target or adjust the profile input ceiling.")
        requests.append({"stage": stage, "prompt_tokens": prompt_tokens,
                         "predicted_completion_tokens": int(completion_tokens),
                         "predicted_total_tokens": total})

    def add_indexed_requests(stage, indexed, build_request, output_per_entry, target_chars, votes=1):
        work = [indexed]
        while work:
            current = work.pop(0)
            system_prompt, user_prompt = build_request(current)
            output_tokens = max(256, output_per_entry * len(current))
            if not does_request_fit_context(system_prompt, user_prompt, params, output_tokens,
                                            allow_retry_growth=stage == "attribute"):
                if len(current) == 1:
                    raise TokenBudgetError(f"One {stage} entry plus context/output does not fit; reduce extra context or use a capable endpoint.")
                midpoint = len(current) // 2
                work[0:0] = [current[:midpoint], current[midpoint:]]
                continue
            for _ in range(votes):
                add_request(stage, system_prompt, user_prompt, output_tokens)

    # Pass 1 re-emits the chunk verbatim, so its output grows with the chunk.
    # The run's escalation ceiling is the most it can ever ask for; a chunk
    # whose predicted output exceeds it cannot succeed at any retry, and the
    # caller should refuse the run rather than let it fail chunk by chunk.
    output_ceiling = params.hard_max_tokens
    segment_chunks = []

    def add_segment_requests(chunk, analysis, top_index=None, lexical_reading=None, cur_params=None):
        active = params if cur_params is None else cur_params
        asked, reading = get_question_params(chunk, active, analysis)
        completion = min(
            int(settings["max_tokens"]),
            resolve_completion_ceiling(
                max(1, len(chunk.split())), asked, source_text=chunk))
        compact_pair = None
        if asked.pass1_format == "compact":
            from compact_pass1 import build_compact_prompt, get_compact_units, COMPACT_MAX_TOKENS
            units, _ = get_compact_units(chunk, reading)
            compact_system, compact_user = build_compact_prompt(
                units, asked.compact_system_prompt, asked.compact_user_prompt_template,
                chunk=chunk, quote_analysis=reading, params=asked)
            compact_pair = (
                compact_system,
                get_segment_user_prompt(compact_user, reading),
                min(completion, COMPACT_MAX_TOKENS),
            )
        segment_system, segment_template = get_segment_request_prompts(asked, chunk=chunk, quote_analysis=reading)
        segment_user = get_segment_user_prompt(segment_template.format(chunk=chunk), reading)
        ordinary_prompt = math.ceil((len(segment_system) + len(segment_user)) / 3)
        exceeds_input = bool(
            asked.max_input_tokens and (
                ordinary_prompt > asked.max_input_tokens
                or (compact_pair is not None
                    and math.ceil((len(compact_pair[0]) + len(compact_pair[1])) / 3) > asked.max_input_tokens)
            )
        )
        presplit_params, presplit_analysis = lexical_reading or (active, analysis)
        needs_split = exceeds_input or should_presplit_segment_chunk(
            chunk, reading, asked, run_analysis=presplit_analysis, run_params=presplit_params)
        if needs_split:
            parts = split_failed_chunk(chunk)
            if parts and all(len(part) < len(chunk) for part in parts):
                _, part_analyses = get_split_part_analyses(chunk, parts, reading, asked)
                lexical, lexical_analysis = lexical_reading or (active, analysis)
                lexical_parts = (
                    [(lexical, part_read) for part_read in get_split_part_analyses(chunk, parts, lexical_analysis, lexical)[1]]
                    if lexical is not asked else [None] * len(parts)
                )
                for part, part_analysis, lexical_part in zip(parts, part_analyses, lexical_parts, strict=True):
                    if asked.segmentation != "llm":
                        decided, _ = quote_regions_decision(
                            asked.segmentation, part, part_analysis,
                            asked.quoted_must_be_spoken, asked.unquoted_must_be_narrator,
                            auto_quote_roles=asked.auto_quote_roles,
                            model_system=is_model_system_allowed(asked))
                        if decided is None and lexical_part is not None:
                            decided, _ = quote_regions_decision(
                                lexical_part[0].segmentation, part, lexical_part[1],
                                lexical_part[0].quoted_must_be_spoken, lexical_part[0].unquoted_must_be_narrator,
                                auto_quote_roles=lexical_part[0].auto_quote_roles,
                                model_system=is_model_system_allowed(lexical_part[0]))
                        if decided is not None:
                            continue
                    add_segment_requests(part, part_analysis, top_index=None, lexical_reading=lexical_part, cur_params=asked)
                return
        segment_chunks.append(chunk)
        if compact_pair is not None:
            add_request("segment_compact", compact_pair[0], compact_pair[1], compact_pair[2])
        # The ordinary request remains a possible fallback after rejected labels.
        add_request("segment", segment_system, segment_user, completion)
        if top_index is not None:
            requests.extend(_iter_planned_rescue_requests(
                chunks, top_index, segment_system, params, context_windows, reserve=reserve))

    for index, analysis in unresolved_analyses.items():
        add_segment_requests(chunks[index], analysis, top_index=index)
    # A layout saved before #3433 is checked on the estimate that planned it,
    # as main admitted it. Every chunk counts: sizing cannot know whether the
    # worker resumes the saved progress or starts the same layout again.
    largest_completion = get_largest_segment_completion(
        segment_chunks, params,
        count_unspaced_scripts=settings.get("count_unspaced_scripts", True))

    # Historical cuts were admitted before reasoning affected the Pass 2
    # and 3 forecasts. Check predicted entries on their original budget.
    # Resumed context-sized layouts already passed fresh admission with their
    # initial allowance; size predicted Pass 2 and 3 entries on that initial
    # allowance so a learned checkpoint allowance alone does not make coarse
    # pre-Pass-1 predictions refuse a valid resume. Report the full allowance
    # above and let the worker size real entries.
    plan = settings.get("relocate_source_cuts", True)
    saved_layout = settings.get("saved_layout") or interrupted_checkpoint is not None
    if saved_layout and plan is not True and plan not in _CONTEXT_SIZED_PLANS:
        params = layout_params
    elif interrupted_checkpoint is not None:
        params = copy_run_params(
            layout_params,
            reasoning_allowance=get_initial_reasoning_allowance(layout_params))

    variant = settings.get("attribute_prompt_variant") or "default"
    texts = settings.get("attribute_prompt_texts")
    narrator = normalize_narrator_name(settings.get("first_person_narrator"))
    if narrator and not worker_prompts_resolved:
        params, texts = get_attribution_prompt_params(params, variant, texts, narrator)
    if narrator and variant != "default" and not texts:
        texts = {"system": params.attribute_system_prompt}
    cast = settings.get("cast")
    attribute_batch_size = int(settings.get("attribute_batch_size") or BATCH_SIZE)
    context_chars = int(settings.get("attribute_context_chars") or 0)
    votes = settings.get("attribution_votes", 1)
    for system_prompt, user_prompt, output_tokens in iter_planned_attribute_requests(
            source_text, predicted_entries, params,
            cast=cast, narrator=narrator, variant=variant, texts=texts,
            attribute_batch_size=attribute_batch_size,
            attribute_context_chars=context_chars,
            attribute_target_chars=settings.get("attribute_target_chars", 0),
            speaker_traits=bool(settings.get("speaker_traits")), pov_map=settings.get("pov_map")):
        for _ in range(votes):
            add_request("attribute", system_prompt, user_prompt, output_tokens)

    named_entries = [{"speaker": ("UNKNOWN" if entry.get("type") == "SPOKEN"
                                   else "NARRATOR"),
                      "text": entry["text"]}
                     for entry in predicted_entries]
    def build_planned_instruct(current):
        contexts = get_missing_entry_contexts(
            named_entries, [index for index, _ in current])
        return build_instruct_request(
            [entry for _, entry in current], params, contexts,
            build_instruct_surround(named_entries, [index for index, _ in current], instruct_context_chars))

    for indexed_batch in iter_unique_entry_batches(named_entries, target_chars=settings.get("instruct_target_chars", 0)):
        # Runtime supplies default instructions for nonverbal entries without
        # sending them as targets. Keep them in named_entries for source context.
        pending = [(index, entry) for index, entry in indexed_batch
                   if not is_nonverbal_text(entry["text"])]
        if pending:
            add_indexed_requests("instruct", pending, build_planned_instruct, 48,
                                 settings.get("instruct_target_chars", 0))

    totals = sorted(request["predicted_total_tokens"] for request in requests)
    worst = totals[-1] if totals else 0
    p95 = totals[max(0, math.ceil(len(totals) * 0.95) - 1)] if totals else 0
    return get_three_pass_preflight_capacity({
        "chunk_count": len(chunks),
        "segmentation": segmentation_report,
        "worst_predicted_tokens": worst, "p95_predicted_tokens": p95,
        "average_predicted_tokens": (
            round(sum(totals) / len(totals), 1) if totals else 0),
        "output_ceiling": output_ceiling,
        "largest_predicted_completion": largest_completion,
        "exceeds_output_ceiling": largest_completion > output_ceiling,
        # the largest chunk size whose predicted output would fit, for the
        # refusal message; None when the current one already fits
        "suggested_chunk_size": (
            get_accepted_chunk_size(source_text, settings, layout_params, output_ceiling,
                                    [chunks[index] for index in unresolved_analyses],
                                    context_windows=context_windows)
            if largest_completion > output_ceiling else None),
        "requests": requests,
    }, context_length, parallel)


def get_largest_segment_completion(chunks, params, *, count_unspaced_scripts=True):
    """-> the largest Step 1 reply budget among these model-segmented chunks."""
    return max((resolve_completion_ceiling(max(1, len(chunk.split())), params, source_text=chunk,
                                           count_unspaced_scripts=count_unspaced_scripts)
                for chunk in chunks), default=0)


def get_accepted_chunk_size(source_text, settings, params, output_ceiling, open_chunks, *,
                            context_windows=None):
    """-> a chunk size whose fresh layout the output-ceiling check accepts.

    Chunk lengths do not scale with the setting (a context-sized layout is
    smaller than it, and cuts move to sentence ends), so each candidate is
    planned and checked again rather than scaled once (#3433). The search
    starts from the model-segmented chunks of the refused layout; 500 is the
    floor.
    """
    fresh = {**settings, "count_unspaced_scripts": True}
    resolved_windows = _get_planning_context_windows(settings, context_windows)
    if resolved_windows is not None:
        fresh["context_windows"] = resolved_windows
    size = settings["chunk_size"]
    while True:
        largest = get_largest_segment_completion(open_chunks, params)
        if largest <= output_ceiling:
            return size
        if size <= 500:
            return 500
        longest = max(len(chunk) for chunk in open_chunks)
        size = max(500, min(size - 100, 30000, int(longest * output_ceiling / largest) // 100 * 100))
        chunks, _, unresolved, _ = _get_three_pass_quote_plan(
            source_text, {**fresh, "chunk_size": size}, params)
        open_chunks = [chunks[index] for index in unresolved]


def get_three_pass_preflight_capacity(report, context_length, parallel):
    """Return a sizing report with the current context-slot capacity."""
    per_slot = int(context_length or 0) // max(1, int(parallel or 1))
    return {**report, "context_length": context_length, "parallel": parallel,
            "per_slot_context": per_slot,
            "predicted_fits": bool(per_slot and report["worst_predicted_tokens"] <= per_slot)}



def get_preflight_sample_info(label, index, output_path, planned_calls,
                              entries=None, error=None):
    """Read the sample's native failure evidence for the preflight receipt."""
    manifest = safe_load_json(three_pass_manifest_path(output_path), {})
    info = {"label": label, "chunk_index": index,
            "planned_calls": dict(planned_calls),
            "status": "failed" if error or manifest.get("status") in {
                "failed", "incomplete"} else "complete",
            "failure_codes": manifest.get("progress", {}).get("failure_codes", {})}
    if entries is not None:
        info["entries"] = len(entries)
    if error:
        info["error"] = error
    elif info["status"] == "failed":
        info["error"] = "The sample pipeline did not complete."
    for key in ("failed_pass", "failed_chunk"):
        if key in manifest:
            info[key] = manifest[key]
    return info
