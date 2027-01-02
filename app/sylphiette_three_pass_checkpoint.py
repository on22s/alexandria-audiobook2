"""Checkpoint fingerprinting, validation, persistence, and publication blockers.

Layer 6 of the three_pass_generate split (#4261); depends on layers 1-5.
"""

from json_depth import loads_bounded
from script_recovery_facts import three_pass_checkpoint_path, three_pass_manifest_path
from script_recovery_guard import (
    RECOVERY_CAST_INVALIDATED_DETAIL,
    SCRIPT_PATH_NAME,
    is_script_recovery_cast_invalidated,
)
import hashlib
import json
from generation_checkpoint_deltas import load_generation_delta_checkpoint
from run_spec_receipt import CHECKPOINT_DIGEST
import os
import re
from copy import deepcopy
from pathlib import Path
from llm_provider import get_run_fingerprint_identity
from bracket_roles import MODEL_SYSTEM_KEY, is_model_system_allowed
from default_prompts import load_segment_prompts, load_attribute_prompts, load_instruct_prompts
from narrator_prompt import add_narrator_prior, normalize_narrator_name, replace_narrator_prior
from sara_pov_context import get_pov_identity_fields
from pass_quality import (
    get_checkpoint_segment_cut,
    is_completed_prefix_matching,
    QUOTE_PRESEGMENTED_REPAIRED,
    QUOTE_PRESEGMENTED_CONTINUATION,
    QUOTE_FORCED,
)
import roxy_checkpoint_legacy
from roxy_quote_vocabulary import normalize_step1_reading
from language_prompt_packs import (
    PROMPT_LANGUAGE_KEY,
    PROMPT_LANGUAGE_PACK_KEY,
    append_step2_pack,
    get_language_pack,
    get_language_pack_fingerprint,
    resolve_active_language_pack,
)
from lmstudio_settings import TokenBudgetError
from json_metadata import safe_load_json
from utils import atomic_json_write, file_lock

from sylphiette_three_pass_settings import (
    BATCH_SIZE, copy_run_params, get_endpoint_case_parts, get_endpoint_identity, get_provider_body_identity,
)
from sylphiette_segment_step import (
    LEXICAL_QUOTE_CLASSIFIER_VERSION,
    NATIVE_AUTO_QUOTE_PLAN,
    get_missing_resolutions,
    get_segment_auto_quote_policy,
    get_step1_quote_resolutions,
    is_missing_resolutions,
)
from sylphiette_annotate_steps import (
    ATTRIBUTION_SCHEMA_POLICY,
    PASS2_KEEP_SCOPES,
    get_attribution_response_schema,
)
from sylphiette_segment_cut_plan import (
    _get_segment_chunk_plan,
    _is_sha256,
    get_checkpoint_display_name,
    get_fresh_native_cut_plan,
    get_initial_three_pass_artifacts,
    get_start_over_advice,
    is_checkpoint_bound_to_spec,
    validate_checkpoint_fingerprint,
    validate_three_pass_checkpoint,
)


def _verify_unmarked_checkpoint_layout(source_text, chunk_size, params, records, checkpoint, *,
                                       count_unspaced_scripts=True, context_windows=None):
    """Refuse an unmarked checkpoint whose saved work does not fit the legacy cut plan.

    A context-sized native checkpoint records `native_cut_plan` (or
    `auto_quote_policy`) outside `settings_sha256`. If that marker is lost,
    `get_source_cut_plan` falls back to the legacy unrelocated layout. Verify
    that the saved prefix (and any saved Step 1 failure text) actually matches
    the legacy chunks whenever a fresh native context layout would cut the text
    differently, rather than silently skipping or duplicating source words.
    """
    fresh_native = (NATIVE_AUTO_QUOTE_PLAN if get_segment_auto_quote_policy(params, True)
                    else get_fresh_native_cut_plan(chunk_size, params))
    if not fresh_native:
        return
    failed = checkpoint.get("failed")
    has_failed_segment = (checkpoint.get("stage") == "segment_failed"
                          and isinstance(failed, dict)
                          and failed.get("pass") == "segment")
    diagnostic_segments = [
        failure for failure in checkpoint.get("diagnostic_failures", [])
        if failure.get("pass") == "segment"]
    saved_failures = [*([failed] if has_failed_segment else ()), *diagnostic_segments]
    count = checkpoint["chunks_done"]
    segmented = checkpoint["segmented"]
    resolutions = checkpoint.get("resolutions")
    chunk_counts = checkpoint.get("segment_chunk_counts")
    step1_reading = checkpoint.get("step1_reading")
    if diagnostic_segments:
        resume = checkpoint.get("diagnostic_segment_resume") or {}
        count = resume.get("chunks_done", 0)
        segmented = segmented[:resume.get("segmented_entries", 0)]
        resolutions = resolutions[:count] if isinstance(resolutions, list) else resolutions
        chunk_counts = chunk_counts[:count] if isinstance(chunk_counts, list) else chunk_counts
        step1_reading = step1_reading[:count] if isinstance(step1_reading, list) else step1_reading
    if count == 0 and not saved_failures:
        return
    chunks = [record["text"] for record in records]
    try:
        fresh_records, _ = _get_segment_chunk_plan(
            source_text, chunk_size, params, relocate_source_cuts=fresh_native,
            count_unspaced_scripts=count_unspaced_scripts, context_windows=context_windows)
    except TokenBudgetError:
        fresh_records = None
    if fresh_records is not None and chunks == [record["text"] for record in fresh_records]:
        return
    for failure in saved_failures:
        if "chunks_total" in failure and failure["chunks_total"] != len(chunks):
            raise ValueError("Saved checkpoint does not match this cut plan; saved progress was preserved.")
        if "source" in failure:
            chunk_num = failure.get("chunk")
            if (type(chunk_num) is not int or not (1 <= chunk_num <= len(chunks))
                    or failure["source"] != chunks[chunk_num - 1]):
                raise ValueError("Saved checkpoint does not match this cut plan; saved progress was preserved.")
    if count == 0:
        return
    controls = vars(params)
    quote_resolutions = get_step1_quote_resolutions(chunks, controls, count)
    effective_resolutions = (get_missing_resolutions(quote_resolutions) if is_missing_resolutions(checkpoint)
                             else resolutions[:count] if isinstance(resolutions, list) else resolutions)
    if not is_completed_prefix_matching(
            segmented, chunks, count,
            auto_quote_roles=get_segment_auto_quote_policy(controls),
            bracket_roles=controls.get("bracket_roles"),
            model_system=is_model_system_allowed(controls),
            segment_controls=controls,
            quote_resolutions=quote_resolutions,
            resolutions=effective_resolutions,
            segment_chunk_counts=chunk_counts,
            step1_reading=step1_reading):
        raise ValueError("Saved segmentation does not match this cut plan; saved progress was preserved.")


def get_interrupted_checkpoint_cut(records, checkpoint, controls, *, sizing_only=False):
    """Check the accepted source prefix an interrupted native worker will reuse."""
    count = checkpoint['chunks_done']
    segmented = checkpoint['segmented']
    resolutions = checkpoint.get('resolutions')
    chunk_counts = checkpoint.get('segment_chunk_counts')
    step1_reading = checkpoint.get('step1_reading')
    # Check the complete marker before slicing a diagnostic retry down to its reusable prefix.
    valid, readings = normalize_step1_reading(step1_reading, count)
    if not valid:
        raise ValueError('Saved segmentation does not match the interrupted source prefix.')
    if any(failure.get('pass') == 'segment' for failure in checkpoint.get('diagnostic_failures', [])):
        resume = checkpoint.get('diagnostic_segment_resume') or {}
        count = resume.get('chunks_done', 0)
        segmented = segmented[:resume.get('segmented_entries', 0)]
        resolutions = resolutions[:count] if isinstance(resolutions, list) else resolutions
        chunk_counts = chunk_counts[:count] if isinstance(chunk_counts, list) else chunk_counts
        step1_reading = step1_reading[:count] if isinstance(step1_reading, list) else step1_reading
    cut = get_checkpoint_segment_cut(
        records, count, checkpoint['stage'],
        quoted_must_be_spoken=controls['quoted_must_be_spoken'],
        unquoted_must_be_narrator=controls['unquoted_must_be_narrator'])
    chunks = [r['text'] for r in records]
    # Marked chunks always use the worker gate. For pre-marker chunks, preserve the clean-cut
    # shortcut unless the compact units or settled single quotes require a check (#4424).
    readings = (readings or ())[:count]
    marked = isinstance(step1_reading, str) or any(readings)
    if marked and sizing_only:
        # Sizing forecasts every chunk, even for a different proposed layout (#3433).
        # Only the worker knows whether the saved fingerprint matches and rows will be reused.
        return cut
    mixed = marked and None in readings
    if (mixed or not marked) and roxy_checkpoint_legacy.has_impossible_compact_rows(
            segmented, chunks[:count], resolutions, chunk_counts, controls, step1_reading=step1_reading):
        raise ValueError('Saved segmentation does not match the interrupted source prefix.')
    needs_full_check = cut or (mixed or not marked) and roxy_checkpoint_legacy.has_required_llm_single_quote_roles(
        chunks, count, controls)
    if marked or needs_full_check:
        quote_resolutions = get_step1_quote_resolutions(chunks, controls, count)
        if is_missing_resolutions(checkpoint):
            resolutions = get_missing_resolutions(quote_resolutions)
        if not is_completed_prefix_matching(
                segmented, chunks, count,
                auto_quote_roles=get_segment_auto_quote_policy(controls), bracket_roles=controls.get("bracket_roles"),
                model_system=is_model_system_allowed(controls), segment_controls=controls,
                quote_resolutions=quote_resolutions,
                resolutions=resolutions, segment_chunk_counts=chunk_counts,
                allow_saved_near_miss=cut is None,
                step1_reading=step1_reading, reuse_unmarked=not needs_full_check):
            raise ValueError('Saved segmentation does not match the interrupted source prefix.')
    return cut


def get_segment_chunk_digests(records):
    """Identify the ordered source text dispatched by the segment worker."""
    return [hashlib.sha256(record['text'].encode('utf-8')).hexdigest() for record in records]


def _resolution_counts(resolutions):
    """Roll per-chunk resolution strings up into summary counts."""
    return {
        "near_miss_accepted": sum(r == "near_miss" for r in resolutions),
        "context_rescued": sum(r.startswith("context_rescue") for r in resolutions),
        "split_recombined": sum(r in ("adaptive_split", "recombination_near_miss")
                                for r in resolutions),
        "quote_repairs": sum(r == QUOTE_PRESEGMENTED_REPAIRED
                             for r in resolutions),
        "quote_continuations": sum(r in (QUOTE_PRESEGMENTED_CONTINUATION, "quote_continuation_fallback")
                                   for r in resolutions),
        "quote_forced": sum(r == QUOTE_FORCED for r in resolutions),
    }


def _write_manifest(output_path, fingerprint, resolutions, passes, status,
                    failed_pass=None, failed_chunk=None, legacy_resume=False,
                    progress=None, diagnostic_failures=None, telemetry=None,
                    model_binding=None, delivery_review=None, run_id=None,
                    completion=None, run_spec_sha256=None,
                    source_normalizations=None):
    """Persist the run manifest next to the output so results are analyzable from
    structured data instead of log-grepping."""
    if not output_path:
        return
    manifest = {
        "fingerprint": fingerprint,
        "status": status,
        "source_normalizations": list(source_normalizations or []),
        "chunks": [{"index": i + 1, "resolution": r}
                   for i, r in enumerate(resolutions)],
        "counts": _resolution_counts(resolutions),
        "passes": passes,
        "legacy_resume": legacy_resume,
        "progress": progress or {},
        # Step 1 replies and evidence belong only in the local checkpoint.
        "diagnostic_failures": [
            {key: item[key] for key in ("pass", "chunk", "source_sha256", "source_characters",
                                        "source_preview", "failure_codes", "reason") if key in item}
            if item.get("pass") == "segment" else item for item in diagnostic_failures or []],
        "telemetry": telemetry or {},
        "model_binding": model_binding,
        "delivery_review": delivery_review or {"count": 0, "entries": []},
    }
    if run_id is not None:
        manifest["run_id"] = run_id
    if run_spec_sha256 is not None:
        manifest["run_spec_sha256"] = run_spec_sha256
    if completion is not None:
        manifest["completion"] = completion
    if failed_pass is not None:
        manifest["failed_pass"] = failed_pass
    if failed_chunk is not None:
        manifest["failed_chunk"] = failed_chunk
    atomic_json_write(manifest, three_pass_manifest_path(output_path), allow_nonatomic_fallback=False)


def get_auto_segment_prompt_fields(segmentation):
    """Bind the override independently of the default or custom prompt it follows."""
    if segmentation != "auto":
        return {}
    from sylphiette_segment_step import get_auto_segment_prompt
    return {"auto_segment_prompt_sha256": hashlib.sha256(
        get_auto_segment_prompt("").encode("utf-8")).hexdigest()}


def validate_auto_segment_prompt(saved, expected, output_path=None):
    """An older Auto run without a digest cannot prove which instructions it used."""
    key = "auto_segment_prompt_sha256"
    if key in expected and saved.get(key) != expected[key]:
        advice = (get_start_over_advice(output_path) if output_path else
                  "Saved progress was preserved. Use Start over in the app to begin again.")
        raise RuntimeError("The saved Step 1 Auto prompt is missing or changed. " + advice)


def _get_legacy_endpoints(raw, endpoint):
    """Old workers saved only a digest. Check the configured spelling and common previous spellings."""
    yield raw
    if not isinstance(endpoint, str) or not endpoint.startswith(("http://", "https://")):
        return
    if get_endpoint_identity(raw.strip()) == endpoint:
        yield raw.strip()
    scheme, userinfo, host, tail = get_endpoint_case_parts(endpoint)
    for prefix in (scheme, scheme.upper()):
        for spelling in (host, host.upper()):
            url = prefix + "://" + userinfo + spelling + tail
            # Never vary a credential, a scoped interface name or another case-sensitive part.
            if get_endpoint_identity(url) == endpoint:
                yield url
                yield " " + url
                yield url + " "
                yield " " + url + " "


def _get_settings_digest(settings):
    encoded = json.dumps(settings, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class _RunFingerprint(dict):
    """Compare a resolved run with saved JSON, including pre-normalization workers.

    Both recovery admission and the worker compare the complete mapping. Only a
    freshly computed identity can supply alternative hashes. Never write those
    hashes to disk or trust alternatives from a checkpoint.
    """

    __slots__ = ("_digest", "_settings", "_endpoint", "_legacy")

    def __init__(self, fields, settings, endpoint):
        # Prompt presets, request options and context windows can belong to the
        # caller. Both the current and delayed hashes must see the same values.
        self._settings = dict(settings)
        for key, value in settings.items():
            if isinstance(value, (dict, list, tuple)):
                self._settings[key] = deepcopy(value)
        self._endpoint = endpoint
        self._legacy = None
        self._digest = _get_settings_digest(self._settings)
        super().__init__(fields, settings_sha256=self._digest)

    def _get_legacy_digests(self):
        settings = self._settings
        bodies = ({}, "") if "provider_extra_body" in settings and settings["provider_extra_body"] is None else ()
        for url in dict.fromkeys(_get_legacy_endpoints(self._endpoint, settings["endpoint"])):
            old = dict(settings, endpoint=url)
            if url != settings["endpoint"]:
                yield _get_settings_digest(old)
            for body in bodies:
                yield _get_settings_digest(dict(old, provider_extra_body=body))

    def __eq__(self, other):
        if not isinstance(other, dict):
            return NotImplemented
        if super().__eq__(other):
            return True
        if type(other) is not dict or self.get("settings_sha256") != self._digest:
            return False
        saved = other.get("settings_sha256")
        if not isinstance(saved, str) or not super().__eq__(dict(other, settings_sha256=self._digest)):
            return False
        if self._legacy is None:
            # Concurrent readers may compute the same set. Publish only a complete result.
            self._legacy = frozenset(self._get_legacy_digests())
        return saved in self._legacy

    def __ne__(self, other):
        return not (self == other)


def three_pass_fingerprint(source_text, model_name, chunk_size, params=None,
                           on_exhaustion="fail", context_windows=None,
                           context_rescue_retries=None, endpoint=None,
                           collect_all_failures=False, attribute_batch_size=BATCH_SIZE,
                           attribute_context_chars=0, attribute_prompt_variant="default",
                           attribute_prompt_texts=None, cast_sha256=None,
                           attribution_votes=1, vote_temperature=0.3,
                           first_person_narrator=None, speaker_traits=False,
                           attribute_target_chars=0, instruct_target_chars=0, instruct_context_chars=0,
                           keep_scope="line", pov_map=None):
    digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    # Keep the override in the aggregate hash and expose it for workers that
    # must verify an admitted fingerprint before loading the saved progress.
    auto_prompt = get_auto_segment_prompt_fields(getattr(params, "segmentation", None))
    settings = {
        **auto_prompt,
        "model_name": model_name, "chunk_size": chunk_size,
        # 'keep' shares 'fail''s identity: everything a 'fail' run checkpointed
        # passed every check, so it resumes under 'keep' unchanged (the app moved
        # from one to the other; a new identity would restart users' books), and
        # anything 'keep' adds is flagged attribution_unchecked in the output.
        "endpoint": get_endpoint_identity(endpoint),
        "on_exhaustion": "fail" if on_exhaustion == "keep" else on_exhaustion,
        # Keep scope changes exhaustion behavior (a whole rejected batch retained
        # vs subdivided), so every new checkpoint binds it explicitly. Passing
        # None omits the key and reproduces the pre-knob identity, which legacy
        # checkpoints are matched against before deciding what may be reused.
        **({"pass2_keep_scope": keep_scope} if keep_scope in PASS2_KEEP_SCOPES else {}),
        "context_windows": context_windows,
        "context_rescue_retries": context_rescue_retries,
        "collect_all_failures": collect_all_failures,
        # Older checkpoints cannot prove the voting/seed/reasoning controls.
        "pipeline_version": 9,
        # A free-form primary can fail over to structured output, so bind
        # the schema policy even when the initial profile has it disabled.
        "attribution_schema_policy": ATTRIBUTION_SCHEMA_POLICY,
        "attribution_votes": attribution_votes,
        "vote_temperature": vote_temperature,
        "first_person_narrator": normalize_narrator_name(first_person_narrator),
        # Only present when moved off the default, so every checkpoint written
        # before these knobs existed keeps its identity and resumes.
        **({"attribute_batch_size": attribute_batch_size}
           if attribute_batch_size != BATCH_SIZE else {}),
        **({"attribute_target_chars": attribute_target_chars} if attribute_target_chars else {}),
        **({"instruct_target_chars": instruct_target_chars} if instruct_target_chars else {}),
        **({"instruct_context_chars": instruct_context_chars} if instruct_context_chars else {}),
        **({"instruct_context_version": 2} if instruct_context_chars else {}),
        **({"attribute_context_chars": attribute_context_chars}
           if attribute_context_chars else {}),
        **({"attribute_prompt_variant": attribute_prompt_variant}
           if attribute_prompt_variant not in (None, "default") else {}),
        # a preset with its own text is a different prompt; a builtin is not
        **({"attribute_prompt_texts": attribute_prompt_texts} if attribute_prompt_texts else {}),
        # a supplied cast changes pass 2's roster and its name check
        **({"cast_sha256": cast_sha256} if cast_sha256 else {}),
        # Only with section narrators (#4258), so a book without them resumes.
        **get_pov_identity_fields(pov_map, source_text),
        "default_prompts_sha256": hashlib.sha256("\n".join(
            sum((list(load_segment_prompts()), list(load_attribute_prompts()),
                 list(load_instruct_prompts())), [])).encode("utf-8")).hexdigest(),
    }
    if params is not None:
        if getattr(params, "cast_aliases", False):
            settings["cast_aliases"] = {"version": 1, "groups": params.cast_alias_groups}
        if getattr(params, "literal_source_preserving", False):
            settings["literal_source_preserving"] = "literal_words_v1"
            from literal_prompts import CHECKPOINT_PROMPT_POLICY
            settings["literal_prompt_policy"] = CHECKPOINT_PROMPT_POLICY
        settings.update({name: getattr(params, name, None) for name in (
            "system_prompt", "attribute_system_prompt", "user_prompt_template",
            "max_tokens", "temperature", "seed", "reasoning_effort",
            "reasoning_allowance", "output_format", "provider_extra_body",
            "top_p", "top_k", "min_p", "presence_penalty", "banned_tokens",
            "context_length", "hard_max_tokens", "segment_temperature",
            "attribute_temperature", "instruct_temperature",
            "segment_output_ratio", "structured_output",
            "segment_system_prompt", "segment_user_prompt_template",
            "instruct_system_prompt", "instruct_user_prompt_template",
            "response_schema")})
        # Only present when moved off the default, so existing checkpoints
        # keep their identity; switching format restarts instead of mixing.
        if getattr(params, "pass1_format", "ordinary") != "ordinary":
            settings["pass1_format"] = params.pass1_format
            if getattr(params, "compact_system_prompt", None) is not None:
                settings["compact_system_prompt"] = params.compact_system_prompt
                settings["compact_user_prompt_template"] = params.compact_user_prompt_template
        # Only off the default, so existing checkpoints keep their identity; a
        # resumed book cannot mix delivery-direction modes or prompt revisions.
        if getattr(params, "delivery_direction", "off") != "off":
            settings["delivery_direction"] = params.delivery_direction
            settings["delivery_direction_prompts_sha256"] = hashlib.sha256("\n".join(
                load_instruct_prompts(params.delivery_direction)).encode("utf-8")).hexdigest()
        # Only when a language pack is active (#3406), so "off" leaves
        # default_prompts_sha256 and settings_sha256 byte-identical.
        active_pack = resolve_active_language_pack(
            getattr(params, PROMPT_LANGUAGE_KEY, "off"), source_text=source_text)
        if active_pack is not None:
            settings[PROMPT_LANGUAGE_PACK_KEY] = get_language_pack_fingerprint(active_pack)
        # Only off the default (#2808), so a book that keeps narration resumes
        # unchanged; a changed choice restarts instead of mixing rows.
        if getattr(params, "bracket_roles", None):
            settings["bracket_roles"] = params.bracket_roles
            settings["bracket_roles_version"] = 1
        if is_model_system_allowed(params):
            settings[MODEL_SYSTEM_KEY] = True
        if getattr(params, "max_input_tokens", None) is not None:
            settings["max_input_tokens"] = params.max_input_tokens
        from llm_request_budget import get_task_output_fingerprint
        settings.update(get_task_output_fingerprint(params))
        if not getattr(params, "quoted_must_be_spoken", True):
            settings["quoted_must_be_spoken"] = False
        if not getattr(params, "unquoted_must_be_narrator", True):
            settings["unquoted_must_be_narrator"] = False
        # Keep the original presegment_quotes encoding for existing checkpoints.
        settings["presegment_quotes"] = getattr(params, "segmentation", "llm") != "llm"
        if getattr(params, "segmentation", None) in ("quotes", "lexical"):
            settings["segmentation"] = getattr(params, "segmentation")
        if getattr(params, "segmentation", None) == "lexical":
            settings["lexical_quote_classifier_version"] = LEXICAL_QUOTE_CLASSIFIER_VERSION
        # The attribution schema is installed inside attribute_batch rather
        # than on the caller's params object. Include it in the checkpoint
        # identity so changing the request contract cannot resume old output.
        if getattr(params, "structured_output", "auto") != "off":
            settings["response_schema"] = get_attribution_response_schema(speaker_traits)
        settings["provider_extra_body"] = get_provider_body_identity(settings["provider_extra_body"])
    return _RunFingerprint({"source_sha256": digest, "model_name": model_name,
                            "pipeline": "three_pass", **auto_prompt}, settings, endpoint)


def get_attribution_prompt_params(params, variant, texts, narrator):
    """Apply the same narrator and preset text when building the native identity."""
    from attribution_prompt_variants import builtin_texts
    if narrator:
        system = add_narrator_prior((texts or {}).get("system") or builtin_texts(variant)["system"],
                                    narrator)
        return (copy_run_params(params, attribute_system_prompt=system),
                dict(texts, system=system) if texts else texts)
    if texts and variant == "default":
        return copy_run_params(params, attribute_system_prompt=texts.get("system") or None,
                               attribute_user_prompt_template=texts.get("user") or None), texts
    return params, texts


def get_section_attribution_prompt(params, variant, texts, book_narrator, section_narrator):
    """The Step 2 system prompt for a section that the book's narrator does not tell (#4258).

    `params` and `texts` are the run's own, after get_attribution_prompt_params."""
    from attribution_prompt_variants import builtin_texts
    shared = params.system_prompt if not texts and variant in (None, "default") else None
    system = (texts or {}).get("system") or params.attribute_system_prompt or shared
    if not system:
        system = append_step2_pack(builtin_texts(variant or "default")["system"],
                                   get_language_pack(params.prompt_language))
    return replace_narrator_prior(system, book_narrator, section_narrator)


def get_native_three_pass_fingerprint(source_text, model_name, chunk_size, params, settings, *,
                                      keep_scope, **controls):
    """Build native checkpoint identity from resolved pass sizing and run controls."""
    return three_pass_fingerprint(
        source_text, model_name, chunk_size, params, keep_scope=keep_scope,
        **{name: settings[name] for name in (
            'attribute_batch_size', 'attribute_context_chars', 'attribute_target_chars',
            'instruct_target_chars', 'instruct_context_chars')},
        **controls)


def _refuse_fenced_active_checkpoint(path):
    """Authoritative refusal for the one active-book checkpoint path.

    The HTTP launcher fences this run before dispatch, but the documented
    command line can point at the same default active checkpoint directly. The
    loader is the last boundary every consumer shares, so refuse there under
    the same book/checkpoint admission. Batch checkpoints and unrelated output
    paths are untouched, and a Start over (which discards progress and clears
    the marker) or a fresh baseline has no marker to refuse.
    """
    resolved = Path(os.path.abspath(path))
    if resolved.name != SCRIPT_PATH_NAME:
        return
    if is_script_recovery_cast_invalidated(str(resolved.parent)):
        raise RuntimeError(RECOVERY_CAST_INVALIDATED_DETAIL)


_INSPECT_CHECKPOINT = object()


def get_three_pass_manifest_snapshot(output_path):
    """Read identity and exact bytes through the regular-file boundary."""
    from project_scope_files import capture_scope_file

    path = Path(os.path.abspath(three_pass_manifest_path(output_path)))
    capture, raw = capture_scope_file(path.parent, path.name, limit=16 * 1024**2,
                                      include_bytes=True)
    return capture['sha256'], raw


def _load_admitted_manifest(output_path, receipt):
    from script_selection_binding import _unique_pairs
    from three_pass_run_spec import spec_digest

    pin = receipt.get('prior_manifest_sha256')
    try:
        digest, raw = get_three_pass_manifest_snapshot(output_path)
        if 'manifest_at_start' in receipt:
            expected = receipt['manifest_at_start']
            if expected == 'marker':
                _, marker = get_initial_three_pass_artifacts(receipt)
                if raw != json.dumps(marker, ensure_ascii=False, indent=2,
                                     allow_nan=False).encode('utf-8'):
                    raise ValueError('admission marker changed')
            elif digest != expected:
                raise ValueError('startup digest changed')
        if pin is None:
            return None
        manifest = loads_bounded(raw, object_pairs_hook=_unique_pairs) if raw is not None else None
        if isinstance(manifest, dict) and spec_digest(manifest) == pin:
            return manifest
    except (OSError, ValueError, RecursionError):
        pass
    label = 'predecessor manifest' if pin is not None else 'startup manifest'
    raise RuntimeError(f'The admitted {label} is missing or changed; saved progress was preserved.')


def _load_three_pass_checkpoint(output_path, fingerprint, chunk_count=None, *,
                                keep_scope=None, scope_fingerprints=None,
                                legacy_fingerprint=None, receipt=_INSPECT_CHECKPOINT):
    path = three_pass_checkpoint_path(output_path)
    check_manifest = (receipt is not _INSPECT_CHECKPOINT and receipt is not None
                      and ('manifest_at_start' in receipt or 'prior_manifest_sha256' in receipt))
    if not check_manifest and not os.path.exists(path):
        return None
    with file_lock(path):
        _refuse_fenced_active_checkpoint(output_path)
        manifest = _load_admitted_manifest(output_path, receipt) if check_manifest else None
        if not os.path.exists(path):
            return None
        try:
            data = load_generation_delta_checkpoint(path, locked=True)
            if not isinstance(data, dict):
                raise ValueError("expected an object")
            if receipt is not _INSPECT_CHECKPOINT:
                if manifest is None and receipt is not None and CHECKPOINT_DIGEST not in data:
                    manifest = safe_load_json(three_pass_manifest_path(output_path), {})
                if not is_checkpoint_bound_to_spec(data, receipt, manifest):
                    raise RuntimeError(
                        "Saved progress cannot be verified against the admitted run spec; "
                        "it was preserved. Use Start over to begin again.")
            identity = get_run_fingerprint_identity(data.get("fingerprint"))
            if identity != get_run_fingerprint_identity(fingerprint):
                if keep_scope is not None and legacy_fingerprint is not None \
                        and identity == get_run_fingerprint_identity(legacy_fingerprint):
                    pass  # legacy checkpoint: caller decides what may be reused
                elif keep_scope is not None and scope_fingerprints and any(
                        identity == get_run_fingerprint_identity(other)
                        for scope, other in scope_fingerprints.items() if scope != keep_scope):
                    # A saved checkpoint from the other keep scope cannot be resumed
                    # under this one; leave every byte of it untouched.
                    raise RuntimeError(
                        "Saved progress was written with a different pass-2 keep scope; "
                        "it was preserved. Use Start over to begin again.")
                else:
                    source = identity.get("source_sha256") if isinstance(identity, dict) else None
                    if not _is_sha256(source) or source == fingerprint.get("source_sha256"):
                        # Another job starts over from here and writes over this
                        # file. Unless the file names another book, it must be
                        # one this build can read (#3645, #3646).
                        validate_checkpoint_fingerprint(identity, output_path)
                        # Recheck under the writer lock even if startup already
                        # inspected the layout. None would start a fresh run.
                        validate_auto_segment_prompt(identity, fingerprint, output_path)
                    return None
            validate_three_pass_checkpoint(data, chunk_count)
        except (OSError, ValueError, UnicodeError) as exc:
            name = get_checkpoint_display_name(path) or "<redacted>"
            raise RuntimeError(f"Invalid three-pass checkpoint {name}: {exc}") from exc
    return data


def _refuse_checkpoint_replay_over_edited_publication(output_path):
    """Preserve a later edit when a completed checkpoint is replayed. -> the run's manifest, or None without one."""
    from project_scope_files import capture_scope_file
    from script_selection_binding import _unique_pairs

    output = Path(os.path.abspath(output_path))
    manifest = Path(three_pass_manifest_path(str(output)))
    try:
        _, raw = capture_scope_file(output.parent, manifest.name, limit=16 * 1024**2,
                                    include_bytes=True)
    except (OSError, ValueError) as error:
        raise RuntimeError('Generation manifest could not be inspected; saved progress was preserved.') from error
    if raw is None:
        return None  # Older checkpoints have no publication receipt.
    try:
        value = loads_bounded(raw, object_pairs_hook=_unique_pairs,
                           parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Invalid numeric constant')))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise RuntimeError('Generation manifest is invalid; saved progress was preserved.') from error
    if not isinstance(value, dict):
        raise RuntimeError('Generation manifest is invalid; saved progress was preserved.')
    receipt = value.get('publication')
    if receipt is None:
        return value  # Existing incomplete and legacy checkpoints remain available.
    if value.get('status') != 'complete':
        raise RuntimeError('Generation publication receipt is inconsistent; saved progress was preserved.')
    if (not isinstance(receipt, dict) or not isinstance(receipt.get('script_sha256'), str)
            or not re.fullmatch(r'[0-9a-f]{64}', receipt['script_sha256'])):
        raise RuntimeError('Generation publication receipt is invalid; saved progress was preserved.')
    try:
        current, _ = capture_scope_file(output.parent, output.name, limit=512 * 1024**2)
    except (OSError, ValueError) as error:
        raise RuntimeError('Published script could not be inspected; saved progress was preserved.') from error
    if current['sha256'] != receipt['script_sha256']:
        raise RuntimeError('The published script changed after this checkpoint; saved progress and edits were preserved. Use Start over in Generate to begin again.')
    return value


def get_pasted_entries(manifest, fingerprint):
    """The entries whose speaker or delivery note the user pasted in the recovery panel, as this run's manifest says.

    Checkpoints from before the second look (#4627) do not hold them, and only an incomplete manifest still does.
    """
    units = (manifest or {}).get('recovered_units')
    if (not isinstance(units, list) or manifest.get('status') != 'incomplete'
            or get_run_fingerprint_identity(manifest.get('fingerprint')) != get_run_fingerprint_identity(fingerprint)):
        return set()
    return {index for unit in units if isinstance(unit, dict) and unit.get('resolution') == 'manual'
            and unit.get('pass') in ('attribute', 'instruct') and isinstance(unit.get('batch_indices'), list)
            for index in unit['batch_indices'] if type(index) is int}


def _save_three_pass_checkpoint(output_path, fingerprint, stage, segmented,
                                chunks_done, named, annotated, resolutions=None,
                                elapsed_s=None, diagnostic_failures=None,
                                failed=None, model_binding=None,
                                diagnostic_segment_resume=None, checkpoint_writer=None,
                                pass2_keep_scope=None, checkpoint_spec_digest=None,
                                segment_chunk_counts=None, reasoning_allowance=None, turn_slip=None,
                                step1_reading=None, pass2_memory=None):
    """`failed` (only on a pass-1 fail-fast) carries what the recovery panel
    needs to show and to validate a hand-supplied segmentation: the failed
    chunk's number, its exact source text, how many chunks there are, and the
    attempt records for that chunk (issue #522 s23 / s4.4)."""
    # The delta writer compares the actual bytes' values. A compatible old
    # digest must still change to the canonical one at the next save.
    if isinstance(fingerprint, _RunFingerprint):
        fingerprint = dict(fingerprint)
    data = {"fingerprint": fingerprint, "stage": stage,
                       "chunks_done": chunks_done, "segmented": segmented,
                       "named": named, "annotated": annotated,
                       "resolutions": resolutions or [],
                       "elapsed_s": elapsed_s or {},
                        "diagnostic_failures": diagnostic_failures or [],
                        "failed": failed or None,
                        "model_binding": model_binding,
                        "diagnostic_segment_resume": diagnostic_segment_resume,
                        "pass2_keep_scope": pass2_keep_scope}
    if pass2_memory is not None:
        data["pass2_memory"] = pass2_memory
    if segment_chunk_counts is not None:
        data["segment_chunk_counts"] = segment_chunk_counts
    if step1_reading is not None:
        data["step1_reading"] = step1_reading
    if reasoning_allowance is not None and reasoning_allowance > 0:
        data["reasoning_allowance"] = reasoning_allowance
    if turn_slip is not None:
        data["turn_slip"] = turn_slip
    if checkpoint_spec_digest is not None:
        data[CHECKPOINT_DIGEST] = checkpoint_spec_digest
    path = three_pass_checkpoint_path(output_path)
    if checkpoint_writer is None:
        atomic_json_write(data, path, allow_nonatomic_fallback=False)
    else:
        if checkpoint_writer.path.absolute() != Path(path).absolute():
            raise ValueError("Checkpoint writer belongs to a different output")
        checkpoint_writer.save_checkpoint(data, compact=stage not in (
            "segment", "segment_incomplete", "attribute", "attribute_incomplete", "instruct"))


def _has_explicit_null_pass_status(pass_info):
    """An explicit null pass status is invalid; an omitted one is legacy.

    Older manifests omit the status field entirely. Using .get() would treat an
    explicit null the same as that supported legacy shape, so the distinction
    has one authority shared by publication and the recovery GET.
    """
    return 'status' in pass_info and pass_info['status'] is None


def get_three_pass_unchecked_count(manifest):
    """Number of quality-rejected kept attributions recorded in a manifest.

    A malformed pass mapping (including a string count or an explicit null pass
    status) is refused, not silently counted as zero: every unchecked row must
    be rejected independently of the other publication checks.
    """
    passes = manifest.get("passes") if isinstance(manifest, dict) else None
    if passes is None:
        passes = {}
    if not isinstance(passes, dict):
        raise ValueError('generation pass mapping is invalid')
    unchecked = 0
    for pass_info in passes.values():
        if not isinstance(pass_info, dict):
            raise ValueError('generation pass mapping is invalid')
        if _has_explicit_null_pass_status(pass_info):
            raise ValueError('generation pass status is null')
        value = pass_info.get('unchecked_entries', 0)
        if type(value) is not int or value < 0:
            raise ValueError('unchecked attribution count is invalid')
        unchecked += value
    return unchecked


def load_three_pass_completion_manifest(path):
    """Strictly read the manifest a publication decision is about to trust.

    A missing or corrupt manifest must never be silently treated as an empty
    object: that would let a run with no completion evidence publish over the
    last accepted script and delete its chunks.
    """
    from script_selection_binding import _unique_pairs
    try:
        raw = Path(path).read_bytes()
        manifest = loads_bounded(
            raw, object_pairs_hook=_unique_pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Invalid numeric constant')))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError('Generation manifest is missing or invalid; prior output preserved') from exc
    if not isinstance(manifest, dict):
        raise ValueError('Generation manifest is invalid; prior output preserved')
    return manifest


def get_three_pass_publication_blocker(manifest, *, expected_run_id=None,
                                       staged_script_sha256=None, staged_script_bytes=None,
                                       require_publishing=False, require_receipt_free=False):
    """Why a finished three-pass manifest must not be published, or None.

    Publication needs a typed completion record from this exact attempt, bound
    to the staged script bytes, with no contradictory diagnostic evidence and
    no unchecked rows. When the bytes are supplied they are decoded again and
    checked against the declared row count and every row's own unchecked flag:
    a manifest that merely agrees with its own digest is not sufficient. The
    locked active boundary additionally requires the publishing state and no
    prior completion receipt: that boundary writes the receipt itself.
    """
    if not isinstance(manifest, dict) or not manifest:
        return 'generation manifest is missing or invalid'
    rows = None
    if staged_script_bytes is not None:
        from script_selection_binding import _validated_script_entries
        try:
            rows = _validated_script_entries(staged_script_bytes)
        except ValueError as exc:
            return str(exc)
        staged_digest = hashlib.sha256(staged_script_bytes).hexdigest()
        if staged_script_sha256 is not None and staged_script_sha256 != staged_digest:
            return 'staged script digest does not match its bytes'
        staged_script_sha256 = staged_digest
    status = manifest.get("status")
    if not isinstance(status, str) or status not in ("publishing", "complete"):
        return f"generation status is {status!r}"
    if require_publishing and status != 'publishing':
        return 'generation manifest is already complete'
    run_id = manifest.get("run_id")
    if expected_run_id is not None:
        if (not isinstance(run_id, str) or not re.fullmatch(r'[0-9a-f]{32}', run_id)
                or run_id != expected_run_id):
            return 'generation manifest belongs to a different attempt'
    elif run_id is not None and (not isinstance(run_id, str) or not re.fullmatch(r'[0-9a-f]{32}', run_id)):
        return 'generation attempt identity is invalid'
    completion = manifest.get("completion")
    if not isinstance(completion, dict):
        return 'generation completion record is missing or invalid'
    if completion.get('status') != status:
        return 'generation completion record contradicts the manifest status'
    if completion.get('run_id') != run_id:
        return 'generation completion record belongs to a different attempt'
    script_sha256 = completion.get('script_sha256')
    if (not isinstance(script_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', script_sha256)):
        return 'generation completion record is not bound to a script'
    if staged_script_sha256 is not None and script_sha256 != staged_script_sha256:
        return 'generation completion record does not match the staged script'
    if type(completion.get('entries')) is not int or completion['entries'] < 0:
        return 'generation completion record has an invalid entry count'
    if rows is not None:
        if completion['entries'] != len(rows):
            return 'generation completion record has an invalid entry count'
        if any(entry.get('attribution_unchecked') for entry in rows):
            return 'staged script contains unchecked attributions'
    receipt = manifest.get("publication")
    if receipt is not None:
        if require_publishing or require_receipt_free:
            return 'generation manifest has a prior completion receipt'
        expected_receipt_run = expected_run_id or run_id
        if (not isinstance(receipt, dict) or receipt.get('run_id') != expected_receipt_run
                or not isinstance(receipt.get('script_sha256'), str)
                or not re.fullmatch(r'[0-9a-f]{64}', receipt['script_sha256'])):
            return 'generation manifest has a conflicting publication receipt'
        if staged_script_sha256 is not None and receipt['script_sha256'] != staged_script_sha256:
            return 'generation publication receipt does not match the staged script'
    if manifest.get("failed_pass") is not None or manifest.get("failed_chunk") is not None:
        return 'generation did not complete successfully'
    failures = manifest.get("diagnostic_failures")
    if failures is None:
        failures = []
    if not isinstance(failures, list):
        return 'generation diagnostic evidence is invalid'
    if failures:
        return f"{len(failures)} diagnostic failure(s) remain"
    passes = manifest.get("passes")
    if passes is None:
        passes = {}
    if not isinstance(passes, dict):
        return 'generation pass mapping is invalid'
    for pass_info in passes.values():
        if not isinstance(pass_info, dict):
            return 'generation pass mapping is invalid'
        if _has_explicit_null_pass_status(pass_info):
            return 'generation pass status is null'
        if pass_info.get('status') not in (None, 'complete'):
            return f"generation pass status is {pass_info['status']!r}"
    try:
        unchecked = get_three_pass_unchecked_count(manifest)
    except ValueError as exc:
        return str(exc)
    if unchecked:
        return f"{unchecked} quality-rejected attribution(s) remain unchecked"
    return None
