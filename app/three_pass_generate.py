"""Three-pass script generation orchestrator (segment -> attribute -> instruct).
See docs/superpowers/specs/2026-07-21-three-pass-script-generation-design.md."""

if __name__ == '__main__':
    from review_startup import install_path_free_excepthook
    install_path_free_excepthook()

from json_depth import CONFIG_MAX_JSON_DEPTH, SCRIPT_MAX_JSON_DEPTH, load_bounded, loads_bounded
import argparse
from script_recovery_facts import three_pass_checkpoint_path, three_pass_manifest_path
from script_recovery_guard import (RECOVERY_CAST_INVALIDATED_DETAIL, SCRIPT_PATH_NAME,
                                   is_script_recovery_cast_invalidated)
import hashlib
import functools
import itertools
import json
import math
from generation_checkpoint_deltas import GenerationCheckpointDeltas, load_generation_delta_checkpoint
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
from collections.abc import Mapping
from dataclasses import replace
from http import HTTPStatus
from types import MappingProxyType

from core import llm_timeout_seconds
from source_encoding import read_source_text, get_normalized_source_newlines
from llm_provider import (make_llm_client, make_run_client, get_effective_authorization,
                          apply_script_split_policy, get_run_model_binding,
                          get_run_fingerprint_identity, get_provider_extra_body,
                          SERVING_EFFORT_LEVELS)
from llm_request_budget import get_prompt_token_estimate

from chunk_quality import is_segment_near_miss
from qwen_align import is_scene_quote_policy
from judge_reason_log import record_judge_run
from generate_script import (call_llm_for_entries, get_chunk_rejection_evidence, split_into_chunks,
                             split_into_chunk_records,
                             get_preprocessed_source, LLMGenParams,
                             split_failed_chunk, is_trigram_only_near_miss,
                             ensure_run_request_params, validate_generation_output_path,
                             print_pronunciation_rule_losses)
from dialogue_spans import PAIRED, apply_dialogue_map, dash_line_unverified_tails, is_inch_mark
from bracket_roles import (BRACKET_ROLES_KEY, MODEL_SYSTEM_KEY, SYSTEM_SPEAKER, get_bracket_paragraphs,
                           get_bracket_role_rows, get_bracket_roles, is_bracket_system_row,
                           get_html_hint_prompt, get_model_system_prompt, get_model_system_rows,
                           is_model_system_allowed, is_model_system_row)
from script_preflight import (audit_unicode_text,
                              replacement_load_is_acceptable,
                              replacement_repair_hint)
from speaker_identity import (get_main_speaker_identity_key,
                              get_normalized_speaker_label,
                              get_speaker_identity_key,
                              is_speaker_merge_allowed,
                              stabilize_speaker_identities)
from silent_word_characters import remove_silent_word_characters
from speaker_traits import get_established_traits
from repair_source_encoding import preflight_source
from scene_breaks import is_scene_break_ornament
from script_repair import build_deterministic_repair
from compact_pass1 import segment_chunk_compact
from default_prompts import (load_segment_prompts, load_attribute_prompts,
                             load_instruct_prompts)
from narrator_prompt import (add_narrator_prior, get_valid_narrator_name,
                             is_narrator_attested, normalize_narrator_name)
from pass_quality import (NAME_ATTESTATION_ATTESTED, OpenSpeech,
                          get_checkpoint_segment_cut, is_completed_prefix_matching,
                          ParagraphCutEvidence, get_admitted_segment_cut,
                          get_name_attestation_verdict,
                          is_displayed_object_narrator_row, is_paragraph_final_closer,
                          is_paragraph_initial_opener,
                          strip_roster_alias_echo,
                          classify_lexical_quote_regions, get_auto_quote_reply_spans, get_book_spelled_rows,
                          get_divider_reconciled_rows,
                          matches_auto_quote_roles,
                          get_marks_reading, get_range_reach, get_system_quote_analysis, is_apostrophe_shaped,
                          get_earlier_quote_analysis, is_same_quote_reading, is_segment_quality_accepted,
                          validate_segment_for_controls, is_turn_after_pause,
                          iter_chunk_quote_analyses, LEGACY_AUTO_QUOTE_ROLES, GROUNDED_AUTO_QUOTE_ROLES,
                          ATTACHED_AUTO_QUOTE_ROLES, GOVERNING_AUTO_QUOTE_ROLES,
                          CLAUSE_AUTO_QUOTE_ROLES, READING_AUTO_QUOTE_ROLES, BOUND_AUTO_QUOTE_ROLES,
                          READER_EVENT_AUTO_QUOTE_ROLES, ADJACENT_AUTO_QUOTE_ROLES, REFERENCE_AUTO_QUOTE_ROLES, SCOPED_AUTO_QUOTE_ROLES, CONTEXT_AUTO_QUOTE_ROLES, DEVICE_AUTO_QUOTE_ROLES, MATRIX_REPORT_AUTO_QUOTE_ROLES, REPORT_SUBJECT_AUTO_QUOTE_ROLES, TIMED_QUALIFIER_AUTO_QUOTE_ROLES, ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES, QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES, HOST_PREDICATE_AUTO_QUOTE_ROLES, ORDERED_ASIDE_AUTO_QUOTE_ROLES, ASIDE_SPAN_AUTO_QUOTE_ROLES, MAIN_CLAUSE_AUTO_QUOTE_ROLES, ASSERTION_AUTO_QUOTE_ROLES, TIME_AUTO_QUOTE_ROLES, EVENT_AUTO_QUOTE_ROLES, UTTERANCE_AUTO_QUOTE_ROLES,
                          is_attached_auto_quote_policy, get_auto_quote_gate_policy,
                          validate_segment_quality, validate_attribution,
                          get_attribution_tag_evidence,
                          get_attribution_shift_feedback_report,
                          validate_instruct, index_head_check, coerce_index,
                          DELIVERY_DIRECTIONS,
                          analyze_outer_quote_regions, split_outer_quote_regions,
                          QUOTE_MARKS, QUOTE_PRESEGMENTED, QUOTE_PRESEGMENTED_REPAIRED,
                          QUOTE_PRESEGMENTED_CONTINUATION, QUOTE_FORCED)
from language_prompt_packs import (PROMPT_LANGUAGE_KEY, PROMPT_LANGUAGE_MODES,
                                   PROMPT_LANGUAGE_PACK_KEY, append_step1_pack, append_step2_pack,
                                   get_language_pack, get_language_pack_fingerprint,
                                   resolve_active_language_pack, resolve_book_prompt_language,
                                   uses_american_copy_payload, validate_prompt_language_mode)
from quotation_style import get_book_style, is_book_style, QUOTATION_STYLE_KEY, respell_marks
from review_script import normalize_text
from config_settings import load_app_config, get_generation_config, get_llm_retry_delay_settings
from lmstudio_settings import (ensure_ideal_settings, get_active_llm_config,
                               get_effective_max_tokens, get_failover_llm_config, TokenBudgetError)
from json_metadata import safe_load_json
from utils import (backup_file_with_timestamp, get_runtime_data_dir, get_app_config_path,
                   atomic_json_write, is_nonverbal_text, file_lock)
from review_startup import (get_safe_file_name, get_safe_load_error, get_path_free_text, record_run_refusal,
                            RunRefusal)

BATCH_SIZE = 25
NARRATOR_DEFAULT_INSTRUCT = "Neutral, even narration."
CHARACTER_DEFAULT_INSTRUCT = "Natural, in-character delivery."


def _record_resolution(sink, value):
    """Append a per-chunk pass-1 resolution to the telemetry sink, if one is
    provided. `sink` is a per-chunk list; callers read its last entry."""
    if sink is not None:
        sink.append(value)


def as_profile_mapping(profile):
    """Return a plain mapping for one three_pass_model_profiles entry.

    load_app_config validates that section into ThreePassModelProfile objects,
    but this module reads profiles with .get(), so a configured profile
    previously crashed the run with AttributeError. None-valued fields are
    dropped so an unset profile key falls through to the caller's default
    instead of overriding it with None.
    """
    if profile is None:
        return {}
    if hasattr(profile, "model_dump"):
        return {key: value for key, value in profile.model_dump().items()
                if value is not None}
    return profile


DEFAULT_MODEL_PROFILES_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "three_pass_model_profiles.json")


def load_default_model_profiles(path=None):
    """Return the measured per-model profiles checked into the repo.

    app/config.json is gitignored and machine-local, so profiles set only
    there would not reproduce on another machine. These defaults ship with the
    code; config.json still wins per key for local experiments.
    """
    path = path or DEFAULT_MODEL_PROFILES_PATH
    try:
        with open(path, encoding="utf-8") as handle:
            loaded = load_bounded(handle, max_depth=CONFIG_MAX_JSON_DEPTH)
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"Cannot load three-pass model profiles from {get_safe_file_name(path)}: {exc}") from exc
    if not isinstance(loaded, dict) or any(not isinstance(profile, dict)
                                           for profile in loaded.values()):
        raise ValueError(f"Invalid three-pass model profiles in {get_safe_file_name(path)}: expected model-to-profile objects")
    return loaded


def resolve_model_profile(model_name, config_profiles, defaults):
    """Merge the checked-in profile for a model with any config override."""
    merged = dict(as_profile_mapping((defaults or {}).get(model_name)))
    merged.update(as_profile_mapping((config_profiles or {}).get(model_name)))
    return merged


def resolve_chunk_size(cli_value, config_value, model_value=None):
    """Resolve the effective chunk size (CLI overrides config) and validate it.
    Guards BOTH sources (finding #14): a bad config chunk_size previously slipped
    through because only the CLI value was checked. Raises ValueError on < 1."""
    chunk_size = (cli_value if cli_value is not None else
                  model_value if model_value is not None else config_value)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be an integer >= 1 (got {chunk_size!r})")
    return chunk_size


def resolve_hard_max_tokens(configured_max_tokens):
    """-> the escalation ceiling for a run whose Setup budget is `configured_max_tokens`.

    Never below the dataclass default, so local setups keep their headroom; a
    larger configured budget raises the ceiling with it. get_effective_max_tokens
    still clamps every call to the server's real context when one is known.
    """
    return max(LLMGenParams.hard_max_tokens, int(configured_max_tokens))


# Saved settings that only Review and Personas read; they cannot change a script.
_NON_GENERATION_SETTING_PREFIXES = ("review_", "persona_")


def get_batch_config_digest(config):
    """Bind generation and cast inputs the way a run receipt binds its provider.

    Credentials stay out, as in a receipt: a rotated key reaches the same
    endpoint and model. Review and persona settings stay out as well.
    """
    from three_pass_run_spec import get_provider_request_digest, get_safe_llm_profile, spec_digest

    def generation_only(section):
        return {key: value for key, value in (section or {}).items()
                if not str(key).startswith(_NON_GENERATION_SETTING_PREFIXES)}

    profile, failover = get_active_llm_config(config), get_failover_llm_config(config)
    return spec_digest({
        "profile": get_safe_llm_profile(profile), "failover": get_safe_llm_profile(failover),
        "provider_request": get_provider_request_digest(profile, failover),
        "generation": generation_only(config.get("generation")),
        "prompts": generation_only(config.get("prompts")),
        **{key: config.get(key) for key in ("llm_mode", "llm_remote_ssh", "prompt_presets")},
    })


# Run-info settings shown under their Setup-tab label (#2729), as (config
# field, Setup element id). static/js/app-core.js generationControlFields maps
# the same element ids to the same fields; a test holds the two equal.
GENERATION_SETUP_FIELDS = {
    "quote_mode": ("three_pass_segmentation", "tp-segmentation"),
    "chunk_size": ("three_pass_chunk_size", "tp-chunk-size"),
    "pass1_format": ("three_pass_pass1_format", "tp-pass1-format"),
    "attribute_batch_size": ("three_pass_attribute_batch_size", "tp-attribute-batch-size"),
    "attribute_target_chars": ("three_pass_attribute_target_chars", "tp-attribute-target-chars"),
    "attribute_context_chars": ("three_pass_attribute_context_chars", "tp-attribute-context-chars"),
    "instruct_target_chars": ("three_pass_instruct_target_chars", "tp-instruct-target-chars"),
    "instruct_context_chars": ("three_pass_instruct_context_chars", "tp-instruct-context-chars"),
    "delivery_direction": ("three_pass_delivery_direction", "tp-delivery-direction"),
}
# The run-info settings a model profile overrides, by profile key, as
# resolve_three_pass_generation_settings reads them.
MODEL_PROFILE_SETTINGS = {"chunk_size": "chunk_size", "quote_mode": "segmentation",
                          "pass1_format": "pass1_format"}


def get_generation_setting_sources(model_profile, command_line_values):
    """-> {'<setting>_source': 'command_line', 'model_profile' or 'setup'} for
    each GENERATION_SETUP_FIELDS setting, in the resolver's precedence."""
    return {f"{key}_source": "command_line" if command_line_values.get(key) is not None
            else "model_profile" if (model_profile or {}).get(MODEL_PROFILE_SETTINGS.get(key)) is not None
            else "setup" for key in GENERATION_SETUP_FIELDS}


def resolve_three_pass_generation_settings(config, chunk_size_override=None,
                                           segmentation_override=None,
                                           pass1_format_override=None,
                                           delivery_direction_override=None,
                                           bracket_roles=None, model_system=False,
                                           prompt_language_override=None):
    """Resolve model-profile-sensitive settings shared by runtime and preflight.

    `bracket_roles` is the book's own choice (#2808), not a config value. Its
    key is present only off the default, so a default run's settings and run
    spec are unchanged."""
    llm = get_active_llm_config(config)
    gen = config.get("generation") or {}
    model_name = llm.get("model_name")
    model_profile = resolve_model_profile(
        model_name, gen.get("three_pass_model_profiles"),
        load_default_model_profiles())
    settings = {
        "model_profile": model_profile,
        **({"cast_aliases": True} if gen.get("cast_list_incremental") is True else {}),
        "chunk_size": resolve_chunk_size(
            chunk_size_override, gen.get("three_pass_chunk_size", 3000),
            model_profile.get("chunk_size")),
        "max_tokens": llm.get("max_output_tokens") or gen.get("max_tokens", 10000),
        "max_input_tokens": llm.get("max_input_tokens"),
        "profile_context_length": llm.get("context_length"),
        "profile_output_ceiling": llm.get("max_output_tokens"),
        "segment_output_ratio": model_profile.get(
            "segment_output_ratio", gen.get("three_pass_segment_output_ratio", 3.0)),
        "segmentation": segmentation_override or model_profile.get(
            "segmentation", gen.get("three_pass_segmentation") or "auto"),
        # #744: "compact" = numbered units in, labels out, per-chunk fallback
        # to the ordinary full-text path. Default "ordinary" is unchanged.
        "pass1_format": pass1_format_override or model_profile.get(
            "pass1_format", gen.get("three_pass_pass1_format") or "ordinary"),
        "quoted_must_be_spoken": gen.get(
            "three_pass_quoted_must_be_spoken", True) is not False,
        "unquoted_must_be_narrator": gen.get(
            "three_pass_unquoted_must_be_narrator", True) is not False,
        "keep_scope": "batch" if gen.get("three_pass_keep_whole_batch") is True else "line",
        "attribute_batch_size": int(gen.get("three_pass_attribute_batch_size", BATCH_SIZE)),
        "attribute_context_chars": int(gen.get("three_pass_attribute_context_chars", 2000)),
        "attribute_target_chars": int(gen.get("three_pass_attribute_target_chars", 0)),
        "instruct_target_chars": int(gen.get("three_pass_instruct_target_chars", 0)),
        "instruct_context_chars": int(gen.get("three_pass_instruct_context_chars", 0)),
        "attribute_prompt_variant": gen.get("three_pass_attribute_prompt_variant") or "michel2_full",
        "delivery_direction": resolve_delivery_direction(config, delivery_direction_override),
    }
    if is_model_system_allowed({MODEL_SYSTEM_KEY: model_system}):
        settings[MODEL_SYSTEM_KEY] = True
    if roles := get_bracket_roles(bracket_roles):
        settings["bracket_roles"] = roles
    prompt_language = resolve_prompt_language_mode(config, prompt_language_override)
    if prompt_language != "off":
        settings[PROMPT_LANGUAGE_KEY] = prompt_language
    from experimental_prompts import resolve_experimental_prompt
    if settings["pass1_format"] == "compact":
        system, user = resolve_experimental_prompt(config, "pass1_compact")
        if system is not None:
            settings.update(compact_system_prompt=system, compact_user_prompt_template=user)
    if settings["delivery_direction"] != "off":
        family = "pass3_gaps" if settings["delivery_direction"] == "gaps" else "pass3_directed"
        system, user = resolve_experimental_prompt(config, family)
        if system is not None:
            settings.update(instruct_system_prompt=system, instruct_user_prompt_template=user)
    return settings


def resolve_prompt_language_mode(config, cli_value=None):
    """-> the opt-in prompt-language mode (#3406): CLI override, else prompts.prompt_language, else 'off'."""
    value = (cli_value if cli_value is not None
             else (config.get("prompts") or {}).get(PROMPT_LANGUAGE_KEY) or "off")
    return validate_prompt_language_mode(value)


def get_book_language_params(params, source_text):
    """-> params with prompt_language normalized and 'auto' resolved against the whole book,
    so admission, preflight, planning and the worker size and send the same prompts (#3406)."""
    raw = getattr(params, PROMPT_LANGUAGE_KEY, "off")
    resolved = resolve_book_prompt_language(raw, source_text)
    if resolved == raw:
        return params
    return copy_run_params(params, prompt_language=resolved)


def resolve_delivery_direction(config, cli_value=None):
    """-> the Pass 3 delivery-direction mode (#1258): the CLI value, else
    generation.three_pass_delivery_direction, else "off". Unknown modes raise, and
    so does a mode with a custom Pass 3 preset: that prompt does not ask for the
    direction fields, so every window would fail and fall back to defaults."""
    value = (cli_value if cli_value is not None
             else (config.get("generation") or {}).get("three_pass_delivery_direction") or "off")
    if value not in DELIVERY_DIRECTIONS:
        raise ValueError(f"delivery direction must be one of {DELIVERY_DIRECTIONS} (got {value!r})")
    if value != "off" and any(resolve_three_pass_prompt(config, "pass3")):
        raise ValueError("Delivery direction needs the default Pass 3 prompt; select the "
                         "default Pass 3 preset or set the direction to off")
    return value


LARGE_CONTEXT_CHARS = 20000


def is_three_pass_context_required(chunk_size, attribute_context_chars,
                                   attribute_target_chars=0, instruct_target_chars=0,
                                   instruct_context_chars=0):
    """One policy for admission, sizing identity and native execution."""
    return bool(chunk_size > 30000 or attribute_context_chars > LARGE_CONTEXT_CHARS
                or attribute_target_chars or instruct_target_chars
                or instruct_context_chars > LARGE_CONTEXT_CHARS)


def validate_instruct_context_chars(chars, params=None):
    """Validate the pass-3 surround control and larger-context admission."""
    if isinstance(chars, bool) or not isinstance(chars, int) or not 0 <= chars <= 1000000:
        raise ValueError("Instruction context must be an integer from 0 to 1000000 characters per side")
    if chars > LARGE_CONTEXT_CHARS and params is not None and not params.context_length:
        raise TokenBudgetError("Larger instruction context requires a known model context length")


def get_three_pass_run_params(config, lm_status, reasoning_effort=None, generation_settings=None):
    """Build the shared native generation/retry policy without changing config."""
    generation_settings = (generation_settings if generation_settings is not None
                           else resolve_three_pass_generation_settings(config))
    gen = config.get("generation") or {}
    llm = get_active_llm_config(config)
    model_profile = generation_settings["model_profile"]
    from llm_request_budget import get_request_limits
    limits = get_request_limits(llm, lm_status.get("context_length"))
    params = LLMGenParams(
        cast_aliases=gen.get("cast_list_incremental", False) is True,
        task_max_tokens=gen.get("max_tokens", 10000),
        task_hard_max_tokens=resolve_hard_max_tokens(gen.get("max_tokens", 10000)),
        max_tokens=min(generation_settings["max_tokens"], limits["max_output_tokens"] or generation_settings["max_tokens"]),
        max_input_tokens=limits["max_input_tokens"],
        # Profile override / global fallback bounds every retry. Raw legacy
        # harness configs without either retain their existing task ceiling.
        hard_max_tokens=limits["max_output_tokens"] or resolve_hard_max_tokens(generation_settings["max_tokens"]),
        temperature=gen.get("temperature", 0.6),
        top_p=gen.get("top_p", 0.8),
        top_k=gen.get("top_k"), min_p=gen.get("min_p"),
        context_length=limits["context_length"],
        segment_temperature=model_profile.get(
            # Segmentation and attribution are classification, not writing:
            # each has one right answer, so sampling only adds noise. Measured
            # on seriesa16, sending an identical attribution batch twice at
            # temperature 0.1 changed 23.6% of speakers; at 0.0 it changed 0%.
            # That noise was most of the 37.4% run-to-run disagreement that
            # made model comparison impossible, and it also meant regenerating
            # a book produced materially different speakers each time.
            # instruct stays at 0.1: it is the one genuinely generative pass,
            # writing delivery direction rather than choosing a label.
            "segment_temperature", gen.get("three_pass_segment_temperature", 0.0)),
        attribute_temperature=model_profile.get(
            "attribute_temperature", gen.get("three_pass_attribute_temperature", 0.0)),
        instruct_temperature=model_profile.get(
            "instruct_temperature", gen.get("three_pass_instruct_temperature", 0.1)),
        segment_output_ratio=generation_settings["segment_output_ratio"],
        segmentation=generation_settings["segmentation"],
        pass1_format=generation_settings["pass1_format"],
        quoted_must_be_spoken=generation_settings["quoted_must_be_spoken"],
        unquoted_must_be_narrator=generation_settings["unquoted_must_be_narrator"],
        reasoning_effort=reasoning_effort,
        provider_extra_body=(get_provider_extra_body(llm) or llm.get("provider_extra_body")),
        structured_output=llm.get("structured_output", "auto"),
        api_retry_limit=llm.get("api_retry_limit"),
        **get_llm_retry_delay_settings(llm),
        on_api_exhaustion=llm.get("on_api_exhaustion", "fail"),
        delivery_direction=generation_settings.get("delivery_direction", "off"),
        bracket_roles=generation_settings.get("bracket_roles"),
        model_system=is_model_system_allowed(generation_settings),
        quotation_style=generation_settings.get(QUOTATION_STYLE_KEY),
        prompt_language=generation_settings.get(PROMPT_LANGUAGE_KEY, "off"))
    params.segment_system_prompt, params.segment_user_prompt_template = resolve_three_pass_prompt(
        config, "pass1")
    params.instruct_system_prompt, params.instruct_user_prompt_template = resolve_three_pass_prompt(
        config, "pass3")
    params.compact_system_prompt = generation_settings.get("compact_system_prompt")
    params.compact_user_prompt_template = generation_settings.get("compact_user_prompt_template")
    if params.delivery_direction != "off":
        params.instruct_system_prompt = generation_settings.get("instruct_system_prompt")
        params.instruct_user_prompt_template = generation_settings.get("instruct_user_prompt_template")
    return params


def resolve_attribute_prompt(config, variant_override=None):
    """-> (variant, texts) the run sends: the active preset (Setup -> Prompt
    Customization), or with --prompt-variant the builtin of that variant."""
    from attribution_prompt_variants import (builtin_texts, get_group_rule_system,
                                             resolve_attribution_preset)
    if variant_override:
        variant, texts = variant_override, None
    else:
        variant, texts, _ = resolve_attribution_preset(config)
    if (config.get("generation") or {}).get("three_pass_group_rule") is True:
        # Setup switch (#653). Sent as preset text, so the changed prompt is
        # part of the checkpoint identity like any edited preset.
        system = (texts or {}).get("system") or builtin_texts(variant)["system"]
        system, applied = get_group_rule_system(system)
        if applied:
            texts = dict(texts or {}, system=system)
    if (config.get("generation") or {}).get("three_pass_speaker_traits") is True:
        # Setup switch (#653): every pass-2 answer also carries the speaker's
        # gender, age group and ageless flag (speaker_traits.TRAITS_RULE).
        # Only the michel2 prompts name their answer shape; any other prompt is
        # left alone and the run says so (is_speaker_traits_prompt).
        from speaker_traits import TRAITS_FIELDS, TRAITS_RULE
        base = builtin_texts(variant)
        user = (texts or {}).get("user") or base["user"]
        if '{"n", "speaker"}' in user:
            system = (texts or {}).get("system") or base["system"]
            texts = dict(texts or {}, system=system + TRAITS_RULE,
                         user=user.replace('{"n", "speaker"}', TRAITS_FIELDS))
    return variant, texts


def is_speaker_traits_prompt(texts):
    """Whether the resolved pass-2 texts ask for the per-line traits."""
    from speaker_traits import TRAITS_FIELDS
    return TRAITS_FIELDS in ((texts or {}).get("user") or "")


def resolve_three_pass_prompt(config, pass_name):
    """Return custom (system, user) text for a numbered pass, if selected."""
    prompts = config.get("prompts") or {}
    active = prompts.get(f"{pass_name}_preset") or "default"
    if active == "default":
        return None, None
    for preset in prompts.get(f"{pass_name}_prompt_presets") or []:
        if isinstance(preset, dict) and preset.get("name") == active:
            return preset.get("system_prompt") or None, preset.get("user_prompt") or None
    return None, None


def build_window_surround(segmented, window_indices, chars):
    """Up to `chars` characters of the segmented text on each side of a window,
    as {"before", "after"} strings for the attribution prompt. SPOKEN entries
    get their quote marks back (the segmenter strips them) so the model can
    tell speech from narration in the evidence. Empty strings when chars is 0
    or the window touches the book's edge."""
    if not chars or not window_indices:
        return {"before": "", "after": ""}

    def gather(indices, take_from_end):
        out, total = [], 0
        for i in indices:
            entry = segmented[i]
            if entry is None:
                continue
            text = entry.get("text") or ""
            if entry.get("type") == "SPOKEN":
                text = f"\u201c{text}\u201d"
            if total + len(text) > chars:
                continue
            out.append(text)
            total += len(text) + 1
        return " ".join(reversed(out) if take_from_end else out)

    first, last = window_indices[0], window_indices[-1]
    return {"before": gather(range(first - 1, -1, -1), True) if first else "",
            "after": gather(range(last + 1, len(segmented)), False)}


def build_instruct_surround(entries, indices, chars):
    """Contiguous additional prose outside the target envelope, each side bounded.

    Immediate boundary entries are already present in the batch JSON. Sparse
    interior adjacency is likewise supplied there, rather than relabelled as
    text before/after the entire request. Clip the nearest remaining paragraph
    at the limit; never join passages across omitted source text.
    """
    surround = {"before": "", "after": ""}
    if not chars or not indices:
        return surround
    first, last = min(indices), max(indices)
    for side, adjacent, step in (("before", first - 1, -1), ("after", last + 1, 1)):
        # Do not cross a missing diagnostic source entry.
        if not 0 <= adjacent < len(entries) or entries[adjacent] is None:
            continue
        parts, remaining = [], chars
        for index in range(adjacent + step, -1 if step < 0 else len(entries), step):
            entry = entries[index]
            if entry is None:
                break
            text = entry.get("text") or ""
            if not text:
                continue
            separator = 1 if parts else 0
            available = remaining - separator
            if available <= 0:
                break
            clipped = len(text) > available
            parts.append(text[-available:] if clipped and step < 0 else text[:available])
            remaining -= separator + min(len(text), available)
            if clipped:
                surround[side + "_clipped"] = True
            if clipped or not remaining:
                break
        surround[side] = " ".join(reversed(parts) if step < 0 else parts)
    if surround["before"] or surround["after"]:
        surround["additional"] = True
    return surround


def iter_entry_windows(entries, batch_size=BATCH_SIZE, target_chars=0):
    """Yield complete source windows; a single entry may exceed the soft target."""
    if isinstance(target_chars, bool) or not isinstance(target_chars, int) or not 0 <= target_chars <= 1000000:
        raise ValueError("character target must be an integer between 0 and 1000000")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch size must be a positive integer")
    window, size = [], 0
    for index, entry in enumerate(entries):
        length = len(str(entry.get("text") or "")) if isinstance(entry, dict) else 0
        if window and ((target_chars and size + length > target_chars)
                       or (not target_chars and len(window) >= batch_size)):
            yield window
            window, size = [], 0
        window.append((index, entry))
        size += length
    if window:
        yield window


def iter_unique_entry_batches(entries, batch_size=BATCH_SIZE, target_chars=0):
    """Color each source window into duplicate-free calls with stable indices."""
    for window in iter_entry_windows(entries, batch_size, target_chars):
        batches = []
        for index, entry in window:
            if not isinstance(entry, dict):
                continue
            key = normalize_text(str(entry.get("text") or ""))
            for batch, seen in batches:
                if key not in seen:
                    batch.append((index, entry))
                    seen.add(key)
                    break
            else:
                batches.append(([(index, entry)], {key}))
        for batch, _ in batches:
            yield batch


def get_missing_attribute_contexts(entries, indices, batch_size, window_bounds=None):
    """Read-only adjacent evidence omitted from the current source-window batch."""
    if not indices:
        return []
    if window_bounds is None:
        start = indices[0] // batch_size * batch_size
        end = min(start + batch_size, len(entries))
    else:
        start, end = window_bounds[indices[0]]
    return get_missing_entry_contexts(entries, indices, (start, end))


def get_missing_entry_contexts(entries, indices, bounds=None, neighbor_contexts=None):
    """Read-only neighbors outside a batch, retaining inherited edge evidence.

    Pass 2 supplies source-window bounds; pass 3 retains book-wide continuity.
    On runtime subdivision, inherited contexts supply the parent batch's edges.
    """
    included = set(indices)
    start, end = bounds if bounds is not None else (0, len(entries))
    contexts = []
    for index in indices:
        context = dict(neighbor_contexts[index]) if neighbor_contexts else {}
        for key, neighbor in (("previous_context", index - 1),
                              ("next_context", index + 1)):
            if start <= neighbor < end and neighbor not in included and key not in context:
                context[key] = entries[neighbor]
        contexts.append(context)
    return contexts


def get_entry_window_bounds(entries, batch_size, target_chars):
    """Map source indices to their unchanged physical batching windows."""
    return {index: (window[0][0], window[-1][0] + 1)
            for window in iter_entry_windows(entries, batch_size, target_chars)
            for index, _ in window}


MIN_ROSTER_ATTESTATIONS = 3


def build_roster(entries, source_text=None):
    """Ordered unique UPPERCASE speaker names seen so far, excluding NARRATOR and
    the UNKNOWN placeholder — fed to pass 2 for naming consistency.

    When source_text is given, a name must also be attested in the prose. The
    roster is the propagation vector for a hallucinated speaker: once a bad name
    is in it, every later batch is told that name is an established character.
    On seriesa16 a single invention at entry 11 spread to entry 1,106. Gating
    admission contains the damage to the one entry that produced it.
    """
    return attested_new_speakers(entries, set(), source_text)


def attested_new_speakers(entries, roster_seen, source_text):
    """Speakers in ``entries`` that belong in the roster and are not in it yet.

    The incremental counterpart to build_roster, which rescans everything. Both
    ask the same question with the same threshold, so the running roster and a
    rebuilt one cannot disagree - they previously did, because the incremental
    path applied no gate at all and admitted any accepted speaker.

    Returns the names to add; the caller owns the roster and updates it, so
    nothing here mutates what it is given.
    """
    new = []
    for entry in entries:
        # A name the model returned carrying U+00AD/U+2060 is the same speaker
        # as the plain spelling (#2316). Fold here, the one place a label enters
        # the roster, so one character cannot become two rows.
        speaker = remove_silent_word_characters(
            (entry.get("speaker") or "").strip()).upper()
        if (not get_normalized_speaker_label(speaker)
                or speaker in ("NARRATOR", "UNKNOWN")
                or speaker in roster_seen or speaker in new
                or entry.get("attribution_unchecked")
                # SYSTEM is the book's choice, not a name the prose attests (#2838).
                or is_bracket_system_row(entry)):
            continue
        if (get_name_attestation_verdict(speaker, source_text, MIN_ROSTER_ATTESTATIONS)
                != NAME_ATTESTATION_ATTESTED):
            continue
        new.append(speaker)
    return new


def load_cast(path):
    """A supplied cast list: [{"name": str, "aliases": [str, ...]}, ...], bare or
    under "cast" as build_cast_list.py writes it.

    Returns {"names", "alias_groups", "alias_to_name", "known_names",
    "identity_collisions", "sha256"}, all upper-case except
    `identity_collisions`. The names go on the pass-2 roster ahead of the
    attested ones, bypassing MIN_ROSTER_ATTESTATIONS, because a person or a
    separate pass (experiments/build_cast_list.py) supplied them: the
    capitalisation gate can never admit "the stranger", which is how The
    Invisible Man's protagonist lost 99 lines to UNKNOWN in stage 0
    (2026-09-28). A malformed file raises.

    `identity_collisions` lists the accent-only cast collisions the #2378 fold
    joins and main accepted (see `get_cast_identity_collisions`): one row per
    colliding canonical or alias identity, with `kind`, `variants` and, for an
    alias two characters claim, `owners`. The cast list routes return these
    rows for review without refusing the cast (#2468).
    """
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        cast = get_cast_from_data(loads_bounded(raw.decode("utf-8"), max_depth=SCRIPT_MAX_JSON_DEPTH))
    except ValueError as exc:
        raise ValueError(f"cast file {get_safe_file_name(path)}: {exc}") from exc
    return {**cast, "sha256": hashlib.sha256(raw).hexdigest()}


def is_cast_alias_allowed(alias, name, *, saved=False):
    """May ``alias`` be another name for cast member ``name``? Narration,
    UNKNOWN and group labels never merge into a character (#1913).
    ``saved``: the cast is on disk already, so only the rule before #3588 may refuse it."""
    return is_speaker_merge_allowed(alias, name, saved=saved) and alias != "UNKNOWN"


def get_cast_identity_collisions(names, alias_to_name):
    """Accent-only cast identity collisions main accepted, for review.

    Main refused only exact duplicate labels (after trim, upper-case and
    silent-character removal). The #2378 accent fold also joins accented and
    plain spellings (`JOSÉ`/`JOSE`); refusing those would reject a cast main
    loaded, so they are returned here instead and loading continues. Grouping
    uses `get_main_speaker_identity_key`, the pre-#2378 fold, so case/punctuation/spacing
    duplicates (`MR. SMITH`/`MR SMITH`, `LADY ST CLOUD`/`LADY ST. CLOUD`)
    stay exactly what main allowed and produce no row. One row per colliding
    canonical or alias identity: `{"kind", "variants"}` plus `"owners"` for an
    alias claimed by two characters.
    """
    rows = []
    canonicals = {}
    for name in names:
        canonicals.setdefault(get_speaker_identity_key(name), {}).setdefault(
            get_main_speaker_identity_key(name), name)
    for groups in canonicals.values():
        if len(groups) > 1:
            rows.append({"kind": "canonical",
                         "variants": [groups[key] for key in sorted(groups)]})
    aliases = {}
    for alias, owner in alias_to_name.items():
        aliases.setdefault(get_speaker_identity_key(alias), {}).setdefault(
            get_main_speaker_identity_key(alias), (alias, owner))
    for groups in aliases.values():
        if len({owner for _, owner in groups.values()}) > 1:
            rows.append({"kind": "alias",
                         "variants": [groups[key][0] for key in sorted(groups)],
                         "owners": {alias: owner
                                    for alias, owner in groups.values()}})
    for alias, owner in alias_to_name.items():
        for main_key, name in canonicals.get(get_speaker_identity_key(alias), {}).items():
            if main_key != get_main_speaker_identity_key(alias) and owner != name:
                rows.append({"kind": "alias_canonical",
                             "variants": sorted([alias, name])})
    return sorted(rows, key=lambda row: (row["kind"], row["variants"]))


def get_cast_from_data(data, *, saved=True, kept=frozenset()):
    """The one cast validator, for a file (load_cast) and an edited list (the
    app's POST /api/cast_list) alike. Returns load_cast's dict without the
    file hash, which only a file has. Readers keep the alias rules that
    admitted existing casts. Builds and edits pass saved=False (#3588). An edit
    also passes the pairs already on disk as ``kept``; those keep the old rule.

    Duplicate labels are refused only when main refused them (the same label
    twice after trim/upper/silent-removal); an accent-only collision main
    loaded is returned in `identity_collisions` for review, not raised."""
    if isinstance(data, dict):          # cast_list.py output: {"cast": [...], "provenance"}
        data = data.get("cast")
    if not isinstance(data, list) or not data:
        raise ValueError("must be a non-empty JSON list")
    names, groups, alias_to_name = [], [], {}
    for item in data:
        if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
                or not get_normalized_speaker_label(item["name"])
                or not isinstance(item.get("aliases", []), list)
                or not all(isinstance(a, str) for a in item.get("aliases", []))):
            raise ValueError(f"bad entry {item!r}")
        name = remove_silent_word_characters(item["name"].strip().upper())
        if not name:
            raise ValueError(f"bad entry {item!r}")
        # Main refused only the same label twice. Refusing by identity key here
        # would also reject case/punctuation pairs main loaded (`MR. SMITH`/
        # `MR SMITH`, `LADY ST CLOUD`/`LADY ST. CLOUD`), so the exact label is
        # the refusal key and `get_cast_identity_collisions` reports only the
        # accent-only duplicates the fold newly created (F2).
        if name in names:
            raise ValueError(f"duplicate canonical cast name: {name}")
        aliases = []
        for alias in item.get("aliases", []):
            alias = remove_silent_word_characters(alias.strip().upper())
            if get_normalized_speaker_label(alias) and alias != name:
                aliases.append(alias)
        names.append(name)
        groups.append([name] + aliases)
        for alias in aliases:
            if not is_cast_alias_allowed(alias, name, saved=saved or (alias, name) in kept):
                raise ValueError(f"protected cast alias: {alias} -> {name}")
            if alias in alias_to_name and alias_to_name[alias] != name:
                raise ValueError(f"duplicate cast alias ownership: {alias}")
            alias_to_name[alias] = name
    for alias, name in alias_to_name.items():
        if alias in names:
            raise ValueError(f"cast alias collides with canonical name: {alias} -> {name}")
    return {"names": names, "alias_groups": groups, "alias_to_name": alias_to_name,
            "known_names": frozenset(names) | frozenset(alias_to_name),
            "identity_collisions": get_cast_identity_collisions(names, alias_to_name)}


def get_cast_alias_pairs(data):
    """The (alias, name) pairs of a cast file that generation reads, or none if it refuses the file."""
    try:
        return frozenset(get_cast_from_data(data)["alias_to_name"].items())
    except (TypeError, ValueError):
        return frozenset()


def default_instruct(entry):
    speaker = (entry.get("speaker") or "").strip().upper()
    return NARRATOR_DEFAULT_INSTRUCT if speaker == "NARRATOR" else CHARACTER_DEFAULT_INSTRUCT


# Silence after the previous line when a line's gap asks for it (#1258). Starting
# values to tune by ear in the listening test, not measurements; "normal" keeps
# tts.get_pause_duration_ms's speaker rule (500 ms, 250 ms same speaker).
GAP_PAUSE_MS = {"cut_off": 60, "beat": 900, "trailing": 700}


def compose_directed_instruct(action, delivery, delivery_direction):
    """The instruct the TTS receives from a directed row: "Reassuring: soft, warm."
    In action_only the delivery note is dropped, testing the verb alone."""
    action = action.strip().rstrip(".")
    label = action[:1].upper() + action[1:]
    if delivery_direction == "action_only":
        return f"{label}."
    return f"{label}: {delivery.strip().rstrip('.')}."


def get_directed_entry(prior, item, delivery_direction):
    """Merge one validated Pass 3 row onto its frozen entry (speaker and text
    stay the prior's). Directed modes keep the raw fields under `direction`
    for review; the TTS reads only `instruct`."""
    entry = {key: value for key, value in prior.items() if key != "instruct_unchecked"}
    if delivery_direction == "off":
        return {**entry, "instruct": item.get("instruct")}
    if delivery_direction == "gaps":
        return {**entry, "instruct": item["instruct"], "direction": {"gap": item["gap"]}}
    return {**entry,
            "instruct": compose_directed_instruct(item["action"], item.get("delivery") or "",
                                                  delivery_direction),
            "direction": {"answers": coerce_index(item.get("answers")),
                          "action": item["action"],
                          "delivery": item.get("delivery"), "gap": item["gap"]}}


def apply_gap_pauses(entries):
    """Return copies with gap suggestions filling only missing pause_after fields.
    Existing choices, including zero and None (the speaker-based default), remain
    authoritative. A materialized suggestion also stays unchanged on later runs.
    """
    result = [dict(entry) if isinstance(entry, dict) else entry for entry in entries]
    for previous, current in itertools.pairwise(result):
        if not isinstance(previous, dict) or not isinstance(current, dict):
            continue
        pause = GAP_PAUSE_MS.get((current.get("direction") or {}).get("gap"))
        if pause is not None:
            if "pause_after" not in previous:
                previous["pause_after"] = pause
            elif previous["pause_after"] is not None:
                # Keep the existing malformed-value refusal without replacing
                # a valid explicit value with the model's suggestion.
                int(previous["pause_after"])
    return result


def get_gap_counts(entries):
    """Count of each gap label, plus entries with none (fallback or nonverbal)."""
    counts = {}
    for entry in entries:
        if isinstance(entry, dict):
            gap = (entry.get("direction") or {}).get("gap") or "none"
            counts[gap] = counts.get(gap, 0) + 1
    return counts


def get_deterministic_named_entry(entry, cast=None):
    """Resolve entries whose speaker is explicit without invoking the LLM."""
    if is_bracket_system_row(entry):
        # The book's choice names the speaker (#2838); a cast alias cannot rename it.
        return {"speaker": SYSTEM_SPEAKER, "text": entry["text"], "bracket_role": "system"}
    if entry.get("type") == "NARRATOR":
        return {"speaker": "NARRATOR", "text": entry["text"]}
    if is_nonverbal_text(entry.get("text")):
        return {"speaker": "NARRATOR", "text": entry["text"]}
    if entry.get("source_label"):
        label = str(entry["source_label"]).strip().rstrip(":")
        return {"speaker": get_cast_speaker(label.upper() if label.strip("?") else "UNKNOWN", cast),
                "text": entry["text"]}
    return None


def get_attribute_pending_entries(indexed_batch, named, deterministic, diagnostic_failures):
    """Return the exact still-pending attribution targets and narrator context."""
    return [(index, entry) for index, entry in indexed_batch
            if (named[index] is None or index in deterministic)
            and not any(failure["pass"] == "attribute" and failure.get("entry") == index
                        for failure in diagnostic_failures)]


class PassExhausted(Exception):
    """A pass-2/3 batch could not produce valid output within its retry budget.
    In testing mode (on_exhaustion='fail') this aborts the book so the real
    failure rate is visible. `last_entries` is the final attempt's parsed
    response (or None): it failed validation, so it must never be used as a
    result, but an evaluator may score it row by row rather than lose the
    whole window."""

    def __init__(self, *args, last_entries=None):
        super().__init__(*args)
        self.last_entries = last_entries


SURROUND_BEFORE_HEADER = ("TEXT BEFORE THIS WINDOW (evidence only; do not attribute "
                          "or return it):")
SURROUND_AFTER_HEADER = ("TEXT AFTER THIS WINDOW (evidence only; do not attribute "
                         "or return it):")


def append_cast_alias_evidence(user_prompt, params, alias_groups=None):
    """Explicit canonical associations even when a custom preset omits {roster}."""
    groups = alias_groups if alias_groups is not None else getattr(params, "cast_alias_groups", None)
    if not getattr(params, "cast_aliases", False) or not groups:
        return user_prompt
    rows = [{"name": group[0], "aliases": group[1:]} for group in groups if group]
    return (user_prompt + "\n\nVALIDATED CAST ALIASES (identity evidence only; "
            "keep narration, UNKNOWN and groups separate):\n" + json.dumps(rows, ensure_ascii=False))


def build_attribute_request(frozen_batch, params, roster,
                            neighbor_contexts=None, surround=None):
    """Build the canonical pass-2 system and user prompts. `surround`
    ({"before", "after"} text from build_window_surround) wraps the unchanged
    body in evidence blocks; None or empty strings leave the prompt exactly as
    it was."""
    sys_prompt, usr_template = load_attribute_prompts()
    has_custom_system = bool(params.attribute_system_prompt or params.system_prompt)
    if params.attribute_system_prompt:
        sys_prompt = params.attribute_system_prompt
    elif params.system_prompt:
        sys_prompt = params.system_prompt
    if params.attribute_user_prompt_template:
        usr_template = params.attribute_user_prompt_template
    elif params.user_prompt_template:
        usr_template = params.user_prompt_template
    if not has_custom_system:
        lang_mode = validate_prompt_language_mode(getattr(params, PROMPT_LANGUAGE_KEY, "off"))
        if lang_mode not in ("off", "auto"):
            sys_prompt = append_step2_pack(sys_prompt, get_language_pack(lang_mode))
    neighbor_contexts = neighbor_contexts or [{} for _ in frozen_batch]
    batch_json = json.dumps([
        {"n": i, "type": e["type"], "text": e["text"], **neighbor_contexts[i]}
        for i, e in enumerate(frozen_batch)], ensure_ascii=False)
    user_prompt = usr_template.format(
        roster=", ".join(roster) or "(none yet)", batch=batch_json)
    return sys_prompt, wrap_window_surround(append_cast_alias_evidence(user_prompt, params), surround)


def wrap_window_surround(user_prompt, surround, instruct=False):
    """Wrap formatted user templates in read-only evidence for either pass."""
    before_header, after_header = SURROUND_BEFORE_HEADER, SURROUND_AFTER_HEADER
    if instruct:
        before_header = "TEXT BEFORE THIS WINDOW (context only; do not write instructions for or return it):"
        after_header = "TEXT AFTER THIS WINDOW (context only; do not write instructions for or return it):"
    before = (surround or {}).get("before") or ""
    after = (surround or {}).get("after") or ""
    if instruct and (surround or {}).get("additional"):
        note = " Adjacent boundary entries are already supplied in JSON and omitted here."
        before_header += note
        after_header += note
    if instruct and (surround or {}).get("before_clipped"):
        before_header += " The beginning is clipped at the character limit."
    if instruct and (surround or {}).get("after_clipped"):
        after_header += " The end is clipped at the character limit."
    if before:
        user_prompt = f"{before_header}\n{before}\n\n{user_prompt}"
    if after:
        user_prompt = f"{user_prompt}\n\n{after_header}\n{after}"
    return user_prompt


# What the attribution pass asks the server to constrain replies to, when
# the profile's structured_output is "auto" (issue #522 s9.1). Validation of
# the CONTENT (index head check, text freeze, roster membership) is unchanged:
# the window schema also fixes the already-frozen narration labels.
ATTRIBUTION_RESPONSE_SCHEMA = {
    "name": "speaker_attribution",
    "schema": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"n": {"type": "integer"}, "speaker": {"type": "string"}},
            "required": ["n", "speaker"],
            "additionalProperties": False,
        },
    },
}

ATTRIBUTION_SCHEMA_POLICY = "portable_default_frozen_narration_v3"


def get_attribution_response_schema(speaker_traits=False, indexes=None):
    """The pass-2 response schema; with per-line traits on, the three optional
    fields are allowed (speaker_traits.get_traits_response_schema). With
    `indexes`, the schema also fixes the row count and the allowed `n` values
    for that window (get_exact_index_schema)."""
    schema = ATTRIBUTION_RESPONSE_SCHEMA
    if speaker_traits:
        from speaker_traits import get_traits_response_schema
        schema = get_traits_response_schema(schema)
    return schema if indexes is None else get_exact_index_schema(schema, indexes)


SPEAKER_MAX_CHARS = 80


def get_exact_index_schema(schema, indexes, *, frozen_entries=None):
    """Keep the portable schema and offer a positional schema to capable servers.

    Draft-7 tuple items bind every position to one physical source index. The
    portable schema remains separate so rejecting tuple validation cannot turn
    off otherwise working structured output. Native validation remains final.
    """
    indexes = list(indexes)
    portable = get_portable_index_schema(
        {key: value for key, value in schema.items() if key != "ordered_schema"},
        indexes, frozen_entries=frozen_entries)
    if indexes:
        portable["ordered_schema"] = {
            **portable["schema"],
            "items": [get_portable_index_schema(portable, [index])["schema"]["items"]
                      for index in indexes],
            "additionalItems": False,
        }
    return portable


def get_portable_index_schema(schema, indexes, *, frozen_entries=None):
    """Fix the row count and allowed indices without requiring tuple support.

    A grammar-constrained server (llama.cpp) then cannot return a wrong row
    count or an out-of-window index. Measured 2026-10-13 on full Alice with
    Qwen3-14B: 39 of 186 Pass 2 replies ran to the output cap, a 1-entry
    window answered with n=0..149 until truncated, ~46 s each (#1167). Uses
    items + enum + minItems/maxItems rather than prefixItems, which more
    strict-schema providers accept; a server that rejects it falls back for
    the run like any schema rejection. Labels are still the model's.

    With frozen entries, narration indexes can only produce NARRATOR. Each
    alternative is a complete object schema so grammar converters cannot
    discard constraints beside an anyOf. Existing alternatives (judge reasons)
    and sparse index selections retain their own fields.

    `speaker` is also capped at SPEAKER_MAX_CHARS: with only the row count
    fixed, a Pass 2 window on a local run (Qwen3-14B, 2026-10-13) answered
    with one name repeated inside a single speaker value until the cap, four
    times, each retry with a larger budget. The longest gold speaker label in any fixture is 52
    characters."""
    indexes = list(indexes)
    original_items = schema["schema"]["items"]
    if frozen_entries is not None or "anyOf" in original_items:
        alternatives = []
        for item in original_items.get("anyOf", [original_items]):
            allowed = item["properties"]["n"].get("enum", indexes)
            selected = [index for index in indexes if index in allowed]
            groups = [(selected, False)]
            if frozen_entries is not None:
                groups = [([index for index in selected
                            if frozen_entries[index]["type"] == "SPOKEN"], False),
                          ([index for index in selected
                            if frozen_entries[index]["type"] != "SPOKEN"], True)]
            for group, narration in groups:
                if not group:
                    continue
                narrowed = get_portable_index_schema(
                    {**schema, "schema": {**schema["schema"], "items": item}}, group)
                narrowed_item = narrowed["schema"]["items"]
                if narration:
                    narrowed_item["properties"]["speaker"] = {
                        **narrowed_item["properties"]["speaker"], "const": "NARRATOR"}
                alternatives.append(narrowed_item)
        if indexes and not alternatives:
            raise ValueError("No attribution schema alternative covers the requested indexes")
        items = (alternatives[0] if len(alternatives) == 1
                 else {"anyOf": alternatives} if alternatives else original_items)
        return {**schema, "schema": {**schema["schema"], "items": items,
                                     "minItems": len(indexes), "maxItems": len(indexes)}}
    items = dict(schema["schema"]["items"])
    properties = {**items["properties"], "n": {"type": "integer", "enum": indexes}}
    if "speaker" in properties:
        properties["speaker"] = {**properties["speaker"], "maxLength": SPEAKER_MAX_CHARS}
    items["properties"] = properties
    return {**schema, "schema": {**schema["schema"], "items": items,
                                 "minItems": len(indexes), "maxItems": len(indexes)}}


# Checks whose refusal of a single line is not evidence the answer is wrong.
# Audited 2026-09-28 against PDNC on the stage-0 books: of the clear cases,
# speaker_not_in_source refused the PDNC speaker every time (Silas Durgan, named
# once; Louisa Gradgrind) and spoken_not_named was wrong 9 of 32, each a quoted
# phrase pass 1 took for speech ("the Hands," / "Scarlet Coat") where the model
# correctly answered that nobody speaks. narrator_renamed was right 29 of 29 and
# is deliberately NOT here.
KEEPABLE_ATTRIBUTION_FAILURES = frozenset({"speaker_not_in_source", "spoken_not_named",
                                        "speaker_contradicts_source_tag"})


PASS2_KEEP_SCOPES = ("line", "batch")


def is_keepable_exhaustion(frozen_batch, last_entries, last_report):
    """Whether a batch's last answer is aligned and failed ONLY keepable checks.

    The one predicate for both keep scopes: 'line' asks it of a single entry,
    'batch' of a whole batch, so the two cannot disagree about what is keepable.
    """
    findings = (last_report or {}).get("findings", [])
    codes = {finding.get("code") or "unknown" for finding in findings}
    if not last_entries or not codes or not codes <= KEEPABLE_ATTRIBUTION_FAILURES:
        return False
    if not all(isinstance(finding.get("entry_number"), int) for finding in findings):
        return False
    return index_head_check(frozen_batch, last_entries)[0]


def get_cast_speaker(speaker, cast=None):
    """Fold an accepted speaker label through the supplied cast."""
    if isinstance(speaker, str):
        # Only the lookup key is upper-cased (#2316). Without a cast hit the
        # caller keeps its own spelling, minus the invisible characters, so a
        # book without them is byte-identical to before this fix.
        key = remove_silent_word_characters(speaker.strip().upper())
        return ((cast or {}).get("alias_to_name") or {}).get(
            key, remove_silent_word_characters(speaker))
    return speaker


def _pair_answers(rows, answers, step, advice="The finished part of the book is saved. Start the run again to continue from there."):
    """-> (row, answer) pairs. A missing answer stops here, before a line can disappear (#3807)."""
    try:
        return list(zip(rows, answers, strict=True))
    except ValueError:
        raise RuntimeError(f"{step} returned {len(answers)} answers for {len(rows)} lines. {advice}") from None


def get_named_from_answer(frozen_batch, ordered, cast=None, speaker_traits=False):
    """The accepted answer as named entries - the one conversion for a passed
    batch and a kept one: frozen text, the model's speaker, a cast alias folded
    to its name ("GRIFFIN" -> THE STRANGER, one voice per character)."""
    out = []
    for f, item in _pair_answers(frozen_batch, ordered, "The speaker step"):
        speaker = strip_roster_alias_echo(item.get("speaker"))
        speaker = get_cast_speaker(speaker, cast)
        named = {**{k: v for k, v in f.items() if k != "type"}, "speaker": speaker}
        # Traits describe a character: a spoken line the model gave to the
        # narrator (kept unchecked) carries none, so NARRATOR gets no tag.
        if (speaker_traits and f.get("type") == "SPOKEN"
                and str(speaker or "").strip().upper() != "NARRATOR"):
            from speaker_traits import get_traits_from_answer
            named.update(get_traits_from_answer(item))
        out.append(named)
    return out


def keep_exhausted_answer(frozen_batch, last_entries, last_report, roster, cast=None,
                          speaker_traits=False):
    """What on_exhaustion='keep' returns for a batch that ran out of retries.

    A batch whose last answer failed ONLY keepable checks keeps that answer:
    every line takes the model's speaker, and only the lines a check named are
    flagged `attribution_unchecked` with their codes. Anything else (unparsed,
    misaligned, an unkeepable check) gets the fallback labels, all flagged.
    The roster gates skip flagged entries, so a kept name cannot spread to
    later batches. The caller decides whether a multi-entry batch may be kept
    (keep scope 'batch') or must be subdivided first (scope 'line').
    """
    codes = sorted({finding.get("code") or "unknown"
                    for finding in (last_report or {}).get("findings", [])}) or ["unparsed"]
    if is_keepable_exhaustion(frozen_batch, last_entries, last_report):
        ordered = index_head_check(frozen_batch, last_entries)[2]
        flagged = {}
        for finding in last_report["findings"]:
            flagged.setdefault(finding["entry_number"] - 1, set()).add(finding["code"])
        kept = get_named_from_answer(frozen_batch, ordered, cast, speaker_traits)
        for index, entry_codes in flagged.items():
            speaker = kept[index].get("speaker")
            kept[index] = {**kept[index],
                           "speaker": speaker.strip() if isinstance(speaker, str)
                           and get_normalized_speaker_label(speaker) else "UNKNOWN",
                           "attribution_unchecked": sorted(entry_codes)}
        print(f"  Attribution exhausted; kept the model's last answer for "
              f"{len(frozen_batch)} entr{'y' if len(frozen_batch) == 1 else 'ies'}, "
              f"{len(flagged)} unchecked ({', '.join(codes)})")
        return kept
    print(f"  Attribution exhausted; labelled {len(frozen_batch)} entr"
          f"{'y' if len(frozen_batch) == 1 else 'ies'} with the fallback ({', '.join(codes)})")
    seeded = [{**{k: v for k, v in e.items() if k != "type"},
               "speaker": "NARRATOR" if e["type"] == "NARRATOR" else "UNKNOWN"}
              for e in frozen_batch]
    return [{**entry, "attribution_unchecked": codes} for entry in
            stabilize_speaker_identities(seeded, established_speakers=roster)["entries"]]


def get_exhausted_runtime_batch_ranges(client, batch, attempts):
    """Return bounded halves when the fallback runtime cannot serve this batch."""
    if (len(batch) > 1 and getattr(client, "switched", False)
            and any(attempt.get("error_category") == "context_budget"
                    or attempt.get("finish_reason") == "length" for attempt in attempts)):
        middle = len(batch) // 2
        return [(0, middle), (middle, len(batch))]
    return []


def is_attribution_outage(attempts):
    """Only a leaf with no HTTP reply throughout its budget is offline."""
    return bool(attempts) and all(
        attempt.get("outcome") == "api_error" and attempt.get("transport_failure")
        for attempt in attempts)


@apply_script_split_policy()
def attribute_batch(client, model_name, frozen_batch, params, roster,
                    max_retries=3, on_exhaustion="fail", neighbor_contexts=None,
                    attempt_observer=None, source_text=None,
                    exhaustion_sink=None, entries_provider=None, surround=None,
                    cast=None, keep_scope="line", speaker_traits=False, roster_traits=None,
                    *, repair_exact_shift=False, targeted_shift_feedback=False,
                    _batch_offset=0):
    """Assign speakers to one batch of frozen {type,text} entries. Enforces the
    text freeze; retries on invalid output. On exhaustion: 'fail' raises
    PassExhausted (testing default); 'fallback' keeps frozen text and labels
    unresolved SPOKEN spans UNKNOWN via stabilize_speaker_identities; 'keep'
    raises for a multi-entry batch (so the caller subdivides) and, at one
    entry, returns keep_exhausted_answer instead of aborting the book. With
    keep_scope='batch' a multi-entry batch whose last answer failed only
    keepable checks is kept whole instead of subdivided (#668: one rejected
    label otherwise costs a halving per level, ~25 requests for 25 lines).
    targeted_shift_feedback is an evaluation-only retry-wording opt-in; it
    does not repair labels or change validation, prompts on first attempts,
    schemas or retry budgets."""
    params = ensure_run_request_params(client, params)
    if getattr(params, "cast_aliases", False) and cast:
        params = replace(params, cast_alias_groups=cast.get("alias_groups"))
    sys_prompt, user_prompt = build_attribute_request(
        frozen_batch, params, roster, neighbor_contexts, surround)
    from pass_quality import (get_attribution_tag_proofs, get_attribution_snapshot_digest,
                              get_attribution_tag_evidence_projection,
                              get_exact_attribution_shift_repair)
    if (repair_exact_shift and entries_provider is not None
            and not getattr(entries_provider, "supports_attribution_transform", False)):
        raise ValueError("This attribution provider does not support exact-shift transforms")
    known_names = set((cast or {}).get("known_names") or ())
    established_names = set(roster or ())
    aliases = (cast or {}).get("alias_to_name") or {}
    if repair_exact_shift:
        proofs, continuations = get_attribution_tag_proofs(
            frozen_batch, source_text, established_names | known_names, aliases)
        tag_evidence = get_attribution_tag_evidence_projection(proofs, continuations)
        snapshot = get_attribution_snapshot_digest([
            frozen_batch, sorted(established_names), sorted(known_names), aliases])
    else:
        tag_evidence = get_attribution_tag_evidence(
            frozen_batch, source_text, established_names | known_names, aliases)
    validated = {}
    attempts = []

    def observe(attempt):
        attempts.append(attempt)
        if attempt_observer:
            attempt_observer(attempt)

    def get_quality(entries):
        report = validate_attribution(frozen_batch, entries, source_text,
                                      known_names=known_names,
                                      tag_evidence=tag_evidence,
                                      speaker_aliases=aliases,
                                      established_names=established_names)
        return (get_attribution_shift_feedback_report(frozen_batch, entries, report)
                if targeted_shift_feedback else report)

    def transform(entries):
        # Keep original parsed evidence even when a later provider gate rejects
        # the native-valid copied candidate. No candidate enters keep/fallback.
        from copy import deepcopy
        validated["last"] = deepcopy(entries)
        validated["last_report"] = get_quality(entries)
        if getattr(entries_provider, "fills_immutable_narration", False):
            # Sparse providers own narration expansion and its stricter gate;
            # never repair raw named narration before that refusal runs.
            return {"entries": entries, "raw_native_report": validated["last_report"]}
        prepared = get_exact_attribution_shift_repair(
            frozen_batch, entries, source_text, proofs, tag_evidence, snapshot,
            known_names=known_names, established_names=established_names,
            speaker_aliases=aliases, speaker_traits=speaker_traits)
        return {**prepared, "raw_native_report": validated["last_report"]}

    def validate(entries):
        report = get_quality(entries)
        if not repair_exact_shift or "last" not in validated:
            validated["last"] = entries
            validated["last_report"] = report
        if report["passed"] and not repair_exact_shift:
            validated["ordered"] = index_head_check(frozen_batch, entries)[2]
        return report

    def decide_retry(quality, repeat_evidence):
        if (len(frozen_batch) > 1 and attempts
                and attempts[-1].get("finish_reason") != "length"
                and any(finding.get("code") == "alignment_violated"
                        and finding.get("expected_entries") != finding.get("returned_entries")
                        for finding in quality.get("findings", []))):
            return "split"
        return "retry"

    call_params = replace(params, temperature=(params.attribute_temperature
                                               if params.attribute_temperature is not None
                                               else params.temperature),
                          response_schema=get_attribution_response_schema(
                              speaker_traits, range(len(frozen_batch))))
    call_params = bound_index_request_params(call_params, len(frozen_batch),
                                             ATTRIBUTE_TOKENS_PER_ENTRY)
    # entries_provider REPLACES ONLY THE LLM CALL. Everything that makes this
    # function safe - validate_attribution's text freeze, the index_head_check
    # binding, the exhaustion path - is shared by any provider, so an
    # alternative attribution strategy cannot quietly skip them. Default None
    # uses the canonical attribution prompt and the same role-bound schema.
    transform_kwargs = {"transform_entries": transform} if repair_exact_shift else {}
    if entries_provider is None:
        call_params = replace(call_params, response_schema=get_exact_index_schema(
            call_params.response_schema, range(len(frozen_batch)), frozen_entries=frozen_batch))
        named = call_llm_for_entries(
            client, model_name, sys_prompt, user_prompt, call_params,
            log_name="llm_responses.log", label="ATTRIBUTE",
            max_retries=max_retries, validate_entries=validate,
            attempt_observer=observe, retry_decider=decide_retry, **transform_kwargs)
    else:
        # A provider also receives frozen_batch, because a strategy that
        # serialises WITHOUT a second model has to build {n, head, speaker}
        # itself. It still returns through the same validator below.
        named = entries_provider(
            client, model_name, sys_prompt, user_prompt, call_params,
            log_name="llm_responses.log", label="ATTRIBUTE",
            max_retries=max_retries, validate_entries=validate,
            attempt_observer=observe, retry_decider=decide_retry,
            frozen_batch=frozen_batch, **transform_kwargs,
            # what a provider that rebuilds the prompt its own way needs: the
            # roster and contexts the canonical prompt was built from, and the
            # surrounding text when the user asked for it
            roster=roster, neighbor_contexts=neighbor_contexts, surround=surround,
            # established [gender, age] per speaker, only with per-line traits on
            **({"roster_traits": roster_traits} if roster_traits else {}))
    if named:
        # The model returned only {n, head, speaker} (never full text, so it can't
        # corrupt it). Bind by the validated index order and keep the frozen text
        # byte-exact; take only the assigned speaker.
        if repair_exact_shift:
            ordered = index_head_check(frozen_batch, named)[2]
            if ordered is None or not get_quality(named)["passed"]:
                raise RuntimeError("returned attribution lost its accepted native binding")
            accepted_metadata = next((attempt["accepted_entry_transform"]
                                      for attempt in reversed(attempts)
                                      if attempt.get("outcome") == "accepted"
                                      and "accepted_entry_transform" in attempt), None)
            if (accepted_metadata is not None and accepted_metadata.get("answer_sha256")
                    != get_attribution_snapshot_digest(named)):
                raise RuntimeError("returned attribution differs from the accepted transform")
        else:
            ordered = validated.get("ordered")
        if ordered is None:
            raise RuntimeError("validated attribution response lost its index binding")
        return get_named_from_answer(frozen_batch, ordered, cast, speaker_traits)
    ranges = get_exhausted_runtime_batch_ranges(client, frozen_batch, attempts)
    if ranges:
        combined = []
        for start, end in ranges:
            combined.extend(attribute_batch(
                client, model_name, frozen_batch[start:end], params, roster,
                max_retries=max_retries, on_exhaustion=on_exhaustion,
                neighbor_contexts=(neighbor_contexts[start:end] if neighbor_contexts else None),
                attempt_observer=attempt_observer, source_text=source_text,
                exhaustion_sink=exhaustion_sink, entries_provider=entries_provider,
                surround=surround, cast=cast, keep_scope=keep_scope,
                speaker_traits=speaker_traits, roster_traits=roster_traits,
                repair_exact_shift=repair_exact_shift,
                targeted_shift_feedback=targeted_shift_feedback,
                _batch_offset=_batch_offset + start))
        return combined
    if exhaustion_sink is not None:
        # Positions refer to the caller's batch, even through nested splits.
        # A later sibling can succeed and replace the global latest attempt.
        outage = attempts[-1] if is_attribution_outage(attempts) else None
        exhaustion_sink.extend((_batch_offset + i, outage) for i in range(len(frozen_batch)))
    if on_exhaustion == "keep" and (
            len(frozen_batch) == 1
            or (keep_scope == "batch" and is_keepable_exhaustion(
                frozen_batch, validated.get("last"), validated.get("last_report")))):
        return keep_exhausted_answer(frozen_batch, validated.get("last"),
                                     validated.get("last_report"), roster, cast, speaker_traits)
    if on_exhaustion in ("fail", "keep"):
        raise PassExhausted(f"attribution failed for a {len(frozen_batch)}-entry batch",
                            last_entries=validated.get("last"))
    seeded = [{**{k: v for k, v in e.items() if k != "type"},
               "speaker": "NARRATOR" if e["type"] == "NARRATOR" else "UNKNOWN"}
              for e in frozen_batch]
    return stabilize_speaker_identities(seeded, established_speakers=roster)["entries"]


def build_instruct_request(prior_batch, params, neighbor_contexts=None, surround=None):
    """Build the canonical pass-3 system and user prompts."""
    direction = getattr(params, "delivery_direction", "off")
    sys_prompt, usr_template = load_instruct_prompts(direction)
    # Explicit fields hold the selected format's preset. Legacy generic
    # fallbacks apply only to ordinary instructions, never experimental modes.
    if params.instruct_system_prompt:
        sys_prompt = params.instruct_system_prompt
    elif direction == "off" and params.system_prompt:
        sys_prompt = params.system_prompt
    if params.instruct_user_prompt_template:
        usr_template = params.instruct_user_prompt_template
    elif direction == "off" and params.user_prompt_template:
        usr_template = params.user_prompt_template
    neighbor_contexts = neighbor_contexts or [{} for _ in prior_batch]
    batch_json = json.dumps([
        {"n": i, "speaker": e["speaker"], "text": e["text"], **neighbor_contexts[i]}
        for i, e in enumerate(prior_batch)], ensure_ascii=False)
    return sys_prompt, wrap_window_surround(usr_template.format(batch=batch_json), surround, instruct=True)


def instruct_batch(client, model_name, prior_batch, params, max_retries=3,
                   neighbor_contexts=None, exhaustion_sink=None,
                   attempt_observer=None, source_entries=None, source_indices=None,
                   instruct_context_chars=0):
    """Add instruct to one batch of {speaker,text} entries. Enforces the freeze
    on text+speaker. On exhaustion, attaches a default instruct per entry so
    pass 3 never fails the book."""
    params = ensure_run_request_params(client, params)
    validate_instruct_context_chars(instruct_context_chars, params)
    if instruct_context_chars and (source_entries is None or source_indices is None):
        raise ValueError("Instruction surround requires source entries and indices")
    if instruct_context_chars:
        if (len(source_indices) != len(prior_batch)
                or any(isinstance(index, bool) or not isinstance(index, int)
                       or not 0 <= index < len(source_entries) for index in source_indices)
                or len(set(source_indices)) != len(source_indices)
                or any(not isinstance(source_entries[index], dict)
                       or any(entry.get(key) != source_entries[index].get(key)
                              for key in ("speaker", "text"))
                       for index, entry in zip(source_indices, prior_batch))):
            raise ValueError("Instruction entries must match their physical source indices")
        contexts = get_missing_entry_contexts(source_entries, source_indices)
        if neighbor_contexts is not None:
            if len(neighbor_contexts) != len(contexts):
                raise ValueError("Instruction neighbour contexts must match the target entries")
            for provided, physical in zip(neighbor_contexts, contexts):
                if (not isinstance(provided, dict)
                        or any(key in provided and provided[key] != physical.get(key)
                               for key in ("previous_context", "next_context"))):
                    raise ValueError("Instruction neighbours must match the physical source")
            contexts = [{**provided, **physical}
                        for provided, physical in zip(neighbor_contexts, contexts)]
        neighbor_contexts = contexts
    surround = build_instruct_surround(source_entries, source_indices, instruct_context_chars)
    sys_prompt, user_prompt = build_instruct_request(
        prior_batch, params, neighbor_contexts, surround)
    validated = {}

    direction = getattr(params, "delivery_direction", "off")

    def validate(entries):
        report = validate_instruct(prior_batch, entries, direction)
        if report["passed"]:
            validated["ordered"] = index_head_check(prior_batch, entries)[2]
        return report

    call_params = replace(params, temperature=(params.instruct_temperature
                                               if params.instruct_temperature is not None
                                               else params.temperature))
    call_params = bound_index_request_params(call_params, len(prior_batch),
                                             INSTRUCT_TOKENS_PER_ENTRY)
    attempts = []

    def observe(attempt):
        attempts.append(attempt)
        if attempt_observer:
            attempt_observer(attempt)

    annotated = call_llm_for_entries(
        client, model_name, sys_prompt, user_prompt, call_params,
        log_name="llm_responses.log", label="INSTRUCT", max_retries=max_retries,
        validate_entries=validate, attempt_observer=observe)
    if annotated:
        # The model returned only {n, head, instruct} (or its direction fields).
        # Keep speaker+text byte-exact from prior (bound by validated index
        # order); take only the direction.
        ordered = validated.get("ordered")
        if ordered is None:
            raise RuntimeError("validated instruct response lost its index binding")
        return [get_directed_entry(p, item, direction) for p, item in zip(prior_batch, ordered)]
    ranges = get_exhausted_runtime_batch_ranges(client, prior_batch, attempts)
    if ranges:
        combined = []
        for start, end in ranges:
            combined.extend(instruct_batch(
                client, model_name, prior_batch[start:end], params,
                max_retries=max_retries,
                neighbor_contexts=(get_missing_entry_contexts(
                    source_entries, source_indices[start:end]) if instruct_context_chars else
                    get_missing_entry_contexts(
                        prior_batch, list(range(start, end)), neighbor_contexts=neighbor_contexts)),
                exhaustion_sink=exhaustion_sink, attempt_observer=attempt_observer,
                source_entries=source_entries,
                source_indices=(source_indices[start:end] if source_indices is not None else None),
                instruct_context_chars=instruct_context_chars))
        return combined
    if exhaustion_sink is not None:
        exhaustion_sink.append(True)
    return [{**e, "instruct": default_instruct(e), "instruct_unchecked": True}
            for e in prior_batch]


def get_delivery_review_info(entries):
    """Return 1-based locations of actual pass-3 fallback instructions."""
    indices = [index + 1 for index, entry in enumerate(entries)
               if isinstance(entry, dict) and entry.get("instruct_unchecked") is True]
    return {"count": len(indices), "entries": indices}


def retry_delivery_instructions(client, model_name, entries, params,
                                cancel_check=None, attempt_observer=None, instruct_context_chars=0):
    """Retry only marked delivery entries, retaining frozen text and context.

    Returns new rows; publication and its book/snapshot guard belong to the
    caller. The original generation passes and checkpoint are not invoked.
    """
    validate_instruct_context_chars(instruct_context_chars, params)
    result = [dict(entry) for entry in entries]
    pending = [entry if entry.get("instruct_unchecked") is True else None
               for entry in result]
    for indexed_batch in iter_unique_entry_batches(pending):
        work = [indexed_batch]
        while work:
            if cancel_check:
                cancel_check()
            current = work.pop(0)
            batch = [entry for _, entry in current]
            contexts = get_missing_entry_contexts(
                entries, [index for index, _ in current])
            request_params = ensure_run_request_params(client, params)
            validate_instruct_context_chars(instruct_context_chars, request_params)
            indices = [index for index, _ in current]
            surround = build_instruct_surround(entries, indices, instruct_context_chars)
            if (len(current) > 1 and not does_instruct_batch_fit_context(
                    batch, request_params, contexts, surround)):
                midpoint = len(current) // 2
                work[0:0] = [current[:midpoint], current[midpoint:]]
                continue
            if instruct_context_chars and not does_instruct_batch_fit_context(
                    batch, request_params, contexts, surround):
                raise TokenBudgetError("One instruction entry plus context/output does not fit; use a capable endpoint.")
            attempts = []

            def observe(attempt, attempts=attempts):
                attempts.append(attempt)
                if attempt_observer:
                    attempt_observer(attempt)

            exhausted = []
            updated = instruct_batch(
                client, model_name, batch, request_params,
                neighbor_contexts=contexts, exhaustion_sink=exhausted,
                attempt_observer=observe,
                **({"source_entries": entries, "source_indices": indices,
                    "instruct_context_chars": instruct_context_chars} if instruct_context_chars else {}))
            if cancel_check:
                cancel_check()
            if (exhausted and attempts and all(
                    attempt.get("outcome") == "api_error" for attempt in attempts)):
                raise RuntimeError("instruct LLM unavailable; refusing fallback output")
            for (index, _), entry in _pair_answers(
                    current, updated, "The delivery step", "The script was not changed. Start the retry again."):
                result[index] = entry
    if getattr(params, "delivery_direction", "off") != "off":
        result = apply_gap_pauses(result)
    return result


def does_request_fit_context(system_prompt, user_prompt, params, output_tokens,
                             allow_retry_growth=False):
    """Use the production token-budget helper for the full assembled request."""
    try:
        available = get_effective_max_tokens(
            params.hard_max_tokens if allow_retry_growth else params.max_tokens, params.context_length,
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": user_prompt}],
            params.hard_max_tokens, scale_to_context=False,
            max_input_tokens=params.max_input_tokens)
    except TokenBudgetError:
        return False
    return available >= output_tokens + max(0, params.reasoning_allowance or 0)


def does_instruct_batch_fit_context(prior_batch, params, neighbor_contexts=None, surround=None):
    """Return whether an instruction request has room for a plausible response."""
    system_prompt, user_prompt = build_instruct_request(prior_batch, params, neighbor_contexts, surround)
    return does_request_fit_context(system_prompt, user_prompt, params,
                                    max(256, 48 * len(prior_batch)))


def check_deterministic_instruct_budget(regions, params, target_chars, context_chars):
    """Refuse only requests whose frozen text cannot fit even with empty names.

    This lower bound is for fresh deterministic segmentation, not unresolved
    Pass-1 placeholders. Real speaker names and metadata can only add cost.
    Runtime still checks every actual request and its serving profile.
    """
    entries = [{"speaker": "", "text": entry["text"]} for entry in regions]
    params = replace(params, reasoning_allowance=0)
    for indexed in iter_unique_entry_batches(entries, target_chars=target_chars):
        pending = [(index, entry) for index, entry in indexed
                   if not is_nonverbal_text(entry["text"])]
        work = [pending] if pending else []
        while work:
            current = work.pop(0)
            indices = [index for index, _ in current]
            if does_instruct_batch_fit_context(
                    [entry for _, entry in current], params,
                    get_missing_entry_contexts(entries, indices),
                    build_instruct_surround(entries, indices, context_chars)):
                continue
            if len(current) == 1:
                raise TokenBudgetError("Step 3 frozen text plus context/output cannot fit even before attribution; reduce extra context or use a capable endpoint.")
            midpoint = len(current) // 2
            work[0:0] = [current[:midpoint], current[midpoint:]]


def get_attribute_sizing_request(batch, params, roster, contexts, surround,
                                 variant="default", texts=None, cast=None, roster_traits=None):
    """Build the same selected prompt for planning and character-mode fitting."""
    if variant not in (None, "default") or texts:
        from attribution_prompt_variants import build_variant_request
        return build_variant_request(
            variant or "default", batch, params, roster,
            alias_groups=(cast or {}).get("alias_groups"), neighbor_contexts=contexts,
            surround=surround, texts=texts, roster_traits=roster_traits)
    if getattr(params, "cast_aliases", False) and cast:
        params = replace(params, cast_alias_groups=cast.get("alias_groups"))
    return build_attribute_request(batch, params, roster, contexts, surround)


_WS_ENTRY_GAP = re.compile(r'[\s"“”「」『』]*')


def drop_whitespace_entries(entries, chunk):
    """-> (entries without formatting-only units, the drop records).

    A model shown one paragraph per line sometimes returns the line break
    between two quotations as its own unit - {"type": "NARRATOR", "text":
    "\n"} (#628). That is not dropped content, and finding #7 (an empty unit
    must reach the gate, because it may be a lost line) still holds: a unit is
    dropped ONLY when the source text between its neighbours is itself nothing
    but whitespace and quote marks, checked against the chunk. Any unit whose
    neighbours cannot be located, or with real text between them, is kept for
    the gate's empty_text finding. Pure: returns new lists."""
    kept, dropped, cursor = [], [], 0
    texts = [str(e.get("text") or "") if isinstance(e, dict) else "" for e in entries]
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or texts[i].strip():
            kept.append(entry)
            if isinstance(entry, dict) and texts[i].strip():
                found = chunk.find(texts[i].strip(), cursor)
                if found >= 0:
                    cursor = found + len(texts[i].strip())
            continue
        prev_text = texts[i - 1].strip() if i > 0 else ""
        next_text = next((t.strip() for t in texts[i + 1:] if t.strip()), "")
        prev_end = cursor if prev_text else 0
        next_start = chunk.find(next_text, prev_end) if next_text else len(chunk)
        gap = chunk[prev_end:next_start] if next_start >= 0 else None
        if gap is not None and _WS_ENTRY_GAP.fullmatch(gap):
            dropped.append({"entry_number": i + 1, "code": "dropped_whitespace_entry"})
            continue
        kept.append(entry)
    return kept, dropped


def get_segment_auto_quote_policy(params, plan=None):
    """Return the active Auto quote-role policy, or False when this mode does not use it."""
    if isinstance(params, Mapping):
        segmentation = params.get("segmentation")
        quoted = bool(params.get("quoted_must_be_spoken"))
        unquoted = bool(params.get("unquoted_must_be_narrator"))
        policy = get_auto_quote_policy(plan) if plan is not None else params.get("auto_quote_roles", False)
    else:
        segmentation = params.segmentation
        quoted = params.quoted_must_be_spoken
        unquoted = params.unquoted_must_be_narrator
        policy = get_auto_quote_policy(plan) if plan is not None else params.auto_quote_roles
    return get_auto_quote_gate_policy(segmentation, quoted, unquoted, policy)


def _is_grounded_quote_policy(policy):
    return is_attached_auto_quote_policy(policy) or policy == GROUNDED_AUTO_QUOTE_ROLES


def get_auto_segment_prompt(system_prompt):
    return (system_prompt.rstrip() + "\n\nFor this passage, override the mechanical quote rule. "
            "Distinguish dialogue from quoted words used in narration. Keep quoted modifiers, "
            "names used as labels and inscriptions in NARRATOR. Spoken lines, quoted thoughts, "
            "and mimicked speech in either single or double quotes remain SPOKEN. "
            "Preserve every source word in order, including the reporting clause.")


def get_segment_analysis(chunk, params, analysis=None):
    """Include bracket context on standalone attempts as well as book runs."""
    roles = getattr(params, "bracket_roles", None)
    if (roles and roles.get("angle", "narration") != "narration" and "<" in chunk
            and "html_lines" not in (analysis or {}) and not (analysis or {}).get("initial_depth")):
        return next(iter_chunk_quote_analyses([chunk], auto_quote_roles=get_segment_auto_quote_policy(params),
                                              bracket_roles=roles, style=params.quotation_style))
    return analysis or next(iter_chunk_quote_analyses(
        [chunk], auto_quote_roles=get_segment_auto_quote_policy(params), style=getattr(params, "quotation_style", None)))


def apply_segment_gate_controls(system_prompt, params, *, chunk=None, quote_analysis=None):
    """Keep the prompt, preflight and context retry on the same HTML decision."""
    if chunk and getattr(params, "bracket_roles", None):
        quote_analysis = get_segment_analysis(chunk, params, quote_analysis)
    prompt = get_quote_gate_prompt(system_prompt, params, chunk=chunk, quote_analysis=quote_analysis)
    return prompt + get_html_hint_prompt((quote_analysis or {}).get("html_hints")) + get_model_system_prompt(params)


def get_quote_gate_prompt(system_prompt, params, *, chunk=None, quote_analysis=None):
    """Append the run's quote-policy override to the active pass-1 prompt."""
    if chunk and get_segment_auto_quote_policy(params):
        analysis = quote_analysis or next(iter_chunk_quote_analyses(
            [chunk], auto_quote_roles=params.auto_quote_roles, style=params.quotation_style))
        if analysis.get("auto_quote_spans"):
            return get_auto_segment_prompt(system_prompt)
    if params.quoted_must_be_spoken and params.unquoted_must_be_narrator:
        return system_prompt
    rules = [
        ("Quoted text MUST be SPOKEN."
         if params.quoted_must_be_spoken else
         "Quoted text is not required to be SPOKEN; decide from its meaning."),
        ("Unquoted text MUST be NARRATOR."
         if params.unquoted_must_be_narrator else
         "Unquoted text is not required to be NARRATOR; decide from its meaning."),
    ]
    return (system_prompt.rstrip()
            + "\n\nRUN-SPECIFIC FIDELITY GATE CONTROLS (override any conflicting "
              "quote-classification rule above):\n- " + "\n- ".join(rules))


def get_segment_user_prompt(prompt, analysis):
    """Keep reference text outside the target, including for custom templates."""
    tail = (analysis or {}).get("previous_quote_tail")
    if not tail:
        return prompt
    guidance = ("The text may continue it or resume narration after a missing closing mark."
                if analysis.get("unmarked_start") else "The text continues it.")
    return (f"The previous passage ended inside a quotation. {guidance} Use this previous ending "
            "only for context. Do not return it.\n" + tail + "\n\n" + prompt)


def get_segment_request_prompts(params, *, chunk=None, quote_analysis=None, payload_text=None):
    """Resolve the ordinary Pass 1 request for generation and budget estimates."""
    sys_prompt, usr_template = load_segment_prompts()
    has_custom_system = bool(params.segment_system_prompt or params.system_prompt)
    if params.segment_system_prompt:
        sys_prompt = params.segment_system_prompt
    elif params.system_prompt:
        sys_prompt = params.system_prompt
    if params.segment_user_prompt_template:
        usr_template = params.segment_user_prompt_template
    elif params.user_prompt_template:
        usr_template = params.user_prompt_template
    if not has_custom_system:
        lang_mode = validate_prompt_language_mode(getattr(params, PROMPT_LANGUAGE_KEY, "off"))
        if lang_mode not in ("off", "auto"):
            active_pack = get_language_pack(lang_mode)
            if active_pack is not None:
                sys_prompt = append_step1_pack(
                    sys_prompt, active_pack,
                    american_copy=uses_american_copy_payload(
                        params, quote_analysis=quote_analysis, payload_text=payload_text))
    sys_prompt = apply_segment_gate_controls(sys_prompt, params, chunk=chunk, quote_analysis=quote_analysis)
    if getattr(params, "literal_source_preserving", False):
        from literal_prompts import get_literal_system_prompt
        sys_prompt = get_literal_system_prompt(sys_prompt)
    return sys_prompt, usr_template


def validate_segment_for_params(source_text, entries, params, quote_analysis=None):
    """Run pass 1's shared fidelity gate with the current quote controls (Rule 15)."""
    return validate_segment_for_controls(
        source_text, entries, quote_analysis=quote_analysis,
        auto_quote_roles=get_segment_auto_quote_policy(params),
        bracket_roles=getattr(params, "bracket_roles", None),
        model_system=is_model_system_allowed(params),
        quoted_must_be_spoken=params.quoted_must_be_spoken,
        unquoted_must_be_narrator=params.unquoted_must_be_narrator,
        literal_source_preserving=bool(getattr(params, "literal_source_preserving", False)))


def _is_row_mark_paragraph_final_closer(chunk, row, index, predicate=None):
    """Is the `“` at `row[index]` a misprinted closer wherever the chunk holds `row`? (#2807)

    The row alone cannot show the blank lines around the mark, so each
    verbatim copy of the row in the chunk is read with `predicate`,
    `is_paragraph_final_closer` by default. `is_paragraph_initial_opener`
    reads a `”` printed as an opener the same way (#2815). A row the chunk
    does not hold verbatim is left as it is.
    """
    predicate = predicate or is_paragraph_final_closer
    at = chunk.find(row)
    if at == -1:
        return False
    while at != -1:
        if not predicate(chunk, at + index):
            return False
        at = chunk.find(row, at + 1)
    return True


def _strip_kept_speech_marks(chunk, entries, reading):
    """-> (entries, numbers) without the outer delimiters that speech rows kept, and the numbers of those rows (#3786).

    The source shows which marks are delimiters: the opener and the closer of an outer quotation, and a mark that opens
    a later paragraph of it. An apostrophe at the edge of a row is none of them, so it stays. So do the marks of a
    pause, which the gate compares. A row inside one pair of other marks has its own repair.

    Where the marks leave the end of a speech open, the reply shows whether it means a delimiter. It keeps the opener
    too, and no speech follows directly. A last mark that can be an apostrophe stays, because the closer can be lost.
    """
    openers, closers, open_ends, open_ranges = set(), set(), {}, []
    for start, end, reopened in reading.get("single_speeches", ()):
        openers.update((start, *reopened))
        closers.add(end)
    for start, stop, ends, runs_on, _ in reading.get("open_single_ranges", ()):
        openers.add(start)
        open_ranges.append((start, stop - 1))
        if runs_on and ends and not chunk[ends[-1] + 1:stop].strip() and is_apostrophe_shaped(chunk, ends[-1]):
            ends = ends[:-1]
        open_ends.update(dict.fromkeys(ends, start))
    get_reach = get_range_reach((start, end) for start, end, _ in reading.get("single_speeches", ()))
    get_open_reach = get_range_reach(open_ranges)
    later = {}
    for start, end, reopened in reading.get("outer_quote_pairs", ()):
        # A quotation inside a longer speech keeps its marks.
        if not is_nonverbal_text(chunk[start + 1:end]) and start >= get_reach(start + 1):
            if start < get_open_reach(start + 1):
                later.update({start: end})  # It is a speech of its own only where the reply has ended the one before.
            else:
                openers.update((start, *reopened))
                closers.add(end)
    rows, numbers, kept, narrated, cursor = [], set(), set(), -1, 0
    for number, entry in enumerate(entries, 1):
        text = str(entry.get("text") or "").strip()
        at = chunk.find(text, cursor) if text else -1
        if at >= 0:
            cursor = at + len(text)
            if entry.get("type") == "NARRATOR":
                narrated = get_open_reach(cursor)
            elif at in later and at < narrated:
                openers.add(at)
                closers.add(later[at])
            if entry.get("type") == "SPOKEN" and (text[0], text[-1]) not in PAIRED:
                kept.update({at} & openers)
                is_delimiter = cursor - 1 in closers or (
                    open_ends.get(cursor - 1) in kept
                    and not any(row.get("type") == "SPOKEN" for row in entries[number:number + 1]))
                body = text[at in openers:len(text) - is_delimiter].strip()
                if body != text:
                    entry = {**entry, "text": body}
                    numbers.add(number)
        rows.append(entry)
    return rows, numbers


@apply_script_split_policy()
def _call_segment(client, model_name, chunk, sys_prompt, user_prompt, params,
                  label, max_retries, near_miss_sink, validate=None,
                  attempt_observer=None, retry_decider=None, quote_analysis=None, piece_start=0):
    """Shared body for every pass-1 segment call (plain and context-rescue):
    the segment repair transform, the segment fidelity gate (optionally wrapped),
    and trigram-only near-miss capture. Callers build sys_prompt/user_prompt so
    the two paths can't diverge in how they invoke the gate (findings #10, #11)."""
    marks, first_analysis = (quote_analysis or {}).get("marks"), quote_analysis
    if validate is None:
        validate = lambda entries: validate_segment_for_params(
            chunk, entries, params, quote_analysis=quote_analysis)
    # Include per-line JSON overhead while keeping both requests and retries
    # bounded, so short lines fit without letting a weak model expand forever.
    source_words = max(1, len(chunk.split()))

    def get_bounded_params(allowance):
        ceiling = resolve_completion_ceiling(
            source_words, params, reasoning_allowance=allowance, source_text=chunk)
        ceiling = min(params.request_output_ceiling or ceiling, ceiling)
        return replace(
            params, max_tokens=min(params.max_tokens, ceiling),
            hard_max_tokens=min(params.hard_max_tokens, ceiling),
            request_output_ceiling=ceiling, reasoning_allowance=allowance,
            temperature=(params.segment_temperature
                         if params.segment_temperature is not None else params.temperature))

    bounded_params = get_bounded_params(params.reasoning_allowance)

    def get_reasoning_retry_params(tokens):
        # The run observer has already counted this reply. Standalone segment
        # calls without a run observer can still learn from their first trace.
        allowance = params.reasoning_allowance
        if not allowance:
            observed = ReasoningAllowance()
            observed.observe(tokens, truncated=True)
            allowance = observed.current()
        if allowance > bounded_params.reasoning_allowance:
            return get_bounded_params(allowance)

    def repair(entries):
        nonlocal chunk, quote_analysis
        if not marks:
            return repair_rows(entries)
        chunk, rows, quote_analysis = get_marks_reading(chunk, entries, first_analysis)
        if quote_analysis.get("wrong_speech_end"):
            return {"entries": entries, "changes": []}  # Without its marks this reply would look like a right one.
        repaired = repair_rows(rows)
        repaired.setdefault("changes", []).extend(
            {"entry_number": number, "code": "stripped_dialogue_delimiters"}
            for number, (old, new) in enumerate(zip(entries, rows, strict=True), 1) if len(new["text"]) < len(old["text"].strip()))
        return {**repaired, "entries": respell_marks(repaired["entries"], marks.text)}

    def repair_rows(entries):
        repaired = repair_typed(entries)
        # Save the text of the book where the reply only types it another way (#3784), and its scene dividers (#3271).
        if get_segment_auto_quote_policy(params) is True:
            spelled = get_book_spelled_rows(chunk, entries, quote_analysis or {})
        else:
            spelled = get_divider_reconciled_rows(
                chunk, entries, quote_analysis, unquoted_must_be_narrator=params.unquoted_must_be_narrator)
        if spelled is not entries:
            respelled = repair_typed(spelled)
            if validate_segment_for_params(chunk, respelled["entries"], params, quote_analysis=quote_analysis)["passed"]:
                typed = {id(row) for row in entries}
                changed = ({"entry_number": number, "code": "restored_book_spelling"}
                           for number, row in enumerate(spelled, 1) if id(row) not in typed)
                respelled.setdefault("changes", []).extend(changed)
                return respelled
        return repaired

    def repair_typed(entries):
        repaired = build_deterministic_repair(
            entries, chunk, merge_empty_into_pause=False)
        without_ws, ws_dropped = drop_whitespace_entries(repaired["entries"], chunk)
        if ws_dropped:
            repaired["entries"] = without_ws
            repaired.setdefault("changes", []).extend(ws_dropped)
        # A truthful model reply can keep the quotation marks on a modifier.
        # Splitting it mechanically would undo the source-grounded role decision.
        policy = get_segment_auto_quote_policy(params)
        reading = quote_analysis or {}
        if is_model_system_allowed(params):
            reading = get_system_quote_analysis(chunk, repaired["entries"], reading,
                                                auto_quote_roles=policy)
        stripped = ()
        if policy is True and not marks:
            repaired["entries"], stripped = _strip_kept_speech_marks(chunk, repaired["entries"], reading)
            repaired.setdefault("changes", []).extend(
                {"entry_number": number, "code": "stripped_dialogue_delimiters"} for number in sorted(stripped))
        spans = get_auto_quote_reply_spans(reading.get("system_masked_source", chunk), reading, policy)
        if spans and policy and matches_auto_quote_roles(
                chunk, repaired["entries"], spans, reading.get("auto_quote_continuations", ())):
            return repaired
        # A spoken row may still carry its outer marks beside a narrated
        # hint. Repair those marks without retyping the narrator's words.
        keep_roles = (spans and is_attached_auto_quote_policy(policy)) or reading.get("html_attributes")
        if keep_roles and policy is not True:
            return repaired
        adopted = [*((start, end) for _, start, end, _ in reading.get("adopted_single_quote_spans", ())),
                   *((start, end) for start, end, *_ in (*reading.get("single_speeches", ()),
                                                         *reading.get("open_single_ranges", ())))]
        # A narrator row can hold a credit and the lines beside it. Its quotation marks belong to the credit.
        narrator_quote_ranges = list(reading.get("dash_credit_ranges", ()))
        # Where a dash turn defers its roles, keep the model's exact narrator marks for validation.
        if reading.get("unverified_dash"):
            narrator_quote_ranges.extend(dash_line_unverified_tails(chunk))
        narrator_quote_ranges.extend(
            (start, end) for start, end, speech_first in reading.get("reply_ranges", ())
            if not speech_first and chunk.startswith(("—", "–", "--"), start))
        narrator_marks = {at for start, end in narrator_quote_ranges for at in range(start, end)
                          if chunk[at] in QUOTE_MARKS or chunk[at] == "”"}
        cursor = 0
        quote_split = []
        for number, entry in enumerate(repaired["entries"], 1):
            text = str(entry.get("text") or "").strip()
            # Locate the row in source order. The same quoted words can
            # occur both inside a single-quoted turn and as a separate turn.
            nested = keeps_narrator_marks = False
            if adopted or narrator_marks:
                at = chunk.find(text, cursor)
                if at >= 0:
                    cursor = at + len(text)
                    nested = any(start <= at and cursor <= end for start, end in adopted)
                    keeps_narrator_marks = bool(narrator_marks) and all(
                        at + offset in narrator_marks for offset, char in enumerate(text)
                        if char in QUOTE_MARKS or char == "”")
            if is_model_system_row(entry, is_model_system_allowed(params)):
                quote_split.append(entry)
                continue
            if entry.get("type") != "SPOKEN" and params.quoted_must_be_spoken and not keep_roles:
                if any(char in text for char in (*QUOTE_MARKS, '”')):
                    # A source-attested displayed object belongs to this exact
                    # narrator row (merged or split at a legitimate boundary).
                    if keeps_narrator_marks or is_displayed_object_narrator_row(chunk, text):
                        quote_split.append(entry)
                        continue
                    parts, current, quoted, opener = [], [], False, None
                    for char_index, char in enumerate(text):
                        if is_inch_mark(text, char_index, char, quoted,
                                        opener=opener):
                            # An inch mark is text, not a delimiter (#2314).
                            current.append(char)
                            continue
                        opens = not quoted and (char in QUOTE_MARKS or (
                            char == '”' and _is_row_mark_paragraph_final_closer(
                                chunk, text, char_index, is_paragraph_initial_opener)))
                        # The walkers' closer printed as an opener (#2807),
                        # read where the source holds this row.
                        closes = quoted and ((opener, char) in PAIRED or (
                            opener == '”' and char in ('"', '”')) or (
                            opener == '“' and char == '“'
                            and _is_row_mark_paragraph_final_closer(chunk, text, char_index)))
                        if opens or closes:
                            part = "".join(current).strip()
                            if part:
                                parts.append({**entry, "type": "SPOKEN" if quoted
                                              else "NARRATOR", "text": part})
                            current = []
                            quoted = not quoted
                            opener = char if quoted else None
                        else:
                            current.append(char)
                    part = "".join(current).strip()
                    if part:
                        parts.append({**entry, "type": "SPOKEN" if quoted
                                      else "NARRATOR", "text": part})
                    if not quoted and len(parts) > 1:
                        quote_split.extend(parts)
                        repaired.setdefault("changes", []).append({
                            "entry_number": number, "code": "split_mixed_quote_regions"})
                        continue
            elif (entry.get("type") == "SPOKEN" and not nested and len(text) >= 2 and number not in stripped
                  and (text[0], text[-1]) in PAIRED):
                entry = {**entry, "text": text[1:-1]}
                repaired.setdefault("changes", []).append({
                    "entry_number": number, "code": "stripped_dialogue_delimiters"})
            if entry.get("type") == "SPOKEN" and reading and number not in stripped:
                # A source boundary can supply the missing half of a quote.
                # Remove only the visible outer delimiter; the state-aware
                # fidelity gate still rejects wrong typing or missing words.
                text = str(entry.get("text") or "").strip()
                if reading.get("initial_depth") and text.endswith(('”', '"', '」', '』')):
                    entry = {**entry, "text": text[:-1]}
                elif reading.get("final_depth") and text.startswith(('“', '"', '「', '『')):
                    entry = {**entry, "text": text[1:]}
            quote_split.append(entry)
        repaired["entries"] = quote_split
        return repaired

    return call_llm_for_entries(
        client, model_name, sys_prompt, user_prompt, bounded_params,
        log_name="llm_responses.log", label=label, max_retries=max_retries,
        segment_piece=(piece_start, piece_start + len(chunk)),
        reasoning_retry_params=get_reasoning_retry_params if label == "SEGMENT" else None,
        # Same deterministic structural repair (unicode-homoglyph fixups) the
        # single-pass path runs before its gate, so pass 1 doesn't waste a retry
        # on issues single-pass silently repairs. build_deterministic_repair is
        # text-only, so it applies unchanged to the {type,text} segment shape.
        # merge_empty_into_pause=False so empty units reach the gate (finding #7).
        transform_entries=repair,
        validate_entries=validate,
        attempt_observer=attempt_observer,
        retry_decider=retry_decider,
        near_miss_sink=near_miss_sink)


def _reads_copy(step):
    """Give `step` the copy of the chunk in the American style, if its analysis has one, and its rows the marks of the book."""
    @functools.wraps(step)
    def run_step(client, model_name, chunk, *args, params=None, quote_analysis=None, **options):
        if params is None:
            params = next(value for value in args if isinstance(value, LLMGenParams))
        else:
            options["params"] = params
        quote_analysis = get_segment_analysis(chunk, params, quote_analysis)
        marks = quote_analysis.get("marks")
        if marks is None or chunk == marks.copy:
            return step(client, model_name, chunk, *args, quote_analysis=quote_analysis, **options)
        rows = step(client, model_name, marks.copy, *args, quote_analysis=quote_analysis, **options)
        near_misses = options.get("near_miss_sink")
        if near_misses:
            near_misses[:] = [(respell_marks(found, marks.text), quality) for found, quality in near_misses]
        return respell_marks(rows, marks.text)
    return run_step


@_reads_copy
def segment_chunk(client, model_name, chunk, params, max_retries=4,
                  near_miss_sink=None, failure_sink=None, attempt_sink=None,
                  quote_analysis=None, attempt_observer=None, piece_start=0):
    """Pass 1 single attempt-budget over one chunk -> [{type,text}], via the
    segment fidelity gate. Captures a trigram-only near-miss into near_miss_sink
    (same mechanism call_llm_for_entries uses for single-pass). Returns [] on
    exhaustion."""
    quote_analysis = get_segment_analysis(chunk, params, quote_analysis)
    marks = quote_analysis.get("marks")
    payload_text = marks.text if marks else chunk
    sys_prompt, usr_template = get_segment_request_prompts(
        params, chunk=chunk, quote_analysis=quote_analysis, payload_text=payload_text)
    user_prompt = get_segment_user_prompt(usr_template.format(chunk=payload_text), quote_analysis)
    if params.segmentation == "lexical":
        quote_analysis = classify_lexical_quote_regions(chunk, quote_analysis)
    attempts = []
    def observe(attempt):
        attempts.append(attempt)
        if attempt_sink is not None:
            attempt_sink.append(attempt)
        if attempt_observer:
            attempt_observer(attempt)
    def decide(quality, repeat_evidence):
        codes = {finding.get("code") for finding in quality.get("findings", [])}
        splittable = {"low_source_token_recall", "low_ordered_trigram_recall",
                      "output_source_ratio", "mixed_quote_region",
                      "quote_region_misclassified", "crosses_quote_boundary"}
        return "split" if repeat_evidence >= 2 and codes & splittable else "retry"
    entries = _call_segment(
        client, model_name, chunk, sys_prompt, user_prompt, params, "SEGMENT",
        max_retries, near_miss_sink, attempt_observer=observe,
        retry_decider=decide, quote_analysis=quote_analysis, piece_start=piece_start,
        validate=lambda candidate: _validate_segment_with_context(
            chunk, candidate, params, quote_analysis, quote_analysis.get("previous_quote_tail"), ""))
    if not entries and failure_sink is not None and attempts:
        failure_sink[:] = [set(attempts[-1].get("failure_codes") or [])]
    return entries


def get_missing_run_warning(quality):
    """The visible line for a chunk accepted with source text still missing."""
    spans = quality.get("missing_source_spans") or []
    unit = "characters" if spans and all(span.get("unit") == "characters" for span in spans) else "words"
    missing = sum(span["token_count"] for span in spans)
    return (f"Warning: Step 1 accepted this chunk with about {missing} source {unit} still "
            "missing after every retry; check this passage in the Editor.")


def _has_missing_run(quality):
    return any(finding.get("code") == "missing_source_run"
               for finding in (quality or {}).get("findings") or [])


def _accept_segment_near_miss(near_miss):
    if not near_miss or not is_segment_near_miss(near_miss[0][1]):
        return []
    entries, quality = near_miss[0]
    codes = {finding.get("code") for finding in quality.get("findings") or []}
    if "missing_source_run" in codes:
        # Accepted as before this check existed, but never silently (#1921).
        print(get_missing_run_warning(quality), flush=True)
    else:
        print("  SEGMENT accepted as trigram-only near-miss "
              f"(ordered_trigram_recall={quality['metrics']['ordered_trigram_recall']})")
    return entries


def _resolved_near_miss(near_miss, resolution_sink):
    """Accept the exhaustion near-miss (if any) and record the resolution."""
    entries = _accept_segment_near_miss(near_miss)
    _record_resolution(resolution_sink, "near_miss" if entries else "fail")
    return entries


# Stored values and the names users see (RECIPES.md, "Pass 1"; the Setup dropdown uses the right-hand side):
#   auto    -> "Quote marks first, model for the rest (recommended)"
#   quotes  -> "Quote marks only (no Step 1 model calls)"
#   lexical -> "Quote-aware (quoted terms as narration)"
#   llm     -> "Model only"
# Do not rename a stored value: config.json, model profiles and old results contain them.
SEGMENTATION_MODES = ("auto", "quotes", "lexical", "llm")
PASS1_FORMATS = ("ordinary", "compact")
LEXICAL_QUOTE_CLASSIFIER_VERSION = 2


def _report_quote_gate_not_met(quality):
    """The one "quotes" telemetry line for a gate that did not vouch (#2331)."""
    print("  quote marks only: segment gate not met, keeping the quote regions "
          f"unverified ({sorted({f.get('code') for f in quality['findings']})})")


def is_single_quote_split_unvouched(analysis):
    """True when the chunk holds single-quoted speech the analysis did not
    adopt, or a single-quote range it could not resolve. Its regions may then
    call real speech narration, so "quotes" mode keeps them `quote_forced`
    (#2331 review 2/3) and Skip refuses to save them (#2700)."""
    return bool(analysis.get("unadopted_single_quote_spans")
                or analysis.get("uncertain_single_quoted_speech"))


def has_quote_boundaries(analysis):
    """True when the marks split the chunk at a boundary the segment gate can
    check: more than one region, or a quote open at either edge. Without one
    "quotes" mode keeps the marks' split `quote_forced`."""
    return bool(not analysis.get("unverified_dash") and not analysis.get("unverified_quote_split")
                and (len(analysis["regions"]) > 1 or analysis.get("initial_depth")
                     or analysis.get("final_depth")))


def is_speech_end_doubtful(analysis):
    """True when the book's marks allow more than one end for a speech of the chunk. Only a reply can settle that."""
    marks = analysis.get("marks")
    return marks is not None and any(doubt.ends or doubt.is_lost for doubt in marks.doubts)


def has_voiced_label(analysis):
    """True when the split of a chunk in the book's marks has a quotation as speech that a rule calls narration (a motto)."""
    marks = analysis.get("marks")
    return marks is not None and any(role == "NARRATOR" and marks.copy[start] == "“"
                                     for start, _, role in analysis.get("auto_quote_defaults", ()))


def is_marks_split_unvouched(analysis):
    """True when Skip may not save the marks' own split of a failed chunk
    (#2700), whatever the quote controls say: "quotes" mode keeps it
    `quote_forced` because the split is ambiguous or a stray closer has
    left speech in narration. The gate pins an exact displayed object to
    its own partition."""
    if analysis.get("unverified_quote_split"):
        return True
    if is_single_quote_split_unvouched(analysis):
        return not analysis.get("exact_displayed_object")
    return not has_quote_boundaries(analysis) and any(
        repair.get("code") == "ignored_unmatched_close_quote" for repair in analysis.get("repairs") or ())


def quote_regions_decision(mode, chunk, analysis, quoted_must_be_spoken=True,
                           unquoted_must_be_narrator=True, *, title_context=True, auto_quote_roles=True,
                           with_reason=False, model_system=False):
    """-> (entries, resolution) when the chunk's quote marks settle pass 1
    without the model, else (None, None). with_reason adds a third item: the
    code for why, which the Step 1 log reports per chunk (#2729).

    "auto": when marks split the chunk into more than one region OR carry an
    open quote across a source boundary, AND the segment gate passes on them - the rule every three-pass result was
    measured with; otherwise the model decides. If either quote gate control is
    disabled, auto also asks the model so that the control is not bypassed by
    deterministic pre-segmentation. "quotes" (issue #588): the
    model is never asked. A chunk auto would accept is accepted the same way;
    any other chunk is what its marks say - the regions if there are any, else
    the whole chunk as one entry typed by whether a quote was open when the
    chunk began - and is recorded as `quote_forced` so the manifest says the
    gate did not vouch for it. A targeted chunk that also holds complete
    single-quoted speeches the analysis did not adopt is never certified: there
    is no model to ask, so its regions stay `quote_forced` (#2331 review 2). A
    chunk whose single-quote range could not be resolved while a paired quote
    sits inside it is uncertain for the same reason (#2331 review 3).
    "llm": never."""
    # Only the model can recognize a system message by meaning (#3130).
    # Quotes-only explicitly forbids Step 1 requests.
    if model_system and mode != "quotes":
        return (None, None, MODEL_SYSTEM_KEY) if with_reason else (None, None)
    entries, resolution, reason = _decide_quote_regions(
        mode, chunk, analysis, quoted_must_be_spoken, unquoted_must_be_narrator,
        title_context=title_context, auto_quote_roles=auto_quote_roles)
    return (entries, resolution, reason) if with_reason else (entries, resolution)


def get_step1_quote_decisions(chunks, controls, quote_analyses=None, *, count=None):
    """-> (regions, resolution, reason) per chunk: what the quote marks settle before any model call.

    The pass-1 loop and checkpoint recovery both ask here (Rule 15), so recovery
    learns which chunks the marks settled from the source and the run's saved
    controls, never from the checkpoint's own `resolutions` (#3250). `controls`
    is the run's params or a mapping of them. `count` limits the answer to the
    first chunks; the quote analysis still reads the whole plan."""
    def read(key):
        return controls.get(key) if isinstance(controls, Mapping) else getattr(controls, key)

    if quote_analyses is None:
        # Only a saved run comes without its analyses, and one without a style is from before the styles.
        bracket_roles, style = (controls.get(key) if isinstance(controls, Mapping) else getattr(controls, key, None)
                                for key in ("bracket_roles", QUOTATION_STYLE_KEY))
        quote_analyses = iter_chunk_quote_analyses(
            chunks, auto_quote_roles=get_segment_auto_quote_policy(controls), bracket_roles=bracket_roles, style=style or "")
    pairs = itertools.islice(zip(chunks, quote_analyses), count)
    return [quote_regions_decision(
        read("segmentation"), chunk, analysis, read("quoted_must_be_spoken"), read("unquoted_must_be_narrator"),
        auto_quote_roles=read("auto_quote_roles"), with_reason=True, model_system=is_model_system_allowed(controls))
        for chunk, analysis in pairs]


def get_step1_quote_resolutions(chunks, controls, count=None):
    """-> one per chunk: the Step 1 resolution its quote marks settle, or None when the model decides."""
    return [resolution for _, resolution, _ in get_step1_quote_decisions(chunks, controls, count=count)]


def get_missing_resolutions(quote_resolutions):
    """-> per completed chunk, the resolution to use when the checkpoint saved none (#3645).

    `quote_resolutions` is `get_step1_quote_resolutions`' answer: a chunk the
    quote marks settle has that resolution, which the resume check requires."""
    return [resolution or "resumed" for resolution in quote_resolutions]


def is_missing_resolutions(checkpoint):
    """True when a run from before run receipts saved no Step 1 labels (#3645).

    Only an absent key counts: a saved value is checked as it is, even an
    empty one. A run with a receipt always saves its labels, so there an
    absent key is damage."""
    return "resolutions" not in checkpoint and CHECKPOINT_DIGEST not in checkpoint


def _decide_quote_regions(mode, chunk, analysis, quoted_must_be_spoken, unquoted_must_be_narrator,
                          *, title_context, auto_quote_roles):
    if mode == "llm":
        return None, None, "llm_mode"
    if marks := analysis.get("marks"):
        chunk = marks.copy  # The regions and the roles of the analysis are those of the copy.
    if mode != "quotes" and analysis.get("html_hints"):
        return None, None, "html_or_story"
    if mode == "auto" and not (quoted_must_be_spoken and unquoted_must_be_narrator):
        return None, None, "quote_gate_disabled"
    policy = get_auto_quote_gate_policy(mode, quoted_must_be_spoken, unquoted_must_be_narrator, auto_quote_roles)
    if policy and analysis.get("auto_quote_unverified"):
        # #2735: Auto could not pair this chunk's quote marks, or could pair them
        # only by a reading it cannot confirm. Ask the model rather than certify
        # the pre-#2690 split.
        return None, None, "auto_quote_unverified"
    spans = get_auto_quote_reply_spans(chunk, analysis, policy) if policy else None
    if policy is True and not spans:
        spans = analysis.get("auto_quote_straight_defaults")
    if spans:
        if auto_quote_roles == LEGACY_AUTO_QUOTE_ROLES:
            return None, None, "auto_quote_roles_legacy"
        if any(role not in ("SPOKEN", "NARRATOR") for _, _, role in spans):
            return None, None, "auto_quote_role_undecided"
        if not matches_auto_quote_roles(chunk, analysis["regions"], spans,
                                        analysis.get("auto_quote_continuations", ())):
            return None, None, "auto_quote_roles_disagree"
    if policy is True and (analysis.get("source_label_hints") or analysis.get("dash_title_hint")):
        return None, None, "auto_quote_role_undecided"
    if mode != "quotes" and (analysis.get("nested_single_quoted_speech")
                             or analysis.get("uncertain_single_quoted_speech")):
        # Speech in another convention sits inside matched single-quoted
        # speech (#2331): those marks are inner speech, not this chunk's outer
        # convention, so they do not settle pass 1. Ask the model. The same is
        # true when the single-quote span could not be resolved at all: main's
        # inside-out split must not be certified (#2331 review 3). In "quotes"
        # mode there is no model to ask; below it keeps the analysis split but
        # does not certify a chunk it cannot vouch for.
        return None, None, "single_quoted_speech_uncertain"
    if mode == "quotes" and is_single_quote_split_unvouched(analysis):
        # The analysis can certify only the spans that nest a paired quote; it
        # leaves sibling single-quoted speeches in its NARRATOR text. Returning
        # those regions as `quote_presegmented` would certify a split that calls
        # real speech narration, and an unresolved range is equally unvouched
        # for. "quotes" cannot ask a model, so keep what the marks say and
        # record it uncertified: abstain from certification (#2331 review 2/3).
        regions = analysis["regions"]
        if regions:
            # The fall-through would have run the gate and, when it failed,
            # logged why. Keep that telemetry even though the resolution is
            # already `quote_forced` (#2331 review 3).
            quality = validate_segment_quality(
                chunk, regions, quote_analysis=analysis,
                quoted_must_be_spoken=quoted_must_be_spoken,
                unquoted_must_be_narrator=unquoted_must_be_narrator)
            if not quality["passed"]:
                _report_quote_gate_not_met(quality)
            return regions, QUOTE_FORCED, "single_quote_split_unvouched"
    if mode == "lexical":
        analysis = classify_lexical_quote_regions(chunk, analysis, title_context=title_context)
    regions = analysis["regions"]
    html = analysis.get("html_lines")
    if (html and mode == "auto" and all(value == "markup" for value in html.values())
            and len(html) == sum(bool(line.strip()) for line in chunk.splitlines())
            and not analysis.get("initial_depth") and not analysis.get("final_depth")
            and not has_quote_boundaries(analysis)):
        if validate_segment_quality(chunk, regions, quote_analysis=analysis)["passed"]:
            return regions, QUOTE_PRESEGMENTED, "html_markup"
    if has_quote_boundaries(analysis):
        quality = validate_segment_quality(
            chunk, regions, quote_analysis=analysis,
            quoted_must_be_spoken=quoted_must_be_spoken,
            unquoted_must_be_narrator=unquoted_must_be_narrator)
        if quality["passed"]:
            # Outer quotes already answer the only pass-1 question: inside is
            # spoken, outside is narration. Do not ask the model to rewrite
            # tiny attribution regions; live testing showed that invites
            # hallucinated expansion despite perfect source coverage.
            # Auto without spans here means the chunk's marks paired but no
            # quote needed a role other than its default (#2735).
            reason = ("auto_quote_roles_agree" if spans else "auto_quote_roles_skipped_no_auto_quote_spans"
                      if policy else "segment_gate_passed")
            return regions, (QUOTE_PRESEGMENTED_REPAIRED if analysis["repairs"]
                             else QUOTE_PRESEGMENTED_CONTINUATION
                             if (analysis.get("initial_depth") or analysis.get("final_depth"))
                             else QUOTE_PRESEGMENTED), reason
        if mode == "quotes":
            _report_quote_gate_not_met(quality)
        reason = "segment_gate_failed"
    else:
        reason = "no_quote_boundaries"
    if mode != "quotes":
        return None, None, reason
    if regions := regions or analysis.get("tagged_single_regions"):
        return regions, QUOTE_FORCED, reason
    return [{"type": "SPOKEN" if analysis.get("initial_depth") else "NARRATOR",
             "text": chunk.strip()}], QUOTE_FORCED, reason


# Progress lines the Script tab's activity row and core._compute_eta both
# read (#588: a slow reply looked like an idle run). "announce" says what is
# about to be waited on, in prose so the ETA parser ignores it; "finish"
# carries the current/total marker the ETA parser counts as done.
STEP_NAMES = {1: "split", 2: "speakers", 3: "delivery"}


def announce_step(step, unit, number, total, part=1):
    """part > 1: a window too large for one request is sent in pieces, and a
    Manual LLM user answers each piece, so each says which one it is (#1925)."""
    piece = f" (part {part})" if part > 1 else ""
    print(f"Step {step} ({STEP_NAMES[step]}): {unit} {number} of {total}{piece} - asking the model",
          flush=True)


def finish_step(step, unit, number, total, note):
    print(f"Step {step} ({STEP_NAMES[step]}): {unit} {number}/{total} done - {note}", flush=True)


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


def _restore_split_dividers(part, rows):
    """Restore only whole divider lines around verbatim rows, or none at all."""
    restored = []
    cursor = 0
    # A final empty boundary includes the gap after the last row.
    for row in itertools.chain(rows, (None,)):
        at = part.find(row["text"], cursor) if row is not None else len(part)
        if at < 0:
            return rows
        gap = part[cursor:at]
        if gap.strip():
            if cursor and gap.partition("\n")[0].strip():
                return rows
            if row is not None and gap.rpartition("\n")[2].strip():
                return rows
            for line in gap.splitlines():
                if line.strip():
                    if not is_scene_break_ornament(line):
                        return rows
                    restored.append({"type": "NARRATOR", "text": line.strip()})
        if row is not None:
            restored.append(row)
            cursor = at + len(row["text"])
    return restored


def _repair_split_join(parts, pieces, analysis, findings):
    """Reconcile slice-local decisions only where the parent can verify them."""
    repaired = []
    crossings = {f["entry_number"] for f in findings if f["code"] == "crosses_quote_boundary"}
    pairs = {(a, b) for a, b, _ in analysis.get("outer_quote_pairs", ())}
    row_start = 0
    for part, (start, reading, rows) in zip(parts, pieces, strict=True):
        first = row_start + 1
        row_start += len(rows)
        if analysis.get("auto_quote_spans") and not reading.get("auto_quote_spans"):
            repaired.extend(_restore_split_dividers(part, rows))
            continue
        # An unpaired mark elsewhere can leave the parent with the ordinary
        # region gate. A child may have merged a default speech with the tag
        # that follows it. Split only a unique, exact pair inside this child.
        for index, row in enumerate(rows, first):
            if index in crossings and row["type"] == "NARRATOR":
                for a, b, role in reading.get("auto_quote_defaults", ()):
                    if role != "SPOKEN" or (start + a, start + b) not in pairs:
                        continue
                    body = part[a + 1:b].strip()
                    if not row["text"].startswith(body + " ") or part.count(body) != 1:
                        continue
                    tail = row["text"][len(body):].strip()
                    if tail and part[b + 1:].lstrip().startswith(tail):
                        repaired.append({**row, "type": "SPOKEN", "text": body})
                        row = {**row, "text": tail}
                        break
            repaired.append(row)
    return repaired


def get_settled_marks_regions(chunk, analysis):
    """-> the split that the quote marks give a chunk, with the roles that Auto settled after a carried speech (#3787, #3215).

    There the gate refuses a voiced sign and a narrated `‘Stop!’ Bob said.`, so the marks' own regions can't stand when the
    model fails or the user skips the chunk. An open role keeps the default of its marks.
    """
    regions = analysis.get("regions") or []
    if "post_carry_start" not in analysis:
        return regions
    chunk = analysis["marks"].copy if "marks" in analysis else chunk
    rows, at = [], 0
    continuations = analysis.get("auto_quote_continuations", ())

    def emit(spans):
        nonlocal at
        for start, end, role in spans:
            if isinstance(role, OpenSpeech):
                if role.may_narrate:
                    emit(role.inner)
                elif role.ends:
                    rows.append(("NARRATOR", chunk[at:start]))
                    reopened = [i for i in continuations if start < i < role.ends[0]]
                    rows.extend(("SPOKEN", chunk[a + 1:b])
                                for a, b in itertools.pairwise([start, *reopened, role.ends[0]]))
                    at = role.ends[0] + 1
                    emit(span for span in role.inner if span[0] >= at)
                else:
                    rows.append(("NARRATOR", chunk[at:start]))
                    reopened = [i for i in continuations if start < i <= end]
                    rows.extend(("SPOKEN", chunk[a + 1:b])
                                for a, b in itertools.pairwise([start, *reopened, end + 1]))
                    at = end + 1
                continue
            if role == "NARRATOR" or start >= 0 and role != "SPOKEN" and chunk[start] in "‘'":
                continue
            rows.append(("NARRATOR", chunk[at:max(start, 0)]))
            if start < 0 and role is None:
                rows.append(("SPOKEN", chunk[0:end + 1]))
            else:
                reopened = [i for i in continuations if start < i < end]
                rows.extend(("SPOKEN", chunk[a + 1:b]) for a, b in itertools.pairwise([start, *reopened, end]))
            at = end + 1

    emit(get_auto_quote_reply_spans(chunk, analysis, True))
    rows.append(("NARRATOR", chunk[at:]))
    return [{"type": kind, "text": text.strip()} for kind, text in rows if text.strip()]


def _get_marks_split(chunk, analysis, params):
    """-> the rows that the quote marks give a chunk without the model, or [] when they can't stand."""
    if is_speech_end_doubtful(analysis):
        return []
    if params.segmentation == "lexical":
        analysis = classify_lexical_quote_regions(chunk, analysis)
    elif analysis.get("auto_quote_marks_agree"):
        # The marks settled this chunk before #2928. The reply check would ask for the marks inside a speech, which this split drops.
        analysis = get_earlier_quote_analysis(chunk, analysis)
    regions = get_settled_marks_regions(chunk, analysis)
    if (regions and not is_marks_split_unvouched(analysis)
            and params.quoted_must_be_spoken and params.unquoted_must_be_narrator
            and validate_segment_for_params(chunk, regions, params, quote_analysis=analysis)["passed"]):
        return regions
    return []


def _does_segment_request_fit(chunk, analysis, params):
    """Can the model be asked about this whole chunk in one request?"""
    system_prompt, template = get_segment_request_prompts(params, chunk=chunk, quote_analysis=analysis)
    return does_request_fit_context(
        system_prompt, get_segment_user_prompt(template.format(chunk=chunk), analysis), params,
        resolve_completion_ceiling(max(1, len(chunk.split())), params, source_text=chunk), allow_retry_growth=True)


def _get_unasked_marks_split(chunk, analysis, params):
    """-> the rows that the marks gave a chunk before #2928, #3784 and #3803, when its request to the model can't fit.

    Earlier builds never asked about such a chunk, so its length was never a reason to refuse a book. The cuts still
    don't count it. The forecast sizes the chunk with these rows. The run first asks about its halves."""
    if (get_segment_auto_quote_policy(params) is not True or is_speech_end_doubtful(analysis)
            or _does_segment_request_fit(chunk, analysis, params)):
        return []
    return quote_regions_decision(
        params.segmentation, chunk, get_earlier_quote_analysis(chunk, analysis),
        params.quoted_must_be_spoken, params.unquoted_must_be_narrator,
        auto_quote_roles=params.auto_quote_roles, model_system=is_model_system_allowed(params))[0] or []


def is_permanent_script_failure(attempts):
    """A mixed history can still benefit from subdivision."""
    return bool(attempts) and all(
        attempt.get("outcome") == "api_error"
        and attempt.get("permanent")
        for attempt in attempts)


@_reads_copy
def segment_chunk_adaptively(client, model_name, chunk, params,
                             resolution_sink=None, failure_sink=None,
                             attempt_sink=None, quote_analysis=None,
                             quote_decision=None, attempt_observer=None,
                             piece_start=0, blocker_sink=None):
    """Pass 1 with the full safety net: full-chunk attempt, then a
    natural-boundary split whose halves each recurse, and exhaustion-only
    trigram-only near-miss acceptance. Mirrors process_chunk_adaptively but for
    the segment gate. Returns [{type,text}] or [] (book failure). When
    resolution_sink is given, appends exactly one resolution string describing
    how the chunk was handled (clean / adaptive_split / recombination_near_miss /
    near_miss / fail). Only the top-level call should pass a sink; recursive
    part-calls do not, so inner resolutions don't pollute the record."""
    quote_analysis = get_segment_analysis(chunk, params, quote_analysis)
    if params.segmentation != "llm":
        regions, resolution = (quote_decision if quote_decision is not None else
            quote_regions_decision(
                params.segmentation, chunk,
                quote_analysis,
                params.quoted_must_be_spoken, params.unquoted_must_be_narrator,
                auto_quote_roles=params.auto_quote_roles, model_system=is_model_system_allowed(params)))
        if regions is not None:
            _record_resolution(resolution_sink, resolution)
            return regions
    near_miss = []
    # A recovered branch contributes history, but none of its rejections
    # blocked the chunk. Only propagate evidence when recovery also fails.
    def exhausted(blockers):
        if not near_miss and (regions := _get_unasked_marks_split(chunk, quote_analysis, params)):
            _record_resolution(resolution_sink, "quote_continuation_fallback")
            return regions
        recovered = _resolved_near_miss(near_miss, resolution_sink)
        if not recovered:
            if failure_sink is not None:
                failure_sink[:] = [get_blocking_codes(blockers)]
            if blocker_sink is not None:
                blocker_sink.extend(blockers)
        return recovered

    if attempt_sink is None:
        attempt_sink = []
    first_attempt = len(attempt_sink)
    entries = segment_chunk(client, model_name, chunk, params,
                            near_miss_sink=near_miss, piece_start=piece_start,
                            attempt_sink=attempt_sink, quote_analysis=quote_analysis,
                            attempt_observer=attempt_observer)
    if entries:
        _record_resolution(resolution_sink, "clean")
        return entries
    # The marks settled a chunk that only a hint of #2928 sends here. Their split still stands when the model fails.
    # A chunk that is too long for one request is split first.
    if (quote_analysis.get("initial_depth") or quote_analysis.get("final_depth")
            or quote_analysis.get("auto_quote_marks_agree")
            and _does_segment_request_fit(chunk, quote_analysis, params)):
        if regions := _get_marks_split(chunk, quote_analysis, params):
            _record_resolution(resolution_sink, "quote_continuation_fallback")
            return regions
    if near_miss and _has_missing_run(near_miss[0][1]):
        # The model answered but kept dropping a run of source words, and no
        # deterministic recovery applies. Before this check that answer was
        # accepted in one call; splitting it to the 800-character floor could
        # cost dozens more for the same warning (#1921).
        return _resolved_near_miss(near_miss, resolution_sink)
    if is_permanent_script_failure(attempt_sink[first_attempt:]):
        return exhausted(attempt_sink[-1:])
    parts = split_failed_chunk(chunk)
    if not parts:
        return exhausted(attempt_sink[-1:] if len(attempt_sink) > first_attempt else [])
    print(f"  Adaptive split (segment): -> {len(parts[0])} + {len(parts[1])} chars")
    pieces, blockers = [], []
    # Splitting cannot prove a reading the whole chunk could not vouch
    # for. Both halves still get their own model attempts.
    # split_failed_chunk strips the separator and both outside edges.
    # Anchor each half to its own edge, even for identical paragraphs.
    starts = (len(chunk) - len(chunk.lstrip()), len(chunk.rstrip()) - len(parts[1]))
    marks = quote_analysis.get("marks")
    parts_marks = marks and [marks.get_part(start, start + len(part)) for part, start in zip(parts, starts, strict=True)]
    analyses = iter_chunk_quote_analyses(
        parts, auto_quote_roles=get_segment_auto_quote_policy(params), style="", marks=parts_marks,
        bracket_roles=getattr(params, "bracket_roles", None),
        initial_depth=quote_analysis.get("initial_depth", 0),
        initial_outer_opener=quote_analysis.get("initial_outer_opener"),
        allow_open_end=bool(quote_analysis.get("final_depth")),
        unverified_parent=is_marks_split_unvouched(quote_analysis),
        previous_tail=quote_analysis.get("previous_quote_tail", ""),
        after_pause=is_turn_after_pause(quote_analysis))
    for part, part_analysis, start in zip(parts, analyses, starts, strict=True):
        part_entries = segment_chunk_adaptively(
            client, model_name, part, params, attempt_sink=attempt_sink,
            piece_start=piece_start + start, blocker_sink=blockers,
            quote_analysis=part_analysis, attempt_observer=attempt_observer)
        if part_entries:
            pieces.append((start, part_analysis, part_entries))
    if len(pieces) != len(parts):
        return exhausted(blockers)
    combined = [row for _, _, rows in pieces for row in rows]
    combined_analysis = (classify_lexical_quote_regions(chunk, quote_analysis)
                         if params.segmentation == "lexical" else quote_analysis)
    combined_quality = validate_segment_for_params(
        chunk, combined, params, quote_analysis=combined_analysis)
    if (not combined_quality["passed"] and get_segment_auto_quote_policy(params) is True
            and all(f["code"] in {"quote_region_misclassified", "crosses_quote_boundary"}
                    for f in combined_quality["findings"])):
        repaired = _repair_split_join(parts, pieces, combined_analysis, combined_quality["findings"])
        if repaired != combined:
            quality = validate_segment_for_params(chunk, repaired, params, quote_analysis=combined_analysis)
            if quality["passed"]:
                combined, combined_quality = repaired, quality
    if not combined_quality["passed"]:
        codes = {f.get("code") for f in combined_quality["findings"]}
        m = combined_quality["metrics"]
        # Both halves passed their own segment gate. A whole-chunk trigram dip when trigram is the ONLY defect is a
        # split-seam artifact, not lost content - accept it if it still clears the
        # trigram-only near-miss floor rather than discarding two good halves.
        # Recall / ratio / cyrillic / duplicate defects are NOT waived (real).
        if is_segment_quality_accepted(combined_quality, allow_near_miss=True):
            if _has_missing_run(combined_quality):
                print(get_missing_run_warning(combined_quality), flush=True)
            print(f"  Adaptive split (segment) recombination accepted: both halves "
                  f"passed, trigram-only near-miss at seam "
                  f"(trigram={m['ordered_trigram_recall']} recall={m['source_token_recall']})")
            _record_resolution(resolution_sink, "recombination_near_miss")
            return combined
        # Diagnostic: log exactly why a recombination was rejected so we can tell
        # trigram-seam brittleness from real content loss / duplication.
        print(f"  Adaptive split (segment) recombination REJECTED: codes={sorted(codes)} "
              f"metrics={m}")
        return exhausted([{"failure_codes": sorted(codes), "stop_reason": "recombination_rejected",
                           "split_seam": {"left_end": piece_start + starts[0] + len(parts[0]),
                                          "right_start": piece_start + starts[1],
                                          "failure_codes": sorted(codes)},
                           "rejection_evidence": get_chunk_rejection_evidence(combined_quality, piece_start)}])
    _record_resolution(resolution_sink, "adaptive_split")
    return combined


def get_blocking_codes(blockers):
    return {code for item in blockers for code in item.get("failure_codes", ()) if code} or {"segment_exhausted"}


def get_segment_stop_reason(blocker):
    reason = blocker.get("stop_reason")
    if reason == "adaptive_split":
        return "split_exhausted"
    if reason:
        return reason
    if blocker.get("outcome") == "api_error":
        return "api_error"
    if "reasoning_overflow" in blocker.get("failure_codes", ()):
        return "reasoning_overflow"
    if blocker.get("finish_reason") == "length":
        return "token_budget_exhausted"
    return "retries_exhausted"


def should_rescue_with_context(failure_codes):
    """Context is not a remedy for omission, truncation, or quote structure."""
    return bool(set(failure_codes or ()) & {"context_required"})


def select_preflight_chunks(source_text, chunk_size):
    """Select distinct first, middle, and dialogue-dense real-book chunks."""
    chunks = split_into_chunks(source_text, max_size=chunk_size)
    if not chunks:
        return []
    selected = [("first", 0)]
    middle = len(chunks) // 2
    if middle:
        selected.append(("middle", middle))
    # Endnote/reference sections often contain more quoted terms than the story
    # itself. They are useful source material, but are not a representative
    # dialogue qualification sample.
    prose_candidates = [i for i, chunk in enumerate(chunks)
                        if chunk.count("←") <= 2]
    dialogue_pool = prose_candidates or list(range(len(chunks)))
    dialogue = max(dialogue_pool, key=lambda i: sum(
        chunks[i].count(mark) for mark in ('"', '“', '”')))
    if dialogue not in {index for _, index in selected}:
        selected.append(("dialogue", dialogue))
    return [(label, index, chunks[index]) for label, index in selected]


# Escalating context windows (chars of surrounding source) tried, in order, as a
# last resort when a chunk exhausts normal retries + adaptive split. Defaults;
# overridable via generation config (context_rescue_windows / _retries).
_CONTEXT_RESCUE_WINDOWS = (2000, 4000, 6000)
_CONTEXT_RESCUE_MAX_RETRIES = 2
_CONTEXT_SEGMENT_USER = (
    "The text between the CONTEXT markers below is surrounding material from the "
    "same book, given ONLY as reference for narrative flow and continuity. DO NOT "
    "convert it and DO NOT include any of it in your output.\n\n"
    "=== CONTEXT BEFORE (reference only) ===\n{before}\n=== END CONTEXT ===\n\n"
    "=== CONTEXT AFTER (reference only) ===\n{after}\n=== END CONTEXT ===\n\n"
    "Now convert ONLY the SOURCE TEXT below into the JSON array of "
    '{{"type","text"}} units. Your output must cover exactly the SOURCE TEXT and '
    "nothing from the context.\n\nSOURCE TEXT:\n{chunk}"
)


def get_context_rescue_windows(windows=None):
    """Return positive source-context widths; only None selects defaults."""
    if windows is None:
        return _CONTEXT_RESCUE_WINDOWS
    if (not isinstance(windows, (list, tuple)) or not windows
            or any(isinstance(window, bool) or not isinstance(window, int)
                   or window < 1 for window in windows)):
        raise ValueError("context rescue windows must be a nonempty list of positive integers")
    return tuple(windows)


def get_context_rescue_settings(generation):
    """Resolve configured widths while retaining the legacy default identity."""
    windows = generation.get("context_rescue_windows")
    return (get_context_rescue_windows(windows) if windows is not None else None,
            generation.get("context_rescue_retries"))


def validate_attribution_vote_settings(votes, temperature):
    """Reject invalid sampling controls before planning or dispatching calls."""
    if isinstance(votes, bool) or not isinstance(votes, int) or votes < 1:
        raise ValueError("attribution votes must be a positive integer")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or not 0 <= temperature <= 2):
        raise ValueError("vote temperature must be a finite number between 0 and 2")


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
AUTO_QUOTE_CUT_PLAN = 'parse_agreement_quote_roles_bounded_splits'
TAIL_AUTO_CUT_PLAN = 'tail_parse_agreement_quote_roles_bounded_splits'
TAIL_RANK_CUT_PLAN = 'tail_event_phrase_rank_bounded_splits'
BINARY_TAIL_AUTO_CUT_PLAN = 'binary_tail_parse_agreement_quote_roles_bounded_splits'
BINARY_TAIL_RANK_CUT_PLAN = 'binary_tail_event_phrase_rank_bounded_splits'
CONTEXT_BINARY_AUTO_CUT_PLAN = 'context_binary_tail_parse_agreement_quote_roles_bounded_splits'
CONTEXT_BINARY_RANK_CUT_PLAN = 'context_binary_tail_event_phrase_rank_bounded_splits'
NATIVE_CUT_PLAN_KEY = 'native_cut_plan'
NATIVE_CONTEXT_CUT_PLAN = 'context_original_cuts'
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
NATIVE_AUTO_QUOTE_PLAN = 'context_parse_agreement_quote_roles_original_cuts'
NATIVE_QUOTE_PLANS = (GROUNDED_NATIVE_QUOTE_PLAN, ATTACHED_NATIVE_QUOTE_PLAN,
                      GOVERNING_NATIVE_QUOTE_PLAN, CLAUSE_NATIVE_QUOTE_PLAN,
                      READING_NATIVE_QUOTE_PLAN, BOUND_NATIVE_QUOTE_PLAN,
                      READER_EVENT_NATIVE_QUOTE_PLAN, ADJACENT_NATIVE_QUOTE_PLAN, REFERENCE_NATIVE_QUOTE_PLAN, SCOPED_NATIVE_QUOTE_PLAN, CONTEXT_NATIVE_QUOTE_PLAN, UTTERANCE_NATIVE_QUOTE_PLAN, DEVICE_NATIVE_QUOTE_PLAN, EVENT_NATIVE_QUOTE_PLAN, TIME_NATIVE_QUOTE_PLAN, ASSERTION_NATIVE_QUOTE_PLAN, MAIN_CLAUSE_NATIVE_QUOTE_PLAN, ASIDE_SPAN_NATIVE_QUOTE_PLAN, ORDERED_ASIDE_NATIVE_QUOTE_PLAN, HOST_PREDICATE_NATIVE_QUOTE_PLAN, QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN, ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN, TIMED_QUALIFIER_NATIVE_QUOTE_PLAN, MATRIX_REPORT_NATIVE_QUOTE_PLAN, REPORT_SUBJECT_NATIVE_QUOTE_PLAN, PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, NATIVE_AUTO_QUOTE_PLAN)
NATIVE_CONTEXT_PLANS = (NATIVE_CONTEXT_CUT_PLAN, NATIVE_AUTO_QUOTE_PLAN)
_CONTEXT_BINARY_PLANS = (CONTEXT_BINARY_AUTO_CUT_PLAN, CONTEXT_BINARY_RANK_CUT_PLAN)
_BINARY_CUT_PLANS = (BINARY_TAIL_AUTO_CUT_PLAN, BINARY_TAIL_RANK_CUT_PLAN, *_CONTEXT_BINARY_PLANS)
_CONTEXT_SIZED_PLANS = (*_CONTEXT_BINARY_PLANS, *NATIVE_CONTEXT_PLANS)
_RANK_BOUNDARY_POLICIES = {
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


def get_auto_quote_policy(plan):
    """Return the Auto classifier used when this layout was issued."""
    if plan == MIXED_QUOTE_CUT_PLAN:
        return LEGACY_AUTO_QUOTE_ROLES
    if plan in (GROUNDED_QUOTE_CUT_PLAN, GROUNDED_NATIVE_QUOTE_PLAN):
        return GROUNDED_AUTO_QUOTE_ROLES
    if plan in (ATTACHED_QUOTE_CUT_PLAN, ATTACHED_NATIVE_QUOTE_PLAN):
        return ATTACHED_AUTO_QUOTE_ROLES
    if plan in (GOVERNING_QUOTE_CUT_PLAN, GOVERNING_NATIVE_QUOTE_PLAN):
        return GOVERNING_AUTO_QUOTE_ROLES
    if plan in (CLAUSE_QUOTE_CUT_PLAN, CLAUSE_NATIVE_QUOTE_PLAN):
        return CLAUSE_AUTO_QUOTE_ROLES
    if plan in (READING_QUOTE_CUT_PLAN, READING_NATIVE_QUOTE_PLAN):
        return READING_AUTO_QUOTE_ROLES
    if plan in (BOUND_QUOTE_CUT_PLAN, BOUND_NATIVE_QUOTE_PLAN):
        return BOUND_AUTO_QUOTE_ROLES
    if plan in (READER_EVENT_QUOTE_CUT_PLAN, READER_EVENT_NATIVE_QUOTE_PLAN):
        return READER_EVENT_AUTO_QUOTE_ROLES
    if plan in (ADJACENT_QUOTE_CUT_PLAN, ADJACENT_NATIVE_QUOTE_PLAN):
        return ADJACENT_AUTO_QUOTE_ROLES
    if plan in (REFERENCE_QUOTE_CUT_PLAN, REFERENCE_NATIVE_QUOTE_PLAN):
        return REFERENCE_AUTO_QUOTE_ROLES
    if plan in (SCOPED_QUOTE_CUT_PLAN, SCOPED_NATIVE_QUOTE_PLAN):
        return SCOPED_AUTO_QUOTE_ROLES
    if plan in (CONTEXT_QUOTE_CUT_PLAN, CONTEXT_NATIVE_QUOTE_PLAN):
        return CONTEXT_AUTO_QUOTE_ROLES
    if plan in (DEVICE_QUOTE_CUT_PLAN, DEVICE_NATIVE_QUOTE_PLAN):
        return DEVICE_AUTO_QUOTE_ROLES
    if plan in (MATRIX_REPORT_QUOTE_CUT_PLAN, MATRIX_REPORT_NATIVE_QUOTE_PLAN):
        return MATRIX_REPORT_AUTO_QUOTE_ROLES
    if plan in (REPORT_SUBJECT_QUOTE_CUT_PLAN, REPORT_SUBJECT_NATIVE_QUOTE_PLAN):
        return REPORT_SUBJECT_AUTO_QUOTE_ROLES
    if plan in (TIMED_QUALIFIER_QUOTE_CUT_PLAN, TIMED_QUALIFIER_NATIVE_QUOTE_PLAN):
        return TIMED_QUALIFIER_AUTO_QUOTE_ROLES
    if plan in (ATTACHED_QUALIFIER_QUOTE_CUT_PLAN, ATTACHED_QUALIFIER_NATIVE_QUOTE_PLAN):
        return ATTACHED_QUALIFIER_AUTO_QUOTE_ROLES
    if plan in (QUALIFIED_PREDICATE_QUOTE_CUT_PLAN, QUALIFIED_PREDICATE_NATIVE_QUOTE_PLAN):
        return QUALIFIED_PREDICATE_AUTO_QUOTE_ROLES
    if plan in (HOST_PREDICATE_QUOTE_CUT_PLAN, HOST_PREDICATE_NATIVE_QUOTE_PLAN):
        return HOST_PREDICATE_AUTO_QUOTE_ROLES
    if plan in (ORDERED_ASIDE_QUOTE_CUT_PLAN, ORDERED_ASIDE_NATIVE_QUOTE_PLAN):
        return ORDERED_ASIDE_AUTO_QUOTE_ROLES
    if plan in (ASIDE_SPAN_QUOTE_CUT_PLAN, ASIDE_SPAN_NATIVE_QUOTE_PLAN):
        return ASIDE_SPAN_AUTO_QUOTE_ROLES
    if plan in (MAIN_CLAUSE_QUOTE_CUT_PLAN, MAIN_CLAUSE_NATIVE_QUOTE_PLAN):
        return MAIN_CLAUSE_AUTO_QUOTE_ROLES
    if plan in (ASSERTION_QUOTE_CUT_PLAN, ASSERTION_NATIVE_QUOTE_PLAN):
        return ASSERTION_AUTO_QUOTE_ROLES
    if plan in (TIME_QUOTE_CUT_PLAN, TIME_NATIVE_QUOTE_PLAN):
        return TIME_AUTO_QUOTE_ROLES
    if plan in (EVENT_QUOTE_CUT_PLAN, EVENT_NATIVE_QUOTE_PLAN):
        return EVENT_AUTO_QUOTE_ROLES
    if plan in (UTTERANCE_QUOTE_CUT_PLAN, UTTERANCE_NATIVE_QUOTE_PLAN):
        return UTTERANCE_AUTO_QUOTE_ROLES
    return plan is True or plan in (
        AUTO_QUOTE_CUT_PLAN, TAIL_AUTO_CUT_PLAN, BINARY_TAIL_AUTO_CUT_PLAN,
        CONTEXT_BINARY_AUTO_CUT_PLAN, PARSE_AGREEMENT_NATIVE_QUOTE_PLAN, NATIVE_AUTO_QUOTE_PLAN)


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def get_start_over_advice(output_path):
    """-> what a refusal says after its reason: the work is safe, and how to begin again on purpose.

    Start over replaces only the app's active book, so no other output is sent
    there. That book needs it: once the file of a run with a receipt is gone,
    Generate and Retry refuse."""
    data_dir = get_runtime_data_dir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    app = "use Start over in the app. From the command line, " if is_active_script_output(
        data_dir, str(output_path)) else ""
    return (f"It was preserved. To begin again, {app}move or delete "
            f"{get_safe_file_name(three_pass_checkpoint_path(output_path))}, next to the output file, and run again.")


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
    return plan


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

    Auto quotes are read here as they were before #2928, #3784 and #3803. A saved book is cut again when it resumes, and
    those cuts must be the ones it was saved with."""
    params = get_book_language_params(params, source_text)
    relocate_source_cuts = get_context_cut_plan(relocate_source_cuts, chunk_size, params)
    binary_search = relocate_source_cuts in _BINARY_CUT_PLANS
    context_sized_plan = relocate_source_cuts in _CONTEXT_SIZED_PLANS
    count_tail = binary_search or relocate_source_cuts in (TAIL_AUTO_CUT_PLAN, TAIL_RANK_CUT_PLAN)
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
    small_target = chunk_size <= 30000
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

    def fits_context(text, analysis=None, *, context_only=False):
        if not count_tail and (not relocate or legacy):
            # Preserve the historical large-target plan used by older receipts.
            system_prompt, user_template = load_segment_prompts()
            system_prompt = apply_segment_gate_controls(params.segment_system_prompt or system_prompt, params)
            user_template = params.segment_user_prompt_template or user_template
        else:
            system_prompt, user_template = get_segment_request_prompts(
                params, chunk=text, quote_analysis=analysis if grounded else None)
        output_tokens = resolve_completion_ceiling(len(text.split()), params, source_text=text,
                                                   count_unspaced_scripts=count_unspaced_scripts)
        if (fresh and params.request_output_ceiling is not None
                and params.request_output_ceiling < output_tokens + max(0, params.reasoning_allowance or 0)):
            return False
        user_prompt = get_segment_user_prompt(user_template.format(chunk=text), analysis if count_tail else None)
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

    def fits_pass_one(text, analysis, *, context_only=False):
        regions, _ = quote_regions_decision(params.segmentation, text, analysis,
                                             params.quoted_must_be_spoken, params.unquoted_must_be_narrator,
                                             title_context=mixed_siblings, auto_quote_roles=params.auto_quote_roles,
                                             model_system=is_model_system_allowed(params))
        return regions is not None or fits_context(text, analysis, context_only=context_only)

    def fits_pieces(pieces, index, prior_text, last):
        nonlocal cursor, depth, prior_analysis
        if params.segmentation == 'quotes':
            return True
        if count_tail:
            # Only accepted pieces advance the quote state. A rejected
            # proposal must leave the next candidate the same previous tail.
            def analyses(group, start, final):
                return iter_chunk_quote_analyses(
                    group, auto_quote_roles=get_segment_auto_quote_policy(params), mixed_siblings=mixed_siblings,
                    earlier_reading=True, initial_depth=prior_analysis.get("final_depth", 0),
                    initial_outer_opener=prior_analysis.get("final_outer_opener"),
                    unverified_parent=prior_analysis.get("unverified_open_end", False),
                    previous_tail=prior_text(start - 1) if start else "", allow_open_end=not final)

            while cursor < index:
                prior_analysis = next(analyses([prior_text(cursor)], cursor, False))
                cursor += 1
            return all(fits_pass_one(piece, analysis)
                       for piece, analysis in zip(pieces, analyses(pieces, index, last), strict=True))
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
            return len(records) if all(fits_context(record['text']) for record in records) else None
        if params.segmentation == 'quotes':
            return 0
        chunks = [record["text"] for record in records]
        analyses = iter_chunk_quote_analyses(chunks, auto_quote_roles=get_segment_auto_quote_policy(params),
                                             mixed_siblings=mixed_siblings, bracket_roles=params.bracket_roles,
                                             earlier_reading=True)
        for text, analysis in zip(chunks, analyses, strict=True):
            if not fits_pass_one(text, analysis, context_only=small_target):
                return None
        return len(chunks)

    def fits_layout(records):
        return eval_layout(records) is not None

    cursor = depth = 0
    prior_analysis = {}
    planned = {}

    def plan_for(target):
        nonlocal cursor, depth, prior_analysis
        cached = planned.get(target)
        if cached is not None:
            return cached
        cursor = depth = 0
        prior_analysis = {}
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
                for analysis in iter_chunk_quote_analyses(
                        chunks, auto_quote_roles=get_segment_auto_quote_policy(params),
                        mixed_siblings=mixed_siblings, bracket_roles=params.bracket_roles, earlier_reading=True):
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
                    params, chunk=chunk, quote_analysis=analysis if grounded else None)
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
    if diagnostic_segments:
        resume = checkpoint.get("diagnostic_segment_resume") or {}
        count = resume.get("chunks_done", 0)
        segmented = segmented[:resume.get("segmented_entries", 0)]
        resolutions = resolutions[:count] if isinstance(resolutions, list) else resolutions
        chunk_counts = chunk_counts[:count] if isinstance(chunk_counts, list) else chunk_counts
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
            segment_chunk_counts=chunk_counts):
        raise ValueError("Saved segmentation does not match this cut plan; saved progress was preserved.")


def get_interrupted_checkpoint_cut(records, checkpoint, controls):
    """Check the accepted source prefix an interrupted native worker will reuse."""
    count = checkpoint['chunks_done']
    segmented = checkpoint['segmented']
    resolutions = checkpoint.get('resolutions')
    chunk_counts = checkpoint.get('segment_chunk_counts')
    if any(failure.get('pass') == 'segment' for failure in checkpoint.get('diagnostic_failures', [])):
        resume = checkpoint.get('diagnostic_segment_resume') or {}
        count = resume.get('chunks_done', 0)
        segmented = segmented[:resume.get('segmented_entries', 0)]
        resolutions = resolutions[:count] if isinstance(resolutions, list) else resolutions
        chunk_counts = chunk_counts[:count] if isinstance(chunk_counts, list) else chunk_counts
    cut = get_checkpoint_segment_cut(
        records, count, checkpoint['stage'],
        quoted_must_be_spoken=controls['quoted_must_be_spoken'],
        unquoted_must_be_narrator=controls['unquoted_must_be_narrator'])
    if cut:
        chunks = [r['text'] for r in records]
        quote_resolutions = get_step1_quote_resolutions(chunks, controls, count)
        if is_missing_resolutions(checkpoint):
            resolutions = get_missing_resolutions(quote_resolutions)
        if not is_completed_prefix_matching(
                segmented, chunks, count,
                auto_quote_roles=get_segment_auto_quote_policy(controls), bracket_roles=controls.get("bracket_roles"),
                model_system=is_model_system_allowed(controls), segment_controls=controls,
                quote_resolutions=quote_resolutions,
                resolutions=resolutions, segment_chunk_counts=chunk_counts):
            raise ValueError('Saved segmentation does not match the interrupted source prefix.')
    return cut


def get_segment_chunk_digests(records):
    """Identify the ordered source text dispatched by the segment worker."""
    return [hashlib.sha256(record['text'].encode('utf-8')).hexdigest() for record in records]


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
        if regions is None:
            regions = _get_unasked_marks_split(chunk, analysis, params) or None
        if regions is None:
            if on_unresolved is not None and not on_unresolved(index, chunk, analysis):
                return None
            unresolved_analyses[index] = analysis
            if not collect_entries:
                continue
            # Model-only mode still sends Pass 1. Where both gates enforce
            # the quote boundaries, size later passes with those source rows.
            # So does a chunk Auto could not verify: its marks still split it
            # the way the pre-#2690 rule did (#2735).
            if (segmentation == "auto" and analysis.get("auto_quote_unverified")
                    and analysis.get("unverified_quote_split") and params.quoted_must_be_spoken
                    and params.unquoted_must_be_narrator):
                # A crossed paragraph blocks certification even with roles off.
                # Keep the marks for sizing only. Pass 1 stays unresolved.
                regions = analysis["regions"] or None
            elif segmentation == "llm" or analysis.get("auto_quote_unverified"):
                regions, _ = quote_regions_decision(
                    "auto", chunk, analysis, params.quoted_must_be_spoken,
                    params.unquoted_must_be_narrator, auto_quote_roles=False)
            elif (_is_grounded_quote_policy(get_segment_auto_quote_policy(params))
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
        cut = get_interrupted_checkpoint_cut(records, interrupted_checkpoint, vars(params))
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
    attribute_calls = sum(
        any(get_deterministic_named_entry(entry, settings.get("cast")) is None for _, entry in batch)
        for batch in iter_unique_entry_batches(predicted, batch_size, settings.get("attribute_target_chars", 0)))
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
    # A layout saved before #3433 is checked on the estimate that planned it,
    # as main admitted it. Every chunk counts: sizing cannot know whether the
    # worker resumes the saved progress or starts the same layout again.
    largest_completion = get_largest_segment_completion(
        [chunks[index] for index in unresolved_analyses], params,
        count_unspaced_scripts=settings.get("count_unspaced_scripts", True))
    for index, analysis in unresolved_analyses.items():
        chunk = chunks[index]
        completion = min(
            int(settings["max_tokens"]),
            resolve_completion_ceiling(
                max(1, len(chunk.split())), params, source_text=chunk))
        if params.pass1_format == "compact":
            from compact_pass1 import build_compact_prompt, get_compact_units, COMPACT_MAX_TOKENS
            units, _ = get_compact_units(chunk, analysis)
            compact_system, compact_user = build_compact_prompt(
                units, params.compact_system_prompt, params.compact_user_prompt_template,
                chunk=chunk, quote_analysis=analysis, params=params)
            add_request("segment_compact", compact_system, get_segment_user_prompt(compact_user, analysis),
                        min(completion, COMPACT_MAX_TOKENS))
        segment_system, segment_template = get_segment_request_prompts(params, chunk=chunk, quote_analysis=analysis)
        # The ordinary request remains a possible fallback after rejected labels.
        add_request("segment", segment_system,
                    get_segment_user_prompt(segment_template.format(chunk=chunk), analysis), completion)
        requests.extend(_iter_planned_rescue_requests(
            chunks, index, segment_system, params, context_windows, reserve=reserve))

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
            speaker_traits=bool(settings.get("speaker_traits"))):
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


# Short lines such as "Yes." recur in both context and chunk. A match
# on a line that short is not evidence of context bleed.
_CONTEXT_BLEED_MIN_CHARS = 40


def get_context_bleed_entry_number(entries, chunk, before, after):
    """-> the 1-based number of the first entry that leaked from the context, or None."""
    chunk_norm = normalize_text(chunk)
    context_norm = normalize_text((before or "") + " " + (after or ""))
    if not context_norm:
        return None
    context_tokens = context_norm.split()
    chunk_tokens = chunk_norm.split()
    chunk_spans = {tuple(chunk_tokens[i:i + 8])
                   for i in range(max(0, len(chunk_tokens) - 7))}
    context_spans = {tuple(context_tokens[i:i + 8])
                     for i in range(max(0, len(context_tokens) - 7))}
    for number, entry in enumerate(entries, 1):
        text_norm = normalize_text(str((entry or {}).get("text") or "")
                                   if isinstance(entry, dict) else "")
        if (len(text_norm) >= _CONTEXT_BLEED_MIN_CHARS
                and text_norm in context_norm and text_norm not in chunk_norm):
            return number
        entry_tokens = text_norm.split()
        entry_spans = {tuple(entry_tokens[i:i + 8])
                       for i in range(max(0, len(entry_tokens) - 7))}
        if (entry_spans & context_spans) - chunk_spans:
            return number
    return None


def _validate_segment_with_context(chunk, entries, params, quote_analysis, before, after):
    report = validate_segment_for_params(
        chunk, entries, params, quote_analysis=quote_analysis)
    if not before and not after:
        return report
    leaked = get_context_bleed_entry_number(entries, chunk, before, after)
    if leaked is not None:
        from pass_quality import get_segment_finding_evidence
        finding = {"code": "context_bleed",
                   "message": "An entry reproduced reference-context text absent from the target chunk."}
        report = dict(report)
        report["passed"] = False
        report["findings"] = list(report["findings"]) + [finding]
        # The row is named only in the log: the finding the model sees is unchanged.
        report["rejection_evidence"] = [
            *report.get("rejection_evidence", []),
            get_segment_finding_evidence(chunk, entries, {**finding, "entry_number": leaked})]
    return report


@_reads_copy
def segment_chunk_with_context(client, model_name, chunk, before, after, params,
                               max_retries=2, near_miss_sink=None,
                               quote_analysis=None, attempt_observer=None):
    """Last-resort pass-1 retry: give the model surrounding SOURCE text (before /
    after the failing chunk, reference-only) for narrative flow, but validate that
    the output still covers ONLY the target chunk. Captures a trigram-only
    near-miss into near_miss_sink like the normal segment path. Returns
    [{type,text}] or []."""
    marks = quote_analysis.get("marks")
    payload_text = marks.text if marks else chunk
    sys_prompt, _ = get_segment_request_prompts(
        params, chunk=chunk, quote_analysis=quote_analysis, payload_text=payload_text)
    user_prompt = _get_rescue_user_prompt(payload_text, before, after)

    def validate(entries):
        # Fidelity gate PLUS a context-bleed guard: a target-correct output that
        # also pastes a reference-context sentence can otherwise pass recall /
        # trigram / ratio (the leaked sentence adds output but doesn't drop source
        # recall), so reject clear context-only entries as a validation failure.
        lexical_analysis = (classify_lexical_quote_regions(
            chunk, quote_analysis)
            if params.segmentation == "lexical" else quote_analysis)
        return _validate_segment_with_context(chunk, entries, params, lexical_analysis, before, after)

    return _call_segment(client, model_name, chunk, sys_prompt, user_prompt,
                         params, "SEGMENT+CTX", max_retries, near_miss_sink,
                         validate=validate, attempt_observer=attempt_observer,
                         quote_analysis=quote_analysis)


def _tail_join(parts, limit):
    """Join just enough trailing parts to cover `limit` chars from the end,
    instead of materializing the whole list (finding #9). The result may slightly
    exceed limit (the boundary part isn't cut); callers slice [-window:]."""
    acc, total = [], 0
    for part in reversed(parts):
        acc.append(part)
        total += len(part)
        if total >= limit:
            break
    return "".join(reversed(acc))


def _head_join(parts, limit):
    """Join just enough leading parts to cover `limit` chars from the start."""
    acc, total = [], 0
    for part in parts:
        acc.append(part)
        total += len(part)
        if total >= limit:
            break
    return "".join(acc)


def _iter_rescue_contexts(chunks, index, context_windows):
    windows = get_context_rescue_windows(context_windows)
    max_window = max(windows)
    before_all = _tail_join(chunks[:index], max_window)
    after_all = _head_join(chunks[index + 1:], max_window)
    for window in windows:
        yield before_all[-window:], after_all[:window]


def _get_rescue_user_prompt(chunk, before, after):
    return _CONTEXT_SEGMENT_USER.format(before=before or "(start of book)",
                                        after=after or "(end of book)", chunk=chunk)


def _get_rescue_request_budget(chunk, system_chars, user_prompt, params, reserve=512, *,
                               saved_estimate=False, count_unspaced_scripts=True):
    """Return the preflight row for an admissible rescue window, or None."""
    prompt = (system_chars + len(user_prompt) + 2) // 3
    if params.max_input_tokens and prompt > params.max_input_tokens:
        return None
    visible = resolve_completion_ceiling(len(chunk.split()), params, source_text=chunk,
                                         count_unspaced_scripts=count_unspaced_scripts)
    allowance = max(0, params.reasoning_allowance or 0) if saved_estimate else get_initial_reasoning_allowance(params)
    completion = min(int(params.max_tokens), visible) + allowance
    total = prompt + completion + reserve
    if params.context_length and total > params.context_length:
        return None
    return {"stage": "segment_context_rescue", "prompt_tokens": prompt,
            "predicted_completion_tokens": completion, "predicted_total_tokens": total}


def _iter_layout_rescue_windows(chunks, index, segment_system, params, context_windows=None):
    """Score the same candidate windows as the original binary planner.

    Changing this ranking changes chunk digests, even for saved work. It
    never authorizes a request. Preflight and dispatch budget the real prompt.
    """
    chunk = chunks[index]
    overhead = len(segment_system) + len(_CONTEXT_SEGMENT_USER)
    for before, after in _iter_rescue_contexts(chunks, index, context_windows):
        prompt = math.ceil((overhead + len(chunk) + len(before) + len(after)) / 3)
        if params.max_input_tokens and prompt > params.max_input_tokens:
            continue
        if prompt + math.ceil(len(chunk) / 3 * 1.5) + 64 <= params.context_length:
            yield _CONTEXT_SEGMENT_USER.format(before=before, after=after, chunk=chunk)


def _iter_planned_rescue_requests(chunks, index, segment_system, params, context_windows=None, *, reserve=512):
    chunk = chunks[index]
    for before, after in _iter_rescue_contexts(chunks, index, context_windows):
        user = _get_rescue_user_prompt(chunk, before, after)
        budget = _get_rescue_request_budget(chunk, len(segment_system), user, params, reserve)
        if budget is not None:
            yield budget


def _rescue_prompt_fits(chunk, before, after, overhead_chars, params):
    system_chars = overhead_chars - len(_CONTEXT_SEGMENT_USER)
    user = _get_rescue_user_prompt(chunk, before, after)
    return _get_rescue_request_budget(chunk, system_chars, user, params) is not None


def rescue_chunk_with_context(client, model_name, chunks, index, params,
                              resolution_sink=None, windows=None, max_retries=None,
                              quote_analysis=None, attempt_observer=None):
    """When chunk `index` fails normal segmentation, retry it with escalating
    surrounding-source context. Accepts a clean pass, else the best trigram-only
    near-miss any window produced. Returns entries or []. When resolution_sink is
    given, appends the resolution (context_rescue:<window> /
    context_rescue_near_miss / fail). Windows whose prompt would exceed the
    model's context budget are skipped (finding #4). `windows` and `max_retries`
    default to the module constants when None (finding #12: config-tunable)."""
    windows = get_context_rescue_windows(windows)
    if max_retries is None:
        max_retries = _CONTEXT_RESCUE_MAX_RETRIES
    chunk = chunks[index]
    contexts = _iter_rescue_contexts(chunks, index, windows)
    best_near_miss = []  # holds the single best [(entries, quality)] seen so far
    for window, (before, after) in zip(windows, contexts, strict=True):
        request_params = ensure_run_request_params(client, params)
        sys_prompt, _ = get_segment_request_prompts(request_params, chunk=chunk, quote_analysis=quote_analysis)
        overhead_chars = len(sys_prompt) + len(_CONTEXT_SEGMENT_USER)
        if not _rescue_prompt_fits(chunk, before, after, overhead_chars, request_params):
            print(f"  context rescue {window}-char window skipped "
                  "(prompt would exceed context budget)")
            continue
        near_miss = []
        seg = segment_chunk_with_context(
            client, model_name, chunks[index],
            before, after, request_params, max_retries=max_retries, near_miss_sink=near_miss,
            quote_analysis=quote_analysis, attempt_observer=attempt_observer)
        if seg:
            print(f"  chunk {index + 1}/{len(chunks)} rescued with "
                  f"{window}-char surrounding context (clean pass)")
            _record_resolution(resolution_sink, f"context_rescue:{window}")
            return seg
        if near_miss and is_segment_near_miss(near_miss[0][1]):
            trig = near_miss[0][1]["metrics"]["ordered_trigram_recall"]
            best = (best_near_miss[0][1]["metrics"]["ordered_trigram_recall"]
                    if best_near_miss else -1.0)
            if trig > best:
                best_near_miss = near_miss
            print(f"  context rescue at {window} chars: trigram-only near-miss "
                  f"{trig} captured; escalating")
        else:
            print(f"  context rescue at {window} chars did not pass; escalating")
    if best_near_miss:
        entries, quality = best_near_miss[0]
        print(f"  chunk {index + 1}/{len(chunks)} rescued with context as "
              f"trigram-only near-miss "
              f"(ordered_trigram_recall={quality['metrics']['ordered_trigram_recall']})")
        _record_resolution(resolution_sink, "context_rescue_near_miss")
        return entries
    _record_resolution(resolution_sink, "fail")
    return []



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


def three_pass_fingerprint(source_text, model_name, chunk_size, params=None,
                           on_exhaustion="fail", context_windows=None,
                           context_rescue_retries=None, endpoint=None,
                           collect_all_failures=False, attribute_batch_size=BATCH_SIZE,
                           attribute_context_chars=0, attribute_prompt_variant="default",
                           attribute_prompt_texts=None, cast_sha256=None,
                           attribution_votes=1, vote_temperature=0.3,
                           first_person_narrator=None, speaker_traits=False,
                           attribute_target_chars=0, instruct_target_chars=0, instruct_context_chars=0,
                           keep_scope="line"):
    digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    settings = {
        "model_name": model_name, "chunk_size": chunk_size,
        # 'keep' shares 'fail''s identity: everything a 'fail' run checkpointed
        # passed every check, so it resumes under 'keep' unchanged (the app moved
        # from one to the other; a new identity would restart users' books), and
        # anything 'keep' adds is flagged attribution_unchecked in the output.
        "endpoint": endpoint,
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
        # The pass-1 knob used to be the bool `presegment_quotes`; keep that key
        # with the same meaning so every checkpoint written before the
        # three-way mode existed still resumes, and add the mode only in
        # "quotes", where pass 1 is a different contract.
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
    encoded = json.dumps(settings, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {"source_sha256": digest, "settings_sha256": hashlib.sha256(encoded).hexdigest(),
            "model_name": model_name, "pipeline": "three_pass"}


def get_seeded_attribution_roster(current, cast, narrator):
    names = list((cast or {}).get("names") or [])
    roster = names + [name for name in current if name not in names]
    if narrator and narrator not in roster:
        roster.insert(0, narrator)
    return roster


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


def get_native_three_pass_fingerprint(source_text, model_name, chunk_size, params, settings, *,
                                      keep_scope, **controls):
    """Build native checkpoint identity from resolved pass sizing and run controls."""
    return three_pass_fingerprint(
        source_text, model_name, chunk_size, params, keep_scope=keep_scope,
        **{name: settings[name] for name in (
            'attribute_batch_size', 'attribute_context_chars', 'attribute_target_chars',
            'instruct_target_chars', 'instruct_context_chars')},
        **controls)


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
                    return None
            validate_three_pass_checkpoint(data, chunk_count)
        except (OSError, ValueError, UnicodeError) as exc:
            raise RuntimeError(f"Invalid three-pass checkpoint {get_safe_file_name(path)}: {exc}") from exc
    return data


def _refuse_checkpoint_replay_over_edited_publication(output_path):
    """Preserve a later edit when a completed checkpoint is replayed."""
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
        return  # Older checkpoints have no publication receipt.
    try:
        value = loads_bounded(raw, object_pairs_hook=_unique_pairs,
                           parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Invalid numeric constant')))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise RuntimeError('Generation manifest is invalid; saved progress was preserved.') from error
    if not isinstance(value, dict):
        raise RuntimeError('Generation manifest is invalid; saved progress was preserved.')
    receipt = value.get('publication')
    if receipt is None:
        return  # Existing incomplete and legacy checkpoints remain available.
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


def _save_three_pass_checkpoint(output_path, fingerprint, stage, segmented,
                                chunks_done, named, annotated, resolutions=None,
                                elapsed_s=None, diagnostic_failures=None,
                                failed=None, model_binding=None,
                                diagnostic_segment_resume=None, checkpoint_writer=None,
                                pass2_keep_scope=None, checkpoint_spec_digest=None,
                                segment_chunk_counts=None, reasoning_allowance=None):
    """`failed` (only on a pass-1 fail-fast) carries what the recovery panel
    needs to show and to validate a hand-supplied segmentation: the failed
    chunk's number, its exact source text, how many chunks there are, and the
    attempt records for that chunk (issue #522 s23 / s4.4)."""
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
    if segment_chunk_counts is not None:
        data["segment_chunk_counts"] = segment_chunk_counts
    if reasoning_allowance is not None and reasoning_allowance > 0:
        data["reasoning_allowance"] = reasoning_allowance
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


def require_nonempty_source(source_text):
    if not source_text or not source_text.strip():
        raise ValueError("prepared source contains no text to generate")


_LITERAL_PROVENANCE_FIELDS = ('literal_input_sha256', 'literal_strip_front_matter')


def copy_run_params(params, **changes):
    """Copy params for one run while retaining runtime-only literal provenance.

    `literal_input_sha256` and `literal_strip_front_matter` are set on the
    instance by main() and are not LLMGenParams fields, so a bare replace()
    loses them and Pass 3 binds a different script than the one staged.
    """
    provenance = {name: getattr(params, name) for name in _LITERAL_PROVENANCE_FIELDS
                  if hasattr(params, name)}
    copied = replace(params, **changes)
    for name, value in provenance.items():
        setattr(copied, name, value)
    return copied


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
                    relocate_source_cuts=None, on_run_start=None, count_unspaced_scripts=True):
    """Full flow. Returns the assembled [{speaker,text,instruct}] list, or raises
    RuntimeError if pass 1 exhausts a chunk. first_person_narrator optionally
    seeds that exact character into the pass-2 roster. When output_path is given, saves a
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
    included, so what Setup shows is what the model gets."""
    require_nonempty_source(source_text)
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
            print("Experimental Step 2 alias evidence unavailable: no cast aliases loaded.", flush=True)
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
                         for abstention in analysis.get("auto_quote_abstentions", ())]
    def make_fingerprint(scope):
        native = get_native_three_pass_fingerprint(
            source_text, model_name, chunk_size, params, {
                'attribute_batch_size': attribute_batch_size,
                'attribute_context_chars': attribute_context_chars,
                'attribute_target_chars': attribute_target_chars,
                'instruct_target_chars': instruct_target_chars,
                'instruct_context_chars': instruct_context_chars,
            }, keep_scope=scope, on_exhaustion=on_exhaustion, context_windows=context_windows,
            context_rescue_retries=context_rescue_retries, endpoint=endpoint,
            collect_all_failures=collect_all_failures, attribute_prompt_variant=attribute_prompt_variant,
            attribute_prompt_texts=attribute_prompt_texts, cast_sha256=(cast or {}).get("sha256"),
            attribution_votes=attribution_votes, vote_temperature=vote_temperature,
            first_person_narrator=narrator, speaker_traits=speaker_traits)

        native.update(get_saved_plan_fields(plan, params=params))
        native.update(get_output_estimate_fields(count_unspaced_scripts, source_text))
        native.update(get_quotation_style_fields(params))
        return native

    if run_spec_receipt is not None:
        fingerprint = dict(run_spec_receipt['fingerprint'])
        if run_spec_receipt['spec'].get('legacy_runtime') and {
                **make_fingerprint(keep_scope),
                **get_inert_parser_fields(fingerprint, plan, params)} != fingerprint:
            raise RuntimeError('The native recovery settings changed; saved progress was preserved.')
        scope_fingerprints = {scope: dict(fingerprint) for scope in PASS2_KEEP_SCOPES}
        legacy_fingerprint = dict(fingerprint)
    else:
        fingerprint = make_fingerprint(keep_scope)
        scope_fingerprints = {scope: make_fingerprint(scope) for scope in PASS2_KEEP_SCOPES}
        legacy_fingerprint = make_fingerprint(None)
    initial_binding = get_run_model_binding(client, model_name)
    if initial_binding["failover_model"] is not None:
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
    if state is not None:
        _refuse_checkpoint_replay_over_edited_publication(output_path)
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
                counts = state.get("segment_chunk_counts")
                if ((isinstance(counts, list) and any(count == 0 for count in counts))
                        or "fail" in state.get("resolutions", [])[:state["chunks_done"]]):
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
                    if not is_completed_prefix_matching(
                            state["segmented"][:resume_entries], chunks, resume_chunks,
                            auto_quote_roles=get_segment_auto_quote_policy(controls),
                            bracket_roles=controls.get("bracket_roles"),
                            model_system=is_model_system_allowed(controls),
                            segment_controls=controls,
                            quote_resolutions=quote_resolutions,
                            resolutions=effective_resolutions,
                            segment_chunk_counts=None):
                        raise RuntimeError(
                            "Invalid three-pass checkpoint: saved diagnostic_segment_resume "
                            "prefix does not match completed source chunks; saved progress was preserved.")
    if on_run_start is not None:
        # The checkpoint and cut plan this run actually uses (#2729). Failures
        # an earlier attempt left in the checkpoint are retried, below.
        on_run_start('fresh' if state is None else 'recovered' if (
            state.get('diagnostic_failures') or state.get('diagnostic_segment_resume')) else 'resumed', plan)
    if instruct_context_chars and not state and not collect_all_failures:
        from llm_provider import FailoverClient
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
                                         checkpoint_spec_digest=checkpoint_spec_digest,
                                         segment_chunk_counts=segment_chunk_counts,
                                         reasoning_allowance=(reasoning_allowance.current()
                                                              if reasoning_allowance.has_observations
                                                              else None))
    passes = {}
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
                            "first_person_narrator": narrator or None,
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
        if abstained := Counter(item["reason"] for item in quote_analyses[i].get("auto_quote_abstentions", ())):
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
                **({"html_hints": lines} if (lines := quote_analyses[i].get("html_hints")) else {}),
                **({"auto_quote_roles": True} if get_segment_auto_quote_policy(params)
                   and quote_analyses[i].get("auto_quote_spans") else {}),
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
        segmented.extend(seg)
        if segment_chunk_counts is not None:
            segment_chunk_counts.append(len(seg))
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

    def get_attribution_roster():
        current = sorted(roster_positions, key=roster_positions.get)
        return get_seeded_attribution_roster(current, cast, narrator)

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
    for indexed_batch in iter_unique_entry_batches(segmented, attribute_batch_size, attribute_target_chars):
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
        for indexed_batch in iter_unique_entry_batches(segmented, attribute_batch_size, attribute_target_chars):
            window_number += needs_attribution_model(indexed_batch)
            pending = get_attribute_pending_entries(
                indexed_batch, named, deterministic, diagnostic_failures)
            # Narration alone is not work - without a line to attribute there is
            # nothing to give it context for.
            if not any(index not in deterministic for index, _ in pending):
                continue
            # Each accepted subdivision rebuilds roster. Size the next request with its new speakers.
            def get_attribute_singletons(request_params, window=tuple(pending)):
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
                            attribute_prompt_variant, attribute_prompt_texts, cast, traits)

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
                    reasoning_reservation={"entry_count": len(current),
                                           "per_entry_tokens": ATTRIBUTE_TOKENS_PER_ENTRY}))
                # Admission considers bounded retry growth, not just the starting allowance.
                system_prompt, user_prompt = get_attribute_sizing_request(
                    batch, request_params, roster, contexts, surround,
                    attribute_prompt_variant, attribute_prompt_texts, cast,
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
                roster = get_attribution_roster()
                elapsed_s["attribute"] = attr_base + time.time() - attr_start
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


# Fixed, distinct seeds so a vote is reproducible: the same input yields the
# same samples and therefore the same majority on every run.
_VOTE_SEED_BASE = 1000


def vote_seeds(count):
    """Return `count` distinct, stable seeds for one voted attribution."""
    return [_VOTE_SEED_BASE + index for index in range(count)]


def majority_vote(votes):
    """Return (winner, confidence) for one entry's ballots.

    Confidence is the winning share, which is the signal greedy decoding cannot
    produce: measured on seriesa16, greedy agreed with a unanimous vote 81% of
    the time but with a split vote only 42%, so a split reliably marks a
    contested line. With no majority the first sample wins, keeping the result
    deterministic rather than dependent on tie ordering.
    """
    real = [v for v in votes if v is not None]
    if not real:
        return None, 0.0
    tally = Counter(real)
    best = max(tally.values())
    for vote in real:                      # first sample with the top count
        if tally[vote] == best:
            return vote, best / len(real)
    return real[0], best / len(real)


def _is_full_batch_outage(exhausted, batch_size):
    return (batch_size > 0 and len(exhausted) == batch_size
            and {
                item[0] for item in exhausted
                if isinstance(item, tuple) and len(item) == 2 and item[1] is not None
            } == set(range(batch_size)))


def attribute_batch_voted(client, model_name, frozen_batch, params, roster,
                          votes=1, vote_temperature=0.3, **kwargs):
    """Attribute one batch, optionally by majority vote across seeded samples.

    votes=1 is the greedy path and is byte-identical to calling attribute_batch
    directly, so this is inert unless voting is switched on.

    Above 1, the batch is attributed once per fixed seed at vote_temperature
    and the majority wins per entry. Greedy commits to a single path with no
    way to correct itself: measured on seriesa16, in 30 of 49 disagreements it
    chose a speaker that not one of three samples picked, and in one scene it
    scattered four lines addressed to Rudi across two characters while every
    sample said ROXY.

    Returns (entries, confidences). Each confidence is the winning share, so a
    caller can flag contested lines - a signal greedy cannot produce.
    """
    validate_attribution_vote_settings(votes, vote_temperature)
    if votes == 1:
        result = attribute_batch(client, model_name, frozen_batch, params,
                                 roster, **kwargs)
        return result, [1.0] * len(result or [])

    ballots = []
    fallback = None
    fallback_exhausted = []
    outage_positions = set(range(len(frozen_batch)))
    first_failure = None
    first_exhausted = None
    for vote_number, seed in enumerate(vote_seeds(votes), 1):
        sampled = replace(params, seed=seed, temperature=vote_temperature,
                          attribute_temperature=vote_temperature)
        sample_exhausted = []
        sample_kwargs = {**kwargs, "exhaustion_sink": sample_exhausted}
        try:
            result = attribute_batch(client, model_name, frozen_batch, sampled,
                                     roster, **sample_kwargs)
        except PassExhausted as exc:
            if (_is_full_batch_outage(sample_exhausted, len(frozen_batch))
                    and not ballots and fallback is None):
                # Keep running until every vote confirms the outage or one
                # vote rules it out with a reply or non-outage failure.
                if first_failure is None:
                    first_failure = exc
                    first_exhausted = sample_exhausted
                continue
            # Later votes never ran, so the caller cannot treat this
            # history as proof that every vote was offline.
            exc.votes_observed = vote_number
            raise
        # A reply for a leaf in any vote rules out an outage for that leaf,
        # even when the first fallback supplies the rows we keep.
        outage_positions.intersection_update(
            item[0] for item in sample_exhausted if isinstance(item, tuple) and item[1] is not None)
        if first_failure is not None:
            # A later vote returned without raising, so not every vote disconnected.
            first_failure.votes_observed = vote_number
            raise first_failure
        if sample_exhausted:
            if fallback is None:
                fallback_exhausted = sample_exhausted
                if result and len(result) == len(frozen_batch):
                    fallback = result
            continue
        if result and len(result) == len(frozen_batch):
            ballots.append(result)
    if first_failure is not None:
        if kwargs.get("exhaustion_sink") is not None:
            kwargs["exhaustion_sink"].extend(first_exhausted)
        first_failure.votes_observed = votes
        raise first_failure
    if not ballots:
        if kwargs.get("exhaustion_sink") is not None:
            for item in fallback_exhausted:
                # Preserve a plain exhaustion flag when no row details were supplied.
                if isinstance(item, tuple) and item[0] not in outage_positions:
                    item = (item[0], None)
                kwargs["exhaustion_sink"].append(item)
        return (fallback, [0.0] * len(fallback)) if fallback else ([], [])
    if len(ballots) == 1:
        return ballots[0], [1.0] * len(ballots[0])

    entries, confidences = [], []
    for position in range(len(ballots[0])):
        speakers = [ballot[position].get("speaker") for ballot in ballots]
        winner, confidence = majority_vote(speakers)
        entry = dict(next(ballot[position] for ballot in ballots
                          if ballot[position].get("speaker") == winner))
        entry["speaker"] = winner
        entries.append(entry)
        confidences.append(confidence)
    return entries, confidences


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


REASONING_ALLOWANCE_FLOOR = 1024
_REASONING_EFFORT_DISABLED = frozenset({"none", "off"})
REASONING_EFFORT_ENABLED = frozenset(SERVING_EFFORT_LEVELS) - _REASONING_EFFORT_DISABLED


def _get_effective_reasoning_effort(params):
    effort = getattr(params, "reasoning_effort", None)
    if not effort:
        extra = getattr(params, "provider_extra_body", None)
        if isinstance(extra, dict):
            effort = extra.get("reasoning_effort")
    return effort.strip().lower() if isinstance(effort, str) else ""


def _get_saved_reasoning_allowance(params, checkpoint):
    if _get_effective_reasoning_effort(params) in _REASONING_EFFORT_DISABLED:
        return 0
    saved = (checkpoint or {}).get("reasoning_allowance")
    return saved if type(saved) is int and saved > 0 else 0


def get_initial_reasoning_allowance(params, checkpoint=None):
    """Return the conservative starting reasoning allowance for a run or resume (#3438).

    A non-reasoning model (reasoning_effort unset/none/off and no saved
    positive allowance) gets 0 so its budget stays identical to main.
    """
    seeded = max(0, int(getattr(params, "reasoning_allowance", 0) or 0))
    effort = _get_effective_reasoning_effort(params)
    saved = _get_saved_reasoning_allowance(params, checkpoint)
    effort_tokens = REASONING_ALLOWANCE_FLOOR if effort in REASONING_EFFORT_ENABLED else 0
    return max(saved, seeded, effort_tokens)


class ReasoningAllowance:
    """Track a model's observed thinking-token cost.

    Reasoning tokens bill to completion_tokens but are returned in
    message.reasoning_content, so a ceiling sized on visible output truncates a
    reasoning model mid-thought. A model that never reports reasoning_tokens
    keeps an allowance of zero, so non-reasoning behaviour is unchanged.
    """

    def __init__(self, initial=0):
        self._initial = max(0, int(initial or 0))
        self._observations = []

    @property
    def has_observations(self):
        return bool(self._observations)

    def observe(self, reasoning_tokens, truncated=False):
        """Record one call's thinking cost.

        A truncated response reports only the reasoning it managed to emit
        before hitting the ceiling, not what it wanted. Taking that at face
        value makes the allowance converge upward one small step per chunk,
        truncating every chunk on the way, so a censored observation is
        treated as a lower bound and inflated instead.
        """
        if not reasoning_tokens:
            return
        tokens = int(reasoning_tokens)
        if truncated:
            tokens *= 2
        self._observations.append(tokens)

    def current(self):
        if not self._observations:
            return self._initial
        ordered = sorted(self._observations)
        index = min(len(ordered) - 1, int(len(ordered) * 0.95))
        return max(REASONING_ALLOWANCE_FLOOR, ordered[index])


# Visible output per entry for indexed passes, ~4x the observed need: accepted
# ATTRIBUTE rows are p99 46 characters (~15 tokens) over 8,677 logged responses;
# an instruct row carries a 10-20 word direction.
ATTRIBUTE_TOKENS_PER_ENTRY = 64
INSTRUCT_TOKENS_PER_ENTRY = 160
INDEX_OUTPUT_FLOOR = 1024


def get_indexed_reasoning_request_params(request_params, source_params,
                                        get_singleton_requests, allow_retry_growth,
                                        profile_bound=False):
    """Bound applied reasoning by a fixed source window, preserving raw learning."""
    raw = max(0, int(source_params.reasoning_allowance or 0))
    if not raw:
        return replace(request_params, reasoning_allowance=0,
                       observed_calls=source_params.observed_calls,
                       reasoning_reservation={**request_params.reasoning_reservation,
                           "raw": 0, "applied": 0, "limit": None, "scope": "unobserved"})
    initial = min(source_params.request_initial_max_tokens
                  or (source_params.task_max_tokens if profile_bound else None)
                  or source_params.max_tokens,
                  request_params.hard_max_tokens)
    budgets = [get_effective_max_tokens(
        request_params.hard_max_tokens if allow_retry_growth else initial,
        request_params.context_length,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        request_params.hard_max_tokens, scale_to_context=False,
        max_input_tokens=request_params.max_input_tokens)
        for system, user in get_singleton_requests(request_params)]
    limit = max(0, min(budgets) - INDEX_OUTPUT_FLOOR)
    metadata = {**request_params.reasoning_reservation,
                "raw": raw, "applied": min(raw, limit), "limit": limit,
                "scope": "context" if request_params.context_length else "output_only"}
    resolved = replace(request_params, reasoning_allowance=metadata["applied"],
                       observed_calls=source_params.observed_calls,
                       max_tokens=initial, request_initial_max_tokens=None,
                       reasoning_reservation=metadata)
    return bound_index_request_params(resolved, metadata["entry_count"],
                                      metadata["per_entry_tokens"])


def resolve_index_output_ceiling(entry_count, per_entry_tokens, params):
    """Bound a Pass 2/3 request to what its window can need, or None.

    Without a bound a 1-entry window kept the full 10,000-token budget, and a
    runaway spent it all listing 960 rows (Qwen3-14B, 2026-10-12: 213 s per
    attempt). None until this run has observed a completed call: before that a
    reasoning model's allowance reads 0 and a tight first cap would end in
    reasoning_overflow. Only the first request is bounded; hard_max_tokens is
    left alone so real truncation still escalates."""
    if not getattr(params, "observed_calls", 0):
        return None
    visible = max(INDEX_OUTPUT_FLOOR, max(1, entry_count) * per_entry_tokens)
    return visible + max(0, int(params.reasoning_allowance or 0))


def bound_index_request_params(call_params, entry_count, per_entry_tokens):
    """Return call_params with max_tokens capped by resolve_index_output_ceiling."""
    if getattr(call_params, "request_params_resolver", None):
        call_params = replace(call_params, reasoning_reservation={
            **call_params.reasoning_reservation,
            "entry_count": entry_count, "per_entry_tokens": per_entry_tokens})
    ceiling = resolve_index_output_ceiling(entry_count, per_entry_tokens, call_params)
    if ceiling is None:
        return call_params
    initial = min(call_params.max_tokens, ceiling)
    return replace(call_params, max_tokens=initial, request_initial_max_tokens=initial)


def resolve_completion_ceiling(source_words, params, reasoning_allowance=0, *,
                               source_text=None, count_unspaced_scripts=True):
    """Bound segmentation output, leaving room for invisible reasoning.

    Keep the word-ratio floor and estimate JSON overhead for line-heavy text.
    One object per nonblank line is a budgeting surrogate, not a segmentation
    rule or a tokenizer guarantee. Words-only callers retain their old bound.
    Reasoning is added once, separately from the visible output allowance.
    Chinese and Japanese characters count one token each (#3433), and their
    lines count one object per quoted span and per narration around it,
    unless count_unspaced_scripts is False, which keeps the
    3-characters-per-token, one-object-per-line estimate that saved chunk
    layouts were planned with.
    """
    visible = max(512, math.ceil(max(1, source_words) * params.segment_output_ratio))
    if source_text is not None:
        lines = [line for line in source_text.splitlines() if line.strip()]
        if count_unspaced_scripts:
            lines = [row for line in lines for row in get_unspaced_reply_rows(line)]
        entries = [{"type": "NARRATOR", "text": line} for line in lines]
        serialized = json.dumps(entries, ensure_ascii=False, indent=2)
        estimate = (get_unspaced_output_token_estimate(serialized) if count_unspaced_scripts
                    else get_prompt_token_estimate([{"content": serialized}]))
        visible = max(visible, estimate)
    return visible + max(0, int(reasoning_allowance))


# Chinese and Japanese characters: radicals, CJK punctuation, kana, Bopomofo,
# enclosed and compatibility squares, ideographs, vertical and compatibility
# forms, and full-width forms. These scripts have no spaces, so split() sees
# about one "word" per paragraph, and they tokenize near one token per
# character, not three characters per token (#3433). Korean is written with
# spaces and stays on the word estimate, so Hangul is left out everywhere:
# syllables and jamo, enclosed Hangul (U+3200-321F, U+3260-327F) and
# half-width Hangul (U+FFA0-FFDF).
_UNSPACED_SCRIPT_CHARACTER = re.compile(
    "[\u2e80-\u2fdf\u3000-\u303f\u3040-\u30ff\u3100-\u312f\u31a0-\u31bf\u31f0-\u31ff"
    "\u3220-\u325f\u3280-\u33ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\ufe10-\ufe1f\ufe30-\ufe4f\uff00-\uff9f\uffe0-\uffef"
    "\U0001b000-\U0001b16f\U00020000-\U0003ffff]")


# A quoted span in Chinese or Japanese text: curly double quotes and corner brackets.
_UNSPACED_QUOTE_SPAN = re.compile("(\u201c[^\u201d]*\u201d|\u300c[^\u300d]*\u300d|\u300e[^\u300f]*\u300f)")


def get_unspaced_reply_rows(line):
    """-> the reply rows one Chinese or Japanese line can take: each quoted span
    and each narration run around it (#3433). A Step 1 reply gives speech its
    own row, so a line of dialogue with speech tags is several rows, each with
    its own JSON overhead. Lines without a counted character stay one row, so
    spaced text keeps its estimate."""
    if not _UNSPACED_SCRIPT_CHARACTER.search(line):
        return [line]
    return [part for part in _UNSPACED_QUOTE_SPAN.split(line) if part.strip()] or [line]


def get_unspaced_output_token_estimate(text):
    """Estimate reply tokens with Chinese and Japanese characters at one token each.

    Every other character keeps the 3-characters-per-token rate of
    get_prompt_token_estimate, so text without these characters gets exactly
    that estimate. Only the Step 1 output budget uses this; prompt admission
    keeps get_prompt_token_estimate.
    """
    rest, unspaced = _UNSPACED_SCRIPT_CHARACTER.subn("", text)
    return unspaced + get_prompt_token_estimate([{"content": rest}])


MAX_REPLACEMENT_DENSITY = 0.02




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


def get_prepared_source_with_preprocessing(path, strip_front_matter=True,
                                          report=lambda message: None,
                                          expected_source_sha256=None,
                                          owning_root=None):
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
    from script_selection_binding import _read_source_snapshot, _digest
    from source_encoding import get_decoded_source_text
    digest, raw = _read_source_snapshot(path, include_bytes=True,
                                        owning_root=owning_root)
    if expected_source_sha256 is not None and digest != _digest(expected_source_sha256):
        raise ValueError('Selected source changed before it was read for generation')
    book, source_encoding = get_decoded_source_text(raw)
    book = get_normalized_source_newlines(book)
    if source_encoding != "utf-8":
        report(f"Read {get_safe_file_name(path)} as {source_encoding} (not valid UTF-8)")
    return get_prepared_generation_text(book, strip_front_matter, report)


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
                        expected_source_sha256=None, owning_root=None):
    """-> (text, unicode_report): the source exactly as generation sees it."""
    book, unicode_report, _preprocessing = get_prepared_source_with_preprocessing(
        path, strip_front_matter, report=report,
        expected_source_sha256=expected_source_sha256, owning_root=owning_root)
    return book, unicode_report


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
            or (args.require_matching_checkpoint and args.active_book_token is None)):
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
        book, unicode_report, preprocessing = get_prepared_source_with_preprocessing(
            source_to_prepare, args.strip_front_matter, report=print,
            owning_root=owning_root,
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
        config = load_app_config(get_app_config_path(data_dir, root, app_dir))
        if args.batch_config_sha256 is not None and get_batch_config_digest(config) != args.batch_config_sha256:
            raise ValueError("Batch generation settings changed after sizing. Run preflight again.")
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
    saved_checkpoint = None
    relocate = get_source_cut_plan(admitted_receipt['spec']) if admitted_receipt else args.relocate_source_cuts
    # The Step 1 estimate that plans this run's layout: the receipt's or saved
    # checkpoint's when one is replayed, else the new run's (#3433).
    count_unspaced = get_layout_output_estimate(admitted_receipt['spec']) if admitted_receipt else True
    if not admitted_receipt and not relocate:
        relocate = get_fresh_native_cut_plan(chunk_size, params)
    if admitted_receipt is None and (args.output or get_segment_auto_quote_policy(params)):
        try:
            relocate, saved_checkpoint, _ = get_output_source_cut_plan(output_path, book, relocate)
            if saved_checkpoint is not None:
                count_unspaced = get_layout_output_estimate(saved_checkpoint['fingerprint'])
        except (OSError, ValueError) as error:
            raise RunRefusal("saved_layout_unreadable",
                             f"Cannot read saved generation layout: {get_path_free_text(error)}") from error
    elif admitted_receipt is None:
        # An app run admitted before receipts keeps main's cut plan here, but
        # its layout and identity need the saved plan and estimate, or the
        # checkpoint it resumes no longer matches (#3433, #3480).
        try:
            saved_plan, saved_checkpoint, _ = get_output_source_cut_plan(output_path, book, relocate)
        except (OSError, ValueError):
            saved_checkpoint = None  # The worker's own checkpoint loader decides, as on main.
        if saved_checkpoint is not None:
            if not args.relocate_source_cuts:
                relocate = saved_plan
            count_unspaced = get_layout_output_estimate(saved_checkpoint['fingerprint'])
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
        "attribute_batch_size": attribute_batch_size,
        "attribute_context_chars": attribute_context_chars,
        "attribute_target_chars": attribute_target_chars,
        "instruct_target_chars": instruct_target_chars,
        "instruct_context_chars": instruct_context_chars,
        "attribute_prompt_variant": attribute_prompt_variant,
        "attribute_prompt_texts": attribute_prompt_texts,
        "cast": cast,
    })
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
        for label, index, sample in select_preflight_chunks(book, chunk_size):
            sample_out = f"{output_path}.preflight_{label}.json"
            sample_plan = get_three_pass_planned_calls(sample, planning_settings, params)
            try:
                sample_entries = run_three_pass(
                    client, model_name, sample, params, chunk_size,
                    output_path=sample_out,
                    planned_calls=sample_plan, **run_options)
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

    try:
        entries = run_three_pass(client, model_name, book, params, chunk_size,
                                 output_path=output_path,
                                 planned_calls=planned_calls,
                                 run_id=run_id,
                                 source_normalizations=preprocessing["source_normalizations"],
                                 **({'defer_final_publication': True}
                                    if defer_publication else {}),
                                 **({'require_matching_checkpoint': True}
                                    if args.require_matching_checkpoint else {}),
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
                extra_replacements={manifest_rel: manifest_bytes})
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
        else:
            atomic_json_write(entries, output_path, allow_nonatomic_fallback=False,
                              newline="\n", before_replace=require_source_unchanged)
    print(f"Wrote {len(entries)} entries to {get_safe_file_name(output_path)}")


if __name__ == "__main__":
    main()
