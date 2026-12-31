"""Settings JSON validation, preview sync, and file-error translation helpers."""

import asyncio
import math
import os
import file_access
from json_depth import CONFIG_MAX_JSON_DEPTH, loads_bounded
from contextlib import contextmanager
from fastapi import HTTPException, Request
from config_settings import (
    _MAX_CONFIG_JSON_DEPTH,
    backup_damaged_app_config,
    load_app_config,
    load_app_config_result,
)
from review_startup import get_safe_error
from lmstudio_settings import get_document_with_retained_cache
from core import AppError, CONFIG_PATH
from utils import atomic_json_write, file_lock
from lora_evidence import get_tts_model_settings
from pronunciation import get_pronunciation_model_context
from synthesis_settings import get_enabled_synthesis_window_settings, get_synthesis_execution_policy
from julie_config_secrets import _LLM_PROFILE_SECTIONS, get_config_local_profile, get_config_to_save


# Leave room for the config model and profile around a nested provider body.
_MAX_SETTINGS_JSON_DEPTH = _MAX_CONFIG_JSON_DEPTH


def _validate_settings_json(value, depth=0):
    """Reject depth and number errors before validation can echo input."""
    if depth > _MAX_SETTINGS_JSON_DEPTH:
        refuse_invalid_request_body()
    if isinstance(value, float) and not math.isfinite(value):
        raise HTTPException(status_code=400, detail="Settings contain a non-finite JSON number; use finite values only.")
    if isinstance(value, dict):
        if depth + 1 > _MAX_SETTINGS_JSON_DEPTH:
            refuse_invalid_request_body()
        for item in value.values():
            _validate_settings_json(item, depth + 1)
    elif isinstance(value, (list, tuple)):
        if depth + 1 > _MAX_SETTINGS_JSON_DEPTH:
            refuse_invalid_request_body()
        for item in value:
            _validate_settings_json(item, depth + 1)


def refuse_invalid_request_body():
    raise HTTPException(status_code=400, detail="Settings contain invalid request-body JSON; no settings were applied.")


def validate_authoritative_raw(profile):
    """One controlled rule for a declared-authoritative provider-body editor.

    Any invalid shape is refused generically before the submitted model is
    formatted, so no submitted value can reach an error response. Auxiliary
    text without the explicit flag is ignored: structured input stays
    authoritative for ordinary API callers.
    """
    if not isinstance(profile, dict) or profile.get("provider_extra_body_raw") is not True:
        return
    raw = profile.get("provider_extra_body_json")
    if not isinstance(raw, str) or not raw.strip():
        refuse_invalid_request_body()
    try:
        parsed = loads_bounded(raw, max_depth=CONFIG_MAX_JSON_DEPTH)
    except (TypeError, ValueError, RecursionError):
        refuse_invalid_request_body()
    if not isinstance(parsed, dict):
        refuse_invalid_request_body()
    _validate_settings_json(parsed, depth=2)


def validate_submitted_raw_sections(payload):
    if isinstance(payload, dict):
        for section in _LLM_PROFILE_SECTIONS:
            validate_authoritative_raw(payload.get(section))


def _get_config_preview_sync(config):
    from config_change_preview import get_config_change_preview
    with file_lock(CONFIG_PATH):
        existing = load_app_config_result(CONFIG_PATH)
        if existing.read_error is not None:
            raise_unreadable_settings(existing.read_error)
        proposal = get_config_to_save(config, existing.data)

        def get_local_baseline(saved):
            # Only compare against the legacy mirror when Save will write a
            # local profile. Otherwise a remote-only save looks like a deletion.
            if proposal.llm_local is None:
                return saved.get("llm_local")
            return get_config_local_profile(saved)

        return get_config_change_preview(existing, proposal, get_local_baseline,
                                         exists=os.path.isfile(CONFIG_PATH))


def raise_unreadable_settings(error):
    """Report settings that could not be read, without calling them damaged."""
    refusal = file_access.get_file_refusal(error, CONFIG_PATH)
    if refusal is not None:
        failure = AppError(409, refusal.message, key=refusal.key, values=refusal.values)
        raise failure from error
    name = os.path.basename(CONFIG_PATH)
    raise AppError(409, f"The settings file {name} could not be read. Check its permissions, then try again.",
                   key="error.settings.unreadable", values={"name": name}) from error


def raise_settings_not_saved(problem, error=None):
    """Say why the settings file could not be read or replaced, and that nothing was saved."""
    name = os.path.basename(CONFIG_PATH)
    if problem.kind == file_access.IN_USE:
        raise AppError(409, f"The settings were not saved, because another program has the settings file {name} open. "
                       "Close that program, then save again.",
                       key="error.settings.file_in_use", values={"name": name}) from error
    if problem.kind == file_access.READ_ONLY:
        raise AppError(409, f"The settings were not saved, because the settings file {name} is read-only. "
                       'Clear "Read-only" in the properties of the file, then save again.',
                       key="error.settings.file_read_only", values={"name": name}) from error
    raise AppError(409, "The settings were not saved, because the system did not let the app read or change the "
                   f"settings file {name}. Check the permissions of the file and its folder, then save again.",
                   key="error.settings.file_denied", values={"name": name}) from error


@contextmanager
def translate_settings_file_errors():
    """Only a file problem becomes a refusal; a full disk and other faults stay as they are."""
    try:
        yield
    except OSError as error:
        problem = file_access.get_file_problem(error, CONFIG_PATH)
        if problem is None:
            raise
        raise_settings_not_saved(problem, error)


def load_config_for_save():
    """The saved settings, for a save. The caller holds the config lock.

    Unreadable settings refuse the save: a replacement would lose them.
    """
    existing = load_app_config_result(CONFIG_PATH)
    if existing.read_error is not None:
        with translate_settings_file_errors():
            raise existing.read_error
    return existing


def apply_config_save(existing, normalized_config):
    """The caller holds the config lock; preserve existing damaged-file backup policy."""
    with translate_settings_file_errors():
        if existing.needs_backup:
            try:
                backup_damaged_app_config(CONFIG_PATH)
            except OSError as exc:
                if file_access.get_file_problem(exc, CONFIG_PATH) is not None:
                    raise
                raise HTTPException(status_code=500, detail=(
                    f"Could not preserve damaged config before saving: {get_safe_error(exc)}")) from exc
        document = get_document_with_retained_cache(normalized_config.model_dump(), existing.data)
        atomic_json_write(document, CONFIG_PATH, allow_nonatomic_fallback=False)


def is_pronunciation_config_change(before, after):
    return (get_pronunciation_model_context(get_tts_model_settings(before)) !=
            get_pronunciation_model_context(get_tts_model_settings(after)))


def get_synthesis_window_model_context(settings):
    return get_enabled_synthesis_window_settings(settings.get("synthesis_windows"))


def is_synthesis_window_config_change(before, after):
    return (get_synthesis_window_model_context(get_tts_model_settings(before)) !=
            get_synthesis_window_model_context(get_tts_model_settings(after)))


def is_synthesis_execution_config_change(before, after, engine):
    saved = get_synthesis_execution_policy(before.get('tts', {}))
    proposed = get_synthesis_execution_policy(after.get('tts', {}))
    active = get_synthesis_execution_policy({key: getattr(engine, '_' + key, None) for key in proposed})
    return saved != proposed or engine is not None and active != proposed


async def ensure_finite_settings_body(request: Request):
    """Reject non-finite JSON before pydantic embeds it in an error response.

    Raw editor text is a JSON string at this point, so its contents are parsed
    here too. The refusal is field-independent: no submitted key, header, body
    value or property name can reach the response or a traceback.
    """
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        return
    _validate_settings_json(payload)
    validate_submitted_raw_sections(payload)
    if isinstance(payload, dict) and ("prompts" in payload or "prompt_presets" in payload):
        from experimental_prompts import (
            PromptTemplateBraceError, PromptTemplateEvidenceError, validate_user_prompt_templates)
        presets = payload.get("prompt_presets")
        # The template check looks up variants in a set. Let AppConfig report
        # malformed variants before a list or dict reaches that lookup.
        if isinstance(presets, list) and any(
                isinstance(preset, dict) and not isinstance(preset.get("variant", "default"), str)
                for preset in presets):
            return
        saved = await asyncio.to_thread(load_app_config, CONFIG_PATH)
        try:
            validate_user_prompt_templates(
                payload.get("prompts") or {}, prompt_presets=presets,
                saved_config=saved)
        except PromptTemplateBraceError as error:
            step, preset, allowed = error.step, error.preset, error.allowed
            raise AppError(
                422,
                f'{step} prompt preset "{preset}" has single curly braces ({{ and }}) '
                f"that are not a supported placeholder ({allowed}). If you included a "
                f"JSON example, double every brace like {{{{ and }}}}, then save again.",
                key="error.prompts.unescaped_braces",
                values={"step": step, "preset": preset, "allowed": allowed},
            ) from error
        except PromptTemplateEvidenceError as error:
            step, preset, needed = error.step, error.preset, error.needed
            raise AppError(
                400,  # the published 422 body has a list in detail, not a sentence
                f'{step} prompt preset "{preset}" has no placeholder for the character\'s text. '
                f"Add at least one of these, then save again: {needed}.",
                key="error.prompts.missing_evidence",
                values={"step": step, "preset": preset, "needed": needed},
            ) from error
