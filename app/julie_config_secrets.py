"""Config credential redaction, endpoint binding, and save-proposal helpers."""

import copy
from fastapi import HTTPException
from config_settings import AppConfig, GenerationConfig, LLMConfig, PromptConfig, load_app_config
from llm_provider import is_api_key_reference
from lmstudio_settings import get_active_llm_config, get_profile_neutral_values, get_saved_llm_profile
from core import AppError, CONFIG_PATH, _validate_local_llm_base_url


def _normalize_openai_base_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible endpoint without duplicating /v1."""
    url = base_url.strip().rstrip("/")
    if not url:
        return ""
    return url if url.endswith("/v1") else url + "/v1"


_REDACTED_SECRET = "[REDACTED]"


# Every LLM profile section the config holds: the two named profiles the Setup
# tab edits, plus `llm`, the mirror of whichever one is active (written from it
# on save). One list for both the GET redaction and the Save restore, so the
# two cannot drift apart (Rule 15).
_LLM_PROFILE_SECTIONS = ("llm", "llm_local", "llm_remote")


def _redact_provider_headers(headers: dict) -> dict:
    """Return provider headers with every VALUE masked and every NAME kept.

    All values, not just credential-looking names (#2006): a provider's own
    auth header (`x-acme-token`, say) carries a credential under a name no
    pattern can recognise, and masking a non-secret header costs nothing
    because Save restores it by name. The Setup tab still sees which headers
    exist, so the user can add, change or remove one.
    """
    if not isinstance(headers, dict):
        return {}
    return {name: _REDACTED_SECRET for name in headers}


def _get_provider_header_lookup(headers: dict | None) -> dict:
    """One stored header set, keyed by lowercased name.

    HTTP header names are case-insensitive, so `authorization` echoed by the
    browser must find the stored `Authorization` (#2006). The first stored
    spelling of a name wins, which makes a config hand-edited to hold two
    names differing only by case resolve the same way on every save.
    """
    lookup = {}
    if isinstance(headers, dict):
        for name, value in headers.items():
            lookup.setdefault(str(name).lower(), (name, value))
    return lookup


def _restore_provider_headers(incoming: dict, saved: dict | None) -> dict:
    """Map the GET sentinel back to the stored value, header by header.

    A header whose incoming value is the sentinel keeps the stored value of
    that same name; any other value replaces it; a header the client did not
    send stays removed. Names match case-insensitively and the stored spelling
    is kept, so an editor that lowercased a name neither loses the credential
    nor starts a second copy of the same header. A sentinel with no stored
    counterpart is dropped rather than saved as the literal string: writing
    "[REDACTED]" to disk would send that placeholder to the provider as a
    credential, and refusing the save outright would need a new error key for
    a case the Setup tab cannot produce.
    """
    lookup = _get_provider_header_lookup(saved)
    restored = {}
    for name, value in (incoming or {}).items():
        stored = lookup.get(str(name).lower())
        if value == _REDACTED_SECRET:
            if stored is not None:
                restored[stored[0]] = stored[1]
        else:
            restored[stored[0] if stored is not None else name] = value
    return restored


def _redact_config_secrets(config: dict) -> dict:
    """Return a copy safe to send to the browser.

    API credentials are needed by the server but never by the setup page's
    read endpoint.  Keep the sentinel stable so save_config() can preserve an
    unchanged credential without putting the plaintext back on the wire.
    Custom provider headers are credentials too (#2006): they are sent as the
    OpenAI client's default headers, which is exactly where `Authorization:
    Bearer ...` and `x-api-key` live.
    """
    # deepcopy, not a JSON round trip: the loaded config carries pydantic
    # objects (e.g. ThreePassModelProfile) that FastAPI serialises on the way
    # out but json.dumps cannot - the round trip 500'd every GET /api/config
    # on a real config (caught live, 2026-09-14).
    safe = copy.deepcopy(config)
    for section in ("llm", "llm_local", "llm_remote", "tts"):
        value = safe.get(section)
        if isinstance(value, dict) and value.get("api_key"):
            value["api_key_configured"] = True
            if not is_api_key_reference(value["api_key"]):
                value["api_key"] = _REDACTED_SECRET
    for section in _LLM_PROFILE_SECTIONS:
        value = safe.get(section)
        if isinstance(value, dict) and isinstance(value.get("provider_headers"), dict):
            value["provider_headers"] = _redact_provider_headers(value["provider_headers"])
    return safe


def get_api_key_endpoint(base_url):
    """Identify the endpoint to which a stored credential belongs.

    The saved profile's `base_url` and the posted one go through the same
    normalisation the browser's URLs do (`_normalize_openai_base_url`), so a
    saved `http://host:1234` and a posted `http://host:1234/v1` name one
    endpoint (Rule 15, #2006).
    """
    return _normalize_openai_base_url(base_url) if isinstance(base_url, str) else ""


def get_saved_profile_for_endpoint(base_url, existing=None, *, section=None, llm_mode=None):
    """The stored LLM profile whose endpoint matches `base_url`, or None.

    One answer to "which saved profile does this endpoint belong to?", shared
    by GET hydration, Preview, Save and the Test / Load-models requests so
    they cannot disagree about it.

    Two named profiles may share an endpoint with different credentials. A
    Setup form knows which section it is restoring, so `section` disambiguates
    a tie by that role; for the `llm` mirror the active role (`llm_mode`) owns
    the credential. Requests that carry no section (Test / Load-models post a
    single profile-shaped object, static/js/app-eris-setup.js `getEditedLlmProfile`)
    keep the conservative refusal on a real tie rather than guess.
    """
    existing = existing if existing is not None else load_app_config(CONFIG_PATH)
    wanted = get_api_key_endpoint(base_url)
    if not wanted:
        return None
    existing = existing if isinstance(existing, dict) else {}
    profiles = {"llm_local": get_config_local_profile(existing),
                "llm_remote": existing.get("llm_remote"),
                "llm": existing.get("llm")}
    matches = {name: profile for name, profile in profiles.items()
               if isinstance(profile, dict)
               and get_api_key_endpoint(profile.get("base_url")) == wanted}
    active = ("llm_remote" if (llm_mode or existing.get("llm_mode")) == "remote" else "llm_local")
    if "llm" in matches and active in matches:
        matches.pop("llm")
    if not matches:
        return None
    if len(matches) == 1:
        return next(iter(matches.values()))
    if section in matches:
        return matches[section]
    if section == "llm" and active in matches:
        return matches[active]
    return None


def get_endpoint_credential_source(section, endpoint, saved, existing, llm_mode):
    """The one saved profile whose credentials/headers belong to `endpoint`.

    GET hydration, Preview and Save all use this answer. A neutral named slot
    has no saved endpoint: Setup filled it from the active runtime profile,
    which may be the legacy mirror even when another named profile shares that
    endpoint with its own key and headers. Resolving by role alone cannot tell
    those apart, so the runtime profile is the provenance in that case.
    """
    saved = saved if isinstance(saved, dict) else {}
    saved_endpoint = get_api_key_endpoint(saved.get("base_url"))
    if not endpoint or endpoint == saved_endpoint:
        return saved
    runtime = get_active_llm_config(existing) if isinstance(existing, dict) else {}
    runtime_endpoint = get_api_key_endpoint(runtime.get("base_url"))
    # Persisted pre-Save state is the provenance: a named slot saved without an
    # endpoint was hydrated from the active runtime profile by GET. A mode
    # toggle in the form happens after that, so resolving by the NEW mode at
    # this point would hand the slot another profile's key and headers.
    if (section in ("llm_local", "llm_remote") and not saved_endpoint
            and runtime_endpoint == endpoint):
        return runtime
    bound = get_saved_profile_for_endpoint(endpoint, existing, section=section, llm_mode=llm_mode)
    if bound is not None:
        return bound
    if section == "llm" and runtime_endpoint == endpoint:
        return runtime
    return None


def _resolve_redacted_api_key(api_key, base_url, existing=None):
    """The Setup tab's key field holds the GET sentinel for a stored key, and
    the Test / Load-models buttons send that field as-is. Map the sentinel
    back to the stored key of the profile whose base_url matches, so a
    credential is never inherited by an unrelated endpoint. An ambiguous
    match is refused rather than guessed at - the 400 asks for the key
    explicitly."""
    if api_key != _REDACTED_SECRET:
        return api_key
    profile = get_saved_profile_for_endpoint(base_url, existing)
    if profile is not None and profile.get("api_key"):
        return profile["api_key"]
    raise HTTPException(status_code=400, detail="Enter an API key for the changed endpoint, or clear the key field.")


def _resolve_redacted_provider_headers(headers, base_url, existing=None):
    """The Setup tab's header editor holds the GET sentinel for each stored
    header, and the Test / Load-models buttons send that editor as-is. Map each
    sentinel back to the stored value of the profile whose endpoint matches, so
    a connection test still sends the real credential - and never inherits
    another endpoint's. A sentinel with no matching stored header - or an
    endpoint matching more than one profile, which cannot be attributed - is
    dropped, never sent as the literal "[REDACTED]"."""
    if not headers or _REDACTED_SECRET not in headers.values():
        return dict(headers or {})
    profile = get_saved_profile_for_endpoint(base_url, existing)
    saved = profile.get("provider_headers") if isinstance(profile, dict) else None
    return _restore_provider_headers(headers, saved)


def get_config_local_profile(config: dict):
    """Read the local profile, including the legacy single-profile shape."""
    return get_saved_llm_profile({**config, "llm_mode": "local"})


def _restore_redacted_secrets(config: AppConfig, existing: dict) -> AppConfig:
    """Restore credentials represented by the GET sentinel on a save."""
    updates = {}
    for section in ("llm", "llm_local", "llm_remote", "tts"):
        incoming = getattr(config, section, None)
        if incoming is None:
            continue
        saved = (get_config_local_profile(existing or {}) if section == "llm_local"
                 else (existing or {}).get(section))
        saved = saved if isinstance(saved, dict) else {}
        endpoint = get_api_key_endpoint(getattr(incoming, "base_url", None))
        saved_endpoint = get_api_key_endpoint(saved.get("base_url"))
        # One endpoint-bound provenance decision per section, shared by the
        # credential and the headers. GET, Preview and Save all call the same
        # helper, so a neutral slot hydrated from the legacy mirror resolves to
        # that mirror rather than to another named profile at the endpoint.
        source = get_endpoint_credential_source(section, endpoint, saved, existing,
                                                config.llm_mode)
        changes = {}
        if getattr(incoming, "api_key", None) == _REDACTED_SECRET:
            inactive = "llm_remote" if config.llm_mode == "local" else "llm_local"
            unchanged_inactive_blank = (section == inactive and not endpoint and not saved_endpoint
                                        and isinstance((existing or {}).get(section), dict))
            # A URL-less manual profile has no endpoint to bind a key to; its
            # sentinel still means "keep this profile's own stored key".
            unchanged_manual_blank = (saved.get("transport") == "manual" and not endpoint
                                      and not saved_endpoint and bool(saved.get("api_key")))
            needs_explicit_key = (
                (endpoint != saved_endpoint and source is None)
                or (endpoint == saved_endpoint and not endpoint
                    and not unchanged_inactive_blank and not unchanged_manual_blank)
            )
            if needs_explicit_key:
                raise HTTPException(status_code=400, detail=f"Enter an API key for the changed {section} endpoint, or clear the key field.")
            changes["api_key"] = source.get("api_key", "")
        if section in _LLM_PROFILE_SECTIONS:
            # Headers use the same provenance but do not depend on the api_key
            # field being a sentinel: a typed key or an env reference keeps its
            # sentinelled headers, and a header with no stored counterpart is
            # dropped rather than sent as the literal placeholder.
            restored = _restore_provider_headers(
                incoming.provider_headers,
                source.get("provider_headers") if isinstance(source, dict) else None)
            if restored != incoming.provider_headers:
                changes["provider_headers"] = restored
        if changes:
            updates[section] = incoming.model_copy(update=changes)
    return config.model_copy(update=updates, deep=True) if updates else config


def _normalize_and_validate_llm(profile: "LLMConfig") -> "LLMConfig":
    """Return a copy with a normalized, validated local/trusted base URL."""
    if not profile.base_url.strip():
        raise HTTPException(status_code=400, detail="LLM base_url is required")
    url = _normalize_openai_base_url(profile.base_url)
    try:
        _validate_local_llm_base_url(url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return profile.model_copy(update={"base_url": url}, deep=True)


def keep_unsent_fields(config: AppConfig, existing: dict) -> AppConfig:
    """A field the client did not send keeps its saved value.

    The Setup tab posts the sections it knows; anything it does not render
    (a three-pass temperature set by hand, a context-rescue window) arrived
    here as a pydantic default and was written over the saved value on every
    save. `model_fields_set` says which keys the client actually sent, so
    the merge is decided by the request, not by whether a value happens to
    equal its default. A section that the client left out is one with no
    field sent (#4636). An explicit null still resets it."""
    existing = existing or {}
    omitted = {key: existing[key] for key in ("llm_mode", "llm_remote_ssh", "llm_failover")
               if key not in config.model_fields_set and key in existing}
    # Restore only the named slot. The mirror can belong to the other mode.
    # Older profiles can lack required strings. Leave those blank so a stored
    # key never acquires a different endpoint.
    for section in ("llm_local", "llm_remote"):
        profile = existing.get(section)
        if section not in config.model_fields_set and isinstance(profile, dict):
            omitted[section] = LLMConfig.model_validate({**get_profile_neutral_values(), **profile})
    merged = config.model_copy(update=omitted)
    left_out = {"generation": GenerationConfig, "prompts": PromptConfig}
    for section in ("tts", "generation", "prompts", "llm_local", "llm_remote"):
        sent = getattr(config, section)
        if section in left_out and section not in config.model_fields_set:
            sent = left_out[section]()
        saved = get_config_local_profile(existing) if section == "llm_local" else existing.get(section)
        if sent is None or not isinstance(saved, dict):
            continue
        # This hidden response-format option is absent from the Setup form.
        # Other profile options (especially credential-bearing headers) remain
        # explicit inputs, rather than following an edit to another endpoint.
        preserved_fields = ({"structured_output"} if section.startswith("llm_")
                            else type(sent).model_fields)
        keep = {key: value for key, value in saved.items()
                if key not in sent.model_fields_set and key in preserved_fields}
        if keep:
            merged = merged.model_copy(update={section: sent.model_copy(update=keep)}, deep=False)
    if "prompt_presets" not in config.model_fields_set:
        saved_presets = existing.get("prompt_presets")
        if isinstance(saved_presets, list):
            merged = merged.model_copy(update={"prompt_presets": saved_presets}, deep=False)
    return merged


def _get_attribution_selection(merged: AppConfig, sent: AppConfig):
    """-> (variant, texts, preset name) that a save has to store.

    Settings from before presets name only the variant (#581), so a preset that
    is not set stays out of the lookup. A client that sends another variant and
    no preset asks for that variant, so the saved preset gives way (#4636)."""
    from attribution_prompt_variants import resolve_attribution_preset
    settings = merged.model_dump(exclude_unset=True)
    variant, texts, name = resolve_attribution_preset(settings)
    sent_generation = sent.generation.model_dump(exclude_unset=True) if sent.generation else {}
    sends_preset = sent.prompts is not None and "attribution_preset" in sent.prompts.model_fields_set
    if not sends_preset and sent_generation.get("three_pass_attribute_prompt_variant", variant) != variant:
        return resolve_attribution_preset({**settings, "prompts": None})
    return variant, texts, (settings.get("prompts") or {}).get("attribution_preset") or name


def validate_submitted_prompt_templates(config: AppConfig, existing: dict) -> None:
    """Validate submitted text against the same saved settings as the proposal."""
    if not config.model_fields_set.intersection(("prompts", "prompt_presets")):
        return
    from experimental_prompts import (
        PromptTemplateBraceError, PromptTemplateEvidenceError, validate_user_prompt_templates)

    submitted = config.model_dump(include={"prompts", "prompt_presets"}, exclude_unset=True)
    try:
        validate_user_prompt_templates(
            submitted.get("prompts") or {}, prompt_presets=submitted.get("prompt_presets"),
            saved_config=existing)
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


def get_config_to_save(config: AppConfig, existing: dict) -> AppConfig:
    """Return the exact validated Save proposal without writing or resetting.

    Callers hold the config lock while reading and using existing settings.
    """
    validate_submitted_prompt_templates(config, existing)
    # Preserve hidden settings in each named profile before deriving the active
    # mirror. The old `llm` mirror may belong to the other mode after a switch.
    normalized_config = keep_unsent_fields(config.model_copy(deep=True), existing)
    if normalized_config.tts.design_text_min_chars > normalized_config.tts.design_text_max_chars:
        raise HTTPException(status_code=400, detail=(
            "Voice Design text length: the minimum is larger than the maximum."))

    # An omitted dormant profile may hold a retired URL. Validate it when
    # submitted, selected, or eligible for failover.
    active_section = "llm_" + normalized_config.llm_mode
    for section in ("llm_local", "llm_remote"):
        if (section not in config.model_fields_set and section != active_section
                and not normalized_config.llm_failover):
            continue
        profile = getattr(normalized_config, section)
        if profile is not None and profile.base_url.strip() and profile.transport != "manual":
            setattr(normalized_config, section, _normalize_and_validate_llm(profile))

    # Pick the active profile from the toggle, then mirror it into `llm` - the
    # section every consumer (review/generate/personas/nicknames) reads.
    active = getattr(normalized_config, active_section)
    if active is None:
        raise HTTPException(status_code=400, detail=(
            f"llm_mode is '{normalized_config.llm_mode}' but no llm_{normalized_config.llm_mode} "
            f"profile was provided - refusing to save a config where llm_mode "
            f"and the active llm profile would disagree."))
    # The form mirrors the newly selected profile into llm. Its stored key
    # belongs to that named profile, not to the previously active mirror;
    # _restore_redacted_secrets resolves a sentinel by endpoint through the
    # shared resolver when the mirror itself points somewhere else.
    normalized_config.llm = active.model_copy(deep=True)
    normalized_config = _restore_redacted_secrets(normalized_config, existing)
    active = getattr(normalized_config, active_section)
    # Manual transport has no endpoint to normalize or validate: every request
    # is handed to the operator instead of sent over HTTP, and a URL-less
    # profile is a deliberate, round-trippable configuration.
    normalized_config.llm = (active.model_copy(deep=True) if active.transport == "manual"
                             else _normalize_and_validate_llm(active))
    # The active attribution preset decides the variant the run uses;
    # derive the generation key from it (after the merge, so a preset the
    # client did not resend is still found) so the CLI agrees with Setup,
    # and refuse a preset whose template lost its placeholders.
    from attribution_prompt_variants import validate_preset_texts
    try:
        variant, texts, preset_name = _get_attribution_selection(normalized_config, config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    problem = validate_preset_texts(variant, texts, check_braces=False)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    # Setup sends the text on screen with every Save. Keep an unedited copy out
    # of config.json, so a later update of the shipped text still applies (#3608).
    from elinalise_persona_llm import VOICE_DESIGN_SYSTEM_PROMPT
    from language_prompt_packs import is_default
    prompts = normalized_config.prompts
    if prompts is not None:
        updates = {"attribution_preset": preset_name}
        if (prompts.voice_design_preset == "default"
                and is_default(prompts.voice_design_system_prompt, (VOICE_DESIGN_SYSTEM_PROMPT,))):
            updates["voice_design_system_prompt"] = None
        normalized_config.prompts = prompts.model_copy(update=updates)
    generation = normalized_config.generation or GenerationConfig()
    normalized_config.generation = generation.model_copy(
        update={"three_pass_attribute_prompt_variant": variant})
    return normalized_config
