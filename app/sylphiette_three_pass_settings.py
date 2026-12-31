"""Settings, profiles, token ceilings, and reasoning allowance for three-pass generation.

Layer 1 of the three_pass_generate split (#4261); no sibling imports.
"""

from json_depth import CONFIG_MAX_JSON_DEPTH, load_bounded
import json
import math
import os
import re
from dataclasses import replace
from llm_provider import get_provider_extra_body, SERVING_EFFORT_LEVELS
from llm_request_budget import get_prompt_token_estimate
from generate_script import LLMGenParams
from bracket_roles import MODEL_SYSTEM_KEY, get_bracket_roles, is_model_system_allowed
from cast_list_settings import is_cast_built_in_parts
from pass_quality import DELIVERY_DIRECTIONS
from language_prompt_packs import (
    PROMPT_LANGUAGE_KEY,
    resolve_book_prompt_language,
    validate_prompt_language_mode,
)
from quotation_style import QUOTATION_STYLE_KEY
from config_settings import (
    AppConfig,
    GenerationConfig,
    LLMConfig,
    PromptConfig,
    get_llm_retry_delay_settings,
)
from lmstudio_settings import (
    get_active_llm_config,
    get_effective_max_tokens,
    get_failover_llm_config,
    normalize_llm_endpoint,
    TokenBudgetError,
)
from review_startup import get_safe_file_name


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


# Settings that only Review and Personas read. Voice Design belongs to Personas.
_NON_GENERATION_SETTING_PREFIXES = ("review_", "persona_", "voice_design_")


# Without one of these, the worker does not use its Setup default. A save that adds it is a real change.
_UNSHARED_DEFAULTS = frozenset((
    "max_tokens", "top_k", "min_p", "three_pass_segment_temperature", "three_pass_attribute_temperature",
    "context_rescue_windows", "context_rescue_retries", "cast_list_incremental"))


def get_endpoint_case_parts(endpoint):
    """Split an HTTP URL around its case-insensitive components."""
    scheme, _, rest = endpoint.partition("://")
    authority = re.split(r"[/#?]", rest, maxsplit=1)[0]
    userinfo, at, host_port = authority.rpartition("@")
    # Keep a scoped IPv6 interface name in its original spelling.
    host, percent, scope = host_port.partition("%")
    return scheme, userinfo + at, host, percent + scope + rest[len(authority):]


def get_endpoint_identity(url):
    """Ignore padding and scheme/host case. Keep path, port and gateway options exact."""
    endpoint = normalize_llm_endpoint(url)
    if endpoint is None:
        return url
    scheme, userinfo, host, tail = get_endpoint_case_parts(endpoint)
    return scheme.lower() + "://" + userinfo + host.lower() + tail


def get_provider_body_identity(body):
    """Use the original absent value for a request with no extra options."""
    if body == {} or (isinstance(body, str) and not body.strip()):
        return None
    return body


def _get_request_profile(profile):
    if "provider_extra_body" in profile:
        return {**profile, "provider_extra_body": get_provider_body_identity(profile["provider_extra_body"])}
    return profile


def _get_settings_off_default(section, model):
    """-> the saved settings, without those at a Setup default that the worker also uses when they are absent.

    Leaving defaults out, instead of filling them in, keeps a digest the same when an update adds a setting."""
    defaults = {name: field.get_default(call_default_factory=True) for name, field in model.model_fields.items()
                if not field.is_required() and name not in _UNSHARED_DEFAULTS}
    return {name: value for name, value in section.items() if name not in defaults or value != defaults[name]}


def get_batch_config_digest(config):
    """Bind generation and cast inputs the way a run receipt binds its provider.

    Credentials stay out, as in a receipt: a rotated key reaches the same
    endpoint and model. Review and persona settings stay out as well. So does
    what a Setup save adds without an edit (#4677): the defaults an older
    config lacks, and the prompt text that Setup shows.
    """
    from three_pass_run_spec import get_provider_request_digest, get_safe_llm_profile, spec_digest

    def generation_only(section, model):
        return {key: value for key, value in _get_settings_off_default(section, model).items()
                if not str(key).startswith(_NON_GENERATION_SETTING_PREFIXES)}

    def safe_profile(profile):
        saved = _get_settings_off_default(profile, LLMConfig)
        endpoint = saved.pop("base_url", None)
        safe = get_safe_llm_profile(saved)
        if endpoint is not None:
            safe["base_url"] = spec_digest(get_endpoint_identity(endpoint))
        return safe

    generation, prompts = config.get("generation") or {}, dict(config.get("prompts") or {})
    # A batch reads the active preset. Only a single-pass run reads the text that Setup shows for it.
    prompts.pop("system_prompt", None)
    prompts.pop("user_prompt", None)
    if variant := generation.get("three_pass_attribute_prompt_variant"):
        # Without a preset name, the worker sends the prompt of this variant (resolve_attribution_preset).
        prompts.setdefault("attribution_preset", variant)
    profile = _get_request_profile(get_active_llm_config(config))
    failover = _get_request_profile(get_failover_llm_config(config))
    if failover:
        # Without saved retry delays, a failover profile waits less than the Setup defaults
        # (get_failover_request_policy). Its book resumes with either.
        failover = {**failover, **get_llm_retry_delay_settings(failover)}
    return spec_digest({
        "profile": safe_profile(profile),
        "failover": safe_profile(failover),
        "provider_request": get_provider_request_digest(profile, failover),
        "generation": generation_only(generation, GenerationConfig),
        "prompts": generation_only(prompts, PromptConfig),
        **_get_settings_off_default({key: config[key] for key in ("llm_mode", "llm_remote_ssh", "prompt_presets")
                                     if key in config}, AppConfig),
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
        **({"cast_aliases": True} if is_cast_built_in_parts(config) else {}),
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
        cast_aliases=is_cast_built_in_parts(config),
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
        provider_extra_body=get_provider_extra_body(_get_request_profile(llm)) or None,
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
