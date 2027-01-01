"""Shared config.json models and shape-safe loading boundary."""

from json_depth import CONFIG_MAX_JSON_DEPTH, load_bounded, loads_bounded
import copy
import logging
import math
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional, Union, get_args, get_origin
from types import UnionType

from pydantic import (AfterValidator, BaseModel, BeforeValidator, Field, JsonValue, TypeAdapter,
                      ValidationError, field_validator, model_validator)
from cast_list_settings import DEFAULT_INCREMENTAL
from export_limits import MAX_PAUSE_MS
from lora_evidence import TTS_MODEL_DEFAULTS
from synthesis_settings import get_synthesis_window_settings, get_synthesis_recovery_settings
from speech_verification_settings import get_speech_verification_settings
from speech_retry import get_speech_retry_settings

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class ConfigWarning:
    field: str
    message: str


@dataclass(frozen=True)
class AppConfigLoadResult:
    data: dict
    warnings: tuple[ConfigWarning, ...]
    # Damaged: the contents were read and they are bad.
    needs_backup: bool = False
    # The file is there but it could not be read, so nothing is known about
    # its contents. It must not be replaced or called damaged (#3838).
    read_error: OSError | None = None


class LLMConfig(BaseModel):
    base_url: str
    api_key: str
    model_name: str
    # Blank limits inherit existing global settings / detected context.
    context_length: Optional[int] = Field(default=None, gt=0, strict=True)
    max_input_tokens: Optional[int] = Field(default=None, gt=0, strict=True)
    max_output_tokens: Optional[int] = Field(default=None, gt=0, strict=True)
    provider_headers: Dict[str, str] = Field(default_factory=dict)
    provider_extra_body: Dict[str, JsonValue] = Field(default_factory=dict)
    # Does this LLM run on this machine's GPU? None = decide from the
    # endpoint (a remote endpoint is not on this GPU; a local one is). When
    # it is not, LLM-only tasks (script, review, personas) no longer hold the
    # GPU lock against audio work, so a hosted-API or CPU-served LLM can
    # annotate one book while the card renders another.
    on_this_gpu: Optional[bool] = None
    # "manual": no HTTP at all - every request the pipeline would send is
    # handed to the user on the Script tab to answer elsewhere and paste back
    # (issue #593). The pipeline's own validation and retries gate the paste.
    transport: Literal["http", "manual"] = "http"
    # How much the model thinks before answering, sent as `reasoning_effort`
    # on every chat completion for this profile (None = the server's default).
    # Folded into the profile request body by llm_provider.get_provider_extra_body,
    # so it reaches script generation, review, personas and nicknames alike.
    reasoning_effort: Optional[Literal["none", "off", "low", "medium", "high", "xhigh"]] = None
    request_timeout_seconds: Optional[float] = Field(default=None, gt=0, le=3600)
    connect_timeout_seconds: Optional[float] = Field(default=None, gt=0, le=300)
    request_interval_seconds: float = Field(default=0, ge=0, le=3600)
    api_retry_limit: Optional[int] = Field(default=None, ge=0, le=10)
    # When the retry budget runs out on a rate limit / 5xx / timeout: give the
    # chunk up ("fail", today's behaviour) or freeze the run for the operator
    # to fix the provider and press Resume ("pause").
    on_api_exhaustion: Literal["fail", "pause"] = "fail"
    # Ask the server to constrain attribution replies to the {n, speaker}
    # JSON schema ("auto": send it, fall back for the run if the server
    # rejects response_format; "off": never). Measured 2026-09-14: on
    # Qwen3.8 at batch 25 it recovered every blank window (54 -> 0).
    structured_output: Literal["auto", "off"] = "auto"
    retry_initial_delay_seconds: float = Field(default=1, ge=0, le=60)
    retry_multiplier: float = Field(default=2, ge=1, le=10)
    retry_max_delay_seconds: float = Field(default=30, ge=0, le=300)
    # Fraction of each retry delay randomised either side (0.2 = +-20%), so
    # parallel workers do not retry a rate-limited provider in lockstep.
    retry_jitter: float = Field(default=0.2, ge=0, le=1)


_LLM_RETRY_DELAY_FIELDS = ("retry_initial_delay_seconds", "retry_multiplier",
                           "retry_max_delay_seconds", "retry_jitter")


def get_llm_retry_delay_settings(llm):
    """Return the four retry-delay settings from an ``llm`` config dict.

    A setting the dict omits takes its ``LLMConfig`` default, so every caller
    shares one copy of those defaults (#2805).
    """
    return {name: llm.get(name, LLMConfig.model_fields[name].default)
            for name in _LLM_RETRY_DELAY_FIELDS}


_TTS_MODEL_DEFAULTS: dict[str, Any] = TTS_MODEL_DEFAULTS


class TTSConfig(BaseModel):
    # Model-setting defaults come from the engine's own table (#1671).
    mode: Literal["local", "external", "mlx"] = _TTS_MODEL_DEFAULTS["mode"]
    url: str = "http://127.0.0.1:7860"
    # MLX mode only (Apple Silicon): its separate interpreter, empty for
    # <project>/mlx_env, and optional per-family model ids or folders.
    mlx_python: str = ""
    mlx_models: Dict[str, str] = Field(default_factory=dict)
    # External mode only: a pool of Gradio TTS servers. Empty means [url].
    # Batch rendering runs parallel_workers lines per endpoint concurrently.
    external_urls: List[str] = Field(default_factory=list)
    external_timeout_seconds: int = Field(default=300, ge=10, le=3600)
    device: str = _TTS_MODEL_DEFAULTS["device"]
    language: str = _TTS_MODEL_DEFAULTS["language"]
    parallel_workers: int = Field(default=2, ge=1)
    batch_seed: Optional[int] = None
    # Opt-in: single-chunk renders derive their seed from text + take.
    reproducible_takes: bool = False
    # Explicit per-backend internal windows; no automatic budget or seam changes.
    synthesis_windows: Annotated[Dict[str, JsonValue], AfterValidator(get_synthesis_window_settings)] = Field(default_factory=get_synthesis_window_settings)
    # Execution policy only; excluded from voice/acoustic identity.
    synthesis_recovery: Annotated[Dict[str, JsonValue], AfterValidator(get_synthesis_recovery_settings)] = Field(default_factory=get_synthesis_recovery_settings)
    speech_verification: Annotated[Dict[str, JsonValue], AfterValidator(get_speech_verification_settings)] = Field(default_factory=get_speech_verification_settings)
    speech_retry: Annotated[Dict[str, JsonValue], AfterValidator(get_speech_retry_settings)] = Field(default_factory=get_speech_retry_settings)
    compile_codec: bool = _TTS_MODEL_DEFAULTS["compile_codec"]
    max_new_tokens: int = Field(default=_TTS_MODEL_DEFAULTS["max_new_tokens"], ge=256, le=8192)
    sub_batch_enabled: bool = True
    sub_batch_min_size: int = Field(default=4, ge=1)
    sub_batch_ratio: float = Field(default=5.0, ge=1)
    sub_batch_max_items: int = Field(default=0, ge=0)
    batch_group_by_type: bool = False
    pause_between_speakers_ms: int = Field(default=500, ge=0, le=MAX_PAUSE_MS)
    pause_same_speaker_ms: int = Field(default=250, ge=0, le=MAX_PAUSE_MS)
    # Voice Design text length (#1232): the persona line a voice is designed
    # from, and later cloned against, is chosen inside this character range.
    design_text_min_chars: int = Field(default=12, ge=1, le=500)
    design_text_max_chars: int = Field(default=500, ge=1, le=500)


PromptVariant = Literal[
    "default", "aliases", "passage", "incremental", "michel", "continuity",
    "michel2", "michel2_full", "michel2_shot", "michel2_spoken"]

# How pass 1 decides what is speech. "auto": quote marks where the chunk makes
# them unambiguous, the model for the rest (the behaviour every three-pass
# result was measured with). "quotes": never ask the model - quoted text is
# dialogue, the rest narration, no pass-1 calls (issue #588; a plain quote
# segmenter finds 99.84% of PDNC's labelled quotations,
# quote_segmenter_pdnc_20260918.json). "llm": always ask the model.
# User-facing names for these stored values are in RECIPES.md ("Pass 1"): auto is shown as
# "Quote marks first, model for the rest (recommended)", quotes as "Quote marks only", lexical as
# "Quote-aware", llm as "Model only". The stored values must not change without a migration.
SegmentationMode = Literal["auto", "quotes", "lexical", "llm"]
Pass1Format = Literal["ordinary", "compact"]
# Pass 3 delivery direction (#1258); must match pass_quality.DELIVERY_DIRECTIONS.
DeliveryDirection = Literal["off", "gaps", "directed", "action_only"]
# Opt-in per-language dialogue-convention prompt pack (#3406); must match
# language_prompt_packs.PROMPT_LANGUAGE_MODES.
PromptLanguage = Literal["off", "auto", "en", "it", "fr", "es", "de", "ru", "zh", "ja", "ko", "pt", "pl"]


class ThreePassModelProfile(BaseModel):
    chunk_size: Optional[int] = Field(default=None, ge=500, le=30000)
    segment_temperature: Optional[float] = Field(default=None, ge=0, le=2)
    attribute_temperature: Optional[float] = Field(default=None, ge=0, le=2)
    instruct_temperature: Optional[float] = Field(default=None, ge=0, le=2)
    segment_output_ratio: Optional[float] = Field(default=None, ge=1.25, le=6.0)
    segmentation: Optional[SegmentationMode] = None
    pass1_format: Optional[Pass1Format] = None


def validate_review_batch_size(value):
    """The one review-batching rule, shared by the config model and review.

    Review reads `generation.review_batch_size` from the saved section, so the
    model must accept exactly what review accepts and refuse exactly what it
    refuses. Keeping the rule here means a stored value review would reject can
    never be written by a Settings save, and a save cannot drop the key (#2335).
    """
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("generation.review_batch_size must be a positive integer")
    return value


# The one place that decides whether #4627's second look is on when config.json does not say.
TURN_SLIP_RECHECK_DEFAULT = True


def is_turn_slip_recheck_on(config):
    """Whether Step 2 may ask again about passages whose speakers do not fit the page (#4627)."""
    return (config.get("generation") or {}).get("three_pass_turn_slip_recheck", TURN_SLIP_RECHECK_DEFAULT) is True


class GenerationConfig(BaseModel):
    chunk_size: int = Field(default=3000, ge=500)
    max_tokens: int = Field(default=4096, ge=256)
    max_input_tokens: Optional[int] = Field(default=None, gt=0, strict=True)
    temperature: float = Field(default=0.6, ge=0, le=2)
    top_p: float = Field(default=0.8, ge=0, le=1)
    top_k: int = Field(default=0, ge=0, le=200)
    min_p: float = Field(default=0, ge=0, le=1)
    presence_penalty: float = Field(default=0.0, ge=-2, le=2)
    banned_tokens: List[str] = Field(default_factory=list)
    merge_narrators: bool = False
    context_rescue_windows: List[Annotated[int, Field(gt=0)]] = Field(
        default_factory=lambda: [2000, 4000, 6000], min_length=1)
    context_rescue_retries: int = Field(default=2, ge=0)
    three_pass_segment_temperature: float = Field(default=0.1, ge=0, le=2)
    three_pass_attribute_temperature: float = Field(default=0.1, ge=0, le=2)
    three_pass_instruct_temperature: float = Field(default=0.1, ge=0, le=2)
    three_pass_segment_output_ratio: float = Field(default=3.0, ge=1.25, le=6.0)
    three_pass_chunk_size: int = Field(default=3000, ge=500, le=1000000)
    # How much text pass 2 sees: entries per attribution window, and characters
    # of the book before/after the window shown as evidence. 2000 is the
    # michel2_full setting that won on every base measured (RECIPES, "Prompt
    # variants x bases"); 0 is what the pre-2026-09-19 scores were taken with.
    three_pass_attribute_batch_size: int = Field(default=25, ge=5, le=100)
    three_pass_attribute_context_chars: int = Field(default=2000, ge=0, le=1000000)
    # Zero retains the saved line-based behavior; positive values opt in.
    three_pass_attribute_target_chars: int = Field(default=0, ge=0, le=1000000)
    three_pass_instruct_target_chars: int = Field(default=0, ge=0, le=1000000)
    three_pass_instruct_context_chars: int = Field(default=0, ge=0, le=1000000)
    # #2080: how much entry text review sends per request. 0 keeps today's
    # review_batch_size entry-count batching; a positive value packs whole
    # entries up to this many characters of entry text (context excluded).
    review_target_chars: int = Field(default=0, ge=0, le=1000000)
    # #2335: entries per review request. Declared so a Settings save keeps it;
    # absent still means 25, exactly as get_review_batching reads it. `ge=1` is
    # for the published schema (peers carry `minimum`); the BeforeValidator runs
    # first and refuses booleans, which `ge=1` alone would coerce to 1.
    review_batch_size: Annotated[int, BeforeValidator(validate_review_batch_size)] = Field(
        default=25, ge=1)
    # Which way the attribution question is asked (attribution_prompt_variants;
    # measured results per variant in RECIPES.md). michel2_full since
    # 2026-09-19, when Muse's cell (90.5 vs michel2 86.6) made it the winner
    # on every base. "default" is the shape the Qwen3-14B rights-clean
    # adapters were trained on - serve those under it. A saved config keeps
    # whatever it holds; only a fresh one gets the new default.
    three_pass_attribute_prompt_variant: PromptVariant = "michel2_full"
    three_pass_segmentation: SegmentationMode = "auto"
    # #744 opt-in: compact labels with per-chunk fallback to full text
    three_pass_pass1_format: Pass1Format = "ordinary"
    # #1258 opt-in: reply-aware Pass 3 notes and performed gaps. "off" until the
    # blind listen and drift gate pick a mode; no UI control yet.
    three_pass_delivery_direction: DeliveryDirection = "off"
    three_pass_quoted_must_be_spoken: bool = True
    three_pass_unquoted_must_be_narrator: bool = True
    # Pass 2: when a batch runs out of retries and the ONLY failures are a
    # name the book never capitalises or a quoted line left unnamed, keep the
    # whole batch and flag just those lines, instead of halving it down to
    # them (#668: one refused label costs a halving per level). Off by default:
    # the A/B (#729) saved 17% of requests but could not separate its accuracy
    # effect from DeepSeek's run-to-run noise.
    three_pass_keep_whole_batch: bool = False
    # Pass 2: a line said by an unnamed member of a group on the cast list
    # (THE STUDENTS) takes the group's name instead of UNKNOWN
    # (attribution_prompt_variants.GROUP_RULE_7). Off by default: measured on
    # one light-novel chapter and five PDNC novels (#653), see that constant.
    three_pass_group_rule: bool = False
    # #1931: one switch builds the cast list in parts and gives Pass 2 its aliases.
    # On since #3781. A saved config keeps whatever it holds, so a saved false
    # stays off; only a config that never held the option gets the new default.
    cast_list_incremental: bool = Field(default=DEFAULT_INCREMENTAL, strict=True)
    cast_list_source_chars: int = Field(default=30000, ge=1, le=1200000, strict=True)
    cast_list_max_tokens: int = Field(default=8000, gt=0, strict=True)
    # Pass 2: every answer also gives the speaker's gender, age group (as they
    # look and act) and an ageless flag (speaker_traits.py). Off by default;
    # measured in character_traits.json (+2.6% tokens, who-speaks unchanged).
    three_pass_speaker_traits: bool = False
    # Pass 2: ask again about short English passages whose speakers do not fit
    # the page (lilia_turn_slip.py, #4627). No UI control yet. The free repair of
    # split paragraphs (#4633) does not depend on it.
    three_pass_turn_slip_recheck: bool = TURN_SLIP_RECHECK_DEFAULT
    three_pass_model_profiles: Dict[str, ThreePassModelProfile] = Field(default_factory=dict)


class TextPromptPreset(BaseModel):
    """Named system/user text for one numbered generation pass."""
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)
    system_prompt: str = Field(default="", max_length=100_000)
    user_prompt: str = Field(default="", max_length=100_000)


class CompactPromptPreset(TextPromptPreset):
    system_prompt: str = Field(min_length=1, max_length=100_000, pattern=r"\S")
    user_prompt: str = Field(min_length=1, max_length=100_000)

    @field_validator("user_prompt")
    @classmethod
    def validate_user_prompt(cls, value):
        from experimental_prompts import validate_experimental_template
        return validate_experimental_template(value, "units")


class DirectedPromptPreset(CompactPromptPreset):
    @field_validator("user_prompt")
    @classmethod
    def validate_user_prompt(cls, value):
        from experimental_prompts import validate_experimental_template
        return validate_experimental_template(value, "batch")


class ReviewPromptPreset(TextPromptPreset):
    """Review pass texts; the user template must fill context and batch."""

    @field_validator("user_prompt")
    @classmethod
    def validate_user_prompt(cls, value):
        from review_prompts import validate_review_template
        return validate_review_template(value)


class CastPromptPreset(BaseModel):
    """Instructions only; the builder appends source and validated roster evidence."""
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)
    whole_book_prompt: str = Field(min_length=1, max_length=100_000, pattern=r"\S")
    incremental_prompt: str = Field(min_length=1, max_length=100_000, pattern=r"\S")


class PromptConfig(BaseModel):
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    # name of the active attribution preset (a builtin variant name or a
    # user preset); generation.three_pass_attribute_prompt_variant is derived
    # from it on save so the CLI keeps working
    attribution_preset: str = Field(default="michel2_full", min_length=1, max_length=80)
    review_system_prompt: Optional[str] = None
    review_user_prompt: Optional[str] = None
    review_labels_only: bool = False
    review_preset: str = Field(default="default", min_length=1, max_length=80)
    review_prompt_presets: List[ReviewPromptPreset] = Field(default_factory=list, max_length=50)
    persona_system_prompt: Optional[str] = None
    persona_user_prompt: Optional[str] = None
    persona_advanced_prompt: Optional[str] = None
    # Added after persona_system_prompt in Advanced (Voice Design) requests.
    # None or blank means the shipped text (#3608).
    voice_design_system_prompt: Optional[str] = Field(default=None, max_length=100_000)
    persona_preset: str = Field(default="default", min_length=1, max_length=80)
    persona_prompt_presets: List[TextPromptPreset] = Field(default_factory=list, max_length=50)
    # user_prompt of a Voice Design preset is the persona_advanced_prompt text.
    voice_design_preset: str = Field(default="default", min_length=1, max_length=80)
    voice_design_prompt_presets: List[TextPromptPreset] = Field(default_factory=list, max_length=50)
    persona_reference_chars: int = Field(default=12000, ge=12000, le=1_000_000)
    persona_allow_unknown_network_context: bool = False
    prompt_language: PromptLanguage = "off"
    cast_preset: str = Field(default="default", min_length=1, max_length=80)
    cast_prompt_presets: List[CastPromptPreset] = Field(default_factory=list, max_length=50)
    pass1_preset: str = Field(default="default", min_length=1, max_length=80)
    pass1_prompt_presets: List[TextPromptPreset] = Field(default_factory=list, max_length=50)
    pass3_preset: str = Field(default="default", min_length=1, max_length=80)
    pass3_prompt_presets: List[TextPromptPreset] = Field(default_factory=list, max_length=50)
    pass1_compact_preset: str = Field(default="default", min_length=1, max_length=80)
    pass1_compact_prompt_presets: List[CompactPromptPreset] = Field(default_factory=list, max_length=50)
    pass3_gaps_preset: str = Field(default="default", min_length=1, max_length=80)
    pass3_gaps_prompt_presets: List[DirectedPromptPreset] = Field(default_factory=list, max_length=50)
    pass3_directed_preset: str = Field(default="default", min_length=1, max_length=80)
    pass3_directed_prompt_presets: List[DirectedPromptPreset] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def validate_review_user_prompt(self):
        """Refuse an active review template that lost a payload (#2093).

        Deliberately a model validator, not a field validator: the Save/POST
        boundary validates the whole PromptConfig, while load_app_config's
        per-field adapters do not. An existing config.json holding a bad
        template therefore still loads and Setup still opens.
        """
        from review_prompts import validate_active_review_user_prompt
        validate_active_review_user_prompt(self.review_user_prompt)
        return self


class PromptPreset(BaseModel):
    """A named, user-editable attribution prompt: which variant (the prompt's
    shape) plus the texts the variant sends - system prompt, user
    instruction/template, and for michel2_shot the worked example."""
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)
    variant: PromptVariant = "default"
    system_prompt: str = Field(default="", max_length=100_000)
    user_prompt: str = Field(default="", max_length=100_000)
    example: str = Field(default="", max_length=100_000)
    builtin: bool = False


_MAX_CONFIG_JSON_DEPTH = CONFIG_MAX_JSON_DEPTH


def _reject_json_constant(name):
    """json.loads accepts NaN/Infinity by default; a config body must not."""
    raise ValueError(f"Provider request body cannot contain {name}")


def _reject_config_json_constant(name):
    """json.load accepts NaN/Infinity by default; config.json must not."""
    raise ValueError(f"Configuration JSON cannot contain {name}")


def _parse_finite_float(text):
    """Reject overflowing JSON float literals such as 1e310 during config load."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Configuration JSON cannot contain non-finite numbers")
    return value


def _reject_nonfinite(value, *, max_depth=_MAX_CONFIG_JSON_DEPTH):
    """Reject non-finite floats or excessive nesting in a provider body.

    A finite JSON integer keeps its full size; only values that cannot be
    written back as readable JSON or exceed the nesting bound are refused.
    """
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, float) and not math.isfinite(current):
            raise ValueError("Provider request body must contain only finite JSON numbers")
        if isinstance(current, dict):
            children = current.values()
        elif isinstance(current, (list, tuple)):
            children = current
        else:
            continue
        next_depth = depth + 1
        if next_depth > max_depth:
            raise ValueError("Provider request body nesting exceeds limit")
        stack.extend((item, next_depth) for item in children)


class AppConfig(BaseModel):
    llm: LLMConfig
    llm_mode: Literal["local", "remote"] = "local"
    llm_local: Optional[LLMConfig] = None
    llm_remote: Optional[LLMConfig] = None
    llm_remote_ssh: Optional[str] = None
    # When the active profile's retries run out (or it refuses on content
    # policy), switch this run to the OTHER profile for the rest of the run.
    # Off by default: the other profile may be a rented endpoint that bills.
    llm_failover: bool = False
    tts: TTSConfig
    prompts: Optional[PromptConfig] = None
    prompt_presets: List[PromptPreset] = Field(default_factory=list, max_length=50)
    generation: Optional[GenerationConfig] = None

    @model_validator(mode="before")
    @classmethod
    def restore_exact_provider_body(cls, data):
        """Resolve the single authoritative provider-body representation.

        The Setup editor explicitly declares raw text authoritative with
        `provider_extra_body_raw`; only then is its JSON text parsed here with
        Python's arbitrary-precision integers. Every other caller's structured
        `provider_extra_body` stays authoritative - stale auxiliary text can
        never supersede it. Both helper fields are stripped before validation,
        and a malformed raw text simply leaves the structured value in place.
        """
        if not isinstance(data, dict):
            return data
        for section in ("llm", "llm_local", "llm_remote"):
            profile = data.get(section)
            if not isinstance(profile, dict):
                continue
            updated = {key: value for key, value in profile.items()
                       if key not in ("provider_extra_body_json", "provider_extra_body_raw")}
            if profile.get("provider_extra_body_raw") is True:
                raw = profile.get("provider_extra_body_json")
                if not isinstance(raw, str) or not raw.strip():
                    raise ValueError("Raw provider request body is required when declared authoritative")
                try:
                    parsed = loads_bounded(raw, max_depth=CONFIG_MAX_JSON_DEPTH, parse_constant=_reject_json_constant)
                except (TypeError, ValueError, RecursionError) as error:
                    raise ValueError("Raw provider request body is not valid JSON") from error
                if not isinstance(parsed, dict):
                    raise ValueError("Raw provider request body must be a JSON object")
                updated["provider_extra_body"] = parsed
            _reject_nonfinite(
                updated.get("provider_extra_body"),
                max_depth=_MAX_CONFIG_JSON_DEPTH - 2,
            )
            data = {**data, section: updated}
        return data


def get_config_section_model(field):
    """Read section and nullability policy directly from a schema field."""
    annotation = field.annotation
    nullable = False
    if get_origin(annotation) in (Union, UnionType):
        arguments = get_args(annotation)
        nullable = type(None) in arguments
        members = [member for member in arguments if member is not type(None)]
        if len(members) == 1:
            annotation = members[0]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation, nullable
    return None, False


def _get_field_adapter(model: type[BaseModel], field_name: str) -> TypeAdapter:
    field = model.model_fields[field_name]
    annotation: Any = field.annotation
    if field.metadata:
        annotated_form: Any = Annotated
        annotation = annotated_form[(annotation, *field.metadata)]
    return TypeAdapter(annotation)


def _migrate_presegment_quotes(config: dict) -> None:
    """The pass-1 knob was a bool, `three_pass_presegment_quotes` (and
    `presegment_quotes` per model profile), until 2026-09-18; it is now the
    three-way `segmentation`. A saved config keeps its meaning: True was the
    automatic rule, False was "always the model". The old key is dropped so
    GET /api/config never shows both."""
    gen = config.get("generation")
    if not isinstance(gen, dict):
        return
    if "three_pass_presegment_quotes" in gen:
        old = gen.pop("three_pass_presegment_quotes")
        gen.setdefault("three_pass_segmentation", "auto" if old is not False else "llm")
    profiles = gen.get("three_pass_model_profiles")
    if isinstance(profiles, dict):
        for profile in profiles.values():
            if isinstance(profile, dict) and "presegment_quotes" in profile:
                old = profile.pop("presegment_quotes")
                if old is not None:
                    profile.setdefault("segmentation", "auto" if old else "llm")


def _validate_present_fields(section_name: str, data: dict,
                             model: type[BaseModel], warnings: list) -> dict:
    validated = dict(data)
    for field_name in model.model_fields:
        if field_name not in validated:
            continue
        try:
            validated[field_name] = _get_field_adapter(model, field_name).validate_python(
                validated[field_name]
            )
        except ValidationError:
            path = f"{section_name}.{field_name}"
            warning = ConfigWarning(path, "Invalid stored value ignored")
            warnings.append(warning)
            logger.warning("Invalid stored config value '%s', ignoring it", path)
            del validated[field_name]
    return validated


def load_app_config_result(path: str) -> AppConfigLoadResult:
    """Load and sanitize present known values without defaults or file writes."""
    warnings = []
    needs_backup = False
    if not os.path.exists(path):
        return AppConfigLoadResult({}, ())
    try:
        with open(path, "r", encoding="utf-8-sig") as config_file:
            loaded = load_bounded(
                config_file, max_depth=CONFIG_MAX_JSON_DEPTH,
                parse_constant=_reject_config_json_constant,
                parse_float=_parse_finite_float,
            )
    except OSError as exc:
        logger.warning("Could not read %s, using defaults: %s", os.path.basename(path), exc.strerror)
        return AppConfigLoadResult(
            {}, (ConfigWarning("$", "Configuration file could not be read"),), read_error=exc
        )
    except (ValueError, RecursionError) as exc:
        logger.warning("Damaged JSON in %s, using defaults: %s", os.path.basename(path), exc)
        return AppConfigLoadResult(
            {}, (ConfigWarning("$", "Configuration file could not be read"),), True
        )
    if not isinstance(loaded, dict):
        logger.warning("Invalid top-level config shape '%s', using defaults", type(loaded).__name__)
        return AppConfigLoadResult(
            {}, (ConfigWarning("$", "Configuration must be a JSON object"),), True
        )
    config = dict(loaded)
    _migrate_presegment_quotes(config)

    for field_name, field in AppConfig.model_fields.items():
        if field_name not in config:
            continue
        model, nullable = get_config_section_model(field)
        if model is not None:
            if nullable and config[field_name] is None:
                continue
            if not isinstance(config[field_name], dict):
                warnings.append(ConfigWarning(field_name, "Invalid section ignored"))
                needs_backup = True
                logger.warning("Invalid '%s' section in config, ignoring it", field_name)
                if nullable:
                    config[field_name] = None
                else:
                    del config[field_name]
                continue
            config[field_name] = _validate_present_fields(
                field_name, config[field_name], model, warnings)
            continue
        try:
            adapter = _get_field_adapter(AppConfig, field_name)
            validated = adapter.validate_python(config[field_name])
            # Collection fields such as prompt_presets remain JSON-native.
            config[field_name] = adapter.dump_python(validated, mode="json")
        except ValidationError:
            warnings.append(ConfigWarning(field_name, "Invalid stored value ignored"))
            logger.warning("Invalid stored config value '%s', ignoring it", field_name)
            del config[field_name]

    return AppConfigLoadResult(config, tuple(warnings), needs_backup)


def _to_plain(value):
    """Recursively convert validated models back to JSON-native data.

    WHY THIS EXISTS. The sanitizer validates some sections into pydantic
    models - `generation.three_pass_model_profiles` is a
    Dict[str, ThreePassModelProfile]. Ten modules load the config and write it
    back (the concurrency cache in llm_bench, personas, nicknames, review,
    project, ...), and every one of them raised
    "Object of type ThreePassModelProfile is not JSON serializable" as soon as
    a profile was configured. Running --dedupe-speakers on setcx18 hit it.

    three_pass_generate already worked around this locally with
    `as_profile_mapping`, whose docstring records the same class of crash. A
    per-module workaround leaves the other nine broken, so the conversion
    belongs here, where the data is produced.

    None-valued fields are dropped, preserving the semantics
    `as_profile_mapping` established: an unset profile key must fall through to
    the caller's default rather than override it with None.
    """
    if hasattr(value, "model_dump"):
        return {key: _to_plain(item)
                for key, item in value.model_dump().items()
                if item is not None}
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    return value


def load_app_config(path: str, *, for_update=False) -> dict:
    """Return the sanitized config data from :func:`load_app_config_result`.

    The result is JSON-native, so a caller may write it back unchanged.
    """
    result = load_app_config_result(path)
    if for_update and (result.needs_backup or result.read_error is not None):
        raise ValueError(f"Cannot update unreadable or damaged configuration: {os.path.basename(path)}")
    return _to_plain(result.data)


def get_review_labels_only(config):
    """Return the configured review mode shared by production and benchmarks."""
    return (config.get("prompts") or {}).get("review_labels_only") is True


def backup_damaged_app_config(path: str) -> str:
    """Create an atomic, metadata-preserving backup beside a damaged config."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_path = f"{path}.damaged-{stamp}-{uuid.uuid4().hex[:8]}.bak"
    temp_path = f"{backup_path}.tmp"
    try:
        shutil.copy2(path, temp_path)
        os.replace(temp_path, backup_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    return backup_path


def get_generation_config(config, model_override=None):
    """Return isolated run settings with one validated active generation model."""
    from lmstudio_settings import get_active_llm_config
    selected = (model_override if model_override is not None else
                get_active_llm_config(config).get(
                    "model_name", "richardyoung/qwen3-14b-abliterated:Q8_0"))
    if (not isinstance(selected, str) or not selected.strip()
            or any(ord(char) < 32 or ord(char) == 127 for char in selected)):
        raise ValueError("generation model must be a nonempty name without control characters")
    result = copy.deepcopy(config)
    active = {**get_active_llm_config(result), "model_name": selected.strip()}
    mode = result.get("llm_mode") or "local"
    result[f"llm_{mode}"] = active
    result["llm"] = copy.deepcopy(active)
    return result
