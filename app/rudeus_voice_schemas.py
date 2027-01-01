"""Pydantic request/response schemas, constants, and pure field validators for voice routes (#4261)."""

import json
import re
from json_depth import STATE_MAX_JSON_DEPTH, is_json_depth_exceeded
from typing import Annotated, Dict, List, Literal, Optional, get_args
from fastapi import HTTPException
from pydantic import AfterValidator, BaseModel, Field, ValidationInfo, model_validator, field_validator
from voice_config_store import ensure_voice_config_storable
from tts import get_style_timeline_index
from delivery_clips import DELIVERY_CLIP_NAMES
from delivery_clip_design import get_validated_delivery_phrase
from elinalise_persona_parts import PersonaStage
from json_metadata import extract_bounded_json_object
from persona_validation import DESIGN_COUNT_MAX, validate_persona_payload


# These handlers can refuse a valid request with a string detail. Keep FastAPI's
# ValidationError items for failures that happen before the handler runs.
_VOICE_RESPONSES = {
    422: {
        "description": "Validation Error",
        "content": {"application/json": {"schema": {
            "type": "object",
            "required": ["detail"],
            "properties": {"detail": {"anyOf": [
                {"type": "string"},
                {"type": "array", "items": {"$ref": "#/components/schemas/ValidationError"}},
            ]}},
        }}},
    },
}

NarratorStrategy = Literal["global", "focus", "chapter", "character", "gender", "age",
                           "gender_age", "character_gender", "character_age", "character_gender_age"]


class VoiceStylePoint(BaseModel):
    model_config = {"extra": "allow"}
    from_index: int | float | str = 0
    character_style: Optional[str] = ""

    @field_validator("from_index", mode="before")
    @classmethod
    def validate_from_index(cls, value):
        index = get_style_timeline_index({"from_index": value})
        return value if isinstance(value, (float, str)) else index


class VoiceVersionPoint(BaseModel):
    """From chunk `from_index` on, the character speaks with voice version
    `version_id` (a settled age/gender state, #653); None = the main voice
    again, for a state that changes back."""
    model_config = {"extra": "allow"}
    from_index: int | float | str = 0
    version_id: Optional[str] = Field(default=None, min_length=1, max_length=80)

    @field_validator("from_index", mode="before")
    @classmethod
    def validate_from_index(cls, value):
        index = get_style_timeline_index({"from_index": value})
        return value if isinstance(value, (float, str)) else index


class VoiceConfigItem(BaseModel):
    voice_presentation: Optional[str] = Field(default="", max_length=500)
    type: str = "custom"
    voice: Optional[str] = "Ryan"
    character_style: Optional[str] = ""
    default_style: Optional[str] = ""  # backward compat, prefer character_style
    seed: Optional[str] = "-1"
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    adapter_id: Optional[str] = None
    adapter_path: Optional[str] = None
    adapter_generation_sha256: Optional[str] = None
    description: Optional[str] = ""  # voice description (for design type)
    members: Optional[List[str]] = None  # speaker names to voice at once (ensemble type)
    # "Alias of" in the Voices tab: speak with this other speaker's voice
    # (ProjectManager._resolve_alias). Undeclared, the field was dropped by
    # model_dump() on every save, so no alias set in the UI ever took effect.
    alias_of: Optional[str] = None
    # NOTE: the legacy "alias" key is deliberately NOT a writable field here.
    # tts.get_resolved_speaker honors it as a fallback, but the guarded save
    # merge clears it whenever alias_of is explicitly provided (see
    # _apply_voice_save), so no public alias bypass is introduced (#1724 C020).
    # Character approved by the user for this book (#522 17.1); a UI flag,
    # nothing downstream reads it.
    ready: bool = False
    persona_status: str = "unreviewed"
    voice_status: str = "unassigned"
    active_version: Optional[str] = None
    active_candidate: Optional[str] = None
    age_group: Optional[str] = None
    versions: Dict[str, Dict] = Field(default_factory=dict)
    candidates: List[Dict] = Field(default_factory=list)
    narrator_strategy: Optional[NarratorStrategy] = None
    # Identity anchors that take over from a line onward (tts.active_character_style):
    # [{"from_index": N, "character_style": "..."}]. Set from the Editor.
    style_timeline: Optional[List[Optional[VoiceStylePoint]]] = Field(default_factory=list)
    version_timeline: Optional[List[Optional[VoiceVersionPoint]]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ensemble_members(self):
        if self.type == "ensemble":
            if not self.members:
                raise ValueError("ensemble voices must include at least one member")
            if any(not member.strip() for member in self.members):
                raise ValueError("ensemble member names cannot be blank")
        return self

    @field_validator("adapter_generation_sha256")
    @classmethod
    def validate_adapter_generation(cls, value):
        return get_validated_adapter_generation(value)


def get_validated_adapter_generation(value):
    """-> the adapter generation pin, or ValueError. The one pin rule for a
    top-level entry and for a version overlaid on it (#1804)."""
    if value is None:
        return value
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("adapter_generation_sha256 must be 64 lowercase hex characters or null")
    return value


BOOK_TOKEN_PATTERN = r"^[0-9a-f]{64}$"


class StateRequestScope(BaseModel):
    """A request about one character state of the book the client is showing
    (#1040 review C35: one definition for every state request)."""
    state_version: Optional[str] = Field(default=None, min_length=1, max_length=80)
    book_token: Optional[str] = Field(default=None, pattern=BOOK_TOKEN_PATTERN)


def _validate_utf8_text(value: str, *, label: str = "Text") -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8 text") from exc
    return value


Utf8Text = Annotated[str, AfterValidator(_validate_utf8_text)]


class SuggestVoicesRequest(StateRequestScope):
    only_unset: bool = False  # only suggest for characters not already set to a lora/builtin_lora voice
    max_lines: int = 8        # how many sample dialogue lines per character to feed the matcher
    cast: Optional[Utf8Text] = None
    characters: Optional[List[Utf8Text]] = None


_SUGGESTION_STRING_FIELDS = (
    "state_version",
    "book_token",
    "book_id",
    "adapter_id",
    "character_style",
    "reason",
    "character_gender",
    "character_age_group",
    "voice_gender",
    "voice_age_group",
    "trait_evidence",
    "local_trait_evidence",
    "llm_trait_evidence",
    "gender_confidence",
    "age_confidence",
)

_SUGGESTION_BOOL_FIELDS = (
    "gender_fallback",
    "existing_trait_mismatch",
)


def _validate_suggestion_payload(suggestion: Dict, *, context: str | None = None) -> Dict:
    """Validate every suggestion field read by `_apply_voice_suggestions` (#4077)."""
    prefix = f"suggestions[{context!r}]" if context is not None else "suggestion"
    for field in _SUGGESTION_STRING_FIELDS:
        val = suggestion.get(field)
        if val is not None:
            if not isinstance(val, str):
                raise ValueError(f"{prefix}.{field} must be a string or null")
            _validate_utf8_text(val, label=f"{prefix}.{field}")
    for field in _SUGGESTION_BOOL_FIELDS:
        if field in suggestion:
            val = suggestion[field]
            if val is not None and not isinstance(val, bool):
                raise ValueError(f"{prefix}.{field} must be a boolean or null")
    return suggestion


class VoiceSuggestionApplyRequest(BaseModel):
    character: Utf8Text
    cast: Optional[Utf8Text] = None
    suggestion: Dict
    # Confirmed after a 409 "voice_overrides": clear the alias, version
    # timeline and narrator strategy that would keep another voice effective
    # (#1800, #2015).
    clear_overrides: bool = False

    @field_validator("suggestion")
    @classmethod
    def validate_suggestion(cls, value: Dict) -> Dict:
        return _validate_suggestion_payload(value)


class VoiceSuggestionApplyBulkRequest(BaseModel):
    cast: Optional[Utf8Text] = None
    suggestions: Dict[str, Dict]
    clear_overrides: bool = False

    @field_validator("suggestions")
    @classmethod
    def validate_suggestions(cls, value: Dict[str, Dict]) -> Dict[str, Dict]:
        for character, suggestion in value.items():
            _validate_suggestion_payload(suggestion, context=character)
            _validate_utf8_text(character, label="Character name")
        return value


class VoiceTargetScope(BaseModel):
    version_id: Optional[str] = Field(default=None, min_length=1, max_length=80)
    book_token: Optional[str] = Field(default=None, pattern=BOOK_TOKEN_PATTERN)


class VoiceBookScope(BaseModel):
    book_token: Optional[str] = Field(default=None, pattern=BOOK_TOKEN_PATTERN)


class GeneratePersonasRequest(StateRequestScope):
    advanced: bool = False
    # Which part of an advanced run to do (#4307). "all" is the full run. The
    # other values run one part, from what the part before it saved.
    stage: PersonaStage = "all"
    batch_size: int = 40
    # Sample spoken lines per character in the persona prompt (#522 12.1).
    context_lines: int = Field(default=8, ge=1, le=200)
    speaker: Optional[str] = Field(default=None, max_length=200)
    age_group: Optional[str] = Field(default=None, max_length=40)
    # Only characters with no entry in voice_config.json (the ones /api/voices
    # reports as persona_pending); the rest keep their persona and preview.
    # Issue #602: a script regenerated with more chapters should not re-roll
    # every voice.
    new_only: bool = False
    # Design this speaker's voice from one of their own lines, keeping the
    # current persona description and skipping the LLM (#1232).
    ref_text: Optional[str] = Field(default=None, min_length=1, max_length=500)
    # How many voices to design from ref_text in one task, each a saved candidate (#1313).
    design_count: Optional[int] = Field(default=None, ge=1, le=DESIGN_COUNT_MAX)


class PersonaDescriptionRequest(BaseModel):
    speaker: Annotated[Utf8Text, Field(min_length=1, max_length=200)]
    version_id: Optional[str] = Field(default=None, min_length=1, max_length=80)
    book_token: str = Field(pattern=BOOK_TOKEN_PATTERN)
    description: str = Field(min_length=1, max_length=4000)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        # The rule for a persona that the user pastes in, so part 3 can use every saved text.
        return validate_persona_payload({"description": value, "ref_text": "unused"})["description"]


class PersonaRecoveryRequest(StateRequestScope):
    speaker: str = Field(min_length=1, max_length=200)
    persona_json: str = Field(min_length=2, max_length=10000)
    resume: bool = False


def _validate_persona_recovery(value: str) -> tuple[str, str]:
    try:
        parsed = extract_bounded_json_object(value, max_depth=STATE_MAX_JSON_DEPTH)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"Persona JSON is invalid: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=422, detail="Persona output must be a JSON object")
    try:
        normalized = validate_persona_payload(parsed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return normalized["description"], normalized["ref_text"]


def _validate_voice_config(value: Dict, *, versioned_candidate: bool = False) -> Dict:
    # A candidate within a version has both the version and its candidate list as extra parents.
    limit = STATE_MAX_JSON_DEPTH - (5 if versioned_candidate else 3)
    if is_json_depth_exceeded(value, limit):
        raise ValueError(f"Voice config nesting exceeds maximum supported depth ({limit})")
    # Check nested numbers and UTF-8 keys and values before taking any locks.
    ensure_voice_config_storable(value)
    return value


class VoiceVersionRequest(BaseModel):
    book_token: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    version_id: str = Field(min_length=1, max_length=80)
    age_group: str = Field(default="adult", max_length=40)
    config: Annotated[Dict, AfterValidator(_validate_voice_config)] = Field(default_factory=dict)


class VoiceCandidateRequest(VoiceTargetScope):
    candidate_id: str = Field(min_length=1, max_length=80)
    config: Dict = Field(default_factory=dict)

    @field_validator("config")
    @classmethod
    def validate_config(cls, value: Dict, info: ValidationInfo) -> Dict:
        return _validate_voice_config(value, versioned_candidate=info.data.get("version_id") is not None)


class VoiceCandidateFavoriteRequest(VoiceTargetScope):
    favorite: bool


class NarratorStrategyRequest(BaseModel):
    strategy: NarratorStrategy
    book_token: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class NarratorPreviewRequest(BaseModel):
    strategy: NarratorStrategy
    focus_speaker: Optional[str] = Field(default=None, max_length=200)
    narrator_version: Optional[str] = Field(default=None, max_length=80)


class VoiceApprovalRequest(VoiceTargetScope):
    persona_status: Optional[str] = Field(default=None, pattern="^(unreviewed|generated|reviewed|approved|rejected)$")
    voice_status: Optional[str] = Field(default=None, pattern="^(unreviewed|generated|reviewed|approved|rejected)$")


class PersonaVoiceAuditRequest(VoiceTargetScope):
    persona_ref: Optional[str] = Field(default=None, max_length=200)
    persona_description: Optional[str] = Field(default=None, max_length=1000)
    voice_adapter_id: Optional[str] = Field(default=None, max_length=200)
    suggestion_reason: Optional[str] = Field(default=None, max_length=500)


class StylePointRequest(BaseModel):
    model_config = {"extra": "allow"}
    from_index: int = Field(ge=0)
    character_style: str = Field(max_length=400)
    book_token: Optional[str] = Field(default=None, pattern=BOOK_TOKEN_PATTERN)
    expected_book_token: Optional[str] = Field(default=None, pattern=BOOK_TOKEN_PATTERN)

    @field_validator("from_index", mode="before")
    @classmethod
    def validate_from_index(cls, value):
        return get_style_timeline_index({"from_index": value})


class VersionTimelineRequest(BaseModel):
    book_token: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    expected_chunks_revision: Optional[str] = Field(default=None, pattern=BOOK_TOKEN_PATTERN)
    expected_timeline_revision: Optional[str] = Field(default=None, pattern=BOOK_TOKEN_PATTERN)
    points: Optional[List[Optional[VoiceVersionPoint]]]


DeliveryClipName = Literal["whisper", "shout"]
if get_args(DeliveryClipName) != DELIVERY_CLIP_NAMES:
    raise RuntimeError("DeliveryClipName must stay aligned with DELIVERY_CLIP_NAMES")


class DeliveryLineItem(BaseModel):
    from_index: int = Field(ge=0, le=2**53 - 1)
    from_uid: Optional[str] = None
    clip: Optional[DeliveryClipName] = None  # None clears the line


class DeliveryLinesRequest(BaseModel):
    book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_chunks_revision: Optional[str] = Field(default=None, pattern=BOOK_TOKEN_PATTERN)
    lines: List[DeliveryLineItem] = Field(min_length=1, max_length=50)


class DeliveryClipRequest(BaseModel):
    book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    version_id: Optional[str] = Field(default=None, min_length=1, max_length=80)
    ref_audio: str = Field(min_length=1, max_length=500)
    ref_text: str = Field(min_length=1, max_length=2000)


class DeliveryClipDesignRequest(BaseModel):
    book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    version_id: Optional[str] = Field(default=None, min_length=1, max_length=80)
    phrase: Optional[Utf8Text] = None  # None: the w1 default for the clip
    confirm_child_shout: bool = False

    @field_validator("phrase")
    @classmethod
    def validate_phrase(cls, value):
        return None if value is None else get_validated_delivery_phrase(value)


class DeliveryClipFreezeRequest(DeliveryClipDesignRequest):
    preview_file: str = Field(min_length=1, max_length=255)


class GuardedVoiceSaveRequest(BaseModel):
    revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    voices: Dict[str, Optional[VoiceConfigItem]]


class SingleVoicePreviewRequest(BaseModel):
    # No length cap here: the canonical roster has no speaker-name
    # length limit, so a cap would refuse legitimate long names.
    # Membership in the loaded active roster + CAS stays authoritative.
    source_speaker: str = Field(min_length=1)
    revision: str = Field(pattern=BOOK_TOKEN_PATTERN)
    book_token: str = Field(pattern=BOOK_TOKEN_PATTERN)


class VoiceSeedRepairRequest(BaseModel):
    revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
