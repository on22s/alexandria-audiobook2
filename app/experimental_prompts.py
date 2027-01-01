"""Strict preset selection for the experimental three-pass request formats."""
from dataclasses import dataclass
import importlib
import re
from string import Formatter

_formatter_field_name_split = importlib.import_module("_string").formatter_field_name_split

EXPERIMENTAL_PROMPT_FIELDS = {
    "pass1_compact": "units", "pass3_gaps": "batch", "pass3_directed": "batch",
}

_PASSAGE_ATTRIBUTION_VARIANTS = frozenset({
    "passage", "michel", "michel2", "michel2_full", "michel2_shot", "michel2_spoken",
})
_TEMPLATE_ATTRIBUTION_VARIANTS = frozenset({
    "default", "aliases", "incremental", "continuity",
})
# Persona families keep their active text in prompts.* beside their presets:
# family, active text key, name in messages, placeholders the run fills, and
# the ones among them that carry the character's text.
_PERSONA_TEMPLATE_FAMILIES = (
    ("persona", "persona_user_prompt", "Persona",
     ("speaker", "narrator_context", "sample_lines", "ref_candidates"),
     ("narrator_context", "sample_lines", "ref_candidates")),
    ("voice_design", "persona_advanced_prompt", "Voice Design", ("character_ref",), ("character_ref",)),
)
_SPEC_NUMBER = re.compile(r"\d+")
_MAX_FORMAT_WIDTH = 1000
_MAX_SPEC_NUMBER_DIGITS = 100


def _is_excessive_spec_number(raw: str) -> bool:
    return len(raw) > _MAX_SPEC_NUMBER_DIGITS or int(raw) > _MAX_FORMAT_WIDTH


@dataclass(frozen=True, slots=True)
class PromptTemplateCheck:
    """One custom prompt template that must survive str.format() (#3925)."""
    step: str
    preset: str
    text: str
    allowed_fields: tuple[str, ...]
    evidence_fields: tuple[str, ...] = ()  # at least one must be present


class PromptTemplateBraceError(ValueError):
    """Raised when a custom prompt template contains unescaped curly braces (#3925)."""

    def __init__(self, allowed: str, *, step: str = "Custom", preset: str = "custom"):
        self.allowed = allowed
        self.step = step
        self.preset = preset
        super().__init__(
            f'{step} prompt preset "{preset}" has single curly braces ({{ and }}) '
            f"that are not a supported placeholder ({allowed}). If you included a "
            f"JSON example, double every brace like {{{{ and }}}}, then save again."
        )


class PromptTemplateEvidenceError(ValueError):
    """Raised when a new persona preset would send the model nothing about the character (#3608)."""

    def __init__(self, needed: str, *, step: str, preset: str):
        self.needed = needed
        self.step = step
        self.preset = preset
        super().__init__(f'{step} prompt preset "{preset}" uses none of {needed}')


def validate_prompt_template_evidence(check):
    """Refuse a checked template that names none of its evidence placeholders."""
    names = {_formatter_field_name_split(name)[0]
             for _, name, _, _ in Formatter().parse(check.text) if name}
    if check.evidence_fields and names.isdisjoint(check.evidence_fields):
        raise PromptTemplateEvidenceError(
            ", ".join(f"{{{name}}}" for name in check.evidence_fields), step=check.step, preset=check.preset)


def validate_prompt_template_braces(template, allowed_fields, *, step: str = "Custom", preset: str = "custom"):
    """Verify a str.format user prompt has no unescaped braces or unsupported placeholders.

    Empty strings and None stay allowed (they mean "use the checked-in default").
    Doubled braces ({{ and }}) are valid literal JSON examples. Standard
    string conversions, format specs, and indexing on allowed fields (such as
    {chunk!s}, {chunk:s}, {chunk[0]}) stay allowed because str.format accepts them.
    """
    if template is None or template == "":
        return template
    allowed_tuple = tuple(allowed_fields)
    allowed_text = ", ".join(f"{{{name}}}" for name in allowed_tuple)
    if not isinstance(template, str):
        raise PromptTemplateBraceError(allowed_text, step=step, preset=preset)
    try:
        parsed = list(Formatter().parse(template))
    except ValueError as error:
        raise PromptTemplateBraceError(allowed_text, step=step, preset=preset) from error
    for _, name, spec, _conversion in parsed:
        if name is None:
            continue
        try:
            first, rest = _formatter_field_name_split(name)
            allowed_field = first in allowed_tuple and all(
                not is_attr and isinstance(index, int) and -100 <= index <= 100
                for is_attr, index in rest
            )
        except ValueError as error:
            raise PromptTemplateBraceError(allowed_text, step=step, preset=preset) from error
        if not allowed_field:
            raise PromptTemplateBraceError(allowed_text, step=step, preset=preset)
        if spec:
            if "{" in spec or "}" in spec:
                raise PromptTemplateBraceError(allowed_text, step=step, preset=preset)
            if any(_is_excessive_spec_number(match.group(0)) for match in _SPEC_NUMBER.finditer(spec)):
                raise PromptTemplateBraceError(allowed_text, step=step, preset=preset)
    try:
        template.format(**{field: "SAMPLE" for field in allowed_tuple})
    except (KeyError, IndexError, ValueError, AttributeError, TypeError) as error:
        raise PromptTemplateBraceError(allowed_text, step=step, preset=preset) from error
    return template


def _get_field(item, key, default=None):
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _has_single_pass_placeholder(text):
    return "{context" in text or "{chunk" in text


def _is_passage_shaped_instruction(user_prompt, attribution_preset, prompt_presets=None):
    """True when prompts.user_prompt mirrors a passage-shaped Step 2 instruction.

    Setup shares one #user-prompt box with Step 2 presets; passage-shaped
    variants never call str.format() on that text and legitimately mention
    literal {"n", "speaker"} JSON shapes. Text with single-pass placeholders
    ({context} or {chunk}) is still formatted in single-pass mode.
    """
    if _has_single_pass_placeholder(user_prompt):
        return False
    if isinstance(prompt_presets, list):
        for preset in prompt_presets:
            name = _get_field(preset, "name")
            variant = _get_field(preset, "variant")
            text = _get_field(preset, "user_prompt")
            if (name == attribution_preset
                    and variant in _PASSAGE_ATTRIBUTION_VARIANTS
                    and text == user_prompt):
                return True
    if attribution_preset in _PASSAGE_ATTRIBUTION_VARIANTS:
        from attribution_prompt_variants import (
            MICHEL2_INSTRUCTION, MICHEL2_SPOKEN_INSTRUCTION, PASSAGE_INSTRUCTION,
        )
        if user_prompt in (PASSAGE_INSTRUCTION, MICHEL2_INSTRUCTION, MICHEL2_SPOKEN_INSTRUCTION):
            return True
    return False


def _get_effective_attribution_variant(attribution_preset, prompt_presets=None):
    if isinstance(prompt_presets, list):
        for preset in prompt_presets:
            if _get_field(preset, "name") == attribution_preset:
                return _get_field(preset, "variant") or "default"
    return attribution_preset


def _get_comparable_text(text):
    """A browser text box turns every line end into LF; config.json may hold CRLF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _get_persona_family_templates(prompts, family, text_key):
    """-> [(preset name, user template, is a preset)] of the active text and every preset."""
    presets = prompts.get(f"{family}_prompt_presets")
    named = [(prompts.get(f"{family}_preset"), prompts.get(text_key), False)]
    named += [(_get_field(preset, "name"), _get_field(preset, "user_prompt"), True)
              for preset in (presets if isinstance(presets, list) else [])]
    return [(str(name or "default"), text, is_preset)
            for name, text, is_preset in named if isinstance(text, str) and text]


def _get_saved_prompt_texts_by_scope(saved_config):
    """-> {scope: set[str]} of prompt texts already stored in config.json."""
    if not isinstance(saved_config, dict):
        saved_config = {}
    prompts = saved_config.get("prompts")
    prompts = prompts if isinstance(prompts, dict) else {}
    all_presets = {
        _get_comparable_text(text) for preset in (saved_config.get("prompt_presets") or [])
        if isinstance(text := _get_field(preset, "user_prompt"), str) and text
    }
    step2 = {
        _get_comparable_text(text) for preset in (saved_config.get("prompt_presets") or [])
        if (_get_field(preset, "variant") or "default") in _TEMPLATE_ATTRIBUTION_VARIANTS
        and isinstance(text := _get_field(preset, "user_prompt"), str) and text
    }
    user_box = set(all_presets)
    saved_user = prompts.get("user_prompt")
    if isinstance(saved_user, str) and saved_user:
        user_box.add(_get_comparable_text(saved_user))
    pass1 = {
        _get_comparable_text(text) for preset in (prompts.get("pass1_prompt_presets") or [])
        if isinstance(text := _get_field(preset, "user_prompt"), str) and text
    }
    pass3 = {
        _get_comparable_text(text) for preset in (prompts.get("pass3_prompt_presets") or [])
        if isinstance(text := _get_field(preset, "user_prompt"), str) and text
    }
    personas = {
        family: frozenset(_get_comparable_text(text)
                          for _, text, _ in _get_persona_family_templates(prompts, family, text_key))
        for family, text_key, *_ in _PERSONA_TEMPLATE_FAMILIES
    }
    return {"user_box": frozenset(user_box), "pass1": frozenset(pass1),
            "pass3": frozenset(pass3), "step2": frozenset(step2), **personas}


def get_prompt_templates_to_check(
    config,
    *,
    mode: str,
    prompt_presets=None,
    saved_config=None,
    step1_uses_model: bool | None = None,
) -> list[PromptTemplateCheck]:
    """Single source of truth deciding which prompt presets are brace-checked (#3925, Rule 15).

    Used by saving, deleting (mode="save") and starting generation (mode="start").
    - mode="save": Setup submits every preset on each save or delete, so text
      already saved on disk in the same family is never judged again. New or
      edited text in Single-pass, Step 1, Step 3, Persona, Voice Design, and
      template-shaped Step 2 presets (selected or unselected) is checked.
    - mode="start": checks only the active saved presets that the run will
      actually format. Step 1 is checked only when the model performs Step 1
      (mode="llm" with ordinary format, or when sizing confirms llm_chunks > 0).
    """
    if mode not in ("save", "start"):
        raise ValueError(f"Unsupported prompt check mode: {mode!r}")
    if not isinstance(config, dict):
        return []
    if "prompts" in config:
        prompts = config.get("prompts")
        presets_list = config.get("prompt_presets") if prompt_presets is None else prompt_presets
        generation = config.get("generation") or {}
    else:
        prompts = config
        presets_list = prompt_presets
        generation = {}
    if not isinstance(prompts, dict):
        return []
    presets_list = presets_list if isinstance(presets_list, list) else []
    generation = generation if isinstance(generation, dict) else {}
    checks: list[PromptTemplateCheck] = []

    if mode == "save":
        saved = _get_saved_prompt_texts_by_scope(saved_config)
        saved_dict = saved_config if isinstance(saved_config, dict) else {}
        submitted_presets = prompt_presets is not None or ("prompts" in config and "prompt_presets" in config)
        saved_presets = saved_dict.get("prompt_presets")
        effective_presets = presets_list if submitted_presets else (
            saved_presets if isinstance(saved_presets, list) else []
        )
        user_prompt = prompts.get("user_prompt")
        attribution_preset = prompts.get("attribution_preset")
        if not attribution_preset:
            from attribution_prompt_variants import resolve_attribution_preset
            saved_generation = saved_dict.get("generation")
            merged_generation = {
                **(saved_generation if isinstance(saved_generation, dict) else {}),
                **generation,
            }
            baseline = {
                **saved_dict,
                "generation": merged_generation,
                "prompt_presets": effective_presets,
            }
            try:
                _, _, attribution_preset = resolve_attribution_preset(baseline)
            except ValueError:
                attribution_preset = "michel2_full"
        if isinstance(user_prompt, str) and user_prompt and _get_comparable_text(user_prompt) not in saved["user_box"]:
            if not _is_passage_shaped_instruction(user_prompt, attribution_preset, effective_presets):
                effective_variant = _get_effective_attribution_variant(attribution_preset, effective_presets)
                if effective_variant in _TEMPLATE_ATTRIBUTION_VARIANTS:
                    if "{roster}" in user_prompt and "{batch}" in user_prompt:
                        checks.append(PromptTemplateCheck(
                            step="Step 2", preset=str(attribution_preset),
                            text=user_prompt, allowed_fields=("roster", "batch"),
                        ))
                    elif _has_single_pass_placeholder(user_prompt):
                        checks.append(PromptTemplateCheck(
                            step="Single-pass", preset="User Prompt",
                            text=user_prompt, allowed_fields=("context", "chunk"),
                        ))
                elif (effective_variant not in _PASSAGE_ATTRIBUTION_VARIANTS
                        or any(field in user_prompt for field in ("{context", "{chunk", "{roster", "{batch"))):
                    checks.append(PromptTemplateCheck(
                        step="Single-pass", preset="User Prompt",
                        text=user_prompt, allowed_fields=("context", "chunk"),
                    ))
        for scope, list_key, step_label, allowed_fields in (
            ("pass1", "pass1_prompt_presets", "Step 1", ("chunk",)),
            ("pass3", "pass3_prompt_presets", "Step 3", ("batch",)),
        ):
            presets = prompts.get(list_key)
            if not isinstance(presets, list):
                continue
            for preset in presets:
                text = _get_field(preset, "user_prompt")
                if isinstance(text, str) and text and _get_comparable_text(text) not in saved[scope]:
                    name = _get_field(preset, "name") or "default"
                    checks.append(PromptTemplateCheck(
                        step=step_label, preset=str(name),
                        text=text, allowed_fields=allowed_fields,
                    ))
        for family, text_key, step_label, allowed_fields, evidence_fields in _PERSONA_TEMPLATE_FAMILIES:
            # API clients may set the active text alone. It never needed a
            # placeholder, so only the new presets must keep one (#3608).
            checks.extend(
                PromptTemplateCheck(step=step_label, preset=name, text=text, allowed_fields=allowed_fields,
                                    evidence_fields=evidence_fields if is_preset else ())
                for name, text, is_preset in _get_persona_family_templates(prompts, family, text_key)
                if _get_comparable_text(text) not in saved[family])
        for preset in presets_list:
            if _get_field(preset, "builtin"):
                continue
            variant = _get_field(preset, "variant") or "default"
            if variant not in _TEMPLATE_ATTRIBUTION_VARIANTS:
                continue
            text = _get_field(preset, "user_prompt")
            if isinstance(text, str) and text and _get_comparable_text(text) not in saved["step2"]:
                name = _get_field(preset, "name") or variant
                # When the active Step 2 template lost {roster} or {batch}, let
                # validate_preset_texts return its missing-placeholder 400.
                if name == attribution_preset and ("{roster}" not in text or "{batch}" not in text):
                    continue
                checks.append(PromptTemplateCheck(
                    step="Step 2", preset=str(name),
                    text=text, allowed_fields=("roster", "batch"),
                ))
        return checks

    # mode == "start"
    pass1_format = generation.get("three_pass_pass1_format") or "ordinary"
    uses_step1 = (
        step1_uses_model if step1_uses_model is not None
        else (generation.get("three_pass_segmentation") == "llm" and pass1_format != "compact")
    )
    delivery_direction = generation.get("three_pass_delivery_direction") or "off"
    pass_specs = []
    if uses_step1:
        pass_specs.append(("pass1", "Step 1", ("chunk",)))
    if delivery_direction == "off":
        pass_specs.append(("pass3", "Step 3", ("batch",)))
    for pass_name, step_label, allowed_fields in pass_specs:
        active = prompts.get(f"{pass_name}_preset") or "default"
        if active == "default":
            continue
        for preset in prompts.get(f"{pass_name}_prompt_presets") or []:
            if _get_field(preset, "name") == active:
                text = _get_field(preset, "user_prompt")
                if isinstance(text, str) and text:
                    checks.append(PromptTemplateCheck(
                        step=step_label, preset=str(active),
                        text=text, allowed_fields=allowed_fields,
                    ))
                break
    active_attr = prompts.get("attribution_preset")
    if isinstance(active_attr, str) and active_attr:
        for preset in presets_list:
            name = _get_field(preset, "name")
            builtin = _get_field(preset, "builtin", False)
            variant = _get_field(preset, "variant") or "default"
            if name == active_attr and not builtin and variant in _TEMPLATE_ATTRIBUTION_VARIANTS:
                text = _get_field(preset, "user_prompt")
                if isinstance(text, str) and text:
                    checks.append(PromptTemplateCheck(
                        step="Step 2", preset=str(active_attr),
                        text=text, allowed_fields=("roster", "batch"),
                    ))
                break
    return checks


def validate_user_prompt_templates(prompts, *, prompt_presets=None, saved_config=None):
    """Validate newly written or edited prompt templates at save/delete time (#3925)."""
    for check in get_prompt_templates_to_check(
        prompts, mode="save", prompt_presets=prompt_presets, saved_config=saved_config
    ):
        validate_prompt_template_braces(
            check.text, check.allowed_fields, step=check.step, preset=check.preset
        )
        validate_prompt_template_evidence(check)


def validate_active_saved_script_prompts(config, *, step1_uses_model: bool | None = None):
    """Validate the active saved custom script prompts before starting a run (#3925)."""
    for check in get_prompt_templates_to_check(
        config, mode="start", step1_uses_model=step1_uses_model
    ):
        validate_prompt_template_braces(
            check.text, check.allowed_fields, step=check.step, preset=check.preset
        )


def get_template_fields(template, label):
    """List the plain format fields in a prompt template.

    Shared by every strict preset validator so passes disagree only on which
    placeholders they allow, not on how a template is parsed (Rule 15).
    """
    if not isinstance(template, str) or not template.strip() or len(template) > 100_000:
        raise ValueError(f"{label} user prompt must contain 1 to 100000 characters")
    fields = []
    for _, name, spec, conversion in Formatter().parse(template):
        if name is not None:
            if spec or conversion:
                raise ValueError(f"{label} user prompt allows only plain placeholders, without formatting")
            fields.append(name)
    return fields


def validate_experimental_template(template, field):
    """Require one complete payload, with no field traversal or format conversion."""
    fields = get_template_fields(template, "Experimental")
    if any(name != field for name in fields):
        raise ValueError(f"Experimental user prompt allows only {{{field}}}, without formatting")
    if fields != [field]:
        raise ValueError(f"Experimental user prompt needs exactly one {{{field}}} payload")
    return template


def resolve_experimental_prompt(config, family):
    """Resolve only the active format, refusing damaged or ambiguous saved selections.

    None means use its checked-in prompt, preserving legacy request identity.
    Inactive presets do not affect a run's request or resume identity.
    """
    field = EXPERIMENTAL_PROMPT_FIELDS[family]
    prompts = config.get("prompts") or {}
    active = prompts.get(f"{family}_preset", "default")
    if active == "default":
        return None, None
    if not isinstance(active, str) or not active.strip() or len(active) > 80:
        raise ValueError(f"Invalid {family} preset selection")
    presets = prompts.get(f"{family}_prompt_presets") or []
    if not isinstance(presets, list):
        raise ValueError(f"Invalid {family} preset list")
    matches = [preset for preset in presets if isinstance(preset, dict) and preset.get("name") == active]
    if len(matches) != 1:
        raise ValueError(f"Selected {family} preset is missing or ambiguous: {active}")
    preset = matches[0]
    system = preset.get("system_prompt")
    if not isinstance(system, str) or not system.strip() or len(system) > 100_000:
        raise ValueError(f"Selected {family} preset needs nonblank system instructions")
    user = validate_experimental_template(preset.get("user_prompt"), field)
    return system, user
