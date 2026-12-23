"""Strict preset selection for the experimental three-pass request formats."""
from string import Formatter

EXPERIMENTAL_PROMPT_FIELDS = {
    "pass1_compact": "units", "pass3_gaps": "batch", "pass3_directed": "batch",
}

_PASSAGE_ATTRIBUTION_VARIANTS = frozenset({
    "passage", "michel", "michel2", "michel2_full", "michel2_shot", "michel2_spoken",
})
_TEMPLATE_ATTRIBUTION_VARIANTS = frozenset({
    "default", "aliases", "incremental", "continuity",
})


class PromptTemplateBraceError(ValueError):
    """Raised when a custom prompt template contains unescaped curly braces (#3925)."""

    def __init__(self, allowed: str):
        self.allowed = allowed
        super().__init__(
            f"This custom prompt has single curly braces ({{ and }}) that are not a "
            f"supported placeholder ({allowed}). If you included a JSON example, double "
            f"every brace like {{{{ and }}}}, then save again."
        )


def validate_prompt_template_braces(template, allowed_fields):
    """Verify a str.format user prompt has no unescaped braces or unsupported placeholders.

    Empty strings and None stay allowed (they mean "use the checked-in default").
    Doubled braces ({{ and }}) are valid literal JSON examples.
    """
    if template is None or template == "":
        return template
    allowed_tuple = tuple(allowed_fields)
    allowed_text = ", ".join(f"{{{name}}}" for name in allowed_tuple)
    if not isinstance(template, str):
        raise PromptTemplateBraceError(allowed_text)
    try:
        parsed = list(Formatter().parse(template))
    except ValueError as error:
        raise PromptTemplateBraceError(allowed_text) from error
    for _, name, spec, conversion in parsed:
        if name is not None and (spec or conversion or name not in allowed_tuple):
            raise PromptTemplateBraceError(allowed_text)
    return template


def _is_passage_shaped_instruction(user_prompt, attribution_preset, prompt_presets=None):
    """True when prompts.user_prompt mirrors a passage-shaped Step 2 instruction.

    Setup shares one #user-prompt box with Step 2 presets; passage-shaped
    variants never call str.format() on that text and legitimately mention
    literal {"n", "speaker"} JSON shapes.
    """
    if isinstance(prompt_presets, list):
        for preset in prompt_presets:
            if isinstance(preset, dict):
                name = preset.get("name")
                variant = preset.get("variant")
                text = preset.get("user_prompt")
            else:
                name = getattr(preset, "name", None)
                variant = getattr(preset, "variant", None)
                text = getattr(preset, "user_prompt", None)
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
            name = preset.get("name") if isinstance(preset, dict) else getattr(preset, "name", None)
            if name == attribution_preset:
                variant = preset.get("variant") if isinstance(preset, dict) else getattr(preset, "variant", None)
                return variant or "default"
    return attribution_preset


def validate_user_prompt_templates(prompts, *, prompt_presets=None):
    """Validate single-pass, Step 1, and Step 3 user prompt templates at save time (#3925)."""
    if not isinstance(prompts, dict):
        return
    user_prompt = prompts.get("user_prompt")
    if isinstance(user_prompt, str) and user_prompt:
        attribution_preset = prompts.get("attribution_preset") or "michel2_full"
        effective_variant = _get_effective_attribution_variant(attribution_preset, prompt_presets)
        if (effective_variant in _TEMPLATE_ATTRIBUTION_VARIANTS
                and ("{roster}" in user_prompt or "{batch}" in user_prompt)):
            allowed = ("roster", "batch")
        else:
            allowed = ("context", "chunk")
        try:
            validate_prompt_template_braces(user_prompt, allowed)
        except PromptTemplateBraceError:
            if not _is_passage_shaped_instruction(user_prompt, attribution_preset, prompt_presets):
                raise
    for list_key, allowed_fields in (
        ("pass1_prompt_presets", ("chunk",)),
        ("pass3_prompt_presets", ("batch",)),
    ):
        presets = prompts.get(list_key)
        if not isinstance(presets, list):
            continue
        for preset in presets:
            text = preset.get("user_prompt") if isinstance(preset, dict) else getattr(preset, "user_prompt", None)
            if isinstance(text, str) and text:
                validate_prompt_template_braces(text, allowed_fields)


def validate_active_saved_script_prompts(config):
    """Validate the active saved custom script prompts before starting a run (#3925)."""
    if not isinstance(config, dict):
        return
    prompts = config.get("prompts") or {}
    if not isinstance(prompts, dict):
        return
    for pass_name, allowed_fields in (("pass1", ("chunk",)), ("pass3", ("batch",))):
        active = prompts.get(f"{pass_name}_preset") or "default"
        if active == "default":
            continue
        for preset in prompts.get(f"{pass_name}_prompt_presets") or []:
            name = preset.get("name") if isinstance(preset, dict) else getattr(preset, "name", None)
            if name == active:
                text = preset.get("user_prompt") if isinstance(preset, dict) else getattr(preset, "user_prompt", None)
                if isinstance(text, str) and text:
                    validate_prompt_template_braces(text, allowed_fields)
                break
    active_attr = prompts.get("attribution_preset")
    if isinstance(active_attr, str) and active_attr:
        for preset in config.get("prompt_presets") or []:
            name = preset.get("name") if isinstance(preset, dict) else getattr(preset, "name", None)
            builtin = preset.get("builtin") if isinstance(preset, dict) else getattr(preset, "builtin", False)
            variant = (preset.get("variant") if isinstance(preset, dict) else getattr(preset, "variant", None)) or "default"
            if name == active_attr and not builtin and variant in _TEMPLATE_ATTRIBUTION_VARIANTS:
                text = preset.get("user_prompt") if isinstance(preset, dict) else getattr(preset, "user_prompt", None)
                if isinstance(text, str) and text:
                    validate_prompt_template_braces(text, ("roster", "batch"))
                break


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
