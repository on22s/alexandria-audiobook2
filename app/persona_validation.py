"""Validation shared by generated and manually recovered persona payloads."""

import re
import unicodedata

from utils import get_unsafe_text_controls


def _get_ref_choice(payload, ref_candidates):
    """Return a validated 1-based candidate index, or None when absent."""
    value = payload.get("ref_choice")
    if "ref_choice" not in payload or value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ValueError("persona ref_choice must be a positive integer")
    if isinstance(value, int):
        choice = value
    elif isinstance(value, str) and value.strip().isdigit():
        choice = int(value.strip())
    else:
        raise ValueError("persona ref_choice must be a positive integer")
    candidates = list(ref_candidates or [])
    if not candidates:
        raise ValueError("persona ref_choice requires supplied reference candidates")
    if not 1 <= choice <= len(candidates):
        raise ValueError(f"persona ref_choice must be between 1 and {len(candidates)}")
    return choice


def validate_persona_payload(payload, ref_candidates=None):
    """Return normalized persona text or raise ``ValueError``.

    A payload may name a 1-based ``ref_choice`` among ``ref_candidates`` instead
    of copying ``ref_text``; Python then copies the exact candidate text.
    """
    if not isinstance(payload, dict):
        raise ValueError("persona output must be a JSON object")
    description = payload.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("persona description is required and must be a string")
    choice = _get_ref_choice(payload, ref_candidates)
    if choice is not None:
        ref_text = list(ref_candidates)[choice - 1]
    else:
        ref_text = payload.get("ref_text")
    if not isinstance(ref_text, str) or not ref_text.strip():
        raise ValueError("persona ref_text is required and must be a string")
    for field, text in (("description", description), ("ref_text", ref_text)):
        controls = get_unsafe_text_controls(text)
        if controls:
            raise ValueError(f"persona {field} contains unsafe controls: {', '.join(controls)}")
    description = description.strip()
    ref_text = ref_text.strip()
    if len(description) > 4000 or len(ref_text) > 2000:
        raise ValueError("persona description or ref_text is too long")
    return {"description": description, "ref_text": ref_text}


def get_reference_samples(character_ref, max_chars=2000):
    """Return exact, bounded dialogue samples; long lines use a source prefix."""
    lines = list(character_ref.get("sample_lines", [])) if isinstance(character_ref.get("sample_lines"), list) else []
    for observation in character_ref.get("observations", []):
        if isinstance(observation, dict) and isinstance(observation.get("sample_lines"), list):
            lines.extend(observation["sample_lines"])
    samples = []
    for line in lines:
        if not isinstance(line, str) or not line.strip():
            continue
        text = get_bounded_sample(line.strip(), max_chars)
        if not get_unsafe_text_controls(text) and text not in samples:
            samples.append(text)
    return samples


def get_bounded_sample(text, max_chars, latest_boundary=False):
    """Return ``text`` cut to at most ``max_chars``, at a sentence end when possible.

    The first sentence end is used unless ``latest_boundary`` asks for the last
    one that fits, which keeps as much of a long line as the limit allows.
    """
    if len(text) <= max_chars:
        return text
    import re
    # A CJK sentence end needs no following space; a Latin one does, so the
    # point in "3.14" or "Mr.Smith" is not taken for one.
    ends = list(re.finditer(r"[.!?](?:[\"’”])?(?=\s|$)|[。！？](?:[」』”])?", text[:max_chars]))
    if ends:
        return text[:(ends[-1] if latest_boundary else ends[0]).end()]
    prefix = text[:max_chars]
    return prefix.rsplit(" ", 1)[0] if " " in prefix else prefix


DESIGN_TEXT_MIN_CHARS = 12
DESIGN_TEXT_MAX_CHARS = 500
# How many voices one Design click may make from a chosen line (#1313).
DESIGN_COUNT_MAX = 100


def get_design_text_range(config):
    """-> (min_chars, max_chars) for Voice Design text from an app config dict (#1232)."""
    tts = (config or {}).get("tts") or {}
    def bounded(key, default):
        try:
            return max(1, min(int(tts.get(key, default)), DESIGN_TEXT_MAX_CHARS))
        except (TypeError, ValueError):
            return default
    max_chars = bounded("design_text_max_chars", DESIGN_TEXT_MAX_CHARS)
    return min(bounded("design_text_min_chars", DESIGN_TEXT_MIN_CHARS), max_chars), max_chars


def get_design_text_candidates(lines, min_chars=DESIGN_TEXT_MIN_CHARS, max_chars=DESIGN_TEXT_MAX_CHARS):
    """Return the lines a voice may be designed from (#1232).

    Lines longer than ``max_chars`` are cut at a sentence end. Lines inside the
    range are returned in source order. When none are, the result is the one
    longest line below ``min_chars``, never a longer one.
    """
    bounded = []
    for line in lines or []:
        if not isinstance(line, str) or not line.strip():
            continue
        text = get_bounded_sample(line.strip(), max_chars, latest_boundary=True)
        if not get_unsafe_text_controls(text) and text not in bounded:
            bounded.append(text)
    in_range = [text for text in bounded if min_chars <= len(text) <= max_chars]
    if in_range:
        return in_range
    shorter = [text for text in bounded if len(text) < min_chars]
    return [max(shorter, key=len)] if shorter else []


def get_selectable_design_texts(lines):
    """Every distinct line, cut to the design cap, in source order: the texts a
    user may pick to design a voice from (#1232)."""
    return get_design_text_candidates(lines, 1, DESIGN_TEXT_MAX_CHARS)


REF_CANDIDATES_MAX = 12
REF_TEXT_MIN_CHARS = 260
REF_TEXT_MAX_CHARS = 340
REF_NARRATION_REACH = 30
_DIGITS = re.compile(r"[0-9]")
_LATIN = re.compile(r"[A-Za-z]")


def _is_cjk_char(char):
    if not char:
        return False
    code = ord(char)
    return (0x3000 <= code <= 0x30FF or 0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF
            or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFFEF
            or 0x20000 <= code <= 0x2FA1F)


def join_reference_lines(first, second):
    """Join two adjacent passages; CJK boundaries need no inserted space."""
    if not first:
        return second
    if not second:
        return first
    separator = "" if _is_cjk_char(first[-1]) or _is_cjk_char(second[0]) else " "
    return first + separator + second


def is_hard_to_hear(passage):
    """True for text with digits or Latin mixed with another alphabet."""
    if not isinstance(passage, str):
        return False
    if _DIGITS.search(passage):
        return True
    if _LATIN.search(passage):
        return any(char.isalpha() and "LATIN" not in unicodedata.name(char, "")
                   for char in passage)
    return False


_hard_to_hear = is_hard_to_hear


def _get_spread_items(items, limit):
    if limit <= 0:
        return []
    if len(items) <= limit:
        return list(items)
    if limit == 1:
        return [items[0]]
    step = len(items) - 1
    indices = [index * step // (limit - 1) for index in range(limit)]
    return [items[index] for index in indices]


def _order_ref_candidates(candidates, max_candidates):
    clean = [text for text in candidates if not is_hard_to_hear(text)]
    hard = [text for text in candidates if is_hard_to_hear(text)]
    selected = _get_spread_items(clean, max_candidates)
    remaining = max_candidates - len(selected)
    if remaining > 0:
        selected.extend(_get_spread_items(hard, remaining))
    return selected


def _build_ref_passages(lines, min_chars, max_chars):
    ordered = []
    for line in lines or []:
        if not isinstance(line, str) or not line.strip():
            continue
        text = get_bounded_sample(line.strip(), max_chars, latest_boundary=True)
        if text and not get_unsafe_text_controls(text):
            ordered.append(text)
    seen = set()
    singles = []
    for text in ordered:
        if min_chars <= len(text) <= max_chars and text not in seen:
            seen.add(text)
            singles.append(text)
    target_max = min(max_chars, max(min_chars, REF_TEXT_MAX_CHARS))
    target_min = min(target_max, max(min_chars, REF_TEXT_MIN_CHARS))
    joined = []
    index = 0
    while index < len(ordered):
        if len(ordered[index]) >= target_min:
            index += 1
            continue
        total = ordered[index]
        end = index + 1
        while end < len(ordered) and len(total) < target_min:
            merged = join_reference_lines(total, ordered[end])
            if len(merged) > target_max:
                break
            total = merged
            end += 1
        if end - index >= 2 and min_chars <= len(total) <= max_chars:
            if total not in seen:
                seen.add(total)
                joined.append(total)
            index = end
        else:
            index += 1
    candidates = singles + joined
    if not candidates:
        shorter = [text for text in ordered if len(text) < min_chars]
        if shorter:
            candidates = [max(shorter, key=len)]
    return candidates


def get_ref_choice_candidates(lines, min_chars=DESIGN_TEXT_MIN_CHARS, max_chars=DESIGN_TEXT_MAX_CHARS,
                              *, narration_lines=None, max_candidates=REF_CANDIDATES_MAX):
    """Return candidate passages for index-based persona reference selection.

    Short adjacent lines are joined toward the target reference length, long
    candidate lists are spread across the supplied book order, and hard-to-hear
    passages (digits, codes, mixed scripts) are placed last. Clean nearby
    narration is used only when the speaker has no clean dialogue candidate in
    the configured design range.
    """
    limit = max(1, int(max_candidates or REF_CANDIDATES_MAX))
    dialogue = _build_ref_passages(lines, min_chars, max_chars)
    clean_dialogue = [text for text in dialogue
                      if min_chars <= len(text) <= max_chars and not is_hard_to_hear(text)]
    if clean_dialogue:
        return _order_ref_candidates(dialogue, limit)
    if narration_lines:
        narration = _build_ref_passages(narration_lines, min_chars, max_chars)
        clean_narration = [text for text in narration
                           if min_chars <= len(text) <= max_chars and not is_hard_to_hear(text)]
        if clean_narration:
            return _get_spread_items(clean_narration, limit)
    return _order_ref_candidates(dialogue, limit)


def format_ref_choice_candidates(candidates):
    """Render candidates as a 1-based numbered list for a persona prompt."""
    return "\n".join(f"{number}. {text}" for number, text in enumerate(candidates or [], 1))


def validate_compiled_persona_payload(payload, samples, ref_candidates=None):
    """Reject fabricated, paraphrased, or stitched reference dialogue."""
    result = validate_persona_payload(payload, ref_candidates=ref_candidates)
    allowed = list(samples)
    if ref_candidates:
        allowed.extend(text for text in ref_candidates if text not in allowed)
    if result["ref_text"] not in allowed:
        raise ValueError("ref_text must exactly copy one supplied reference sample")
    return result
