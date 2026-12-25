"""Preview and apply explicitly selected speaker-attribution changes."""

import copy

from script_preflight import is_possible_misattributed_narration
from speaker_identity import get_case_folded, get_normalized_speaker_label


def build_speaker_review(entries):
    if not isinstance(entries, list):
        raise ValueError("Script entries must be a list.")
    candidates = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        raw_speaker = entry.get("speaker")
        raw_text = entry.get("text")
        if not isinstance(raw_speaker, str) or not isinstance(raw_text, str):
            continue
        speaker = raw_speaker.strip()
        text = raw_text.strip()
        if not is_possible_misattributed_narration(text, speaker):
            continue
        starts_in_third_person = get_case_folded(text).startswith(get_case_folded(speaker) + " ")
        candidates.append({
            "entry_number": index + 1,
            "current_speaker": speaker,
            "suggested_speaker": "NARRATOR" if starts_in_third_person else None,
            "reason": ("entry_starts_with_current_speaker_in_third_person"
                       if starts_in_third_person else "possible_narration_in_character_entry"),
            "text": text,
            "previous": _context(entries, index - 1),
            "next": _context(entries, index + 1),
        })
    return candidates


def _entry_label(number):
    return str(number) if number.bit_length() <= 64 else "number"


def apply_speaker_selections(entries, selections):
    if not isinstance(entries, list):
        raise ValueError("Script entries must be a list.")
    if not isinstance(selections, (list, tuple)):
        raise ValueError("Selections must be a list.")
    try:
        repaired = copy.deepcopy(entries)
    except RecursionError as exc:
        raise ValueError("Script entries are too deeply nested.") from exc
    seen = set()
    changes = []
    for selection in selections:
        if not isinstance(selection, dict):
            raise ValueError("Each speaker selection must be an object.")
        number = selection.get("entry_number")
        if type(number) is not int:
            raise ValueError("Entry number must be an integer.")
        label = _entry_label(number)
        if number in seen:
            raise ValueError(f"Entry {label} was selected more than once.")
        seen.add(number)
        if number < 1 or number > len(repaired) or not isinstance(repaired[number - 1], dict):
            raise ValueError(f"Entry {label} does not exist.")
        entry = repaired[number - 1]
        raw_current = entry.get("speaker")
        if raw_current is not None and not isinstance(raw_current, str):
            raise ValueError(f"Entry {number} has an invalid speaker value.")
        raw_expected = selection.get("expected_speaker")
        if not isinstance(raw_expected, str):
            raise ValueError(f"Entry {number} expected_speaker must be a string.")
        raw_new = selection.get("new_speaker")
        if not isinstance(raw_new, str):
            raise ValueError(f"Entry {number} new_speaker must be a string.")
        current = (raw_current or "").strip()
        expected = raw_expected.strip()
        new_speaker = raw_new.strip()
        if current != expected:
            raise ValueError(f"Entry {number} speaker changed from the previewed value.")
        if not get_normalized_speaker_label(new_speaker):
            raise ValueError(f"Entry {number} needs a non-empty new speaker.")
        if new_speaker == current:
            continue
        entry["speaker"] = new_speaker
        changes.append({"entry_number": number, "before": current, "after": new_speaker})
    return {"entries": repaired, "changes": changes}


def _context(entries, index):
    if (not isinstance(entries, list) or type(index) is not int
            or index < 0 or index >= len(entries) or not isinstance(entries[index], dict)):
        return None
    speaker = entries[index].get("speaker")
    text = entries[index].get("text")
    return {
        "entry_number": index + 1,
        "speaker": speaker if isinstance(speaker, str) else None,
        "text": text if isinstance(text, str) else None,
    }
