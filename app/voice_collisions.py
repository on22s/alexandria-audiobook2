"""Saved names that differ only by case or accent are one person with one voice (#3413).

Owner's rule, 2026-12-17: one voice under all of a person's spellings is fine, and two
voices are refused by name before any paid or long work. The app never picks one of them.
Every path that starts such work asks the functions below (Rule 15).

Three other comparisons answer other questions and stay apart:
`voice_candidates.is_same_voice` (has this entry already kept exactly this voice?),
`repair_voice_config.voice_signature` (may one entry overwrite another without a review?) and
`routers.voices._voice_asset_summary` (did this entry's voice just change?).
"""
import functools
import os
import unicodedata
from itertools import groupby

from core import LORA_MODELS_DIR, AppError, get_member_spelling_list
from speaker_identity import get_normalized_speaker_label, get_speaker_identity_key
from timeline_anchors import get_style_timeline_index
from tts import get_chunk_render_voice_selection, get_ensemble_member_names, voice_category
from voice_manifest import get_resolved_adapter_ids


@functools.lru_cache(maxsize=4096)
def get_person_key(name):
    """The words of a name without case and accents, and the text between them unchanged.

    `get_speaker_identity_key` alone also drops spaces and punctuation, so it reads
    ANNA BELL and ANN ABELL as one name. An empty key names nobody.
    """
    runs = groupby(get_normalized_speaker_label(name),
                   lambda char: char.isalnum() or unicodedata.category(char)[0] in "MC")
    return tuple(get_speaker_identity_key("".join(run)) if is_word else "".join(run)
                 for is_word, run in runs)


def get_saved_spellings(voices, name):
    """The saved names of the person `name` belongs to, in saved order."""
    person = get_person_key(name)
    return [saved for saved in voices if person and get_person_key(saved) == person]


def _get_change_lines(voices):
    """Line 0 and each line where some entry changes to another saved version."""
    lines = {0}
    for entry in voices.values():
        timeline = entry.get("version_timeline") if isinstance(entry, dict) else None
        for point in timeline if isinstance(timeline, (list, tuple)) else ():
            try:
                lines.add(get_style_timeline_index(point))
            except (AttributeError, ValueError):
                continue  # Generation reports a damaged point to its own speaker.
    return sorted(lines)


def _get_sound(voices, name, line):
    """What `name` renders with at `line`, or None when its entry cannot be used.

    The renderer's own resolver follows aliases, versions and narrator spellings. Each
    voice type renders from one setting. Style and seed are not part of it, because the
    app gives every speaker their own.
    """
    try:
        name, voices, _ = get_chunk_render_voice_selection(voices, name, {}, line)
    except (TypeError, ValueError):
        return None  # Generation reports a damaged entry or an alias cycle itself.
    entry = voices.get(name)
    if not entry or not isinstance(entry, dict):
        return None
    category = voice_category(entry)
    if category == "lora":
        setting = entry.get("adapter_id") or os.path.basename(str(entry.get("adapter_path")))
    elif category == "ensemble":
        setting = sorted(get_ensemble_member_names(entry))
    elif category == "custom":
        setting = entry.get("voice") or "Ryan"
    else:
        setting = entry.get("ref_audio" if category == "clone" else "description")
    return category, str(setting)


def _is_one_adapter(sounds):
    """Whether the sounds are one adapter, saved under its old and its current id."""
    adapters = [setting for category, setting in sounds if category == "lora"]
    if len(adapters) < len(sounds):
        return False
    try:
        return len(get_resolved_adapter_ids(LORA_MODELS_DIR, adapters)) == 1
    except (OSError, ValueError):
        return False  # A rename that cannot be checked is left for the user to settle.


def is_one_voice(voices, names):
    """Whether these saved names sound the same on every line. An unusable entry has no say."""
    if len(names) < 2:
        return True
    for line in _get_change_lines(voices):
        sounds = {_get_sound(voices, name, line) for name in names} - {None}
        if len(sounds) > 1 and not _is_one_adapter(sounds):
            return False
    return True


def is_split_person(voices, name):
    """Whether the person `name` belongs to has saved spellings with different voices."""
    return not is_one_voice(voices, get_saved_spellings(voices, name))


def get_split_people(voices, speakers, selected):
    """-> [(speaker without a voice or None, saved names with different voices)].

    `speakers` are the script's speakers and `selected` the ones the work covers. A saved
    name the script does not use counts only when the script also uses a spelling without
    a voice, because the app would then have to choose one for it.
    """
    speakers = dict.fromkeys(name for name in speakers if isinstance(name, str))
    selected = dict.fromkeys(get_person_key(name) for name in selected if isinstance(name, str))
    saved_by_person, unsaved_by_person = {}, {}
    for spelling in voices:
        saved_by_person.setdefault(get_person_key(spelling), []).append(spelling)
    for spelling in speakers:
        if spelling not in voices:
            unsaved_by_person.setdefault(get_person_key(spelling), []).append(spelling)
    split = []
    for person in filter(None, selected):
        saved = saved_by_person.get(person, [])
        used = [spelling for spelling in saved if spelling in speakers]
        unsaved = unsaved_by_person.get(person, [])
        if not is_one_voice(voices, used):
            split.append((None, used))
        elif unsaved and not is_one_voice(voices, saved):
            split.append((unsaved[0], saved))
    return split


def require_one_voice_per_person(voices, speakers, selected, *, cast=False):
    """Refuse when a selected person has two voices, and name the entries to merge.

    A cast only saves voices, so a spelling that still has none does not stop it.
    """
    split = get_split_people(voices, speakers, selected)
    people = "; ".join(get_member_spelling_list(names) for speaker, names in split if speaker is None)
    if people and cast:
        raise AppError(409, "Names that differ only by capital letters or accents are one person, "
                            f"but this cast would give them different voices: {people}. "
                            "Choose the same cast voice for every spelling. If a spelling has saved voice "
                            "changes, clear them on the Voices tab. Then apply the cast again.",
                       key="error.voice.cast_splits_person", values={"people": people})
    if people:
        raise AppError(409, "Names that differ only by capital letters or accents are one person, "
                            f"but these have different saved voices: {people}. "
                            "On the Voices tab, choose the same voice for every spelling, or keep one "
                            'spelling and set "Alias of" on the others to it. If a spelling has saved '
                            "voice changes, clear them too. Then try again.",
                       key="error.voice.person_voices_differ", values={"people": people})
    if split and not cast:
        speaker, members = (get_member_spelling_list(names) for names in ([split[0][0]], split[0][1]))
        raise AppError(409, f"{speaker} has no saved voice, and its other spellings have different voices: "
                            f"{members}. Choose a voice for this speaker on the Voices tab, then try again.",
                       key="error.voice.spelling_needs_voice", values={"speaker": speaker, "members": members})
