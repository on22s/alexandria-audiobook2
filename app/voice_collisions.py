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
from timeline_anchors import get_style_timeline_index, resolve_timeline_anchors
from tts import get_chunk_render_voice_selection, get_ensemble_member_names, voice_category
from utils import safe_load_json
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


def get_timed_voices(voices, data_dir):
    """The saved voices with each change at the row it is tied to, as audio reads them."""
    return resolve_timeline_anchors(voices, chunks=safe_load_json(os.path.join(data_dir, "chunks.json"), default=[]))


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
    """-> [(spellings the script uses, saved names)] for each selected person with two voices.

    `speakers` are the script's speakers and `selected` the ones the work covers. A saved
    name the script does not use counts only when the script also uses a spelling without
    a voice, because the app would then have to choose one for it.

    After them come the people who get a second voice when the user opens the Voices tab to
    settle the first ones: the tab saves a voice for every spelling without one.
    """
    spellings_by_person, saved_by_person = {}, {}
    for spelling in dict.fromkeys(name for name in speakers if isinstance(name, str)):
        spellings_by_person.setdefault(get_person_key(spelling), []).append(spelling)
    for name in voices:
        saved_by_person.setdefault(get_person_key(name), []).append(name)
    people = dict.fromkeys(get_person_key(name) for name in selected if isinstance(name, str))
    split, split_next = [], []
    for person in filter(None, people):
        spellings, saved = spellings_by_person.get(person, []), saved_by_person.get(person, [])
        with_voice = [name for name in saved if name in spellings]
        if len(with_voice) == len(spellings):
            saved = with_voice
        if not is_one_voice(voices, saved):
            split.append((spellings, saved))
        elif 0 < len(with_voice) < len(spellings):
            split_next.append((spellings, saved))
    return split + split_next if split else []


def require_one_voice_per_person(voices, speakers, selected):
    """Refuse when a selected person has two voices, and name the spellings to settle.

    The Voices tab shows only the script's speakers and saves a voice for each one. With
    several spellings, a choice for one would leave the others different, so the message names
    them all. A saved name without a card only explains why a single new spelling needs a voice.
    """
    split = get_split_people(voices, speakers, selected)
    if len(split) == 1 and len(split[0][0]) == 1:  # one new spelling: any voice settles it
        speaker, members = map(get_member_spelling_list, split[0])
        raise AppError(409, f"{speaker} has no saved voice, and its other spellings have different voices: "
                            f"{members}. Choose a voice for this speaker on the Voices tab, then try again.",
                       key="error.voice.spelling_needs_voice", values={"speaker": speaker, "members": members})
    if split:
        people = "; ".join(get_member_spelling_list(spellings if len(spellings) > 1 else saved + spellings)
                           for spellings, saved in split)
        raise AppError(409, "Names that differ only by capital letters or accents are one person, "
                            f"but these do not have the same saved voice: {people}. "
                            'On the Voices tab, keep one spelling and set its "Alias of" to None. On the others, '
                            'set "Alias of" to that spelling and clear their saved voice changes. Or choose the '
                            'same voice for every spelling, set "Alias of" to None, and clear all their saved '
                            "voice changes. Then try again.",
                       key="error.voice.person_voices_differ", values={"people": people})


def require_one_cast_voice_per_person(cast_voices, speakers):
    """Refuse a cast that itself gives two voices to one person in the script.

    `cast_voices` holds only what the cast gives. An alias, a voice change or a spelling
    that the cast leaves out belongs to the book, and audio refuses it by name.
    """
    given = [name for name in cast_voices if name in speakers]
    split = get_split_people(cast_voices, given, given)
    if split:
        people = "; ".join(get_member_spelling_list(names) for names, _saved in split)
        raise AppError(409, "Names that differ only by capital letters or accents are one person, "
                            f"but this cast would give them different voices: {people}. "
                            "Choose the same cast voice for every spelling, then apply the cast again.",
                       key="error.voice.cast_splits_person", values={"people": people})
