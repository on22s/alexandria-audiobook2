"""Per-line speaker gender and age (#653): the one definition of the values,
the pass-2 prompt text that asks for them, and the per-character summary the
Voices tab shows.

Why per line: measured on three PDNC novels x2 runs (character_traits.json),
pass 2 returning gender on every line matched a whole-book cast list exactly
(98.8% per character, 99.8% per line, 100% consistent within a character),
cost 2.6% more tokens and left who-speaks accuracy unchanged. Per line is also
the only shape that can follow a character through a time skip or a gender
change, which light novels have and a single per-character value cannot.

AGE IS HOW THE CHARACTER LOOKS AND ACTS, and the voice follows it. Childhood
stages follow the CDC's developmental stages (infant 0-1, toddler 1-3,
preschooler 3-5, middle childhood 6-11, teens 12-17); the adult bands are the
app's existing ones. AGELESS is a separate flag for immortal or un-aging beings
- a centuries-old vampire who looks and acts like a child is CHILD + ageless -
because "ageless" alone says nothing about how someone should sound.
"""
import collections
import hashlib
import json
from bisect import bisect_left
from itertools import product
from typing import Literal, get_args

from speaker_identity import get_normalized_speaker_label

VoiceChannel = Literal["outward", "inner_monologue", "alt_timeline", "telepathy", "dream_void"]


def get_voice_channel(entry) -> VoiceChannel:
    """A channel selects delivery within a speaker. Untagged lines are outward."""
    channel = entry.get("voice_channel", "outward")
    if not isinstance(channel, str) or channel not in get_args(VoiceChannel):
        raise ValueError("Invalid voice channel")
    # A reviewed line moved to narration can retain its old delivery tag.
    if channel != "outward" and is_narrator_label(get_entry_speaker(entry)):
        return "outward"
    return channel


def get_normalized_voice_channel(value) -> VoiceChannel | None:
    if not isinstance(value, str):
        return None
    value = "_".join(value.lower().split()).replace("-", "_")
    return next((channel for channel in get_args(VoiceChannel) if channel == value), None)


def _has_other_channel(entries):
    """An explicit "outward" means the same as no channel, so it adds no voice."""
    return any(get_voice_channel(e) != "outward" for e in entries)


GENDERS = ("male", "female", "genderless", "unknown")
AGE_GROUPS = (("infant", "0-1"), ("toddler", "1-3"), ("young_child", "3-5"), ("child", "6-11"),
              ("teen", "12-17"), ("young_adult", "18-29"), ("adult", "30-39"),
              ("middle_aged", "40-59"), ("elderly", "60+"), ("unknown", ""))
AGE_GROUP_NAMES = tuple(name for name, _ in AGE_GROUPS)
# A change of one band (a teen turning young adult) does not change a voice;
# only a bigger jump or a gender change is a new state (owner, 2026-10-03).
STATE_CHANGE_BANDS = 2
# A new state counts only after this many consecutive lines show it, so one
# stray label never changes a voice while a real time skip still does. Set
# after local_book_b Vol 1 (time_skip_traits.json): per-line age followed
# the time skip in every chapter, but single batches flipped Roxy (an adult who
# looks young) and gave Paul and Rudeus stray infant/teen lines.
PERSIST_LINES = 10
# Children are not given an age anchor on the roster: they grow within a
# volume, and an anchor fought the text - with "toddler" on the roster,
# Rudeus's labels swung toddler <-> child through ages 3-5 (time_skip_traits_v2).
UNANCHORED_AGES = ("infant", "toddler", "young_child", "child")
# Bands whose designed shout clip needs an explicit confirmation (#2688). Teens
# count as adults here (#2688 owner decision 5). Same values as above, other meaning.
CHILD_AGE_GROUPS = ("infant", "toddler", "young_child", "child")

TRAITS_FIELDS = '{"n", "speaker", "gender", "age_group", "ageless"}'
TRAITS_RULE = (
    "\n\nALSO, for every entry give the speaker's \"gender\" (MALE, FEMALE, GENDERLESS or "
    "UNKNOWN), \"age_group\" and \"ageless\". \"age_group\" is the age the speaker SOUNDS "
    "AND LOOKS at that point in the story - the voice a director would cast, not their true "
    "age - one of: "
    + ", ".join(f"{name.upper()} ({years})" for name, years in AGE_GROUPS if years)
    + ", UNKNOWN. A child speaks with a child's voice even with an adult's mind. \"ageless\" "
    "is true when the speaker's real age differs greatly from how they look and sound (an "
    "immortal, a long-lived race, a centuries-old vampire, a reincarnated mind). A ROSTER "
    "name may carry [gender, age group, ageless] established by earlier passages: keep those "
    "for that speaker unless this passage shows a change (a time skip, a transformation). "
    "Use UNKNOWN when the text does not establish it, and UNKNOWN and false for narration "
    "entries. Each object is then " + TRAITS_FIELDS + ". For a distinct voice, optionally "
    'add "voice_channel" (' + ", ".join(get_args(VoiceChannel)) + "). Omit it for ordinary speech. "
    "Keep quoted thoughts with the thinker and imitations with the mimic, never the narrator "
    "or the person imitated. A channel never changes the speaker.")


def get_normalized_gender(value):
    if not isinstance(value, str):
        return "unknown"
    value = value.strip().lower()
    return value if value in GENDERS else "unknown"


def get_normalized_age_group(value):
    if not isinstance(value, str):
        return "unknown"
    value = value.strip().lower().replace(" ", "_").replace("-", "_")
    return value if value in AGE_GROUP_NAMES else "unknown"


def get_normalized_ageless(value):
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return isinstance(value, int) and not isinstance(value, bool) and value == 1


def _get_entry_gender(entry):
    if not isinstance(entry, dict):
        return "unknown"
    value = entry.get("speaker_gender")
    if not isinstance(value, str):
        return "unknown"
    stripped = value.strip()
    if not stripped:
        return "unknown"
    lowered = stripped.lower()
    return lowered if lowered in GENDERS else stripped


def _get_entry_age_group(entry):
    return get_normalized_age_group(entry.get("speaker_age_group")) if isinstance(entry, dict) else "unknown"


def _get_entry_traits(entry):
    return (_get_entry_gender(entry), _get_entry_age_group(entry))


def get_traits_from_answer(item):
    """Keep the speaker's turn even when the model invents a channel."""
    if not isinstance(item, dict):
        return {"speaker_gender": "unknown", "speaker_age_group": "unknown",
                "speaker_ageless": False}
    channel = get_normalized_voice_channel(item.get("voice_channel"))
    return {**({"voice_channel": channel} if channel else {}),
            "speaker_gender": get_normalized_gender(item.get("gender")),
            "speaker_age_group": get_normalized_age_group(item.get("age_group")),
            "speaker_ageless": get_normalized_ageless(item.get("ageless"))}


def get_traits_response_schema(base_schema):
    """Allow optional traits and a delivery channel without requiring any."""
    schema = {**base_schema, "name": base_schema["name"] + "_traits"}
    items = dict(base_schema["schema"]["items"])
    items["properties"] = {**items["properties"],
                           "gender": {"type": "string"}, "age_group": {"type": "string"},
                           "ageless": {"type": "boolean"},
                           "voice_channel": {"type": "string", "enum": list(get_args(VoiceChannel))}}
    schema["schema"] = {**base_schema["schema"], "items": items}
    return schema


def get_age_distance(first, second):
    first = get_normalized_age_group(first)
    second = get_normalized_age_group(second)
    if "unknown" in (first, second):
        return 0
    return abs(AGE_GROUP_NAMES.index(first) - AGE_GROUP_NAMES.index(second))


def _get_modal_state(states):
    genders = collections.Counter(g for g, _ in states if g != "unknown")
    ages = collections.Counter(a for _, a in states if a != "unknown")
    return (genders.most_common(1)[0][0] if genders else "unknown",
            ages.most_common(1)[0][0] if ages else "unknown")


def _get_settled_trait(known, getter, is_diff, *, initial=None):
    """Settle one trait (gender or age) across all known lines (#3902, #3903).

    Starts from the most common known value in the first PERSIST_LINES known
    lines, skips lines where this trait is unknown, and scans all known lines
    so a sustained change beginning inside the initial window still settles at
    its true first line after PERSIST_LINES consecutive confirmations.
    """
    start = 0
    if initial is None:
        first_values = [val for _, entry in known[:PERSIST_LINES] if (val := getter(entry)) != "unknown"]
        initial = collections.Counter(first_values).most_common(1)[0][0] if first_values else "unknown"
        start = known[0][0]
    settled = [(initial, start)]
    candidate: list[tuple[str, int]] = []
    for index, entry in known:
        value = getter(entry)
        if value == "unknown":
            continue
        current = settled[-1][0]
        if current != "unknown" and not is_diff(value, current):
            candidate = []
            continue
        if candidate:
            candidate_mode = collections.Counter(v for v, _ in candidate).most_common(1)[0][0]
            if is_diff(value, candidate_mode):
                candidate = []
        candidate.append((value, index))
        if len(candidate) >= PERSIST_LINES:
            winner = collections.Counter(v for v, _ in candidate).most_common(1)[0][0]
            settled.append((winner, candidate[0][1]))
            candidate = []
    return settled


def _is_state_different(first, second):
    """True when two (gender, age) pairs represent distinct voice states."""
    first_gender, first_age = first
    second_gender, second_age = second
    if first_gender != second_gender:
        return True
    if "unknown" in (first_age, second_age):
        return first_age != second_age
    return get_age_distance(first_age, second_age) >= STATE_CHANGE_BANDS


def _is_refuted_by_own_lines(state, entries):
    """True when most lines of a state name another gender or a far age: the other trait only settled late."""
    gender, age = _get_modal_state([_get_entry_traits(e) for e in entries])
    return gender not in ("unknown", state[0]) or get_age_distance(age, state[1]) >= STATE_CHANGE_BANDS


def _get_settled_states(lines, *, initial=None):
    """-> [((gender, age), start)] for one character's lines in order, `start`
    indexing `lines`: the first state from its first PERSIST_LINES known lines,
    then each change that PERSIST_LINES consecutive lines confirmed, starting
    at the first of those lines. Gender and age settle independently so one
    noisy or missing trait cannot stall the other (#3902). The one
    implementation behind the card, the roster and the voice timeline (Rule 15)."""
    known = [(index, entry) for index, entry in enumerate(lines)
             if isinstance(entry, dict) and "speaker_gender" in entry
             and _get_entry_traits(entry) != ("unknown", "unknown")]
    if not known:
        return [(initial, 0)] if initial else []
    gender_states = _get_settled_trait(
        known, _get_entry_gender, lambda first, second: first != second,
        initial=initial[0] if initial and initial[0] != "unknown" else None)
    age_states = _get_settled_trait(
        known, _get_entry_age_group,
        lambda first, second: get_age_distance(first, second) >= STATE_CHANGE_BANDS,
        initial=initial[1] if initial else None)
    start = 0 if initial else known[0][0]
    current_gender, current_age = gender_states[0][0], age_states[0][0]
    changes: dict[int, dict[str, str]] = {}
    for value, index in gender_states[1:]:
        changes.setdefault(index, {})["gender"] = value
    for value, index in age_states[1:]:
        changes.setdefault(index, {})["age"] = value
    states = [((current_gender, current_age), start)]
    for index in sorted(changes):
        current_gender = changes[index].get("gender", current_gender)
        current_age = changes[index].get("age", current_age)
        if index == states[-1][1]:
            states[-1] = ((current_gender, current_age), index)
        elif (current_gender, current_age) != states[-1][0]:
            states.append(((current_gender, current_age), index))
    # Gender and age can settle a few lines apart. Any intermediate mix that
    # lasts fewer than PERSIST_LINES known lines, or that most of its own lines
    # contradict, belongs to the next state, not a voice of its own; and a
    # collapsed transition whose age is only one band off (with the same
    # gender) never becomes a new voice.
    position = {index: number for number, (index, _) in enumerate(known)}
    merged = states[:1]
    merged_start = None
    for number, (state, index) in enumerate(states[1:], 1):
        following = states[number + 1][1] if number + 1 < len(states) else None
        if following is not None and (
                position[following] - position[index] < PERSIST_LINES
                or _is_refuted_by_own_lines(state, [entry for _, entry in known[position[index]:position[following]]])):
            if merged_start is None:
                merged_start = index
            continue
        effective_start = index if merged_start is None else merged_start
        merged_start = None
        if _is_state_different(merged[-1][0], state):
            merged.append((state, effective_start))
    return merged


CONTINUITY_KEYS = frozenset({"gender", "age_group", "ageless", "voice_anchor_age"})


def _has_continuity(entry):
    return isinstance(entry, dict) and ("speaker_trait_seed" in entry or "speaker_trait_override" in entry)


def _validate_continuity_snapshot(value):
    if not isinstance(value, dict) or not value.keys() <= CONTINUITY_KEYS:
        raise ValueError("Expected a voice trait snapshot")
    out = {}
    for key, raw in value.items():
        if key == "ageless":
            if not isinstance(raw, bool):
                raise ValueError("Expected a voice trait snapshot")
            out[key] = raw
        elif key == "gender" and raw is None:
            out[key] = "unknown"
        elif not isinstance(raw, str) or len(raw) > 64:
            raise ValueError("Expected a voice trait snapshot")
        elif key == "gender":
            normalized = raw.strip().lower() or "unknown"
            if normalized not in GENDERS:
                raise ValueError("Expected a voice trait snapshot")
            out[key] = normalized
        else:
            normalized = raw.strip().lower().replace(" ", "_").replace("-", "_")
            if normalized not in AGE_GROUP_NAMES:
                raise ValueError("Expected a voice trait snapshot")
            out[key] = normalized
    return out


def _validate_entry_metadata(entry):
    if "voice_channel" in entry:
        get_voice_channel(entry)
    if "speaker_trait_seed" in entry:
        _validate_continuity_snapshot(entry["speaker_trait_seed"])
    if "speaker_trait_override" in entry:
        _validate_continuity_snapshot(entry["speaker_trait_override"])


def _get_channel_lines(lines, channel):
    selected = []
    for entry in lines:
        if isinstance(entry, dict):
            _validate_entry_metadata(entry)
            if get_voice_channel(entry) == channel:
                selected.append(entry)
    return selected


def _get_voice_observations(states, observed, anchor, baseline=None):
    """Include sustained returns to the cast age even when the voice starting
    at that anchor never moved. Keep the original settling rules elsewhere."""
    appearance = 0
    age_changed_at = 0 if states and states[0][0][1] != (baseline or anchor) else None
    for pos, ((gender, age), index) in enumerate(states):
        if pos > 0 and states[pos - 1][0][1] != age:
            age_changed_at = index
        while appearance + 1 < len(observed) and observed[appearance + 1][1] <= index:
            appearance += 1
        obs_age, obs_index = observed[appearance]
        emitted = age
        if anchor is not None and obs_age != "unknown":
            # A gender-only transition must keep a sustained return to the
            # cast age. Ignore observations older than the last voice change.
            fresh = appearance > 0 and age_changed_at is not None and obs_index >= age_changed_at
            # Outside the cast range, keep the recast voice while its
            # neighboring ages still fit. Only the exact snapshot age moves.
            near_cast = (get_age_distance(anchor, age) < STATE_CHANGE_BANDS
                         or get_age_distance(anchor, obs_age) < STATE_CHANGE_BANDS)
            if near_cast and (age_changed_at is None or (
                    fresh and get_age_distance(age, obs_age) < STATE_CHANGE_BANDS)):
                emitted = obs_age
        yield gender, emitted, index
        if anchor is None:
            continue
        observed_age = emitted
        end = states[pos + 1][1] if pos + 1 < len(states) else observed[-1][1] + 1
        while appearance + 1 < len(observed) and observed[appearance + 1][1] < end:
            appearance += 1
            new_age, start = observed[appearance]
            was_near = get_age_distance(anchor, observed_age) < STATE_CHANGE_BANDS
            now_near = get_age_distance(anchor, new_age) < STATE_CHANGE_BANDS
            if was_near != now_near:
                yield gender, new_age, start
            observed_age = new_age


def _get_voice_track(lines):
    """Settle one speaker/channel. Overrides start a fresh persistence window.

    The previous volume supplies the first line's speaker_trait_seed. A
    speaker_trait_override on that line or a chapter's first line wins by
    field. Only a deliberate recast changes an existing voice_anchor_age.
    An ageless override holds until the next one in the book. Without one, a
    character is ageless if the seed says so or most labelled lines do.
    """
    boundaries = [0] + [i for i, e in enumerate(lines) if i and _has_continuity(e)]
    timeline = []
    snapshot = {}
    ageless_override = None
    for start, end in zip(boundaries, boundaries[1:] + [len(lines)], strict=True):
        section = lines[start:end]
        first = section[0]
        if start and "speaker_trait_seed" in first:
            raise ValueError("A prior volume seed belongs on the first line of a voice channel")
        seed = (_validate_continuity_snapshot(first["speaker_trait_seed"])
                if "speaker_trait_seed" in first else snapshot)
        override = (_validate_continuity_snapshot(first["speaker_trait_override"])
                    if "speaker_trait_override" in first else {})
        previous = timeline[-1] if timeline else seed
        traits = {**seed, **override}
        age = get_normalized_age_group(traits.get("age_group"))
        anchor = get_normalized_age_group(traits.get("voice_anchor_age", seed.get("age_group", age)))
        ageless_override = override.get("ageless", ageless_override)
        if ageless_override is not None:
            ageless = get_normalized_ageless(ageless_override)
        else:
            flags = [get_normalized_ageless(e.get("speaker_ageless")) for e in section if "speaker_gender" in e]
            ageless = get_normalized_ageless(seed.get("ageless")) or sum(flags) * 2 > len(flags)
        initial = None
        if traits:
            # A nearby observation updates the snapshot but cannot move the
            # voice baseline. Ageless characters retain their apparent age.
            if ageless:
                if age == "unknown":
                    age = anchor if anchor != "unknown" else next(
                        (a for (_, a), _ in _get_settled_states(section) if a != "unknown"), anchor)
                section = [dict(e, speaker_age_group=age) for e in section]
            recast = "age_group" in override and get_age_distance(age, anchor) >= STATE_CHANGE_BANDS
            active_distant = (timeline[-1]["age_group"]
                              if timeline and "age_group" not in override
                              and get_age_distance(anchor, timeline[-1]["age_group"]) >= STATE_CHANGE_BANDS
                              else None)
            baseline = age if ageless or recast or anchor == "unknown" else (active_distant or anchor)
            initial = (get_normalized_gender(traits.get("gender")), baseline)
        states = _get_settled_states(section, initial=initial) or [(("unknown", "unknown"), 0)]
        gender = states[-1][0][0]
        # Track a sustained one-band move for the next volume even while
        # the same cast voice still fits. Do not count noisy isolated labels.
        known = [(i, e) for i, e in enumerate(section) if "speaker_gender" in e]
        observed = _get_settled_trait(known, _get_entry_age_group, lambda a, b: a != b,
                                      initial=age if traits else states[0][0][1])
        if anchor == "unknown":
            anchor = next((a for (_, a), _ in states if a != "unknown"), "unknown")
        current = observed[-1][0]
        # A run of adjacent labels can settle a new voice without settling
        # a single exact age. A later gender change must not reset that age.
        last_age_index = 0 if initial and states[0][0][1] != initial[1] else -1
        for pos in range(len(states) - 1, 0, -1):
            if states[pos][0][1] != states[pos - 1][0][1]:
                last_age_index = states[pos][1]
                break
        state_age = states[-1][0][1]
        if last_age_index >= observed[-1][1] and state_age != "unknown" and (
                get_age_distance(current, state_age) >= STATE_CHANGE_BANDS
                or (get_age_distance(anchor, current) < STATE_CHANGE_BANDS)
                   != (get_age_distance(anchor, state_age) < STATE_CHANGE_BANDS)):
            current = state_age
        snapshot = {"gender": gender, "age_group": current, "ageless": ageless, "voice_anchor_age": anchor}

        for g, a, index in _get_voice_observations(
                states, observed, anchor if traits else None, initial[1] if initial else None):
            state = {"gender": g, "age_group": a}
            prev_gender = get_normalized_gender(previous.get("gender"))
            gender_change = g != "unknown" and prev_gender not in ("unknown", g)
            # Ageless lines all carry the same age above, so no label can move
            # them. An age already far from the cast voice still needs its own.
            distant = get_age_distance(anchor, a) >= STATE_CHANGE_BANDS
            changed = gender_change or distant
            if timeline:
                last = timeline[-1]
                if (g, a) == (last["gender"], last["age_group"]):
                    continue
                last_distant = get_age_distance(anchor, last["age_group"]) >= STATE_CHANGE_BANDS
                # Crossing the cast threshold can take one step. Two distant
                # voices still require STATE_CHANGE_BANDS separation.
                crossed = distant != last_distant
                can_age = not ageless or "age_group" in override
                stepped = (distant and last_distant and can_age
                           and get_age_distance(a, last["age_group"]) >= STATE_CHANGE_BANDS)
                age_change = (crossed and (not distant or can_age)) or stepped
                if traits and not gender_change and not age_change:
                    continue
            timeline.append({**state, "from_entry": start + index, "voice_change": changed,
                             "possible_gender_reveal": is_possible_gender_reveal(previous, state)})
            previous = state
    return timeline, snapshot


def get_voice_snapshot(lines, *, voice_channel: VoiceChannel = "outward"):
    """Return the next book's speaker_trait_seed for one character and channel."""
    channel = get_voice_channel({"voice_channel": voice_channel})
    selected = _get_channel_lines(lines, channel)
    if not selected:
        return {}
    snapshot = _get_voice_track(selected)[1]
    # A hand-edited gender stays in its own book. A seed accepts known values only.
    return {**snapshot, "gender": get_normalized_gender(snapshot["gender"])}


def get_speaker_trait_summary(lines):
    """-> the per-character view, or None without data.

    `lines` are a character's script entries in order. The STATES are the
    character's settled gender/age over the book: it starts from the most
    common values of its first PERSIST_LINES known lines, and moves to a new
    state only after PERSIST_LINES consecutive lines show a change of gender or
    of STATE_CHANGE_BANDS age bands. `current` is the last settled state - what
    a later batch is told (get_established_traits) and what a voice follows.
    """
    lines = _get_channel_lines(lines, "outward")
    traited = [entry for entry in lines if "speaker_gender" in entry]
    if any(_has_continuity(e) for e in lines):
        track, snapshot = _get_voice_track(lines)
        states = [{"gender": row["gender"], "age_group": row["age_group"]} for row in track]
        return {**snapshot, "lines": len(traited),
                "current": {"gender": snapshot["gender"], "age_group": snapshot["age_group"]},
                "states": states if len(states) > 1 or track[0]["voice_change"] else []}
    if not traited:
        return None
    raw = [pair for e in traited if (pair := _get_entry_traits(e)) != ("unknown", "unknown")]
    states = [state for state, _ in _get_settled_states(traited)]
    overall = _get_modal_state(raw)
    current = states[-1] if states else ("unknown", "unknown")
    return {"gender": overall[0], "age_group": overall[1],
            "ageless": any(e.get("speaker_ageless") for e in traited),
            "lines": len(traited),
            "current": {"gender": current[0], "age_group": current[1]},
            "states": [{"gender": g, "age_group": a} for g, a in states] if len(states) > 1 else []}


def is_possible_gender_reveal(previous, current):
    """A known gender change without an established large age jump needs review."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    prev_gender = get_normalized_gender(previous.get("gender"))
    curr_gender = get_normalized_gender(current.get("gender"))
    if (prev_gender not in {"male", "female"}
            or curr_gender not in {"male", "female"}
            or prev_gender == curr_gender):
        return False
    prev_age = get_normalized_age_group(previous.get("age_group"))
    curr_age = get_normalized_age_group(current.get("age_group"))
    if prev_age != "unknown" and curr_age != "unknown":
        return get_age_distance(prev_age, curr_age) < STATE_CHANGE_BANDS
    return True


def _get_channel_timeline(rows):
    tracks = collections.defaultdict(list)
    for index, entry in rows:
        tracks[get_voice_channel(entry)].append((index, entry))
    states = []
    for channel, entries in tracks.items():
        track, _ = _get_voice_track([e for _, e in entries])
        if (len(track) == 1 and not track[0]["voice_change"]
                and not _has_other_channel(e for _, e in rows)):
            continue
        for number, state in enumerate(track):
            # Unlabelled opening lines belong to the first voice of this channel.
            start = entries[state["from_entry"] if number else 0][0]
            states.append({**state, "voice_channel": channel, "from_entry": start, "from_entries": []})
    states.sort(key=lambda row: row["from_entry"])
    by_start = {s["from_entry"]: s for s in states}
    active = {}
    last = None
    for index, entry in rows:
        channel = get_voice_channel(entry)
        if index in by_start:
            active[channel] = by_start[index]
        target = active.get(channel)
        if target is not last and target is not None:
            target["from_entries"].append(index)
        last = target
    return states


def get_state_timeline(script_entries, *, exact_speakers=False):
    """-> {SPEAKER: [{"from_entry", "gender", "age_group"}]} for every speaker
    whose settled state changes; `from_entry` indexes `script_entries`."""
    by_speaker = collections.defaultdict(list)
    for index, entry in enumerate(script_entries):
        if not isinstance(entry, dict):
            continue
        _validate_entry_metadata(entry)
        speaker = str(entry["speaker"]).strip() if entry.get("speaker") else get_entry_speaker(entry)
        if get_normalized_speaker_label(speaker):
            by_speaker[speaker if exact_speakers else speaker.upper()].append((index, entry))
    out = {}
    for speaker, rows in by_speaker.items():
        # Narration has no channel: a line moved to the narrator can still carry one.
        if (any(_has_continuity(e) for _, e in rows)
                or not is_narrator_label(speaker) and _has_other_channel(e for _, e in rows)):
            channel_states = _get_channel_timeline(rows)
            if channel_states:
                out[speaker] = channel_states
            continue
        # Preserve the single-book reader's treatment of legacy type-only rows.
        rows = [(i, e) for i, e in rows if e.get("speaker") and "speaker_gender" in e]
        states = _get_settled_states([entry for _, entry in rows])
        if len(states) > 1:
            out[speaker] = [{"from_entry": rows[start][0], "gender": g, "age_group": a}
                            for (g, a), start in states]
    return out


def get_entry_speaker(entry):
    """The speaker of a script entry (modern `speaker` or legacy `type`), or ''.
    The one reading shared by state targets, voice routes and persona
    generation (Rule 15)."""
    if not isinstance(entry, dict):
        return ""
    value = entry.get("speaker") or entry.get("type") or ""
    return value.strip() if isinstance(value, str) and get_normalized_speaker_label(value) else ""


def _matches_channel(entry, channel):
    return channel is None or get_voice_channel(entry) == channel


def get_segment_sha256(script_entries, speaker, start, end, *, voice_channel=None):
    """Fingerprint of one state segment: the speaker's own lines and the
    narration inside [start, end), with their positions. An edit elsewhere in
    the book leaves it unchanged (owner, 2026-10-09: freshness follows the
    state's own segment, not the whole script)."""
    rows = []
    for index in range(start, end):
        entry = script_entries[index]
        name = get_entry_speaker(entry)
        if isinstance(entry, dict) and ((name == speaker and _matches_channel(entry, voice_channel))
                                        or is_narrator_label(name)):
            rows.append([index, name, entry.get("text"), entry.get("speaker_gender"),
                         entry.get("speaker_age_group")])
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()


def is_narrator_label(speaker):
    """Recognize the narration labels supported by persona evidence."""
    return str(speaker or "").strip().upper() in {"NARRATOR", "NARRATION", "NARRATIVE"}


def get_persona_state_targets(script_entries):
    """Describe settled state segments without changing speaker identities."""
    timeline = get_state_timeline(script_entries, exact_speakers=True)
    speakers = {get_entry_speaker(e) for e in script_entries if isinstance(e, dict)}
    targets = {}
    for speaker in sorted(speakers):
        states = timeline.get(speaker, [])
        if not states:
            continue
        starts = []
        ends = [len(script_entries)] * len(states)
        previous_by_channel = {}
        for number, state in enumerate(states):
            channel = state.get("voice_channel")
            start = state["from_entry"] if channel in previous_by_channel else 0
            while start > 0:
                previous = script_entries[start - 1]
                if not isinstance(previous, dict) or not is_narrator_label(get_entry_speaker(previous)):
                    break
                start -= 1
            starts.append(start)
            if channel in previous_by_channel:
                ends[previous_by_channel[channel]] = start
            previous_by_channel[channel] = number
        rows = []
        for number, state in enumerate(states):
            identity = [speaker, state["from_entry"], state["gender"], state["age_group"]]
            channel = state.get("voice_channel")
            if channel is not None:
                identity.append(channel)
            key = "state_" + hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()[:24]
            end = ends[number]
            rows.append({**state, "version_id": key, "speaker": speaker,
                         "segment_start": starts[number], "segment_end": end,
                         "state_number": number + 1,
                         "segment_sha256": get_segment_sha256(script_entries, speaker, starts[number], end,
                                                              voice_channel=channel)})
        targets[speaker] = rows
    return targets


def get_state_version_identity(target):
    """The fields every saved state version carries, whoever writes it (the
    generator or persona recovery): its state, age, gender and its own seed.
    One writer so a recovered state renders like a generated one (Rule 15)."""
    from utils import character_voice_seed
    return {"persona_state": dict(target), "age_group": target["age_group"],
            "gender": target["gender"],
            "seed": str(character_voice_seed(f"{target['speaker']}:{target['version_id']}"))}


def is_state_version_current(version, target):
    """Is a saved state version the persona of this state as the script now
    reads? The one rule behind every route, the CLI and the cards (C37)."""
    return isinstance(version, dict) and version.get("persona_state") == target


def find_state_target(targets_by_speaker, speaker, version_id):
    """-> the current state target `version_id` of `speaker`, or None. The one
    lookup behind every route and the CLI (#1040 review C28)."""
    return next((row for row in (targets_by_speaker or {}).get(speaker, [])
                 if row["version_id"] == version_id), None)


def get_state_spoken_lines(script_entries, target):
    """-> the text of every line the state's character speaks inside its segment."""
    return [(entry.get("text") or "").strip()
            for entry in script_entries[target["segment_start"]:target["segment_end"]]
            if isinstance(entry, dict) and get_entry_speaker(entry) == target["speaker"]
            and _matches_channel(entry, target.get("voice_channel"))]


def get_persona_state_entries(script_entries, target, narration_window=None):
    """Copy target dialogue and narration with their original source indices.

    With `narration_window`, narration is kept only within that many entries
    of the character's own lines, so a state's evidence is not every narration
    line of its segment (#1040 review C25)."""
    picked = []
    for index in range(target["segment_start"], target["segment_end"]):
        entry = script_entries[index]
        if not isinstance(entry, dict):
            continue
        speaker = get_entry_speaker(entry)
        if speaker == target["speaker"] and _matches_channel(entry, target.get("voice_channel")):
            picked.append((index, entry, True))
        elif is_narrator_label(speaker):
            picked.append((index, entry, False))
    if narration_window is not None:
        own = [index for index, _, is_own in picked if is_own]
        picked = [(index, entry, is_own) for index, entry, is_own in picked
                  if is_own or any(abs(index - spoken) <= narration_window for spoken in own)]
    return [{**entry, "_source_entry_index": index} for index, entry, _ in picked]


def get_persona_state_chunk_indices(script_entries, chunks, speaker, *, state_targets=None):
    """Map exact dialogue streams; a change inside a merged chunk is unsafe."""
    def normalize(value):
        return " ".join(str(value or "").split())

    # Use the same speech preparation as chunk construction, retaining source
    # indices across omitted punctuation and split/verbalized symbols.
    from project import SIGNS_OF_3768, _get_strikethrough_readings, get_speakable_entries
    chunk_rows = [(index, normalize(chunk.get("text"))) for index, chunk in enumerate(chunks)
                  if isinstance(chunk, dict) and str(chunk.get("speaker") or "").strip() == speaker]
    # A book saved before #3831 or #3768 has the breaks of a former rule, and one from before #4343 its struck words.
    texts = [str(entry.get("text") or "") for entry in script_entries if isinstance(entry, dict)]
    for markup, contextual_breaks in product(_get_strikethrough_readings(texts), (True, SIGNS_OF_3768, False)):
        prepared = get_speakable_entries([{**entry, "_source_entry_index": index}
                                          for index, entry in enumerate(script_entries) if isinstance(entry, dict)],
                                         contextual_breaks=contextual_breaks, **markup)
        source_rows = [(entry["_source_entry_index"], normalize(entry.get("text"))) for entry in prepared
                       if get_entry_speaker(entry) == speaker]
        if (source_rows and chunk_rows and all(text for _, text in source_rows + chunk_rows)
                and " ".join(text for _, text in source_rows) == " ".join(text for _, text in chunk_rows)):
            break
    else:
        return {}
    offsets = {}
    position = 0
    for index, text in chunk_rows:
        offsets[position] = index
        position += len(text) + 1
    mapping = {}
    position = 0
    seen_indices = set()
    for index, text in source_rows:
        if index not in seen_indices and position in offsets:
            mapping[index] = offsets[position]
        seen_indices.add(index)
        position += len(text) + 1
    targets = (get_persona_state_targets(script_entries) if state_targets is None else state_targets).get(speaker, [])
    if targets:
        if "voice_channel" in targets[0]:
            # An omitted line belongs only to its contiguous channel run.
            starts = sorted(i for target in targets for i in target["from_entries"])
            boundaries = zip(starts, starts[1:] + [len(script_entries)], strict=True)
        else:
            # Unlabelled lead-in dialogue belongs to the first settled state, even
            # when its first known trait occurs inside a merged opening chunk.
            mapping[targets[0]["from_entry"]] = chunk_rows[0][0]
            boundaries = ((t["from_entry"], t["segment_end"]) for t in targets[1:])
        spoken = [index for index, _ in source_rows]
        for start, end in boundaries:
            pos = bisect_left(spoken, start)
            if pos < len(spoken) and start < spoken[pos] < end and spoken[pos] in mapping:
                mapping[start] = mapping[spoken[pos]]
    return mapping


# The voice library tags adapters with the older, coarser age groups; the
# early-childhood stages all match its "child".
LIBRARY_AGE_GROUPS = {"infant": "child", "toddler": "child", "young_child": "child"}


def get_library_age_group(age_group):
    age_group = get_normalized_age_group(age_group)
    return LIBRARY_AGE_GROUPS.get(age_group, age_group)


def get_chunk_index_for_entry(chunks, speaker, text, start=0):
    """-> the index of the first chunk at or after `start` spoken by `speaker`
    whose text contains `text`, or None. By content, so chunks merged or
    edited after they were built still map."""
    wanted = " ".join(str(text or "").split())
    if not wanted:
        return None
    for index in range(max(0, start), len(chunks)):
        chunk = chunks[index] if isinstance(chunks[index], dict) else {}
        if (str(chunk.get("speaker") or "").strip().upper() == str(speaker).strip().upper()
                and wanted in " ".join(str(chunk.get("text") or "").split())):
            return index
    return None


def get_established_traits(named_entries):
    """-> {SPEAKER: "female, young adult, ageless"} for the roster a later
    pass-2 batch sees: each speaker's settled current state, from the lines
    attributed so far. Speakers with nothing settled are left out."""
    by_speaker = collections.defaultdict(list)
    for entry in named_entries:
        if not isinstance(entry, dict):
            continue
        _validate_entry_metadata(entry)
        if (("speaker_gender" in entry or _has_continuity(entry)) and entry.get("speaker")
                and get_normalized_speaker_label(entry["speaker"])):
            by_speaker[str(entry["speaker"]).strip().upper()].append(entry)
    out = {}
    for speaker, lines in by_speaker.items():
        summary = get_speaker_trait_summary(lines)
        if not summary:
            continue
        current = summary["current"]
        parts = [current["gender"]] if current["gender"] != "unknown" else []
        if current["age_group"] not in ("unknown", *UNANCHORED_AGES):
            parts.append(current["age_group"].replace("_", " "))
        if summary["ageless"]:
            parts.append("ageless")
        if parts:
            out[speaker] = ", ".join(parts)
    return out
