"""Designed delivery clips for Designer clone voices (#2688 phase 2a).

A clone voice whose reference is a saved Designer voice can have whisper and
shout clips rendered from the same design: the row's description with a
delivery phrase appended, its sample text, its seed and its language. The
routes in ``routers/voices.py`` run the render through the Designer's own
preview worker and publish the result. This module holds the decisions they
share; it reads no file and imports no router.
"""
import re

from delivery_clips import DELIVERY_CLIP_NAMES
from speaker_traits import CHILD_AGE_GROUPS, get_normalized_age_group
from utils import secure_filename

# The #2648 w1 recipe: the row description, then ", <phrase>."
DEFAULT_DELIVERY_PHRASES = {"whisper": "whispering softly", "shout": "shouting angrily"}
MAX_DELIVERY_PHRASE = 200
# A catalogue clip is valid only for the design these row fields describe.
DESIGN_IDENTITY_KEYS = ("filename", "seed", "description", "sample_text", "language")


def get_delivery_clip_filename(row_id, clip, sha256):
    """-> the file name a freeze of this Designer row writes for one clip's bytes."""
    return f"{row_id}__{clip}__{sha256[:12]}.wav"


def is_delivery_clip_filename(row_id, name):
    """True when ``name`` has the form ``get_delivery_clip_filename`` gives this row."""
    clips = "|".join(re.escape(clip) for clip in DELIVERY_CLIP_NAMES)
    return re.fullmatch(f"{re.escape(row_id)}__(?:{clips})__[0-9a-f]{{12}}\\.wav", name) is not None


def get_references_in_use(document, released_reference, resolve_reference):
    """-> the resolved paths one saved document's voices read.

    Every dict with a ``ref_audio`` counts: a voice, a state version, a clip
    record or a cast member. A clip record whose ``for_ref_audio`` is
    ``released_reference`` does not: it refuses once that neutral is gone or
    rewritten, so it keeps no file in use.
    """
    released = resolve_reference(released_reference)
    used, pending = set(), [document]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        pending.extend(node.values())
        reference, bound_to = node.get("ref_audio"), node.get("for_ref_audio")
        if not isinstance(reference, str) or not reference:
            continue
        if isinstance(bound_to, str) and bound_to and resolve_reference(bound_to) == released:
            continue
        used.add(resolve_reference(reference))
    return used


def get_validated_delivery_phrase(phrase):
    """-> the phrase, or ValueError when it is empty, too long or not one line."""
    if not isinstance(phrase, str) or not phrase.strip():
        raise ValueError("The delivery phrase must not be empty.")
    if len(phrase) > MAX_DELIVERY_PHRASE:
        raise ValueError(f"The delivery phrase must be at most {MAX_DELIVERY_PHRASE} characters.")
    if phrase.splitlines() != [phrase]:
        raise ValueError("The delivery phrase must be a single line.")
    return phrase


def get_delivery_phrase(clip, phrase=None):
    """-> the phrase used for one clip: the caller's, or the w1 default."""
    return DEFAULT_DELIVERY_PHRASES[clip] if phrase is None else get_validated_delivery_phrase(phrase)


def get_delivery_design_description(description, clip, phrase=None):
    """-> the design description for one delivery clip.

    One final ``.``, ``!`` or ``?`` and the trailing whitespace are removed,
    then ``", " + phrase + "."`` is appended.
    """
    base = description.rstrip()
    if base[-1:] in (".", "!", "?"):
        base = base[:-1].rstrip()
    return f"{base}, {get_delivery_phrase(clip, phrase)}."


def get_designed_row(voice, manifest, resolve_reference):
    """-> the Designer manifest row whose file is the voice's reference, or None.

    ``resolve_reference`` is the route's saved-reference resolver
    (``get_clone_reference_path``), passed in so this module imports no router.
    """
    reference = voice.get("ref_audio") if isinstance(voice, dict) else None
    if not isinstance(reference, str) or not reference:
        return None
    target = resolve_reference(reference)
    for row in manifest:
        name = row.get("filename") if isinstance(row, dict) else None
        if isinstance(name, str) and name and resolve_reference("designed_voices/" + name) == target:
            return row
    return None


def get_design_availability(voice, row, *, max_seed):
    """-> (True, None), or (False, reason) why no clip can be designed.

    Reasons: not_clone, not_designed, seed_unknown, design_incomplete. A seed
    must be a pinned one: a random preview stores -1, and an unproven row has
    none. No render is run to reproduce the neutral.
    """
    from tts import voice_category
    if (voice_category(voice) != "clone" or not isinstance(voice.get("ref_audio"), str)
            or not voice["ref_audio"]):
        return False, "not_clone"
    if row is None:
        return False, "not_designed"
    seed = row.get("seed")
    if type(seed) is not int or not 0 <= seed <= max_seed:
        return False, "seed_unknown"
    row_id = row.get("id")
    if (any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("description", "sample_text"))
            or not isinstance(row_id, str) or not row_id or secure_filename(row_id) != row_id
            or (row.get("language") is not None and not isinstance(row["language"], str))):
        return False, "design_incomplete"
    return True, None


def is_child_voice(target, voice, row):
    """True when the target, the materialized voice or the designed row is a child band.

    A state version without an ``age_group`` of its own has its base voice's,
    which the materialized ``voice`` carries (``age_group`` is not overlaid).
    An ``unknown`` age is no age of its own either.
    """
    own = (target or {}).get("age_group")
    if get_normalized_age_group(own) == "unknown":
        own = None
    ages = (own or (voice or {}).get("age_group"),
            (voice or {}).get("reference_age_group"), (row or {}).get("age_group"))
    return any(get_normalized_age_group(age) in CHILD_AGE_GROUPS for age in ages)


def get_catalogue_clip(row, ref_audio):
    """-> the row's catalogue entry whose file is ``ref_audio``, or None."""
    clips = row.get("delivery_clips") if isinstance(row, dict) else None
    if not isinstance(clips, dict) or not isinstance(ref_audio, str):
        return None
    for entry in clips.values():
        if isinstance(entry, dict) and ref_audio == "designed_voices/" + str(entry.get("filename")):
            return entry
    return None


def get_clip_record_users(timed_entry, assignments, clip, version_id):
    """-> sorted line indices whose assignment reads this one clip record.

    ``timed_entry`` is the speaker's entry with timeline anchors resolved and
    ``assignments`` its ``{index: clip}``. A line uses the
    version's record when its active version has its own ``delivery_clips``
    (the overlay replaces the base dict), and the base record otherwise, so a
    state's clip never counts base lines.
    """
    from tts import active_version_id, get_version_fields
    users = []
    for index, name in sorted(assignments.items()):
        if name != clip:
            continue
        active = active_version_id(timed_entry, index) or None
        fields = get_version_fields(timed_entry, active) if active is not None else None
        source = active if fields is not None and "delivery_clips" in fields else None
        if source == version_id:
            users.append(index)
    return users
