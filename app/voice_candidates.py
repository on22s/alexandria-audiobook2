"""A card's saved voice candidates: the one place a voice becomes a candidate.

Invariant (#1297): every voice a card holds is also one of its saved
candidates, and `active_candidate` names it. Designing, generating a persona
and pressing "Use" all go through get_entry_with_current_candidate, so the voice
being replaced is always recoverable from the list. A suggestion (#3745) and a
cast (#3673) save the voice they replace the same way.

A saved voice or version without a seed plays with the one on the card. Whoever
puts another seed there calls get_card_with_seeds first (#3746).
"""
from contextlib import suppress
import copy
from datetime import datetime, timezone
import hashlib
import json
from json_depth import loads_bounded
import os
import re
import stat
import tempfile
import threading

from adapter_publication import sync_adapter_directory
from persona_validation import DESIGN_COUNT_MAX
from timeline_anchors import get_style_timeline_index
from tts import (NARRATOR_SPELLINGS, get_ensemble_member_names, get_voice_alias, get_voice_config_for_version,
                 resolve_narrator_voice_config, validate_ensemble_members, voice_category, voice_is_set)
from utils import file_lock

# Fields that belong to the character, not to one voice: a saved candidate
# never carries them, so using it later cannot rewind them.
CANDIDATE_EXCLUDED = {"versions", "candidates", "active_version", "active_candidate",
                      "style_timeline", "narrator_strategy", "alias_of", "ready",
                      "persona_status", "voice_status", "age_group", "persona_state",
                      "version_timeline"}
# Character control fields that would redirect or restructure the active
# voice if a candidate carried them (#1799): an add is refused and "Use"
# never copies them. Unlike CANDIDATE_EXCLUDED this does not cover plain
# character metadata (age_group, gender) that auto-suggest saves on purpose,
# and it adds the legacy "alias" redirect the runtime still honors.
CANDIDATE_CONTROL = {"alias_of", "alias", "versions", "active_version", "version_timeline",
                     "style_timeline", "narrator_strategy", "candidates", "active_candidate"}
# Bookkeeping that belongs to the saved candidate, never to the voice: "Use"
# does not copy it onto the card, and it is not part of a voice's identity.
CANDIDATE_METADATA = {"candidate_id", "saved_at", "favorite", "rank"}
# A character's seed is assigned per speaker on purpose; a candidate saved
# without one does not clear it.
KEPT_WHEN_ABSENT = {"seed"}
# Text boxes of a voice card. Saving the page writes "" for one the card never
# had, and the renderer reads empty, null and missing alike. `voice` is not
# here: only a missing preset name becomes Ryan.
BLANK_WHEN_ABSENT = {"voice_presentation", "character_style", "default_style", "description",
                     "ref_text", "ref_audio", "adapter_id", "adapter_path"}
# Fields only one category of voice uses (tts.voice_category). A new voice leaves
# those of the voice it replaces on the card, and saving the page drops them from
# a character state.
USED_BY_CATEGORY = {"voice": "custom", "ref_audio": "clone", "ref_text": "clone",
                    "adapter_id": "lora", "adapter_path": "lora", "members": "ensemble"}
# What a voice suggestion wrote down about its choice. It is saved with the voice, but it is no part
# of the sound, so the same voice with another reason is no second voice.
SUGGESTION_NOTES = {"persona_voice_audit", "character_gender", "character_age_group", "voice_gender", "voice_age_group",
                    "trait_evidence", "local_trait_evidence", "llm_trait_evidence", "gender_confidence", "age_confidence",
                    "gender_fallback", "existing_trait_mismatch"}
# Voice fields a character state keeps whatever voice it uses.
KEPT_BY_STATE = {"description", "gender"}


def get_voice_fields(entry):
    """The fields that make up the voice itself, as they are stored."""
    return {key: value for key, value in entry.items()
            if key not in CANDIDATE_EXCLUDED and key not in CANDIDATE_METADATA}


def get_voice_identity(entry):
    """The one form a voice is compared and hashed in (#3658).

    Saving the Voices page rewrites every card: a number seed becomes text, an
    empty box "", and ensemble members take the script's order. Forms the
    renderer reads alike are one here. A seed int() refuses stays as written."""
    fields = get_voice_fields(entry)
    identity = {key: value for key, value in fields.items()
                if key not in SUGGESTION_NOTES and (key not in BLANK_WHEN_ABSENT or value not in (None, ""))}
    identity["type"] = fields.get("type") or "custom"
    identity["seed"] = fields.get("seed", -1)
    with suppress(TypeError, ValueError, OverflowError):
        identity["seed"] = int(identity["seed"])
    if "members" in fields:
        identity["members"] = sorted(get_ensemble_member_names(fields))
    return identity


_VOICE_SEED_RE = re.compile(r"(?:-0*[01]|\d+)", re.ASCII)


def is_valid_voice_seed(value) -> bool:
    """Whether `value` is a voice seed that save and Use accept: an int >= -1 or its ASCII digits."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= -1
    if isinstance(value, str):
        return bool(_VOICE_SEED_RE.fullmatch(value))
    return False


def get_refused_fields(voice):
    """The fields in a form that voice validation refuses: a seed that is not
    an integer >= -1 (or its ASCII digits), and a member name that is not text.

    get_validated_voice_changes in routers/voices.py shares is_valid_voice_seed
    and validate_ensemble_members. Its other rules are about values compared as written."""
    refused = set()
    if not is_valid_voice_seed(voice.get("seed", -1)):
        refused.add("seed")
    try:
        validate_ensemble_members(voice.get("members"))
    except ValueError:
        refused.add("members")
    return refused


def get_changed_voice_fields(saved, card):
    """The fields that make the voice on `card` another one than the candidate `saved`.

    An empty set means the same voice. A field is left out when the candidate was
    saved without it (KEPT_WHEN_ABSENT), when the state on `card` keeps its own, or
    when only `saved` has it and this category of voice does not use it. The other
    way round it counts: the card may hold the only copy of that reference."""
    old, new = get_voice_identity(saved), get_voice_identity(card)
    category = voice_category(card)
    ignored = KEPT_WHEN_ABSENT - saved.keys()
    ignored |= {key for key, user in USED_BY_CATEGORY.items() if key not in new and category != user}
    if card.get("persona_state"):
        # A voice of category "design" is rendered from its description.
        ignored |= KEPT_BY_STATE - ({"description"} if category == "design" else set())
    changed = {key for key in (old.keys() | new.keys()) - ignored
               if (key in old, old.get(key)) != (key in new, new.get(key))}
    if not get_refused_fields(card):
        # "Use" refuses such a copy, so it would leave no way back to this voice.
        changed |= get_refused_fields(saved)
    return changed


def is_same_voice(saved, card):
    """Whether the candidate `saved` holds the voice on `card`."""
    return not get_changed_voice_fields(saved, card)


def get_voice_candidate(entry, *, any_preset=False):
    """-> the voice `entry` holds now as a saved candidate, or None when no voice is set.

    A bare preset counts as no voice (`voice_is_set`), unless `any_preset` is true.
    The id is a hash of the voice itself, so saving the same voice twice gives
    the same id and never duplicates it. The fields are stored as the card has them."""
    if not isinstance(entry, dict) or not (any_preset or voice_is_set(entry)):
        return None
    snapshot = copy.deepcopy(get_voice_fields(entry))
    identity = json.dumps([get_voice_identity(entry), bool(get_refused_fields(entry))],
                          sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {**snapshot, "candidate_id": "design-" + hashlib.sha256(identity).hexdigest()[:12]}


def get_saved_at(now=None):
    """The UTC time a candidate is saved, as the list shows it (#1298)."""
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_entry_with_current_candidate(entry, now=None, *, any_preset=False):
    """-> a copy of `entry` whose current voice is among its candidates and active.

    A voice already saved keeps its place and its saved_at time (the list is in
    saving order); a newly saved one records when (#1298). An entry with no
    voice comes back unchanged."""
    candidate = get_voice_candidate(entry, any_preset=any_preset)
    if candidate is None:
        return copy.deepcopy(entry)
    updated = copy.deepcopy(entry)
    candidates = [item for item in updated.get("candidates") or [] if isinstance(item, dict)]
    # Already saved means the same voice, under whatever id: an auto-suggested
    # LoRA candidate is keyed by its adapter id, not by this hash. A book from
    # before #3658 can hold it twice; the copy the card names stays active.
    saved = min((item for item in candidates if is_same_voice(item, entry)),
                key=lambda item: item.get("candidate_id") != entry.get("active_candidate"), default=None)
    if saved is None:
        # A cast writes the seed of the card into a saved voice (#3673), so another voice can have this id.
        taken, name = [item.get("candidate_id") for item in candidates], candidate["candidate_id"]
        free = next(new for new in (name, *(f"{name}-{n}" for n in range(2, len(taken) + 3))) if new not in taken)
        saved = {**candidate, "candidate_id": free, "saved_at": get_saved_at(now)}
        candidates.append(saved)
    updated["candidates"] = candidates
    updated["active_candidate"] = saved["candidate_id"]
    return updated


def get_entry_using_candidate(entry, candidate, kept=()):
    """-> a copy of `entry` whose voice is exactly `candidate`'s, active.

    Voice fields the candidate does not have are cleared, so the card holds
    that voice and nothing left over from the previous one; `kept` names
    fields the caller protects (a state version keeps its own description)."""
    kept = set(kept)
    updated = {key: copy.deepcopy(value) for key, value in entry.items()
               if key in kept or key in KEPT_WHEN_ABSENT or key not in get_voice_fields(entry)
               or key in candidate}
    # A candidate carries a voice only: character control fields a stored
    # candidate may still hold (#1799) never reach the card.
    updated.update({key: copy.deepcopy(value) for key, value in candidate.items()
                    if key not in CANDIDATE_METADATA and key not in CANDIDATE_CONTROL
                    and key not in kept})
    updated["active_candidate"] = candidate["candidate_id"]
    return updated


# The options of "Narrator selection" on the Voices tab, with the words that the page shows.
NARRATOR_SELECTIONS = {
    "global": "Global", "focus": "Scene focus", "chapter": "Chapter", "character": "Character focus",
    "gender": "Gender", "age": "Age", "gender_age": "Gender + age", "character_gender": "Character + gender",
    "character_age": "Character + age", "character_gender_age": "Character + gender + age"}
# The ones that choose among the narrator's own saved versions (tts.resolve_narrator_voice_config).
VERSION_SELECTIONS = {"gender", "age", "gender_age", "chapter"}


def get_narrator_selection(char, card):
    """-> the narrator selection that narration reads from this card; "global" is none."""
    selection = (card or {}).get("narrator_strategy")
    return selection if char in NARRATOR_SPELLINGS and isinstance(
        selection, str) and selection in NARRATOR_SELECTIONS else "global"


def is_chosen_by_narration(char, card, version_id):
    """Whether the narrator selection of a card chooses this version for some line. It then plays without the card."""
    version = card["versions"][version_id]
    line = {"narrator_version": version_id, "narrator_gender": version.get("gender"), "narrator_age_group": version.get("age_group")}
    return not get_voice_alias(card) and resolve_narrator_voice_config(char, {char: card}, line)[char] == version


def _get_part(card, field, kind):
    """-> a list or an object on a card, or an empty one when it is missing or damaged."""
    return card[field] if isinstance(card.get(field), kind) else kind()


def get_versions_in_changes(card):
    """-> the saved versions, also character states, that the voice changes of a card play over the card."""
    alias, versions, used = get_voice_alias(card), _get_part(card, "versions", dict), {}
    for point in _get_part(card, "version_timeline", list):
        with suppress(AttributeError, ValueError):  # an empty or a damaged point
            # Of two changes at one line, the later one counts.
            used[get_style_timeline_index(point), str(point.get("from_uid"))] = point.get("version_id")
    # A name with an alias speaks as the other name, unless its version says otherwise.
    return {key for key in used.values() if isinstance(key, str) and isinstance(versions.get(key), dict)
            and not (alias and get_voice_alias(get_voice_config_for_version(card, key)) == alias)}


def has_voice_to_save(voice):
    """Whether a voice is more than a preset that the user can pick again."""
    return any(str(voice.get(field) or "").strip() for field in (
        "description", "character_style", "default_style", "voice_presentation")) or voice_is_set(voice)


def get_played_seed(voice):
    """-> the seed that a voice renders with, in a form that "Use" accepts. -1 is a random one."""
    if "seed" in voice and is_valid_voice_seed(voice["seed"]):
        return voice["seed"]
    try:
        seed = int(voice.get("seed", -1))
    except (TypeError, ValueError, OverflowError):
        return -1
    return seed if seed >= 0 else -1


def _get_versions_played_alone(char, card, selection):
    """-> the saved versions that play without the card, so its seed is not theirs.

    The narrator selection plays the versions that it chooses this way. A voice change plays its
    version over the card, and that counts more. But a selection by gender or age leaves hardly
    a line to the voice changes, so with `selection` as the new one of those, it does not."""
    only_narration = selection in VERSION_SELECTIONS and get_narrator_selection(char, card) != "chapter"
    in_changes = set() if only_narration else get_versions_in_changes(card)
    return {key for key, value in _get_part(card, "versions", dict).items()
            if isinstance(value, dict) and key not in in_changes and is_chosen_by_narration(char, card, key)}


def get_version_seed(char, card, version_id):
    """-> the seed that a saved version of a card plays with: its own, or the one on the card."""
    version = card["versions"][version_id]
    alone = "seed" in version or version_id in _get_versions_played_alone(char, card, get_narrator_selection(char, card))
    return get_played_seed(version if alone else card)


def get_card_with_seeds(char, card, new_seed, new_selection, seed=None):
    """-> a card whose saved voices and versions keep their sound when the card gets a new seed (#3746).

    One without a seed uses the seed on the card, so it gets the old one as its own. A version
    that plays without the card stays as it is. For a character state in the place of the card,
    `seed` is the one that the state plays with."""
    seed = get_played_seed(card) if seed is None else seed
    if str(seed) == str(new_seed):
        return card
    alone = _get_versions_played_alone(char, card, new_selection)
    def get_with_seed(voice):
        return {**voice, "seed": seed} if isinstance(voice, dict) and "seed" not in voice else voice
    updated = dict(card)
    if isinstance(card.get("candidates"), list):
        updated["candidates"] = [get_with_seed(item) for item in card["candidates"]]
    if isinstance(card.get("versions"), dict):
        updated["versions"] = {key: value if key in alone else get_with_seed(value) for key, value in card["versions"].items()}
    return updated


# Only these labels may cross the process boundary. Hash even plausible IDs:
# the candidate API accepts user-supplied strings, including speaker names.
_EVENT_FILE = "voice_candidate_events.jsonl"
_SEQ_FILE = "voice_candidate_seq"
_SEQ_HWM_FILE = "voice_candidate_seq.hwm"
_RESERVED_WATERMARKS = {}
_RESERVED_WATERMARKS_LOCK = threading.Lock()
_EVENT_LIMIT = 50
_EVENT_BYTES = 128 * 1024
_SEQ_BYTES = 32
_SEQ_LIMIT = 10**12
_SEQ_LOCK_TIMEOUT = 0.05
_EVENT_LOCK_TIMEOUT = 0.2
_VOICE_TYPES = {"clone", "design", "custom", "lora", "external", "none", "unknown"}
_STAGES = {"design_archive_previous", "design_save_new", "select_archive_previous",
           "select_apply", "add", "delete", "save_merge_skip"}
_ACTIONS = {"noop", "reused", "appended", "selected", "deleted", "skipped"}
_PATH_KEYS = {"ref_audio", "adapter_path"}
_DIFF_KEYS = _PATH_KEYS | {"type", "seed", "adapter_id", "adapter_generation_sha256",
                           "ref_text", "description", "character_style", "gender",
                           "language", "speaker", "other_key"}
_DIFF_TAGS = {f"{key}:{change}" for key in _DIFF_KEYS for change in ("added", "removed", "changed")}
_DIFF_TAGS.update(f"{key}:sep_only" for key in _PATH_KEYS)


def _get_id_token(value):
    if isinstance(value, str) and value:
        return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return None


def _get_diff_keys(saved, current):
    old, new = get_voice_fields(saved), get_voice_fields(current)
    tags = set()
    for key in get_changed_voice_fields(saved, current):
        if key not in old:
            change = "added"
        elif key not in new:
            change = "removed"
        elif (key in _PATH_KEYS and isinstance(old[key], str) and isinstance(new[key], str)
              and old[key].replace("\\", "/") == new[key].replace("\\", "/")):
            change = "sep_only"
        else:
            change = "changed"
        tags.add(f"{key if key in _DIFF_KEYS else 'other_key'}:{change}")
    return sorted(tags)


def _get_duplicate_audio_pairs(candidates):
    """Count unordered pairs of distinct candidate IDs sharing one audio reference."""
    groups = {}
    for item in candidates:
        audio, identity, kind = item.get("ref_audio"), item.get("candidate_id"), item.get("type")
        if (isinstance(audio, str) and audio and isinstance(identity, str) and identity
                and (kind is None or isinstance(kind, str))):
            groups.setdefault((kind, audio.replace("\\", "/")), set()).add(identity)
    return sum(len(ids) * (len(ids) - 1) // 2 for ids in groups.values())


def describe_candidate_transition(stage, before, after, *, versioned=False, step=None, now=None, seq=None):
    """Describe an observed card change without running the save or selection again."""
    previous = [c for c in before.get("candidates") or [] if isinstance(c, dict)]
    current = [c for c in after.get("candidates") or [] if isinstance(c, dict)]
    active = before.get("active_candidate")
    saved = next((c for c in previous if active and c.get("candidate_id") == active), None)
    action = {"select_apply": "selected", "delete": "deleted", "save_merge_skip": "skipped"}.get(stage)
    if action is None:
        if len(current) > len(previous):
            action = "appended"
        elif stage == "add" or voice_is_set(after):
            action = "reused"
        else:
            action = "noop"
    kind = after.get("type") or "none"
    if kind == "builtin_lora":
        kind = "lora"
    return {
        "seq": seq, "ts": get_saved_at(now), "stage": stage, "action": action,
        "voice_type": kind if isinstance(kind, str) and kind in _VOICE_TYPES else "unknown", "versioned": versioned,
        "step": step, "active_before": _get_id_token(active),
        "active_after": _get_id_token(after.get("active_candidate")),
        "count_before": len(previous), "count_after": len(current),
        "active_before_in_list": saved is not None,
        "active_before_diff_keys": _get_diff_keys(saved, after) if saved and action == "appended" else [],
        "duplicate_audio_pairs": _get_duplicate_audio_pairs(current),
    }


def _is_safe_event(event):
    """Accept only the closed wire schema, including when rereading a local file."""
    counts = ("count_before", "count_after", "duplicate_audio_pairs")
    ids = ("active_before", "active_after")
    flags = ("versioned", "active_before_in_list")
    if not isinstance(event, dict) or event.keys() != {
            *counts, *ids, *flags, "seq", "ts", "stage", "action", "voice_type", "step",
            "active_before_diff_keys"}:
        return False
    seq = event["seq"]
    if seq is not None and not (type(seq) is int and 1 <= seq <= _SEQ_LIMIT):
        return False
    step = event["step"]
    if step is not None:
        if not isinstance(step, str) or not re.fullmatch(r"[1-9][0-9]{0,2}/[1-9][0-9]{0,2}", step):
            return False
        index, total = map(int, step.split("/"))
        if not index <= total <= DESIGN_COUNT_MAX:
            return False
    tags = event["active_before_diff_keys"]
    return (isinstance(event["ts"], str)
            and re.fullmatch(r"[0-9]{4}(-[0-9]{2}){2}T[0-9]{2}(:[0-9]{2}){2}Z", event["ts"])
            and event["stage"] in _STAGES and event["action"] in _ACTIONS
            and event["voice_type"] in _VOICE_TYPES
            and all(type(event[k]) is bool for k in flags)
            and all(type(event[k]) is int and 0 <= event[k] <= _SEQ_LIMIT for k in counts)
            and all(event[k] is None or re.fullmatch("[0-9a-f]{16}", event[k]) for k in ids)
            and isinstance(tags, list) and len(tags) <= len(_DIFF_KEYS) + 2
            and tags == sorted(set(tags)) and set(tags) <= _DIFF_TAGS)


def _open_event_file(path, flags):
    if os.path.lexists(path) and not stat.S_ISREG(os.lstat(path).st_mode):
        raise OSError("Expected a regular file")
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), 0o600)


def _atomic_write_bytes(root, path, payload):
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and not stat.S_ISREG(mode):
        raise OSError("Expected a regular file")
    temp = tempfile.NamedTemporaryFile(dir=root, delete=False)
    replaced = False
    try:
        with temp:
            temp.write(payload)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
        replaced = True
        sync_adapter_directory(os.path.dirname(os.fspath(path)) or os.fspath(root) or ".")
    finally:
        if not replaced:
            with suppress(OSError):
                os.unlink(temp.name)


def _get_ordered_events(events):
    ordered = []
    for event in events:
        seq = event["seq"]
        if seq is None:
            ordered.append(event)
            continue
        pos = next((i for i, item in enumerate(ordered)
                    if item["seq"] is not None and item["seq"] > seq), len(ordered))
        ordered.insert(pos, event)
    return ordered


def _read_candidate_events(root):
    """Read all valid events from a bounded atomic snapshot in file order."""
    try:
        with open(os.path.join(root, _EVENT_FILE), "rb", opener=_open_event_file) as stream:
            data = stream.read(_EVENT_BYTES + 1)
        if len(data) > _EVENT_BYTES:
            return []
        events = []
        for line in data.splitlines():
            try:
                event = loads_bounded(line.decode("ascii"))
                if _is_safe_event(event):
                    events.append(event)
            except (ValueError, TypeError, RecursionError):
                continue
        return events
    except (OSError, ValueError, TypeError):
        return []


def _parse_seq_bytes(raw):
    if len(raw) > _SEQ_BYTES:
        return None
    try:
        text = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        return None
    if not re.fullmatch(r"[0-9]+", text):
        return None
    return int(text)


def _read_seq_bytes(path):
    with open(path, "rb", opener=_open_event_file) as stream:
        return stream.read(_SEQ_BYTES + 1)


def _read_seq_value(path):
    return _parse_seq_bytes(_read_seq_bytes(path))


def reserve_candidate_event_seqs(root, count=1):
    """Reserve `count` contiguous monotonic event sequence numbers, or None."""
    if type(count) is not int or count < 1:
        return None
    with suppress(Exception):
        seq_path = os.path.join(root, _SEQ_FILE)
        hwm_path = os.path.join(root, _SEQ_HWM_FILE)
        book_key = os.path.realpath(os.fspath(root))
        with open(seq_path + ".lock", "a+b", opener=_open_event_file) as lock, \
                file_lock(seq_path, timeout=_SEQ_LOCK_TIMEOUT, lock_handle=lock):
            seq_empty = False
            if os.path.lexists(seq_path):
                seq_raw = _read_seq_bytes(seq_path)
                if seq_raw == b"":
                    seq_empty = True
                    file_current = 0
                else:
                    file_current = _parse_seq_bytes(seq_raw)
                    if file_current is None:
                        return None
            else:
                file_current = 0
            hwm_exists = os.path.lexists(hwm_path)
            hwm_value = None
            if hwm_exists:
                with suppress(OSError, ValueError):
                    parsed_hwm = _read_seq_value(hwm_path)
                    if parsed_hwm is not None and parsed_hwm <= _SEQ_LIMIT:
                        hwm_value = parsed_hwm
            if seq_empty and hwm_value is None:
                return None
            event_watermark = max(
                (event["seq"] for event in _read_candidate_events(root)
                 if event["seq"] is not None),
                default=0,
            )
            with _RESERVED_WATERMARKS_LOCK:
                mem_watermark = _RESERVED_WATERMARKS.get(book_key, 0)
            current = max(file_current, event_watermark, hwm_value or 0, mem_watermark)
            last = current + count
            if last > _SEQ_LIMIT:
                return None
            payload = f"{last}\n".encode("ascii")
            _atomic_write_bytes(root, seq_path, payload)
            if not hwm_exists or hwm_value is not None:
                with suppress(OSError):
                    _atomic_write_bytes(root, hwm_path, payload)
            with _RESERVED_WATERMARKS_LOCK:
                _RESERVED_WATERMARKS[book_key] = max(_RESERVED_WATERMARKS.get(book_key, 0), last)
            return current + 1
    return None


def get_candidate_events(root):
    """Read a bounded atomic snapshot sorted by commit sequence."""
    return _get_ordered_events(_read_candidate_events(root))[-_EVENT_LIMIT:]


def _append_candidate_events(root, new_events):
    if not new_events:
        return
    path = os.path.join(root, _EVENT_FILE)
    with open(path + ".lock", "a+b", opener=_open_event_file) as lock, \
            file_lock(path, timeout=_EVENT_LOCK_TIMEOUT, lock_handle=lock):
        if os.path.lexists(path) and not stat.S_ISREG(os.lstat(path).st_mode):
            return
        events = _get_ordered_events(_read_candidate_events(root) + list(new_events))[-_EVENT_LIMIT:]
        payload = "".join(json.dumps(item) + "\n" for item in events).encode("ascii")
        if len(payload) > _EVENT_BYTES:
            return
        _atomic_write_bytes(root, path, payload)


def _format_candidate_event_line(event):
    return ("[voice-candidate] seq={seq} stage={stage} action={action} type={voice_type} "
            "versioned={versioned} step={step} active={active_before}->{active_after} "
            "count={count_before}->{count_after} in_list={active_before_in_list} "
            "diff_keys={diff} dup_audio={duplicate_audio_pairs}").format(
                **event, diff=",".join(event["active_before_diff_keys"]) or "-")


def record_candidate_events(root, events, *, logger=None, assign_seq=False):
    """Emit live lines and persist a batch in one write without vetoing callers."""
    with suppress(Exception):
        validated = [event for event in events if _is_safe_event(event)]
        if not validated:
            return
        if assign_seq:
            unsequenced = [index for index, event in enumerate(validated) if event["seq"] is None]
            if unsequenced:
                first_seq = reserve_candidate_event_seqs(root, len(unsequenced))
                if first_seq is not None:
                    for offset, index in enumerate(unsequenced):
                        validated[index] = {**validated[index], "seq": first_seq + offset}
        for event in validated:
            with suppress(Exception):
                line = _format_candidate_event_line(event)
                if logger is None:
                    print(line, flush=True)
                else:
                    logger.info(line)
        _append_candidate_events(root, validated)


def record_candidate_transitions(root, transitions, *, logger=None, assign_seq=False):
    """Describe transitions in memory, then emit and persist them as one batch."""
    events = []
    for stage, before, after, versioned, step, seq in transitions:
        with suppress(Exception):
            events.append(describe_candidate_transition(
                stage, before, after, versioned=versioned, step=step, seq=seq))
    record_candidate_events(root, events, logger=logger, assign_seq=assign_seq)


def record_candidate_transition(root, stage, before, after, *, versioned=False, step=None, logger=None, seq=None):
    """Neither observation nor either sink can veto a voice operation."""
    record_candidate_transitions(
        root, [(stage, before, after, versioned, step, seq)],
        logger=logger, assign_seq=(seq is None))
