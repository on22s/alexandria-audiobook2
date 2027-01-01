from json_depth import SCRIPT_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH, is_json_depth_exceeded
from book_state_transaction import ensure_saved_book_state
import asyncio
import contextlib
import copy
import difflib
import hashlib
import itertools
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from unicodedata import normalize

from core import BoundedJSONRoute
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core import (
    AppError,
    DESIGNED_VOICES_DIR,
    LORA_MODELS_DIR,
    CAST_MAJOR_LINE_THRESHOLD,
    CHARACTER_ALIASES_PATH,
    SCRIPTS_DIR,
    SCRIPT_PATH,
    SHARED_DEFAULT_NAMES,
    VOICE_CONFIG_PATH,
    VOICE_LIBRARY_PATH,
    _get_saved_book_id,
    _load_voice_library,
    _make_library_entry,
    get_portable_voice_config,
    _norm_name,
    _script_line_counts,
    _warn_corrupted_json,
    get_script_line_counts,
    add_known_label,
    get_active_book_id,
    get_cast_adapter_usage,
    get_cast_member_identity,
    get_cast_member_key,
    get_cast_storage_pool,
    get_library_pool,
    is_damaged_cast,
    require_readable_cast,
    get_stored_member_key,
    get_member_labels,
    get_member_spelling_list,
    get_trait_assignment_metadata,
)
from voice_manifest import get_resolved_adapter_id_mapping
from casting_catalog import (CastingMarksCorrupt, get_casting_marks, get_casting_marks_error_status,
                            get_casting_marks_path, get_catalog_voice, get_voice_clone_config,
                            get_voice_lifecycle)
from cast_list import get_cast_list_path
from cliff_speaker_dedupe import _has_own_voice
from paul_cast_names import _is_legacy_unclear_description
from paul_cast_parsing import _DESCRIPTION_JOIN_REASON, _SHARED_DESCRIPTION_REASON
from paul_cast_parts import _DISPUTED_DESCRIPTION_OWN_ROW_REASON, _SEPARATED_DROP_REASONS
from speaker_identity import (get_case_folded, get_normalized_speaker_label, get_speaker_identity_key,
                              remove_silent_word_characters)
from sylphiette_cast_context import get_cast_from_data
from tts import (VoiceAliasResolutionError, get_resolved_speaker, get_voice_alias, get_voice_config_for_version,
                 voice_is_set)
from replaced_voice_lines import get_card_for_new_voice, get_speaking_name, get_voice_card_entry
from voice_candidates import (NARRATOR_SELECTIONS, VERSION_SELECTIONS, get_card_with_seeds, get_entry_with_current_candidate,
                              get_narrator_selection, get_played_seed, get_versions_in_changes, get_voice_candidate,
                              has_voice_to_save, is_chosen_by_narration, is_same_voice)
from voice_collisions import get_person_key, is_one_voice, require_one_cast_voice_per_person
from voice_config_store import (InvalidVoiceConfigError, VoiceConfigReadError, VoiceConfigTooLargeError,
                                ensure_voice_config_storable, get_voice_config_revision,
                                get_voice_config_write_options, read_voice_config)
from voice_storage import (_lock_voice_library, translate_library_storage_errors,
                           translate_book_storage_errors, translate_voice_storage_errors)
from routers.voices import (_apply_book_voice_update, _get_stored_timeline, _refuse_reserved_delivery_version,
                            _require_versions_dict, _validate_consumed_description, _voice_asset_summary)
from rudeus_voice_common import require_voice_card_depth
from delivery_clips import is_delivery_version_id
from timeline_anchors import TIMELINE_KEYS
from book_state_transaction import (ensure_book_state, get_book_fault_response,
                                    get_book_snapshot, get_book_snapshot_token)
from json_metadata import safe_load_json
from utils import atomic_json_write, file_lock, is_generic_speaker, secure_filename


logger = logging.getLogger("AlexandriaUI")
router = APIRouter(route_class=BoundedJSONRoute)


class CastCreateRequest(BaseModel):
    name: str
    exist_ok: bool = False

class LibrarySaveRequest(BaseModel):
    cast: str
    characters: List[str]                     # current-book character names to save into the cast
    shared: Optional[List[str]] = None        # subset to force into the shared (cross-series) pool
    cast_specific: Optional[List[str]] = None # subset to force into the cast even if normally shared (e.g. a different narrator)

class LibraryApplyRequest(BaseModel):
    book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    library_token: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")  # from match: only while the voices are the reviewed ones
    cast: str
    mapping: Dict[str, str]                   # current character name -> library member key to apply

class CastMatchBulkRequest(BaseModel):
    name: str                                 # cast name
    script_names: List[str]                   # saved scripts to union-match against the cast


class CatalogMemberRequest(BaseModel):
    cast: str = Field(min_length=1, max_length=200)
    voice_id: str = Field(min_length=1, max_length=400)
    name: str = Field(min_length=1, max_length=200)


class EarlierVoiceRequest(BaseModel):
    book_token: str = Field(pattern=r"^[0-9a-f]{64}$")
    name: str                                 # the old name, which has the voice
    speaker: str                              # the character that gets it


class LibraryApplyBulkRequest(BaseModel):
    cast: str
    mapping: Dict[str, str]                   # character name -> library member key
    script_names: List[str]                   # saved scripts to apply the mapping to
    book_tokens: Optional[Dict[str, str]] = None  # from match_bulk: only these books, while characters and voices are the reviewed ones
    library_token: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")  # from match_bulk: only while the voices are


# What the user reads after a cast is matched or applied, by catalog key. app-casting.js has the same sentences,
# because the page needs them in its own language (#3748).
CAST_NOTES = {
    "voice.cast.note.alias_ended":
        '"Alias of" is now None for {name} (it was {alias}), because this cast has a voice for {name}.',
    "voice.cast.note.one_person":
        "{name} still speaks with the voice of {other}, because both names are one person.",
    "voice.cast.note.one_person_choose":
        "{name} still speaks with the voice of {other}, because both names are one person. "
        "Choose the same cast voice for {other} too.",
    "voice.cast.note.selection_unused":
        'The narrator selection of {name} is now "{shown}", because this cast selects by "{wanted}" but has no saved '
        "versions. The book keeps its own: {versions}. To let narration choose from them, set the narrator selection "
        'to "{wanted}".',
    "voice.cast.note.selection_unused_states":
        'The narrator selection of {name} is now "{shown}", because this cast selects by "{wanted}" but has no saved '
        "versions. The book keeps its own: the character states. To let narration choose from them, set the narrator "
        'selection to "{wanted}".',
    "voice.cast.note.selection_changed":
        'The narrator selection of {name} is now "{shown}" (it was "{previous}").',
    "voice.cast.note.version_replaced":
        "The saved version {version} of {name} now comes from the cast. The one that had this name stays as {kept}.",
    "voice.cast.note.versions_moved":
        'The narrator selection "{shown}" chooses among the saved versions of {name}. So that it chooses from the '
        "cast's, these versions of the book are now saved candidates: {versions}.",
    "voice.cast.note.versions_moved_changes":
        'The narrator selection "{shown}" chooses among the saved versions of {name}. So that it chooses from the '
        "cast's, these versions of the book are now saved candidates: {versions}. The voice changes that used them "
        "are removed.",
    "voice.cast.note.states_chosen":
        'The character states of {name} stay in this book, and the narrator selection "{shown}" also chooses among '
        "them.",
    "voice.cast.note.changes_stay":
        "The voice changes of this book stay. They use these saved versions: {versions}.",
    "voice.cast.note.states_stay":
        "The character states of {names} keep their own voices.",
    "voice.cast.note.labels_busy":
        "Voices from cast '{cast}' were applied, but learned character labels could not be saved because the voice "
        "library is busy. Confirm the character mappings when applying this cast to another book.",
    "voice.cast.note.labels_failed":
        "Voices from cast '{cast}' were applied, but learned character labels could not be saved. {reason}",
    "voice.cast.note.labels_failed_log":
        "Voices from cast '{cast}' were applied, but learned character labels could not be saved. Check the server log.",
    "voice.cast.note.members_damaged":
        "These saved voices are damaged, so they were left out: {members}. Remove them on the Voices tab, then save "
        "them again.",
    "voice.cast.note.book_left_out":
        "Book '{book}' was left out: {reason}",
}


class CastNote(str):
    """One of the `CAST_NOTES` in English, with what the page needs to say it in another language.

    A `reason` is the refusal that the note is about. A narrator selection is a key of `NARRATOR_SELECTIONS`."""
    item: dict[str, Any]

    def __new__(cls, key, **values):
        refusal = values.get("reason")
        english = {field: NARRATOR_SELECTIONS[values[field]] for field in ("shown", "wanted", "previous") if field in values}
        note = super().__new__(cls, CAST_NOTES[key].format(
            **{**values, **english, "reason": getattr(refusal, "detail", "")}))
        if refusal is not None:
            values["reason"] = {"detail": refusal.detail, "message_key": getattr(refusal, "message_key", None),
                                "message_values": getattr(refusal, "message_values", {})}
        note.item = {"detail": str(note), "message_key": key, "message_values": values}
        return note


def get_note_items(notes: List[CastNote]) -> List[dict]:
    """-> the `warnings` of an answer in the same order, for a page in another language."""
    return [note.item for note in notes]


## ── Series Voice Library (cross-book cast) ──────────────────────

def _name_similarity(a: str, b: str) -> float:
    """Similarity in [0,1] combining sequence ratio and token overlap on normalized names."""
    na, nb = _norm_name(a), _norm_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ratio = difflib.SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jaccard = len(ta & tb) / len(ta | tb) if (ta and tb) else 0.0
    # Containment bonus: "kenji" vs "kenji sato"
    contain = 1.0 if (ta and tb and (ta <= tb or tb <= ta)) else 0.0
    return max(ratio, jaccard, contain * 0.9)


_NO_WRITE = object()


def _mutate_voice_library(mutator, companion_paths=()):
    """Mutate and publish under the library lock and ordered companion locks."""
    try:
        with _lock_voice_library(VOICE_LIBRARY_PATH), contextlib.ExitStack() as locks:
            for path in companion_paths:
                locks.enter_context(file_lock(path))
            with translate_library_storage_errors("read the voice library for update"):
                lib = _load_voice_library(for_update=True)
            result = mutator(lib)
            if result is not _NO_WRITE:
                # Cast, shared and per-book assignment records wrap the same voice differently.
                if is_json_depth_exceeded(lib):
                    raise AppError(409, f"Saving these voices would exceed the voice library's JSON nesting limit "
                                        f"of {STATE_MAX_JSON_DEPTH} levels. The library was left unchanged.",
                                   key="error.voice.library_depth", values={"limit": STATE_MAX_JSON_DEPTH})
                with translate_library_storage_errors("publish the voice library"):
                    atomic_json_write(lib, VOICE_LIBRARY_PATH, allow_nonatomic_fallback=False)
            return result
    except TimeoutError as e:
        logger.warning(f"Could not acquire a companion lock to update the voice library: {e}")
        raise


async def _mutate_voice_library_async(mutator):
    """Keep the library lock wait off the event loop."""
    with translate_voice_storage_errors(library=True):
        return await asyncio.to_thread(_mutate_voice_library, mutator)


def _load_character_aliases() -> dict:
    """The global alias registry ({"ALIAS": "CANONICAL"}), empty if absent."""
    aliases = safe_load_json(CHARACTER_ALIASES_PATH, max_depth=SCRIPT_MAX_JSON_DEPTH, default={}, raise_on_recursion=True)
    return aliases if isinstance(aliases, dict) else {}


def _cast_match_pool(lib: dict, cast_name: str, book_id: Optional[str] = None,
                     include_all_generic: bool = False,
                     aliases: Optional[dict] = None) -> dict:
    """Build the candidate pool for matching against a cast: shared first, cast
    members override on key collision (a cast-specific narrator beats the
    shared narrator = "different narrator"). Each candidate carries every
    label it is known as (name, remembered labels, registered aliases)."""
    aliases = _load_character_aliases() if aliases is None else aliases
    def candidate(k, m, source):
        entry = {"name": m.get("name", k), "known_as": m.get("known_as")}
        return {"key": k, "name": entry["name"], "source": source,
                "type": (m.get("config") or {}).get("type"),
                "known_as": add_known_label(entry["known_as"], entry["name"]),
                "labels": get_member_labels(entry, aliases)}
    pool = {k: candidate(k, m, "shared") for k, m in get_library_pool(lib)[0].items()}
    stored_members, damaged = get_library_pool(lib, cast_name)
    members = {k: m for k, m in stored_members.items()
               if (include_all_generic or not m.get("generic") or m.get("book_id") == book_id)
               and (m.get("book_id") or not is_generic_speaker(m.get("name", k)))}  # legacy ambiguous generic entry
    # A damaged member still counts here: the user chooses, the shared voice does not take its place.
    own = {get_cast_member_identity(k) for k in (*members, *damaged)}
    # Apply resolves exact keys against all saved cast members, even those excluded from matching.
    pool = {k: shared for k, shared in pool.items() if k not in stored_members and get_cast_member_identity(k) not in own}
    pool.update({k: candidate(k, m, "cast") for k, m in members.items()})
    return pool


def _get_damaged_member_warnings(lib, cast_name):
    """Name the saved voices that a matching leaves out because they are damaged (#3743)."""
    names = [*get_library_pool(lib, cast_name)[1].values(), *get_library_pool(lib)[1].values()]
    return [CastNote("voice.cast.note.members_damaged", members=get_member_spelling_list(names))] if names else []


def _get_cast_match_choices(pool):
    """Manual choices from the same library snapshot used to propose matches."""
    return [{field: candidate[field] for field in ("key", "name", "source")} for candidate in pool.values()]


def _build_match_proposals(counts: Dict[str, int], pool: dict) -> List[dict]:
    """Fuzzy-match each character in `counts` against `pool`, returning proposals
    sorted by line count descending. Shared by /match and /match_bulk."""
    proposals = []
    for char in sorted(counts, key=lambda n: counts[n], reverse=True):
        best, best_score, best_label = None, 0.0, None
        for cand in pool.values():
            # A member answers to its display name first, then every label it
            # was saved from / applied to, then registered aliases of those.
            for label in cand.get("labels") or [cand["name"]]:
                score = _name_similarity(char, label)
                if score > best_score:
                    best, best_score, best_label = cand, score, label
        match = None
        if best and best_score >= 0.6:
            get_stored_member_key({k: c for k, c in pool.items() if c["source"] == best["source"]},
                                  best["key"])
            match = {
                "key": best["key"], "name": best["name"], "source": best["source"],
                "type": best["type"], "score": round(best_score, 3),
                "exact": best_score >= 0.999,
                "via": _match_via(best, best_label),
            }
        proposals.append({"character": char, "line_count": counts[char], "match": match})
    return proposals


def _match_via(candidate: dict, label: Optional[str]) -> str:
    """Which of a candidate's labels produced the match: its display name, a
    remembered `known_as` label, or a registered alias."""
    if label is None or _norm_name(label) == _norm_name(candidate["name"]):
        return "name"
    known = {_norm_name(x) for x in candidate.get("known_as") or []}
    return "known_as" if _norm_name(label) in known else "alias"


def _remember_applied_labels(cast_name: str, mapping: Dict[str, str],
                             applied: List[str],
                             sources: dict[str, str] | None = None) -> None:
    """Record each applied character label on its library member (`known_as`)
    so a renamed character matches by identity in the next book. One library
    transaction; skips generic labels and members that no longer exist."""
    wanted = {
        char: (mapping[char], None if sources is None else sources.get(char))
        for char in applied
        if char in mapping and (sources is None or sources.get(char) in ("cast", "shared"))
    }
    if not wanted:
        return
    def remember(lib):
        for char, (key, source) in wanted.items():
            if source == "cast":
                entry = lib["casts"].get(cast_name, {}).get("members", {}).get(key)
            elif source == "shared":
                entry = lib["shared"].get(key)
            else:
                entry = (lib["casts"].get(cast_name, {}).get("members", {}).get(key)
                         or lib["shared"].get(key))
            if not entry or entry.get("generic") or is_generic_speaker(char):
                continue
            labels = add_known_label(entry.get("known_as"), entry.get("name", ""))
            entry["known_as"] = add_known_label(labels, char)
    _mutate_voice_library(remember)


# Refusals about one book's own voices: they stay in that book's row, with their catalog key.
BOOK_VOICE_REFUSALS = {"error.voice.cast_splits_person", "error.voice.cast_file_damaged",
                       "error.voice.cast_entry_damaged", "error.voice.cast_member_damaged", "error.voice.cast_script_damaged",
                       "error.voice.cast_script_missing", "error.voice.cast_book_failed", "error.voice.nesting_limit",
                       "safety.voice.cast_changed_apply"}


def _is_damaged_voice(speaker, entry):
    """Whether a saved voice has a shape that the other voice changes refuse, or saved
    voices that cannot be carried over."""
    if entry is None:
        return False
    if not isinstance(entry, dict):
        return True
    try:
        _require_versions_dict(speaker, entry)
        for key in TIMELINE_KEYS:
            _get_stored_timeline(speaker, entry, key)
        _validate_consumed_description(speaker, entry)
        ensure_voice_config_storable(entry)
    except (HTTPException, ValueError):
        return True
    saved = entry.get("candidates")
    return saved is not None and not (isinstance(saved, list) and all(
        isinstance(item, dict) and isinstance(item.get("candidate_id"), str) for item in saved))


def _is_damaged_member(char, entry, book_id):
    """Whether a library member has a shape that cannot be applied. Its timelines do not count,
    because they never reach the book."""
    if not isinstance(entry, dict):
        return True
    config, assignments = entry.get("config") or {}, entry.get("assignments") or {}
    return not (isinstance(config, dict) and isinstance(config.get("active_version") or "", str)
                and isinstance(assignments, dict) and isinstance(assignments.get(book_id or "", {}), dict)
                and not _is_damaged_voice(char, {**config, **dict.fromkeys(TIMELINE_KEYS)}))


def _require_undamaged_voices(config, speakers, config_path):
    """Refuse by name the saved voices that a cast cannot read. Nothing is written."""
    damaged = [name for name in speakers if _is_damaged_voice(name, config.get(name))]
    if damaged:
        characters, file = get_member_spelling_list(damaged), os.path.basename(config_path)
        raise AppError(409, f"The saved voice settings of {characters} are damaged, so this book was not changed. "
                            f"Restore {file} from a backup, or remove these characters from it and choose their "
                            "voices again. Then apply the cast again.",
                       key="error.voice.cast_entry_damaged", values={"characters": characters, "file": file})


def _refuse_damaged_voice_file(config_path):
    file = os.path.basename(config_path)
    raise AppError(409, f"The saved voice file {file} is damaged or cannot be read, so this book was not changed. "
                        "Restore it from a backup, or move it to another folder to start with new voices. "
                        "Then apply the cast again.",
                   key="error.voice.cast_file_damaged", values={"file": file})


def _read_saved_book_voices(config_path):
    """Read a saved book's voices; only a missing file is a book without voices (#3697).

    `read_voice_config` also refuses a linked file, which a saved book may have."""
    try:
        voices = safe_load_json(config_path)
    except RecursionError:  # nested deeper than JSON can be read
        voices = None
    if not isinstance(voices, dict):
        if os.path.lexists(config_path):
            _refuse_damaged_voice_file(config_path)
        return {}
    return voices


def _get_kept_alias(char, card, voices, speakers):
    """-> the alias that stays on a character when a cast gives it a voice, or None.
    `card` is its old card, and `voices` has the new one.

    The user chose a voice for this character, so an alias to somebody else ends, as it does
    when one voice or a suggestion is applied (#3714). An alias to another spelling of the
    same person stays, because it is how that person keeps one voice (#3413)."""
    alias = get_voice_alias(card)
    if (alias is None or get_person_key(alias) != get_person_key(char)
            or (speakers is not None and alias not in speakers)):
        return None
    try:
        # Without a card at the end of the aliases, no voice would be heard.
        return alias if voices.get(get_resolved_speaker(char, {**voices, char: {"alias_of": alias}})) else None
    except VoiceAliasResolutionError:
        return None  # the aliases form a loop, or this one names the character itself


def _get_usable_versions(card):
    """-> (the saved versions that hold a voice, the character states). A damaged version is in neither."""
    usable = {key: value for key, value in ((card or {}).get("versions") or {}).items() if isinstance(value, dict)}
    return ({key: value for key, value in usable.items() if "persona_state" not in value},
            {key: value for key, value in usable.items() if "persona_state" in value})


def _get_versions_with_cast(current, cast_voice, selection):
    """-> (the versions on the new card, the ids of the book's versions that leave it).

    A cast's version takes its name, and the book's version of that name gets a free one.
    A character state always stays with the book (#1040). When the narrator selection
    chooses among the cast's versions, it must not find another version of the book."""
    own, cast_versions = current.get("versions") or {}, cast_voice.get("versions") or {}
    manual, states = _get_usable_versions(current)
    must_move = selection in VERSION_SELECTIONS and any(_get_usable_versions(cast_voice))
    moved = [key for key, value in manual.items() if must_move and value != cast_versions.get(key)]
    own = {key: value for key, value in own.items() if key not in moved}
    versions = {**cast_versions, **{key: value for key, value in own.items()
                                    if key in states or not isinstance(cast_versions.get(key), dict)}}
    for key, value in own.items():
        if value not in versions.values():
            versions[next(name for name in (f"{key[:70]} ({n})" for n in itertools.count(2))
                          if name not in versions)] = value
    return versions, moved


def _get_saved_voices(char, card, saved, moved_versions, cast_card):
    """-> the saved voices `saved` of a card, with the voice in use and each moved version among them (#3673).

    A version joins them as this book played it: over the card in a voice change, and alone when
    the narrator selection chose it. One that nothing used joins as a voice change would play it.
    It keeps its name, because the list shows the id of a saved voice that has no date. A saved
    voice of the cast can have the same name, and then both stay."""
    voices, in_changes = [(None, card)] if has_voice_to_save(card) else [], get_versions_in_changes(card)
    for version_id in moved_versions:
        chosen = is_chosen_by_narration(char, card, version_id)
        if version_id in in_changes or not chosen:
            voices.append((version_id, get_voice_config_for_version(card, version_id)))
        if chosen:
            voices.append((version_id, {"type": "custom", **card["versions"][version_id]}))
    theirs = [{"seed": get_played_seed(cast_card), **item} for item in cast_card.get("candidates") or []]
    for name, voice in voices:
        # "Use" gives a saved voice without a seed the one on the card.
        heard = [{"seed": get_played_seed(card), **item} for item in saved]
        voice = {**voice, "seed": get_played_seed(voice), "candidates": heard}
        if name is None or name in {".", ".."} or re.search(r"[/\\]", name):  # "Use" sends the id as a part of the address
            saved = saved + get_entry_with_current_candidate(voice, any_preset=True)["candidates"][len(saved):]
            continue
        for free in itertools.chain([name], (f"{name[:70]} ({n})" for n in itertools.count(2))):
            has_name = next((item for item in heard + theirs if item["candidate_id"] == free), None)
            if has_name is None:
                saved = saved + [{**get_voice_candidate(voice, any_preset=True), "candidate_id": free}]
            if has_name is None or is_same_voice(has_name, voice):
                break
    return saved


def _is_named_by_user(candidate):
    """Whether the id of a saved voice is a name, and not one that the app made."""
    return candidate["candidate_id"] != candidate.get("adapter_id") and not candidate["candidate_id"].startswith(
        ("design-", "casting-"))


def _add_cast_candidates(cfg, saved):
    """-> the cast's card with the book's saved voices, then those of the cast that the book does not have.

    The book's copy wins when both have an id, or when both sound the same and the user did
    not give each its own name."""
    seed, added, active = {"seed": get_played_seed(cfg)}, [], cfg.get("active_candidate")
    def is_same(own, item):
        return own["candidate_id"] == item["candidate_id"] or not (
            _is_named_by_user(own) and _is_named_by_user(item)) and is_same_voice({**seed, **own}, {**seed, **item})
    for item in cfg.get("candidates") or []:
        same = next((own for own in saved if is_same(own, item)), None)
        if same is None:
            added.append(item)
        elif active == item["candidate_id"]:
            cfg = {**cfg, "active_candidate": same["candidate_id"]}
    return {**cfg, "candidates": saved + added}


def _get_alias_notes(char, before, after):
    name, alias, ended = get_member_spelling_list([char]), get_voice_alias(after[char]), get_voice_alias(before.get(char))
    if not alias:
        return [CastNote("voice.cast.note.alias_ended", name=name, alias=get_member_spelling_list([ended]))] if ended else []
    target = get_resolved_speaker(char, after)
    if get_person_key(target) != get_person_key(char):
        target = alias  # it speaks as somebody else in turn, and a cast voice ends that
    # The cast voice has no name here, so that no rule about names changes it.
    voices = {**after, "": {key: value for key, value in after[char].items()
                            if key not in ("alias_of", "version_timeline")}}
    if is_one_voice(voices, ["", target]):
        return []
    other = get_member_spelling_list([target])
    # The voice changes of the other name are no reason to choose another cast voice.
    plain = {key: {field: part for field, part in value.items() if field != "version_timeline"}
             for key, value in voices.items() if isinstance(value, dict)}
    key = "one_person" if is_one_voice(plain, ["", target]) else "one_person_choose"
    return [CastNote(f"voice.cast.note.{key}", name=name, other=other)]


def _get_version_notes(char, old, card, cast_selection):
    name, notes, moved = get_member_spelling_list([char]), [], []
    manual, states = _get_usable_versions(card)
    selection, old_selection = get_narrator_selection(char, card), get_narrator_selection(char, old)
    if selection != cast_selection:
        notes.append(CastNote("voice.cast.note.selection_unused", name=name, shown=selection, wanted=cast_selection,
                              versions=get_member_spelling_list(sorted(manual))) if manual else
                     CastNote("voice.cast.note.selection_unused_states", name=name, shown=selection, wanted=cast_selection))
    elif old_selection not in ("global", selection):
        notes.append(CastNote("voice.cast.note.selection_changed", name=name, shown=selection,
                              previous=old_selection))
    versions = card.get("versions") or {}
    for key, value in (old.get("versions") or {}).items():
        if versions.get(key) == value:
            continue
        if selection in VERSION_SELECTIONS and isinstance(value, dict):
            moved.append(key)
            continue
        kept = [other for other, part in versions.items() if part == value][0]
        notes.append(CastNote("voice.cast.note.version_replaced", name=name, version=get_member_spelling_list([key]),
                              kept=get_member_spelling_list([kept])))
    if moved:
        ended = any(point and point.get("version_id") in moved and point["version_id"] not in versions
                    for point in old.get("version_timeline") or [])
        notes.append(CastNote("voice.cast.note.versions_moved_changes" if ended else "voice.cast.note.versions_moved",
                              name=name, shown=selection, versions=get_member_spelling_list(sorted(moved))))
    if states and selection in VERSION_SELECTIONS:
        notes.append(CastNote("voice.cast.note.states_chosen", name=name, shown=selection))
    return notes


def _get_change_notes(after, applied):
    """-> one note for all characters each, so that a large cast stays readable."""
    changes, states = [], []
    for char in applied:
        name, used = get_member_spelling_list([char]), get_versions_in_changes(after[char])
        manual = used & _get_usable_versions(after[char])[0].keys()
        if manual:
            changes.append(f"{name} ({get_member_spelling_list(sorted(manual))})")
        # The narrator has a note of its own when narration also chooses among the states.
        if used - manual and get_narrator_selection(char, after[char]) not in VERSION_SELECTIONS:
            states.append(name)
    notes = []
    if changes:
        notes.append(CastNote("voice.cast.note.changes_stay", versions=", ".join(changes)))
    if states:
        notes.append(CastNote("voice.cast.note.states_stay", names=", ".join(states)))
    return notes


def get_cast_apply_notes(before, after, cast_voices, applied):
    """-> what the user must know about the settings of each card that still decide, or no
    longer decide, which voice is heard.

    A note says what is on the card. It never says what a line sounds like, because a
    saved book has no line list here."""
    before = {**before, **{char: get_card_for_new_voice(before, char, with_unused_strategy=True) for char in applied}}
    return [note for char in applied for note in (
        *_get_alias_notes(char, before, after),
        *_get_version_notes(char, get_card_with_seeds(char, before.get(char) or {}, get_played_seed(after[char]),
                                                       get_narrator_selection(char, after[char])),
                            after[char], get_narrator_selection(char, cast_voices.get(char))))
            ] + _get_change_notes(after, applied)


def _apply_cast_mapping(lib: dict, cast_name: str, mapping: Dict[str, str],
                         current_config: dict, chars: Optional[dict] = None,
                         book_id: Optional[str] = None,
                         speakers: Optional[dict] = None,
                         sources: dict[str, str] | None = None) -> Tuple[dict, List[str]]:
    """Apply a confirmed character -> library member mapping onto a voice_config
    dict, returning a new dict (current_config is not mutated) along with the
    list of characters that were actually applied.

    If `chars` is given (the per-speaker line counts of a specific book), only
    characters present in it are considered — used by the bulk endpoint so a
    book only receives entries for characters that actually appear in it.
    `speakers` only tells which names the script uses; without it, `chars` does."""
    def resolve_entry(key):
        # cast members win over shared on collision
        cast_entry = lib["casts"][cast_name].get("members", {}).get(key)
        if cast_entry is not None:
            return cast_entry, "cast"
        return lib["shared"].get(key), "shared"

    speakers = chars if speakers is None else speakers
    cast_voices = {}
    applied_sources = {}
    damaged = []
    for char, key in mapping.items():
        if chars is not None and char not in chars:
            continue
        if book_id and is_generic_speaker(char):
            scoped_key = get_cast_member_key(char, book_id)
            if resolve_entry(scoped_key)[0]:
                key = scoped_key
        entry, source = resolve_entry(key)
        if not entry:
            continue
        if _is_damaged_member(char, entry, book_id):
            damaged.append(char)
            continue
        cfg = dict(entry.get("config") or {})
        assignment = (entry.get("assignments") or {}).get(book_id or "", {})
        if assignment.get("character_style"):
            cfg["character_style"] = assignment["character_style"]
        for field in get_trait_assignment_metadata({}):
            if field in assignment:
                cfg[field] = assignment[field]
        cfg = get_portable_voice_config(cfg)   # entries saved before this rule may still carry them
        cfg.pop("ready", None)
        cfg.pop("alias", None)  # the older name of alias_of, still read by the renderer
        if any(is_delivery_version_id(version_id) for version_id in cfg.get("versions") or {}):
            # Only a hand-edited library reaches this; version saves refuse it too.
            _refuse_reserved_delivery_version()
        cast_voices[char] = cfg
        applied_sources[char] = source
    if damaged:
        characters = get_member_spelling_list(damaged)
        raise AppError(409, f"The voices that this cast has for {characters} are damaged, so this book was not "
                            "changed. Choose other cast voices for these characters, then apply the cast again.",
                       key="error.voice.cast_member_damaged", values={"characters": characters})
    if sources is not None:
        sources.clear()
        sources.update(applied_sources)
    current_config = {**current_config, **{char: get_card_for_new_voice(current_config, char, with_unused_strategy=True) for char in cast_voices}}
    result_config = {**current_config, **cast_voices}
    for char in sorted(cast_voices):
        # Every new card is there now, so the order of the mapping does not decide which alias stays.
        alias = _get_kept_alias(char, current_config.get(char), result_config, speakers)
        if alias:
            result_config[char] = {**result_config[char], "alias_of": alias}
    for char in cast_voices:
        cfg = result_config[char]
        # Preserve the current character's book-specific parts: its alias to
        # another spelling of the same person, ready flag, versions, voice/style
        # timelines and delivery-clip lines, and the seed the cast does not set.
        old = current_config.get(char)
        if not isinstance(old, dict):
            old = {}
        if "seed" not in cfg and str(get_played_seed(old)) != "-1":
            cfg["seed"] = get_played_seed(old)  # a cast voice without a seed does not clear it, as with "Use"
        if old.get("age_group"):
            cfg["age_group"] = old["age_group"]  # of the character, not of the voice, so "Use" keeps it too
        if old.get("ready"):
            cfg["ready"] = True
        if "style_timeline" in old:
            cfg["style_timeline"] = copy.deepcopy(old["style_timeline"])
        if "delivery_lines" in old:
            cfg["delivery_lines"] = copy.deepcopy(old["delivery_lines"])
        selection = get_narrator_selection(char, cfg)
        current = get_card_with_seeds(char, old, get_played_seed(cfg), selection if any(_get_usable_versions(cfg)) else "global")
        versions, moved = _get_versions_with_cast(current, cfg, selection)
        if selection in VERSION_SELECTIONS and not any(_get_usable_versions(cfg)) and any(
                _get_usable_versions({"versions": versions})):
            selection = "global"  # the narrator of the cast must be heard, not a version of the book
        if selection == "global" and {get_narrator_selection(char, card) for card in (cfg, current)} != {"global"}:
            cfg["narrator_strategy"] = "global"  # by name, because the page keeps the old option when a card has none
        if versions:
            cfg["versions"] = versions
        if current.get("version_timeline"):
            kept = [point for point in current["version_timeline"]
                    if point is None or point.get("version_id") is None or point["version_id"] in versions]
            if kept:
                cfg["version_timeline"] = kept
        # Review decisions are per book (#1802): never import the source
        # book's. The target keeps its own status only while what it
        # reviewed is unchanged, judged by the same effective-voice summary
        # the single-voice apply uses. Otherwise a source review decision
        # resets, while provenance such as a catalog persona's "generated"
        # passes through.
        same_voice = _voice_asset_summary(current) == _voice_asset_summary(cfg)
        same_persona = all(current.get(field) == cfg.get(field) for field in ("description", "ref_text"))
        for field, unchanged, default in (("voice_status", same_voice, "unassigned"),
                                          ("persona_status", same_persona, "unreviewed")):
            if unchanged and field in current:
                cfg[field] = current[field]
            elif cfg.get(field) in ("reviewed", "approved", "rejected") or (field in current and field not in cfg):
                cfg[field] = default
        saved = _get_saved_voices(char, old, current.get("candidates") or [], moved, cfg)
        if saved:
            # The book's saved voices stay (#3673).
            cfg = get_entry_with_current_candidate(_add_cast_candidates(cfg, saved), any_preset=has_voice_to_save(cfg))
        require_voice_card_depth(char, cfg)
        result_config[char] = cfg
    return result_config, list(cast_voices)


def _apply_cast_to_config_file(config_path: str, lib: dict, cast_name: str,
                                mapping: Dict[str, str], chars: Optional[dict] = None,
                                book_id: Optional[str] = None,
                                require_members: bool = False) -> Tuple[List[str], List[str], dict[str, str]]:
    """Load a voice_config.json (if present), apply the cast mapping under a file
    lock, write it back atomically if anything changed, and return the list of
    characters that were applied, the notes for the user, and each applied
    character's library pool ("cast" or "shared").

    Every refusal comes before the write, so a refused book keeps its file.
    The route translates lock timeouts and full disks after the locks unwind.
    """
    with file_lock(config_path):
        # Member availability does not depend on existing voice assignments.
        cast_voices, applied = _apply_cast_mapping(lib, cast_name, mapping, {}, chars=chars, book_id=book_id)

        if require_members:
            missing = sorted(char for char in mapping
                             if (chars is None or char in chars) and char not in applied)
            if missing:
                raise HTTPException(status_code=409, detail=(
                    "Mapped cast members are unavailable for: " + ", ".join(missing)))

        require_one_cast_voice_per_person(cast_voices, chars or ())
        if not applied:
            return [], [], {}
        current_config = _read_saved_book_voices(config_path)
        _require_undamaged_voices(current_config, applied, config_path)
        sources: dict[str, str] = {}
        updated, applied = _apply_cast_mapping(
            lib, cast_name, mapping, current_config, chars=chars, book_id=book_id, sources=sources)
        notes = get_cast_apply_notes(current_config, updated, cast_voices, applied)
        try:
            write_options = get_voice_config_write_options(updated, config_path)
            atomic_json_write(updated, config_path, allow_nonatomic_fallback=False, **write_options)
        except VoiceConfigTooLargeError:
            raise
        except ValueError:
            # The file is saved as a whole, so text on any character can stop it.
            _require_undamaged_voices(current_config, current_config, config_path)
            raise
    return applied, notes, sources


def _get_cast_library(cast_name):
    """Read a cast; mutation callers hold the library lock until publication."""
    lib = _load_voice_library()
    if cast_name not in lib["casts"]:
        raise HTTPException(status_code=404, detail=f"Cast '{cast_name}' not found.")
    require_readable_cast(lib, cast_name)
    return lib


def _is_safe_saved_script_name(name):
    return bool(name) and secure_filename(name) == name


def _get_names_with_half_a_character(names):
    """Half of a character that needs two (a lone surrogate) cannot be sent to the page as JSON."""
    return [name for name in names if name.encode("utf-8", errors="replace").decode("utf-8") != name]


def _get_open_book_line_counts():
    """-> the lines of each speaker of the open book, for the page. A damaged script must not close the voice library."""
    try:
        counts = _script_line_counts()
    except RecursionError as error:  # nested deeper than JSON can be read
        _warn_corrupted_json("script", SCRIPT_PATH, "using empty line counts", error)
        return {}
    damaged = _get_names_with_half_a_character(counts)
    if damaged:
        logger.warning("Leaving out %d speaker name(s) with half a character in the open script", len(damaged))
    return {name: count for name, count in counts.items() if name not in damaged}


def _get_saved_script_counts(script_path):
    """-> the lines of each speaker in a saved book. A script that cannot be read is an error, not a
    book without lines (#3744)."""
    if not os.path.isfile(script_path):
        raise AppError(404, "Saved script not found", key="error.voice.cast_script_missing")
    try:
        script = safe_load_json(script_path, max_depth=SCRIPT_MAX_JSON_DEPTH)
    except RecursionError:  # nested deeper than JSON can be read
        script = None
    counts = get_script_line_counts(script) if isinstance(script, list) else None
    if counts is None or _get_names_with_half_a_character(counts):
        file = os.path.basename(script_path)
        raise AppError(409, f"The saved script {file} is damaged or cannot be read. "
                            "Restore it from a backup, then try again.",
                       key="error.voice.cast_script_damaged", values={"file": file})
    return counts


def _get_library_token(lib, cast_name):
    """A revision of the voices that a cast review can choose from: the cast and the shared pool (#4744).

    `known_as` is left out. It changes no voice, and each apply adds the labels it remembers there."""
    pools = [{key: {**member, "known_as": None} if isinstance(member, dict) else member for key, member in pool.items()}
             for pool in (lib["casts"][cast_name].get("members", {}), lib["shared"])]
    return hashlib.sha256(json.dumps(pools, sort_keys=True).encode("ascii")).hexdigest()


def _get_book_match_token(counts, library_token):
    """Names all that a cast review shows of a saved book: its characters and the voices they can get."""
    return hashlib.sha256(json.dumps([sorted(counts), library_token]).encode("ascii")).hexdigest()


def _refuse_changed_review():
    raise AppError(409, "The cast or book changed. Reopen Apply cast before submitting these matches.",
                   key="safety.voice.cast_changed_apply")


def _apply_cast_to_saved_book(name, cast_name, mapping, book_tokens=None, library_token=None):
    script_path = os.path.join(SCRIPTS_DIR, f"{name}.json")
    with _lock_voice_library(VOICE_LIBRARY_PATH), \
            ensure_saved_book_state(os.path.dirname(SCRIPT_PATH), SCRIPTS_DIR), file_lock(script_path):
        lib = _get_cast_library(cast_name)
        chars = _get_saved_script_counts(script_path)
        current_token = _get_library_token(lib, cast_name)
        if library_token not in (None, current_token) or (
                book_tokens is not None and book_tokens.get(name) != _get_book_match_token(chars, current_token)):
            # Match skipped this book, or its characters or the voices are not the reviewed ones (#4227, #4744).
            _refuse_changed_review()
        book_id = _get_saved_book_id(name)
        return _apply_cast_to_config_file(
            os.path.join(SCRIPTS_DIR, f"{name}.voice_config.json"),
            lib, cast_name, mapping, chars=chars, book_id=book_id, require_members=True)


def _apply_cast_to_current_book(cast_name, mapping, book_token, library_token=None):
    with ensure_book_state(os.path.dirname(VOICE_CONFIG_PATH)), _lock_voice_library(VOICE_LIBRARY_PATH):
        snapshot = get_book_snapshot(os.path.dirname(VOICE_CONFIG_PATH), include_voices=False)
        if get_book_snapshot_token(snapshot) != book_token:
            raise HTTPException(status_code=409, detail="Active book changed; reopen Apply cast before saving")
        lib = _get_cast_library(cast_name)
        if library_token not in (None, _get_library_token(lib, cast_name)):
            _refuse_changed_review()
        # Member availability does not depend on existing voice assignments.
        # Keep an unmapped cast from rewriting or creating the active config.
        cast_voices, applied = _apply_cast_mapping(lib, cast_name, mapping, {}, book_id=snapshot["book_id"])
        if not applied:
            return [], [], {}
        speakers = _script_line_counts(SCRIPT_PATH)
        require_one_cast_voice_per_person(cast_voices, speakers)
        saved, notes, sources = {}, [], {}
        def transform(current):
            nonlocal applied, notes, saved
            saved = current
            _require_undamaged_voices(current, applied, VOICE_CONFIG_PATH)
            updated, applied = _apply_cast_mapping(
                lib, cast_name, mapping, current, book_id=snapshot["book_id"], speakers=speakers, sources=sources)
            notes = get_cast_apply_notes(current, updated, cast_voices, applied)
            return updated
        try:
            _apply_book_voice_update(transform, config_path=VOICE_CONFIG_PATH, keep_damaged=False)
        except InvalidVoiceConfigError:
            _refuse_damaged_voice_file(VOICE_CONFIG_PATH)
        except VoiceConfigTooLargeError:
            raise
        except (AttributeError, TypeError, ValueError) as error:
            if get_book_fault_response(error) is None:
                # The open book is saved as a whole, so damage on any character stops it.
                _require_undamaged_voices(saved, saved, VOICE_CONFIG_PATH)
            raise
        return applied, notes, sources


@router.get("/api/voice_library")
async def voice_library_get():
    """Return the full library plus the current book's characters with line counts."""
    return await asyncio.to_thread(_build_voice_library_response)


def _get_damaged_rows(damaged):
    """List damaged members under their name, so that the user can remove them (#3743)."""
    return [{"key": key, "name": name, "type": "damaged", "damaged": True} for key, name in sorted(damaged.items())]


def _build_voice_library_response():
    """Return the full library plus the current book's characters with line counts."""
    lib = _load_voice_library()
    counts = _get_open_book_line_counts()

    casts = []
    for cast_name, cast in sorted(lib["casts"].items()):
        members, damaged = get_library_pool(lib, cast_name)
        adapter_usage = get_cast_adapter_usage(lib, cast_name)
        casts.append({
            "name": cast_name,
            "member_count": len(members) + len(damaged),
            "members": [
                {"key": k, "name": m.get("name", k), "type": (m.get("config") or {}).get("type"),
                 "adapter_id": (m.get("config") or {}).get("adapter_id"),
                 "character_style": (m.get("config") or {}).get("character_style", ""),
                 "line_count": m.get("line_count", 0), "generic": bool(m.get("generic")),
                 "book_id": m.get("book_id"), "assignments": m.get("assignments", {}),
                 "known_as": add_known_label(m.get("known_as"), m.get("name", k))}
                for k, m in sorted(members.items())
            ] + _get_damaged_rows(damaged),
            "adapter_usage": adapter_usage,
            **({"damaged": True} if is_damaged_cast(cast) else {}),
        })

    members, damaged = get_library_pool(lib)
    shared = [
        {"key": k, "name": m.get("name", k), "type": (m.get("config") or {}).get("type"),
         "line_count": m.get("line_count", 0)}
        for k, m in sorted(members.items())
    ] + _get_damaged_rows(damaged)

    current_characters = [
        {"name": name, "line_count": counts[name]}
        for name in sorted(counts, key=lambda n: counts[n], reverse=True)
    ]

    return {"casts": casts, "shared": shared, "current_characters": current_characters,
            "active_book_id": get_active_book_id(), "major_line_threshold": CAST_MAJOR_LINE_THRESHOLD}


@router.post("/api/voice_library/casts")
async def voice_library_create_cast(request: CastCreateRequest):
    name = request.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Cast name is required.")
    if name == "__shared__":
        # Reserved sentinel: other endpoints treat this name as the global
        # shared pool, so a real cast by this name would be unaddressable.
        raise HTTPException(status_code=400, detail="'__shared__' is a reserved name.")
    created = True

    def create(lib):
        nonlocal created
        if name in lib["casts"]:
            if request.exist_ok:
                created = False
                return _NO_WRITE
            raise HTTPException(status_code=409, detail=f"Cast '{name}' already exists.")
        lib["casts"][name] = {"members": {}}

    await _mutate_voice_library_async(create)
    return {"status": "created" if created else "exists", "name": name}


@router.post("/api/voice_library/catalog_member")
async def voice_library_catalog_member(request: CatalogMemberRequest):
    return await asyncio.to_thread(save_catalog_member, request)


def save_catalog_member(request: CatalogMemberRequest):
    cast_name, name = request.cast.strip(), request.name.strip()
    if not cast_name or not name or cast_name == "__shared__":
        raise HTTPException(status_code=400, detail="A collection and member name are required.")
    voice = get_catalog_voice(DESIGNED_VOICES_DIR, request.voice_id)
    if voice is None:
        raise HTTPException(status_code=404, detail="Catalogue voice not found; refresh the library.")
    key = get_cast_member_key(name, voice['book_id'])

    def save(lib):
        if cast_name not in lib["casts"]:
            raise HTTPException(status_code=404, detail="Collection not found; create the cast first.")
        require_readable_cast(lib, cast_name)
        try:
            lifecycle = get_voice_lifecycle(get_casting_marks(get_casting_marks_path(VOICE_LIBRARY_PATH)), request.voice_id)
        except CastingMarksCorrupt as error:
            logger.warning("Casting marks are unreadable or corrupt", exc_info=error)
            raise AppError(
                get_casting_marks_error_status(error),
                "Casting marks are unreadable or corrupt. Check the server log and repair the marks file.",
                key="error.voice.casting_marks_corrupt",
            ) from error
        if lifecycle == "deleted":
            raise HTTPException(status_code=404, detail="Catalogue voice not found; refresh the library.")
        if lifecycle == "trashed":
            raise HTTPException(status_code=409, detail="This voice is in Trash; restore it before casting")
        config = get_voice_clone_config(voice, name)
        if config is None:
            raise HTTPException(status_code=409, detail="This voice has no preview audio to clone from.")
        members = lib["casts"][cast_name].setdefault("members", {})
        if get_stored_member_key(members, key) in members:
            raise HTTPException(status_code=409, detail="That member name is already in the collection; choose another name.")
        members[key] = _make_library_entry(name, config, 0, voice['book_id'])
        return {"cast": cast_name, "key": key, "name": name}

    with translate_voice_storage_errors(library=True):
        return _mutate_voice_library(save, companion_paths=(get_casting_marks_path(VOICE_LIBRARY_PATH),))


@router.post("/api/voice_library/favorites/{adapter_id}")
async def voice_library_toggle_favorite(adapter_id: str):
    """Star or unstar one adapter; suggestions prefer compatible favorites."""
    adapter_id = adapter_id.strip()
    if not adapter_id:
        raise HTTPException(status_code=400, detail="Adapter id is required.")

    def toggle(lib):
        try:
            stored = lib.get("favorites") or []
            identities = get_resolved_adapter_id_mapping(LORA_MODELS_DIR, [*stored, adapter_id])
            favorites = sorted({identities[name] for name in stored})
            current_id = identities[adapter_id]
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        if current_id in favorites:
            favorites.remove(current_id)
            starred = False
        else:
            favorites.append(current_id)
            starred = True
        lib["favorites"] = favorites
        return {"favorite": starred, "favorites": favorites}

    return await _mutate_voice_library_async(toggle)


@router.delete("/api/voice_library/casts/{cast}")
async def voice_library_delete_cast(cast: str):
    def delete(lib):
        if cast not in lib["casts"]:
            raise HTTPException(status_code=404, detail=f"Cast '{cast}' not found.")
        del lib["casts"][cast]

    await _mutate_voice_library_async(delete)
    return {"status": "deleted", "name": cast}


@router.delete("/api/voice_library/casts/{cast}/members/{key}")
async def voice_library_delete_member(cast: str, key: str):
    def delete(lib):
        if cast == "__shared__":
            pool = lib["shared"]
        else:
            if cast not in lib["casts"]:
                raise HTTPException(status_code=404, detail=f"Cast '{cast}' not found.")
            require_readable_cast(lib, cast)
            pool = lib["casts"][cast].setdefault("members", {})
        if key not in pool:
            raise HTTPException(status_code=404, detail=f"Member '{key}' not found.")
        del pool[key]

    await _mutate_voice_library_async(delete)
    return {"status": "deleted", "cast": cast, "key": key}


def _save_voice_library_sync(request):
    cast_name = request.cast.strip()
    shared_override = {_norm_name(n) for n in (request.shared or [])}
    cast_specific = {_norm_name(n) for n in (request.cast_specific or [])}

    def save(lib):
        try:
            voice_config = read_voice_config(VOICE_CONFIG_PATH)
        except InvalidVoiceConfigError as exc:
            raise VoiceConfigReadError("Voice config could not be decoded") from exc

        counts = _get_open_book_line_counts()
        book_id = get_active_book_id()
        if cast_name not in lib["casts"]:
            raise HTTPException(status_code=404, detail=f"Cast '{cast_name}' not found. Create it first.")
        require_readable_cast(lib, cast_name)
        saved = {"cast": [], "shared": []}
        for char in request.characters:
            _, config = get_voice_card_entry(voice_config, char, same_person_only=True)
            if not isinstance(config, dict) or not config:
                continue
            _require_versions_dict(char, config)
            try:
                key = get_cast_member_key(char, book_id)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            identity = get_cast_member_identity(key)
            is_shared = ((identity in SHARED_DEFAULT_NAMES or identity in shared_override)
                         and identity not in cast_specific)
            pool = (get_cast_storage_pool(lib, cast_name, char) if is_shared
                    else lib["casts"][cast_name].setdefault("members", {}))
            key = get_stored_member_key(pool, key)
            pool[key] = _make_library_entry(char, config, counts.get(char, 0), book_id,
                                            existing=pool.get(key))
            saved["shared" if is_shared else "cast"].append(char)
        return saved

    with ensure_book_state(os.path.dirname(VOICE_CONFIG_PATH)):
        saved = _mutate_voice_library(save, companion_paths=(SCRIPT_PATH, VOICE_CONFIG_PATH))
    return {"status": "saved", "cast": cast_name, "saved": saved}


@router.post("/api/voice_library/save")
async def voice_library_save(request: LibrarySaveRequest):
    """Save selected current-book characters into a cast (NARRATOR -> shared by default)."""
    with translate_book_storage_errors():
        return await asyncio.to_thread(_save_voice_library_sync, request)


@router.post("/api/voice_library/match")
async def voice_library_match(request: CastCreateRequest):
    """Fuzzy-match the current book's characters against a cast (+shared pool).
    Returns proposals for the user to confirm before applying. `name` = cast name."""
    with translate_book_storage_errors():
        return await asyncio.to_thread(_build_cast_match_response, request)


def _build_cast_match_response(request: CastCreateRequest):
    """Fuzzy-match the current book's characters against a cast (+shared pool).
    Returns proposals for the user to confirm before applying. `name` = cast name."""
    with ensure_book_state(os.path.dirname(VOICE_CONFIG_PATH)):
        snapshot = get_book_snapshot(os.path.dirname(VOICE_CONFIG_PATH), include_voices=False)
        cast_name = request.name.strip()
        lib = _get_cast_library(cast_name)
        pool = _cast_match_pool(lib, cast_name, snapshot["book_id"])
        counts = _get_open_book_line_counts()
        if not counts:
            raise HTTPException(status_code=400, detail="No characters in the current book. Generate a script first.")
        proposals = _build_match_proposals(counts, pool)
        warnings = _get_damaged_member_warnings(lib, cast_name)
        return {"cast": cast_name, "proposals": proposals, "choices": _get_cast_match_choices(pool), "warnings": warnings,
                "warning_items": get_note_items(warnings), "book_token": get_book_snapshot_token(snapshot),
                "library_token": _get_library_token(lib, cast_name)}


@router.post("/api/voice_library/match_bulk")
async def voice_library_match_bulk(request: CastMatchBulkRequest):
    """Fuzzy-match the union of characters across several saved books against a
    cast (+shared pool). Same proposal shape as /api/voice_library/match, but
    `line_count` is the sum across all selected books."""
    with translate_book_storage_errors():
        return await asyncio.to_thread(_build_bulk_cast_match_response, request)


def _build_bulk_cast_match_response(request: CastMatchBulkRequest):
    """Fuzzy-match the union of characters across several saved books against a
    cast (+shared pool). Same proposal shape as /api/voice_library/match, but
    `line_count` is the sum across all selected books."""
    cast_name = request.name.strip()
    lib = _get_cast_library(cast_name)

    library_token = _get_library_token(lib, cast_name)
    pool = _cast_match_pool(lib, cast_name, include_all_generic=True)

    def _collect_counts():
        """-> (the lines of each speaker, a token for each book that was read, why each other book was not)."""
        counts, book_tokens, left_out = {}, {}, []
        for name in dict.fromkeys(request.script_names):
            try:
                if not _is_safe_saved_script_name(name):
                    raise AppError(400, "Its file name has characters that a cast cannot use. Rename its files in the "
                                        "scripts folder.", key="error.voice.cast_book_file_name")
                book = _get_saved_script_counts(os.path.join(SCRIPTS_DIR, f"{name}.json"))
            except HTTPException as error:
                # One book never stops the others (#3747).
                left_out.append(CastNote("voice.cast.note.book_left_out", book=name, reason=error))
                continue
            book_tokens[name] = _get_book_match_token(book, library_token)
            for char, n in book.items():
                counts[char] = counts.get(char, 0) + n
        return counts, book_tokens, left_out

    # The complete response, including matching, runs in the route's worker.
    with ensure_saved_book_state(os.path.dirname(SCRIPT_PATH), SCRIPTS_DIR):
        counts, book_tokens, left_out = _collect_counts()

    if not counts:
        raise HTTPException(status_code=400, detail=" ".join(["No characters found in the selected books.", *left_out]))

    proposals = _build_match_proposals(counts, pool)
    warnings = left_out + _get_damaged_member_warnings(lib, cast_name)

    return {"cast": cast_name, "proposals": proposals, "choices": _get_cast_match_choices(pool),
            "book_count": len(book_tokens), "book_tokens": book_tokens, "library_token": library_token,
            "warnings": warnings, "warning_items": get_note_items(warnings)}


def get_cast_label_persistence_warning(cast_name: str) -> CastNote:
    """Explain the secondary failure without undoing a committed assignment."""
    return CastNote("voice.cast.note.labels_busy", cast=cast_name)


def _remember_labels_with_warning(cast_name, mapping, applied, sources=None):
    """A label write cannot undo an assignment that has already committed.

    Every failure is a warning, or the answer would hide which books changed (#3719)."""
    if not applied:
        return []
    try:
        with translate_library_storage_errors("record the applied cast labels"):
            if sources is None:
                _remember_applied_labels(cast_name, mapping, applied)
            else:
                _remember_applied_labels(cast_name, mapping, applied, sources)
    except HTTPException as error:
        key = getattr(error, "message_key", None)
        if key == "error.voice.library_busy":
            return [get_cast_label_persistence_warning(cast_name)]
        # The library helper already logs both busy and unavailable errors.
        if key != "error.voice.library_unavailable":
            logger.warning("Applied cast '%s' but could not record the labels: %s", cast_name, error.detail)
        return [CastNote("voice.cast.note.labels_failed", cast=cast_name, reason=error)]
    except Exception:
        logger.exception("Applied cast '%s' but could not record the labels", cast_name)
        return [CastNote("voice.cast.note.labels_failed_log", cast=cast_name)]
    return []


@router.post("/api/voice_library/apply")
async def voice_library_apply(request: LibraryApplyRequest):
    """Apply confirmed cast members onto the current voice_config by the given mapping."""
    cast_name = request.cast.strip()

    # Offload to a worker thread so file_lock's wait loop can't block the event loop.
    # Hold the lock across the read-modify-write so this can't race a batch
    # review's concurrent speaker-rename remap of the same file.
    with translate_book_storage_errors():
        applied, notes, sources = await asyncio.to_thread(
            _apply_cast_to_current_book, cast_name, request.mapping, request.book_token, request.library_token)
    warnings = notes + await asyncio.to_thread(
        _remember_labels_with_warning, cast_name, request.mapping, applied, sources)

    return {"status": "applied", "cast": cast_name, "applied": applied, "count": len(applied),
            "warnings": warnings, "warning_items": get_note_items(warnings)}


@contextlib.contextmanager
def _translate_unexpected_book_error(name):
    """Keep one book's failure in its own row, so the answer still lists every book (#3719)."""
    try:
        yield
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Could not apply a cast to saved book '%s'", name)
        raise AppError(500, "An unexpected error stopped the cast for this book. Check the server log and the "
                            "voices of this book, then try again.", key="error.voice.cast_book_failed") from error


@router.post("/api/voice_library/apply_bulk")
async def voice_library_apply_bulk(request: LibraryApplyBulkRequest):
    """Apply confirmed cast members onto several saved books' voice_config.json
    files at once. Each book only receives entries for characters that actually
    appear in that book."""
    cast_name = request.cast.strip()

    def _apply_all():
        # Preserve the existing request-level error for an initially absent cast.
        with _lock_voice_library(VOICE_LIBRARY_PATH):
            _get_cast_library(cast_name)
        results: list[dict[str, Any]] = []
        sources_by_char: dict[str, set[str]] = {}
        storage_error: AppError | None = None
        seen = set()
        for name in request.script_names:
            if not _is_safe_saved_script_name(name) or name in seen:
                error = "Duplicate script name" if name in seen else "Invalid script name"
                results.append({"name": name, "applied": [], "count": 0, "error": error})
                continue
            seen.add(name)
            try:
                with _translate_unexpected_book_error(name), translate_book_storage_errors():
                    applied, notes, book_sources = _apply_cast_to_saved_book(
                        name, cast_name, request.mapping, request.book_tokens, request.library_token)
            except HTTPException as error:
                result: dict[str, Any] = {"name": name, "applied": [], "count": 0, "error": error.detail}
                is_own = getattr(error, "message_key", None) in BOOK_VOICE_REFUSALS
                if isinstance(error, AppError) and (is_own or get_book_fault_response(error.__cause__) is not None):
                    result.update(status_code=error.status_code, message_key=error.message_key)
                    if error.message_values:
                        result["message_values"] = error.message_values
                    if not is_own:
                        storage_error = error
                results.append(result)
                continue

            for char in applied:
                if char in book_sources:
                    sources_by_char.setdefault(char, set()).add(book_sources[char])
            results.append({"name": name, "applied": applied, "count": len(applied),
                            **({"warnings": notes} if notes else {})})
        applied_union = sorted({c for r in results for c in r["applied"]})
        # A uniform storage failure can be retried as one request. Keep mixed outcomes per book.
        if storage_error and all(
                r.get("message_key") == storage_error.message_key and r["error"] == storage_error.detail
                for r in results):
            raise storage_error
        sources = {
            char: next(iter(pools))
            for char, pools in sources_by_char.items()
            if len(pools) == 1
        }
        warnings = _remember_labels_with_warning(cast_name, request.mapping, applied_union, sources)
        if warnings:
            results = [{**result, "warnings": result.get("warnings", []) + warnings} if result["applied"] else result
                       for result in results]
        return results

    # Offload the per-book locking/read/write loop to a worker thread so
    # applying a cast to a long series doesn't block the event loop.
    results = await asyncio.to_thread(_apply_all)
    warnings = list(dict.fromkeys(warning for result in results for warning in result.get("warnings", [])))

    return {"cast": cast_name,
            "results": [{**result, "warning_items": get_note_items(result["warnings"])} if "warnings" in result else result
                        for result in results],
            "warnings": warnings, "warning_items": get_note_items(warnings)}


# ---- The old voice after a rebuilt cast renames or separates a character (#3777) ----

# Why the builder separated a row: its reasons in `dropped_aliases` that connect two real labels of the book.
_SEPARATED_REASONS = _SEPARATED_DROP_REASONS
_DISPUTED_REASON = "more than one character claims it"
_VALID_PROVENANCE_LABEL_KINDS = frozenset({"name", "description", "closed", "unclear"})


def _get_offer_spelling(label):
    """Compare spellings without losing accents, punctuation or word boundaries."""
    return normalize("NFC", get_case_folded(get_normalized_speaker_label(label)))


def _get_offer_key_lookup(groups, built_groups):
    """Use the usual identity key unless it points to several rows in either cast.

    A split key needs a spelling as well. Keep punctuation and word boundaries. If the cast itself contains two
    spellings that normalize alike, only their exact editor spellings tell them apart.
    """
    split, exact = set(), set()
    for cast in (groups, built_groups):
        seen = {}
        for index, group in enumerate(cast):
            for label in group:
                key = get_speaker_identity_key(label)
                if seen.setdefault(key, index) != index:
                    split.add(key)

    if split:
        for cast in (groups, built_groups):
            forms = {}
            for group in cast:
                for label in group:
                    if get_speaker_identity_key(label) in split:
                        form = _get_offer_spelling(label)
                        if forms.setdefault(form, label) != label:
                            exact.add(form)

    def get_key(label):
        spelling = remove_silent_word_characters(label.strip().upper())
        key = get_speaker_identity_key(spelling)
        if key not in split:
            return key, None
        form = _get_offer_spelling(spelling)
        return key, spelling if form in exact else form

    return get_key


def _is_description(label):
    """If a label is one such as A MAN IN THE YARD. A label without an article, such as OLD MAN or WILL, can be a name."""
    text = _get_offer_spelling(label)
    return re.match(r"the \S|an? (\d|\w[^\s.'\u2019]|\w\.\w)", text) is not None  # A J RAFFLES and A O'BRIEN have no article.


def _get_labels_with_a_new_owner(rows, built_rows, descriptions, unclear, speaking_keys, *, explicit_names=frozenset()):
    """The separated labels the user gave to somebody after the build. Without the original rows the builder
    could have placed the label there, so keep the earlier offers."""
    if not built_rows:
        return set()
    built = {key: index for index, row in enumerate(built_rows) for key in row}
    now = {key for row in rows for key in row}
    unnamed = descriptions | unclear | {
        key for row in built_rows for key, label in row.items()
        if key not in explicit_names and _is_description(label)
    }
    has_new_row = any(built.keys().isdisjoint(row) for row in rows)  # MABEL can be there with a new name.

    def is_as_built(key, new):
        old = built_rows[built[key]].keys() if key in built else {key}
        people, added, main_name = old - descriptions, new.keys() - old, next(iter(new))
        still_there, speaking = people.intersection(new), speaking_keys & added
        if still_there - unnamed:  # The label is still with HARRY.
            return True

        def is_here(index):
            """If the character with this row in the build came to the label. A name of hers with lines is enough, and so is a
            clear name beside another name with lines. Without lines, THE COOK can go to OLD MAN without MABEL. So her main name
            must come, or each name that is left of her, if no row can be hers with a new name. If only descriptions of her
            came, both must be true, or one of them must also be the main name now."""
            saved = built_rows[index]
            came = saved.keys() & new.keys()
            canonical, clear = next(iter(saved)), came - unnamed
            main = canonical in came
            whole = saved.keys() & now <= new.keys() and (main or not has_new_row)
            # Two descriptions such as THE FIANCÉE and THE FIANCEE can merge under either spelling.
            if whole and canonical not in now and (
                    canonical in descriptions or (canonical not in explicit_names and _is_description(saved[canonical]))):
                if any(get_person_key(label) == get_person_key(saved[canonical]) for label in new.values()):
                    return True
            return ((speaking and (clear or came & speaking)) or (main and whole)
                    or ((main or whole) and (clear or main_name in came)))
        is_known = any(map(is_here, {built[name] for name in added if name in built}))
        # OTTO has lines, but alone he can be the name of OLD MAN, or of THE BAKER in the same row.
        if not is_known and (still_there or not speaking):
            return True
        # MISS MABEL beside MABEL is no new name of HAL while HARRY, his clear name, is still in a row (#4757, #4816).
        if is_known and not now.isdisjoint(people - unnamed or people - {key}):
            return False
        # OTTO can also be the new name of HARRY. If he has no lines, he is one more alias of MABEL when she has lines or her name
        # is the main name of the row.
        return not people <= now and any(name not in built for name in speaking or added & {main_name} or added)

    separated = descriptions | unclear
    return {key for row in rows for key in row if key in separated and not is_as_built(key, row)}


def _get_connected_names(document, speakers):
    """Return the card lookup and the old names each speaker can use. All speakers in a row share its links.

    A renamed character has its old name among its aliases. Only some reasons in dropped_aliases mean the builder
    separated a row. Once the user assigns a separated name, its record no longer offers that voice to previous owners,
    or the voices of those owners to the new one.
    """
    groups = get_cast_from_data(document)["alias_groups"]
    provenance = document.get("provenance") if isinstance(document, dict) else None
    provenance = provenance if isinstance(provenance, dict) else {}
    try:
        built_groups = get_cast_from_data(provenance.get("built_cast"))["alias_groups"]
    except (TypeError, ValueError):
        built_groups = []
    get_key = _get_offer_key_lookup(groups, built_groups)
    rows = [{get_key(label): label for label in group} for group in groups]
    built_rows = [{get_key(label): label for label in group} for group in built_groups]
    speaker_keys = {speaker: get_key(speaker) for speaker in speakers}
    listed = {key for row in rows for key in row}

    def get_records(field):
        items = provenance.get(field)
        return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
    disputed = [item.get("key") for item in get_records("contested_aliases")]
    disputes, separations = [], []
    descriptions, unclear, explicit_names, legacy_names = set(), set(), set(), set()
    for item in get_records("dropped_aliases"):
        labels, reason = (item.get("alias"), item.get("name")), item.get("reason")
        if all(isinstance(label, str) and label.strip() for label in labels):
            one, other = map(get_key, labels)
            if reason in _SEPARATED_REASONS:
                separations.append((one, other))
                alias_kind = item.get("alias_kind")
                name_kind = item.get("name_kind")
                if isinstance(alias_kind, str) and alias_kind in _VALID_PROVENANCE_LABEL_KINDS:
                    if alias_kind in ("description", "closed"):
                        descriptions.add(one)
                    elif alias_kind == "unclear":
                        unclear.add(one)
                    else:
                        explicit_names.add(one)
                else:
                    if _is_description(labels[0]):
                        descriptions.add(one)
                    if reason in (_SHARED_DESCRIPTION_REASON, _DISPUTED_DESCRIPTION_OWN_ROW_REASON):
                        unclear.add(one)
                if isinstance(name_kind, str) and name_kind in _VALID_PROVENANCE_LABEL_KINDS:
                    if name_kind in ("description", "closed"):
                        descriptions.add(other)
                    elif name_kind == "unclear":
                        unclear.add(other)
                    else:
                        explicit_names.add(other)
                else:
                    if _is_description(labels[1]):
                        descriptions.add(other)
                    elif reason == _SHARED_DESCRIPTION_REASON:
                        if _is_legacy_unclear_description(labels[1]):
                            unclear.add(other)
                        else:
                            legacy_names.add(other)
                    elif reason == _DESCRIPTION_JOIN_REASON:
                        unclear.add(other)
            # The roster can assign a label after the builder recorded its dispute.
            elif reason == _DISPUTED_REASON and one[0] in disputed and one not in listed:
                disputes.append((one, other))

    descriptions -= explicit_names
    names = explicit_names | legacy_names

    # THE FIANCÉE and THE FIANCEE can name one separated card. Keep word boundaries, punctuation and row ownership.
    description_cards = {get_person_key(form) for _, form in descriptions if form is not None}

    def get_card_key(key):
        folded, form = key
        if form is not None and get_person_key(form) in description_cards:
            return folded, get_person_key(form)
        return key

    descriptions.update(key for row in (*rows, *built_rows) for key in row if get_card_key(key) != key)
    owned = _get_labels_with_a_new_owner(
        rows, built_rows, descriptions, unclear - names, set(speaker_keys.values()), explicit_names=explicit_names)
    connected = {}
    for row in rows:
        links = {get_card_key(key) for key in row}
        for key in row:
            connected[key] = links
    for pairs, moved in ((disputes, set()), (separations, owned)):
        closed = {get_card_key(key) for key in moved}
        for one, other in pairs:
            for here, there in ((one, other), (other, one)):
                target = get_card_key(there)
                if here not in moved and target not in closed:
                    connected.setdefault(here, set()).add(target)

    def get_voice_key(name):
        return get_card_key(get_key(name))

    listed_voice_keys = {get_card_key(key) for key in listed}
    row_labels = {}
    for row in rows:
        labels = tuple(row.values())
        for row_key in row:
            row_labels[row_key] = labels
    speaker_labels = {speaker: row_labels.get(key, ()) for speaker, key in speaker_keys.items()}
    return get_voice_key, {speaker: connected.get(key, ()) for speaker, key in speaker_keys.items()}, listed_voice_keys, speaker_labels


_REPAIR_SOURCE_ENCODINGS = (
    "cp1250", "iso8859_2", "cp1251", "koi8_r",
    "utf-8", "cp932", "euc_jp", "gb18030", "big5",
)
_REPAIR_MISREAD_ENCODINGS = ("cp1252", "latin-1")


def _normalize_repair_label(label):
    """Normalize whitespace, silent characters, case, and NFC without stripping diacritics."""
    return normalize("NFC", remove_silent_word_characters(get_normalized_speaker_label(label)).upper())


def _get_misread_spellings(char, source_encoding, misread_encoding, is_last):
    """How ``char`` can look in either case after the wrong decoding, longest spelling first."""
    spellings = set()
    for variant in (char.lower(), char.upper()):
        try:
            decoded = variant.encode(source_encoding).decode(misread_encoding)
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        garbled = normalize("NFC", remove_silent_word_characters(decoded).upper()).replace("\u00a0", " ")
        spellings.add(garbled.rstrip(" ") if is_last else garbled)
    return tuple(sorted(spellings - {""}, key=len, reverse=True))


def _get_misread_forms(label):
    """Return the normalized ``label`` and, for each wrong legacy decoding, the spellings of each character (#4789).

    An ASCII label has no forms, because these encodings all agree on ASCII."""
    target = _normalize_repair_label(label)
    forms = {}
    if not target.isascii():
        last = len(target) - 1
        for source_encoding, misread_encoding in itertools.product(_REPAIR_SOURCE_ENCODINGS, _REPAIR_MISREAD_ENCODINGS):
            form = []
            for index, char in enumerate(target):
                spellings = (char,) if char.isascii() else _get_misread_spellings(
                    char, source_encoding, misread_encoding, index == last)
                if not spellings:
                    break
                form.append(spellings)
            else:
                forms[tuple(form)] = None
    return target, tuple(forms)


def _is_misread_form(old_label, form):
    pos = 0
    for spellings in form:
        matched = next((spelling for spelling in spellings if old_label.startswith(spelling, pos)), None)
        if matched is None:
            return False
        pos += len(matched)
    return pos == len(old_label)


def _get_speakers_with_misread_name(name, speaker_labels, row_forms):
    """The speakers whose name or alias turns into the old ``name`` when the book is decoded wrongly.

    ``row_forms`` maps ``id(labels)`` to the forms of each row once, because all speakers of a row
    share the same ``labels`` tuple (#4753, #4816)."""
    old_label = _normalize_repair_label(name)
    if old_label.isascii():
        return []
    matched = {labels_id for labels_id, row in row_forms.items() if any(
        old_label != target and any(_is_misread_form(old_label, form) for form in forms) for target, forms in row)}
    if not matched:
        return []
    return [speaker for speaker, labels in speaker_labels.items() if id(labels) in matched]


def _has_voice(name, card):
    """Whether somebody chose a voice or a persona for this card. The page saves a first preset for everybody."""
    return isinstance(card, dict) and (voice_is_set(card) or _has_own_voice(name, card))


def get_earlier_voices(document, voices, speakers):
    """-> [{"name": an old name with a voice, "speakers": who could get it}], from the cast list of the open book.

    An offer needs a character without a voice, and an old name that has a voice and no lines. If one of the
    characters has the old voice already, there is no offer: the voice belongs to one of them."""
    get_voice_key, connected, listed_voice_keys, speaker_labels = _get_connected_names(document, speakers)
    cards = {speaker: get_voice_card_entry(voices, speaker, same_person_only=True) for speaker in speakers}
    in_use = {get_voice_key(name) for speaker in speakers for name in (
        speaker, get_speaking_name(speaker, voices)) if name}
    offers, row_forms = [], None
    for name, card in voices.items():
        key = get_voice_key(name)
        if key in in_use or _is_damaged_voice(name, card) or not _has_voice(name, card) or get_voice_alias(card):
            continue
        related = [speaker for speaker in speakers if key in connected[speaker]]
        if not related and key not in listed_voice_keys:
            # A long cast has thousands of labels, so read each one once and not once for every old voice.
            if row_forms is None:
                unique_rows = {id(labels): labels for labels in speaker_labels.values()}
                row_forms = {
                    labels_id: [_get_misread_forms(label) for label in labels]
                    for labels_id, labels in unique_rows.items()
                }
            related = _get_speakers_with_misread_name(name, speaker_labels, row_forms)
        waiting = [speaker for speaker in related if not _has_voice(*cards[speaker])
                   and not _is_damaged_voice(speaker, cards[speaker][1])]
        if waiting and not any(isinstance(cards[speaker][1], dict) and is_same_voice(cards[speaker][1], card)
                               for speaker in related if speaker not in waiting):
            offers.append({"name": name, "speakers": waiting})
    return offers


def _get_open_book_cast_path(root, snapshot):
    source = snapshot["identity"].get("input_file_path")
    if isinstance(source, str) and os.path.isfile(source):
        try:
            return get_cast_list_path(source, root)
        except OSError:
            return None
    return None


def _get_earlier_voices_answer(snapshot, voices, cast_path):
    """Build the offers and bind the approval to the cast and the offered voice cards."""
    document, offers = None, []
    if cast_path and os.path.isfile(cast_path):
        counts = _get_open_book_line_counts()
        try:
            document = safe_load_json(cast_path, raise_on_recursion=True, max_depth=SCRIPT_MAX_JSON_DEPTH)
            offers = get_earlier_voices(document, voices, sorted(counts, key=counts.__getitem__, reverse=True))
        except (ValueError, RecursionError) as error:
            logger.warning("No old voice is offered, because the cast list cannot be read: %s", type(error).__name__)
    revisions = [get_voice_config_revision(voices[offer["name"]]) for offer in offers]
    identity = [get_book_snapshot_token(snapshot), cast_path, document, offers, revisions]
    token = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()
    return {"book_token": token, "offers": [
        {**offer, "persona": str(voices[offer["name"]].get("description") or "").strip()} for offer in offers]}


def _build_earlier_voices_response():
    root = os.path.dirname(VOICE_CONFIG_PATH)
    with ensure_book_state(root):
        snapshot = get_book_snapshot(root, allow_missing_script=True)
        return _get_earlier_voices_answer(snapshot, snapshot["voices"], _get_open_book_cast_path(root, snapshot))


@router.get("/api/voice_library/earlier_voices")
async def voice_library_earlier_voices():
    """List the voices of old names that a rebuilt cast list renamed or separated, and who could get each one.

    The app assigns nothing by itself. The user gives a voice to one character with the apply route."""
    with translate_book_storage_errors():
        return await asyncio.to_thread(_build_earlier_voices_response)


def _apply_earlier_voice(request: EarlierVoiceRequest):
    root = os.path.dirname(VOICE_CONFIG_PATH)

    def refuse():
        raise AppError(409, "This voice is no longer on offer, because the book, its voices or its cast list changed. "
                            "Reload the Voices tab, then choose again.", key="error.voice.earlier_voice_changed")

    with ensure_book_state(root):
        snapshot = get_book_snapshot(root, allow_missing_script=True)
        cast_path = _get_open_book_cast_path(root, snapshot)
        if not cast_path or not os.path.isfile(cast_path):
            refuse()

        def transform(current):
            answer = _get_earlier_voices_answer(snapshot, current, cast_path)
            if request.book_token != answer["book_token"] or not any(
                    offer["name"] == request.name and request.speaker in offer["speakers"] for offer in answer["offers"]):
                refuse()
            # A cast of one: the character keeps its own states, voice changes and saved voices, as with any cast.
            library = {"casts": {"": {"members": {request.name: {"config": current[request.name]}}}}}
            return _apply_cast_mapping(library, "", {request.speaker: request.name}, current)[0]
        with file_lock(cast_path, timeout=0.25):
            _apply_book_voice_update(transform, config_path=VOICE_CONFIG_PATH)
    return {"status": "applied", "name": request.name, "speaker": request.speaker}


@router.post("/api/voice_library/earlier_voices/apply")
async def voice_library_apply_earlier_voice(request: EarlierVoiceRequest):
    """Copy the voice and persona of an old name to one character. The card of the old name stays."""
    with translate_book_storage_errors():
        return await asyncio.to_thread(_apply_earlier_voice, request)
