from book_state_transaction import ensure_saved_book_state
import asyncio
import contextlib
import copy
import difflib
import logging
import os
from typing import Dict, List, Optional, Tuple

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
    add_known_label,
    get_active_book_id,
    get_cast_adapter_usage,
    get_cast_member_identity,
    get_cast_member_key,
    get_cast_storage_pool,
    get_stored_member_key,
    get_member_labels,
    get_trait_assignment_metadata,
)
from voice_manifest import get_resolved_adapter_id_mapping
from casting_catalog import (CastingMarksCorrupt, get_casting_marks, get_casting_marks_path,
                            get_catalog_voice, get_voice_clone_config, get_voice_lifecycle)
from voice_collisions import require_one_cast_voice_per_person
from voice_config_store import InvalidVoiceConfigError, VoiceConfigReadError, read_voice_config
from voice_storage import (_lock_voice_library, translate_library_storage_errors,
                           translate_book_storage_errors, translate_voice_storage_errors)
from routers.voices import _apply_book_voice_update, _refuse_reserved_delivery_version, _voice_asset_summary
from delivery_clips import is_delivery_version_id
from book_state_transaction import (ensure_book_state, get_book_fault_response,
                                    get_book_snapshot, get_book_snapshot_token)
from utils import atomic_json_write, file_lock, is_generic_speaker, safe_load_json, secure_filename


logger = logging.getLogger("AlexandriaUI")
router = APIRouter()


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
    cast: str
    mapping: Dict[str, str]                   # current character name -> library member key to apply

class CastMatchBulkRequest(BaseModel):
    name: str                                 # cast name
    script_names: List[str]                   # saved scripts to union-match against the cast


class CatalogMemberRequest(BaseModel):
    cast: str = Field(min_length=1, max_length=200)
    voice_id: str = Field(min_length=1, max_length=400)
    name: str = Field(min_length=1, max_length=200)


class LibraryApplyBulkRequest(BaseModel):
    cast: str
    mapping: Dict[str, str]                   # character name -> library member key
    script_names: List[str]                   # saved scripts to apply the mapping to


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
    aliases = safe_load_json(CHARACTER_ALIASES_PATH, default={})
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
    pool = {}
    for k, m in lib["shared"].items():
        pool[k] = candidate(k, m, "shared")
    for k, m in lib["casts"][cast_name].get("members", {}).items():
        if m.get("generic") and not include_all_generic and m.get("book_id") != book_id:
            continue
        if is_generic_speaker(m.get("name", k)) and not m.get("book_id"):
            continue  # legacy ambiguous generic entry
        for shared_key in [s for s in pool if pool[s]["source"] == "shared"
                           and get_cast_member_identity(s) == get_cast_member_identity(k)]:
            del pool[shared_key]
        pool[k] = candidate(k, m, "cast")
    return pool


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
                             applied: List[str]) -> None:
    """Record each applied character label on its library member (`known_as`)
    so a renamed character matches by identity in the next book. One library
    transaction; skips generic labels and members that no longer exist."""
    wanted = {char: mapping[char] for char in applied if char in mapping}
    if not wanted:
        return
    def remember(lib):
        for char, key in wanted.items():
            entry = (lib["casts"].get(cast_name, {}).get("members", {}).get(key)
                     or lib["shared"].get(key))
            if not entry or entry.get("generic") or is_generic_speaker(char):
                continue
            labels = add_known_label(entry.get("known_as"), entry.get("name", ""))
            entry["known_as"] = add_known_label(labels, char)
    _mutate_voice_library(remember)


def _apply_cast_mapping(lib: dict, cast_name: str, mapping: Dict[str, str],
                         current_config: dict, chars: Optional[dict] = None,
                         book_id: Optional[str] = None) -> Tuple[dict, List[str]]:
    """Apply a confirmed character -> library member mapping onto a voice_config
    dict, returning a new dict (current_config is not mutated) along with the
    list of characters that were actually applied.

    If `chars` is given (the per-speaker line counts of a specific book), only
    characters present in it are considered — used by the bulk endpoint so a
    book only receives entries for characters that actually appear in it."""
    def resolve_entry(key):
        # cast members win over shared on collision
        cast_entry = lib["casts"][cast_name].get("members", {}).get(key)
        if cast_entry is not None:
            return cast_entry
        return lib["shared"].get(key)

    result_config = dict(current_config)
    applied = []
    for char, key in mapping.items():
        if chars is not None and char not in chars:
            continue
        if book_id and is_generic_speaker(char):
            scoped_key = get_cast_member_key(char, book_id)
            if resolve_entry(scoped_key):
                key = scoped_key
        entry = resolve_entry(key)
        if not entry:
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
        if any(is_delivery_version_id(version_id) for version_id in cfg.get("versions") or {}):
            # Only a hand-edited library reaches this; version saves refuse it too.
            _refuse_reserved_delivery_version()
        # Preserve the current character's book-specific parts: its alias,
        # ready flag, character-state versions, voice/style timelines and
        # delivery-clip lines.
        current = result_config.get(char) if isinstance(result_config.get(char), dict) else {}
        if current.get("alias_of"):
            cfg["alias_of"] = current["alias_of"]
        if current.get("ready"):
            cfg["ready"] = True
        if "style_timeline" in current:
            cfg["style_timeline"] = copy.deepcopy(current["style_timeline"])
        if "delivery_lines" in current:
            cfg["delivery_lines"] = copy.deepcopy(current["delivery_lines"])
        own_states = {key: value for key, value in (current.get("versions") or {}).items()
                      if isinstance(value, dict) and "persona_state" in value}
        if own_states:
            cfg["versions"] = {**(cfg.get("versions") or {}), **own_states}
        if current.get("version_timeline"):
            kept = [point for point in current["version_timeline"]
                    if point.get("version_id") is None or point.get("version_id") in (cfg.get("versions") or {})]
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
        result_config[char] = cfg
        applied.append(char)
    return result_config, applied


def _apply_cast_to_config_file(config_path: str, lib: dict, cast_name: str,
                                mapping: Dict[str, str], chars: Optional[dict] = None,
                                book_id: Optional[str] = None,
                                require_members: bool = False) -> List[str]:
    """Load a voice_config.json (if present), apply the cast mapping under a file
    lock, write it back atomically if anything changed, and return the list of
    characters that were applied.

    The route translates lock timeouts and full disks after the locks unwind.
    """
    with file_lock(config_path):
        current_config = safe_load_json(config_path, default={})

        current_config, applied = _apply_cast_mapping(
            lib, cast_name, mapping, current_config, chars=chars, book_id=book_id)

        if require_members:
            missing = sorted(char for char in mapping
                             if (chars is None or char in chars) and char not in applied)
            if missing:
                raise HTTPException(status_code=409, detail=(
                    "Mapped cast members are unavailable for: " + ", ".join(missing)))

        cast_voices, _ = _apply_cast_mapping(lib, cast_name, mapping, {}, chars=chars, book_id=book_id)
        require_one_cast_voice_per_person(cast_voices, chars or ())
        if applied:
            atomic_json_write(current_config, config_path, allow_nonatomic_fallback=False)
    return applied


def _get_cast_library(cast_name):
    """Read a cast; mutation callers hold the library lock until publication."""
    lib = _load_voice_library()
    if cast_name not in lib["casts"]:
        raise HTTPException(status_code=404, detail=f"Cast '{cast_name}' not found.")
    return lib


def _is_safe_saved_script_name(name):
    return bool(name) and secure_filename(name) == name


def _apply_cast_to_saved_book(name, cast_name, mapping):
    script_path = os.path.join(SCRIPTS_DIR, f"{name}.json")
    with _lock_voice_library(VOICE_LIBRARY_PATH), \
            ensure_saved_book_state(os.path.dirname(SCRIPT_PATH), SCRIPTS_DIR), file_lock(script_path):
        lib = _get_cast_library(cast_name)
        if not os.path.isfile(script_path):
            raise HTTPException(status_code=404, detail="Saved script not found")
        book_id = _get_saved_book_id(name)
        chars = _script_line_counts(script_path)
        return _apply_cast_to_config_file(
            os.path.join(SCRIPTS_DIR, f"{name}.voice_config.json"),
            lib, cast_name, mapping, chars=chars, book_id=book_id, require_members=True)


def _apply_cast_to_current_book(cast_name, mapping, book_token):
    with ensure_book_state(os.path.dirname(VOICE_CONFIG_PATH)), _lock_voice_library(VOICE_LIBRARY_PATH):
        snapshot = get_book_snapshot(os.path.dirname(VOICE_CONFIG_PATH), include_voices=False)
        if get_book_snapshot_token(snapshot) != book_token:
            raise HTTPException(status_code=409, detail="Active book changed; reopen Apply cast before saving")
        lib = _get_cast_library(cast_name)
        # Member availability does not depend on existing voice assignments.
        # Keep an unmapped cast from rewriting or creating the active config.
        cast_voices, applied = _apply_cast_mapping(lib, cast_name, mapping, {}, book_id=snapshot["book_id"])
        if not applied:
            return []
        require_one_cast_voice_per_person(cast_voices, _script_line_counts(SCRIPT_PATH))
        def transform(current):
            nonlocal applied
            updated, applied = _apply_cast_mapping(
                lib, cast_name, mapping, current, book_id=snapshot["book_id"])
            return updated
        _apply_book_voice_update(transform, config_path=VOICE_CONFIG_PATH)
        return applied


@router.get("/api/voice_library")
async def voice_library_get():
    """Return the full library plus the current book's characters with line counts."""
    return await asyncio.to_thread(_build_voice_library_response)


def _build_voice_library_response():
    """Return the full library plus the current book's characters with line counts."""
    lib = _load_voice_library()
    counts = _script_line_counts()

    casts = []
    for cast_name, cast in sorted(lib["casts"].items()):
        members = cast.get("members", {})
        adapter_usage = get_cast_adapter_usage(lib, cast_name)
        casts.append({
            "name": cast_name,
            "member_count": len(members),
            "members": [
                {"key": k, "name": m.get("name", k), "type": (m.get("config") or {}).get("type"),
                 "adapter_id": (m.get("config") or {}).get("adapter_id"),
                 "character_style": (m.get("config") or {}).get("character_style", ""),
                 "line_count": m.get("line_count", 0), "generic": bool(m.get("generic")),
                 "book_id": m.get("book_id"), "assignments": m.get("assignments", {}),
                 "known_as": add_known_label(m.get("known_as"), m.get("name", k))}
                for k, m in sorted(members.items())
            ],
            "adapter_usage": adapter_usage,
        })

    shared = [
        {"key": k, "name": m.get("name", k), "type": (m.get("config") or {}).get("type"),
         "line_count": m.get("line_count", 0)}
        for k, m in sorted(lib["shared"].items())
    ]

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
        try:
            lifecycle = get_voice_lifecycle(get_casting_marks(get_casting_marks_path(VOICE_LIBRARY_PATH)), request.voice_id)
        except CastingMarksCorrupt as error:
            logger.warning("Casting marks are unreadable or corrupt", exc_info=error)
            raise AppError(
                500,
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

        counts = _script_line_counts()
        book_id = get_active_book_id()
        if cast_name not in lib["casts"]:
            raise HTTPException(status_code=404, detail=f"Cast '{cast_name}' not found. Create it first.")
        saved = {"cast": [], "shared": []}
        for char in request.characters:
            config = voice_config.get(char)
            if not config:
                continue
            try:
                key = get_cast_member_key(char, book_id)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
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
        counts = _script_line_counts()
        if not counts:
            raise HTTPException(status_code=400, detail="No characters in the current book. Generate a script first.")
        proposals = _build_match_proposals(counts, pool)
        return {"cast": cast_name, "proposals": proposals,
                "book_token": get_book_snapshot_token(snapshot)}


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

    pool = _cast_match_pool(lib, cast_name, include_all_generic=True)

    def _collect_counts():
        counts = {}
        for name in dict.fromkeys(request.script_names):
            if not _is_safe_saved_script_name(name):
                raise HTTPException(status_code=400, detail="Invalid script name")
            safe_name = name
            script_path = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
            for char, n in _script_line_counts(script_path).items():
                counts[char] = counts.get(char, 0) + n
        return counts

    # The complete response, including matching, runs in the route's worker.
    with ensure_saved_book_state(os.path.dirname(SCRIPT_PATH), SCRIPTS_DIR):
        counts = _collect_counts()

    if not counts:
        raise HTTPException(status_code=400, detail="No characters found in the selected books.")

    proposals = _build_match_proposals(counts, pool)

    return {"cast": cast_name, "proposals": proposals, "book_count": len(set(request.script_names))}


def get_cast_label_persistence_warning(cast_name: str) -> str:
    """Explain the secondary failure without undoing a committed assignment."""
    return (f"Voices from cast '{cast_name}' were applied, but learned character labels "
            "could not be saved because the voice library is busy. Confirm the character "
            "mappings when applying this cast to another book.")


def _remember_labels_with_warning(cast_name, mapping, applied):
    """A label write cannot undo an assignment that has already committed."""
    if not applied:
        return []
    try:
        with translate_library_storage_errors("record the applied cast labels"):
            _remember_applied_labels(cast_name, mapping, applied)
    except AppError as error:
        if error.message_key == "error.voice.library_busy":
            return [get_cast_label_persistence_warning(cast_name)]
        # The library helper already logs both busy and unavailable errors.
        if error.message_key != "error.voice.library_unavailable":
            logger.warning("Applied cast '%s' but could not record the labels: %s", cast_name, error.detail)
        if error.message_key in ("error.voice.disk_full", "error.voice.library_unavailable"):
            return [f"Voices from cast '{cast_name}' were applied, but learned character labels "
                    f"could not be saved. {error.detail}"]
        raise
    return []


@router.post("/api/voice_library/apply")
async def voice_library_apply(request: LibraryApplyRequest):
    """Apply confirmed cast members onto the current voice_config by the given mapping."""
    cast_name = request.cast.strip()

    # Offload to a worker thread so file_lock's wait loop can't block the event loop.
    # Hold the lock across the read-modify-write so this can't race a batch
    # review's concurrent speaker-rename remap of the same file.
    with translate_book_storage_errors():
        applied = await asyncio.to_thread(
            _apply_cast_to_current_book, cast_name, request.mapping, request.book_token)
    warnings = await asyncio.to_thread(_remember_labels_with_warning, cast_name, request.mapping, applied)

    return {"status": "applied", "cast": cast_name, "applied": applied, "count": len(applied),
            "warnings": warnings}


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
        results = []
        storage_error = None
        seen = set()
        for name in request.script_names:
            if not _is_safe_saved_script_name(name) or name in seen:
                error = "Duplicate script name" if name in seen else "Invalid script name"
                results.append({"name": name, "applied": [], "count": 0, "error": error})
                continue
            seen.add(name)
            try:
                with translate_book_storage_errors():
                    applied = _apply_cast_to_saved_book(name, cast_name, request.mapping)
            except HTTPException as error:
                result = {"name": name, "applied": [], "count": 0, "error": error.detail}
                is_split = getattr(error, "message_key", None) == "error.voice.cast_splits_person"
                if is_split or (isinstance(error, AppError) and get_book_fault_response(error.__cause__) is not None):
                    result.update(status_code=error.status_code, message_key=error.message_key)
                    if error.message_values:
                        result["message_values"] = error.message_values
                    if not is_split:
                        storage_error = error
                results.append(result)
                continue

            results.append({"name": name, "applied": applied, "count": len(applied)})
        applied_union = sorted({c for r in results for c in r["applied"]})
        # A uniform storage failure can be retried as one request. Keep mixed outcomes per book.
        if storage_error and all(
                r.get("message_key") == storage_error.message_key and r["error"] == storage_error.detail
                for r in results):
            raise storage_error
        warnings = _remember_labels_with_warning(cast_name, request.mapping, applied_union)
        if warnings:
            results = [{**result, "warnings": warnings} if result["applied"] else result
                       for result in results]
        return results

    # Offload the per-book locking/read/write loop to a worker thread so
    # applying a cast to a long series doesn't block the event loop.
    results = await asyncio.to_thread(_apply_all)

    return {"cast": cast_name, "results": results,
            "warnings": list(dict.fromkeys(
                warning for result in results for warning in result.get("warnings", [])))}
