"""Pure voice-library cast identity, spelling, pool, and entry helpers.

Second layer of the core.py split (#4261); depends only on perugius_http_errors.
"""
import json
import re
import time
from typing import Optional, Tuple

from character_evidence import aliases_for
from perugius_http_errors import AppError
from speaker_identity import (
    get_case_folded,
    get_look_alike_key,
    get_normalized_speaker_label,
    is_speaker_merge_allowed,
)
from utils import is_generic_speaker, secure_filename

__all__ = [
    "CAST_MAJOR_LINE_THRESHOLD",
    "SHARED_DEFAULT_NAMES",
    "_MAX_LISTED_MEMBERS",
    "_MAX_SHOWN_CODE_POINTS",
    "_MAX_SHOWN_MEMBER_CHARS",
    "_get_code_point_text",
    "_get_first_difference",
    "_has_readable_history",
    "_is_readable_member",
    "_make_library_entry",
    "_norm_name",
    "add_known_label",
    "get_cast_importance_order",
    "get_cast_member_identity",
    "get_cast_member_key",
    "get_cast_storage_pool",
    "get_library_member_name",
    "get_library_pool",
    "get_member_labels",
    "get_member_spelling_list",
    "get_portable_voice_config",
    "get_stored_member_key",
    "get_trait_assignment_metadata",
    "is_damaged_cast",
    "require_readable_cast",
]


SHARED_DEFAULT_NAMES = {"narrator"}
CAST_MAJOR_LINE_THRESHOLD = 25


def _norm_name(name: str) -> str:
    """Normalize a character name for matching: case-folded, trimmed, collapsed spaces."""
    return re.sub(r"\s+", " ", get_case_folded((name or "").strip()))


def get_cast_member_identity(key: str) -> str:
    """Return the speaker a stored member key names: its name part folded as
    `_norm_name` folds, a generic key's book scope kept exact (#2665)."""
    name, scope, book = key.partition("::")
    return get_case_folded(name) + scope + book


_MAX_SHOWN_MEMBER_CHARS = 80
_MAX_SHOWN_CODE_POINTS = 32
_MAX_LISTED_MEMBERS = 8


def _get_code_point_text(name: str, first_difference: int) -> str:
    """At most `_MAX_SHOWN_CODE_POINTS` code points of `name`. A longer name
    starts at `first_difference`, so the window holds the code point that sets
    it apart from its look-alike. `…` marks the code points left out."""
    start = 0
    if len(name) > _MAX_SHOWN_CODE_POINTS:
        start = min(first_difference, len(name) - _MAX_SHOWN_CODE_POINTS)
    end = start + _MAX_SHOWN_CODE_POINTS
    points = [f"U+{ord(char):04X}" for char in name[start:end]]
    return " ".join((["…"] if start else []) + points + (["…"] if end < len(name) else []))


def _get_first_difference(names) -> int:
    """The position where these names first differ, or the length of the shortest one."""
    first, last = min(names), max(names)
    for position, char in enumerate(first):
        if char != last[position]:
            return position
    return len(first)


def get_member_spelling_list(names: list) -> str:
    """The `{members}` value of the doubled-member 409 (#2717).

    Each name is in double quotes, so a name that holds `, ` stays one name in
    the joined list. A name over `_MAX_SHOWN_MEMBER_CHARS` is cut, and `…`
    after the closing quote marks the cut. Code points are added only to names
    that would otherwise look like another listed name (`get_look_alike_key`),
    such as the two Malayalam chillu encodings. Names past
    `_MAX_LISTED_MEMBERS` are counted as `… +N`. Every part is a symbol or a
    name, so the value reads the same in each catalog language."""
    shown = [name[:_MAX_SHOWN_MEMBER_CHARS] for name in names]
    alike = {}
    for name, text in zip(names, shown):
        alike.setdefault(get_look_alike_key(text), set()).add(name)
    labels = []
    for name, text in zip(names[:_MAX_LISTED_MEMBERS], shown):
        label = json.dumps(text, ensure_ascii=False) + ("…" if text != name else "")
        group = alike[get_look_alike_key(text)]
        if len(group) > 1:
            first_difference = _get_first_difference(group)
            points = _get_code_point_text(name, first_difference)
            peers = [peer for peer in names[:_MAX_LISTED_MEMBERS]
                     if peer != name and peer in group]
            if any(points == _get_code_point_text(peer, first_difference) for peer in peers):
                # Equal windows can hide a later difference or a repeated
                # suffix. Show each first mismatch, numbered from 1. An
                # empty set marks a name that ends before that position.
                offsets = sorted({_get_first_difference([name, peer]) for peer in peers})
                points = " ".join(f"{i + 1}=U+{ord(name[i]):04X}" if i < len(name)
                                  else f"{i + 1}=∅" for i in offsets)
            label += " (" + points + ")"
        labels.append(label)
    if len(names) > _MAX_LISTED_MEMBERS:
        labels.append(f"… +{len(names) - _MAX_LISTED_MEMBERS}")
    return ", ".join(labels)


def _has_readable_history(member) -> bool:
    """Whether the known labels and the books of a saved library member can be read."""
    return (isinstance(member, dict) and isinstance(member.get("known_as") or [], (list, str, dict))
            and isinstance(member.get("assignments") or {}, dict))


def _is_readable_member(member) -> bool:
    """Whether the lists and the matching can read a saved library member."""
    if not (_has_readable_history(member) and isinstance(member.get("name") or "", str)):
        return False
    config = member.get("config") or {}
    if not isinstance(config, dict):
        return False
    from voice_config_store import ensure_voice_config_storable
    from voice_manifest import validate_adapter_name
    try:
        ensure_voice_config_storable(member)  # an answer cannot carry what a file cannot
        if config.get("adapter_id") not in (None, ""):
            validate_adapter_name(config["adapter_id"])
    except ValueError:
        return False
    return True


def get_library_member_name(key: str, member) -> str:
    """The name that the user sees for a library member, also for a damaged one."""
    name = member.get("name") if isinstance(member, dict) else None
    return (name if name and isinstance(name, str) else key).encode("utf-8", "replace").decode("utf-8")


def is_damaged_cast(cast) -> bool:
    """Whether a saved cast has no readable set of members."""
    return not (isinstance(cast, dict) and isinstance(cast.get("members", {}), dict))


def require_readable_cast(lib: dict, cast_name: str) -> None:
    """Refuse to use or change a cast without a readable set of members, and name it (#3743)."""
    if is_damaged_cast(lib["casts"][cast_name]):
        raise AppError(409, f'The saved cast "{cast_name}" is damaged. Delete it on the Voices tab, then create it again.',
                       key="error.voice.cast_settings_damaged", values={"cast": cast_name})


def get_library_pool(lib: dict, cast_name: Optional[str] = None) -> Tuple[dict, dict]:
    """-> (the members that can be read, {key: name} of the damaged ones) of a cast, or of the shared pool.

    Every list and every matching reads the library through this, so that one
    damaged member never hides the others (#3743)."""
    cast = {"members": lib.get("shared", {})} if cast_name is None else lib["casts"][cast_name]
    pool = {} if is_damaged_cast(cast) else cast.get("members", {})
    readable = {key: member for key, member in pool.items() if _is_readable_member(member)}
    return readable, {key: get_library_member_name(key, member) for key, member in pool.items() if key not in readable}


def get_stored_member_key(pool: dict, key: str) -> str:
    """Return the key of the one member of `pool` that is the same speaker as
    `key`, or `key` itself when there is none. Several such members (saved
    apart before #2665 merged their spellings) are refused with a 409 that
    names them, because choosing one would silently drop the other's voice."""
    identity = get_cast_member_identity(key)
    found = sorted(k for k in pool if get_cast_member_identity(k) == identity)
    if len(found) > 1:
        members = get_member_spelling_list([get_library_member_name(k, pool[k]) for k in found])
        raise AppError(409, f"These cast members are now one speaker: {members}. "
                            "Remove the ones you do not want from the cast, then try again.",
                       key="error.voice.cast_members_one_speaker", values={"members": members})
    return found[0] if found else key


def add_known_label(known_as, name: str) -> list:
    """Return `known_as` with `name` appended unless an equivalent spelling is
    already there (compared with _norm_name). Generic labels ("Man 1") are not
    identities and are never remembered."""
    labels = [str(x) for x in (known_as or []) if get_normalized_speaker_label(x)]
    if not name or not get_normalized_speaker_label(name) or is_generic_speaker(name):
        return labels
    if _norm_name(name) in {_norm_name(x) for x in labels}:
        return labels
    return labels + [name.strip()]


def get_member_labels(entry: dict, aliases: Optional[dict] = None) -> list:
    """Every speaker label a library member answers to: its display name, the
    labels it was saved from or applied to (`known_as`), and any registered
    alias of those. The one place that decides what a member is "known as".
    A registered alias that is a protected narrator/group merge is never a
    label (#1801), so it can never become an exact library match."""
    labels = add_known_label(entry.get("known_as"), entry.get("name", ""))
    out = list(labels)
    if aliases:
        for label in labels:
            for alias in sorted(aliases_for(label, aliases)):
                if is_speaker_merge_allowed(alias, label):
                    out = add_known_label(out, alias)
    return out


def get_cast_member_key(name: str, book_id: Optional[str]) -> str:
    """Return a cross-book key, scoping generic labels to one book.

    The key is stored in voice_library.json, so it keeps main's `lower()`
    bytes: a library saved before #2665 keeps every key. Find an existing
    member with `get_stored_member_key`, which compares the shared fold."""
    key = re.sub(r"\s+", " ", (name or "").strip().lower())
    if is_generic_speaker(name):
        if not book_id:
            raise ValueError(f"Book identity is required for generic character '{name}'.")
        return f"{key}::{secure_filename(book_id)}"
    return key


def get_cast_storage_pool(lib: dict, cast_name: str, name: str,
                          cast_specific: bool = False) -> dict:
    """Return the single authoritative storage pool for a cast member."""
    if _norm_name(name) in SHARED_DEFAULT_NAMES and not cast_specific:
        return lib["shared"]
    return lib["casts"][cast_name].setdefault("members", {})


def get_cast_importance_order(names, line_counts):
    """-> names in importance order: the narrator, then most lines, then name.
    The one order for the Voices list and for voice casting, where earlier
    characters get first pick of unused library voices (Rule 15)."""
    return sorted(names, key=lambda name: (0 if _norm_name(name) == "narrator" else 1,
                                           -int(line_counts.get(name, 0) or 0), _norm_name(name), name))


def get_trait_assignment_metadata(source):
    """Normalize the single persisted shape for casting trait decisions."""
    return {
        "character_gender": source.get("character_gender", "unknown"),
        "character_age_group": source.get("character_age_group", "unknown"),
        "voice_gender": source.get("voice_gender", "unknown"),
        "voice_age_group": source.get("voice_age_group", "unknown"),
        "trait_evidence": (source.get("trait_evidence") or "")[:300],
        "local_trait_evidence": (source.get("local_trait_evidence") or "")[:300],
        "llm_trait_evidence": (source.get("llm_trait_evidence") or "")[:300],
        "gender_confidence": source.get("gender_confidence", "unknown"),
        "age_confidence": source.get("age_confidence", "unknown"),
        "gender_fallback": bool(source.get("gender_fallback")),
        "existing_trait_mismatch": bool(source.get("existing_trait_mismatch")),
    }


def get_portable_voice_config(config):
    """-> a copy of a character's voice config without what belongs to one
    book: its alias, its voice/style timelines and delivery-clip lines (chunk
    indices), and character-state versions (bound to that book's script).
    Manual versions travel with the cast. The one definition for saving and applying casts (#1040 review C9)."""
    cfg = dict(config or {})
    cfg.pop("alias_of", None)
    cfg.pop("version_timeline", None)
    cfg.pop("style_timeline", None)
    cfg.pop("delivery_lines", None)
    versions = {key: value for key, value in (cfg.get("versions") or {}).items()
                if not (isinstance(value, dict) and "persona_state" in value)}
    if "versions" in cfg:
        cfg["versions"] = versions
    if cfg.get("active_version") and cfg["active_version"] not in versions:
        cfg.pop("active_version", None)
    return cfg


def _make_library_entry(display_name: str, config: dict, line_count: int,
                        book_id: Optional[str] = None, casting: Optional[dict] = None,
                        existing: Optional[dict] = None) -> dict:
    cfg = get_portable_voice_config(config)  # book-specific parts never enter the library
    if existing and not _has_readable_history(existing):
        # A save keeps both, and nobody asked to remove this member (#3743).
        raise AppError(409, f'The saved voice "{display_name}" is damaged, so nothing was saved. Remove it from the '
                            "cast on the Voices tab, then save it again.",
                       key="error.voice.cast_save_damaged", values={"character": display_name})
    entry = dict(existing or {})
    assignments = dict(entry.get("assignments") or {})
    if book_id:
        assignments[book_id] = {
            "line_count": line_count,
            "character_style": cfg.get("character_style", ""),
            "suggestion_reason": (casting or {}).get("suggestion_reason", ""),
            "priority": (casting or {}).get("priority", "major" if line_count >= CAST_MAJOR_LINE_THRESHOLD else "minor"),
            "reuse_count_when_assigned": (casting or {}).get("reuse_count_when_assigned", 0),
            "assigned_at": time.time(),
            **get_trait_assignment_metadata(casting or {}),
        }
    entry.update({
        "name": display_name,
        "known_as": add_known_label(entry.get("known_as"), display_name),
        "config": cfg,
        "line_count": line_count,
        "generic": is_generic_speaker(display_name),
        "book_id": book_id if is_generic_speaker(display_name) else None,
        "assignments": assignments,
        "saved_at": time.time(),
    })
    return entry
