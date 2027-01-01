"""Follow which device plays a quotation, and when it stops, starts or moves.

Part of the roxy_quote_source_evidence split (#4403).
"""

import re
from typing import NamedTuple

from roxy_quote_vocabulary import (
    _DEVICE_IDENTITY_INTENSIFIERS,
    _EVIDENCE_WORD_PAT,
    _MEDIA_DEVICE_ANCHORS,
)
from roxy_speaker_phrases import _get_device_owner, _strip_possessive
from lara_quote_source_patterns import (
    _DEVICE_ACTIVITY,
    _DEVICE_ROOMS,
    _DEVICE_STATIONARY_PLACE,
    _DISTINCT_DEVICE_WORDS,
    _OTHER_DEVICE_MENTION,
)


def _is_same_playback_device(source, target, context):
    source_words = tuple(w.casefold() for w in source["tokens"])
    target_words = tuple(w.casefold() for w in target["tokens"])
    head = source_words[-1]
    if target_words[-1] != head:
        return False
    # A shortened definite description can refer back to the hall console,
    # provided there is only one compatible console in the asserted context.
    if head not in _MEDIA_DEVICE_ANCHORS:
        return source_words == target_words
    owners = []
    for mention in re.finditer(rf"(?<![\w-]){re.escape(head)}(?![\w-])", context, re.I):
        owner = _get_device_owner(context, mention.start(), head, 0, owners, (None, True))
        if owner not in owners:
            owners.append(owner)
    sources = [owner for owner in owners if not source_words[:-1] or owner[1] == source_words[:-1]]
    targets = [owner for owner in owners if not target_words[:-1] or owner[1] == target_words[:-1]]
    return len(sources) == 1 and sources == targets


def _split_device_room(modifiers, *places):
    """Separate a known location suffix from stable device descriptors."""
    for place in sorted((place for place in places if place), key=len, reverse=True):
        words = tuple(place.split())
        if modifiers[-len(words):] == words:
            return modifiers[:-len(words)], place
    if modifiers and modifiers[-1] in _DEVICE_ROOMS:
        return modifiers[:-1], modifiers[-1]
    return modifiers, None


# "A second radio" makes the device already bound to the utterance the first.
_DEVICE_ORDINALS = frozenset({"first", "second", "third"})


def _get_device_description(np, *places):
    """Return the stable descriptors, named room and ordinal of a device noun phrase."""
    words = tuple(w.casefold() for w in np["tokens"][:-1] if w.casefold() not in _DEVICE_IDENTITY_INTENSIFIERS)
    ordinal = words[0] if words and words[0] in _DEVICE_ORDINALS else None
    mods, room = _split_device_room(words[1:] if ordinal else words, *places)
    return mods, room, ordinal


def _get_descriptor_match(src_mods, dst_mods, rivals):
    """Decide by stable descriptors alone: True for the bound device, False for another, None if open."""
    if not dst_mods or not src_mods:
        return None
    if dst_mods != src_mods:
        return False
    return None if any(not mods or mods == dst_mods for _, mods, _ in rivals) else True


class _DeviceReferent(NamedTuple):
    bound: bool | None
    rivals: tuple[int, ...] = ()  # Indices in other_devices, stable across moves.


def _get_device_referent(previous, event, context, adjacent):
    """Resolve a reference against the bound source and each known rival."""
    source = previous["np"]
    src = tuple(word.casefold() for word in source["tokens"])
    move_origin = event.get("origin")
    room = event.get("location") or move_origin
    origin = previous.get("origin")
    src_mods, source_modifier = _split_device_room(src[:-1], origin, room)
    src_room = None if previous.get("unlocated") else previous.get("location") or source_modifier
    rivals = previous.get("other_devices", ())
    target = event["np"]
    if target is None or event.get("demonstrative"):
        candidates = adjacent.rivals if adjacent.bound is not None or adjacent.rivals else range(len(rivals))
        located = tuple(i for i in candidates if not room or rivals[i][0] in {None, room})
        if (adjacent.bound and room and src_room and room != src_room) or (
                adjacent.bound is False and adjacent.rivals and not located):
            return _DeviceReferent(None, adjacent.rivals)
        return _DeviceReferent(adjacent.bound, located)
    if event.get("distinct"):
        return _DeviceReferent(False)
    dst = tuple(word.casefold() for word in target["tokens"])
    generic = dst[-1] in {"device", "unit"} and not set(dst[:-1]) - _DEVICE_IDENTITY_INTENSIFIERS
    if src[-1] != dst[-1] and not (generic and adjacent.bound):
        return _DeviceReferent(None if generic and event["kind"] != "moved" else False)

    mods, named_room, ordinal = _get_device_description(target, src_room, origin, room, *(r[0] for r in rivals))
    identities = tuple(i for i, (_, known, rank) in enumerate(rivals)
                       if (not ordinal or ordinal == rank) and (not mods or not known or mods == known))
    if (room and named_room and named_room != room) or (move_origin and move_origin != room):
        return _DeviceReferent(None, identities)
    room = room or named_room
    candidates = tuple(i for i in identities if not room or rivals[i][0] in {None, room})
    designated = any(rank for _, _, rank in rivals)
    bound_identity = (not ordinal or (ordinal == "first" and designated)) and (not mods or mods == src_mods)
    if (ordinal or mods) and rivals:
        # Keep an explicit contradiction unresolved, including for a restart.
        if room and (bound_identity or identities) and not candidates and not (
                bound_identity and src_room in {None, room}):
            return _DeviceReferent(None, identities)
        if ordinal and mods and not (bound_identity or identities):
            return _DeviceReferent(None)
    if ordinal:
        if identities:
            return _DeviceReferent(False, candidates)
        return _DeviceReferent(True if bound_identity and ordinal == "first" else None)
    if room and previous.get("unlocated"):
        return _DeviceReferent(_get_descriptor_match(src_mods, mods, rivals), candidates)
    if room:
        shared = any(place == room for place, *_ in rivals)
        if src_room and room != src_room:
            if event["kind"] == "mention" and room not in {origin, source_modifier} and not shared:
                return _DeviceReferent(None, candidates)
            if previous.get("location") or room in _DEVICE_ROOMS or shared:
                return _DeviceReferent(False, candidates)
            return _DeviceReferent(None, candidates)
        if not src_room and not (adjacent.bound and (generic or "same" in dst[:-1])):
            return _DeviceReferent(None, candidates)
        if mods and mods != src_mods:
            return _DeviceReferent(False, candidates)
        if candidates or target["det"] in {"a", "an"}:
            return _DeviceReferent(None, candidates)
        return _DeviceReferent(True)
    if target["det"] in {"a", "an"}:
        return _DeviceReferent(None, candidates)
    if not mods:
        if adjacent.bound:
            return _DeviceReferent(True)
        if rivals:
            return _DeviceReferent(None, candidates)
    elif src_mods and (rivals or source_modifier):
        # A stable descriptor survives a change of subject. If a rival
        # shares it, the shortened reference alone cannot select either one.
        return _DeviceReferent(_get_descriptor_match(src_mods, mods, rivals), candidates)
    if _strip_possessive(src[0]) and _strip_possessive(dst[0]):
        return _DeviceReferent(src == dst, candidates)
    return _DeviceReferent(_is_same_playback_device(source, target, context), candidates)


_PLAYBACK_TRANSITIONS = frozenset({"shutdown", "resumed", "moved"})


def _apply_playback_transition(previous, event, context, *, referent=None):
    """Apply a move or playback change to the device already bound to the utterance."""
    kind = event["kind"]
    if kind not in _PLAYBACK_TRANSITIONS or not previous:
        return event
    if (event.get("denied") or event.get("prospective_restart")
            or previous["kind"] not in {"media", "cancelled"} or not previous.get("np")):
        return previous
    if ((kind == "shutdown" and previous["kind"] == "cancelled" and not previous.get("possible_completion"))
            or (kind == "resumed" and previous["kind"] == "media")):
        return previous
    if referent is None:
        referent = _get_device_referent(previous, event, context, _DeviceReferent(True))
    if kind == "moved" and referent.bound is not True:
        return _get_moved_rival_state(previous, event, referent)
    if event.get("possible_completion") and referent.bound is not False:
        return dict(previous, possible_completion=True)
    if referent.bound:
        if kind == "moved":
            moved = {key: value for key, value in previous.items() if key != "unlocated"}
            return dict(moved, location=event["destination"],
                        origin=previous.get("origin", previous.get("location") or event.get("origin") or event.get("location")))
        return dict(previous, kind="cancelled" if kind == "shutdown" else "media", possible_completion=False)
    if referent.bound is None and kind == "resumed":
        return {"kind": "unresolved"}
    return previous


def _get_moved_rival_state(previous, event, referent):
    """Keep known rivals at stable indices even when their rooms become uncertain."""
    rivals = list(previous.get("other_devices", ()))
    target = event["np"]
    if target and target["tokens"][-1].casefold() != previous["np"]["tokens"][-1].casefold():
        return previous
    if target and referent.bound is False and not referent.rivals:
        if event.get("distinct"):
            words = tuple(word.casefold() for word in target["tokens"][:-1])
            mods = tuple(word for word in words if word not in _DISTINCT_DEVICE_WORDS)
            rank = "second" if "second" in words else None
        else:
            mods, _, rank = _get_device_description(target, event.get("location"), event.get("origin"))
        rivals.append((event["destination"], mods, rank))
    else:
        destination = event["destination"] if referent.bound is False and len(referent.rivals) == 1 else None
        for index in referent.rivals:
            _, mods, rank = rivals[index]
            rivals[index] = (destination, mods, rank)
    state: dict[str, object] = dict(previous, other_devices=tuple(rivals))
    if referent.bound is None:
        state.update(location=None, unlocated=True)
    return state


def _get_other_device_description(sentence, previous):
    """Read the descriptors and room of an explicitly introduced same-kind device."""
    intro = _OTHER_DEVICE_MENTION.match(sentence)
    if not intro:
        return None
    rank = "second" if intro.group().split()[-1].casefold() == "second" else None
    head = re.escape(previous["np"]["tokens"][-1])
    mention = re.match(rf"(?P<mods>(?:{_EVIDENCE_WORD_PAT}\s+){{0,3}}?){head}\b", sentence[intro.end():], re.I)
    if not mention:
        return None
    description = sentence[intro.end() + mention.end():].strip()
    activity = _DEVICE_ACTIVITY.fullmatch(description)
    place = _DEVICE_STATIONARY_PLACE.fullmatch(activity["target"] if activity else description)
    room = " ".join(place["place"].casefold().split()) if place else None
    mods, room_modifier = _split_device_room(tuple(mention["mods"].casefold().split()), previous.get("location"))
    return room or room_modifier, mods, rank


def _is_bare_demonstrative(np):
    """True for "that radio" or "this same radio": a demonstrative with no descriptor."""
    return np["det"] in {"this", "that"} and all(
        word.casefold() in _DEVICE_IDENTITY_INTENSIFIERS for word in np["tokens"][:-1])
