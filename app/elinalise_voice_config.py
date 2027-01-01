"""Safe voice_config.json merging and state publishing for persona generation."""

import os
import copy
from contextlib import nullcontext, suppress
from book_state_transaction import ensure_book_state, require_book_snapshot_current
from delivery_clips import get_spoken_version_id
from tts import get_voice_alias
from voice_candidates import (
    USED_BY_CATEGORY,
    describe_candidate_transition,
    get_entry_with_current_candidate,
    get_voice_identity,
    record_candidate_events,
    record_candidate_transitions,
    reserve_candidate_event_seqs,
)
from replaced_voice_lines import (
    get_speaking_card,
    get_speaking_name,
    get_voices_with_kept_names,
    lock_book_lines,
    reset_replaced_voice_lines_locked,
)
from json_metadata import safe_load_json
from utils import atomic_json_write as _atomic_json_write, file_lock
from voice_config_store import get_voice_config_write_options
from speaker_identity import get_validated_alias_graph
from elinalise_speaker_aliases import _is_card_voice_set, get_safe_persona_alias_proposals
from elinalise_failed_previews import PERSONA_TEXT_FIELDS, FailedPreviews


class StatePublisher:
    """Publishes each completed state persona as soon as it exists.

    `base` is the baseline the final save diffs against: it advances only by
    what was published, so a user's edits or deletions made to other targets
    while a state was generating are kept. A publication writes ONLY the
    completed character and no alias proposals - alias merges are committed
    by the final save, so a cancelled run commits none (#1040 review C19).
    Only that character's entry is copied (C26).
    `added` are the cards that this run added: those of new speakers, and the links that keep a voice (#3674).
    `failed_text_hidden` is that of `save_generated_voice_config`."""

    def __init__(self, path, initial, book_snapshot, roster=(), failed_text_hidden=False):
        self.path, self.base, self.book_snapshot = path, copy.deepcopy(initial), book_snapshot
        self.roster, self.added, self.failed_text_hidden = list(roster), {}, failed_text_hidden

    def publish(self, generated, speaker, version_id, *, get_current_card=None):
        # Only the completed character's entry is offered for writing; other
        # characters' in-progress work waits for the final save.
        current = save_generated_voice_config(self.path, {speaker: generated[speaker]}, self.base, [speaker, *self.roster], {},
                                              book_snapshot=self.book_snapshot, added=self.added,
                                              on_added=self.added.update, get_current_card=get_current_card,
                                              failed_text_hidden=self.failed_text_hidden)
        # Refresh only the completed target's version baseline. A user may
        # have edited/deleted a later target while this one was generating.
        base_card = self.base.get(speaker)
        base_versions = base_card.get("versions") if isinstance(base_card, dict) else None
        previous_versions = copy.deepcopy(base_versions) if isinstance(base_versions, dict) else {}
        current_card = current.get(speaker)
        current_versions = current_card.get("versions") if isinstance(current_card, dict) else None
        completed = current_versions.get(version_id) if isinstance(current_versions, dict) else None
        if completed is not None and isinstance(current_versions, dict) and speaker not in self.base:  # a new card: all its states came with this save
            previous_versions = copy.deepcopy(current_versions)
        if completed is not None:
            previous_versions[version_id] = copy.deepcopy(completed)
        else:
            previous_versions.pop(version_id, None)
        refreshed = dict(self.base)
        if speaker in current:
            if isinstance(current_card, dict):
                refreshed[speaker] = {**copy.deepcopy(current_card), "versions": previous_versions}
            else:
                refreshed[speaker] = copy.deepcopy(current_card)
        else:
            refreshed.pop(speaker, None)
        self.base = refreshed
        links = {name: card for name, card in self.added.items() if name not in self.base}
        return get_cards_without(links, current)


# _atomic_json_write imported from utils
def get_validated_voice_alias_map(voice_config):
    """Return the validated alias graph from a voice configuration."""
    if not isinstance(voice_config, dict):
        raise ValueError("voice configuration must be an object")
    return get_validated_alias_graph({
        speaker: voice["alias_of"] for speaker, voice in voice_config.items()
        if isinstance(voice, dict) and voice.get("alias_of") not in (None, "")})


def get_voice_source(card):
    """What makes a card another voice, apart from its seed and its style."""
    return get_voice_identity({field: card[field] for field in ("type", *USED_BY_CATEGORY) if field in card})


def get_cards_without(added, voices):
    """`voices` as the user left them: without the cards that this run added and nobody changed since."""
    return {name: card for name, card in voices.items() if name not in added or card != added[name]}


def get_shared_versions(card):
    """Idle states belong to the spelling whose lines supplied them. Manual and playback versions go with the voice."""
    if not isinstance(card, dict):
        return {}
    versions = card.get("versions")
    if not isinstance(versions, dict):
        return {}
    timeline = card.get("version_timeline")
    played = {get_spoken_version_id(point["version_id"])
              for point in (timeline if isinstance(timeline, (list, tuple)) else ())
              if isinstance(point, dict) and isinstance(point.get("version_id"), str)}
    return {key: value for key, value in versions.items()
            if key == card.get("active_version") or key in played
            or not isinstance(value, dict) or not value.get("persona_state")}


_get_shared_versions = get_shared_versions


def get_card_with_shared_versions(card):
    """Return a copy of `card` keeping only manual and playback-referenced versions when `versions` is a dict."""
    if not isinstance(card, dict) or not isinstance(card.get("versions"), dict):
        return copy.deepcopy(card)
    versions = get_shared_versions(card)
    shared = {key: value for key, value in card.items() if key != "versions"}
    if versions:
        shared["versions"] = versions
    return copy.deepcopy(shared)


def save_generated_voice_config(path, generated, initial, roster, alias_proposals,
                                book_snapshot=None, *, pending_events=(), failed=(), added=(), on_added=None,
                                get_current_card=None, failed_text_hidden=False):
    """Publish generated changes while preserving newer human edits.

    This is the one place that keeps the voice of every name in `roster`, the names of the script, and of
    every name that speaks a line (#3674). Only a voice that the run made replaces one: a name in `failed`,
    whose preview was not made, keeps the voice that it has. `added` are the cards that earlier saves of the run
    added, and `on_added` gets those of this save. A voice that a name has only from them is not one to keep.
    `get_current_card` can refresh an offered card from the locked voice map before the merge.
    With `failed_text_hidden`, `initial`, `generated` and the result have no text of a failed preview (`get_run_voices`).
    The saved card keeps that text until the run has something else for the name."""
    root = os.path.dirname(path)
    previews = None if book_snapshot is None else FailedPreviews(root, book_snapshot["book_id"])
    pending_skips = []
    committed_events = []
    changed_cards = {}
    changed_versions = []

    def queue_skip(before, latest, versioned):
        pending_skips.append((before if isinstance(before, dict) else {},
                              latest if isinstance(latest, dict) else {},
                              versioned))

    seq_start = None
    book_guard = ensure_book_state(root) if book_snapshot is not None else nullcontext()
    with book_guard, lock_book_lines(root) as lines, file_lock(path):
        if book_snapshot is not None:
            require_book_snapshot_current(root, book_snapshot)
        current = safe_load_json(path, default=None) if os.path.exists(path) else {}
        existing_aliases = get_validated_voice_alias_map(current)
        empty = {name: None for name, card in current.items() if card is None}  # null stands for a name without a card
        current = on_disk = {name: card for name, card in current.items() if name not in empty}
        if failed_text_hidden and previews is not None:
            current = previews.get_voices_without_texts(on_disk)
        saved = get_cards_without(added, current)
        # If the user changed a card that the run added, it speaks for its own name, and takes no voice from other spellings.
        voices = {name: card for name, card in saved.items() if name not in added}
        # The new voice of a near name must not take back the voice that a link of an earlier save keeps.
        voices.update({name: current[name] for name in added if name in current and name not in saved
                       and get_voice_alias(current[name]) is not None and not get_speaking_name(name, voices)})
        # A link of an earlier save is out of date if the user has changed a card since. The last step adds what is needed.
        merged = copy.deepcopy(get_cards_without({name: added[name] for name in added if name not in initial}, current))
        missing = object()
        for speaker, value in generated.items():
            if get_current_card is not None:
                value = get_current_card(saved, speaker, value)
            before = initial.get(speaker, missing)
            latest = (saved if before is missing else current).get(speaker, missing)
            speaking = get_speaking_card(speaker, voices)
            if speaker in failed and (get_speaking_name(speaker, voices) or isinstance(latest, dict) and _is_card_voice_set(latest)):
                if latest is missing or _is_card_voice_set(latest):
                    continue
                # A preset without a persona gets the text of the one that was written for it.
                value = {**(before if isinstance(before, dict) else {}),
                         **{field: value[field] for field in PERSONA_TEXT_FIELDS if field in value}}
            if isinstance(value, dict) and not (isinstance(before, dict) and isinstance(latest, dict)):
                # A removal, replacement or concurrent creation skips the entire generated card.
                if before != latest:
                    original = before if isinstance(before, dict) else {}
                    for field in ("candidates", "active_candidate", "versions"):
                        if value.get(field, missing) != original.get(field, missing):
                            queue_skip(original, latest, field == "versions")
            if before is not missing and latest is missing:
                continue  # A human removed this entry during generation.
            if isinstance(value, dict):
                if latest is missing:
                    if speaker in alias_proposals:
                        continue
                    merged[speaker] = {key: copy.deepcopy(item) for key, item in value.items()
                                       if key not in ("alias_of", "alias")}
                    cand_committed = "candidates" in merged[speaker]
                    active_committed = "active_candidate" in merged[speaker]
                    if cand_committed or active_committed:
                        changed_cards[speaker] = (cand_committed, active_committed)
                    if merged[speaker].keys() == {"versions"}:  # only states: the voice of the name goes with them
                        versions = {**get_shared_versions(speaking), **merged[speaker]["versions"]}
                        merged[speaker] = copy.deepcopy({**speaking, "versions": versions})
                elif isinstance(before, dict) and isinstance(latest, dict):
                    candidates_committed = False
                    active_committed = False
                    # A mix of two voices is a third one. If the user chose another voice, the run only adds its own to the list.
                    is_replaced = get_voice_source(latest) != get_voice_source(before)
                    if (
                        speaker not in failed
                        and not is_replaced
                        and "alias" in merged[speaker]
                        and latest.get("alias") == before.get("alias")
                        and get_voice_source(value) != get_voice_source(before)
                        and _is_card_voice_set({k: v for k, v in value.items() if k not in ("alias", "alias_of")})
                    ):
                        merged[speaker].pop("alias", None)
                    for field in set(before) | set(value):
                        if field == "alias_of" or (speaker in alias_proposals and field == "seed"):
                            continue
                        if field == "versions" and isinstance(value.get(field), dict):
                            raw_before = before.get(field)
                            raw_latest = latest.get(field)
                            previous = raw_before if isinstance(raw_before, dict) else {}
                            if (
                                raw_latest is not None
                                and not isinstance(raw_latest, dict)
                                and (type(raw_latest) is not type(raw_before) or raw_latest != raw_before)
                            ):
                                for version_id, version in value[field].items():
                                    old_version = previous.get(version_id, missing)
                                    if version != old_version:
                                        queue_skip(old_version, None, True)
                                continue
                            current_versions = raw_latest if isinstance(raw_latest, dict) else {}
                            for version_id, version in value[field].items():
                                old_version = previous.get(version_id, missing)
                                if version != old_version and current_versions.get(version_id, missing) == old_version:
                                    if not isinstance(merged[speaker].get(field), dict):
                                        merged[speaker][field] = {}
                                    merged[speaker][field][version_id] = copy.deepcopy(version)
                                    changed_versions.append((speaker, version_id))
                                elif version not in (old_version, current_versions.get(version_id, missing)):
                                    queue_skip(old_version, current_versions.get(version_id), True)
                            continue
                        old = before.get(field, missing)
                        new = value.get(field, missing)
                        if new != old and latest.get(field, missing) == old and (
                                not is_replaced or field in ("candidates", "active_candidate")):
                            if new is missing:
                                merged[speaker].pop(field, None)
                            else:
                                merged[speaker][field] = copy.deepcopy(new)
                            if field == "candidates":
                                candidates_committed = True
                            elif field == "active_candidate":
                                active_committed = True
                        elif new != old and field in ("candidates", "active_candidate", "versions"):
                            queue_skip(before, latest, field == "versions")
                    if candidates_committed or active_committed:
                        changed_cards[speaker] = (candidates_committed, active_committed)
            elif latest == before and value != before:
                merged[speaker] = copy.deepcopy(value)
        proposals = {}
        for speaker, canonical in alias_proposals.items():
            # A card that the run added and the user changed takes no other spelling that has a voice (see `voices`).
            is_changed_target = canonical in added and canonical in saved and get_speaking_name(speaker, voices)
            if is_changed_target or saved.get(speaker, missing) != initial.get(speaker, missing):
                print(f"  [skip] alias proposal for '{speaker}': voice entry changed during generation")
                continue
            proposals[speaker] = canonical
        user_aliases = {name: link for name, link in existing_aliases.items() if name in merged}  # not those of an earlier save
        accepted = get_safe_persona_alias_proposals(
            proposals, list(roster) + list(merged), user_aliases, voice_config=merged
        )
        for speaker in accepted:  # save the name that the run printed. `accepted` can hold another spelling of it
            voice = merged.setdefault(speaker, {})
            voice["alias_of"] = proposals[speaker]
            voice.pop("alias", None)
            voice.setdefault("seed", generated.get(speaker, {}).get("seed", -1))
        texts = [name for name in failed if merged.get(name) != current.get(name)]
        names = dict.fromkeys([*roster, *lines.get_speakers()])
        kept = get_voices_with_kept_names(voices, merged, names, texts)  # who keeps a voice if every link stays as printed
        merged = {name: copy.deepcopy(kept[name]) if name in accepted or name in texts else card
                  for name, card in merged.items() if name in kept}  # the last step decides again for all other names
        for speaker, canonical in accepted.items():  # reads `kept` only, so the order of the names has no effect
            if kept[speaker].get("alias_of") != proposals[speaker]:
                continue  # the printed name has no voice, and the speaker keeps its own
            if not get_speaking_name(speaker, kept):
                merged[speaker]["alias_of"] = canonical
            elif isinstance(target := kept.get(proposals[speaker]), dict) and target.get("alias_of"):
                merged[speaker]["alias_of"] = target["alias_of"]  # two spellings with links to different names would stop the next run
        merged = get_voices_with_kept_names(voices, merged, names, texts)
        get_validated_voice_alias_map(merged)
        final = merged
        if failed_text_hidden and previews is not None:
            replaced = {name for name, card in merged.items() if card != current.get(name)}
            final = previews.get_voices_with_texts(on_disk, merged, replaced)
        written = merged != current or not os.path.exists(path)
        if written:
            options = get_voice_config_write_options({**empty, **final}, path)  # refuse before the lines change
            reset_replaced_voice_lines_locked(lines, on_disk, final)
            _atomic_json_write({**empty, **final}, path, allow_nonatomic_fallback=False, **options)
        if previews is not None:
            previews.save(on_disk, final, texts)
        if on_added is not None:
            on_added({name: copy.deepcopy(card) for name, card in merged.items() if name not in saved})
        if written and pending_events:
            versioned_batch = any(event.get("versioned") for event in pending_events)
            last = pending_events[-1]
            if versioned_batch:
                if changed_versions:
                    committed_events = list(pending_events)
                    if len(changed_versions) == 1 and last.get("stage") == "design_save_new":
                        with suppress(Exception):
                            speaker, version_id = changed_versions[0]
                            initial_card = initial.get(speaker)
                            initial_versions = initial_card.get("versions") if isinstance(initial_card, dict) else None
                            raw_before = initial_versions.get(version_id) if isinstance(initial_versions, dict) else None
                            saved_card = merged[speaker]["versions"][version_id]
                            if isinstance(saved_card, dict):
                                archived_before = (get_entry_with_current_candidate(raw_before)
                                                   if isinstance(raw_before, dict) else {})
                                committed_events[-1] = describe_candidate_transition(
                                    "design_save_new", archived_before, saved_card,
                                    versioned=bool(last.get("versioned")), step=last.get("step"))
            elif changed_cards:
                if len(changed_cards) == 1:
                    speaker, (candidates_committed, _active_committed) = next(iter(changed_cards.items()))
                    if candidates_committed:
                        committed_events = list(pending_events)
                        if last.get("stage") == "design_save_new":
                            with suppress(Exception):
                                raw_before = initial.get(speaker)
                                archived_before = (get_entry_with_current_candidate(raw_before)
                                                   if isinstance(raw_before, dict) else {})
                                committed_events[-1] = describe_candidate_transition(
                                    "design_save_new", archived_before, merged[speaker],
                                    versioned=bool(last.get("versioned")), step=last.get("step"))
                    elif last.get("stage") == "design_save_new":
                        with suppress(Exception):
                            pre_write = current.get(speaker)
                            before_card = pre_write if isinstance(pre_write, dict) else {}
                            committed_events = [describe_candidate_transition(
                                "design_save_new", before_card, merged[speaker],
                                versioned=bool(last.get("versioned")), step=last.get("step"))]
                else:
                    committed_events = list(pending_events)
        total_events = len(pending_skips) + len(committed_events)
        if total_events:
            seq_start = reserve_candidate_event_seqs(root, total_events)
    if pending_skips and committed_events:
        skip_events = []
        for index, (before, latest, versioned) in enumerate(pending_skips):
            with suppress(Exception):
                skip_events.append(describe_candidate_transition(
                    "save_merge_skip", before, latest, versioned=versioned,
                    seq=None if seq_start is None else seq_start + index))
        offset = len(pending_skips)
        record_candidate_events(
            root,
            skip_events + [
                {**event, "seq": None if seq_start is None else seq_start + offset + index}
                for index, event in enumerate(committed_events)
            ],
        )
    elif pending_skips:
        record_candidate_transitions(
            root,
            [("save_merge_skip", before, latest, versioned, None,
              None if seq_start is None else seq_start + index)
             for index, (before, latest, versioned) in enumerate(pending_skips)],
        )
    elif committed_events:
        record_candidate_events(
            root,
            [{**event, "seq": None if seq_start is None else seq_start + index}
             for index, event in enumerate(committed_events)],
        )
    return merged
