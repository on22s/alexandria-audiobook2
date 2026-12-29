"""Keep the voice of every name, and reset the lines that a replaced voice spoke, for programs that write
voice_config.json (#3674).

The routes do this in `routers.voices._apply_book_voice_update`.
"""
from contextlib import ExitStack, contextmanager, suppress
import json
import os
from typing import Any

from project import ProjectManager
from review_startup import get_safe_error
from speaker_identity import get_person_key, get_validated_alias_graph
from take_retention import admit_take_history_edit
from tts import (NARRATOR_SPELLINGS, _resolve_asset_path, get_configured_narrator_spelling, get_effective_saved_alias,
                 get_resolved_speaker, get_row_narrator_selection, get_voice_alias, get_voice_config_key,
                 resolve_flat_ensemble_members, voice_category)
from utils import file_lock
from voice_candidates import USED_BY_CATEGORY, get_voice_identity
from voice_manifest import get_resolved_adapter_path

UNREADABLE_LINES = (AttributeError, FileNotFoundError, PermissionError, TypeError, ValueError)


def _get_adapter(path, adapters, busy_folders):
    """The folder that the renderer loads. A renamed adapter keeps its old name in saved voices."""
    if path not in adapters:
        folder = os.path.dirname(path)
        adapters[path] = path
        if folder not in busy_folders:
            try:
                adapters[path] = get_resolved_adapter_path(
                    path if os.path.isabs(path) else _resolve_asset_path(path))
            except TimeoutError:  # one wait for the folder, not one for each of its adapters
                busy_folders.add(folder)
            except (OSError, ValueError):  # a rename was interrupted: compare the names as they are
                pass
    return adapters[path]


def _get_voice_sound(voice, adapters, busy_folders):
    kind = voice_category(voice)
    used = {field: value for field, value in voice.items()
            if value is not None and USED_BY_CATEGORY.get(field, kind) == kind}
    if used.get("adapter_path"):
        used["adapter_path"] = _get_adapter(used["adapter_path"], adapters, busy_folders)
        used.pop("adapter_id", None)  # a label; the renderer loads the path
    return get_voice_identity({"voice": "Ryan", **used, "type": kind})  # Ryan speaks for a preset without a name


def get_chunk_voice_sound(voice_inputs, *, adapters=None, busy_folders=None):
    """-> the sound of the voice that speaks the line, then the sounds of an ensemble's members.

    `voice_inputs` is the mapping returned by `ProjectManager.get_chunk_voice_inputs`.
    A program or review can move a line to another card, or store a card in another form,
    with no change to what the listener hears (Rule 15)."""
    resolved_adapters = {} if adapters is None else adapters
    resolved_busy = set() if busy_folders is None else busy_folders
    root_card, *member_cards = voice_inputs.values()
    if names := root_card.get("member_cards"):  # a card that several members use speaks once for each of them
        member_cards = [voice_inputs[name] for name in names]
    root, *members = [_get_voice_sound(voice, resolved_adapters, resolved_busy) for voice in (root_card, *member_cards)]
    for field in ("members", "member_cards"):  # their names; what they sound like follows
        root.pop(field, None)
    return [root, *sorted(members, key=lambda sound: repr(sorted(sound.items())))]


class _BookLines(ProjectManager):
    """The lines of one book, for a caller that holds them. It compares what a line sounds like."""
    def __init__(self, root):
        super().__init__(root, create_audio_dir=False)
        self.lock_error = None  # why the lines could not be locked
        self._rows = None
        self._adapters = {}
        self._busy_folders = set()

    def get_rows(self):
        if self._rows is None:
            self._rows = self._get_saved_chunk_rows_locked() if os.path.lexists(self.chunks_path) else []
        return self._rows

    def get_speakers(self):
        """Every name that speaks a line. The Editor can give a line a name that the script doesn't have.

        Lines that could not be locked are read too: a list that is a moment old is better than none."""
        try:
            return [row["speaker"] for row in self.get_rows() if isinstance(row.get("speaker"), str)]
        except (*UNREADABLE_LINES, OSError):  # `reset_replaced_voice_lines_locked` prints the warning
            return []

    def get_chunk_voice_inputs(self, voices, chunk, index):
        """-> the sound of the voice that speaks the line, then the sounds of an ensemble's members.

        The fields come from the renderer's own reader. A program can move a line to another card,
        or store a card in another form, with no change to what the listener hears."""
        return get_chunk_voice_sound(
            super().get_chunk_voice_inputs(voices, chunk, index),
            adapters=self._adapters,
            busy_folders=self._busy_folders,
        )


def get_person_words(name: str) -> tuple[str, ...]:
    """Word tokens of `get_person_key(name)`: punctuation variants (`Pip.`/`pip`, `Mr. Smith`/`Mr Smith`)
    share words while space-split people (`ANNA BELL`/`ANN ABELL`) differ (#3699)."""
    return tuple(part for part in get_person_key(name) if any(ch.isalnum() for ch in part))


def is_same_person_card(name: str, card_name: str) -> bool:
    """Whether a card found by its spelling belongs to the person, and not to one whose name has the space elsewhere."""
    return name == card_name or bool(words := get_person_words(name)) and words == get_person_words(card_name)


def get_voice_card_entry(
    voices: dict | None,
    speaker: str,
    *,
    same_person_only: bool = False,
) -> tuple[str | None, Any]:
    """The single shared lookup of a saved voice card by speaker name (Rule 15).

    Returns ``(stored_key, entry)``. Exact keys are returned verbatim (including
    canonical ``None`` and malformed non-dict entries so exact-key validators
    keep failing loudly). When ``speaker`` is absent, resolves through
    ``tts.get_voice_config_key`` and returns only a valid dict card (so a
    damaged card under another spelling never closes or breaks ``speaker``).
    With ``same_person_only=True``, ignores a cross-person space-split match
    such as ``ANNA BELL`` for ``ANN ABELL``.
    """
    if not isinstance(voices, dict):
        return None, None
    if speaker in voices:
        return speaker, voices[speaker]
    key = get_voice_config_key(speaker, voices)
    if key not in voices and key in NARRATOR_SPELLINGS:  # the link of one spelling speaks for the other one too
        linked = get_configured_narrator_spelling(voices)
        key = linked if linked and get_effective_saved_alias(voices, linked, 0) else key
    if key in voices and isinstance(voices[key], dict):
        if same_person_only and not is_same_person_card(speaker, key):
            return None, None
        return key, voices[key]
    return None, None


def get_card_for_new_voice(voices, speaker, *, with_unused_strategy=False):
    """The saved card that a new voice of `speaker` goes on. A name without a card goes on with the versions, timelines and
    saved voices of another spelling of the person. A link stays on the card that has it.

    A narrator strategy runs on two spellings only, so a copy from another one could start it. A cast asks for it too
    (`with_unused_strategy`): it sets the strategy to global itself, and tells the user, whose page showed it."""
    found, card = get_voice_card_entry(voices, speaker)
    if found in (None, speaker):
        return card
    if get_person_key(found) != get_person_key(speaker):
        return None
    keeps_strategy = with_unused_strategy or found in NARRATOR_SPELLINGS
    skip = ("alias", "alias_of") if keeps_strategy else ("alias", "alias_of", "narrator_strategy")
    return {field: value for field, value in card.items() if field not in skip}


def get_speaking_name(name, voices):
    """The name whose card the renderer speaks a name with: its own, another spelling's or a linked one. None: no voice."""
    try:
        speaker = get_resolved_speaker(name, voices)
        if speaker in NARRATOR_SPELLINGS:  # a link of one spelling speaks for the other one too, if it leads to a voice
            with suppress(ValueError):
                speaker = (get_row_narrator_selection(voices, None, 0) or [speaker])[0]
        card = voices.get(speaker)
        if voice_category(card) == "ensemble":
            resolve_flat_ensemble_members(voices, card)
        return speaker if card else None
    except ValueError:  # a damaged card, links that form a loop, or an ensemble with a member that has no voice
        return None


def get_speaking_card(name, voices):
    """The card that the renderer speaks a name with. {}: the name has no voice."""
    speaker = get_speaking_name(name, voices)
    card = voices.get(speaker) or {}  # a narrator strategy counts on two spellings only, and a copy could be one of them
    return card if speaker in NARRATOR_SPELLINGS else {field: value for field, value in card.items() if field != "narrator_strategy"}


def get_spelling_links(voices, names):
    """-> {name: a card that links it to the card that speaks for it}, for each name with a voice and no card."""
    links = {}
    for name in names:
        speaker = get_speaking_name(name, voices)
        if speaker and name not in voices:
            target = get_voice_config_key(name, voices)
            links[name] = {"alias_of": target if target in voices else speaker, "seed": -1}
            if name == "NARRATOR" and links[name]["alias_of"] != "Narrator":
                # The link would speak for Narrator too. A copy speaks for this name alone.
                links[name] = get_speaking_card(name, voices)
    return links


def is_card_shared_by_chance(name, voices):
    """Whether several cards fit a name by its spelling, and speak for it only because they have one voice now."""
    if name in NARRATOR_SPELLINGS:  # these two find each other, whatever other cards there are
        return False
    unlike = {card: {"voice": card} for card in voices}
    return get_voice_config_key(name, voices) in voices and get_voice_config_key(name, unlike) not in voices


def get_voices_with_kept_names(before, after, names, failed=()):
    """The voices `after`, in which no name loses the voice or the shared card that it has in `before`.

    The renderer finds a name without a card by its spelling, and refuses to choose between two voices.
    So a card that a program adds can take the voice from other spellings, at once or when the user
    gives that card another voice. A link keeps it.
    A name in `failed` got no voice. If it had none, its new text must not become the voice of another name."""
    spoken = [name for name in names if get_speaking_name(name, before)]
    for speaker in {get_speaking_name(name, after) for name in spoken}.intersection(failed):
        if not get_speaking_name(speaker, before):
            after = {name: card for name, card in after.items() if name != speaker}
            after.update({speaker: before[speaker]} if speaker in before else {})
    links = get_spelling_links(before, spoken)
    linked = {name for name in spoken for key, card in [get_voice_card_entry(before, name)]
              if isinstance(card, dict) and get_voice_alias(card) and after.get(key) == card}  # they follow the link, like the name on the card
    kept = {name: links.get(name) or before[name] for name in spoken
            if not (speaker := get_speaking_name(name, after))
            or name not in after and (speaker != get_speaking_name(name, before) and name not in linked
                                      or is_card_shared_by_chance(name, after) and not is_card_shared_by_chance(name, before))}
    after = {**after, **kept}
    for link in links.values():  # two spellings of one name must not link to two names: the save refuses that
        card = after.get(link.get("alias_of"))
        if isinstance(card, dict) and card.get("alias_of"):
            link["alias_of"] = card["alias_of"]
    try:
        get_validated_alias_graph({name: card["alias_of"] for name, card in after.items()
                                   if isinstance(card, dict) and card.get("alias_of")})
        for name in kept:
            if name not in links:
                continue
            current, seen = name, set()
            for _ in range(16):
                if current in seen:
                    raise ValueError(f"alias cycle reached from {name}")
                seen.add(current)
                card = after.get(current)
                alias = get_voice_alias(card) if isinstance(card, dict) else None
                if alias is None:
                    break
                current = alias
            else:
                raise ValueError(f"alias chain exceeded 16 hops from {name}")
    except ValueError:  # another spelling links to someone else or closes a legacy loop. A copy needs no link
        after.update({name: get_speaking_card(name, before) for name in kept if name in links})
    return after


@contextmanager
def lock_book_lines(root):
    """Hold the lines of a book: after its book lock, before the lock of its voice file.

    -> a manager of its own, so the thread lock that guards a shared one is not needed.
    Lines that are busy or cannot be locked do not stop the program. It keeps the voices it made,
    and `reset_replaced_voice_lines_locked` prints the warning.
    """
    lines = _BookLines(root)
    with ExitStack() as locks:
        try:
            locks.enter_context(admit_take_history_edit(root))
            locks.enter_context(file_lock(lines.chunks_path))
        except (OSError, ValueError) as error:  # ValueError: damaged history settings or book journal
            lines.lock_error = error
        yield lines


def reset_replaced_voice_lines_locked(lines, before, after):
    """Reset every line that sounds different with the voices `after` than with `before`.

    The caller holds `lock_book_lines` until `after` is saved. Lines or cards that cannot be
    read reset nothing and print a warning: the program keeps the voices it made, and a damaged
    line list stays as it is, so that the user can still restore it.
    """
    json.dumps(after, ensure_ascii=False).encode("utf-8")  # raises for voices that the caller cannot save
    error, reset = lines.lock_error, []
    if error is None:
        try:
            reset = lines._apply_voice_timeline_audio_invalidation_locked(before, after, chunks=lines.get_rows())
        except UNREADABLE_LINES as unreadable:
            error = unreadable
    if error is not None:
        print(f"WARNING: The rendered lines could not be checked: {get_safe_error(error)}. "
              "Render the lines of every changed voice again.")
    elif reset:
        print(f"{len(reset)} lines have a new voice. Render them again.")
