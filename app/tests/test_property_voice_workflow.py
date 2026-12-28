"""Random books and random steps of a user, with one rule for the voices (#3699, #3728, #3729, #3752, #3772, #3841, #3846).

The steps go through the real routes, the real save of the Voices tab and the real persona run. After each step:

* Reading writes nothing.
* A voice, a link, a version, a timeline, a Ready tick and finished audio stay as they are, except for the character that
  the step names. A run for "all characters" names each character without a link, because its label says "regenerate".
* An edit of a detail (Ready, presentation, approval, a recovered draft) changes no voice, also not that of its character.
* A line loses its finished audio only if it sounds different, and it always does then.
* The start of the audio finds one voice for each person, and a run makes at most one voice for a person.
* After a run, each character that it covers has a voice, and a preset is not one. A run for one character makes a new voice,
  unless another spelling of the name has lines too and speaks with the same card.
* A run comes to its end, unless a person already has two voices or the links of the user contradict each other.

What the user decided stays a decision. Then a name can get two voices, or none, and the test does not count that:

* The step gives one spelling, or a name that it is linked to, another voice or link.
* The saved links of two spellings lead to different people, or in a circle.
* A saved link leads to a name without a card. It starts to speak when that name gets one, and then its lines are new.
* A saved link leads to a card that has no voice, and its name has no lines. No run can make a voice for that card.
  An old `alias` gives way to a new voice there, unless the user chose a stock voice for the other card.
* The step names a spelling without a card, and the saved link of another spelling speaks for it.

The renderer reads the near names ANN ABELL and ANNA BELL as one name if one of them has no card. So these three points
hold for both of them together. If both have a card and their voices differ, it finds none for a third spelling such as
Anna Bell. It also finds none if the nearest spelling has a damaged card. The test does not count what follows from that.

Three smaller things are not counted either: finished audio of the character whose voice, link, seed, style or draft the step
edits, two voices after a cancelled run, and old audio after a run that says that it could not check the finished lines.

Synthetic names only. `python -m tests.test_property_voice_workflow SEED BOOKS STEPS` runs more books.
"""
from __future__ import annotations

import collections
import contextlib
import copy
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import core
from core import AppError, handle_app_error
import generate_personas as gp
import elinalise_advanced_personas
import elinalise_persona_llm
from tests.refactor_patch_helpers import patch_family
from project import ProjectManager
from replaced_voice_lines import get_speaking_card, get_speaking_name
from routers import voice_library as vl, voices as rv
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from speaker_identity import get_main_speaker_identity_key, get_speaker_identity_key
from speaker_traits import get_persona_state_targets
from tests import hypothesis_profile
from tests.test_persona_run_voice_rule import get_sound
from tests.test_voice_design_text_range import FakeEngine, run_main
import tts
from voice_collisions import get_person_key, get_split_people, get_timed_voices

# A card has the fields that the Voices tab saves. The Editor takes a missing style for another voice than an empty one.
FIELDS = {"voice": "Ryan", "character_style": "", "default_style": ""}
TENOR = {**FIELDS, "type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7}
ALTO = {**FIELDS, "type": "lora", "adapter_id": "dark_alto", "adapter_path": "lora_models/dark_alto", "seed": 11}
CLONE = {**FIELDS, "type": "clone", "ref_audio": "designed_voices/a.wav", "ref_text": "Bring the second lantern.",
         "description": "Warm natural voice.", "seed": 7}
PRESET = {**FIELDS, "type": "custom", "voice": "Aiden", "seed": "-1"}  # what the Voices tab saves for a name without a voice
VOICES = (
    TENOR, ALTO, CLONE, PRESET, PRESET,
    {**PRESET, "voice": "Serena", "seed": 7},
    {**FIELDS, "type": "design", "description": "Bright clear voice.", "seed": 7},
    {**TENOR, "seed": None},
    {**TENOR, "ready": True, "voice_presentation": "male"},
    {**TENOR, "style_timeline": [{"from_index": 0, "character_style": "Hushed"}]},
    {**TENOR, "versions": {"storm": ALTO}, "version_timeline": [{"from_index": 2, "version_id": "storm"}]},
    {**CLONE, "candidates": [{**CLONE, "candidate_id": "c1"}, {**ALTO, "candidate_id": "c2"}], "active_candidate": "c1"},
)
PEOPLE = (("Jose", "JOSE", "JOSÉ", "José", "Jose\u0301"), ("Maria", "MARIA", "María"), ("Narrator", "NARRATOR", "narrator"),
          ("Pip", "PIP"), ("ANNA BELL", "Anna Bell"), ("ANN ABELL",), ("TOM",), ("BOB",))
RUNS = {"all": [], "unset": ["--new-only"], "one": ["--speaker"], "advanced": ["--advanced"], "advanced_unset": ["--advanced", "--new-only"]}
EDITS = ("presentation", "ready", "approve", "seed", "voice", "link", "style", "recover")
DETAILS = ("open", "echo", "cast", "presentation", "ready", "approve", "recover")
STEPS = ("open", "autosave", "echo", "cast", *EDITS, *RUNS, "cancelled run", "failed run")
KEPT = ("versions", "version_timeline", "style_timeline", "candidates", "alias", "alias_of", "ready", "narrator_strategy", "voice_presentation")
PAGE_FIELDS = ("type", "voice", "adapter_id", "adapter_path", "ref_audio", "ref_text", "description", "character_style", "default_style",
               "voice_presentation", "ready", "seed", "members", "style_timeline", "version_timeline")


def make_book(rng: random.Random) -> tuple[list[str], dict]:
    """Up to four people with up to three spellings each. A person mostly has the same voice on each card."""
    people = rng.sample(PEOPLE, rng.randint(1, 4))
    names = [name for person in people for name in person]
    speakers = [name for person in people for name in rng.sample(person, rng.randint(1, min(3, len(person))))]
    cards = {}
    for person in people:
        voice = rng.choice(VOICES)
        for name in rng.sample(person, min(rng.choice((0, 1, 1, 2, 3)), len(person))):
            kinds = [voice] * 11 + [rng.choice(VOICES)] * 2 + [PRESET] * 3 + [{"alias_of": rng.choice(names)}] * 2 + [{"alias": rng.choice(names)}] * 2
            kinds += [{**voice, "alias": rng.choice(names)}, {**PRESET, "alias_of": rng.choice(names)}]  # a voice or a preset under a link
            kinds += [{**FIELDS, "type": "ensemble", "members": [rng.choice([other for other in names if other != name] or ["GUARD"])], "seed": 7}, {"voice_status": "approved"}]
            if name not in speakers:
                kinds.append(rng.choice(("broken", None, 7)))  # a damaged card of a spelling without lines
            cards[name] = copy.deepcopy(rng.choice(kinds))
    if rng.random() < .25:
        cards["GUARD"] = {"alias_of": rng.choice(names)}  # the user linked somebody else to a spelling
    if rng.random() < .3:
        speakers.append("GUARD")
    rng.shuffle(speakers)
    return speakers, cards


def get_linked(cards: dict, name: str) -> list[str]:
    """The names whose card this card speaks with: a link, or the members of an ensemble."""
    card = cards.get(name)
    if not isinstance(card, dict):
        return []
    link = tts.get_voice_alias(card)
    return [link] if link else list(tts.get_ensemble_member_names(card)) if tts.voice_category(card) == "ensemble" else []


def get_reach(cards: dict, name: str) -> set[str]:
    """All names whose card has a say in the voice of the name."""
    reach, todo = set(), [name]
    while todo:
        for found in {current := todo.pop(), tts.get_voice_config_key(current, cards)} - reach:
            reach.add(found)
            todo += get_linked(cards, found)
            if tts.is_narrator_name(found):
                todo += ["NARRATOR", "Narrator"]  # a link of one of them also speaks for the others
    return reach


def get_names_with_two_decisions(cards: dict, speakers: list[str]) -> set[str]:
    """The names (`get_speaker_identity_key`) whose spellings the user linked to different people, or to a name without a card.

    Also a spelling for which the renderer finds no card, although another card has the name.
    """
    decided = {get_person_key(name) for name in cards
               if (link := tts.get_voice_alias(cards[name] if isinstance(cards[name], dict) else {}))
               and any(not isinstance(cards.get(end), dict) for end in get_reach(cards, link) if end not in ("NARRATOR", "Narrator") or end == link)}
    decided |= {get_person_key(name) for name in cards if get_linked(cards, name) and get_sound(cards, {"speaker": name, "text": "A line."}, 0) is None}
    decided |= {get_person_key(name) for name in speakers if not isinstance(cards.get(tts.get_voice_config_key(name, cards)), dict)
                and any(isinstance(card, dict) and get_speaker_identity_key(other) == get_speaker_identity_key(name) for other, card in cards.items())}
    ends = collections.defaultdict(set)
    shared = {get_main_speaker_identity_key(name) for name in speakers if name not in cards}  # the renderer asks all cards with this key
    for name in {*speakers, *(name for name in cards if get_main_speaker_identity_key(name) in shared)}:
        try:
            ends[get_person_key(name)].add(get_person_key(get_speaking_name(name, cards) or tts.get_resolved_speaker(name, cards)))
        except ValueError:  # the links form a circle
            decided.add(get_person_key(name))
    return {get_speaker_identity_key("".join(person)) for person in decided | {person for person, found in ends.items() if len(found) > 1}}


def get_names_with_a_dead_end(cards: dict, speakers: list[str]) -> set[str]:
    """The names (`get_speaker_identity_key`) with a spelling that the user linked to a card without a voice and without lines.

    If that card is of the same person, a run can still give it the voice of another spelling that has lines and no link.
    """
    shared = {get_main_speaker_identity_key(name) for name in speakers if name not in cards}
    names = {*speakers, *(name for name in cards if get_main_speaker_identity_key(name) in shared)}
    unlinked = {get_person_key(name) for name in speakers if not get_linked(cards, name)}
    return {get_speaker_identity_key(name) for name in names if get_linked({name: cards.get(tts.get_voice_config_key(name, cards))}, name)
            and (end := get_speaking_name(name, cards)) not in speakers and not tts.voice_is_set(get_speaking_card(name, cards))
            and not (end and get_person_key(end) == get_person_key(name) in unlinked)}


def is_spoken_for(cards: dict, name: str) -> bool:
    """Whether the name has no card and speaks through the saved link of another spelling, with a real voice or as a near name."""
    return name not in cards and any(
        get_speaker_identity_key(other) == get_speaker_identity_key(name) and get_linked(cards, other)
        and (tts.voice_is_set(get_speaking_card(other, cards)) or get_person_key(other) != get_person_key(name)) for other in cards)


def may_links_stop_a_run(cards: dict) -> bool:
    """Whether links form a circle of different names, or lead from the spellings of one name to two names.

    Looked up by hand, so that a wrong refusal can't prove itself. Two spellings that differ only by case and lead to each
    other give this person no voice, but they must not take the run from everybody else.
    """
    links = [(name, card["alias_of"]) for name, card in cards.items() if isinstance(card, dict) and card.get("alias_of")]
    for get_key, is_own_name_an_end in ((get_main_speaker_identity_key, True), (get_speaker_identity_key, False)):  # the first keeps accents apart
        ends = collections.defaultdict(set)
        for name, link in links:
            if is_own_name_an_end or get_key(link) != get_key(name):
                ends[get_key(name)].add(get_key(link))
        if any(len(found) > 1 for found in ends.values()):
            return True
        for start in ends if is_own_name_an_end else ():
            key, seen = start, set()
            while key in ends and key not in seen and ends[key] != {key}:
                seen.add(key)
                [key] = ends[key]
            if key in seen:
                return True
    return False


def is_in_circle(cards: dict, name: str) -> bool:
    try:
        tts.get_resolved_speaker(name, cards)
    except tts.VoiceAliasResolutionError:
        return True
    return False


class Book:
    """One book on disk with the routes of the Voices tab and the Editor."""

    def __init__(self, folder: str, speakers: list[str], cards: dict):
        self.root, self.speakers, self.printed = Path(folder), speakers, []
        grows_up = next((name for name in speakers if not tts.is_narrator_name(name)), None)
        self.script = [{"speaker": name, "text": f"This is {age} line number {number} here.",
                        **({"speaker_gender": "male", "speaker_age_group": age} if name == grows_up else {})}
                       for name in speakers for age in ("teen", "adult") for number in range(11 if name in (grows_up, speakers[0]) else 2)]
        self.finished = [{"id": index, "uid": f"u{index}", **row, "status": "done", "audio_path": f"voicelines/{index}.mp3"}
                         for index, row in enumerate(self.script)]
        self.states = get_persona_state_targets(self.script)
        for name, data in (("annotated_script", self.script), ("voice_config", cards), ("config", {}),
                           ("state", {"active_book_id": "book", "book_generation": "one"}),
                           ("voice_library", {"favorites": [], "casts": {"series": {"members": {}}}, "shared": {}})):
            self.write(name, data)
        app = FastAPI()
        app.add_exception_handler(AppError, handle_app_error)
        app.include_router(rv.router)
        app.include_router(vl.router)
        self.client = TestClient(app)

    @contextlib.contextmanager
    def patched(self):
        paths = {"SCRIPT_PATH": "annotated_script", "VOICE_CONFIG_PATH": "voice_config", "VOICE_LIBRARY_PATH": "voice_library"}
        with contextlib.ExitStack() as stack:
            for module, names in ((vl, paths), (core, ["VOICE_LIBRARY_PATH"])):
                for name in names:
                    stack.enter_context(patch.object(module, name, str(self.root / f"{paths[name]}.json")))
            for name in paths:
                stack.enter_context(patch_family(VOICE_ROUTE_MODULES, name, str(self.root / f"{paths[name]}.json")))
            stack.enter_context(patch_family(VOICE_ROUTE_MODULES, "project_manager", ProjectManager(str(self.root))))
            stack.enter_context(self.client)
            yield self

    def write(self, name, data):
        (self.root / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")

    def read(self, name="voice_config"):
        data = json.loads((self.root / f"{name}.json").read_text(encoding="utf-8"))
        return data.get("chunks", data) if name == "chunks" and isinstance(data, dict) else data

    def open_page(self) -> dict:
        page = self.client.get("/api/voice_config/snapshot").raise_for_status().json()
        return {**page, "rows": {row["name"]: row for row in page["voices"]}}

    def save(self, page: dict, items: dict) -> None:
        """A refused save is fine if it leaves everything as it is."""
        with contextlib.suppress(AppError, ValueError):
            rv._apply_voice_save({name: rv.VoiceConfigItem.model_validate(item) for name, item in items.items()}, page["revision"], page["book_token"])

    def run_personas(self, arguments: list[str], *, cancel=0, fail=0) -> tuple[list[str], str]:
        """-> the names with a new persona, and how the run ended"""
        engine, previews, designed = FakeEngine(str(self.root)), [], []
        make_preview = engine.generate_voice_design

        def preview(description, sample_text):
            previews.append(sample_text)
            if len(previews) == cancel:
                raise KeyboardInterrupt
            if len(previews) == fail:
                raise RuntimeError("no preview")
            return make_preview(description, sample_text)

        def reply(_client, _model, _system, build_prompt, evidence, _params, label, **_options):
            designed.append(label.removeprefix("PERSONA ").removeprefix("COMPILE ").split("/")[0].split(" (")[0])
            offered = re.search(r'"reference_sample": ("(?:[^"\\]|\\.)*")', build_prompt(evidence))
            return {"description": "Bright clear voice.", "ref_text": json.loads(offered[1]) if offered else "This is teen line number 1 here."}

        engine.generate_voice_design = preview
        try:
            with patch("builtins.print", lambda *values, **_options: self.printed.append(" ".join(map(str, values)))), \
                    patch_family((elinalise_persona_llm, elinalise_advanced_personas), "call_llm_for_object", return_value={}):
                run_main(str(self.root), arguments, engine=engine, reply=reply)
        except (SystemExit, RuntimeError, ValueError, KeyboardInterrupt) as stopped:
            return designed, f"{type(stopped).__name__}: {stopped}"
        return designed, ""


def take_step(book: Book, page: dict, before: dict, step: str, name: str, rng: random.Random) -> tuple[set[str], list[str], str]:
    """-> the names that the step names, the names with a new persona, and how a run ended"""
    match step:
        case "open":
            return set(), [], ""
        case "autosave":  # the page saves its preset for every empty row
            empty = {found: PRESET for found, row in page["rows"].items() if not row["config"]}
            if empty:
                book.save(page, empty)
            return set(empty), [], ""
        case "echo":  # the page sends back what it shows
            items = {}
            for found, row in page["rows"].items():
                if card := row["config"]:
                    items[found] = {field: card[field] for field in PAGE_FIELDS if card.get(field) is not None}
                    items[found].update(alias_of=tts.get_voice_alias(card), ready=bool(card.get("ready")), voice_presentation=card.get("voice_presentation") or "")
                    if found not in before:
                        items[found].setdefault("seed", "-1")
            if items:
                book.save(page, items)
            return set(), [], ""
        case "cast":
            if name != "GUARD":
                vl._save_voice_library_sync(vl.LibrarySaveRequest(cast="series", characters=[name], cast_specific=[]))
            return set(), [], ""
        case "presentation":
            book.save(page, {name: {"voice_presentation": rng.choice(("male", "female"))}})
        case "ready":
            book.save(page, {name: {"ready": rng.random() < .5}})
        case "seed":
            book.save(page, {name: {"seed": rng.choice((9, 13))}})
        case "voice":
            book.save(page, {name: {"type": "custom", "voice": rng.choice(("Ryan", "Serena"))}})
        case "link":
            book.save(page, {name: {"alias_of": rng.choice((None, *book.speakers))}})
        case "approve":
            book.client.post(f"/api/voices/{name}/approval", json={"voice_status": "approved"})
        case "style":
            line = rng.choice([row for row in book.finished if row["speaker"] == name])
            book.client.post(f"/api/voices/{name}/style_timeline", json={"from_index": line["id"], "from_uid": line["uid"], "character_style": "Hushed"})
        case "recover":
            if name in book.states:
                draft = {"description": "Warm adult voice.", "ref_text": "This is adult line number 1 here."}
                book.client.post("/api/persona/recover", json={"speaker": name, "state_version": book.states[name][-1]["version_id"],
                                                               "book_token": page["book_token"], "persona_json": json.dumps(draft), "resume": False})
        case _:
            arguments = list(RUNS.get(step) or (rng.choice(([], ["--new-only"], ["--advanced"])) if step.endswith(" run") else []))
            designed, end = book.run_personas(arguments + [name] * (step == "one"), cancel=rng.randint(1, 2) * (step == "cancelled run"),
                                              fail=rng.randint(1, 2) * (step == "failed run"))
            if step == "one":  # one person: the other spellings without a voice get the new one too
                same_person = {found for found in book.speakers if get_person_key(found) == get_person_key(name)}
                return {name, *(found for found in same_person if not tts.voice_is_set(get_speaking_card(found, before)) and not tts.get_voice_alias(before.get(found) or {}))}, designed, end
            if "--new-only" not in arguments:
                return {found for found in book.speakers if not tts.get_voice_alias(before.get(found) or {})}, designed, end
            named = {found for found, row in page["rows"].items() if row["persona_pending"]}
            if "--advanced" in arguments:
                named |= {found for found in book.speakers
                          if gp.get_pending_state_targets(book.script, found, page["rows"][found]["config"], True)}
            return named, designed, end
    return {name}, [], ""


def has_kept(field: str, old, new, *, is_run=False) -> bool:
    """A card may get more versions and saved voices. It never loses one, but a run may make the voice of a state again."""
    match field:
        case "versions":
            return isinstance(new, dict) and all(name in new and (new[name] == voice or is_run and name.startswith("state_")) for name, voice in old.items())
        case "candidates":
            return {found.get("candidate_id") for found in old} <= {found.get("candidate_id") for found in new or []}
        case "style_timeline" | "version_timeline":  # a save adds the lasting ID of the line
            return [{**found, "from_uid": None} for found in old] == [{**found, "from_uid": None} for found in new or []]
    return old == new


def get_faults(book: Book, step: str, name: str, before: dict, named: set[str], designed: list[str], end: str) -> list[tuple]:
    after, rows, faults = book.read(), book.read("chunks"), []
    is_run = step in RUNS or step.endswith(" run")
    may_change = {"style": {"style_timeline"}, "recover": {"versions"}, "link": {"alias", "alias_of"}, "one": {"alias"}}.get(step, {step})
    sounds = [(row["speaker"], get_sound(before, row, index), get_sound(after, row, index)) for index, row in enumerate(book.finished)]
    silent = {found for found in {*book.speakers, *before} if get_sound(before, {"speaker": found, "text": "A line."}, 0) is None}
    if is_run:  # a saved link stays, so a preset without lines at its end gets the new voice of the person
        named = named | {last for link in book.speakers if link not in designed and get_linked(before, link) and (last := get_speaking_name(link, before)) not in (None, *book.speakers)
                         and get_person_key(last) == get_person_key(link) and not tts.voice_is_set(before[last])}
    decided = get_names_with_two_decisions(before, book.speakers)
    edited = {get_speaker_identity_key(name)} if step in (*EDITS, "one") else set()  # near names too: the renderer reads them as one name
    remade = {found for found, card in before.items() if is_run and isinstance(card, dict) and card.get("alias") and not card.get("alias_of")
              and get_speaking_name(found, before) not in book.speakers
              and not tts.voice_is_set(speaking := get_speaking_card(found, before)) and not speaking.get("voice")}

    for found, card in before.items():
        new = after.get(found)
        if found in remade:
            continue
        if not isinstance(card, dict) or found in named:
            if found in named and isinstance(card, dict) and found not in silent:
                faults += [(f"the card that the step names lost {field}", found) for field in KEPT
                           if card.get(field) and field not in may_change and not (field == "voice_presentation" and step == "presentation")
                           and not has_kept(field, card[field], (new or {}).get(field), is_run=is_run)]
        elif found not in after or new != card and not (is_run and found in silent):
            fields = {field for field in {*card, *(new or {})} if card.get(field) != (new or {}).get(field)}
            # The unedited page may write the default of an empty field and the lasting IDs of the lines.
            # It writes an old `alias` as `alias_of`.
            if step != "echo" or tts.get_voice_alias(card) != tts.get_voice_alias(new) or any(
                    card.get(field) and not has_kept(field, card[field], (new or {}).get(field)) for field in fields - {"alias"}):
                faults.append(("a card that the step does not name changed", found, sorted(fields)))
    faults += [("a card that nobody asked for", found) for found in after.keys() - before.keys() - named if not is_run]

    could_check = "could not be checked" not in "".join(book.printed)
    for index, (speaker, old, new) in enumerate(sounds):
        if old is None:
            continue
        is_decided, reach, is_reset = get_speaker_identity_key(speaker) in decided, get_reach(before, speaker), rows[index]["status"] != "done"
        is_named = speaker in named or bool(reach & named) or bool(edited & {*map(get_speaker_identity_key, reach | get_reach(after, speaker))})
        if new is None:
            # A near name is linked to the character with the new voice, so the two near names have two voices now.
            is_near = any(name in get_reach(before, near) for near in before if get_speaker_identity_key(near) == get_speaker_identity_key(speaker))
            if not (is_named and step in ("voice", "link") or is_near and step in ("voice", "link", "one")) and not is_decided:
                faults.append(("the voice is gone", speaker, index))
        elif new != old:
            if (step in DETAILS or not is_named) and not is_decided and not reach & remade:
                faults.append(("another voice, and nobody chose it", speaker, index, old, new))
            if not is_reset and could_check:
                faults.append(("the finished audio has the old voice", speaker, index))
        elif is_reset and not (is_named and step in EDITS and step not in ("presentation", "ready", "approve")) and not any(
                get_linked(before, link) and get_speaking_name(link, before) is None and get_speaking_name(link, after) for link in reach | get_reach(after, speaker)):
            faults.append(("finished audio is gone, and the voice is the same", speaker, index))

    def get_split(cards):
        return {get_person_key(found) for found in book.speakers if get_split_people(get_timed_voices(cards, str(book.root)), book.speakers, [found])}

    was_split = get_split(before)
    if end and (step in RUNS or "alias registry" in end) and not was_split:
        if not may_links_stop_a_run(before):
            faults.append(("the run stopped", end))
    others = [found for found in book.speakers if found != name and get_person_key(found) == get_person_key(name)]
    first = {"speaker": name, "text": "A line."}  # a version of the user can speak all later lines
    if step == "one" and (all(old == new for speaker, old, new in [*sounds, (name, get_sound(before, first, 0), get_sound(after, first, 0))] if speaker == name) or not any(
            tts.voice_is_set(card := get_speaking_card(found, before)) or card.get("version_timeline") or get_linked(before, tts.get_voice_config_key(found, before))
            and get_person_key(get_speaking_name(found, before) or "") != get_person_key(name) for found in others)):
        edited = set()  # the run had to give the whole person one voice
    chosen = decided | edited | get_names_with_two_decisions(before, [*book.speakers, *before])  # the start also asks about cards without lines
    follows = {found for found in {*book.speakers, *before} if step in (*EDITS, "one") and name in get_reach(before, found)}  # the user linked them to the name
    chosen |= {get_speaker_identity_key(found) for found in follows if edited or get_person_key(found) != get_person_key(name)}
    chosen |= get_names_with_a_dead_end(before, book.speakers) if is_run else set()
    # The start also counts a card without lines if a spelling has no card. Nothing sounds wrong if one card speaks for all of them.
    chosen |= {get_speaker_identity_key("".join(person)) for person in get_split(after) if is_run and len(
        {get_speaking_name(found, after) or found for found in book.speakers if get_person_key(found) == person}) == 1}
    faults += [("two voices for one person", person) for person in get_split(after) - was_split
               if step != "cancelled run" and get_speaker_identity_key("".join(person)) not in chosen]
    if is_run:
        faults += [("the run closed a circle of links", found) for found in book.speakers if is_in_circle(after, found) and not is_in_circle(before, found)]
        if may_links_stop_a_run(after) and not may_links_stop_a_run(before):
            faults.append(("the run saved links that stop the next run",))
    if step in RUNS and not end:  # a preset is not a voice yet
        dead_ends = get_names_with_a_dead_end(before, book.speakers)
        for found in [name] if step == "one" else book.speakers:
            person = get_speaker_identity_key(found)
            if person in dead_ends or step != "one" and tts.voice_is_set(before.get(found) or {}) and all(old == new for speaker, old, new in sounds if speaker == found):
                continue  # an own voice may stay
            is_alone = not any(other != found and get_speaker_identity_key(other) == person for other in book.speakers)
            if found in designed or person in decided or get_linked({found: before.get(tts.get_voice_config_key(found, before))}, found) or (
                    step == "one" and is_spoken_for(before, found)):
                continue
            line = {"speaker": found, "text": "A line."}
            if step != "one" and any(tts.voice_is_set(get_speaking_card(other, after)) and get_sound(after, line, 0) == get_sound(after, {**line, "speaker": other}, 0)
                                     for other in book.speakers if get_person_key(other) == get_person_key(found)):
                continue  # the person has one voice, and one of the cards says so
            if step == "one" and is_alone or not tts.voice_is_set(get_speaking_card(found, after)):
                faults.append(("the run made no voice", found))
    if is_run and not end:
        counts = collections.Counter(get_person_key(found) for found in set(designed))
        faults += [("one person designed twice", person) for person, count in counts.items() if count > 1 and person not in was_split and get_speaker_identity_key("".join(person)) not in decided]
    return faults


def run_book(rng: random.Random, speakers: list[str], cards: dict, plan: list[tuple[str, int]]) -> list[tuple]:
    """Take all steps, and return the faults of the first step that has one."""
    with tempfile.TemporaryDirectory(prefix="voice-workflow-") as folder, Book(folder, speakers, cards).patched() as book:
        for step, number in plan:
            name, before = speakers[number % len(speakers)], book.read()
            book.write("chunks", book.finished)
            page = book.open_page()
            book.printed.clear()
            if book.read() != before or book.read("chunks") != book.finished:
                return [("reading wrote something", step)]
            faults = get_faults(book, step, name, before, *take_step(book, page, before, step, name, rng))
            if faults:
                return [(fault, step, name, speakers, before, book.read()) for fault in faults]
    return []


def run_random_book(seed: int, step_count: int) -> list[tuple]:
    rng = random.Random(seed)
    speakers, cards = make_book(rng)
    return run_book(rng, speakers, cards, [(rng.choice(STEPS), rng.randrange(20)) for _ in range(step_count)])


class VoiceWorkflowPropertyTests(unittest.TestCase):
    @example(seed=494, step_count=6)
    @example(seed=5635, step_count=4)
    @example(seed=1, step_count=8)
    @given(seed=st.integers(min_value=0, max_value=1_000_000), step_count=st.integers(min_value=1, max_value=6))
    def test_no_step_changes_a_voice_that_it_does_not_name(self, seed, step_count):
        self.assertEqual([], run_random_book(seed, step_count)[:1])

    def test_books_that_once_broke_the_rule(self):
        """Found by the random books. The step is for the first speaker."""
        states = {**TENOR, "versions": {"storm": ALTO}, "version_timeline": [{"from_index": 2, "version_id": "storm"}]}
        for label, step, speakers, cards in (
                ("two spellings lead to each other, and somebody else needs a voice", "all", ["TOM", "Jose", "JOSE"],
                 {"Jose": {"alias_of": "JOSE"}, "JOSE": {"alias_of": "Jose"}}),
                *((f"nobody can give the card of an older spelling a voice: {step}", step, ["María"], {"Maria": card})
                  for card in (PRESET, {"voice_status": "approved"}, "text", None) for step in ("unset", "all", "one", "advanced")),
                ("the user names a character that has the voice of an older spelling", "one", ["María", "TOM"], {"Maria": TENOR}),
                *((f"the user names one of two spellings with a preset: {step}", step, [first, second, "TOM"], {first: PRESET, second: PRESET})
                  for step in ("one", "all", "unset", "advanced") for first, second in (("Pip", "PIP"), ("JOS\u00c9", "Jose"), ("NARRATOR", "Narrator"))),
                *((f"the user names the spelling without a card: {step}", step, ["PIP", "Pip"], {"Pip": card})
                  for card in (PRESET, {"voice_status": "approved"}) for step in ("one", "all", "unset", "advanced")),
                ("the user names a narrator, and none with lines has a card", "one", ["NARRATOR", "narrator", "TOM"], {"Narrator": PRESET, "TOM": {"alias_of": "Narrator"}}),
                ("the user names a spelling, and none with lines has a card", "one", ["Jose", "JOSE"], {"JOS\u00c9": PRESET, "Jos\u00e9": PRESET}),
                ("an old link of another spelling does not hold back the named one", "one", ["Pip", "TOM"], {"PIP": {"alias": "TOM"}, "Pip": CLONE, "TOM": TENOR}),
                ("a saved link of another spelling does not hold back the named one", "one", ["narrator"],
                 {"Narrator": CLONE, "NARRATOR": {**PRESET, "alias_of": "Narrator"}, "narrator": ALTO}),
                ("an old link leads from a voice to the named spelling", "one", ["Jose", "JOSE"], {"Jose": PRESET, "JOSE": {**TENOR, "alias": "Jose"}}),
                *((f"an old link leads from a voice to somebody without one: {step}", step, ["TOM", "BOB"], {"TOM": card, "BOB": {**TENOR, "alias": "TOM"}})
                  for card in (PRESET, {"voice_status": "approved"}) for step in ("all", "advanced", "failed run")),
                *((f"an old link leads to the stock voice of somebody without lines: {step}", step, ["BOB"], {"TOM": PRESET, "BOB": {**card, "alias": "TOM"}})
                  for card in ({}, ALTO) for step in ("all", "unset", "advanced")),
                *((f"an old link leads from a voice to that of somebody without lines: {step}", step, ["BOB"],
                   {"TOM": {key: value for key, value in TENOR.items() if key != "voice"}, "BOB": {**ALTO, "alias": "TOM"}}) for step in ("all", "advanced")),
                ("an old link leads from a voice to another spelling without one", "advanced_unset", ["MARIA", "Maria"],
                 {"Maria": {"voice_status": "approved"}, "MARIA": {**TENOR, "alias": "Maria"}}),
                ("old links lead from narrator to narrator and on to somebody without a voice", "all", ["NARRATOR", "Narrator", "narrator", "TOM"],
                 {"TOM": {"voice_status": "approved"}, "NARRATOR": {**TENOR, "alias": "narrator"}, "narrator": {**TENOR, "alias": "TOM"}}),
                *((f"a saved link ends at a preset of the same person, and the third spelling has a card or none: {step}", step, [linked, third],
                   {linked: {field: end}, end: PRESET, **card})
                  for linked, end, third in (("MARIA", "Maria", "Mar\u00eda"), ("NARRATOR", "Narrator", "narrator")) for card in ({}, {third: PRESET})
                  for field in ("alias_of", "alias") for step in ("all", "unset", "one", "advanced")),
                *((f"a saved link rules out a link between two other spellings: {step}", step, ["JOS\u00c9", "Jose\u0301", "Jos\u00e9"],
                   {"Jose": PRESET, "Jose\u0301": {"alias_of": "Jose"}}) for step in ("all", "unset", "one", "advanced")),
                *((f"another spelling without lines is linked to a preset: {step}", step, [name, "BOB"], {end: PRESET, link: {"alias_of": end}, "BOB": CLONE})
                  for name, link, end in (("MARIA", "Maria", "Mar\u00eda"), ("NARRATOR", "narrator", "Narrator")) for step in ("all", "unset", "one", "advanced")),
                *((f"one of two spellings is linked to the preset of somebody without lines: {step}", step, ["Mar\u00eda", "Maria"],
                   {"Maria": {"alias_of": "TOM"}, "TOM": PRESET, "Mar\u00eda": PRESET}) for step in ("all", "unset", "one", "advanced")),
                *((f"one of two spellings is linked to an older one that has a voice: {step}", step, ["Mar\u00eda", "Maria"],
                   {"Maria": {"alias_of": "MARIA"}, "MARIA": TENOR, "Mar\u00eda": card}) for card in (PRESET, TENOR) for step in ("all", "unset", "one", "advanced")),
                *((f"an old link leads to a preset of the same person: {step}", step, ["MARIA", "Mar\u00eda"], {"Maria": PRESET, "Mar\u00eda": {"alias": "Maria"}})
                  for step in ("all", "unset", "one", "advanced")),
                ("a run that replaces an old link leaves the card at its end alone", "one", ["Anna Bell"], {"ANNA BELL": PRESET, "Anna Bell": {"alias": "ANNA BELL"}}),
                ("a third narrator follows the link of the first one to a new voice", "one", ["PIP", "narrator", "NARRATOR", "Narrator"],
                 {"PIP": {"alias": "BOB"}, "narrator": {"alias": "PIP"}, "BOB": TENOR}),
                ("the user linked a spelling to one that differs by case from a speaker", "advanced_unset", ["Jose\u0301", "Jose"],
                 {"JOSE": {"alias": "Jose\u0301"}, "JOS\u00c9": {"alias_of": "JOSE"}, "Jose\u0301": PRESET}),
                ("the user names a spelling with an old link to the other one", "one", ["Pip", "PIP"], {"Pip": {"alias": "PIP"}, "PIP": PRESET}),
                ("somebody is linked to the other spelling of the name", "one", ["PIP", "Pip", "GUARD"], {"Pip": PRESET, "GUARD": {"alias_of": "Pip"}}),
                ("the user linked one of two spellings to the name", "one", ["PIP", "Anna Bell", "ANNA BELL"],
                 {"Anna Bell": {**TENOR, "alias_of": "PIP"}, "ANNA BELL": TENOR, "PIP": {"alias": "ANNA BELL"}}),
                *((f"an old link to {end} does not speak for a name with its own preset: {step}", step, ["Maria", "Mar\u00eda", end],
                   {"MARIA": {"alias_of": end}, "Maria": PRESET, "Mar\u00eda": PRESET, end: TENOR})
                  for end in ("TOM", "NARRATOR") for step in ("one", "all", "unset", "advanced")),
                ("the user chose a stock voice with a style, and an older spelling has it without the style", "all", ["PIP"],
                 {"Pip": {**PRESET, "voice": "Serena"}, "PIP": {**CLONE, "type": "custom", "voice": "Serena", "character_style": "Hushed"}}),
                ("an old link of another spelling leads to a card that nobody can give a voice", "all", ["Pip", "Maria"],
                 {"MARIA": PRESET, "Pip": PRESET, "PIP": {"alias_of": "MARIA"}}),
                ("a near name gets voices for its states, and somebody without a card has an old link", "advanced_unset", ["ANN ABELL", "ANNA BELL", "TOM"],
                 {"ANN ABELL": PRESET, "Anna Bell": {"alias": "PIP"}, "PIP": PRESET}),
                *((f"two spellings have a preset, and the third has an old link: {step}", step, ["MARIA", "Maria", "Mar\u00eda"],
                   {"MARIA": PRESET, "Maria": {"alias": "MARIA"}, "Mar\u00eda": PRESET}) for step in ("all", "unset", "advanced")),
                *((f"two narrators have a preset, and the third has an old link: {step}", step, ["NARRATOR", "narrator", "Narrator"],
                   {"NARRATOR": PRESET, "narrator": PRESET, "Narrator": {"alias": "NARRATOR"}}) for step in ("all", "unset", "advanced")),
                *((f"two narrators have a preset, and the third is linked to one of them: {step}", step, ["narrator", "NARRATOR", "Narrator"],
                   {"NARRATOR": PRESET, "narrator": {"alias_of": "Narrator"}, "Narrator": PRESET}) for step in ("all", "unset", "advanced")),
                ("a link leads over a second one", "all", ["MARIA", "Pip", "María", "Maria"],
                 {"Pip": TENOR, "MARIA": {"alias_of": "Anna Bell"}, "Anna Bell": {"alias_of": "Pip"}}),
                ("the link of another Unicode form", "all", ["JOSÉ", "Jose\u0301", "BOB"],
                 {"BOB": PRESET, "Jose": PRESET, "Jose\u0301": {**PRESET, "alias_of": "BOB"}}),
                ("a link of one narrator spelling speaks for the others", "ready", ["NARRATOR", "TOM"],
                 {"TOM": CLONE, "Narrator": {"alias_of": "TOM"}, "narrator": TENOR}),
                ("the first of two spellings gets voices for its states, beside a near name", "advanced", ["ANNA BELL", "Anna Bell", "ANN ABELL"],
                 {"ANN ABELL": PRESET}),
                ("an old link leads to a name that gets a new voice", "all", ["Maria", "MARIA", "BOB"],
                 {"BOB": PRESET, "MARIA": {"alias": "BOB"}, "ANNA BELL": {"alias_of": "Maria"}}),
                ("a narrator has no card, and the others have states", "all", ["narrator", "NARRATOR", "Narrator"],
                 {"NARRATOR": states, "Narrator": {**states, "style_timeline": [{"from_index": 30, "character_style": "Hushed"}]}}),
                ("no narrator has a card, and the one of another spelling has states", "all", ["narrator", "Narrator"], {"NARRATOR": states}),
                ("somebody is linked to the narrator without a card", "all", ["NARRATOR", "Narrator", "BOB"],
                 {"Narrator": states, "BOB": {"alias_of": "NARRATOR"}}),
                ("two spellings are the end of a link, one of them for the same person", "all", ["Maria", "MARIA", "María"],
                 {"Maria": PRESET, "MARIA": {"alias_of": "Maria"}, "María": PRESET, "GUARD": {"alias_of": "María"}}),
                ("one narrator is ready, and the user chose two presentations", "all", ["narrator", "NARRATOR"],
                 {"narrator": {**CLONE, "voice_presentation": "female", "ready": True}, "NARRATOR": {**CLONE, "voice_presentation": "male", "ready": False}}),
                ("a link of the narrator starts to lead to a card", "ready", ["MARIA", "NARRATOR"],
                 {"narrator": TENOR, "Narrator": {"alias": "MARIA"}, "Maria": states}),
                ("a link to a narrator without a card works already", "ready", ["NARRATOR", "TOM"],
                 {"BOB": TENOR, "Narrator": {"alias_of": "BOB"}, "TOM": {"alias_of": "NARRATOR"}}),
                *((f"a saved link starts to work, and the other narrators had a voice all along: {step}", step, ["Maria", "NARRATOR", "narrator", "Narrator"],
                   {"Narrator": CLONE, "MARIA": {"alias_of": "Narrator"}, "narrator": {**PRESET, "alias_of": "Maria"}})
                  for step in ("style", "presentation", "ready")),
                *((f"a narrator has a preset, and an old link of the other one leads to an empty card: {step}", step, ["Narrator", "NARRATOR"],
                   {"NARRATOR": {"alias": "narrator"}, "narrator": {"voice_status": "approved"}, "Narrator": PRESET}) for step in ("all", "unset", "failed run"))):
            with self.subTest(label):
                self.assertEqual([], [fault[:2] for fault in run_book(random.Random(1), speakers, copy.deepcopy(cards), [(step, 0)])])

    def test_who_gets_the_new_voice(self):
        """-> the names with a new persona, the card that speaks for each speaker, and the links of the cards that the run added.

        The user contradicted himself in some of these books, so the rule alone allows more than one result.
        """
        def linked(name, **card):
            return {**card, "alias_of": name}

        jose, jose_nfd, maria = "Jos\u00e9", "Jose\u0301", "Mar\u00eda"
        for label, arguments, speakers, cards, designed, spoken, added in (
                ("one spelling is linked to a near name", [], ["ANNA BELL", "ANN ABELL", "Anna Bell"], {"ANNA BELL": PRESET, "Anna Bell": linked("ANN ABELL")},
                 ["ANN ABELL"], ["ANN ABELL"] * 3, {"ANN ABELL": None}),
                ("a link leads to a spelling without a voice", ["--new-only"], ["MARIA", maria, "Maria"], {"MARIA": linked(maria)},
                 [maria], [maria] * 3, {maria: None, "Maria": maria}),
                ("a link leads to somebody without a voice", [], ["TOM", "PIP", "Pip"], {"Pip": linked("TOM", **PRESET)}, ["TOM"], ["TOM"] * 3, {"TOM": None, "PIP": "TOM"}),
                ("the end of a link comes before a name that differs by case", [], ["MARIA", "Maria", maria], {maria: linked("MARIA")}, ["MARIA"], ["MARIA"] * 3, {"MARIA": None, "Maria": "MARIA"}),
                ("an old link of a spelling without lines leads to somebody without a voice", [], ["TOM", "PIP"], {"Pip": {"alias": "TOM"}, "TOM": {"voice_status": "approved"}},
                 ["TOM"], ["TOM"] * 2, {"PIP": "Pip"}),
                ("the end of a link comes before a preset", ["--advanced"], ["JOSE", jose, "Jose"], {"Jose": linked(jose), "JOSE": PRESET}, [jose], [jose] * 3, {jose: None}),
                ("an old link leads to a near name without a card", ["--advanced", "--new-only"], ["ANN ABELL", "ANNA BELL", "Anna Bell"],
                 {"ANNA BELL": linked("Anna Bell", **PRESET), "ANN ABELL": {"alias": "Anna Bell"}}, ["Anna Bell"], ["Anna Bell"] * 3, {"Anna Bell": None}),
                ("the user names a character with an old link to a circle", ["--speaker", "Pip"], ["Pip"], {"Pip": {**TENOR, "alias": "PIP"}, "PIP": linked("PIP", **PRESET)}, ["Pip"], ["Pip"], {}),
                ("a near name keeps its voice after each save of the run", ["--advanced", "--new-only"], ["ANN ABELL", "Anna Bell"],
                 {"ANNA BELL": ALTO, "ANN ABELL": {"alias": "Anna Bell"}}, ["ANN ABELL"], ["ANN ABELL", "ANNA BELL"], {"Anna Bell": "ANNA BELL"}),
                ("an old link leads to its own name, and a near name has a link", ["--advanced"], ["ANN ABELL", "Anna Bell"],
                 {"Anna Bell": linked("ANNA BELL"), "ANN ABELL": {"alias": "ANN ABELL"}}, ["ANN ABELL"], ["ANN ABELL", None], {}),
                ("an old link leads to its own name", [], ["ANN ABELL", "ANNA BELL", "Anna Bell"], {"Anna Bell": {"alias": "Anna Bell"}, "ANN ABELL": linked("ANNA BELL")},
                 ["ANNA BELL"], ["ANNA BELL"] * 3, {"ANNA BELL": None}),
                ("an old link leads to a card that no run can give a voice", ["--new-only"], ["Pip"], {"Pip": {"alias": "TOM"}, "TOM": {"voice_status": "approved"}}, ["Pip"], ["Pip"], {}),
                ("the user names a character that is linked to another spelling", ["--speaker", "PIP"], ["PIP", "Pip"], {"PIP": linked("Pip")}, ["Pip"], ["Pip"] * 2, {"Pip": None}),
                ("somebody is linked to the other spelling", ["--speaker", "Anna Bell"], ["Anna Bell", "ANN ABELL", "ANNA BELL"], {"ANN ABELL": linked("ANNA BELL")},
                 ["ANNA BELL"], ["ANNA BELL"] * 3, {"ANNA BELL": None}),
                ("the saved links refuse a link between two Unicode forms", ["--speaker", jose], [jose, jose_nfd], {"JOSE": {"alias": "JOS\u00c9"}, "JOS\u00c9": linked("JOSE", **PRESET)},
                 [jose_nfd], [jose, jose_nfd], {jose: None, jose_nfd: None}),
                ("a link of a spelling with a voice leaves nobody else silent", ["--advanced"], [jose, "Jose"], {"Jose": CLONE, "JOSE": linked("Jose"), "JOS\u00c9": linked(jose)},
                 [jose], [jose, "Jose"], {jose: None}),
                ("a narrator with an old link to itself", ["--new-only"], ["NARRATOR", "Narrator", "narrator"],
                 {"Narrator": {**TENOR, "alias": "narrator"}, "NARRATOR": {"alias": "NARRATOR"}, "narrator": CLONE}, ["NARRATOR"], ["NARRATOR", "narrator", "narrator"], {}),
                ("a character gets its states beside a voice that another spelling keeps", ["--advanced", "--new-only"], ["MARIA", maria, "Maria"],
                 {"Maria": ALTO, "GUARD": linked("MARIA")}, ["MARIA"], ["MARIA", "Maria", "Maria"], {"MARIA": None, maria: "Maria"}),
                ("an age version stays with the name that the user chose", ["--speaker", "Pip", "--age-group", "teen"], ["Pip", "PIP"], {"GUARD": linked("PIP")},
                 ["Pip"], ["Pip", "PIP"], {"Pip": None, "PIP": None}),
                *(("an old link leads from the voice of an older spelling to nowhere", arguments, ["Maria"], {maria: {**TENOR, "alias": "MARIA"}}, ["Maria"], ["Maria"], {"Maria": None})
                  for arguments in ([], ["--speaker", "Maria"])),
                ("a near name has no card, and a saved link leads to the preset beside it", ["--advanced"], ["ANNA BELL", "Anna Bell", "ANN ABELL"],
                 {"ANNA BELL": linked("Anna Bell"), "Anna Bell": PRESET}, ["Anna Bell"], ["Anna Bell"] * 3, {}),
                ("a narrator has the voice of another spelling, and a third one has a link", [], ["narrator", "BOB"], {"Narrator": CLONE, "NARRATOR": linked("BOB")},
                 ["BOB"], ["narrator", "BOB"], {"narrator": None, "BOB": None}),
                ("a saved link leads nowhere, and the other spelling gets a voice", ["--speaker", maria], [maria, "Maria"], {maria: linked("MARIA")}, ["Maria"], [None, "Maria"], {"Maria": None}),
                ("a saved link rules out a link between two other spellings", [], ["JOS\u00c9", jose_nfd, jose], {"Jose": PRESET, jose_nfd: linked("Jose")},
                 [jose], ["JOS\u00c9", "Jose", jose], {jose: None, "JOS\u00c9": None}),
                ("the saved link of another spelling speaks for the named one", ["--speaker", "JOSE"], ["JOSE", jose, "JOS\u00c9", "Maria"],
                 {"Jose": linked("Maria"), "Maria": PRESET}, [], ["Maria"] * 4, {}),
                ("the narrator speaks with the card of another spelling", [], ["Narrator", "narrator"], {"narrator": TENOR}, ["narrator"], ["narrator"] * 2, {}),
                ("two spellings have two voices, and the nearer one speaks for the third", ["--new-only"], ["Mara"], {"M\u00c1RA": ALTO, "MARA": TENOR}, [], ["MARA"], {}),
                ("one first name and two last names are three people", [], ["JOSE", "JOS\u00c9 LARA", "JOS\u00c9 LEMOS"], {},
                 ["JOSE", "JOS\u00c9 LARA", "JOS\u00c9 LEMOS"], ["JOSE", "JOS\u00c9 LARA", "JOS\u00c9 LEMOS"], {"JOSE": None, "JOS\u00c9 LARA": None, "JOS\u00c9 LEMOS": None})):
            with self.subTest(label), tempfile.TemporaryDirectory(prefix="voice-workflow-") as folder, Book(folder, speakers, copy.deepcopy(cards)).patched() as book:
                found, end = book.run_personas(arguments)
                saved = book.read()
                self.assertEqual((designed, spoken, added, ""), (list(dict.fromkeys(found)), [get_speaking_name(name, saved) for name in speakers],
                                                                 {name: card.get("alias_of") for name, card in saved.items() if name not in cards}, end))

    def test_a_new_card_goes_on_with_the_details_of_another_spelling(self):
        """The new card is the same as if the old card had the name of the script."""
        details = {"ready": True, "versions": {"old": ALTO}, "version_timeline": [{"from_index": 2, "version_id": "old"}],
                   "style_timeline": [{"from_index": 1, "character_style": "Hushed"}], "candidates": [{**ALTO, "candidate_id": "mine"}]}
        for voice, arguments in ((PRESET, []), (PRESET, ["--new-only"]), (PRESET, ["--advanced"]), (PRESET, ["--speaker", "ZO\u00cb"]), (TENOR, ["--speaker", "ZO\u00cb"])):
            cards = {}
            for name in ("ZO\u00cb", "Zoe"):
                with tempfile.TemporaryDirectory(prefix="voice-workflow-") as folder, \
                        Book(folder, ["ZO\u00cb", "BEN"], {name: copy.deepcopy({**voice, **details})}).patched() as book:
                    self.assertEqual("", book.run_personas(arguments)[1])
                    # Each run has other dates, folders and IDs.
                    cards[name] = json.loads(re.sub(r'"(saved_at|ref_audio|persona_ref|candidate_id|active_candidate)": "(?!mine)[^"]*"', r'"\1": ""', json.dumps(book.read()["ZO\u00cb"])))
            with self.subTest(arguments=arguments, voice=voice["type"]):
                self.assertEqual(cards["ZO\u00cb"], cards["Zoe"])
                self.assertEqual({**details, "versions": ALTO, "candidates": "mine"}, {
                    **{field: cards["Zoe"].get(field) for field in details}, "versions": cards["Zoe"]["versions"]["old"], "candidates": cards["Zoe"]["candidates"][0]["candidate_id"]})

    def test_an_empty_or_damaged_card_keeps_nobody_else_silent(self):
        """null stands for a name without a card. A damaged card stays in the file, and the run names it if it has lines."""
        for own in ({"Anna Bell": {**TENOR, "alias": "JOSE"}}, {"Anna Bell": PRESET}, {}):
            for other, speakers, spoken, error in (
                    (None, ["Anna Bell", "TOM"], ["Anna Bell", "TOM"], ""), (7, ["Anna Bell", "TOM"], ["Anna Bell", "TOM"], ""), ({}, ["Anna Bell", "TOM"], ["Anna Bell", "TOM"], ""),
                    (None, ["Anna Bell", "ANNA BELL", "TOM"], ["Anna Bell", "Anna Bell", "TOM"], ""),
                    (7, ["Anna Bell", "ANNA BELL", "TOM"], ["Anna Bell", None, "TOM"], "RuntimeError: Persona generation failed for: ANNA BELL")):
                cards = copy.deepcopy({**own, "ANNA BELL": other})
                with self.subTest(own=own, other=other, speakers=speakers), \
                        tempfile.TemporaryDirectory(prefix="voice-workflow-") as folder, Book(folder, speakers, cards).patched() as book:
                    self.assertEqual(error, book.run_personas([])[1])
                    saved = book.read()
                    self.assertEqual(spoken, [get_speaking_name(name, saved) for name in speakers])
                    self.assertTrue(all(tts.voice_is_set(saved[name]) for name in spoken if name))
                    if other == 7 or "ANNA BELL" not in speakers:
                        self.assertEqual(other, saved["ANNA BELL"])

    def test_a_failed_preview_names_each_spelling_without_a_voice(self):
        jose, jose_nfd = "Jos\u00e9", "Jose\u0301"
        for speakers, cards, failed in (
                (["Jose", jose_nfd, "JOSE"], {"Jose": {"alias_of": "JOSE"}, "JOS\u00c9": {"alias_of": jose_nfd}}, "JOSE, Jose\u0301"),
                (["JOSE", jose, "TOM"], {"Jose": PRESET, jose_nfd: {"alias_of": "JOS\u00c9"}, "GUARD": {"alias_of": jose}}, "JOSE, Jos\u00e9"),
                (["ANNA BELL", "ANN ABELL"], {"ANN ABELL": {"alias": "TOM"}}, "ANN ABELL, ANNA BELL")):  # a link to a near name
            with self.subTest(failed), tempfile.TemporaryDirectory(prefix="voice-workflow-") as folder, Book(folder, speakers, cards).patched() as book:
                self.assertEqual("RuntimeError: Persona generation failed for: " + failed, book.run_personas([], fail=1)[1])

    def test_the_shared_profile_is_in_force(self):
        for name, active in hypothesis_profile.given_test_settings(sys.modules[__name__]).items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    first, books, step_count = map(int, sys.argv[1:4])
    found = collections.defaultdict(list)
    for seed in range(first, first + books):
        for fault in run_random_book(seed, step_count):
            found[fault[1], fault[0][0]].append((seed, *fault))
    print(f"{books} books with {step_count} steps, {sum(map(len, found.values()))} faults")
    for kind, faults in sorted(found.items(), key=lambda item: -len(item[1])):
        print(len(faults), *kind, json.dumps(min(faults, key=lambda fault: len(str(fault))), ensure_ascii=False, default=str)[:1500], sep=" | ")
    sys.exit(bool(found))
