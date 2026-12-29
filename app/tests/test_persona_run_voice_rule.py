"""After a persona run, every name still speaks with its voice, unless the run gave it a new one (#3674).

Each case is a random book with finished audio and a random run of the real persona program: several
spellings of one person, links, damaged cards, states, previews that fail, a cancel, and a save by the
user while the run works. The checks read the renderer's own voice selection, so they need no list of
the ways in which a run can change a card. All text is synthetic.

A failing case names its seed. `get_faults(run_book(make_book(seed)))` repeats it.
"""
import errno
import itertools
import json
import os
from pathlib import Path
import random
import re
import tempfile
import unittest
from unittest.mock import patch

import generate_personas
import elinalise_advanced_personas
import elinalise_persona_llm
import elinalise_voice_config
import shutil
from tests.refactor_patch_helpers import patch_family
from replaced_voice_lines import get_speaking_name, get_voices_with_kept_names
from speaker_traits import PERSIST_LINES, get_persona_state_targets
from tests.test_voice_design_text_range import FakeEngine, run_main
import tts
from voice_collisions import get_person_key, require_one_voice_per_person

SPELLINGS = (("Pip", "PIP", "pip", "Pip."), ("Narrator", "NARRATOR", "narrator"), ("Jose", "JOSÉ", "José", "JOSE"))
TRAINED = {"type": "lora", "adapter_id": "oak", "adapter_path": "lora_models/oak", "seed": 7}
OTHER = {"type": "lora", "adapter_id": "elm", "adapter_path": "lora_models/elm", "seed": 7}
CLONE = {"type": "clone", "ref_audio": "base.wav", "ref_text": "base", "description": "Base voice."}
PRESET = {"type": "custom", "voice": "Ryan", "seed": "-1", "character_style": "", "default_style": ""}
SETTINGS = ({"ready": True}, {"style_timeline": [{"from_index": 1, "character_style": "Hushed"}]}, {"versions": {"old": CLONE}}, {"voice_presentation": "female"},
            {"delivery_lines": [{"from_index": 1, "clip": "whisper"}]}, {"delivery_clips": {"whisper": {"ref_audio": "a.wav"}}}, {"voice_status": "approved"},
            {"a_field_of_next_year": 1})  # what a user can set on a card. No link may switch it off
VOICES = (TRAINED, TRAINED, CLONE, PRESET, {**PRESET, "voice": "Serena"}, {"type": "design", "description": "Warm.", "seed": 7},
          {**CLONE, "persona_status": "generated"})
UNTYPED = ({"persona_ref": "persona_refs/x.json"}, {"gender": "male"}, {"ref_text": "A line."}, {"seed": 7}, {"voice": "Serena"},
           {"versions": {"old": CLONE}}, {"description": "Warm."})
DAMAGED = ("text", ["list"], 7)
USED_BY = {"voice": "custom", "ref_audio": "clone", "ref_text": "clone", "adapter_id": "lora", "adapter_path": "lora", "members": "ensemble"}
MODES = ([], [], ["--new-only"], ["--advanced"], ["--advanced"], ["--advanced", "--new-only"], ["--age-group", "adult"],
         ["--advanced", "--age-group", "adult"], ["--alias-check"], ["--recovered"], ["--advanced", "--recovered"],
         ["--state-version"], ["--ref-text"])
REFUSED = ("SystemExit", "ValueError: The chosen line", "ValueError: Generate a persona", "ValueError: Character state changed",
           "ValueError: alias registry")  # before the program does anything
ALLOWED_ERRORS = ("Persona generation failed for: ", "Character removed during state persona generation", "Voice design failed for ")


def make_card(rng, names, voice):
    """A card of a random kind. `voice` is the person's usual voice: two different ones are refused."""
    roll = rng.random()
    if roll < .45:
        card = dict(voice)
    elif roll < .57:
        card = dict(rng.choice(UNTYPED))
    elif roll < .67:
        return {"alias_of": rng.choice(names), "seed": -1}
    elif roll < .73:
        return {"alias": rng.choice(names)}
    elif roll < .77:
        return {}
    elif roll < .80:
        return rng.choice(DAMAGED)
    elif roll < .84:
        return {"type": "ensemble", "members": rng.sample(names, 2)}
    else:
        card = dict(rng.choice(VOICES))
    if rng.random() < .2:
        card["versions"] = {"old": dict(CLONE, ref_audio="old.wav"), "adult": {**CLONE, "ref_audio": "adult.wav", "age_group": "adult"}}
        card["version_timeline"] = [{"from_index": rng.choice([0, 3]), "version_id": "old"}]
    if rng.random() < .06:
        card["narrator_strategy"] = rng.choice(["global", "focus", "gender", "chapter"])
    return card


def make_lines(speaker, states):
    """The lines of one name, as a teenager and then as an adult. A state of a character needs ten of them."""
    return [{"speaker": speaker, "text": f"This is {age} line number {number} here.",
             **({"speaker_gender": "male", "speaker_age_group": age} if states else {})}
            for age in ("teen", "adult") for number in range(PERSIST_LINES if states else 4)]


def make_book(seed):
    rng = random.Random(seed)
    people = rng.sample(SPELLINGS, rng.choice([1, 1, 2]))
    names = [name for spellings in people for name in spellings] + ["TOM"]
    cards = {}
    for spellings in people:
        voice = rng.choice(VOICES)
        for name in rng.sample(spellings, rng.choice([0, 1, 1, 1, 2, 3])):
            cards[name] = make_card(rng, names, voice)
    if rng.random() < .5:
        cards["TOM"] = make_card(rng, names, rng.choice(VOICES))
    if rng.random() < .4:
        cards["GUARD"] = {"alias_of": rng.choice(names), "seed": -1}  # keeps the program from linking that person
    speakers = [name for spellings in people for name in rng.sample(spellings, rng.choice([1, 2, 2, 3]))]
    speakers += rng.sample(["TOM", "GUARD"], rng.choice([0, 0, 1]))
    parts = [make_lines(speaker, rng.random() < .5) for speaker in speakers]
    script = [row for half in (0, 1) for part in parts for row in part[half * len(part) // 2:(half + 1) * len(part) // 2]]
    for name in speakers:
        if name in cards and not isinstance(cards[name], dict):
            del cards[name]  # the program can't start with a damaged card of a speaker
    arguments = list(rng.choice(MODES))
    one = rng.choice(speakers)
    if arguments[-1:] == ["--recovered"]:
        arguments[-1:] = ["--recovered-speaker", one, "--speaker", one]
        if isinstance(cards.get(one), dict):
            cards[one].update(description="Warm.", ref_text="This is teen line number 1 here.")
    elif arguments == ["--state-version"]:
        targets = get_persona_state_targets(script).get(one)
        arguments = ["--state-version", rng.choice(targets)["version_id"], "--speaker", one] if targets else ["--speaker", one]
    elif arguments == ["--ref-text"]:
        arguments = ["--ref-text", "This is teen line number 2 here.", "--speaker", one]
    elif rng.random() < .35:
        arguments += ["--speaker", one]
    usual = rng.choice(["works", "works", "preview", "preview", "store", "model", "mixed", "mixed", "mixed"])
    outcomes = [rng.choice(["works", "works", "preview", "store", "model"]) if usual == "mixed" else usual for _ in range(12)]
    if rng.random() < .12:
        outcomes[rng.randrange(4)] = "cancel"
    edits = []  # (before which preview, name, new card or None to delete it, or a state to delete or add)
    if rng.random() < .3:
        name = rng.choice(names)
        edits.append((rng.randrange(1, 4), name, rng.choice([dict(OTHER), dict(PRESET, voice="Vivian"), dict(CLONE, ref_audio="user.wav"), None, "delete the state old", "add the state own"])))
    links = {rng.choice(names): rng.choice(names)} if "--alias-check" in arguments else {}
    renamed = {rng.randrange(len(script)): rng.choice(names)} if rng.random() < .15 else {}
    return {"seed": seed, "cards": cards, "speakers": speakers, "script": script, "arguments": arguments,
            "outcomes": outcomes, "edits": edits, "links": links, "renamed": renamed}


def get_text(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def get_sound(voices, row, index):
    """What the listener hears, from the renderer's selection. None: the line can't be spoken."""
    try:
        name, effective, _ = tts.get_chunk_render_voice_selection(voices, row["speaker"], row, index)
        if not tts.is_voice_config_present(name, effective) or not isinstance(effective.get(name), dict):
            return None
        if tts.voice_category(effective[name]) == "ensemble":
            tts.resolve_flat_ensemble_members(effective, effective[name])  # raises for a member without a voice
        sounds = []
        for fields in tts.get_chunk_voice_inputs(voices, row, index).values():
            kind = tts.voice_category(fields)
            used = {field: str(value) if field == "seed" else value for field, value in fields.items()
                    if field != "type" and value not in (None, "") and USED_BY.get(field, kind) == kind}
            if kind == "custom":
                used.setdefault("voice", "Ryan")
            if used.get("seed") == "-1":
                del used["seed"]
            sounds.append(get_text([kind, used]))
        return sorted(sounds)
    except (ValueError, TypeError, AttributeError):
        return None


def apply_edit(voices, name, change):
    """The user's save. It touches one card."""
    if change is None:
        voices.pop(name, None)
    elif isinstance(change, dict):
        voices[name] = dict(change)
    elif isinstance(voices.get(name), dict) and change == "add the state own":
        voices[name].setdefault("versions", {})["own"] = dict(CLONE, ref_audio="own.wav")
    elif isinstance(voices.get(name), dict):
        voices[name].get("versions", {}).pop("old", None)


def run_book(book):
    """Run the program on a finished book. -> what is on disk afterwards, beside what the user left there."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        # The Editor can give a line a name that the script doesn't have.
        rows = [{"id": index, "speaker": book["renamed"].get(index, row["speaker"]), "text": row["text"], "status": "done", "audio_path": f"voicelines/{index}.mp3"}
                for index, row in enumerate(book["script"])]
        for name, data in (("annotated_script.json", book["script"]), ("voice_config.json", book["cards"]), ("chunks.json", rows),
                           ("state.json", {"active_book_id": "book", "book_generation": "one"}), ("config.json", {})):
            (root / name).write_text(json.dumps(data))
        user = json.loads(json.dumps(book["cards"]))  # the cards without any work of the run
        engine, calls, printed = FakeEngine(folder), [0], []
        edited, deleted, shown, reset_before_edit, after_edit = set(), set(), set(), set(), []
        make_preview, copy2, write, written = engine.generate_voice_design, shutil.copy2, elinalise_voice_config._atomic_json_write, []

        def get_reset_lines():
            saved = json.loads((root / "chunks.json").read_text())
            saved = saved["chunks"] if isinstance(saved, dict) else saved
            return {index for index, row in enumerate(saved) if row["status"] != "done" or not row.get("audio_path")}

        def get_outcome():
            return book["outcomes"][min(calls[0], 12) - 1]

        def answer(client, model, system, build_prompt, evidence, *_, **__):
            if book["outcomes"][min(calls[0], 11)] == "model":
                calls[0] += 1
                raise RuntimeError("no model")
            offered = re.search(r'"reference_sample": ("(?:[^"\\]|\\.)*")', build_prompt(evidence))
            return {"description": "Bright, quick voice.", "ref_text": json.loads(offered[1]) if offered else book["script"][0]["text"]}

        def preview(description, sample_text):
            calls[0] += 1
            for when, name, change in book["edits"]:
                if when == calls[0]:
                    edited.add(name)
                    if change == "delete the state old" and '"old"' in get_text(json.loads((root / "voice_config.json").read_text()).get(name)):
                        deleted.add(name)
                    shown.update(other for other, card in json.loads((root / "voice_config.json").read_text()).items()
                                 if other not in user and ("persona_state" in get_text(card) or "cancel" in book["outcomes"]))
                    reset_before_edit.update(get_reset_lines())
                    current = json.loads((root / "voice_config.json").read_text())
                    before = [get_sound(current, row, index) for index, row in enumerate(rows)]
                    for voices in (current, user):
                        apply_edit(voices, name, change)
                    # The page resets the lines that sound different after its save. This book leaves them, and expects nothing of them.
                    reset_before_edit.update(index for index, row in enumerate(rows) if get_sound(current, row, index) != before[index])
                    (root / "voice_config.json").write_text(json.dumps(current))
                    after_edit[:] = [current]
            if get_outcome() == "cancel":
                raise KeyboardInterrupt
            if get_outcome() == "preview":
                raise RuntimeError("no preview")
            return make_preview(description=description, sample_text=sample_text)

        def store(*arguments, **options):
            if get_outcome() == "store":
                raise OSError(errno.ENOSPC, "full")
            return copy2(*arguments, **options)

        def save(cards, *arguments, **options):
            written.append(json.loads(json.dumps(cards)))
            return write(cards, *arguments, **options)

        engine.generate_voice_design, error = preview, ""
        warn = "The rendered lines could not be checked"
        try:
            with patch_family((elinalise_persona_llm, elinalise_advanced_personas), "call_llm_for_object", return_value={}), \
                    patch.object(generate_personas, "_resolve_aliases_batch", return_value=dict(book["links"])), \
                    patch.object(shutil, "copy2", store), patch_family((elinalise_voice_config, elinalise_advanced_personas), "_atomic_json_write", save), \
                    patch("builtins.print", lambda *values, **_: printed.append(" ".join(map(str, values)))):
                run_main(folder, book["arguments"], engine=engine, reply=answer)
        except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError, KeyboardInterrupt, SystemExit) as stopped:
            error = f"{type(stopped).__name__}: {stopped}"
        metas = [json.loads(path.read_text()) for path in (root / "designed_voices").rglob("meta.json")] if (root / "designed_voices").exists() else []
        events = [path.read_text() for path in root.rglob("*candidate*") if path.is_file()]
        return {"book": book, "user": user, "saved": json.loads((root / "voice_config.json").read_text()), "rows": rows, "error": error,
                "reset": get_reset_lines(), "reset_before_edit": reset_before_edit, "previews": calls[0],
                "written": written, "after_edit": after_edit, "edited": edited, "deleted": deleted, "shown": shown,  # names with a card of the run when the user saved, which no later save looks at
                "made": {meta["preview"]: meta["speaker"] for meta in metas}, "unchecked": any(warn in line for line in printed),
                "linked": dict(re.findall(r"alias detected: (.*?) -> (.*)", "\n".join(printed))), "printed": "\n".join(printed),
                "skips": sum(text.count("save_merge_skip") for text in events)}


def get_chain(voices, name):
    """The cards that speak for a name: its own or another spelling's, and what they link to."""
    chain, card = [], tts.get_voice_config_key(name, voices)
    while card not in chain:
        chain.append(card)
        alias = tts.get_voice_alias(voices.get(card))
        card = card if alias is None else alias
    return chain


def gets_new_base(result, speaker):
    """A voice for one state goes beside the voice that the character has. Any other preview replaces it."""
    arguments, cards = result["book"]["arguments"], result["book"]["cards"]
    states = {"--advanced", "--state-version"} & set(arguments) and "--age-group" not in arguments \
        and "--recovered-speaker" not in arguments and speaker in get_persona_state_targets(result["book"]["script"])
    try:
        card = cards.get(tts.get_resolved_speaker(speaker, cards))
        if tts.voice_category(card) == "ensemble":
            tts.resolve_flat_ensemble_members(cards, card)
    except ValueError:
        card = None  # it has no voice that can speak
    return not (states and card and tts.voice_is_set(card))


def is_on_purpose(result, row, index, after):
    """Whether the run chose this new voice: it made the voice, linked the card, or used the voice of its first state."""
    name, user, saved = row["speaker"], result["user"], result["saved"]
    makers = {speaker for speaker in result["made"].values() if gets_new_base(result, speaker)}
    chain = get_chain(user, name)
    arguments = result["book"]["arguments"]
    asked = [value.split(",") for option, value in zip(arguments, arguments[1:], strict=False) if option in ("--speaker", "--speakers")]
    first = result["book"]["cards"].get(get_chain(result["book"]["cards"], name)[-1])
    if tts.is_narrator_name(name) and not (isinstance(first, dict) and tts.voice_is_set(first)) and any(map(tts.is_narrator_name, makers)):
        return True  # it had no voice, so it gets the one that the run made for another narrator spelling
    if tts.is_narrator_name(name) and (not asked or name in asked[0]) and any(
            path in sound for path, speaker in result["made"].items() if speaker in makers and tts.is_narrator_name(speaker) for sound in after):
        return True  # a narrator spelling cannot take a link, so the run gives each spelling that it works on the one new voice
    if any(map(tts.is_narrator_name, chain)) and has_narrator_rule(user):
        if waits_for_a_voice(user, row, index):
            return True
        if "NARRATOR" in makers and isinstance(user.get("Narrator"), dict) and user["Narrator"].get("narrator_strategy") not in (None, "global"):
            return True  # the app reads the strategy of one narrator card, and now that is the card with the new voice
        chain = [link for spelling in ("NARRATOR", "Narrator") for link in get_chain(user, spelling)] + chain
        if any(isinstance(card, dict) and card.get("narrator_strategy") in ("gender", "age", "gender_age") for card in map(user.get, chain)) \
                and any(path in sound for path, speaker in result["made"].items() if tts.is_narrator_name(speaker) for sound in after):
            return True  # this strategy speaks with the states
    members = {member for card in chain for member in tts.get_ensemble_member_names(user.get(card) if isinstance(user.get(card), dict) else {})}
    reached = {name, *chain, *(link for member in members for link in get_chain(user, member))}
    if makers & reached and (any(path in sound for path in result["made"] for sound in after)
                             or any("version_timeline" in str(user.get(card)) for card in reached)):  # a state inherits what it lacks from the new voice
        return True
    for card in result["linked"].keys() & reached:
        if result["linked"][card] in makers and ("version_timeline" in str(user.get(card)) or any(
                path in sound for path, speaker in result["made"].items() if speaker == result["linked"][card] for sound in after)):
            return True  # a card with a voice of its own gets a copy instead of the link
        target = get_chain(saved, card)[-1]
        if members or target in makers and target == get_chain(saved, result["linked"][card])[-1] or after == get_sound(user, {**row, "speaker": target}, index):
            return True
    states = [target["version_id"] for target in get_persona_state_targets(result["book"]["script"]).get(name, [])]
    card = user.get(name)
    return (isinstance(card, dict) and not tts.voice_is_set(card) and bool(states)
            and after == get_sound({name: {**card, **card.get("versions", {}).get(states[0], {})}}, row, index))


def waits_for_a_voice(voices, row, index):
    """The user linked a narrator to a name without a voice. The link starts to speak when that name gets a card."""
    return any(isinstance(voices.get(name), dict) and tts.get_voice_alias(voices[name]) and get_sound(voices, {**row, "speaker": name}, index) is None
               for name in ("NARRATOR", "Narrator"))


def has_narrator_rule(voices):
    """A link or a strategy on one narrator spelling also speaks for the others."""
    return any(isinstance(card, dict) and (tts.get_voice_alias(card) or card.get("narrator_strategy"))
               for name, card in voices.items() if tts.is_narrator_name(name))


def get_faults(result):
    """Every way in which a run broke the rule, as (what, name)."""
    faults, user, saved = set(), result["user"], result["saved"]
    if result["error"].startswith(REFUSED) and not result["previews"]:
        return faults
    if result["error"] and not result["error"].startswith("KeyboardInterrupt") and not any(allowed in result["error"] for allowed in ALLOWED_ERRORS):
        faults.add((f"the run stopped: {result['error'][:90]}", ""))
    if result["error"].startswith("KeyboardInterrupt") and result["after_edit"] == [saved]:
        return faults  # the user cancelled the run right after the change, so the run could not look at it
    for index, row in enumerate(result["rows"]):
        name, reset = row["speaker"], index in result["reset"]
        if name in result["shown"]:
            continue  # it no longer shares the card that the user changed
        first, before, after = (get_sound(cards, row, index) for cards in (result["book"]["cards"], user, saved))
        if before is None or first is None and result["edited"] & result["shown"]:
            continue  # it had no voice, or the user has just given one to a card that the run made for another spelling
        if after is None:
            if not (tts.is_narrator_name(name) and waits_for_a_voice(user, row, index)):
                faults.add(("the voice is gone", name))
            continue
        if after == first and result["edited"] and not result["edited"] & set(get_chain(result["book"]["cards"], name)):
            before = first  # the user changed no card that it shared, and may have given another spelling a voice of its own
        if after != before and not is_on_purpose(result, row, index, after):
            faults.add(("another voice, and nobody chose it", name))
        if result["unchecked"]:
            continue  # the program said that it could not check the lines
        if after == before == first and reset and index not in result["reset_before_edit"] and not any(
                sound not in (None, before) and is_on_purpose({**result, "saved": cards}, row, index, sound)
                for cards in result["written"] for sound in [get_sound(cards, row, index)]):  # a state can speak for a while
            faults.add(("finished audio is gone, but the voice is the same", name))
        if after != before and not reset and index not in result["reset_before_edit"]:
            faults.add(("the finished audio has the old voice", name))
    if not result["edited"]:
        for path, name in result["made"].items():
            card = saved.get(name) if isinstance(saved.get(name), dict) else {}
            cancelled = result["error"].startswith("KeyboardInterrupt")
            if not cancelled and path not in get_text(card) and not (card.get("alias") and card == user.get(name)):  # an old link wins anyway
                faults.add(("the new voice is not saved", name))
            elif (card.get("ref_audio") == path and not card.get("version_timeline") and not card.get("alias")
                    and not (tts.is_narrator_name(name) and has_narrator_rule(user)) and gets_new_base(result, name)):
                index = next(index for index, row in enumerate(result["rows"]) if row["speaker"] == name)
                if path not in get_text(get_sound(saved, result["rows"][index], index)):
                    faults.add(("the new voice is saved and not used", name))
        if result["skips"]:
            faults.add(("an event says that a change was skipped, and nobody changed anything", ""))
        for name in {row["speaker"] for row in result["rows"]} if "--alias-check" not in result["book"]["arguments"] else ():
            link = tts.get_voice_alias(saved.get(name))
            if link and get_speaking_name(name, user) == name and get_person_key(link) == get_person_key(name) \
                    and generate_personas.has_user_settings(user[name]):
                faults.add(("a link switches off what the user set on a card", name))  # its styles, timeline and Ready tick go with it
    for name in result["deleted"]:
        if isinstance(saved.get(name), dict) and "old" in (saved[name].get("versions") or {}):
            faults.add(("a state that the user deleted is back", name))
    return faults


def make_case(cards, speakers, arguments=(), outcomes=("works",), *, states=False, edits=(), links=(), renamed=()):
    """A book like those of `make_book`, but chosen. The last outcome goes on for the rest of the run. `states`: for all, or for one name."""
    return {"seed": None, "cards": cards, "speakers": list(speakers), "arguments": list(arguments), "edits": list(edits), "links": dict(links),
            "script": [row for speaker in speakers for row in make_lines(speaker, states is True or states == speaker)], "renamed": dict(renamed),
            "outcomes": [*outcomes, *[outcomes[-1]] * 12][:12]}


class PersonaRunCaseTests(unittest.TestCase):
    """Chosen cases of the rule. Each one says which names get a new voice."""
    def check(self, new, cards, speakers, arguments=(), outcomes=("works",), **options):
        """Only the names in `new` sound different after the run, and only their lines are reset. -> the saved cards"""
        result = run_book(make_case(cards, speakers, arguments, outcomes, **options))
        self.assertEqual(set(), get_faults(result))
        for index, row in enumerate(result["rows"]):
            before, after = (get_sound(result[cards], row, index) for cards in ("user", "saved"))
            self.assertEqual((row["speaker"] in new,) * 2, (before != after, index in result["reset"]), (index, row["speaker"], result["saved"]))
        return result["saved"]

    def test_names_that_share_a_card_keep_its_voice(self):
        three = ("PIP", "Pip", "pip")
        narrators = {"NARRATOR": TRAINED}
        for new, cards, speakers, arguments, outcomes in (
                ((), {"PIP": TRAINED}, three, ["--new-only"], ["preview"]),
                ((), {"PIP": TRAINED}, three[1:], ["--speaker", "Pip"], ["works"]),  # links Pip to PIP, and makes no voice
                ((), {"pip": TRAINED}, ("Pip", "PIP"), [], ["preview"]),
                ((), {"pip": TRAINED}, ("Pip", "PIP"), ["--advanced"], ["store"]),
                ((), {"PIP": TRAINED, "GUARD": {"alias_of": "TOM"}}, three, ["--new-only"], ["model"]),
                ((), narrators, ("Narrator", "narrator"), [], ["preview"]),
                (("Narrator", "narrator"), narrators, ("Narrator", "narrator"), [], ["works", "preview"]),  # one person, one new voice
                (("Narrator",), narrators, ("Narrator", "narrator"), ["--speaker", "Narrator"], ["works"]),
                (("Narrator",), narrators, ("NARRATOR", "Narrator", "narrator"), ["--speaker", "Narrator"], ["works"]),
                (("Narrator",), narrators, ("Narrator", "narrator"), ["--advanced", "--speaker", "Narrator"], ["works"]),
                (("NARRATOR",), {"narrator": TRAINED}, ("NARRATOR", "Narrator"), ["--speaker", "NARRATOR"], ["works"]),
                (("Narrator",), {"narrator": TRAINED}, ("NARRATOR", "Narrator"), ["--speaker", "Narrator"], ["works"]),
                ((), {"JOSÉ": TRAINED}, ("José", "Jose", "JOSE"), ["--speaker", "José"], ["works"]),
                (("Jose",), {"José": TRAINED, "GUARD": {"alias_of": "Jose"}}, ("Jose", "JOSE"), ["--speaker", "Jose"], ["works"]),  # Jose is closer to JOSE
                (("José",), {"JOSE": TRAINED, "GUARD": {"alias_of": "José"}}, ("José", "JOSÉ"), ["--speaker", "José"], ["works"]),  # José is closer to JOSÉ
                ((), {"PIP": {"alias_of": "TOM", "seed": -1}, "TOM": TRAINED}, three[1:], ["--speaker", "Pip"], ["works"]),
                ((), {"PIP": {"alias": "TOM"}, "TOM": TRAINED}, three[1:], [], ["preview"]),
                ((), {"PIP": {"narrator_strategy": "global"}}, ("Pip", "Pip."), [], ["preview"]),  # PIP speaks with the preset
                ((), {"PIP": {"type": "ensemble", "members": ["TOM"]}, "TOM": TRAINED}, three[1:], [], ["preview"])):
            with self.subTest(cards=cards, speakers=speakers, arguments=arguments, outcomes=outcomes):
                self.check(new, cards, speakers, arguments, outcomes)

    def test_saved_links_never_split_a_person(self):
        """What people already linked is no reason for a second voice. `made` has the names for which a run makes one."""
        everyone, unset, advanced = [], ["--new-only"], ["--advanced"]
        both, all_runs = (everyone, unset), (everyone, unset, advanced)
        preset, decomposed = {"type": "custom", "voice": "Aiden", "seed": "-1"}, "Jose\u0301"
        for label, cards, speakers, runs, made in (
                ("somebody is linked to one spelling", {"GUARD": {"alias_of": "Pip"}}, ("PIP", "Pip", "pip"), all_runs, {"Pip"}),
                ("somebody is linked to a spelling without lines", {"GUARD": {"alias_of": "Maria"}}, ("María", "MARIA"), all_runs, {"María"}),
                ("somebody is linked to a near name", {"GUARD": {"alias_of": "ANN ABELL"}}, ("ANNA BELL", "Anna Bell"), all_runs, {"ANNA BELL"}),
                ("two spellings are the end of a link", {"GUARD": {"alias_of": "José"}, "KID": {"alias_of": decomposed}}, ("Jose", "José", decomposed), all_runs, {decomposed}),
                ("the card has another spelling", {"PIP": TRAINED, "GUARD": {"alias_of": "Pip"}}, ("Pip", "pip"), (unset,), set()),
                ("the card has another spelling, and everybody gets a new voice", {"PIP": TRAINED, "GUARD": {"alias_of": "Pip"}}, ("Pip", "pip"), (everyone, advanced), {"Pip"}),
                ("a third spelling joins a linked pair", {"Maria": TRAINED, "MARIA": {"alias_of": "Maria"}}, ("María", "Maria", "MARIA"), all_runs, set()),
                ("a third spelling has the voice on a card of its own", {"Maria": TRAINED, "MARIA": {"alias_of": "Maria"}, "María": TRAINED}, ("María", "Maria", "MARIA"), all_runs, set()),
                ("the same with an old link", {"Maria": TRAINED, "MARIA": {"alias": "Maria"}, "María": TRAINED}, ("María", "MARIA"), all_runs, set()),
                ("a linked pair has only the preset of the page", {"Maria": preset, "MARIA": {"alias_of": "Maria"}}, ("Maria", "MARIA", "María"), both, {"Maria"}),
                ("the person is the narrator", {"narrator": TRAINED, "María": {"alias_of": "narrator"}}, ("Maria", "MARIA", "María"), all_runs, set()),
                ("two spellings beside the card of a near name", {"ANN ABELL": TRAINED}, ("ANNA BELL", "Anna Bell"), all_runs, set()),
                ("a narrator without a card", {"Narrator": preset}, ("NARRATOR", "narrator"), both, {"NARRATOR"}),
                ("an old link of a narrator", {"NARRATOR": {"alias": "TOM"}, "TOM": TRAINED}, ("Narrator", "narrator"), all_runs, set()),
                ("an old link to a name with an approval and no voice", {"TOM": {"alias": "Ann"}, "Ann": {"voice_status": "approved"}}, ("Ann", "TOM"), both, {"Ann"})):
            for arguments in runs:
                with self.subTest(label, arguments=arguments):
                    result = run_book(make_case(cards, speakers, arguments))
                    self.assertEqual((made, ""), (set(result["made"].values()), result["error"]))
                    require_one_voice_per_person(result["saved"], speakers, speakers)
                    if "a card of its own" in label and arguments != unset:
                        self.assertIn("[skip] María keeps its voice", result["printed"])
                    self.assertTrue(all(get_sound(result["saved"], row, index) for index, row in enumerate(result["rows"])), result["saved"])
                    for name, card in cards.items():
                        if tts.get_voice_alias(card):
                            self.assertEqual(card, result["saved"][name])

    def test_links_in_a_circle_stop_the_run_for_nobody_else(self):
        """TOM gets his voice, and the cards in the circle stay as they are. The start of the audio reports the circle."""
        for circle in ({"Jose": {"alias_of": "JOSE"}, "JOSE": {"alias_of": "Jose"}},
                       {"Jose": {"alias_of": "Jose"}},
                       {"Narrator": {"alias_of": "NARRATOR"}, "NARRATOR": {"alias_of": "Narrator"}}):
            for arguments in ([], ["--new-only"], ["--advanced"], ["--speaker", "TOM"], ["--alias-check"]):
                for speakers in ((*circle, "TOM"), ("TOM",)):
                    with self.subTest(circle=circle, arguments=arguments, speakers=speakers):
                        result = run_book(make_case(circle, speakers, arguments))
                        self.assertEqual(({"TOM"}, ""), (set(result["made"].values()), result["error"]))
                        self.assertEqual({**circle, "TOM": "clone"}, {**result["saved"], "TOM": result["saved"]["TOM"]["type"]})
        result = run_book(make_case({"AL": {"alias_of": "Jose"}, "Jose": {"alias_of": "JOSE"}, "JOSE": {"alias_of": "Jose"}}, ("Al", "TOM")))
        self.assertEqual(({"Al", "TOM"}, ""), (set(result["made"].values()), result["error"]))  # Al has no card, and gets a voice of his own

    def test_a_link_leads_to_the_name_that_the_run_printed(self):
        """The run makes a voice for P.I.P, and links Pip to Pip. The two targets are near names."""
        for arguments in ([], ["--new-only"], ["--advanced"]):
            with self.subTest(arguments=arguments):
                saved = self.check(("P.I.P",), {"Pip.": TRAINED}, ["Pip", "P.I.P"], arguments)
                self.assertEqual("Pip.", saved["Pip"]["alias_of"] if arguments != ["--new-only"] else "Pip.")  # it shows that card, so it has a voice
                saved = self.check((), {"Mr. Smith": TRAINED}, ["Mr Smith", "MR. SMITH"], arguments)  # MR. SMITH has the voice of Mr. Smith
                self.assertEqual({"Mr. Smith"}, {card.get("alias_of", name) for name, card in saved.items()})
        # pip has a card of its own. Pip speaks with the one voice of both cards, and keeps it when its preview fails (#3698).
        cards = {"pip": TRAINED, "Pip.": TRAINED}
        saved = self.check(("pip", "Pip"), cards, ("pip", "Pip"), outcomes=["works"])  # one person, one new voice
        self.assertEqual(("clone", "pip"), (saved["pip"]["type"], saved["Pip"]["alias_of"]))
        saved = self.check((), cards, ("pip", "Pip"), outcomes=["preview"])
        self.assertEqual(TRAINED, saved["pip"])
        for target in ({}, "text"):  # the run links Mr Smith to a card without a voice, and makes one for MR. SMITH
            with self.subTest(target=target):
                saved = self.check(("MR. SMITH",), {"Mr Smith": TRAINED, "Mr. Smith": target}, ("Mr Smith", "MR. SMITH"))
                self.assertEqual(TRAINED, saved["Mr Smith"])

    def test_a_run_keeps_the_styles_the_ready_tick_and_the_states_of_a_name_with_a_voice(self):
        """PIP and Pip have a card each with one voice. PIP also has a style change, a Ready tick and lines at two ages."""
        details = {"ready": True, "style_timeline": [{"from_index": 1, "character_style": "Hushed"}]}
        for name, other in (("PIP", "Pip"), ("JOSÉ", "Jose")):
            for speakers in ((name,), (name, other), (other, name)):
                for arguments, new in (([], speakers), (["--speaker", name], (name,)), (["--advanced"], ()), (["--advanced", "--new-only"], ())):
                    with self.subTest(speakers=speakers, arguments=arguments):
                        saved = self.check(new, {name: {**TRAINED, **details}, other: TRAINED}, speakers, arguments, states=name)
                        self.assertEqual((details, None), ({field: saved[name].get(field) for field in details}, saved[name].get("alias_of")))
                        self.assertEqual(2 if "--advanced" in arguments else 0, len(saved[name].get("versions", {})))
                        if new == speakers and len(speakers) > 1:
                            self.assertEqual(saved[name]["ref_audio"], saved[other]["ref_audio"])  # one new voice for the person
            saved = self.check((), {name: TRAINED, other: TRAINED}, (name, other), ["--advanced"], states=True)
            self.assertEqual({name: 2, other: 2}, {spelling: len(card["versions"]) for spelling, card in saved.items()})  # each has lines at two ages

    def test_a_run_keeps_what_the_user_set_on_a_card_with_a_preset(self):
        """Two spellings have a card with a preset. The user ticked Ready, changed the style or made versions on one of them."""
        for details in SETTINGS:
            for name, other in (("PIP", "Pip"), ("Pip", "PIP"), ("JOSÉ", "Jose"), ("Jose", "JOSÉ")):
                for arguments in ([], ["--new-only"], ["--advanced"], ["--speaker", other]):
                    with self.subTest(details=details, name=name, arguments=arguments):
                        saved = self.check((name, other), {name: {**PRESET, **details}, other: PRESET}, (name, other), arguments)
                        self.assertEqual((details, None), ({field: saved[name].get(field) for field in details}, saved[name].get("alias_of")))
                        self.assertEqual(saved[name]["ref_audio"], saved[other]["ref_audio"])  # one new voice for the person

    def test_each_card_keeps_its_own_delivery_lines(self):
        whisper, shout = ([{"from_index": index, "clip": clip}] for index, clip in ((0, "whisper"), (8, "shout")))
        for lines in ({"Pip": whisper, "PIP": shout}, {"Pip": whisper}, {"PIP": shout}):
            with self.subTest(lines=lines):
                cards = {name: {**CLONE, **({"delivery_lines": lines[name]} if name in lines else {})} for name in ("Pip", "PIP")}
                saved = run_book(make_case(cards, ("Pip", "PIP")))["saved"]
                self.assertEqual(lines, {name: card["delivery_lines"] for name, card in saved.items() if "delivery_lines" in card})
                self.assertEqual(saved["Pip"]["ref_audio"], saved["PIP"]["ref_audio"])

    def test_each_card_keeps_a_field_that_the_run_does_not_know(self):
        """A copy of the new voice brings nothing else from the other card."""
        for field, one, two in (("a_field_of_next_year", 1, 2), ("delivery_clips", {"whisper": {"ref_audio": "a.wav"}}, {"shout": {"ref_audio": "b.wav"}})):
            for cards in ({"Pip": one, "PIP": two}, {"Pip": one}, {"PIP": two}):
                with self.subTest(field=field, cards=cards):
                    saved = run_book(make_case({name: {**CLONE, **({field: cards[name]} if name in cards else {})} for name in ("Pip", "PIP")}, ("Pip", "PIP")))["saved"]
                    self.assertEqual(cards, {name: card[field] for name, card in saved.items() if field in card})
                    self.assertEqual(saved["Pip"]["ref_audio"], saved["PIP"]["ref_audio"])

    def test_a_named_card_with_settings_gets_a_voice_and_no_link(self):
        for details in SETTINGS:
            with self.subTest(details=details):
                saved = run_book(make_case({"Pip": CLONE, "PIP": {**CLONE, **details}}, ("Pip", "PIP"), ["--speaker", "PIP"]))["saved"]
                self.assertEqual((CLONE, None), (saved["Pip"], saved["PIP"].get("alias_of")))
                self.assertNotEqual(CLONE["ref_audio"], saved["PIP"]["ref_audio"])

    def test_a_link_never_hides_a_saved_voice_that_the_user_can_go_back_to(self):
        mine, now = {**CLONE, "ref_audio": "mine.wav", "candidate_id": "mine"}, {**CLONE, "candidate_id": "now"}
        for base, saved_voices in ((PRESET, [mine]), (CLONE, [mine, now])):
            for name, other in (("PIP", "Pip"), ("Pip", "PIP"), ("JOSÉ", "Jose"), ("Jose", "JOSÉ")):
                for arguments in ([], ["--advanced"], ["--speaker", other if base is PRESET else name]):
                    with self.subTest(base=base["type"], name=name, arguments=arguments):
                        card = run_book(make_case({name: {**base, "candidates": saved_voices}, other: base}, (name, other), arguments))["saved"][name]
                        self.assertEqual((None, saved_voices), (card.get("alias_of"), card["candidates"][:len(saved_voices)]))
        self.assertFalse(generate_personas.has_user_settings({**CLONE, "candidates": [now], "active_candidate": "now"}))  # only the voice on the card

    def test_only_what_a_run_and_the_page_write_by_themselves_is_no_setting(self):
        """If this fails, a run or the page writes a new field. Add it to VOICE_FIELDS only if the user can't set it."""
        from routers.voices import VoiceConfigItem  # the page saves every field of it, with its default, for a name without a card
        from core import get_trait_assignment_metadata
        self.assertFalse(generate_personas.has_user_settings(VoiceConfigItem().model_dump()))
        self.assertFalse(generate_personas.has_user_settings({**TRAINED, **get_trait_assignment_metadata({}), "persona_voice_audit": {"voice_adapter_id": "oak"}}))
        for arguments in ([], ["--advanced"]):
            for name, card in run_book(make_case({"Pip": PRESET}, ("Pip", "TOM"), arguments))["saved"].items():
                self.assertFalse(generate_personas.has_user_settings(card), (arguments, name, card))
        self.assertFalse(generate_personas.VOICE_FIELDS & {field for details in SETTINGS for field in details})

    def test_a_run_makes_the_states_of_a_name_whose_voice_is_on_the_card_of_another_spelling(self):
        for card, name in (("Pip", "PIP"), ("Jose", "JOSÉ")):
            for arguments in (["--advanced"], ["--advanced", "--new-only"], ["--advanced", "--speaker", name]):
                with self.subTest(name=name, arguments=arguments):
                    saved = self.check((), {card: TRAINED}, (name,), arguments, states=True)
                    self.assertEqual((TRAINED, "oak", 2), (saved[card], saved[name]["adapter_id"], len(saved[name]["versions"])))
        followed = {"Pip": {"alias_of": "TOM"}, "TOM": TRAINED}  # a link to somebody else gives no states
        self.assertEqual(followed, self.check((), followed, ("PIP",), ["--advanced"], states=True))

    def test_an_incoming_link_cannot_split_the_voice_of_a_character_getting_states(self):
        """GUARD needs the exact MARIA card. Maria gets states, and all three spellings keep one base voice."""
        names = ("Maria", "María", "MARIA")
        other = {**TRAINED, "versions": {"old": CLONE}, "ready": True}
        for target, reset in (({}, {"GUARD"}), ({"MARIA": TRAINED}, set()), ({"MARIA": {}}, {"MARIA", "GUARD"})):
            for order in (names, names[::-1]):
                with self.subTest(target=target, order=order):
                    cards = {"Maria": TRAINED, "María": other, "GUARD": {"alias_of": "MARIA"}, **target}
                    result = run_book(make_case(cards, (*order, "GUARD"), ["--advanced"], states="Maria"))
                    self.assertEqual("", result["error"])
                    self.assertEqual(["Maria", "Maria"], sorted(result["made"].values()))
                    for written in (data for data in result["written"] if "GUARD" in data):
                        require_one_voice_per_person(written, names, names)
                    saved = result["saved"]
                    self.assertEqual(cards["GUARD"], saved["GUARD"])
                    self.assertEqual(other, saved["María"])
                    self.assertEqual(2, len(saved["Maria"]["versions"]))
                    self.assertNotIn("versions", saved["MARIA"])
                    for name in (*names, "GUARD"):
                        self.assertEqual(("lora", "oak"), tts.get_voice_sound(saved, name, 0))
                        self.assertEqual(7, saved[get_speaking_name(name, saved)]["seed"])
                    self.assertEqual(reset, {row["speaker"] for index, row in enumerate(result["rows"]) if index in result["reset"]})

    def test_a_partial_state_run_keeps_the_base_on_an_unselected_spelling(self):
        names = ("Jose", "JOSÉ")
        cards = {"Jose": {}, "JOSÉ": TRAINED, "TOM": OTHER}
        for arguments in (["--new-only"], ["--speaker", "Jose"]):
            with self.subTest(arguments=arguments):
                result = run_book(make_case(cards, (*names, "TOM"), ["--advanced", *arguments], states="Jose"))
                self.assertEqual("", result["error"])
                saved = result["saved"]
                self.assertEqual((TRAINED, OTHER), (saved["JOSÉ"], saved["TOM"]))
                self.assertEqual(2, len(saved["Jose"]["versions"]))
                for written in (data for data in result["written"] if "TOM" in data):
                    require_one_voice_per_person(written, names, names)
                self.assertEqual(TRAINED, {key: value for key, value in saved["Jose"].items() if key != "versions"})
                self.assertEqual({"Jose"}, {row["speaker"] for index, row in enumerate(result["rows"]) if index in result["reset"]})

    def test_each_state_save_keeps_one_base_when_another_spelling_starts_empty(self):
        cards = {"Pip": TRAINED, "PIP": {}, "GUARD": {"alias_of": "PIP"}}
        for names in (("Pip", "PIP"), ("PIP", "Pip")):
            with self.subTest(names=names):
                result = run_book(make_case(cards, names, ["--advanced"], states=True))
                self.assertEqual("", result["error"])
                saves = [data for data in result["written"] if "GUARD" in data]
                self.assertEqual(4, len(saves))
                for written in saves:
                    require_one_voice_per_person(written, names, names)
                for name in names:
                    card = result["saved"][name]
                    self.assertEqual("oak", card["adapter_id"])
                    self.assertEqual([name, name], [value["persona_state"]["speaker"] for value in card["versions"].values()])

    def test_filling_a_preset_keeps_its_own_styles_and_finished_lines(self):
        name, other = "Jose", "JOSE\u0301"
        voice = {**PRESET, "seed": 7, "description": "Warm.", "character_style": "Firm and lively.", "default_style": "Strong."}
        for style, default in (("Quiet and careful.", "Soft."), ("", "")):
            with self.subTest(style=style):
                preset = {**PRESET, "seed": 7, "ready": True, "character_style": style, "default_style": default}
                result = run_book(make_case({name: voice, other: preset}, (name, other), ["--advanced", "--new-only"], states=name))
                self.assertEqual("", result["error"])
                saved = result["saved"]
                self.assertEqual(2, len(saved[name]["versions"]))
                self.assertEqual({**preset, "description": voice["description"]}, saved[other])
                self.assertFalse(result["unchecked"])
                self.assertEqual(set(), result["reset"])

    def test_resuming_states_keeps_the_first_preview_on_its_original_spelling(self):
        name, other = "Jose", "JOSE\u0301"
        arguments = ["--advanced", "--new-only"]
        cards = {name: TRAINED, other: {}}
        stopped = run_book(make_case(cards, (name, other), arguments, ["works", "cancel"], states=True))
        self.assertTrue(stopped["error"].startswith("KeyboardInterrupt"))
        first, = stopped["saved"][name]["versions"].items()
        self.assertEqual({}, stopped["saved"][other])
        resumed = run_book(make_case(stopped["saved"], (name, other), arguments, states=True))
        self.assertEqual("", resumed["error"])
        self.assertEqual(3, resumed["previews"])
        saved = resumed["saved"]
        self.assertEqual(first[1], saved[name]["versions"][first[0]])
        for speaker in (name, other):
            self.assertEqual("oak", saved[speaker]["adapter_id"])
            self.assertEqual([speaker, speaker], [v["persona_state"]["speaker"] for v in saved[speaker]["versions"].values()])
        require_one_voice_per_person(saved, (name, other), (name, other))

    def test_a_first_state_save_leaves_idle_states_on_the_original_spelling(self):
        name = "Amelie"
        prior = run_book(make_case({name: TRAINED}, (name,), ["--advanced"], states=True))
        self.assertEqual("", prior["error"])
        source = prior["saved"][name]
        self.assertEqual(2, len(source["versions"]))
        for other in ("AMELIE", "AMELIE\u0301"):
            with self.subTest(other=other):
                result = run_book(make_case({name: source}, (other, name), ["--advanced", "--speaker", other], states=True))
                self.assertEqual("", result["error"])
                first = next(cards for cards in result["written"] if other in cards)
                for saved, count in ((first, 1), (result["saved"], 2)):
                    self.assertEqual(source, saved[name])
                    self.assertEqual(TRAINED, {k: v for k, v in saved[other].items() if k != "versions"})
                    self.assertEqual([other] * count, [v["persona_state"]["speaker"] for v in saved[other]["versions"].values()])

    def test_a_targeted_state_run_copies_only_manual_and_playback_versions(self):
        name, other = "Jose", "JOSE\u0301"
        prior = run_book(make_case({name: TRAINED}, (name,), ["--advanced"], states=True))
        self.assertEqual("", prior["error"])
        states = prior["saved"][name]["versions"]
        idle, used = states
        for playback in ({"active_version": used}, {"version_timeline": [{"from_index": 1, "version_id": used}]},
                         {"version_timeline": [{"from_index": 1, "version_id": "delivery:whisper:" + used}]}):
            with self.subTest(playback=playback):
                source = {**TRAINED, "versions": {**states, "manual": CLONE}, **playback}
                result = run_book(make_case({name: source, other: {}}, (name, other), ["--advanced", "--speaker", other], states=True))
                self.assertEqual("", result["error"])
                saved = result["saved"]
                self.assertEqual(source, saved[name])
                card = saved[other]
                self.assertNotIn(idle, card["versions"])
                self.assertEqual(playback, {key: card[key] for key in playback})
                self.assertEqual(states[used], card["versions"][used])
                self.assertEqual(CLONE, card["versions"]["manual"])
                self.assertEqual([other, other], [v["persona_state"]["speaker"] for key, v in card["versions"].items()
                                                 if key not in (used, "manual")])
                require_one_voice_per_person(saved, (name, other), (name, other))

    def test_a_version_saved_during_a_preview_follows_the_shared_voice(self):
        name, other = "Jose", "JOSE\u0301"
        voice = {**PRESET, "description": "Warm.", "seed": 7, "character_style": "Firm."}
        soft = {**voice, "character_style": "Soft."}
        prior = run_book(make_case({name: voice}, (name,), ["--advanced"], states=True))
        self.assertEqual("", prior["error"])
        source = prior["saved"][name]
        for playback in ({}, {"version_timeline": [{"from_index": 1, "version_id": "soft"}]},
                         {"active_version": "soft", "character_style": "Soft."}):
            with self.subTest(playback=playback):
                edited = {**source, "versions": {**source["versions"], "soft": soft}, **playback}
                result = run_book(make_case({name: source, other: {}}, ("Gus", name, other),
                                            ["--advanced", "--speakers", f"Gus,{other}"], states=True, edits=[(1, name, edited)]))
                self.assertEqual("", result["error"])
                self.assertEqual({name}, result["edited"])
                saved = result["saved"]
                self.assertEqual(edited, saved[name])
                card = saved[other]
                self.assertEqual(playback, {key: card[key] for key in playback})
                self.assertEqual(soft, card["versions"].get("soft"))
                self.assertEqual([other, other], [v["persona_state"]["speaker"] for key, v in card["versions"].items() if key != "soft"])
                self.assertEqual("Soft." if playback else "Firm.", tts.get_materialized_voice_entry(saved, other, 1)["character_style"])
                require_one_voice_per_person(saved, (name, other), (name, other))

    def check_version_edit_during_first_preview(self, before, after, playback, styles):
        name, other = "Amelie", "AMELIE\u0301"
        voice = {**PRESET, "description": "Warm.", "seed": 7, "character_style": "Firm."}
        prior = run_book(make_case({name: voice}, (name,), ["--advanced"], states=True))
        self.assertEqual("", prior["error"])
        source = prior["saved"][name]
        original = {**source, "versions": {**source["versions"], **before}}
        edited = {**source, "versions": {**source["versions"], **after}, **playback}
        result = run_book(make_case({name: original, other: {}}, (other, name), ["--advanced", "--speaker", other],
                                    states=True, edits=[(1, name, edited)]))
        self.assertEqual("", result["error"])
        self.assertEqual({name}, result["edited"])
        first = next(cards for cards in result["written"] if other in cards)
        for saved, count in ((first, 1), (result["saved"], 2)):
            self.assertEqual(edited, saved[name])
            card = saved[other]
            versions = card["versions"]
            self.assertEqual(after, {key: value for key, value in versions.items() if "persona_state" not in value})
            self.assertEqual([other] * count, [v["persona_state"]["speaker"] for v in versions.values() if "persona_state" in v])
            self.assertEqual(playback, {key: card[key] for key in playback})
            self.assertEqual(styles, [tts.get_materialized_voice_entry(saved, other, i)["character_style"] for i in (0, 1)])
            require_one_voice_per_person(saved, (name, other), (name, other))

    def test_a_shared_voice_includes_a_version_saved_during_its_first_preview(self):
        quiet = {"quiet": {**PRESET, "seed": 7, "character_style": "Quiet."}}
        timeline = {"version_timeline": [{"from_index": 1, "version_id": "quiet"}]}
        active = {"active_version": "quiet", "character_style": "Quiet."}
        for playback, styles in (({}, ["Firm.", "Firm."]), (timeline, ["Firm.", "Quiet."]), (active, ["Quiet.", "Quiet."])):
            with self.subTest(playback=playback):
                self.check_version_edit_during_first_preview({}, quiet, playback, styles)

    def test_a_shared_voice_omits_a_version_deleted_during_its_first_preview(self):
        kept = {"loud": {**PRESET, "seed": 7, "character_style": "Loud."}}
        original = {**kept, "quiet": {**PRESET, "seed": 7, "character_style": "Quiet."}}
        self.check_version_edit_during_first_preview(original, kept, {}, ["Firm.", "Firm."])

    def test_new_states_are_no_reason_to_link_a_card_with_settings(self):
        """Two spellings have the same voice, and both speak at two ages. A third one can speak too."""
        for details in SETTINGS:
            for speakers in (("pip", "Pip"), ("PIP", "pip", "Pip"), ("JOSE", "JOS\u00c9", "Jos\u00e9")):
                for arguments in (["--advanced"], ["--advanced", "--speaker", speakers[-2]]):
                    with self.subTest(details=details, speakers=speakers, arguments=arguments):
                        name, other = speakers[-2:]
                        card = run_book(make_case({name: {**CLONE, **details}, other: CLONE}, speakers, arguments, states=True))["saved"][name]
                        kept = {field: {"old": card[field].get("old")} if field == "versions" else card.get(field) for field in details}
                        self.assertEqual((details, None), (kept, card.get("alias_of")))

    def test_new_states_never_replace_the_voice_that_the_user_chose(self):
        """The user linked Jose to JOSE, which has no voice. JOS\u00c9 has one, and gets new states beside it."""
        for cards in ({}, {"JOSE": {}}):
            for speakers in (("Jose", "JOSE", "JOS\u00c9"), ("JOS\u00c9", "JOSE")):
                for arguments in (["--advanced"], ["--advanced", "--new-only"]):
                    with self.subTest(cards=cards, speakers=speakers, arguments=arguments):
                        result = run_book(make_case({"Jose": {"alias_of": "JOSE"}, "JOS\u00c9": CLONE, **cards}, speakers, arguments, states=True))
                        card = result["saved"]["JOS\u00c9"]
                        self.assertEqual((CLONE["ref_audio"], None, 2), (card["ref_audio"], card.get("alias_of"), len(card.get("versions", {}))))
                        self.assertFalse({row["speaker"] for index, row in enumerate(result["rows"]) if index in result["reset"]} & {"JOS\u00c9"})

    def test_a_named_card_keeps_each_thing_that_the_user_set_on_it(self):
        """PIP and Pip have one voice. The user names PIP. A link would switch off what is set on PIP."""
        for field, value in (("ready", True), ("style_timeline", [{"from_index": 1, "character_style": "Hushed"}]), ("versions", {"old": CLONE}),
                             ("version_timeline", [{"from_index": 0, "version_id": None}]), ("voice_presentation", "female")):
            with self.subTest(field=field):
                saved = run_book(make_case({"Pip": TRAINED, "PIP": {**TRAINED, field: value}}, ("Pip", "PIP"), ["--speaker", "PIP"]))["saved"]
                self.assertEqual((TRAINED, value, None), (saved["Pip"], saved["PIP"].get(field), saved["PIP"].get("alias_of")))

    def test_a_voice_does_not_go_to_the_end_of_the_link_of_another_spelling(self):
        """PIP is linked to TOM, who gets his first voice in this run. Pip has a voice of its own."""
        for link in ("alias", "alias_of"):
            for tom in ({}, {"TOM": {}}, {"TOM": {"alias_of": "KIM"}}):
                with self.subTest(link=link, tom=tom):
                    saved = run_book(make_case({"PIP": {link: "TOM"}, "Pip": TRAINED, **tom}, ["Pip", "KIM" if tom.get("TOM") else "TOM"]))["saved"]
                    self.assertEqual("Pip", tts.get_resolved_speaker("Pip", saved))
                    self.assertEqual("oak", saved["Pip"]["adapter_id"])

    def test_a_card_with_settings_is_not_linked_to_somebody_who_gets_a_first_voice(self):
        """Pip is linked to TOM, who has a preset. PIP has a preset and a Ready tick, which a link would switch off."""
        for link in ("alias", "alias_of"):
            for arguments in ([], ["--new-only"], ["--advanced"]):
                with self.subTest(link=link, arguments=arguments):
                    saved = run_book(make_case({"PIP": {**PRESET, "ready": True}, "Pip": {link: "TOM"}, "TOM": PRESET}, ("PIP", "TOM"), arguments))["saved"]
                    self.assertEqual((True, None, "clone"), (saved["PIP"].get("ready"), saved["PIP"].get("alias_of"), saved["PIP"].get("type")))

    def test_two_spellings_that_use_the_voice_of_somebody_else_get_no_states(self):
        for cards, speakers, target in (({"Pip": {"alias": "TOM"}, "TOM": TRAINED}, ("PIP", "pip"), "Pip"), ({"ANN ABELL": TRAINED}, ("ANNA BELL", "Anna Bell"), "ANN ABELL")):
            for arguments in (["--advanced"], ["--advanced", "--new-only"]):
                with self.subTest(target=target, arguments=arguments):
                    saved = run_book(make_case(cards, speakers, arguments, states=True))["saved"]
                    self.assertEqual([(target, None)] * 2, [(saved[name].get("alias_of"), saved[name].get("versions")) for name in speakers])

    def test_a_link_can_lead_to_a_name_that_is_a_link_itself(self):
        """The run links Pip to Pip. and makes a voice for P.I.P. Pip keeps the voice that Pip. gets from its own link."""
        for arguments in ([], ["--new-only"], ["--advanced"]):  # `alias` is the link field of older books
            with self.subTest(arguments=arguments):
                saved = self.check(("P.I.P",), {"Pip.": {"alias": "TOM"}, "TOM": TRAINED}, ("Pip", "P.I.P"), arguments)
                self.assertEqual("Pip.", saved["Pip"]["alias_of"])
        for speakers in (("Kid", "PIP"), ("PIP", "Kid")):  # the user linked TOM to Pip., and the model links Kid to TOM
            with self.subTest(speakers=speakers):
                saved = self.check(speakers, {"Pip.": TRAINED, "TOM": {"alias_of": "Pip."}}, speakers, ["--alias-check"], links={"Kid": "TOM"})
                self.assertEqual(("Pip.", "clone"), (saved["Kid"]["alias_of"], saved["PIP"]["type"]))

    def test_a_name_that_shares_a_card_follows_a_link_that_the_run_gives_the_card(self):
        """PIP has no card and speaks with that of Pip. A link from PIP to Pip would be a second target for one name, and the save refuses that."""
        for speakers, made in (("Pip", ()), ("Pip,Bob", ("Bob",))):
            with self.subTest(speakers=speakers):
                saved = self.check(("Pip", "PIP", *made), {"Pip": TRAINED, "Ann": OTHER}, ("Pip", "PIP", "Ann", "Bob"),
                                   ["--alias-check", "--speakers", speakers], links={"Pip": "Ann"})
                self.assertEqual(("Ann", "Ann"), (saved["Pip"]["alias_of"], saved["PIP"]["alias_of"]))
        saved = self.check((), {"Pip": TRAINED, "Ann": {"alias": "GHOST"}}, ("Pip", "PIP"), ["--alias-check", "--speakers", "Pip"], links={"Pip": "Ann"})
        self.assertEqual((TRAINED, None), (saved["Pip"], saved.get("PIP")))  # Ann has no voice, so Pip keeps its own, and PIP shares it as before

    def test_a_link_to_a_card_that_the_user_deletes_during_the_run_leads_to_another_spelling(self):
        result = run_book(make_case({"Pip.": TRAINED}, ("Pip", "P.I.P"), edits=[(1, "Pip.", None)]))
        self.assertEqual((set(), "P.I.P", "clone"), (get_faults(result), result["saved"]["Pip"]["alias_of"], result["saved"]["P.I.P"]["type"]))

    def test_a_link_that_the_user_adds_during_the_run_does_not_stop_the_save(self):
        """pip speaks with the new link of PIP. A link from pip to PIP would give one name two targets, and the save refuses that."""
        for arguments in (["--speaker", "Pip"], ["--speaker", "Pip", "--advanced"]):
            with self.subTest(arguments=arguments):
                saved = self.check(("Pip",), {"TOM": TRAINED}, ("Pip", "pip"), arguments, edits=[(1, "PIP", {"alias_of": "TOM"})])
                self.assertEqual(("clone", "TOM"), (saved["Pip"]["type"], saved["pip"]["alias_of"]))

    def test_a_voice_that_the_user_gives_a_speaker_during_the_run_does_not_stop_the_save(self):
        """JOSE is linked to José, and Jose gets a voice from the user. jose shared it, and a link from jose to Jose would give one name two targets."""
        names = ("Bob", "JOSE", "jose", "Jose")
        saved = self.check(("Bob", "JOSE"), {"José": TRAINED}, names, ["--speakers", "Bob,JOSE"], ("works",), edits=[(1, "Jose", CLONE)])
        self.assertEqual(("clone", "José", CLONE, CLONE), (saved["Bob"]["type"], saved["JOSE"]["alias_of"], saved["Jose"], saved["jose"]))
        # When all spellings are in the run (#3728), both JOSE and jose link to José while Jose keeps the user's mid-run edit.
        for arguments in ([], ["--advanced"]):
            with self.subTest(arguments=arguments):
                saved = self.check(("Bob", "JOSE", "jose"), {"José": TRAINED}, names, arguments, ("works",), edits=[(1, "Jose", CLONE)])
                self.assertEqual(("clone", "José", CLONE, "José"),
                                 (saved["Bob"]["type"], saved["JOSE"]["alias_of"], saved["Jose"], saved["jose"]["alias_of"]))

    def test_a_link_to_a_name_that_keeps_its_voice_speaks_with_it(self):
        """The model links A to B and B to C. The preview of C fails, so B keeps its voice, and A must speak with it too."""
        for speakers in (("Ann", "Bob", "Sue"), ("Sue", "Bob", "Ann")):
            with self.subTest(speakers=speakers):
                result = run_book(make_case({"Bob": TRAINED}, speakers, ["--alias-check"], ["preview"], links={"Ann": "Bob", "Bob": "Sue"}))
                self.assertEqual((set(), "Bob", TRAINED), (get_faults(result), result["saved"]["Ann"]["alias_of"], result["saved"]["Bob"]))

    def test_a_new_voice_of_a_card_with_an_old_link_is_saved(self):
        """ANN and Sue have the link field of older books. Ann! avoids looping onto ANN (#3846), and Sue keeps speaking with Ann!.
        Only a run for Sue alone replaces the link (#3841)."""
        old = {"alias": "Ann!"}
        saved = self.check(("Ann!", "Sue"), {"Ann!": TRAINED, "ANN": old, "Sue": old}, ("Ann!", "Sue"))
        self.assertEqual(("clone", old), (saved["Ann!"].get("type"), saved["Sue"]))
        for arguments in ([], ["--new-only"], ["--speakers", "Sue"], ["--advanced"]):
            with self.subTest(arguments=arguments):
                saved = self.check((), {"TOM": TRAINED, "Sue": {"alias": "TOM"}}, ("Sue",), arguments)
                self.assertEqual({"TOM": TRAINED, "Sue": {"alias": "TOM"}}, saved)
        saved = self.check(("Sue",), {"TOM": TRAINED, "Sue": {"alias": "TOM"}}, ("Sue",), ["--speaker", "Sue"])
        self.assertEqual(("clone", None), (saved["Sue"].get("type"), saved["Sue"].get("alias")))
        saved = self.check((), {"Ann!": {"alias": "Sue"}, "Sue": CLONE, "SUE": CLONE}, ("Sue", "SUE", "Ann!"), ["--new-only"], edits=[(1, "SUE", None)])
        self.assertEqual((CLONE, {"alias": "Sue"}), (saved["Sue"], saved["Ann!"]))

    def test_a_card_that_became_plain_text_does_not_stop_the_rule(self):
        """PIP shares the card of Pip., and a broken file edit leaves text there. The save must go on."""
        after = get_voices_with_kept_names({"Pip.": TRAINED}, {"Pip.": "text", "Ann": CLONE}, ["PIP"])
        self.assertEqual(("text", CLONE, "Pip."), (after["Pip."], after["Ann"], after["PIP"]["alias_of"]))

    def test_only_an_added_link_becomes_a_copy(self):
        """jose shares the card of Jose and gets a copy, because JOSE is linked to José. Tom gets its own card back whole: its link leads to a name without a voice."""
        tom = {**TRAINED, "narrator_strategy": "focus"}
        before = {"José": TRAINED, "Jose": CLONE, "Tom": tom}
        after = get_voices_with_kept_names(before, {**before, "JOSE": {"alias_of": "José"}, "Tom": {**tom, "alias_of": "Bob"}}, ["jose", "Tom"])
        self.assertEqual((CLONE, tom), (after["jose"], after["Tom"]))

    def test_a_line_that_the_editor_gave_to_another_spelling_keeps_its_voice(self):
        saved = self.check(("Narrator",), {"NARRATOR": TRAINED}, ["Narrator"], ["--speaker", "Narrator"], renamed={3: "narrator"})
        self.assertEqual({"alias_of": "NARRATOR", "seed": -1}, saved["narrator"])

    def test_a_run_for_somebody_else_adds_no_link_to_a_shared_voice(self):
        saved = self.check(("ANN",), {"PIP": TRAINED, "Pip": TRAINED}, ["pip", "ANN"], ["--speaker", "ANN"])
        self.assertEqual({"PIP", "Pip", "ANN"}, set(saved))

    def test_a_name_without_lines_keeps_its_voice(self):
        cards, speakers = {"PIP": TRAINED, "GUARD": {"alias_of": "Pip"}}, ["Pip", "pip"]
        for new, arguments, outcomes in ((("Pip",), ["--speaker", "Pip"], ["works"]), ((), ["--advanced"], ["works", "cancel"])):
            with self.subTest(arguments=arguments):
                renamed = {index: "TOM" for index in range(2 * PERSIST_LINES, 4 * PERSIST_LINES)}  # the lines of pip
                saved = self.check(new, cards, speakers, arguments, outcomes, states=True, renamed=renamed)
                self.assertEqual({"alias_of": "PIP", "seed": -1}, saved.get("pip"))

    def test_a_link_names_the_card_that_the_name_shared(self):
        linked = {"PIP": {"alias": "TOM"}, "TOM": TRAINED, "GUARD": {"alias_of": "Pip"}}
        for name, target, cards, speaker in (("pip", "PIP", linked, "Pip"), ("NARRATOR", "Narrator", {"Narrator": TRAINED}, "narrator")):
            with self.subTest(name=name):  # not to TOM, or a later change of PIP would not reach pip
                saved = self.check((speaker,), cards, [speaker, name], ["--speaker", speaker])
                self.assertEqual({"alias_of": target, "seed": -1}, saved.get(name))
        before = {"NARRATOR": {"alias_of": "TOM"}, "narrator": CLONE, "TOM": TRAINED}  # Narrator could be either of two cards
        after = get_voices_with_kept_names(before, {**before, "NARRATOR": CLONE}, ["Narrator"])
        self.assertEqual({"alias_of": "TOM", "seed": -1}, after.get("Narrator"))

    def test_a_link_that_the_run_added_is_not_taken_for_a_change_of_the_user(self):
        result = run_book(make_case({"José": TRAINED}, ["JOSE", "Jose"], ["--advanced"], states="Jose"))  # the first state of Jose links JOSE to José
        self.assertEqual((set(), {"JOSE"}), (get_faults(result), set(result["linked"])))
        self.assertEqual(2, len(result["saved"]["Jose"]["versions"]))
        self.assertNotIn("changed during generation", result["printed"])

    def test_a_failed_preview_keeps_the_voice_of_a_card_without_a_type(self):
        for card in UNTYPED:
            for arguments in ([], ["--advanced"], ["--advanced", "--age-group", "adult"]):
                for outcome in ("preview", "store", "model"):
                    with self.subTest(card=card, arguments=arguments, outcome=outcome):
                        saved = self.check((), {"Pip": card}, ["Pip"], arguments, [outcome])["Pip"]
                        text = generate_personas.PERSONA_TEXT_FIELDS  # only these may change
                        self.assertEqual(*({field: value for field, value in fields.items() if field not in text} for fields in (card, saved)))

    def test_a_damaged_card_of_another_spelling_does_not_stop_a_run(self):
        for damaged in ({"PIP": "text"}, {"PIP": ["list"]}, {"PIP": {"alias": "TOM"}, "TOM": {"alias": "PIP"}},
                        {"PIP": {"type": "ensemble", "members": ["PIP"]}}, {"PIP": {"type": "ensemble", "members": ["TOM"]}}):
            for arguments in ([], ["--advanced"], ["--advanced", "--new-only"]):
                with self.subTest(damaged=damaged, arguments=arguments):
                    result = run_book(make_case({**damaged, "GUARD": {"alias_of": "Pip"}}, ["Pip"], arguments, states=True))
                    self.assertEqual((set(), ""), (get_faults(result), result["error"]))
                    self.assertTrue(tts.voice_is_set(result["saved"]["Pip"]))
                    self.assertIsNotNone(get_sound(result["saved"], result["rows"][0], 0))
        crowd = {"Pip": {"type": "ensemble", "members": ["TOM"]}}  # TOM has no voice yet
        self.assertEqual(crowd, self.check((), crowd, ["Pip"], outcomes=["preview"]))

    def test_an_empty_card_neither_gives_nor_takes_a_voice(self):
        saved = self.check((), {"PIP": {}, "Pip": TRAINED}, ["Pip"])  # the run links Pip to PIP, which has no voice
        self.assertEqual(TRAINED, saved["Pip"])
        saved = run_book(make_case({"Pip": {}, "PIP": TRAINED, "GUARD": {"alias_of": "Pip"}}, ["Pip"], outcomes=["preview"]))["saved"]
        self.assertEqual("design", saved["Pip"]["type"])  # it had no voice, so it gets the text of the failed preview

    def test_the_text_of_a_failed_preview_is_not_the_voice_of_another_name(self):
        for cards, speakers, arguments in (
                ({"NARRATOR": {"alias_of": "TOM", "seed": -1}, "Narrator": TRAINED}, ("Narrator", "TOM"), []),
                ({"NARRATOR": {"alias_of": "TOM", "seed": -1}, "Narrator": TRAINED}, ("Narrator", "TOM"), ["--advanced"])):
            with self.subTest(cards=cards, arguments=arguments):
                result = run_book(make_case(cards, speakers, arguments, ["preview"]))
                self.assertEqual((set(), set()), (get_faults(result), result["reset"]))
                self.assertEqual(cards, {name: result["saved"][name] for name in cards})
        cards = {"TOM": CLONE, "Pip": {}}  # the run links TOM to Pip, and then makes no voice for Pip
        self.assertEqual(cards, self.check((), cards, ["TOM", "Pip"], ["--alias-check"], ["preview"], links={"TOM": "Pip"}))
        cards = {"TOM": CLONE}  # the same without a card for Pip
        self.assertEqual(cards, self.check((), cards, ["TOM", "Pip"], ["--alias-check"], ["preview"], links={"TOM": "Pip"}))

    def test_the_states_of_a_new_card_come_with_the_voice_that_the_name_has(self):
        shared = {**TRAINED, "versions": {"old": CLONE}, "version_timeline": [{"from_index": 0, "version_id": "old"}]}
        for cards, base in (({"PIP": TRAINED}, TRAINED), ({"PIP": shared}, shared), ({"PIP": {"alias": "TOM"}, "TOM": TRAINED}, TRAINED)):
            for outcomes in (["works"], ["works", "preview"], ["preview", "works"], ["works", "cancel"]):
                with self.subTest(cards=cards, outcomes=outcomes):
                    saved = self.check((), {**cards, "GUARD": {"alias_of": "Pip"}}, ["Pip"], ["--advanced"], outcomes, states=True)
                    self.assertEqual(base, {field: saved["Pip"][field] for field in base} | ({"versions": {"old": CLONE}} if base is shared else {}))
                    self.assertEqual(outcomes.count("works") + (outcomes == ["works"]) + (base is shared), len(saved["Pip"]["versions"]))

    def test_a_state_that_the_user_deletes_during_the_run_stays_deleted(self):
        shared = {**TRAINED, "versions": {"old": CLONE, "older": CLONE}}
        saved = self.check((), {"PIP": shared, "GUARD": {"alias_of": "Pip"}}, ["Pip"], ["--advanced"], states=True,
                           edits=[(2, "Pip", "delete the state old")])
        self.assertEqual((3, True), (len(saved["Pip"]["versions"]), "older" in saved["Pip"]["versions"]))

    def test_a_state_that_the_user_adds_during_the_run_is_no_skipped_change(self):
        result = run_book(make_case({"Pip": CLONE}, ["Pip"], ["--advanced"], states=True, edits=[(2, "Pip", "add the state own")]))
        self.assertEqual((set(), 0, 3), (get_faults(result), result["skips"], len(result["saved"]["Pip"]["versions"])))

    def test_a_voice_that_the_user_saves_during_the_run_is_the_voice_afterwards(self):
        take = {**CLONE, "ref_audio": "user.wav"}  # another recording of the same line
        for name, voice, cards, arguments in (
                ("PIP", OTHER, {"PIP": TRAINED, "GUARD": {"alias_of": "Pip"}}, ["--advanced"]),  # shared: the copy holds the new voice
                ("Pip", OTHER, {"Pip": CLONE}, []), ("Pip", OTHER, {"Pip": CLONE}, ["--advanced"]), ("Pip", OTHER, {}, []),
                ("Pip", {**PRESET, **CLONE}, {"Pip": {**CLONE, **PRESET}}, []),  # only another type: the clip was there before
                ("Pip", take, {"Pip": CLONE}, []), ("Pip", OTHER, {"Pip": CLONE}, ["--advanced", "--age-group", "adult"])):
            with self.subTest(name=name, voice=voice, cards=cards, arguments=arguments):
                saved = self.check((), cards, ["Pip"], arguments, states=True, edits=[(1, name, voice)])["Pip"]
                self.assertEqual(voice, {field: value for field, value in saved.items() if field not in ("candidates", "active_candidate", "versions")})

    def test_a_card_that_the_run_added_follows_the_changes_of_the_user(self):
        for cards, speakers, changed in (
                ({"PIP": TRAINED, "GUARD": {"alias_of": "Pip"}}, ["pip", "Pip"], "pip"),  # the run had linked it to PIP
                ({"narrator": TRAINED}, ["NARRATOR", "Narrator", "TOM"], "narrator")):  # NARRATOR had a copy of the voice that the user replaces
            for outcomes in (["works", "works"], ["works", "preview"]):  # a state is saved after the change, or only the last save comes after it
                with self.subTest(speakers=speakers, outcomes=outcomes):
                    result = run_book(make_case(cards, speakers, ["--advanced", "--speakers", ",".join(speakers[1:])], outcomes,
                                                states=True, edits=[(2, changed, OTHER)]))
                    self.assertEqual((set(), OTHER), (get_faults(result), result["saved"].get(speakers[0])))

    def test_a_changed_card_of_the_run_takes_no_voice_from_the_other_spellings(self):
        cards = {"PIP": {**TRAINED, "versions": {"old": CLONE}}, "GUARD": {"alias_of": "Pip"}}
        for name, change in (("Pip", "delete the state old"), ("Pip", OTHER), ("pip", OTHER)):  # the run made a card for Pip, and linked pip and Pip.
            for outcomes in (["works", "works"], ["works", "works", "preview"], ["works", "preview"]):
                with self.subTest(name=name, change=change, outcomes=outcomes):
                    result = run_book(make_case(cards, ["Pip", "pip", "Pip."], ["--advanced"], outcomes, states=True, edits=[(2, name, change)]))
                    self.assertEqual(set(), get_faults(result))
                    for other in {"Pip", "pip", "Pip."} - {name}:
                        self.assertIn("lora_models/oak", get_text(get_sound(result["saved"], {"speaker": other, "text": "A line."}, 0)))
        saved = run_book(make_case({}, ["Pip", "pip", "Pip."], ["--advanced"], states=True, edits=[(2, "Pip", OTHER)]))["saved"]
        self.assertEqual("Pip", saved["pip"]["alias_of"])  # pip had no voice to keep, and without the link two cards fit its name

    def test_a_card_that_the_user_puts_in_place_of_a_link_of_the_run_is_never_removed(self):
        """TOM is linked to Pip, whose preview failed. The user removed the card that Pip shared, and gave Pip its own voice."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "voice_config.json")
            path.write_text(json.dumps({"TOM": TRAINED, "Pip": OTHER}))
            with patch("builtins.print"):
                generate_personas.save_generated_voice_config(
                    str(path), {"Pip": {"type": "design", "description": "Bright, quick voice."}}, {"TOM": TRAINED}, ["TOM", "Pip"],
                    {"TOM": "Pip"}, failed=["Pip"], added={"Pip": {"alias_of": "PIP", "seed": -1}})
            self.assertEqual(OTHER, json.loads(path.read_text()).get("Pip"))

    def test_a_link_that_an_earlier_save_of_the_run_added_gives_way_to_the_states_of_the_name(self):
        for later in ("works", "preview", "cancel"):
            with self.subTest(later=later):
                cards = {"PIP": TRAINED, "GUARD": {"alias_of": "pip"}, "KID": {"alias_of": "P.I.P"}}
                saved = self.check((), cards, ["P.I.P", "pip"], ["--advanced"], ["works", "works", later], states=True)["pip"]
                self.assertEqual((TRAINED, 2) if later == "works" else ({"alias_of": "PIP", "seed": -1}, 0),
                                 ({field: value for field, value in saved.items() if field != "versions"}, len(saved.get("versions", {}))))

    def test_a_name_without_a_voice_gets_its_own_and_not_that_of_another_spelling(self):
        for arguments in ([], ["--advanced"]):
            with self.subTest(arguments=arguments):
                result = run_book(make_case({"GUARD": {"alias_of": "Pip"}}, ["Pip", "pip", "PIP"], arguments, states=True))
                self.assertEqual((set(), ""), (get_faults(result), result["error"]))
                for name in ("Pip", "pip", "PIP"):
                    made = {path for path, speaker in result["made"].items() if speaker == name}
                    self.assertEqual(made, set(re.findall(r"designed_voices/[^\"]+", get_text(result["saved"][name]))))
        result = run_book(make_case({"GUARD": {"alias_of": "Pip."}}, ["PIP", "Pip."], ["--advanced"], ["works", "works", "preview"], states="PIP"))
        self.assertEqual((set(), "design"), (get_faults(result), result["saved"].get("Pip.", {}).get("type")))  # its text, and not the new voice of PIP

    def test_only_the_first_state_becomes_the_voice_and_only_without_an_own_one(self):
        saved = run_book(make_case({}, ["Pip"], ["--advanced"], ["preview", "works"], states=True))["saved"]
        self.assertEqual(({"versions"}, 1), (set(saved["Pip"]), len(saved["Pip"]["versions"])))
        own = {**TRAINED, "alias": "TOM"}  # an old link leads to a card without a chosen voice, and the voice of Pip is still the user's
        saved = run_book(make_case({"Pip": own, "TOM": {"gender": "male"}}, ["Pip"], ["--advanced"], states=True))["saved"]["Pip"]
        self.assertEqual((own, 2), ({field: value for field, value in saved.items() if field != "versions"}, len(saved["versions"])))

    def test_a_link_of_one_narrator_spelling_that_leads_nowhere_hides_no_voice(self):
        for link in ("NARRATOR", "TOM"):
            for card in (TRAINED, {"gender": "male"}):
                with self.subTest(link=link, card=card):
                    saved = self.check((), {"NARRATOR": {"alias": link}, "Narrator": card}, ["Narrator"], outcomes=["preview"])
                    self.assertIsNotNone(get_sound(saved, {"speaker": "Narrator", "text": "A line."}, 0))

    def test_a_copied_card_starts_no_narrator_strategy(self):
        shared = {**TRAINED, "narrator_strategy": "gender", "versions": {"old": CLONE}}
        self.check((), {"narrator": shared}, ["NARRATOR"], ["--advanced"], states=True)
        self.check(("Narrator",), {"narrator": shared}, ["NARRATOR", "Narrator"], ["--speaker", "Narrator"])
        saved = self.check((), {"Narrator": shared}, ["Narrator", "NARRATOR", "narrator"], ["--speaker", "narrator"], ["preview"])
        self.assertEqual({"Narrator": shared}, saved)
        saved = run_book(make_case({"Narrator": shared}, ["Narrator", "NARRATOR", "narrator"], ["--speaker", "narrator"]))
        self.assertEqual((set(), {"Narrator", "narrator"}), (get_faults(saved), set(saved["saved"])))  # a link of NARRATOR would stop the strategy
        saved = self.check((), {"Narrator": shared}, ["NARRATOR"], ["--advanced"], states=True)
        self.assertEqual("gender", saved["NARRATOR"]["narrator_strategy"])  # Narrator starts one, so NARRATOR goes on with it
        for old, new in itertools.permutations(("narrator", "Narrator", "NARRATOR"), 2):
            with self.subTest(old=old, new=new):
                saved = run_book(make_case({old: shared}, [old, new], ["--speaker", new]))["saved"]
                self.assertEqual((shared, None if old == "narrator" else "gender"), (saved[old], saved[new].get("narrator_strategy")))


class PersonaRunVoiceRuleTests(unittest.TestCase):
    def test_every_name_keeps_its_voice_unless_the_run_made_it_a_new_one(self):
        ran = states = saves = 0
        for seed in range(int(os.environ.get("AA2_VOICE_RULE_BOOKS", 200))):
            result = run_book(make_book(seed))
            ran += bool(result["previews"])
            states += "persona_state" in get_text(result["saved"])
            saves += bool(result["edited"])
            self.assertEqual(set(), get_faults(result), f"seed {seed}")
        self.assertTrue(ran > 100 and states > 15 and saves > 5, (ran, states, saves))  # or the books check too little


if __name__ == "__main__":
    unittest.main()
