"""What a cast says after it is applied, against random books (#3673, #3714).

`NoteOracle` knows the text of each note, and the condition that makes it true. It finds
the condition with the renderer, not with the functions that write the notes. A note must
appear exactly when its condition holds. The same books check that no voice, version or
seed is lost, and that each one still sounds as the book played it. All names and voices
are synthetic.
"""
import copy
import itertools
import json
import random
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from routers import voice_library
from tests.test_voice_collisions import clone, custom, ensemble, lora
from tts import (active_version_id, get_chunk_render_voice_selection, get_voice_alias, get_voice_render_identity,
                 resolve_narrator_voice_config, voice_category)
import voice_candidates
from voice_candidates import USED_BY_CATEGORY, get_entry_using_candidate, get_refused_fields, is_same_voice

STATE = "state_" + "c" * 24
PEOPLE = ["ANNA", "BEN", "EVE", "NARRATOR", "Narrator", "Jose", "JOSE", "José"]
SPELLINGS = [{"NARRATOR", "Narrator"}, {"Jose", "JOSE", "José"}]
VERSION_IDS = ["teen", "old", "ill", "teen (2)"]
PICKS = ["gender", "age", "gender_age", "chapter"]
LINES = range(8)  # the last voice change is at line 6


def get_random_voice(rng):
    voice = rng.choice([
        lambda: custom(rng.choice(["Eric", "Ryan"])), lambda: custom("Eric", description=rng.choice(["warm", "dry"])),
        lambda: clone(rng.choice(["a.wav", "b.wav"])), lambda: {"type": "design", "description": rng.choice(["low", "high"])},
        lambda: lora(rng.choice(["tenor", "bass"])), lambda: ensemble("BEN", "EVE")])()
    voice.pop("seed", None)
    for field, chance, values in (
            ("seed", .6, [-1, "-1", 0, 7, "12", None, "", "x", 1.5, True]), ("character_style", .3, ["soft", " ", ""]),
            ("gender", .5, ["male", "female"]), ("age_group", .5, ["child", "adult", ""])):
        if rng.random() < chance:
            voice[field] = rng.choice(values)
    return voice


def get_random_card(rng, names=()):
    card = get_random_voice(rng)
    if rng.random() < .4:
        card["candidates"] = [{**get_random_voice(rng), "candidate_id": f"saved-{i}"} for i in range(rng.randrange(1, 4))]
    if rng.random() < .5:
        card["versions"] = {key: get_random_voice(rng) for key in rng.sample(VERSION_IDS, rng.randrange(4))}
        if rng.random() < .3:
            card["versions"][STATE] = {**get_random_voice(rng), "persona_state": {"n": 1}}
        if rng.random() < .2:
            card["versions"][rng.choice(VERSION_IDS)] = rng.choice([5, None, "text"])
        if names and rng.random() < .1:
            card["versions"]["old"] = {**get_random_voice(rng), "alias_of": rng.choice(["", *names])}
        if rng.random() < .6:
            card["version_timeline"] = [{"from_index": rng.randrange(7), "version_id": rng.choice([*card["versions"], None])}
                                        for _ in range(rng.randrange(1, 4))]
    if names and rng.random() < .5:
        card["alias_of"] = rng.choice(names)
    if rng.random() < .5:
        card["narrator_strategy"] = rng.choice([*PICKS, *PICKS, "global", "focus", "odd", 5])
    return card


def without(card, *fields):
    return {key: value for key, value in card.items() if key not in fields}


def get_seed(voice):
    try:
        return int(voice.get("seed", -1))
    except (TypeError, ValueError):
        return -1


def get_uses(char, old, key):
    """-> (whether some line of narration plays this version alone, whether a voice change plays it over the card)"""
    version, alias = old["versions"][key], get_voice_alias(old)
    alone = not alias and any(resolve_narrator_voice_config(char, {char: old}, chunk)[char] == version
                              for chunk in get_narration_chunks(old))
    speaks_as_alias = alias and get_voice_alias({**old, **version}) == alias
    return alone, any(active_version_id(old, line) == key for line in LINES) and not speaks_as_alias


def get_own_versions(char, old, card):
    """The versions of the old card. One without a seed takes the old card's, if the new card has another one.
    A version that only the narrator selection chose never had the seed of the card. One that had both uses can
    keep one of them: narration by gender or age, if it can still choose the version, and else the voice change."""
    seed = old["seed"] if "seed" in old and "seed" not in get_refused_fields(old) else get_seed(old)
    own = dict(old.get("versions") or {})
    for key, version in own.items():
        if isinstance(version, dict) and get_seed(old) != get_seed(card):
            alone, changed = get_uses(char, old, key)
            if not alone or (changed and (old["narrator_strategy"] == "chapter" or not is_choosing(char, card))):
                own[key] = {"seed": seed, **version}
    return own


def is_copy(key, old, card, member):
    """Whether this version has the free name of a version that the cast brings again. No voice change uses it."""
    version, theirs, used = old["versions"][key], member.get("versions") or {}, old.get("version_timeline") or []
    name = re.fullmatch(r"(.+) \(\d+\)", key)
    same = theirs.get(name[1]) if name else None
    return (isinstance(same, dict) and key not in theirs and key not in {point["version_id"] for point in used}
            and {"seed": get_seed(card), **same} == {"seed": get_seed(old), **version})


def get_render(voice):
    """What the voice renders with. An empty text box and a missing one are the same. A field that another kind of voice
    left behind has no sound."""
    unused = {key for key, kind in USED_BY_CATEGORY.items() if kind != voice_category(voice)}
    return {**{key: None if key in unused else value or None for key, value in get_voice_render_identity(voice).items()},
            "seed": get_seed(voice)}


def get_heard(voices, name, chunk=None, line=0):
    """-> (the name whose card speaks, what it renders with)"""
    name, voices, _ = get_chunk_render_voice_selection(voices, name, chunk or {}, line)
    return name, get_render(voices[name])


def get_sound(voices, name, line=0):
    """The voice alone, or None when the line cannot be rendered. The app gives each speaker a style and a seed."""
    try:
        heard = get_heard(voices, name, line=line)[1]
    except (KeyError, ValueError):
        return None
    return {"clone": heard["ref_audio"], "design": heard["description"], "lora": heard["adapter_id"],
            "ensemble": str(sorted(heard["members"] or []))}.get(heard["type"], heard["voice"] or "Ryan")


def get_narration_chunks(*cards):
    ids = {key for card in cards for key in card.get("versions") or {}}
    return [{"narrator_gender": gender, "narrator_age_group": age, "narrator_version": key}
            for gender, age, key in itertools.product((None, "male", "female"), (None, "child", "adult"), (None, *ids))]


def is_choosing(char, card):
    """Whether some line makes the narrator selection of this card choose one of its versions."""
    voices = {char: card}
    return any(resolve_narrator_voice_config(char, voices, chunk) is not voices for chunk in get_narration_chunks(card))


class NoteOracle:
    """The notes that a cast must give for one character. `member` is the voice of the cast."""

    def __init__(self, char, before, after, member):
        self.char, self.name, self.after, self.member = char, self.quoted([char]), after, member
        self.old, self.card = before[char], after[char]
        # The renderer reads the narrator selection of these two names only.
        self.narrates = char in ("NARRATOR", "Narrator")

    @staticmethod
    def label(card):
        labels = dict(re.findall(r'<option value="(\w+)" data-i18n="voices\.narrator\.[\w-]+">([^<]+)</option>',
                                 (Path(__file__).parent.parent / "static/index.html").read_text(encoding="utf-8")))
        selection = card.get("narrator_strategy")
        return labels.get(selection, "Global") if isinstance(selection, str) else "Global"

    @staticmethod
    def quoted(names):
        return ", ".join(json.dumps(name, ensure_ascii=False) for name in names)

    def get_expected(self):
        """The notes about this character alone. `get_used` has its part of the notes for all of them."""
        return [*self.get_alias_notes(), *self.get_narrator_notes()]

    def get_alias_notes(self):
        speaks_as = get_heard(self.after, self.char, line=-1)[0]
        if speaks_as == self.char or not get_voice_alias(self.card):
            old = get_voice_alias(self.old)
            return [f'"Alias of" is now None for {self.name} (it was {self.quoted([old])}), '
                    f"because this cast has a voice for {self.name}."] if old else []
        cast_voice = get_sound({"CAST": without(self.card, "alias_of", "version_timeline")}, "CAST")
        still = {name: without(card, "version_timeline") for name, card in self.after.items()}
        if not any(self.char in group and speaks_as in group for group in SPELLINGS):
            speaks_as = get_voice_alias(self.card)
        if all(get_sound(self.after, speaks_as, line) in (cast_voice, None) for line in range(8)):
            return []
        other = self.quoted([speaks_as])
        advice = "" if get_sound(still, speaks_as) in (cast_voice, None) else f" Choose the same cast voice for {other} too."
        return [f"{self.name} still speaks with the voice of {other}, because both names are one person.{advice}"]

    def get_narrator_notes(self):
        notes, shown, wanted = [], self.label(self.card), self.label(self.member)
        kept, states = [], []
        for key, version in (self.card.get("versions") or {}).items():
            if isinstance(version, dict):
                (states if "persona_state" in version else kept).append(key)
        old_versions, versions = get_own_versions(self.char, self.old, self.card), self.card.get("versions") or {}
        base = without(self.card, "alias_of", "version_timeline")
        if self.narrates:
            would_choose = is_choosing(self.char, {**base, "narrator_strategy": self.member.get("narrator_strategy")})
            if would_choose and not is_choosing(self.char, self.member):
                own = self.quoted(sorted(kept)) or "the character states"
                notes.append(f'The narrator selection of {self.name} is now "Global", because this cast selects by "{wanted}" '
                             f"but has no saved versions. The book keeps its own: {own}. "
                             f'To let narration choose from them, set the narrator selection to "{wanted}".')
            elif self.label(self.old) not in ("Global", shown):
                notes.append(f'The narrator selection of {self.name} is now "{shown}" (it was "{self.label(self.old)}").')
        chooses = self.narrates and is_choosing(self.char, base)
        gone = [key for key, version in old_versions.items() if versions.get(key) != version]
        moved = sorted(key for key in gone if chooses and isinstance(old_versions[key], dict))
        for key in gone:
            if key not in moved and key in (self.member.get("versions") or {}):
                place, = {next(name for name in versions if versions[name] == old_versions[key])}
                notes.append(f"The saved version {self.quoted([key])} of {self.name} now comes from the cast. "
                             f"The one that had this name stays as {self.quoted([place])}.")
        if moved:
            points = {point["version_id"] for point in self.old.get("version_timeline") or []}
            left = {point["version_id"] for point in self.card.get("version_timeline") or []}
            ended = " The voice changes that used them are removed." if points & set(moved) - left else ""
            notes.append(f'The narrator selection "{shown}" chooses among the saved versions of {self.name}. So that it chooses '
                         f"from the cast's, these versions of the book are now saved candidates: {self.quoted(moved)}.{ended}")
        self.told_states = self.narrates and is_choosing(self.char, {**base, "versions": {key: versions[key] for key in states}})
        if self.told_states:
            notes.append(f'The character states of {self.name} stay in this book, and the narrator selection "{shown}" also '
                         "chooses among them.")
        return notes

    def get_used(self):
        """-> (the user's versions, the character states) that the voice changes of the new card play"""
        card, used = without(self.card, "narrator_strategy"), ([], [])
        for key in sorted({active_version_id(card, line) for line in LINES} - {None}):
            version = (card.get("versions") or {}).get(key)
            always = {**card, "version_timeline": [{"from_index": 0, "version_id": key}]}
            # The version decides when it has an alias of its own, or when it makes the character speak.
            if isinstance(version, dict) and (get_voice_alias(version) not in (None, get_voice_alias(card)) or get_heard(
                    {**self.after, self.char: always}, self.char)[0] == self.char):
                used["persona_state" in version].append(key)
        return used


class RandomBookTests(unittest.TestCase):
    def apply(self, members, mapping, book):
        library = {"shared": {}, "casts": {"series": {"members": {key: {"config": value} for key, value in members.items()}}}}
        speakers = dict.fromkeys(PEOPLE, 1)
        cast_voices, _ = voice_library._apply_cast_mapping(library, "series", mapping, {})
        after, applied = voice_library._apply_cast_mapping(library, "series", mapping, book, speakers=speakers)
        self.assertEqual(list(mapping), applied)
        return after, voice_library.get_cast_apply_notes(book, after, cast_voices, applied)

    def check_book(self, seed):
        """-> the notes that this book got, without names."""
        rng = random.Random(seed)
        names = rng.sample(PEOPLE, rng.randrange(2, 6))
        book = {}
        for name in names:
            others = [other for other in names if other != name]
            # Another spelling of the same person comes twice as often.
            others += [other for other in others if any({name, other} <= group for group in SPELLINGS)]
            if rng.random() < .1:
                others.append("GHOST")  # it has no card
            book[name] = get_random_card(rng, others)
        members = {key: get_random_card(rng) for key in ("m0", "m1")}
        for member in members.values():
            member.get("versions", {}).pop(STATE, None)  # The library never gives a character state to a book.
            for i, item in enumerate(member.get("candidates") or []):
                # Some saved voices of the cast are those of the book, and the app made some of the ids.
                same = [voice for card in book.values() for voice in card.get("candidates") or []]
                if same and rng.random() < .5:
                    member["candidates"][i] = {**rng.choice(same), "candidate_id": item["candidate_id"]}
                if rng.random() < .5:
                    member["candidates"][i]["candidate_id"] = f"design-{i}"
        mapping = {name: rng.choice(["m0", "m1"]) for name in names if rng.random() < .6}
        untouched = copy.deepcopy((book, members))
        after, notes = self.apply(members, mapping, book)
        self.assertEqual(untouched, (book, members))
        try:
            for char, line in itertools.product(mapping, range(-1, 8)):
                get_heard(after, char, line=line)
        except (KeyError, ValueError):
            return []  # The aliases of other cards form a loop, so this line cannot be rendered.
        oracles = [NoteOracle(char, book, after, members[mapping[char]]) for char in mapping]
        expected = [note for oracle in oracles for note in oracle.get_expected()]
        used = [(oracle, *oracle.get_used()) for oracle in oracles]
        changes = [f"{oracle.name} ({oracle.quoted(versions)})" for oracle, versions, _ in used if versions]
        if changes:
            expected.append(f"The voice changes of this book stay, with the saved versions that they use: {', '.join(changes)}.")
        states = [oracle.name for oracle, _, states in used if states and not oracle.told_states]
        if states:
            expected.append(f"The character states of {', '.join(states)} keep their own voices.")
        self.assertEqual(expected, notes)
        self.assertEqual(after, self.apply(members, dict(reversed(mapping.items())), book)[0])
        for char, member in mapping.items():
            self.check_card(char, book[char], after[char], members[member], notes)
        # The second time, the cast's voice is the voice in use. After that, nothing changes any more.
        second, _ = self.apply(members, mapping, after)
        self.assertEqual(second, self.apply(members, mapping, second)[0])
        # Two casts in turn do not fill the card either.
        turns, other = [second], {name: {"m0": "m1", "m1": "m0"}[key] for name, key in mapping.items()}
        for turn in (other, mapping) * 3:
            turns.append(self.apply(members, turn, turns[-1])[0])
        self.assertEqual(*({name: [len(cards[name].get(field) or []) for field in ("versions", "candidates")] for name in mapping}
                           for cards in (turns[-3], turns[-1])))
        return [re.sub(r'(: )?"[^"]*"((, | \(|\), )"[^"]*")*\)?', "", note) for note in notes]

    def check_card(self, char, old, card, member, notes):
        candidates = card.get("candidates") or []
        self.assertEqual(len(candidates), len({item["candidate_id"] for item in candidates}))
        # Without a voice change, narration uses what the cast alone gives it, on every kind of line. Only the
        # character states of the book can join in, as they did before #3673, and only beside versions of the cast.
        versions = member.get("versions") or {}
        if any(isinstance(version, dict) for version in versions.values()):
            versions = {**versions, **{key: version for key, version in get_own_versions(char, old, card).items()
                                       if isinstance(version, dict) and "persona_state" in version}}
        alone = {**member, "versions": versions, "seed": card.get("seed", -1)}
        for chunk in get_narration_chunks(old, card) if char in ("NARRATOR", "Narrator") else ({},):
            self.assertEqual(*(get_heard({char: without(voice, "alias_of", "version_timeline")}, char, chunk)[1]
                               for voice in (alone, card)), chunk)
        # Each saved voice comes back with the seed that "Use" gave it before the cast.
        for saved in old.get("candidates") or []:
            kept, = (item for item in candidates if item["candidate_id"] == saved["candidate_id"])
            self.assertEqual(without(saved, "seed"), without(kept, "seed"))
            self.assertEqual(get_seed(get_entry_using_candidate(old, saved)), get_seed(get_entry_using_candidate(card, kept)))
        # The voice in use, and each version that left the card, come back as the book played them. One that nothing
        # used comes back as a voice change would play it. A version that stays on the card keeps its seed.
        plain = old["type"] == "custom" and not (old.get("description") or (old.get("character_style") or "").strip())
        own, versions, played = get_own_versions(char, old, card), card.get("versions") or {}, [] if plain else [old]
        for key, version in (old.get("versions") or {}).items():
            if not isinstance(version, dict) or own[key] not in versions.values() and is_copy(key, old, card, member):
                continue
            alone, changed = get_uses(char, old, key)
            if own[key] not in versions.values():
                played += [{**old, **version}] * (changed or not alone) + [version] * alone
            elif alone and is_choosing(char, card) and not (changed and old["narrator_strategy"] == "chapter"):
                self.assertEqual(get_seed(version), get_seed(own[key]))
            elif changed or not alone:
                self.assertEqual(get_seed({**old, **version}), get_seed({**card, **own[key]}))
        back = {item["candidate_id"]: get_render(get_entry_using_candidate(card, item)) for item in candidates
                if not get_refused_fields(item)}
        for voice in played:
            self.assertIn(get_render(voice), back.values())
        listed, brought = ({item["candidate_id"] for item in voices.get("candidates") or []} for voices in (old, member))
        for candidate_id in back.keys() - listed - brought:
            self.assertIn(back[candidate_id], [get_render(voice) for voice in (*played, card)])
        # A saved voice of the cast joins them, unless the book has it under an id that the app made for one of the two.
        seed, saved = {"seed": get_seed(card)}, listed | (back.keys() - brought)
        for item in member.get("candidates") or []:
            before = candidates[:candidates.index(item)] if item in candidates else candidates
            same = [voice for voice in before if voice["candidate_id"] in saved and is_same_voice({**seed, **voice}, {**seed, **item})
                    and "design-" in voice["candidate_id"] + item["candidate_id"]]
            if item["candidate_id"] not in listed:
                self.assertEqual(not same, item in candidates)
        damaged = [version for version in (old.get("versions") or {}).values() if not isinstance(version, dict)]
        for version in damaged:
            self.assertIn(version, card["versions"].values())
        self.assertEqual(old.get("age_group") or member.get("age_group"), card.get("age_group"))

    @patch.object(voice_candidates, "get_saved_at", lambda now=None: "2026-01-01T00:00:00Z")
    def test_each_note_appears_exactly_when_it_is_true(self):
        seen = set()
        for seed in range(400):
            with self.subTest(seed=seed):
                seen.update(self.check_book(seed))
        # Two of the nine kinds have a second sentence that is not always there, and one names the states or versions.
        self.assertEqual(12, len(seen), sorted(seen))
