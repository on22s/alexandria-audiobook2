"""What a cast says after it is applied, against random books (#3673, #3714).

`NoteOracle` knows the text of each note, and the condition that makes it true. It finds
the condition with the renderer, not with the functions that write the notes. A note must
appear exactly when its condition holds. The same books check that no voice, version or
seed is lost. All names and voices are synthetic.
"""
import copy
import itertools
import json
import random
import re
import unittest
from pathlib import Path

from routers import voice_library
from tests.test_voice_collisions import clone, custom, ensemble, lora
from tts import (get_chunk_render_voice_selection, get_voice_alias, get_voice_config_for_version,
                 get_voice_render_identity, resolve_narrator_voice_config)
from voice_candidates import get_entry_using_candidate, get_refused_fields

STATE = "state_" + "c" * 24
PEOPLE = ["ANNA", "BEN", "EVE", "NARRATOR", "Narrator", "Jose", "JOSE", "José"]
SPELLINGS = [{"NARRATOR", "Narrator"}, {"Jose", "JOSE", "José"}]
VERSION_IDS = ["teen", "old", "ill", "teen (2)"]
PICKS = ["gender", "age", "gender_age", "chapter"]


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


def get_own_versions(char, old, card):
    """The versions of the old card. One without a seed takes the old card's, if the new card has another one.
    A version that the narrator selection chose never had the seed of the card."""
    seed = old["seed"] if "seed" in old and "seed" not in get_refused_fields(old) else get_seed(old)
    changed = get_seed(old) != get_seed(card) and not (
        char in ("NARRATOR", "Narrator") and old.get("narrator_strategy") in PICKS)
    return {key: {"seed": seed, **version} if changed and isinstance(version, dict) else version
            for key, version in (old.get("versions") or {}).items()}


def get_render(voice):
    """What the voice renders with. An empty text box and a missing one are the same."""
    return {**{key: value or None for key, value in get_voice_render_identity(voice).items()}, "seed": get_seed(voice)}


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
        return [*self.get_alias_notes(), *self.get_narrator_notes(), *self.get_change_notes()]

    def get_alias_notes(self):
        speaks_as = get_heard(self.after, self.char, line=-1)[0]
        if speaks_as == self.char:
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
            if key not in moved:
                place, = {next(name for name in versions if versions[name] == old_versions[key])}
                notes.append(f"The saved version {self.quoted([key])} of {self.name} now comes from the cast. "
                             f"This book's version stays as {self.quoted([place])}.")
        if moved:
            points = {point["version_id"] for point in self.old.get("version_timeline") or []}
            left = {point["version_id"] for point in self.card.get("version_timeline") or []}
            ended = " The voice changes that used them are removed." if points & set(moved) - left else ""
            notes.append(f'The narrator selection "{shown}" chooses among the saved versions of {self.name}. So that it chooses '
                         f"from the cast's, these versions of the book are now saved candidates: {self.quoted(moved)}.{ended}")
        if self.narrates and states and is_choosing(self.char, {**base, "versions": {key: versions[key] for key in states}}):
            notes.append(f'The character states of {self.name} stay in this book, and the narrator selection "{shown}" also '
                         "chooses among them.")
        return notes

    def get_change_notes(self):
        card = without(self.card, "narrator_strategy")
        used = set()
        for point in self.card.get("version_timeline") or []:
            version = (card.get("versions") or {}).get(point["version_id"])
            if isinstance(version, dict) and "persona_state" not in version:
                always = {**card, "version_timeline": [{"from_index": 0, "version_id": point["version_id"]}]}
                # The version decides when it has an alias of its own, or when it makes the character speak.
                if get_voice_alias(version) not in (None, get_voice_alias(card)) or get_heard(
                        {**self.after, self.char: always}, self.char)[0] == self.char:
                    used.add(point["version_id"])
        return [f"The voice changes of {self.name} stay in this book. They use these saved versions: "
                f"{self.quoted(sorted(used))}."] if used else []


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
        mapping = {name: rng.choice(["m0", "m1"]) for name in names if rng.random() < .6}
        untouched = copy.deepcopy((book, members))
        after, notes = self.apply(members, mapping, book)
        self.assertEqual(untouched, (book, members))
        try:
            for char, line in itertools.product(mapping, range(-1, 8)):
                get_heard(after, char, line=line)
        except (KeyError, ValueError):
            return []  # The aliases of other cards form a loop, so this line cannot be rendered.
        self.assertEqual([note for char in mapping for note in
                          NoteOracle(char, book, after, members[mapping[char]]).get_expected()], notes)
        for char, member in mapping.items():
            self.check_card(char, book[char], after[char], members[member], notes)
        # The second time, the cast's voice is the voice in use. After that, nothing changes any more.
        second, _ = self.apply(members, mapping, after)
        self.assertEqual(second, self.apply(members, mapping, second)[0])
        return [re.sub(r'(: )?"[^"]*"(, "[^"]*")*', "", note) for note in notes]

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
        # The voice in use, and each version that left the card, come back whole. A version that stays keeps its seed.
        own, versions = get_own_versions(char, old, card), card.get("versions") or {}
        left = [version for version in own.values() if isinstance(version, dict) and version not in versions.values()]
        chosen = char in ("NARRATOR", "Narrator") and old.get("narrator_strategy") in PICKS
        for key, version in own.items():
            if isinstance(version, dict) and version not in left:
                before, after = ({}, {}) if chosen else (old, card)
                self.assertEqual(get_seed({**before, **old["versions"][key]}), get_seed({**after, **version}))
        plain = old["type"] == "custom" and not (old.get("description") or (old.get("character_style") or "").strip())
        for voice in [*([] if plain else [old]), *({**old, **version} for version in left)]:
            self.assertIn(get_render(voice), [get_render(get_entry_using_candidate(card, item)) for item in candidates
                                              if not get_refused_fields(item)])
        damaged = [version for version in (old.get("versions") or {}).values() if not isinstance(version, dict)]
        for version in damaged:
            self.assertIn(version, card["versions"].values())
        self.assertEqual(old.get("age_group") or member.get("age_group"), card.get("age_group"))

    def test_each_note_appears_exactly_when_it_is_true(self):
        seen = set()
        for seed in range(400):
            with self.subTest(seed=seed):
                seen.update(self.check_book(seed))
        # Two of the eight kinds have a second sentence that is not always there, and one names the states or versions.
        self.assertEqual(11, len(seen), sorted(seen))
