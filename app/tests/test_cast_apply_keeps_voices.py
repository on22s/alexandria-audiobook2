"""Applying a cast loses nothing silently (#3673, #3697, #3714, #3719).

Every test sends the real request, to the open book and to saved books. All names
and voices are synthetic.
"""
import errno
import itertools
import json
import os
from pathlib import Path
import re
from unittest.mock import patch
from urllib.parse import quote

from book_state_transaction import get_book_snapshot, get_book_snapshot_token
from core import get_cast_member_key
from json_depth import load_bounded
import json_metadata
from routers import voice_library, voices as voice_routes
from tests import test_voice_collisions as collisions
from tests.test_voice_collisions import clone, custom, english, ensemble, lora
from tts import get_chunk_render_voice_selection, get_resolved_speaker
import utils
from voice_candidates import get_voice_candidate

ERIC, RYAN, TENOR, BASS = custom("Eric"), custom("Ryan"), lora("tenor"), lora("bass")
STATE = "state_" + "a" * 24
FILE_DAMAGED = "error.voice.cast_file_damaged"
ENTRY_DAMAGED = "error.voice.cast_entry_damaged"
MEMBER_DAMAGED = "error.voice.cast_member_damaged"
BOOK_FAILED = "error.voice.cast_book_failed"


def saved(candidate_id, voice):
    return {**voice, "candidate_id": candidate_id}


def two_saved():
    return clone("b.wav", active_candidate="design-b",
                 candidates=[saved("design-a", clone("a.wav")), saved("design-b", clone("b.wav"))])


def ids(card):
    return [item["candidate_id"] for item in card.get("candidates", [])]


def without_date(voices):
    return [{key: value for key, value in item.items() if key not in ("saved_at", "candidate_id")} for item in voices]


class ApplyCase(collisions.CastCase):
    def apply(self, mapping, books=None):
        if books is not None:
            return super().apply(mapping, books)
        # Not from the match route, which cannot read every library that these tests damage.
        token = get_book_snapshot_token(get_book_snapshot(str(self.root), include_voices=False))
        with collisions.api_client(voice_library.router) as client:
            return client.post("/api/voice_library/apply", json={
                "cast": "series", "mapping": mapping, "book_token": token})

    def saved_file(self, name="one"):
        return self.books / f"{name}.voice_config.json"

    def read_voices(self):
        return json.loads(self.config.read_text(encoding="utf-8"))

    def apply_everywhere(self, voices, speakers, mapping):
        """Apply to the open book and to a saved book with the same content -> [(label, warnings, voices)]."""
        self.write_book(voices, speakers)
        self.save_book("one", voices, speakers)
        opened, many = self.apply(mapping), self.apply(mapping, ["one"])
        self.assertEqual((200, 200), (opened.status_code, many.status_code), opened.text + many.text)
        row, = many.json()["results"]
        self.assertEqual((list(mapping), list(mapping)), (opened.json()["applied"], row["applied"]), many.text)
        return [("open", opened.json()["warnings"], json.loads(self.config.read_text(encoding="utf-8"))),
                ("saved", row.get("warnings", []), json.loads(self.saved_file().read_text(encoding="utf-8")))]

    def assert_cards(self, before, member, check, speakers=("ANNA",)):
        """Give ANNA, whose card is `before`, the cast voice `member`, and check the new card."""
        self.write_library(anna=member)
        for label, _, voices in self.apply_everywhere({"ANNA": before}, list(speakers), {"ANNA": "anna"}):
            with self.subTest(label):
                check(voices["ANNA"])

    def assert_row_refused(self, row, name, key, **values):
        self.assertEqual({"name": name, "applied": [], "count": 0, "error": english(key, **values),
                          "status_code": 409, "message_key": key, "message_values": values}, row)

    def assert_open_book_refused(self, voices, speakers, mapping, key, **values):
        """The open book has audio lines. The refusal changes neither them nor the voices."""
        self.open_book({}, speakers)
        before = self.write_book(voices, speakers)
        lines = (self.root / "chunks.json").read_bytes()
        self.assert_refused(self.apply(mapping), key, **values)
        self.assertEqual((before, lines), (self.config.read_bytes(), (self.root / "chunks.json").read_bytes()))


class CastDepthTests(ApplyCase):
    def test_save_checks_the_final_library_before_publishing_any_member(self):
        # A cast member has two more parents than a shared voice. The book
        # assignment repeats character_style one level deeper than config.
        for name, field, parents in (("ANNA", "extra", 6), ("NARRATOR", "extra", 4),
                                     ("ANNA", "character_style", 7)):
            for depth in (100, 101, 102):
                with self.subTest(name=name, field=field, depth=depth):
                    nested = json.loads("[" * (depth - parents) + "1" + "]" * (depth - parents))
                    self.write_library(ben=TENOR, anna=ERIC)
                    before = self.library.read_bytes()
                    self.write_book({"BEN": BASS, name: {**RYAN, field: nested}}, ["BEN", name])
                    with collisions.api_client(voice_library.router) as client:
                        response = client.post("/api/voice_library/save",
                                               json={"cast": "series", "characters": ["BEN", name]})
                    if depth > 100:
                        self.assert_refused(response, "error.voice.library_depth", limit=100)
                        self.assertEqual(before, self.library.read_bytes())
                        self.assertEqual(json.loads(before), load_bounded(self.library))
                    else:
                        self.assertEqual(200, response.status_code, response.text)
                        library = load_bounded(self.library)
                        members = library["casts"]["series"]["members"]
                        self.assertEqual(BASS, members["ben"]["config"])
                        pool = library["shared"] if name == "NARRATOR" else members
                        self.assertEqual(nested, pool[name.lower()]["config"][field])

    def test_cast_archive_must_fit_in_both_open_and_saved_books(self):
        mapping = {"ANNA": "anna"}
        for depth in (100, 101, 102):
            with self.subTest(depth=depth):
                self.write_library(anna=TENOR)
                extra = json.loads("[" * (depth - 4) + "1" + "]" * (depth - 4))
                old = {"ANNA": custom("Ryan", description="Warm", extra=extra)}
                if depth == 100:
                    for _, _, saved in self.apply_everywhere(old, ["ANNA"], mapping):
                        self.assertEqual(extra, saved["ANNA"]["candidates"][0]["extra"])
                    continue
                key = "error.voice.nesting_limit"
                before = self.library.read_bytes()
                self.assert_open_book_refused(old, ["ANNA"], mapping, key, character="ANNA", limit=100)
                self.assertEqual(before, self.library.read_bytes())
                original = self.save_book("one", old, ["ANNA"])
                self.save_book("two", {"ANNA": ERIC}, ["ANNA"])
                response = self.apply(mapping, ["one", "two"])
                self.assertEqual(200, response.status_code, response.text)
                refused, applied = response.json()["results"]
                self.assert_row_refused(refused, "one", key, character="ANNA", limit=100)
                self.assertEqual(original, self.saved_file().read_bytes())
                self.assertEqual(["ANNA"], applied["applied"])
                self.assertEqual("tenor", load_bounded(self.saved_file("two"))["ANNA"]["adapter_id"])


class SavedVoiceTests(ApplyCase):
    def test_saved_voices_stay_and_the_cast_voice_joins_them(self):
        def check(card):
            self.assertEqual(("lora", "tenor"), (card["type"], card["adapter_id"]))
            self.assertEqual(["design-a", "design-b"], ids(card)[:2])
            self.assertEqual([TENOR], without_date(card["candidates"][2:]))
            self.assertEqual(ids(card)[2], card["active_candidate"])
        self.assert_cards(two_saved(), TENOR, check)

    def test_a_voice_in_use_that_is_not_in_the_list_joins_it(self):
        def check(card):
            # Without a seed a voice renders with a random one, so the saved copy says so.
            self.assertEqual([clone("used.wav", seed=-1), TENOR], without_date(card["candidates"]))
            self.assertEqual(ids(card)[1], card["active_candidate"])
        self.assert_cards(clone("used.wav"), TENOR, check)

    def test_use_goes_back_to_the_old_voice_and_forth_to_the_cast_voice(self):
        self.write_library(anna=TENOR)
        self.write_book({"ANNA": clone("used.wav")}, ["ANNA"])
        self.assertEqual(200, self.apply({"ANNA": "anna"}).status_code)
        old, new = ids(json.loads(self.config.read_text(encoding="utf-8"))["ANNA"])
        with collisions.api_client(voice_routes.router) as client:
            for candidate, voice in ((old, clone("used.wav")), (new, TENOR)):
                response = client.post(f"/api/voices/ANNA/candidates/{candidate}/select", json={})
                self.assertEqual(200, response.status_code, response.text)
                card = json.loads(self.config.read_text(encoding="utf-8"))["ANNA"]
                self.assertEqual(voice, {key: card.get(key) for key in voice})
                self.assertEqual([old, new], ids(card))

    def test_the_cast_voice_that_is_already_saved_is_only_marked(self):
        def check(card):
            self.assertEqual(["design-a", "design-b"], ids(card))
            self.assertEqual("design-a", card["active_candidate"])
        self.assert_cards(two_saved(), clone("a.wav"), check)

    def test_a_preset_takes_the_marker_away(self):
        def check(card):
            self.assertEqual(["design-a", "design-b"], ids(card))
            self.assertNotIn("active_candidate", card)
        self.assert_cards(two_saved(), RYAN, check)

    def test_a_preset_that_the_cast_has_in_its_list_keeps_the_cast_marker(self):
        member = {**RYAN, "active_candidate": "preset", "candidates": [saved("preset", RYAN)]}

        def check(card):
            self.assertEqual(["design-a", "design-b", "preset"], ids(card))
            self.assertEqual("preset", card["active_candidate"])
        self.assert_cards(two_saved(), member, check)

    def test_the_lists_of_the_book_and_the_cast_become_one(self):
        # Both know "tenor". The book's copy stays, and the cast's own voice is in the list all the same.
        member = {**TENOR, "active_candidate": "tenor",
                  "candidates": [saved("tenor", TENOR), saved("design-c", clone("c.wav"))]}
        own = clone("b.wav", candidates=[saved("tenor", BASS), saved("design-b", clone("b.wav"))])

        def check(card):
            self.assertEqual(["tenor", "design-b", "design-c"], ids(card)[:3])
            self.assertEqual([BASS, clone("b.wav"), clone("c.wav"), TENOR], without_date(card["candidates"]))
            self.assertEqual(ids(card)[3], card["active_candidate"])
        self.assert_cards(own, member, check)

    def test_a_voice_that_the_book_has_is_not_listed_twice(self):
        """The app makes the ids "design-..." and "casting-...", and uses the id of an adapter. Any other id is a name."""
        alto = lora("alto")
        for own, cast, expected in (
                (saved("design-1", alto), saved("alto", alto), ["design-1"]),
                (saved("mine", alto), saved("casting-1", {**alto, "seed": 7}), ["mine"]),
                (saved("mine", alto), saved("design-1", alto), ["mine"]), (saved("alto", alto), saved("calm", alto), ["alto"]),
                (saved("mine", alto), saved("calm", alto), ["mine", "calm"]),
                (saved("mine", alto), saved("mine", alto), ["mine"]),
                (saved("design-1", alto), saved("design-2", {**alto, "seed": 8}), ["design-1", "design-2"]),
                (saved("design-1", alto), saved("design-2", BASS), ["design-1", "design-2"])):
            member = {**TENOR, "active_candidate": "tenor", "candidates": [cast, saved("tenor", TENOR)]}
            with self.subTest(own=own, cast=cast):
                self.assert_cards({**ERIC, "seed": 7, "candidates": [own]}, member, lambda card, expected=expected: self.assertEqual(
                    ([*expected, "tenor"], "tenor"), (ids(card), card["active_candidate"])))

    def test_the_marker_follows_a_voice_that_the_book_has(self):
        for voice in (RYAN, TENOR):
            member = {**voice, "active_candidate": "design-c", "candidates": [saved("design-c", voice)]}
            with self.subTest(voice=voice):
                self.assert_cards({**ERIC, "candidates": [saved("mine", voice)]}, member, lambda card: self.assertEqual(
                    (["mine"], "mine"), (ids(card), card["active_candidate"])))
        member = {**RYAN, "active_candidate": "design-c", "candidates": [saved("design-c", RYAN), saved("design-d", BASS)]}
        self.assert_cards({**ERIC, "candidates": [saved("mine", BASS)]}, member, lambda card: self.assertEqual(
            (["mine", "design-c"], "design-c"), (ids(card), card["active_candidate"])))

    def test_a_second_apply_changes_nothing(self):
        self.write_library(anna={**TENOR, "versions": {"old": BASS}})
        own = {**two_saved(), "seed": 5, "versions": {"old": clone("old.wav"), "mine": RYAN}}
        self.apply_everywhere({"ANNA": own}, ["ANNA"], {"ANNA": "anna"})
        files = self.config, self.saved_file()
        first = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        self.apply({"ANNA": "anna"})
        self.apply({"ANNA": "anna"}, ["one"])
        self.assertEqual(first, [json.loads(path.read_text(encoding="utf-8")) for path in files])

    def test_a_card_without_a_voice_to_save_gets_the_cast_voice_alone(self):
        for before in (None, {}, ERIC, custom("Eric", candidates=[])):
            with self.subTest(before=before):
                self.assert_cards(before, TENOR, lambda card: self.assertEqual(TENOR, card))

    def test_the_book_keeps_a_seed_that_the_cast_does_not_have(self):
        for own, member, expected in (("77", TENOR, "77"), (0, TENOR, 0), (77, {**TENOR, "seed": 5}, 5),
                                      (-1, TENOR, None), ("-1", TENOR, None)):
            with self.subTest(own=own, member=member.get("seed")):
                self.assert_cards({**BASS, "seed": own}, member,
                                  lambda card, expected=expected: self.assertEqual(expected, card.get("seed")))

    def test_use_brings_every_kind_of_voice_back_with_its_seed(self):
        """A voice from the suggestions is stored without a seed. "Use" gives it the one on the card."""
        kinds = (clone("own.wav"), {"type": "design", "description": "low", "ref_text": "Hi."}, BASS,
                 {**BASS, "type": "builtin_lora"}, ensemble("BEN", "EVE"), custom("Eric", description="warm"),
                 custom("Eric", character_style="soft"))
        seeds = (({"seed": "41"}, 41), ({"seed": 0}, 0), ({}, -1), ({"seed": None}, -1), ({"seed": "x"}, -1), ({"seed": 5.5}, 5))
        cards, expected = {"BEN": ERIC, "EVE": RYAN}, {}
        for kind in kinds:
            kind = {key: value for key, value in kind.items() if key != "seed"}
            for own, seed in seeds:
                for candidates in ([], [saved("mine", kind)]):
                    name = f"{len(cards)} {kind['type']} {own} {bool(candidates)}"
                    cards[name], expected[name] = {**kind, **own, "candidates": candidates}, {**kind, "seed": seed}
        self.write_library(anna={**TENOR, "seed": 7})
        self.write_book(cards, list(cards))
        self.assertEqual(200, self.apply(dict.fromkeys(expected, "anna")).status_code)
        voices = self.read_voices()
        with collisions.api_client(voice_routes.router) as client:
            for name in expected:
                self.assertEqual(("tenor", 7), (voices[name]["adapter_id"], voices[name]["seed"]))
                mine = voices[name]["candidates"][0]["candidate_id"]
                response = client.post(f"/api/voices/{quote(name)}/candidates/{mine}/select", json={})
                self.assertEqual(200, response.status_code, response.text)
        voices = self.read_voices()
        for name, voice in expected.items():
            with self.subTest(name):
                self.assertEqual(voice, {**{key: voices[name].get(key) for key in voice}, "seed": int(voices[name]["seed"])})

    def test_a_voice_that_is_not_in_use_keeps_the_seed_that_use_gives_it(self):
        self.write_library(anna={**TENOR, "seed": 7})
        pool = [saved("bass", BASS), saved("own", {**clone("a.wav"), "seed": 5}), saved("alto", lora("alto"))]
        self.assert_cards({**BASS, "seed": "41", "active_candidate": "bass", "candidates": pool}, {**TENOR, "seed": 7},
                          lambda card: self.assertEqual(["41", 5, "41", 7], [item["seed"] for item in card["candidates"]]))

    def test_a_version_keeps_the_seed_that_it_plays_with(self):
        """A version without a seed plays with the one on the card. The cast changes that one."""
        old, state = lora("alto"), {**BASS, "persona_state": {"id": 1}}
        versions = {"old": old, "own": {**old, "seed": 5}, STATE: state, "bad": "text"}
        for own, member, expected in (("41", 7, "41"), (None, 7, -1), (7, "7", None), ("41", None, None)):
            card = {**BASS, "versions": versions, **({} if own is None else {"seed": own})}
            seed = {} if expected is None else {"seed": expected}
            with self.subTest(own=own, member=member):
                self.assert_cards(card, TENOR if member is None else {**TENOR, "seed": member}, lambda new, seed=seed: self.assertEqual(
                    {**versions, "old": {**old, **seed}, STATE: {**state, **seed}}, new["versions"]))

    def test_a_version_that_narration_chooses_stays_as_it_is(self):
        """It plays without the seed of the card, so the old audio of these lines stays right."""
        self.write_library(anna={**TENOR, "seed": 7, "narrator_strategy": "gender", "versions": {"f": {**BASS, "gender": "female"}}})
        state = {**lora("alto"), "gender": "male", "persona_state": {"id": 1}}
        own = {**BASS, "seed": 41, "narrator_strategy": "gender", "versions": {STATE: state}}
        for label, _, voices in self.apply_everywhere({"NARRATOR": own}, ["NARRATOR"], {"NARRATOR": "anna"}):
            with self.subTest(label):
                self.assertEqual(state, voices["NARRATOR"]["versions"][STATE])

    def get_statuses_after(self, mapping):
        """Every line of the open book has audio -> the status of each one after the cast."""
        path = self.root / "chunks.json"
        path.write_text(json.dumps([{**chunk, "status": "done", "audio_path": f"voicelines/{chunk['id']}.wav"}
                                    for chunk in json.loads(path.read_text(encoding="utf-8"))]), encoding="utf-8")
        self.assertEqual(list(mapping), self.apply(mapping).json()["applied"])
        return [chunk["status"] for chunk in json.loads(path.read_text(encoding="utf-8"))]

    def test_the_audio_of_a_voice_change_stays_when_the_card_gets_another_seed(self):
        self.write_library(anna={**TENOR, "seed": 7})
        self.open_book({"ANNA": {**BASS, "seed": 41, "versions": {"old": lora("alto")},
                                 "version_timeline": [{"from_index": 1, "version_id": "old"}]}}, ["ANNA", "ANNA"])
        self.assertEqual(["pending", "done"], self.get_statuses_after({"ANNA": "anna"}))

    def test_a_voice_change_keeps_its_seed_after_every_narrator_selection(self):
        # Each selection can choose every one of them.
        alto, state = {**lora("alto"), "gender": "female", "age_group": "child"}, {
            **lora("alto"), "gender": "male", "age_group": "adult", "persona_state": {"id": 1}}
        free = {**lora("alto"), "gender": "other", "age_group": "elderly"}
        cast = {"f": {**BASS, "gender": "female", "seed": 3}}
        points = [{"from_index": 0, "version_id": "old"}, {"from_index": 1, "version_id": STATE}]
        for selection in voice_library.NARRATOR_SELECTIONS:
            own = {**BASS, "seed": 41, "narrator_strategy": selection, "versions": {"old": alto, STATE: state, "free": free},
                   "version_timeline": points}
            picks = selection in voice_library.VERSION_SELECTIONS
            for new, versions, kept in (("global", {}, {"old", STATE}), ("gender", {}, {"old", STATE}), ("focus", cast, {"old", STATE}),
                                        ("gender", cast, set() if picks and selection != "chapter" else {STATE})):
                self.write_library(narrator={**TENOR, "seed": 7, "narrator_strategy": new, "versions": versions})
                for label, _, voices in self.apply_everywhere({"NARRATOR": own}, ["NARRATOR"] * 2, {"NARRATOR": "narrator"}):
                    with self.subTest(label, old=selection, new=new, versions=list(versions)):
                        card = voices["NARRATOR"]
                        self.assertEqual(kept | (set() if picks or "old" not in card["versions"] else {"free"}), {
                            key for key, version in card["versions"].items() if version.get("seed") == 41})

    def test_the_audio_of_a_voice_change_stays_after_the_selection_chapter(self):
        self.write_library(narrator={**TENOR, "seed": 9})
        self.open_book({"NARRATOR": {**BASS, "seed": 5, "narrator_strategy": "chapter", "versions": {"old": lora("alto")},
                                     "version_timeline": [{"from_index": 1, "version_id": "old"}]}}, ["NARRATOR", "NARRATOR"])
        self.assertEqual(["pending", "done"], self.get_statuses_after({"NARRATOR": "narrator"}))

    def test_the_seed_of_the_cast_replaces_the_one_of_the_book_also_when_it_is_random(self):
        for seed in (-1, "-1", 5):
            with self.subTest(seed=seed):
                self.assert_cards({**BASS, "seed": "77"}, {**TENOR, "seed": seed},
                                  lambda card, seed=seed: self.assertEqual(seed, card["seed"]))

    def test_a_preset_with_typed_text_joins_the_saved_voices(self):
        for field in ("character_style", "default_style", "voice_presentation"):
            for text in ("soft", " ", ""):
                own = custom("Eric", **{field: text, "seed": 41})
                with self.subTest(field, text=text):
                    self.assert_cards(own, TENOR, lambda card, own=own, text=text: self.assertEqual(
                        [own, {**TENOR, "seed": 41}] if text.strip() else [], without_date(card.get("candidates", []))))
        # The cast voice is one of the saved voices too, so its marker is on the card.
        styled = custom("Ryan", character_style="calm")
        self.assert_cards(two_saved(), styled, lambda card: self.assertEqual(
            ([styled], ids(card)[-1]), (without_date(card["candidates"][2:]), card.get("active_candidate"))))

    def test_the_age_of_the_character_stays(self):
        for own, member, expected in (({"age_group": "child"}, {}, "child"), ({"age_group": "child"}, {"age_group": "adult"}, "child"),
                                      ({"age_group": ""}, {"age_group": "adult"}, "adult"), ({}, {"age_group": "adult"}, "adult"),
                                      ({}, {}, None)):
            with self.subTest(own=own, member=member):
                self.assert_cards({**ERIC, **own}, {**TENOR, **member},
                                  lambda card, expected=expected: self.assertEqual(expected, card.get("age_group")))

    def test_a_version_of_the_book_gets_a_free_name_when_the_cast_uses_its_name(self):
        state = {**clone("aged.wav"), "persona_state": {"n": 2}}
        own = {**clone("b.wav"), "versions": {"mine": clone("mine.wav"), "old": clone("old.wav"), STATE: state}}
        self.write_library(anna={**TENOR, "versions": {"old": BASS, "calm": RYAN}})
        for label, warnings, voices in self.apply_everywhere({"ANNA": own}, ["ANNA"], {"ANNA": "anna"}):
            with self.subTest(label):
                self.assertEqual({"old": BASS, "calm": RYAN, "mine": clone("mine.wav"), STATE: state,
                                  "old (2)": clone("old.wav")}, voices["ANNA"]["versions"])
                self.assertEqual(['The saved version "old" of "ANNA" now comes from the cast. The one that had this name stays '
                                  'as "old (2)".'], warnings)

    def test_no_version_is_lost_to_a_name(self):
        long = "x" * 80
        for label, own, cast, expected in (
                ("a preset", {"old": RYAN}, {"old": BASS}, {"old": BASS, "old (2)": RYAN}),
                ("a damaged version", {"old": 5}, {"old": BASS}, {"old": BASS, "old (2)": 5}),
                ("a damaged version of the cast", {"old": RYAN}, {"old": 5}, {"old": RYAN}),
                ("the free name is in use", {"old": RYAN, "old (2)": ERIC}, {"old": BASS},
                 {"old": BASS, "old (2)": ERIC, "old (3)": RYAN}),
                ("the cast has the free name", {"old": RYAN}, {"old": BASS, "old (2)": TENOR},
                 {"old": BASS, "old (2)": TENOR, "old (3)": RYAN}),
                ("the book has the version twice", {"old": RYAN, "copy": RYAN}, {"old": BASS}, {"old": BASS, "copy": RYAN}),
                ("two names", {"old": RYAN, "ill": ERIC}, {"old": BASS, "ill": TENOR},
                 {"old": BASS, "ill": TENOR, "old (2)": RYAN, "ill (2)": ERIC}),
                ("the longest name", {long: RYAN}, {long: BASS}, {long: BASS, "x" * 70 + " (2)": RYAN})):
            with self.subTest(label):
                self.assert_cards({**ERIC, "versions": own}, {**TENOR, "versions": cast},
                                  lambda card, expected=expected: self.assertEqual(expected, card["versions"]))

    def test_two_casts_in_turn_do_not_fill_the_card(self):
        self.write_library(a={**TENOR, "versions": {"old": BASS}}, b={**TENOR, "versions": {"old": RYAN}})
        self.write_book({"ANNA": {**ERIC, "versions": {"old": clone("old.wav")}}}, ["ANNA"])
        for member, new in zip("ababab", (BASS, RYAN) * 3, strict=True):
            warnings = self.apply({"ANNA": member}).json()["warnings"]
            self.assertEqual(new, self.read_voices()["ANNA"]["versions"]["old"])
        versions = self.read_voices()["ANNA"]["versions"]
        self.assertEqual({"old": RYAN, "old (2)": clone("old.wav"), "old (3)": BASS, "old (4)": RYAN}, versions)
        self.assertEqual(['The saved version "old" of "ANNA" now comes from the cast. The one that had this name stays as "old (3)".'],
                         warnings)

    def test_a_version_that_equals_one_of_the_cast_keeps_its_name(self):
        """The app cannot tell a name that it made from one that the user typed as the version ID."""
        for name in ("old (2)", "old (1)", "calm"):
            with self.subTest(name):
                self.assert_cards({**ERIC, "versions": {name: BASS}}, {**TENOR, "versions": {"old": BASS}},
                                  lambda card, name=name: self.assertEqual({"old": BASS, name: BASS}, card["versions"]))

    def test_a_state_of_the_book_wins_over_a_cast_version_with_its_id(self):
        state = {**clone("aged.wav"), "persona_state": {"n": 2}}
        self.assert_cards({**ERIC, "versions": {STATE: state}}, {**TENOR, "versions": {STATE: BASS}},
                          lambda card: self.assertEqual({**TENOR, "versions": {STATE: state}}, card))

    def test_changes_stay_when_their_version_does(self):
        points = [None, {"from_index": 1, "version_id": "mine"}, {"from_index": 2, "version_id": "gone"},
                  {"from_index": 3, "version_id": None}]
        self.write_library(anna=TENOR)
        own = {**ERIC, "versions": {"mine": RYAN}, "version_timeline": points}
        for label, warnings, voices in self.apply_everywhere({"ANNA": own}, ["ANNA"] * 4, {"ANNA": "anna"}):
            with self.subTest(label):
                self.assertEqual([points[0], points[1], points[3]], voices["ANNA"]["version_timeline"])
                self.assertEqual(['The voice changes of this book stay. They use these saved versions: "ANNA" ("mine").'],
                                 warnings)

    def test_changes_to_an_age_voice_are_told(self):
        own = {**ERIC, "versions": {STATE: {**RYAN, "persona_state": {"n": 2}}, "broken": 5},
               "version_timeline": [{"from_index": 1, "version_id": STATE}, {"from_index": 2, "version_id": None}]}
        self.write_library(anna={**TENOR, "versions": {"odd": 5}})
        for label, warnings, voices in self.apply_everywhere({"ANNA": own}, ["ANNA"] * 3, {"ANNA": "anna"}):
            with self.subTest(label):
                self.assertEqual((own["version_timeline"], ['The character states of "ANNA" keep their own voices.']),
                                 (voices["ANNA"]["version_timeline"], warnings))
                # A damaged version stays, so that the user can repair the file.
                self.assertEqual({**own["versions"], "odd": 5}, voices["ANNA"]["versions"])

    def test_one_note_names_every_character_with_an_age_voice_that_is_heard(self):
        aged, point = {STATE: {**RYAN, "persona_state": {"n": 2}}, "mine": BASS}, {"from_index": 1, "version_id": STATE}
        names = ["ANNA", "BEN", "EVE", "GUS", "IDA", "Jose", "JOSE"]
        book = {name: {**ERIC, "versions": aged, "version_timeline": [point]} for name in names}
        book["BEN"]["version_timeline"] = []
        book["EVE"]["version_timeline"] = [point, {**point, "version_id": "mine"}]  # the later one counts
        book["GUS"]["version_timeline"] = [{**point, "from_uid": "a"}, {**point, "version_id": "mine", "from_uid": "b"}]
        book["IDA"]["version_timeline"] = [{"from_index": 0, "version_id": "mine"}, point]
        book["Jose"]["alias_of"] = "JOSE"  # it speaks as JOSE, whose states are heard
        self.write_library(hero=TENOR)
        for label, warnings, _ in self.apply_everywhere(book, names, dict.fromkeys(names, "hero")):
            with self.subTest(label):
                self.assertEqual([
                    '"Jose" still speaks with the voice of "JOSE", because both names are one person.',
                    'The voice changes of this book stay. They use these saved versions: "EVE" ("mine"), "GUS" ("mine"), '
                    '"IDA" ("mine").', 'The character states of "ANNA", "GUS", "IDA", "JOSE" keep their own voices.'], warnings)

    def test_a_large_cast_gets_one_note_that_names_everybody(self):
        names = [f"P{n}" for n in range(25)]
        versions = {STATE: {**RYAN, "persona_state": {"n": 2}}, "mine": BASS}
        points = [{"from_index": 0, "version_id": STATE}, {"from_index": 1, "version_id": "mine"}]
        self.write_library(hero=TENOR)
        for label, warnings, _ in self.apply_everywhere({name: {**ERIC, "versions": versions, "version_timeline": points}
                                                         for name in names}, names, dict.fromkeys(names, "hero")):
            with self.subTest(label):
                self.assertEqual([
                    "The voice changes of this book stay. They use these saved versions: "
                    + ", ".join(f'"{name}" ("mine")' for name in names) + ".",
                    "The character states of " + ", ".join(f'"{name}"' for name in names) + " keep their own voices."], warnings)


class DamagedFileTests(ApplyCase):
    def test_a_damaged_voice_file_is_left_alone_and_named(self):
        self.write_library(anna=TENOR)
        for label, raw in (("cut", b'{"ANNA": {"type": "custom"}, "BEN": {"ty'), ("empty", b""), ("a list", b"[]"),
                           ("null", b"null"), ("text", b'"x"'), ("not UTF-8", b"\xff\xfe{}"),
                           ("too deep", b'{"BEN": ' + b"[" * 1000000 + b"]" * 1000000 + b"}")):
            with self.subTest(label):
                self.save_book("one", {"BEN": ERIC}, ["ANNA", "BEN"])
                self.save_book("two", {}, ["ANNA", "BEN"])
                self.save_book("three", {}, ["ANNA"])
                self.saved_file("two").write_bytes(raw)
                response = self.apply({"ANNA": "anna"}, ["one", "two", "three"])
                self.assertEqual(200, response.status_code, response.text)
                first, damaged, last = response.json()["results"]
                self.assertEqual([["ANNA"], ["ANNA"]], [first["applied"], last["applied"]])
                self.assert_row_refused(damaged, "two", FILE_DAMAGED, file="two.voice_config.json")
                self.assertEqual(raw, self.saved_file("two").read_bytes())
                self.assertEqual({"BEN": ERIC, "ANNA": TENOR},
                                 json.loads(self.saved_file("one").read_text(encoding="utf-8")))
                # One damaged book is no storage failure, so it never becomes the whole request's error.
                alone = self.apply({"ANNA": "anna"}, ["two"])
                self.assertEqual((200, [damaged]), (alone.status_code, alone.json()["results"]))
                self.write_book({}, ["ANNA"])
                self.config.write_bytes(raw)
                self.assert_refused(self.apply({"ANNA": "anna"}), FILE_DAMAGED, file="voice_config.json")
                self.assertEqual(raw, self.config.read_bytes())

    def test_a_voice_file_that_cannot_be_opened_is_left_alone(self):
        self.write_library(anna=TENOR)
        before = self.save_book("one", {"BEN": ERIC}, ["ANNA", "BEN"])

        def deny(path, *args, **kwargs):
            if os.fspath(path) == str(self.saved_file()):
                raise PermissionError("private")
            return open(path, *args, **kwargs)
        with patch.object(json_metadata, "open", deny, create=True):
            response = self.apply({"ANNA": "anna"}, ["one"])
        row, = response.json()["results"]
        self.assert_row_refused(row, "one", FILE_DAMAGED, file="one.voice_config.json")
        self.assertEqual(before, self.saved_file().read_bytes())

    def test_a_missing_or_linked_voice_file_is_no_damage(self):
        self.write_library(anna=TENOR)
        self.save_book("one", {}, ["ANNA"])
        self.saved_file().unlink()
        self.save_book("two", {"BEN": ERIC}, ["ANNA", "BEN"])
        os.link(self.saved_file("two"), self.root / "backup.json")
        response = self.apply({"ANNA": "anna"}, ["one", "two"])
        self.assertEqual([["ANNA"], ["ANNA"]], [row["applied"] for row in response.json()["results"]], response.text)
        self.assertEqual({"ANNA": TENOR}, json.loads(self.saved_file().read_text(encoding="utf-8")))
        self.assertEqual({"BEN": ERIC, "ANNA": TENOR}, json.loads(self.saved_file("two").read_text(encoding="utf-8")))

    def test_a_book_without_the_mapped_characters_is_not_read(self):
        self.write_library(anna=TENOR)
        self.save_book("one", {}, ["BEN"])
        self.saved_file().write_bytes(b"{")
        response = self.apply({"ANNA": "anna"}, ["one"])
        self.assertEqual([{"name": "one", "applied": [], "count": 0}], response.json()["results"])
        self.assertEqual(b"{", self.saved_file().read_bytes())


class DamagedEntryTests(ApplyCase):
    def test_a_damaged_character_is_named_and_only_its_book_is_refused(self):
        self.write_library(anna=TENOR)
        for label, entry in (
                ("changes that are no list", {**ERIC, "version_timeline": 5}),
                ("a change that is no object", {**ERIC, "version_timeline": ["x"]}),
                ("a change at no line", {**ERIC, "version_timeline": [{"from_index": "x", "version_id": None}]}),
                ("a style change at no line", {**ERIC, "style_timeline": [{"from_index": -1}]}),
                ("versions that are no object", {**ERIC, "versions": [1]}),
                ("saved voices that are no list", {**ERIC, "candidates": {"a": RYAN}}),
                ("a saved voice that is no object", {**ERIC, "candidates": [saved("a", RYAN), "x"]}),
                ("a saved voice without an id", {**ERIC, "candidates": [RYAN]}),
                ("a description that is no text", custom("Eric", description=5)),
                ("a number that JSON does not have", {**ERIC, "seed": float("nan")}),
                ("text", "x"), ("a list", [1])):
            with self.subTest(label):
                values = {"characters": '"ANNA"', "file": "two.voice_config.json"}
                self.save_book("one", {}, ["ANNA"])
                self.save_book("two", {}, ["ANNA", "BEN"])
                self.save_book("three", {}, ["ANNA"])
                before = json.dumps({"ANNA": entry, "BEN": ERIC}).encode()
                self.saved_file("two").write_bytes(before)
                response = self.apply({"ANNA": "anna"}, ["one", "two", "three"])
                self.assertEqual(200, response.status_code, response.text)
                first, damaged, last = response.json()["results"]
                self.assertEqual([["ANNA"], ["ANNA"]], [first["applied"], last["applied"]])
                self.assert_row_refused(damaged, "two", ENTRY_DAMAGED, **values)
                self.assertEqual(before, self.saved_file("two").read_bytes())
                self.assert_open_book_refused({"ANNA": entry, "BEN": ERIC}, ["ANNA", "BEN"], {"ANNA": "anna"},
                                              ENTRY_DAMAGED, **{**values, "file": "voice_config.json"})

    def test_every_damaged_character_is_named_at_once(self):
        self.write_library(anna=TENOR)
        broken = {**ERIC, "versions": 5}
        self.assert_open_book_refused(
            {"ANNA": broken, "BEN": ERIC, "EVE": broken, "GUS": broken}, ["ANNA", "BEN", "EVE", "GUS"],
            dict.fromkeys(["ANNA", "BEN", "EVE"], "anna"), ENTRY_DAMAGED, characters='"ANNA", "EVE"', file="voice_config.json")

    def test_damage_on_another_character_is_named_when_it_stops_the_save(self):
        self.write_library(anna=TENOR)
        for label, entry in (("a change at no line", {**ERIC, "version_timeline": [{"from_index": "x", "version_id": None}]}),
                             ("text that cannot be saved", {**ERIC, "character_style": "\ud800"})):
            with self.subTest(label):
                self.assert_open_book_refused({"ANNA": ERIC, "BEN": entry}, ["ANNA", "BEN"], {"ANNA": "anna"},
                                              ENTRY_DAMAGED, characters='"BEN"', file="voice_config.json")
        self.save_book("one", {}, ["ANNA", "BEN"])
        before = json.dumps({"BEN": entry}).encode()
        self.saved_file().write_bytes(before)
        row, = self.apply({"ANNA": "anna"}, ["one"]).json()["results"]
        self.assert_row_refused(row, "one", ENTRY_DAMAGED, characters='"BEN"', file="one.voice_config.json")
        self.assertEqual(before, self.saved_file().read_bytes())

    def test_a_change_with_no_readable_value_on_another_character_is_named(self):
        self.write_library(anna=TENOR)
        for damage in ({"version_timeline": [{"from_index": 0, "version_id": ["x"]}]},
                       {"version_timeline": [{"from_index": 0, "version_id": {"a": 1}}]},
                       {"style_timeline": [{"from_index": 0, "character_style": 7}]}):
            with self.subTest(damage):
                self.assert_open_book_refused({"ANNA": ERIC, "BEN": {**ERIC, "versions": {"x": ERIC}, **damage}}, ["ANNA", "BEN"],
                                              {"ANNA": "anna"}, ENTRY_DAMAGED, characters='"BEN"', file="voice_config.json")

    def test_other_damage_on_another_character_does_not_stop_the_cast(self):
        self.write_library(anna=TENOR)
        broken = {**ERIC, "version_timeline": 5, "candidates": 5}
        for label, warnings, voices in self.apply_everywhere({"ANNA": ERIC, "BEN": broken}, ["ANNA", "BEN"],
                                                             {"ANNA": "anna"}):
            with self.subTest(label):
                self.assertEqual(({"ANNA": TENOR, "BEN": broken}, []), (voices, warnings))

    def test_an_error_that_is_not_the_users_data_is_not_called_damage(self):
        self.write_library(anna=TENOR)
        self.write_book({"ANNA": ERIC}, ["ANNA"])
        with patch.object(voice_library, "_apply_book_voice_update", side_effect=ValueError("private")):
            self.assertEqual(500, self.apply({"ANNA": "anna"}).status_code)

    def test_a_damaged_cast_voice_is_named_and_nothing_is_changed(self):
        for label, member in (("versions that are no object", {**TENOR, "versions": 5}),
                              ("a version mark that is no text", {**TENOR, "active_version": [1]}),
                              ("saved voices that are no list", {**TENOR, "candidates": 5}),
                              ("a voice that is no object", "x")):
            with self.subTest(label):
                self.write_library(anna=member, ben=BASS)
                mapping, values = {"ANNA": "anna", "BEN": "ben"}, {"characters": '"ANNA"'}
                self.save_book("one", {}, ["BEN"])
                before = self.save_book("two", {"ANNA": ERIC}, ["ANNA", "BEN"])
                healthy, damaged = self.apply(mapping, ["one", "two"]).json()["results"]
                self.assertEqual(["BEN"], healthy["applied"])
                self.assert_row_refused(damaged, "two", MEMBER_DAMAGED, **values)
                self.assertEqual(before, self.saved_file("two").read_bytes())
                self.assert_open_book_refused({"ANNA": ERIC}, ["ANNA", "BEN"], mapping, MEMBER_DAMAGED, **values)

    def test_a_damaged_cast_member_is_named(self):
        for label, member in (("no object", "x"), ("traits that are no object", {"config": TENOR, "assignments": 5}),
                              ("the traits of the open book", {"config": TENOR, "assignments": {"book": 5}})):
            with self.subTest(label):
                self.write_library()
                library = json.loads(self.library.read_text(encoding="utf-8"))
                library["casts"]["series"]["members"]["anna"] = member
                self.library.write_text(json.dumps(library), encoding="utf-8")
                self.assert_open_book_refused({"ANNA": ERIC}, ["ANNA"], {"ANNA": "anna"}, MEMBER_DAMAGED,
                                              characters='"ANNA"')

    def test_damage_that_the_cast_does_not_give_to_the_book_does_not_stop_it(self):
        self.write_library(anna={**TENOR, "version_timeline": 5, "style_timeline": "x", "alias_of": 5})
        for label, warnings, voices in self.apply_everywhere({}, ["ANNA"], {"ANNA": "anna"}):
            with self.subTest(label):
                self.assertEqual(({"ANNA": TENOR}, []), (voices, warnings))


class EveryBookIsReportedTests(ApplyCase):
    def test_an_unexpected_error_stays_with_its_book(self):
        self.write_library(anna=TENOR)
        for name in ("one", "two", "three"):
            self.save_book(name, {}, ["ANNA"])
        apply = voice_library._apply_cast_to_saved_book

        def fail_two(name, *args):
            if name == "two":
                raise LookupError("private")
            return apply(name, *args)
        with patch.object(voice_library, "_apply_cast_to_saved_book", fail_two), \
                self.assertLogs(voice_library.logger, "ERROR") as logs:
            response = self.apply({"ANNA": "anna"}, ["one", "two", "three"])
            alone = self.apply({"ANNA": "anna"}, ["two"])
        self.assertEqual((200, 200), (response.status_code, alone.status_code), response.text)
        first, failed, last = response.json()["results"]
        self.assertEqual([["ANNA"], ["ANNA"]], [first["applied"], last["applied"]])
        self.assertEqual({"name": "two", "applied": [], "count": 0, "error": english(BOOK_FAILED), "status_code": 500,
                          "message_key": BOOK_FAILED}, failed)
        self.assertEqual([failed], alone.json()["results"])
        self.assertIn("LookupError: private", logs.output[0])
        self.assertNotIn("private", response.text)

    def test_a_label_that_cannot_be_saved_does_not_hide_the_result(self):
        for label, damage, reason in (
                ("the library", lambda library: library.update(favorites=5), "Voice library could not be read safely"),
                ("the member", lambda library: library["casts"]["series"]["members"]["anna"].update(known_as=5),
                 "Check the server log.")):
            self.write_library(anna=TENOR)
            library = json.loads(self.library.read_text(encoding="utf-8"))
            damage(library)
            self.library.write_text(json.dumps(library), encoding="utf-8")
            with self.assertLogs(voice_library.logger, "WARNING"):
                results = self.apply_everywhere({}, ["ANNA"], {"ANNA": "anna"})
            for where, warnings, voices in results:
                with self.subTest(label, where=where):
                    self.assertEqual({"ANNA": TENOR}, voices)
                    warning, = warnings
                    self.assertTrue(warning.startswith("Voices from cast 'series' were applied, but learned character "
                                                       f"labels could not be saved. {reason}"), warning)


def get_heard(speaker, voices):
    try:
        return get_resolved_speaker(speaker, voices)
    except ValueError:
        return None  # the aliases form a loop


class AliasTests(ApplyCase):
    def assert_told(self, voices, speakers, mapping, heard, *expected):
        """-> after the cast, the first mapped character speaks as `heard`, and the user reads `expected`."""
        for label, warnings, after in self.apply_everywhere(voices, speakers, mapping):
            with self.subTest(label):
                self.assertEqual(heard, get_heard(next(iter(mapping)), after))
                self.assertEqual(list(expected), warnings)
                self.assertNotIn("alias", after[next(iter(mapping))])

    def test_the_voice_that_the_user_picked_is_heard(self):
        self.write_library(ben=TENOR)
        ended = '"Alias of" is now None for "BEN" (it was "ANNA"), because this cast has a voice for "BEN".'
        for label, alias, expected in (("alias", {"alias_of": "ANNA"}, [ended]), ("old alias", {"alias": "ANNA"}, [ended]),
                                       ("blank alias", {"alias_of": " "}, [])):
            with self.subTest(label):
                self.assert_told({"ANNA": ERIC, "BEN": {**RYAN, **alias}}, ["ANNA", "BEN"], {"BEN": "ben"}, "BEN", *expected)

    def test_an_alias_of_the_cast_member_is_not_brought_along(self):
        self.write_library(ben={**TENOR, "alias": "ANNA", "alias_of": "ANNA"})
        self.assert_told({"ANNA": ERIC}, ["ANNA", "BEN"], {"BEN": "ben"}, "BEN")

    def test_another_spelling_keeps_the_voice_of_its_person(self):
        self.write_library(jose=TENOR)
        speakers, mapping = ["JOSE", "Jose"], {"Jose": "jose"}
        for label, alias in (("alias", {"alias_of": "JOSE"}), ("old alias", {"alias": "JOSE"})):
            with self.subTest(label):
                self.assert_told(
                    {"JOSE": ERIC, "Jose": {**RYAN, **alias}}, speakers, mapping, "JOSE",
                    '"Jose" still speaks with the voice of "JOSE", because both names are one person. '
                    'Choose the same cast voice for "JOSE" too.')
        with self.subTest("the voice is the same"):
            self.assert_told({"JOSE": TENOR, "Jose": {**RYAN, "alias_of": "JOSE"}}, speakers, mapping, "JOSE")
        with self.subTest("the cast has a voice for both"):
            self.assert_told({"JOSE": ERIC, "Jose": {**RYAN, "alias_of": "JOSE"}}, speakers,
                             {"Jose": "jose", "JOSE": "jose"}, "JOSE")

    def test_a_spelling_that_cannot_give_a_voice_loses_the_alias(self):
        self.write_library(jose=TENOR)
        ended = '"Alias of" is now None for "Jose" (it was "JOSE"), because this cast has a voice for "Jose".'
        aliased = {**RYAN, "alias_of": "JOSE"}
        for label, voices, speakers in (
                ("no line in the book", {"JOSE": ERIC, "Jose": aliased}, ["Jose"]),
                ("no card", {"Jose": aliased}, ["Jose", "JOSE"]),
                ("no card at the end", {"JOSE": {**ERIC, "alias_of": "GHOST"}, "Jose": aliased}, ["Jose", "JOSE"]),
                ("a loop", {"JOSE": {**ERIC, "alias_of": "Jose"}, "Jose": aliased}, ["Jose", "JOSE"])):
            with self.subTest(label):
                self.assert_told(voices, speakers, {"Jose": "jose"}, "Jose", ended)

    def test_an_alias_to_an_accent_variant_stays(self):
        self.write_library(jose=TENOR)
        for char, other in (("Jose", "José"), ("José", "Jose"), ("JOSE", "José")):
            with self.subTest(char=char, other=other):
                self.assert_told({char: {**RYAN, "alias_of": other}, other: ERIC}, [char, other], {char: "jose"}, other,
                                 f'"{char}" still speaks with the voice of "{other}", because both names are one person. '
                                 f'Choose the same cast voice for "{other}" too.')

    def test_an_alias_to_itself_ends(self):
        self.write_library(ben=TENOR)
        self.assert_told({"BEN": {**RYAN, "alias_of": "BEN"}}, ["BEN"], {"BEN": "ben"}, "BEN",
                         '"Alias of" is now None for "BEN" (it was "BEN"), because this cast has a voice for "BEN".')

    def test_the_order_of_the_mapping_decides_nothing(self):
        self.write_library(jose=TENOR)
        aliased = {**RYAN, "alias_of": "JOSE"}
        for label, voices, aliases in (
                ("the other name has no card", {"Jose": aliased}, {"Jose": "JOSE"}),
                ("a loop", {"Jose": aliased, "JOSE": {**ERIC, "alias_of": "Jose"}}, {"JOSE": "Jose"}),
                ("a chain", {"Jose": aliased, "JOSE": {**ERIC, "alias_of": "José"}}, {"Jose": "JOSE", "JOSE": "José"}),
                ("a chain that ended nowhere", {"Jose": aliased, "JOSE": {**ERIC, "alias_of": "GHOST"}}, {"Jose": "JOSE"})):
            for names in itertools.permutations(["Jose", "JOSE", "José"]):
                for where, _, after in self.apply_everywhere(voices, ["Jose", "JOSE", "José"], dict.fromkeys(names, "jose")):
                    with self.subTest(label, names=names, where=where):
                        self.assertEqual(aliases, {name: card["alias_of"] for name, card in after.items() if "alias_of" in card})

    def test_audio_starts_when_the_cast_gives_every_spelling_one_voice(self):
        # "Jose" spoke as PEPE. Before #3714 it still did, and audio refused the pair.
        self.write_library(hero=TENOR)
        self.open_book({"Jose": {**RYAN, "alias_of": "PEPE"}, "JOSE": RYAN, "PEPE": RYAN}, ["Jose", "JOSE", "PEPE"])
        self.assertEqual(["Jose", "JOSE"], self.apply({"Jose": "hero", "JOSE": "hero"}).json()["applied"])
        self.assert_audio_starts([0, 1, 2])

    def test_the_end_of_the_aliases_is_named(self):
        self.write_library(jose=TENOR)
        speakers, mapping = ["Jose", "JOSE", "José", "BEN"], {"Jose": "jose"}
        aliased = {**RYAN, "alias_of": "JOSE"}
        for label, next_alias, heard, named in (("the same person", "José", "José", "José"), ("somebody else", "BEN", "BEN", "JOSE")):
            with self.subTest(label):
                self.assert_told({"Jose": aliased, "JOSE": {**RYAN, "alias_of": next_alias}, "José": ERIC, "BEN": ERIC},
                                 speakers, mapping, heard,
                                 f'"Jose" still speaks with the voice of "{named}", because both names are one person. '
                                 f'Choose the same cast voice for "{named}" too.')

    def test_nobody_is_asked_for_a_choice_that_was_made(self):
        """The two names have one cast voice. Voice changes are no reason to choose another one."""
        self.write_library(jose=TENOR)
        changed = {"versions": {"old": BASS}, "version_timeline": [{"from_index": 1, "version_id": "old"}]}
        speakers, mapping = ["Jose", "JOSE", "JOSE"], {"Jose": "jose", "JOSE": "jose"}
        with self.subTest("changes of the name with the alias"):
            self.assert_told({"Jose": {**RYAN, **changed, "alias_of": "JOSE"}, "JOSE": ERIC}, speakers, mapping, "JOSE")
        with self.subTest("changes of the other name"):
            self.assert_told({"Jose": {**RYAN, "alias_of": "JOSE"}, "JOSE": {**ERIC, **changed}}, speakers, mapping, "JOSE",
                             '"Jose" still speaks with the voice of "JOSE", because both names are one person.',
                             'The voice changes of this book stay. They use these saved versions: "JOSE" ("old").')

    def test_a_version_that_ends_the_alias_is_told(self):
        self.write_library(jose=TENOR)
        own = {**RYAN, "alias_of": "JOSE", "versions": {"alone": {**BASS, "alias_of": ""}, "plain": BASS},
               "version_timeline": [{"from_index": 1, "version_id": "alone"}, {"from_index": 2, "version_id": "plain"}]}
        self.assert_told({"Jose": own, "JOSE": TENOR}, ["Jose", "JOSE"], {"Jose": "jose"}, "JOSE",
                         'The voice changes of this book stay. They use these saved versions: "Jose" ("alone").')

    def test_many_books_tell_each_message_in_its_own_row(self):
        self.write_library(ben=TENOR)
        self.save_book("one", {"ANNA": ERIC, "BEN": {**RYAN, "alias_of": "ANNA"}}, ["ANNA", "BEN"])
        self.save_book("two", {}, ["BEN"])
        with patch.object(voice_library, "_remember_applied_labels", side_effect=TimeoutError("busy")):
            body = self.apply({"BEN": "ben"}, ["one", "two"]).json()
        ended = '"Alias of" is now None for "BEN" (it was "ANNA"), because this cast has a voice for "BEN".'
        busy = voice_library.get_cast_label_persistence_warning("series")
        self.assertEqual([[ended, busy], [busy]], [row["warnings"] for row in body["results"]])
        self.assertEqual([ended, busy], body["warnings"])


class OtherSpellingTests(ApplyCase):
    """The script calls a character by another spelling than the saved card."""
    FULL = {**TENOR, "seed": 77, "ready": True, "age_group": "senior", "style_timeline": [{"from_index": 0, "character_style": "Hushed"}],
            "versions": {"young": RYAN}, "version_timeline": [{"from_index": 1, "version_id": "young"}],
            "candidates": [saved("one", TENOR), saved("two", RYAN)], "active_candidate": "one"}

    def get_new_cards(self, name, saved_name, card):
        """-> [(the notes, the new card)] for the open book and for a saved one, and the old card stays as it is"""
        result = []
        for label, warnings, voices in self.apply_everywhere({saved_name: card}, [name] * 2, {name: "member"}):
            new = voices[name]
            result.append((label, warnings, {**new, "candidates": without_date(new.get("candidates", []))}))
            if saved_name != name:
                self.assertEqual(card, voices[saved_name])
        return result

    def test_the_new_card_keeps_the_same_details_as_under_the_name_of_the_script(self):
        self.write_library(member=BASS)
        chapters = {**self.FULL, "narrator_strategy": "chapter", "versions": {STATE: clone("old.wav", persona_state={"n": 1})}}
        for name, saved_name, card in (("ZO\u00cb", "Zoe", self.FULL), ("Zoe\u0308", "Zo\u00eb", self.FULL), ("Narrator", "NARRATOR", self.FULL),
                                       ("Narrator", "narrator", chapters)):
            with self.subTest(name=name, saved_name=saved_name, versions=list(card["versions"])):
                expected = self.get_new_cards(name, name, card)
                self.assertEqual(expected, self.get_new_cards(name, saved_name, card))
                for _, _, new in expected:
                    self.assertEqual({field: card[field] for field in ("seed", "ready", "age_group", "style_timeline")},
                                     {field: new.get(field) for field in ("seed", "ready", "age_group", "style_timeline")})
                    self.assertLessEqual(card["versions"].keys(), new["versions"].keys())

    def test_a_link_stays_on_the_card_that_has_it(self):
        self.write_library(member=BASS)
        for link in ("alias_of", "alias"):
            for label, warnings, new in self.get_new_cards("BEN", "Ben", {**ERIC, "seed": 5, link: "ANNA"}):
                with self.subTest(label, link=link):
                    self.assertEqual(([], {**BASS, "seed": 5, "candidates": []}), (warnings, new))

    def test_somebody_with_a_near_name_gives_nothing(self):
        """The renderer reads such names as one if one has no card. They are two people for everything else."""
        self.write_library(member=BASS)
        for name, saved_name in (("ANN ABELL", "ANNA BELL"), ("Mr Pell", "MR. PELL")):
            for label, _, new in self.get_new_cards(name, saved_name, self.FULL):
                with self.subTest(label, name=name):
                    self.assertEqual({**BASS, "candidates": []}, new)


class NarratorTests(ApplyCase):
    LINES = ({}, {"narrator_gender": "female"}, {"focus_gender": "male"}, {"narrator_age_group": "child"},
             {"focus_age_group": "adult"}, {"narrator_version": "old"}, {"chapter_narrator_version": STATE})
    OLD = {**clone("old.wav"), "gender": "female", "age_group": "child"}
    MAN = {**BASS, "gender": "male", "age_group": "adult"}

    @classmethod
    def get_narration(cls, card):
        """What each kind of narration line uses."""
        heard = [get_chunk_render_voice_selection({"NARRATOR": card}, "NARRATOR", chunk, 0)[1]["NARRATOR"] for chunk in cls.LINES]
        return [voice.get("ref_audio") or voice.get("adapter_id") for voice in heard]

    def apply_to_narrator(self, own, member, name="NARRATOR"):
        """-> [(label, warnings, card)]"""
        self.write_library(narrator=member)
        return [(label, warnings, voices[name]) for label, warnings, voices in
                self.apply_everywhere({name: own}, [name] * 2, {name: "narrator"})]

    def test_a_cast_without_versions_is_heard_and_the_versions_stay(self):
        state = {**self.OLD, "persona_state": {"n": 1}}
        for selection, label in (("gender", "Gender"), ("age", "Age"), ("gender_age", "Gender + age"), ("chapter", "Chapter")):
            for versions, named in (({"old": self.OLD}, '"old"'), ({"old": self.OLD, "ill": RYAN, STATE: state}, '"ill", "old"'),
                                    ({STATE: state}, "the character states")):
                for name in ("NARRATOR", "Narrator"):
                    for where, warnings, card in self.apply_to_narrator(
                            {**ERIC, "versions": versions}, {**TENOR, "narrator_strategy": selection, "versions": {"odd": 5}}, name):
                        with self.subTest(where, selection=selection, versions=list(versions), name=name):
                            self.assertEqual(("global", {**versions, "odd": 5}), (card["narrator_strategy"], card["versions"]))
                            self.assertEqual({"tenor"}, set(self.get_narration(card)))
                            self.assertEqual([
                                f'The narrator selection of "{name}" is now "Global", because this cast selects by "{label}" but '
                                f"has no saved versions. The book keeps its own: {named}. To let narration choose from them, "
                                f'set the narrator selection to "{label}".'], warnings)

    def test_a_cast_with_versions_never_mixes_them_with_those_of_the_book(self):
        own = {**ERIC, "versions": {"old": self.OLD, "man": self.OLD, "same": self.MAN},
               "version_timeline": [None, {"from_index": 1, "version_id": "old"}, {"from_index": 2, "version_id": "man"}]}
        for selection, label in (("gender", "Gender"), ("age", "Age"), ("gender_age", "Gender + age"), ("chapter", "Chapter")):
            member = {**TENOR, "narrator_strategy": selection, "versions": {"man": self.MAN, "same": self.MAN}}
            for where, warnings, card in self.apply_to_narrator(own, member):
                with self.subTest(where, selection=selection):
                    self.assertEqual((selection, member["versions"]), (card["narrator_strategy"], card["versions"]))
                    self.assertEqual(self.get_narration(member), self.get_narration(card))
                    self.assertEqual([None, own["version_timeline"][2]], card["version_timeline"])
                    # Both are in the list, although they sound the same, because the note names both.
                    self.assertEqual([("old", "old.wav"), ("man", "old.wav"), ("tenor", None)], [
                        (item.get("adapter_id") or item["candidate_id"], item.get("ref_audio")) for item in card.get("candidates", [])])
                    self.assertEqual([
                        f'The narrator selection "{label}" chooses among the saved versions of "NARRATOR". So that it chooses from '
                        'the cast\'s, these versions of the book are now saved candidates: "man", "old". The voice changes that '
                        "used them are removed.", 'The voice changes of this book stay. They use these saved '
                        'versions: "NARRATOR" ("man").'], warnings)

    def test_a_preset_version_joins_the_saved_voices_too(self):
        own, member = {**ERIC, "seed": 5, "versions": {"old": RYAN, "plain": {"voice": "Vivian"}}}, {
            **TENOR, "narrator_strategy": "gender", "versions": {"man": self.MAN}}
        for where, warnings, card in self.apply_to_narrator(own, member):
            with self.subTest(where):
                self.assertEqual([RYAN, custom("Vivian", seed=5), {**TENOR, "seed": 5}], without_date(card.get("candidates", [])))
                self.assertIn('are now saved candidates: "old", "plain".', warnings[0])
                self.assertNotIn("removed", warnings[0])

    def test_a_version_that_leaves_the_card_is_saved_as_the_book_played_it(self):
        """The narrator selection plays a version alone. A voice change plays it with the style and the seed of the card."""
        point, member = [{"from_index": 1, "version_id": "man"}], {
            **TENOR, "seed": 9, "narrator_strategy": "gender", "versions": {"f": {**self.OLD, "seed": 3}}}
        alone, over = {**self.MAN, "seed": -1}, {**self.MAN, "character_style": "soft", "seed": 5}
        own = {**lora("alto"), "character_style": "soft", "seed": 5}
        for label, extra, expected in (
                ("the selection", {"narrator_strategy": "gender"}, [alone]),
                ("both", {"narrator_strategy": "gender", "version_timeline": point}, [over, alone]),
                ("both, with Chapter", {"narrator_strategy": "chapter", "version_timeline": point}, [over, alone]),
                ("a voice change", {"version_timeline": point}, [over]), ("nothing", {}, [over]),
                ("another selection", {"narrator_strategy": "focus"}, [over]),
                ("the selection of a name with an alias", {"narrator_strategy": "gender", "alias_of": "ANNA"}, [over])):
            for where, _, card in self.apply_to_narrator({**own, **extra, "versions": {"man": self.MAN}}, member):
                with self.subTest(label, where=where):
                    self.assertEqual([own, *({key: value for key, value in voice.items() if key != "age_group"} for voice in expected)],
                                     without_date(card["candidates"])[:-1])
        # "Use" gives a saved voice without a seed the one on the card, so it is not the voice that the book played.
        pool = {"candidates": [saved("man", {key: value for key, value in over.items() if key not in ("seed", "age_group")})]}
        for seed, count in ((7, 4), (5, 3), (None, 3)):
            for where, _, card in self.apply_to_narrator({**own, **pool, "versions": {"man": {
                    **self.MAN, **({} if seed is None else {"seed": seed})}}}, {**member, "seed": 5}):
                with self.subTest("a saved voice without a seed", seed=seed, where=where):
                    self.assertEqual((count, seed or 5), (len(card["candidates"]), card["candidates"][count - 2].get("seed", 5)))
        same = {**self.MAN, "character_style": "soft", "seed": 5}
        for where, _, card in self.apply_to_narrator(
                {**own, "narrator_strategy": "gender", "version_timeline": point, "versions": {"man": same}}, member):
            with self.subTest("both sound the same", where=where):
                self.assertEqual(3, len(card["candidates"]))

    def test_a_version_that_leaves_the_card_keeps_its_name_in_the_list(self):
        """The page shows the id of a saved voice that has no date. All voices of one cast would have the same date."""
        member = {**TENOR, "narrator_strategy": "gender", "versions": {"f": self.OLD}}
        point, long = [{"from_index": 1, "version_id": "man"}], "x" * 80
        own = {**ERIC, "narrator_strategy": "gender", "seed": 5, "versions": {"man": self.MAN, "Ältere Frau?": RYAN, long: lora("alto"), "a/b": lora("cello")},
               "version_timeline": point, "candidates": [saved(long, clone("a.wav"))]}
        for where, _, card in self.apply_to_narrator(own, member):
            with self.subTest(where):
                names = {item["candidate_id"]: item for item in card["candidates"]}
                self.assertEqual({"man", "man (2)", "Ältere Frau?", long, long[:70] + " (2)"}, {name for name in names if not name.startswith("design-")})
                self.assertEqual(set(), {name for name in names if "saved_at" in names[name]} & {"man", "man (2)", "Ältere Frau?"})
                self.assertIn("cello", [names[name].get("adapter_id") for name in names if name.startswith("design-")])
        with collisions.api_client(voice_routes.router) as client:
            for name in ("man (2)", "Ältere Frau?"):
                self.assertEqual(200, client.post(f"/api/voices/NARRATOR/candidates/{quote(name, safe='')}/select", json={}).status_code)

    def get_names_after_cast(self, own, member):
        """-> for each route, the saved voices of the narrator by id, after a cast that selects by gender."""
        own, member = ({**ERIC, "narrator_strategy": "gender", "seed": 5, **own},
                       {**TENOR, "narrator_strategy": "gender", "versions": {"f": self.OLD}, **member})
        return [{item["candidate_id"]: item for item in card["candidates"]} for _, _, card in self.apply_to_narrator(own, member)]

    def test_each_version_that_leaves_the_card_is_in_the_list_under_its_name(self):
        """Also when the list has the same voice already, because the note names every one of them."""
        twin = {**self.MAN, "seed": 7}
        for label, own, expected in (
                ("the voice in use", {**twin, "versions": {"man": twin}}, {"man"}),
                ("a dated copy", {"versions": {"man": twin}, "candidates": [saved("design-1", twin)]}, {"man"}),
                ("two versions", {"versions": {"man": twin, "deep": twin}}, {"man", "deep"}),
                ("a named copy", {"versions": {"man": twin}, "candidates": [saved("man", twin)]}, {"man"}),
                ("signs", {"versions": {"(whisper)": RYAN, "…": BASS, " a?b#c%": twin}}, {"(whisper)", "…", " a?b#c%"})):
            for names in self.get_names_after_cast(own, {}):
                with self.subTest(label):
                    self.assertEqual(expected, {name for name in names if not name.startswith("design-")})
                    self.assertEqual({"bass"}, {names[name].get("adapter_id") for name in expected & {"man", "deep", " a?b#c%"}})
        with collisions.api_client(voice_routes.router) as client:
            for name in ("(whisper)", "…", " a?b#c%"):
                self.assertEqual(200, client.post(f"/api/voices/NARRATOR/candidates/{quote(name, safe='')}/select", json={}).status_code)

    def test_a_name_that_an_address_changes_is_not_an_id(self):
        for names in self.get_names_after_cast({"versions": {".": RYAN, "..": BASS, "a/b": self.MAN, "a\\b": lora("cello")}}, {}):
            self.assertEqual(4, len([name for name, item in names.items() if item.get("adapter_id") != "tenor"]))
            self.assertEqual(set(), {name for name in names if not name.startswith("design-")})

    def test_a_version_does_not_take_the_name_of_a_saved_voice_of_the_cast(self):
        theirs = saved("man", lora("cello", seed=3))
        for names in self.get_names_after_cast({"versions": {"man": self.MAN}}, {"candidates": [theirs]}):
            self.assertEqual(theirs, names["man"])
            self.assertEqual("bass", names["man (2)"]["adapter_id"])
        # Theirs without a seed plays with the 7 on the card of the cast.
        for mine, stored, expected in ((-1, {"seed": -1}, {"man"}), (7, {"seed": 7}, {"man"}), (7, {}, {"man"}), (9, {}, {"man", "man (2)"})):
            with self.subTest("the same voice", mine=mine, stored=stored):
                same = saved("man", {**self.MAN, **stored})
                for names in self.get_names_after_cast({"versions": {"man": {**self.MAN, "seed": mine}}}, {"seed": 7, "candidates": [same]}):
                    self.assertEqual(expected, {name for name in names if "man" in name})

    def test_use_brings_the_version_of_the_narrator_selection_back(self):
        self.write_library(narrator={**TENOR, "seed": 9, "narrator_strategy": "gender", "versions": {"f": self.OLD}})
        self.write_book({"NARRATOR": {**BASS, "character_style": "soft", "seed": 5, "narrator_strategy": "gender",
                                      "versions": {"man": {"voice": "Vivian", "gender": "male"}}}}, ["NARRATOR"])
        self.assertEqual(200, self.apply({"NARRATOR": "narrator"}).status_code)
        mine, = (item["candidate_id"] for item in self.read_voices()["NARRATOR"]["candidates"] if item.get("voice") == "Vivian")
        with collisions.api_client(voice_routes.router) as client:
            self.assertEqual(200, client.post(f"/api/voices/NARRATOR/candidates/{mine}/select", json={}).status_code)
        card = self.read_voices()["NARRATOR"]
        self.assertEqual(("custom", "Vivian", -1, None), (
            *map(card.get, ("type", "voice", "seed")), card.get("character_style")))

    def test_use_tells_two_seeds_of_one_voice_apart(self):
        """The book had the voice in its list without a seed. "Use" gave it the one on the card, but narration played it with none."""
        man = {"type": "custom", "voice": "Vivian", "gender": "male"}
        mine = get_voice_candidate(man, any_preset=True)
        self.write_library(narrator={**TENOR, "seed": 9, "narrator_strategy": "gender", "versions": {"f": self.OLD}})
        self.write_book({"NARRATOR": {**BASS, "seed": 5, "narrator_strategy": "gender", "candidates": [mine], "versions": {"man": man}}},
                        ["NARRATOR"])
        self.assertEqual(200, self.apply({"NARRATOR": "narrator"}).status_code)
        with collisions.api_client(voice_routes.router) as client:
            for candidate_id, seed in ((mine["candidate_id"], 5), ("man", -1)):
                self.assertEqual(200, client.post(f"/api/voices/NARRATOR/candidates/{candidate_id}/select", json={}).status_code)
                card = self.read_voices()["NARRATOR"]
                self.assertEqual(("Vivian", seed), (card["voice"], card["seed"]))

    def test_character_states_beside_the_versions_of_the_cast_are_told(self):
        state = {**self.OLD, "persona_state": {"n": 1}}
        member = {**TENOR, "narrator_strategy": "gender", "versions": {"man": self.MAN}}
        for where, warnings, card in self.apply_to_narrator({**ERIC, "versions": {STATE: state}}, member):
            with self.subTest(where):
                self.assertEqual({"man": self.MAN, STATE: state}, card["versions"])
                self.assertEqual("old.wav", self.get_narration(card)[1])
                self.assertEqual(['The character states of "NARRATOR" stay in this book, and the narrator selection "Gender" also '
                                  "chooses among them."], warnings)

    def test_the_note_about_character_states_does_not_repeat_the_one_of_the_narrator(self):
        own = {**ERIC, "versions": {STATE: {**self.OLD, "persona_state": {"n": 1}}},
               "version_timeline": [{"from_index": 1, "version_id": STATE}]}
        for selection, versions, told in (("gender", {"man": self.MAN}, False), ("age", {"man": self.MAN}, False), ("chapter", {"man": self.MAN}, False),
                                          ("gender", {}, True), ("focus", {"man": self.MAN}, True)):
            for where, warnings, _ in self.apply_to_narrator(own, {**TENOR, "narrator_strategy": selection, "versions": versions}):
                with self.subTest(where, selection=selection, versions=list(versions)):
                    self.assertEqual(told, 'The character states of "NARRATOR" keep their own voices.' in warnings)

    def test_only_the_narrator_has_a_narrator_selection(self):
        member = {**TENOR, "narrator_strategy": "gender"}
        for name in ("ANNA", "narrator"):
            own = {**ERIC, "narrator_strategy": "focus", "versions": {"old": self.OLD}}
            for where, warnings, card in self.apply_to_narrator(own, member, name):
                with self.subTest(where, name=name):
                    self.assertEqual(({**member, "versions": own["versions"]}, []), (card, warnings))

    def test_a_changed_narrator_selection_is_told(self):
        for own, member, card, expected in (
                ("focus", None, "global", 'is now "Global" (it was "Scene focus")'),
                ("focus", "chapter", "chapter", 'is now "Chapter" (it was "Scene focus")'),
                ("character_gender_age", "global", "global", 'is now "Global" (it was "Character + gender + age")'),
                ("gender", "odd", "global", 'is now "Global" (it was "Gender")'),
                ("focus", "focus", "focus", None), ("global", None, None, None), (None, None, None, None), ("odd", None, None, None),
                (5, None, None, None), (["focus"], None, None, None),
                # The selection is part of what the user saved in the cast. Without versions there is nothing to choose from.
                ("global", "focus", "focus", None), (None, "gender", "gender", None)):
            member = {**TENOR, **({"narrator_strategy": member} if member else {})}
            for where, warnings, after in self.apply_to_narrator({**ERIC, "narrator_strategy": own}, member):
                with self.subTest(where, own=own, member=member.get("narrator_strategy")):
                    self.assertEqual(card, after.get("narrator_strategy"))
                    self.assertEqual([f'The narrator selection of "NARRATOR" {expected}.'] if expected else [], warnings)

    def test_the_notes_use_the_words_of_the_page(self):
        page = (Path(voice_library.__file__).parent.parent / "static/index.html").read_text(encoding="utf-8")
        select, = re.findall(r'<select[^>]* id="narrator-strategy".*?</select>', page, re.S)
        self.assertEqual(re.findall(r'<option value="(\w+)"[^>]*>([^<]+)</option>', select),
                         list(voice_library.NARRATOR_SELECTIONS.items()))


class WholeBookTests(ApplyCase):
    def test_a_generic_name_gets_the_voice_and_the_traits_of_its_own_book(self):
        def member(book_id, voice):
            return {"config": voice, "assignments": {
                book_id: {"character_style": f"of {book_id}", "character_gender": "male"}, "other": {"character_style": "wrong"}}}
        self.write_library()
        library = json.loads(self.library.read_text(encoding="utf-8"))
        library["casts"]["series"]["members"] = {
            get_cast_member_key("Guard", book_id): member(book_id, voice) for book_id, voice in (("book", TENOR), ("one", BASS))}
        self.library.write_text(json.dumps(library), encoding="utf-8")
        for label, _, voices in self.apply_everywhere({}, ["Guard"], {"Guard": "guard"}):
            book_id, voice = {"open": ("book", TENOR), "saved": ("one", BASS)}[label]
            with self.subTest(label):
                self.assertEqual({"Guard": {**voice, "character_style": f"of {book_id}", "character_gender": "male"}}, voices)

    def test_every_damaged_cast_voice_is_named_at_once(self):
        broken = {**TENOR, "versions": 5}
        self.write_library(anna=broken, ben=TENOR, eve=broken)
        self.assert_open_book_refused({}, ["ANNA", "BEN", "EVE"], {"ANNA": "anna", "BEN": "ben", "EVE": "eve"},
                                      MEMBER_DAMAGED, characters='"ANNA", "EVE"')

    def test_a_saved_book_is_never_written_in_place(self):
        """A copy over the old file can stop halfway, so a disk that cannot rename refuses the book."""
        self.write_library(anna=TENOR)
        before = self.save_book("one", {"ANNA": ERIC}, ["ANNA"])
        replace = os.replace

        def refuse(source, target, *args, **kwargs):
            if os.fspath(target) == str(self.saved_file()):
                raise OSError(errno.EXDEV, "another disk")
            return replace(source, target, *args, **kwargs)
        with patch.object(utils.os, "replace", refuse):
            response = self.apply({"ANNA": "anna"}, ["one"])
        self.assertNotIn('"applied":["ANNA"]', response.text)
        self.assertEqual(before, self.saved_file().read_bytes())


class LabelProvenanceTests(ApplyCase):
    """Remembering applied character labels stays inside the pool that supplied the voice (#3915)."""
    VIVIAN, SERENA = custom("Vivian"), custom("Serena")

    @staticmethod
    def member(label, voice):
        return {"name": label, "known_as": [label], "config": voice}

    def write_pools(self, members, shared):
        utils.atomic_json_write({
            "shared": shared, "favorites": [], "casts": {"series": {"members": members}},
        }, str(self.library))

    def read_library(self):
        return json.loads(self.library.read_text(encoding="utf-8"))

    def apply_with_mid_mutation(self, where, mapping, speakers, mutate, after_book="two"):
        self.write_book({}, speakers)
        self.save_book("one", {}, speakers)
        self.save_book("two", {}, speakers)
        if where == "open":
            orig = voice_library._apply_cast_to_current_book
            def hook(*args):
                result = orig(*args)
                mutate()
                return result
            with patch.object(voice_library, "_apply_cast_to_current_book", hook):
                response = self.apply(mapping)
            self.assertEqual(200, response.status_code, response.text)
            return response.json(), [self.read_voices()]
        orig = voice_library._apply_cast_to_saved_book
        def hook_saved(name, *args):
            result = orig(name, *args)
            if name == after_book:
                mutate()
            return result
        with patch.object(voice_library, "_apply_cast_to_saved_book", hook_saved):
            response = self.apply(mapping, ["one", "two"])
        self.assertEqual(200, response.status_code, response.text)
        return response.json(), [json.loads(self.saved_file(b).read_text(encoding="utf-8")) for b in ("one", "two")]

    def test_deleting_a_cast_voice_during_apply_never_labels_a_shared_voice(self):
        for where, drop_cast in (("open", False), ("open", True), ("bulk", False)):
            with self.subTest(where=where, drop_cast=drop_cast):
                self.write_pools(
                    {"ada": self.member("Ada", self.VIVIAN)},
                    {"ada": self.member("Ada", self.SERENA), "ben": self.member("Ben", RYAN)},
                )
                def mutate(drop_cast=drop_cast):
                    lib = self.read_library()
                    if drop_cast:
                        lib["casts"].pop("series", None)
                    else:
                        lib["casts"]["series"]["members"].pop("ada", None)
                    utils.atomic_json_write(lib, str(self.library))
                body, books = self.apply_with_mid_mutation(where, {"ADELE": "ada", "BENJAMIN": "ben"}, ["ADELE", "BENJAMIN"], mutate)
                self.assertEqual([], body["warnings"])
                for voices in books:
                    self.assertEqual(("Vivian", "Ryan"), (voices["ADELE"]["voice"], voices["BENJAMIN"]["voice"]))
                lib = self.read_library()
                self.assertEqual(["Ada"], lib["shared"]["ada"]["known_as"])
                self.assertEqual(["Ben", "BENJAMIN"], lib["shared"]["ben"]["known_as"])

    def test_adding_a_cast_voice_during_apply_never_steals_a_shared_label(self):
        for where, remove_shared in (("open", True), ("open", False), ("bulk", True), ("bulk", False)):
            with self.subTest(where=where, remove_shared=remove_shared):
                self.write_pools({}, {"ada": self.member("Ada", self.SERENA)})
                def mutate(remove_shared=remove_shared):
                    lib = self.read_library()
                    if remove_shared:
                        lib["shared"].pop("ada", None)
                    lib["casts"]["series"]["members"]["ada"] = self.member("Ada", self.VIVIAN)
                    utils.atomic_json_write(lib, str(self.library))
                _, books = self.apply_with_mid_mutation(where, {"ADELE": "ada"}, ["ADELE"], mutate)
                for voices in books:
                    self.assertEqual("Serena", voices["ADELE"]["voice"])
                lib = self.read_library()
                self.assertEqual(["Ada"], lib["casts"]["series"]["members"]["ada"]["known_as"])
                if remove_shared:
                    self.assertNotIn("ada", lib["shared"])
                else:
                    self.assertEqual(["Ada", "ADELE"], lib["shared"]["ada"]["known_as"])

    def test_normal_apply_updates_only_the_applied_pool(self):
        for where in ("open", "bulk"):
            with self.subTest("shared_only", where=where):
                self.write_pools({}, {"ada": self.member("Ada", self.SERENA)})
                self.apply_with_mid_mutation(where, {"ADELE": "ada"}, ["ADELE"], lambda: None)
                self.assertEqual(["Ada", "ADELE"], self.read_library()["shared"]["ada"]["known_as"])
            with self.subTest("cast_overrides_shared", where=where):
                self.write_pools({"ada": self.member("Ada", self.VIVIAN)}, {"ada": self.member("Ada", self.SERENA)})
                self.apply_with_mid_mutation(where, {"ADELE": "ada"}, ["ADELE"], lambda: None)
                lib = self.read_library()
                self.assertEqual(["Ada", "ADELE"], lib["casts"]["series"]["members"]["ada"]["known_as"])
                self.assertEqual(["Ada"], lib["shared"]["ada"]["known_as"])

    def test_bulk_apply_skips_label_when_books_resolved_different_pools(self):
        self.write_pools(
            {"ada": self.member("Ada", self.VIVIAN)},
            {"ada": self.member("Ada", self.SERENA), "ben": self.member("Ben", RYAN)},
        )
        def drop_cast():
            lib = self.read_library()
            lib["casts"]["series"]["members"].pop("ada", None)
            utils.atomic_json_write(lib, str(self.library))
        _, books = self.apply_with_mid_mutation(
            "bulk", {"ADELE": "ada", "BENJAMIN": "ben"}, ["ADELE", "BENJAMIN"], drop_cast, after_book="one")
        self.assertEqual(["Vivian", "Serena"], [voices["ADELE"]["voice"] for voices in books])
        lib = self.read_library()
        self.assertEqual(["Ada"], lib["shared"]["ada"]["known_as"])
        self.assertEqual(["Ben", "BENJAMIN"], lib["shared"]["ben"]["known_as"])

    def test_remember_applied_labels_keeps_legacy_lookup_and_skips_missing_source(self):
        self.write_pools(
            {"ada": self.member("Ada", self.VIVIAN)},
            {"ada": self.member("Ada", self.SERENA), "ben": self.member("Ben", RYAN)},
        )
        voice_library._remember_applied_labels("series", {"ADELE": "ada", "BENJAMIN": "ben"}, ["ADELE", "BENJAMIN"], {})
        lib = self.read_library()
        self.assertEqual((["Ada"], ["Ada"], ["Ben"]), (
            lib["casts"]["series"]["members"]["ada"]["known_as"], lib["shared"]["ada"]["known_as"], lib["shared"]["ben"]["known_as"]))
        voice_library._remember_applied_labels("series", {"ADELE": "ada", "BENJAMIN": "ben"}, ["ADELE", "BENJAMIN"])
        lib = self.read_library()
        self.assertEqual((["Ada", "ADELE"], ["Ada"], ["Ben", "BENJAMIN"]), (
            lib["casts"]["series"]["members"]["ada"]["known_as"], lib["shared"]["ada"]["known_as"], lib["shared"]["ben"]["known_as"]))
