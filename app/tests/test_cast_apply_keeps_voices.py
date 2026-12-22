"""Applying a cast loses nothing silently (#3673, #3697, #3714, #3719).

Every test sends the real request, to the open book and to saved books. All names
and voices are synthetic.
"""
import json
import os
from unittest.mock import patch

from book_state_transaction import get_book_snapshot, get_book_snapshot_token
from routers import voice_library, voices as voice_routes
from tests import test_voice_collisions as collisions
from tests.test_voice_collisions import clone, custom, english, lora
from tts import get_resolved_speaker
import utils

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
            self.assertEqual([clone("used.wav"), TENOR], without_date(card["candidates"]))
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

    def test_saved_versions_stay_and_a_replaced_one_joins_the_saved_voices(self):
        state = {**clone("aged.wav"), "persona_state": {"n": 2}}
        own = {**clone("b.wav"), "versions": {"mine": clone("mine.wav"), "old": clone("old.wav"), STATE: state}}
        member = {**TENOR, "versions": {"old": BASS, "calm": RYAN}}

        def check(card):
            self.assertEqual({"old": BASS, "calm": RYAN, "mine": clone("mine.wav"), STATE: state}, card["versions"])
            self.assertEqual([clone("b.wav"), clone("old.wav"), TENOR], without_date(card["candidates"]))
        self.assert_cards(own, member, check)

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
                self.assertEqual(['"ANNA" keeps the voice changes of this book, so some lines use another saved voice.'],
                                 warnings)

    def test_changes_to_an_age_voice_stay_without_a_message(self):
        own = {**ERIC, "versions": {STATE: {**RYAN, "persona_state": {"n": 2}}, "broken": 5},
               "version_timeline": [{"from_index": 1, "version_id": STATE}, {"from_index": 2, "version_id": None}]}
        self.write_library(anna={**TENOR, "versions": {"odd": 5}})
        for label, warnings, voices in self.apply_everywhere({"ANNA": own}, ["ANNA"] * 3, {"ANNA": "anna"}):
            with self.subTest(label):
                self.assertEqual((own["version_timeline"], []), (voices["ANNA"]["version_timeline"], warnings))
                # A version that is no object holds no voice, so there is nothing to keep.
                self.assertEqual({STATE: own["versions"][STATE], "odd": 5}, voices["ANNA"]["versions"])


class DamagedFileTests(ApplyCase):
    def test_a_damaged_voice_file_is_left_alone_and_named(self):
        self.write_library(anna=TENOR)
        for label, raw in (("cut", b'{"ANNA": {"type": "custom"}, "BEN": {"ty'), ("empty", b""), ("a list", b"[]"),
                           ("null", b"null"), ("text", b'"x"'), ("not UTF-8", b"\xff\xfe{}"),
                           ("too deep", b'{"BEN": ' + b"[" * 100000 + b"]" * 100000 + b"}")):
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
        with patch.object(utils, "open", deny, create=True):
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
        ended = '"Alias of" is now None for "BEN" (it was "ANNA"), so the cast voice is used.'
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
        ended = '"Alias of" is now None for "Jose" (it was "JOSE"), so the cast voice is used.'
        aliased = {**RYAN, "alias_of": "JOSE"}
        for label, voices, speakers in (
                ("no line in the book", {"JOSE": ERIC, "Jose": aliased}, ["Jose"]),
                ("no card", {"Jose": aliased}, ["Jose", "JOSE"]),
                ("a loop", {"JOSE": {**ERIC, "alias_of": "Jose"}, "Jose": aliased}, ["Jose", "JOSE"])):
            with self.subTest(label):
                self.assert_told(voices, speakers, {"Jose": "jose"}, "Jose", ended)

    def test_an_alias_to_itself_ends(self):
        self.write_library(ben=TENOR)
        self.assert_told({"BEN": {**RYAN, "alias_of": "BEN"}}, ["BEN"], {"BEN": "ben"}, "BEN",
                         '"Alias of" is now None for "BEN" (it was "BEN"), so the cast voice is used.')

    def test_audio_starts_when_the_cast_gives_every_spelling_one_voice(self):
        # "Jose" spoke as PEPE. Before #3714 it still did, and audio refused the pair.
        self.write_library(hero=TENOR)
        self.open_book({"Jose": {**RYAN, "alias_of": "PEPE"}, "JOSE": RYAN, "PEPE": RYAN}, ["Jose", "JOSE", "PEPE"])
        self.assertEqual(["Jose", "JOSE"], self.apply({"Jose": "hero", "JOSE": "hero"}).json()["applied"])
        self.assert_audio_starts([0, 1, 2])

    def test_a_changed_narrator_selection_is_told(self):
        for own, member, expected in (
                ("focus", TENOR, ['The narrator selection of "NARRATOR" is now "global" (it was "focus").']),
                ("focus", {**TENOR, "narrator_strategy": "chapter"},
                 ['The narrator selection of "NARRATOR" is now "chapter" (it was "focus").']),
                ("focus", {**TENOR, "narrator_strategy": "focus"}, []), ("global", TENOR, []), (None, TENOR, []),
                # The strategy is part of what the user saved in the cast.
                ("global", {**TENOR, "narrator_strategy": "focus"}, [])):
            with self.subTest(own=own, member=member.get("narrator_strategy")):
                self.write_library(narrator=member)
                self.assert_told({"NARRATOR": {**ERIC, "narrator_strategy": own}}, ["NARRATOR"],
                                 {"NARRATOR": "narrator"}, "NARRATOR", *expected)

    def test_many_books_tell_each_message_in_its_own_row(self):
        self.write_library(ben=TENOR)
        self.save_book("one", {"ANNA": ERIC, "BEN": {**RYAN, "alias_of": "ANNA"}}, ["ANNA", "BEN"])
        self.save_book("two", {}, ["BEN"])
        with patch.object(voice_library, "_remember_applied_labels", side_effect=TimeoutError("busy")):
            body = self.apply({"BEN": "ben"}, ["one", "two"]).json()
        ended = '"Alias of" is now None for "BEN" (it was "ANNA"), so the cast voice is used.'
        busy = voice_library.get_cast_label_persistence_warning("series")
        self.assertEqual([[ended, busy], [busy]], [row["warnings"] for row in body["results"]])
        self.assertEqual([ended, busy], body["warnings"])
