"""One damaged cast member or saved book never hides the others, and the answer names it (#3743, #3744, #3747).

Every test sends the real request. All names and voices are synthetic.
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

from routers import voice_library
from routers import voices as voice_routes
from tests import test_voice_collisions as collisions
from tests.test_cast_apply_keeps_voices import BASS, ERIC, TENOR, ApplyCase, english
from tests.test_voice_collisions import lora
from utils import atomic_json_write

HEALTHY = {"name": "Ben", "config": TENOR, "known_as": ["BEN"], "line_count": 4, "assignments": {"old": {"line_count": 4}}}
# Each of these stopped every cast before (#3743). The second value is the name that the user sees.
DAMAGED = {"text": ("x", "anna"), "nothing": (None, "anna"), "a list": ([], "anna"), "no text as a name": ({**HEALTHY, "name": 5}, "anna"),
           "a text as the voice": ({**HEALTHY, "name": "Anna", "config": "x"}, "Anna"),
           "known as a number": ({**HEALTHY, "name": "Anna", "known_as": 5}, "Anna"),
           "known as true": ({**HEALTHY, "name": "Anna", "known_as": True}, "Anna"),
           "an adapter that is a number": ({**HEALTHY, "name": "Anna", "config": lora(5)}, "Anna"),
           "an adapter that is a path": ({**HEALTHY, "name": "Anna", "config": lora("../x")}, "Anna"),
           "an adapter that is a list": ({**HEALTHY, "name": "Anna", "config": lora([])}, "Anna"),
           "half a character in the name": ({**HEALTHY, "name": "An\ud800"}, "An?"),
           "half a character in the voice": ({**HEALTHY, "name": "Anna", "config": {**TENOR, "ref_text": "\ud800"}}, "Anna"),
           "a line count without an end": ({**HEALTHY, "name": "Anna", "line_count": float("inf")}, "Anna"),
           "assignments that are a list": ({**HEALTHY, "name": "Anna", "assignments": [1]}, "Anna")}
SCRIPT_DAMAGED = "error.voice.cast_script_damaged"


class LibraryCase(ApplyCase):
    def write_pools(self, members, shared=None):
        self.library.write_text(json.dumps({"shared": shared or {}, "favorites": [], "casts": {
            "series": {"members": members}, "other": {"members": {"ben": HEALTHY}}}}), encoding="utf-8")

    def read_library(self):
        return json.loads(self.library.read_text(encoding="utf-8"))

    def send(self, method, path, **body):
        with collisions.api_client(voice_library.router) as client:
            return client.request(method, path, **({"json": body} if body else {}))

    def get_answer(self, method, path, **body):
        response = self.send(method, path, **body)
        self.assertEqual(200, response.status_code, response.text)
        return response.json()

    def get_matches(self, answer):
        return {row["character"]: row["match"] and (row["match"]["key"], row["match"]["source"]) for row in answer["proposals"]}


class MatchChoiceTests(LibraryCase):
    def test_manual_choices_follow_the_cast_even_without_a_proposal(self):
        self.write_book({}, ["XYLOPHONE"])
        self.save_book("one", {}, ["XYLOPHONE"])
        shared = {"narrator": {"name": "Series narrator", "config": BASS}}
        own = {"name": "Book narrator", "config": TENOR}
        legacy_shared = {"guard": {"name": "Shared guard", "config": BASS}, **shared}
        shared_narrator = {"key": "narrator", "name": "Series narrator", "source": "shared"}
        for members, library, expected in (
            ({"narrator": own}, shared, [{"key": "narrator", "name": "Book narrator", "source": "cast"}]),
            ({"Narrator": own}, shared, [{"key": "Narrator", "name": "Book narrator", "source": "cast"}]),
            ({}, shared, [{"key": "narrator", "name": "Series narrator", "source": "shared"}]),
            ({"narrator": 5}, shared, []),
            ({"guard": {"name": "Guard", "config": TENOR}}, legacy_shared, [shared_narrator]),
            ({}, legacy_shared, [{"key": "guard", "name": "Shared guard", "source": "shared"}, shared_narrator]),
            ({}, {}, []),
        ):
            self.write_pools(members, library)
            for path, extra in (("match", {}), ("match_bulk", {"script_names": ["one"]})):
                with self.subTest(path=path, members=members, shared=library):
                    answer = self.get_answer("POST", f"/api/voice_library/{path}", name="series", **extra)
                    self.assertEqual({"XYLOPHONE": None}, self.get_matches(answer))
                    self.assertEqual(expected, answer["choices"])

    def test_choices_keep_unmatched_voices_and_respect_book_scope(self):
        self.write_book({}, ["BEN"])
        self.save_book("one", {}, ["BEN"])
        self.write_pools({"ben": HEALTHY, "guard::other": {
            "name": "Guard", "config": TENOR, "generic": True, "book_id": "other"}},
            {"narrator": {"name": "Narrator", "config": BASS}})
        common = [{"key": "ben", "name": "Ben", "source": "cast"},
                  {"key": "narrator", "name": "Narrator", "source": "shared"}]
        single = self.get_answer("POST", "/api/voice_library/match", name="series")
        bulk = self.get_answer("POST", "/api/voice_library/match_bulk", name="series", script_names=["one"])
        self.assertCountEqual(common, single["choices"])
        self.assertCountEqual([*common, {"key": "guard::other", "name": "Guard", "source": "cast"}], bulk["choices"])

    def test_guard_from_another_book_hides_only_the_exact_shared_key_in_single_match(self):
        self.write_book({}, ["SENTINEL"])
        self.save_book("one", {}, ["SENTINEL"])
        guard = {"name": "Guard", "config": TENOR, "generic": True, "book_id": "other"}
        shared = {"guard::other": {"name": "Sentinel", "config": BASS}}
        choice = {"key": "guard::other", "name": "Sentinel", "source": "shared"}
        for key, expected in (("guard::other", []), ("Guard::other", [choice])):
            with self.subTest(key=key):
                self.write_pools({key: guard}, shared)
                single = self.get_answer("POST", "/api/voice_library/match", name="series")
                self.assertEqual(expected, single["choices"])
                self.assertEqual({"SENTINEL": ("guard::other", "shared") if expected else None}, self.get_matches(single))
                bulk = self.get_answer("POST", "/api/voice_library/match_bulk", name="series", script_names=["one"])
                self.assertEqual([{"key": key, "name": "Guard", "source": "cast"}], bulk["choices"])


class DamagedMemberTests(LibraryCase):
    WARNING = ('These saved voices are damaged, so they were left out: "{name}". Remove them on the Voices tab, '
               "then save them again.")

    def test_the_healthy_members_load_and_match(self):
        self.write_book({}, ["ANNA", "BEN"])
        self.save_book("one", {}, ["ANNA", "BEN"])
        for pool in ("cast", "shared"):
            for label, (member, name) in DAMAGED.items():
                with self.subTest(label, pool=pool):
                    self.write_pools(*({"anna": member, "ben": HEALTHY}, {}) if pool == "cast" else ({"ben": HEALTHY}, {"anna": member}))
                    before = self.library.read_bytes()
                    library = self.get_answer("GET", "/api/voice_library")
                    other, series = library["casts"]
                    rows = series["members"] if pool == "cast" else library["shared"]
                    self.assertEqual([{"key": "anna", "name": name, "type": "damaged", "damaged": True}], [row for row in rows if row.get("damaged")])
                    self.assertEqual(2 if pool == "cast" else 1, series["member_count"])
                    self.assertEqual(other["members"], [row for row in series["members"] if "damaged" not in row])
                    self.assertEqual({"tenor": {"character_count": 1, "total_lines": 4, "characters": ["Ben"]}}, series["adapter_usage"])
                    for path, extra in (("match", {}), ("match_bulk", {"script_names": ["one"]})):
                        answer = self.get_answer("POST", f"/api/voice_library/{path}", name="series", **extra)
                        self.assertEqual({"ANNA": None, "BEN": ("ben", "cast")}, self.get_matches(answer))
                        self.assertEqual([self.WARNING.format(name=name)], answer["warnings"])
                    self.assertEqual(before, self.library.read_bytes())

    def test_the_user_can_remove_the_damaged_member(self):
        for cast, damaged in (("series", ({"anna": "x", "ben": HEALTHY}, {})), ("__shared__", ({"ben": HEALTHY}, {"anna": "x"}))):
            with self.subTest(cast):
                self.write_pools(*damaged)
                self.get_answer("DELETE", f"/api/voice_library/casts/{cast}/members/anna")
                self.assertEqual({"casts": {"series": {"members": {"ben": HEALTHY}}, "other": {"members": {"ben": HEALTHY}}},
                                  "shared": {}, "favorites": []}, self.read_library())

    def test_a_healthy_library_has_no_warning(self):
        self.write_book({}, ["BEN"])
        self.write_pools({"ben": {**HEALTHY, "known_as": None, "assignments": None}, "cleo": {"name": "Cleo", "config": None}})
        self.assertEqual([], self.get_answer("POST", "/api/voice_library/match", name="series")["warnings"])
        casts = self.get_answer("GET", "/api/voice_library")["casts"]
        self.assertEqual([None, None], [row.get("damaged") for row in casts[1]["members"]])
        for adapter in ("", None):  # the page writes "" for a voice that has no adapter
            self.write_pools({"ben": {**HEALTHY, "config": {**HEALTHY["config"], "type": "custom", "adapter_id": adapter}}})
            self.assertEqual([None], [row.get("damaged") for row in self.get_answer("GET", "/api/voice_library")["casts"][1]["members"]])
        self.assertEqual([False, False], ["damaged" in cast for cast in casts])

    def test_a_guard_of_another_book_is_no_match(self):
        """GUARD is another person in each book, so only the choice for many books offers every guard."""
        self.write_book({}, ["GUARD"])
        self.save_book("one", {}, ["GUARD"])
        book_id = json.loads((self.root / "state.json").read_text(encoding="utf-8"))["active_book_id"]
        for book, found in ((book_id, ("guard", "cast")), ("another", None)):
            with self.subTest(book):
                self.write_pools({"guard": {**HEALTHY, "name": "Guard", "known_as": [], "generic": True, "book_id": book}})
                self.assertEqual({"GUARD": found}, self.get_matches(self.get_answer("POST", "/api/voice_library/match", name="series")))
                many = self.get_answer("POST", "/api/voice_library/match_bulk", name="series", script_names=["one"])
                self.assertEqual({"GUARD": ("guard", "cast")}, self.get_matches(many))

    def test_the_shared_voice_does_not_stand_in_for_a_damaged_one(self):
        """The cast has its own narrator. When that one is damaged, the user chooses."""
        self.write_book({}, ["NARRATOR"])
        shared = {"narrator": {"name": "NARRATOR", "config": BASS}}
        for members, match in (({"narrator": 5}, None), ({}, ("narrator", "shared"))):
            with self.subTest(members):
                self.write_pools(members, shared)
                self.assertEqual({"NARRATOR": match}, self.get_matches(self.get_answer("POST", "/api/voice_library/match", name="series")))

    def test_a_save_over_an_unreadable_member_is_refused_by_name(self):
        """The saved labels and books of such a member cannot be kept, and nobody asked to remove it."""
        self.write_book({"ANNA": BASS}, ["ANNA"])
        for label in ("text", "known as a number", "assignments that are a list"):
            with self.subTest(label):
                self.write_pools({"anna": DAMAGED[label][0]})
                before = self.library.read_bytes()
                response = self.send("POST", "/api/voice_library/save", cast="series", characters=["ANNA"])
                self.assert_refused(response, "error.voice.cast_save_damaged", character="ANNA")
                self.assertEqual(before, self.library.read_bytes())

    def test_a_save_over_a_damaged_voice_repairs_the_member(self):
        self.write_book({"ANNA": BASS}, ["ANNA"])
        for empty in (None, []):  # nothing that a save could lose
            self.write_pools({"anna": empty})
            self.assertEqual(["ANNA"], self.get_answer("POST", "/api/voice_library/save", cast="series", characters=["ANNA"])["saved"]["cast"])
        self.write_pools({"anna": {**HEALTHY, "name": "Anna", "config": "x"}})
        self.assertEqual(["ANNA"], self.get_answer("POST", "/api/voice_library/save", cast="series", characters=["ANNA"])["saved"]["cast"])
        member = self.read_library()["casts"]["series"]["members"]["anna"]
        self.assertEqual(("bass", ["BEN", "ANNA"]), (member["config"]["adapter_id"], member["known_as"]))

    def test_two_members_for_one_speaker_are_named_when_one_is_damaged(self):
        self.write_book({"ANNA": BASS}, ["ANNA"])
        self.write_pools({"anna": "x", "ANNA": {**HEALTHY, "name": 5}})
        response = self.send("POST", "/api/voice_library/save", cast="series", characters=["ANNA"])
        self.assert_refused(response, "error.voice.cast_members_one_speaker", members='"ANNA", "anna"')

    def test_a_damaged_cast_does_not_hide_the_others(self):
        self.write_book({}, ["BEN"])
        self.save_book("one", {}, ["BEN"])
        for cast in (5, [], {"members": 5}, {"members": None}):
            with self.subTest(cast):
                self.library.write_text(json.dumps({"casts": {"series": cast, "other": {"members": {"ben": HEALTHY}}}}), encoding="utf-8")
                other, series = self.get_answer("GET", "/api/voice_library")["casts"]
                self.assertEqual(({"name": "series", "member_count": 0, "members": [], "adapter_usage": {}, "damaged": True}, 1),
                                 (series, other["member_count"]))
                for path, extra in (("match", {}), ("match_bulk", {"script_names": ["one"]})):
                    response = self.send("POST", f"/api/voice_library/{path}", name="series", **extra)
                    self.assert_refused(response, "error.voice.cast_settings_damaged", cast="series")
                self.get_answer("DELETE", "/api/voice_library/casts/series")
                self.assertEqual(["other"], [*self.read_library()["casts"]])

    def test_nothing_is_written_to_a_damaged_cast(self):
        self.write_book({"ANNA": BASS}, ["ANNA"])
        voice = {"id": "v", "name": "Low", "book_id": "open", "preview": "low.wav"}
        for cast in (5, {"members": [1]}, {"members": None}):
            self.library.write_text(json.dumps({"casts": {"series": cast}}), encoding="utf-8")
            before = self.library.read_bytes()
            for method, path, body in (
                    ("POST", "save", {"cast": "series", "characters": ["ANNA"]}),
                    ("POST", "catalog_member", {"cast": "series", "name": "ANNA", "voice_id": "v"}),
                    ("DELETE", "casts/series/members/anna", {})):
                with self.subTest(cast, path=path), patch.object(voice_library, "get_catalog_voice", return_value=voice), \
                        patch.object(voice_library, "get_voice_clone_config", return_value=BASS):
                    self.assert_refused(self.send(method, f"/api/voice_library/{path}", **body), "error.voice.cast_settings_damaged", cast="series")
                    self.assertEqual(before, self.library.read_bytes())

    def test_suggestions_work_beside_a_damaged_member(self):
        catalog = [{"adapter_id": item, "type": "lora", "name": item, "gender": "unknown", "age_group": "unknown", "description": ""}
                   for item in ("tenor", "bass")]
        self.write_book({"ANNA": {}, "BEN": {}, "CLEO": BASS}, ["ANNA", "BEN", "CLEO"])

        def fail(**_kwargs):
            raise ConnectionError("no model in this test")
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
        from contextlib import ExitStack
        from tests.refactor_patch_helpers import patch_family
        from tests.voice_route_family import VOICE_ROUTE_MODULES
        with ExitStack() as stack:
            for name, value in (
                ("VOICE_LIBRARY_PATH", str(self.library)),
                ("get_active_book_id", lambda: "open"),
                ("load_app_config", dict),
                ("_build_lora_candidates", lambda: [dict(item) for item in catalog]),
                ("get_active_llm_config", lambda *_: {}),
                ("_make_llm_client", lambda *_args, **_kwargs: (client, "model")),
                ("get_current_status", lambda *_: {}),
                ("_script_line_counts", lambda: {"ANNA": 1, "BEN": 1, "CLEO": 1}),
            ):
                stack.enter_context(patch_family(VOICE_ROUTE_MODULES, name, value))
            for label, (member, _name) in DAMAGED.items():
                for pools in (({"anna": member, "ben": HEALTHY}, {}), ({"ben": HEALTHY}, {"anna": member})):
                    with self.subTest(label):
                        self.write_pools(*pools)
                        answer = voice_routes._suggest_voices_impl(voice_routes.SuggestVoicesRequest(cast="series", only_unset=True))
                        self.assertEqual({"ANNA", "BEN"}, set(answer["suggestions"]))
                        self.assertEqual("tenor", answer["suggestions"]["BEN"]["adapter_id"])  # BEN's own cast voice


class DamagedBookTests(LibraryCase):
    SCRIPTS = {"cut": b'[{"speaker": "ANNA", "te', "empty": b"", "an object": b"{}", "null": b"null", "not UTF-8": b"\xff[]",
               "too deep": b"[" * 1000000 + b"]" * 1000000,
               "lone surrogate": b'[{"speaker": "\\ud800", "text": "Hello."}]',
               "embedded surrogate": b'[{"speaker": "Al\\udfffice", "text": "Hello."}]'}

    def setUp(self):
        super().setUp()
        self.write_library(anna=TENOR)
        for name in ("one", "two", "three"):
            self.save_book(name, {}, ["ANNA"])

    def get_text(self, name="two"):
        return english(SCRIPT_DAMAGED, file=f"{name}.json")

    def test_a_damaged_script_is_named_when_a_cast_is_applied(self):
        for label, raw in self.SCRIPTS.items():
            with self.subTest(label):
                (self.books / "two.json").write_bytes(raw)
                before = self.saved_file("two").read_bytes()
                first, damaged, last = self.apply({"ANNA": "anna"}, ["one", "two", "three"]).json()["results"]
                self.assertEqual([["ANNA"], ["ANNA"]], [first["applied"], last["applied"]])
                self.assert_row_refused(damaged, "two", SCRIPT_DAMAGED, file="two.json")
                self.assertEqual((before, raw), (self.saved_file("two").read_bytes(), (self.books / "two.json").read_bytes()))
                self.assertEqual([damaged], self.apply({"ANNA": "anna"}, ["two"]).json()["results"])

    def test_a_book_without_the_character_is_no_error(self):
        for rows in ([], ["BEN"]):
            with self.subTest(rows):
                self.save_book("two", {}, rows)
                self.assertEqual([{"name": "two", "applied": [], "count": 0}], self.apply({"ANNA": "anna"}, ["two"]).json()["results"])

    def match(self, *names):
        return self.send("POST", "/api/voice_library/match_bulk", name="series", script_names=[*names])

    def test_the_other_books_match(self):
        self.save_book("My book, part 1", {}, ["ANNA"])
        unusual = "Book 'My book, part 1' was left out: Its file name has characters that a cast cannot use. Rename its files in the scripts folder."
        missing = "Book 'gone' was left out: Saved script not found"
        for label, raw in self.SCRIPTS.items():
            with self.subTest(label):
                (self.books / "two.json").write_bytes(raw)
                answer = self.match("My book, part 1", "one", "two", "gone", "three", "one", "two")
                self.assertEqual(200, answer.status_code, answer.text)
                self.assertEqual(([{"character": "ANNA", "line_count": 2}], 2, [unusual, f"Book 'two' was left out: {self.get_text()}", missing]), (
                    [{key: row[key] for key in ("character", "line_count")} for row in answer.json()["proposals"]],
                    answer.json()["book_count"], answer.json()["warnings"]))

    def test_no_usable_book_is_an_error_that_names_them(self):
        (self.books / "two.json").write_bytes(b"[{")
        answer = self.match("two", "../one", "gone")
        self.assertEqual(400, answer.status_code)
        self.assertEqual("No characters found in the selected books. " f"Book 'two' was left out: {self.get_text()} "
                         "Book '../one' was left out: Its file name has characters that a cast cannot use. Rename its files in the scripts folder. "
                         "Book 'gone' was left out: Saved script not found", answer.json()["detail"])
        self.save_book("two", {}, [])
        self.assertEqual((400, "No characters found in the selected books."), (self.match("two").status_code, self.match("two").json()["detail"]))
        self.assertEqual("No characters found in the selected books.", self.match().json()["detail"])

    def test_every_book_is_counted(self):
        self.save_book("two", {}, [])
        answer = self.match("one", "two", "three", "one").json()
        self.assertEqual((3, [], 2), (answer["book_count"], answer["warnings"], answer["proposals"][0]["line_count"]))

    def test_deeply_nested_active_script_does_not_500_voice_library(self):
        self.write_book({"ANNA": {"type": "custom", "voice": "Serena", "seed": 5}}, ["ANNA"])
        (self.root / "annotated_script.json").write_bytes(b"[" * 1_000_000 + b"]" * 1_000_000)
        answer = self.get_answer("GET", "/api/voice_library")
        self.assertEqual([], answer["current_characters"])
        self.assertEqual(1, len(answer["casts"]))
        self.assertEqual(400, self.send("POST", "/api/voice_library/match", name="series").status_code)
        self.assertEqual(["ANNA"], self.get_answer("POST", "/api/voice_library/save", cast="series", characters=["ANNA"])["saved"]["cast"])

    def test_half_a_character_in_a_name_of_the_open_book_does_not_stop_the_voices(self):
        self.write_book({}, ["ANNA"])
        (self.root / "annotated_script.json").write_bytes(
            b'[{"speaker": "ANNA", "text": "Hello."}, {"speaker": "Al\\ud800", "text": "Hello."}, {"speaker": "B\\ud83d\\ude00", "text": "Hello."}]')
        with self.assertLogs("AlexandriaUI", "WARNING") as logs:
            answer = self.get_answer("GET", "/api/voice_library")
        self.assertEqual({"ANNA", "B\U0001f600"}, {row["name"] for row in answer["current_characters"]})
        self.assertIn("Leaving out 1 speaker name(s)", logs.output[0])
        answer = self.get_answer("POST", "/api/voice_library/match", name="series")
        self.assertEqual({"ANNA", "B\U0001f600"}, {row["character"] for row in answer["proposals"]})

    def test_valid_surrogate_pair_emoji_speaker_matches_in_bulk(self):
        (self.books / "two.json").write_bytes(b'[{"speaker": "ANNA \\ud83d\\ude00", "text": "Hello."}]')
        answer = self.match("one", "two")
        self.assertEqual(200, answer.status_code, answer.text)
        body = answer.json()
        self.assertEqual(2, body["book_count"])
        self.assertEqual([], body["warnings"])
        self.assertIn("ANNA 😀", {row["character"] for row in body["proposals"]})
