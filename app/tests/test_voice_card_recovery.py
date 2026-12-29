"""Damaged saved voice cards and failed previews, through the book and voice routes (#3865, #4486)."""
import json
from unittest.mock import Mock, patch

from collection_overview import get_collection_overview
from elinalise_failed_previews import FailedPreviews
from elinalise_persona_parts import PersonaSteps
from routers import voices
from tests.persona_parts_fixture import PersonaBook
from tests.test_replaced_voices_stay import BASS, TENOR, VoiceCase
from tests.test_voice_collisions import api_client

CANDIDATES = "/api/voices/ANNA/candidates"
ADD = {"candidate_id": "one", "config": TENOR}


class SavedVoiceTests(VoiceCase):
    def get_files(self):
        return {path.name: path.read_bytes() for path in (self.config, self.library, self.root / "chunks.json")
                if path.exists()}

    def test_damaged_candidate_list_stops_each_action_before_any_write(self):
        with api_client(voices.router) as client:
            for method, suffix, body in (
                ("POST", "", ADD), ("POST", "/one/select", {}), ("DELETE", "/one", None),
                ("POST", "/one/favorite", {"favorite": True}),
            ):
                with self.subTest(action=method + suffix):
                    self.open_card({**BASS, "candidates": 5})
                    before = self.get_files()
                    result = client.request(method, CANDIDATES + suffix, json=body)
                    self.assert_refused(result, "error.voice.candidates_damaged", character="ANNA", file="voice_config.json")
                    self.assertEqual(before, self.get_files())

    def test_null_candidates_are_empty_until_the_first_add(self):
        self.open_card({**BASS, "candidates": None})
        before = self.get_files()
        with api_client(voices.router) as client:
            with self.subTest("missing candidate"):
                self.assertEqual(404, client.post(CANDIDATES + "/one/select", json={}).status_code)
                self.assertEqual(404, client.delete(CANDIDATES + "/one").status_code)
                self.assertEqual(404, client.post(CANDIDATES + "/one/favorite", json={"favorite": True}).status_code)
            self.assertEqual(before, self.get_files())
            result = client.post(CANDIDATES, json=ADD)
            self.assertEqual(200, result.status_code, result.text)
            self.assertEqual([{**TENOR, "candidate_id": "one"}], self.read_card()["candidates"])
            result = client.post(CANDIDATES + "/one/favorite", json={"favorite": True})
            self.assertEqual(200, result.status_code, result.text)
            self.assertTrue(self.read_card()["candidates"][0]["favorite"])
            self.assertEqual("tenor", self.use("one")["adapter_id"])
            self.assertEqual(200, client.delete(CANDIDATES + "/one").status_code)
            self.assertEqual(["bass"], [item["adapter_id"] for item in self.read_card()["candidates"]])

    def test_select_names_the_character_with_a_broken_timeline(self):
        self.open_card({**BASS, "version_timeline": 5, "candidates": [{**TENOR, "candidate_id": "one"}]})
        before = self.get_files()
        self.assert_refused(self.send(CANDIDATES + "/one/select"), "error.voice.timeline_malformed", character="ANNA")
        self.assertEqual(before, self.get_files())

    def test_apply_all_refuses_damaged_voice_data_before_writing_the_cast_or_book(self):
        self.write_library()
        for card, status in ((5, 409), (False, 409), ({**BASS, "versions": 5}, 400)):
            with self.subTest(card=card):
                self.open_card(card)
                before = self.get_files()
                result = self.suggest(name=["NARRATOR", "ANNA"], cast="series")
                self.assertEqual(status, result.status_code, result.text)
                self.assertIn("ANNA", result.json()["detail"])
                self.assertEqual(before, self.get_files())

    def test_a_null_card_or_version_history_can_still_join_a_cast(self):
        for card in (None, {**BASS, "versions": None}):
            with self.subTest(card=card):
                self.write_library()
                self.open_card(card)
                result = self.suggest(name=["ANNA"], cast="series")
                self.assertEqual(200, result.status_code, result.text)
                member, = json.loads(self.library.read_bytes())["casts"]["series"]["members"].values()
                self.assertEqual(("new", "new"), (member["config"]["adapter_id"], self.read_card()["adapter_id"]))


class FailedVoiceTests(VoiceCase):
    def test_listing_and_saved_book_count_only_the_matching_failed_preview(self):
        failed = {"type": "design", "description": "Quiet.", "ref_text": "Yes.", "persona_status": "generated"}
        cards = {"ANNA": failed, "BEN": BASS}
        self.write_book(cards, cards)
        self.save_book("first", cards, cards)
        self.save_book("other", cards, cards)
        self.save_book("edited", {**cards, "ANNA": {**failed, "description": "Bright."}}, cards)
        for name in ("first", "edited"):
            (self.books / f"{name}.meta.json").write_text('{"book_id":"book"}')
        record = FailedPreviews(str(self.root), "book")
        record.save({}, cards, ["ANNA"])
        before = {p: p.read_bytes() for p in self.root.rglob("*.json")}
        with api_client(voices.router) as client:
            result = client.get("/api/voices")
            self.assertEqual(200, result.status_code, result.text)
            rows = {row["name"]: row for row in result.json()}
            self.assertEqual(failed, rows["ANNA"]["config"])
            with self.subTest("open book"):
                self.assertEqual({"ANNA"}, {name for name, row in rows.items() if row["persona_pending"]})
        books = get_collection_overview(str(self.books), ["first", "other", "edited"], voices.get_voice_rows)
        self.assertEqual([("needs_decisions", 1), ("ready", 0), ("ready", 0)],
                         [(book["voices"]["status"], book["voices"]["pending"]) for book in books])
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*.json")})

    def test_part_three_retries_the_exact_text_after_an_advanced_preview_failure(self):
        book = PersonaBook(self.root, {"CARL": BASS, "NARRATOR": BASS})
        fail = Mock(side_effect=RuntimeError("no preview"))
        code, log = book.run(None, "--new-only", design=fail)
        self.assertEqual(1, code, log)
        self.assertEqual(3, fail.call_count)
        attempted = [(call.kwargs["description"], call.kwargs["sample_text"]) for call in fail.call_args_list]
        book.clear_calls()
        code, log = book.run("voices", "--new-only")
        self.assertEqual(0, code, log)
        self.assertEqual(([], []), (book.discovery_calls, book.compile_calls))
        self.assertCountEqual(attempted, book.voice_calls)
        saved = book.get_voices()
        self.assertEqual(2, len(saved["ARTHUR"]["versions"]))
        self.assertEqual("clone", saved["BETH"]["type"])
        self.assertEqual(BASS, saved["CARL"])

    def test_failed_persona_save_cannot_attach_new_text_to_an_old_persona(self):
        book = PersonaBook(self.root)
        self.assertEqual(0, book.run("personas", "--speaker", "BETH")[0])
        before = book.get_steps_path().read_bytes()
        with patch.object(PersonaSteps, "save_personas", side_effect=OSError("no space")):
            code, log = book.run(None, "--speaker", "BETH")
        self.assertEqual(0, code, log)
        self.assertIn("this result was not kept", log)
        self.assertEqual("clone", book.get_voices()["BETH"]["type"])
        self.assertEqual(before, book.get_steps_path().read_bytes())
