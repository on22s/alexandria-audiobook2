"""A character whose voice preview failed still counts as one without a voice (#3751).

A failed preview leaves the new description on the card. A run for only the characters without a voice yet must make
those voices, and leave each voice that a character has. These tests run the real persona program, routes and page
code with a fake LLM and voice engine. All text is synthetic.
"""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import Mock, patch

from book_state_transaction import get_book_snapshot
from book_workspace import get_book_workspace
from core import AppError
import elinalise_advanced_personas
import elinalise_failed_previews
from elinalise_failed_previews import FailedPreviews
from elinalise_voice_config import save_generated_voice_config
from routers import voices
import rudeus_voice_common
from rudeus_voice_schemas import GeneratePersonasRequest
from tests.persona_parts_fixture import PersonaBook
from tests.test_persona_run_voice_rule import make_case, run_book
from tests.test_voice_candidate_page_save import DESIGNED, LINES
from tests.test_voice_design_text_range import run_main
from tests.test_voice_page_unedited_save import PRESET, TRAINED, FinishedBookCase

TEXT = {"description": "Low, slow\nvoice.", "ref_text": LINES[2]}
RETRY = ["--new-only"]
MODES = ([], ["--advanced"])


class FailedPreviewCase(FinishedBookCase):
    rewrites = False

    def open_cards(self, cards, speakers):
        self.open_finished_book({name: PRESET for name in speakers})
        self.write_cards(cards)

    def write_cards(self, cards):
        (self.root / "voice_config.json").write_text(json.dumps(cards))

    def get_cards(self):
        return json.loads((self.root / "voice_config.json").read_text())

    def get_record_path(self):
        return Path(FailedPreviews(str(self.root), "active_book").path)

    def run_personas(self, *arguments, broken=(), external=False, text=TEXT):
        """One run in which the previews of the characters in `broken` fail. -> (the characters whose voices were made, the log)"""
        made, log, make = [], io.StringIO(), self.engine.generate_voice_design
        real = elinalise_advanced_personas._save_generated_preview

        def save_preview(root, engine, voice_config, speaker, *values, **options):
            def generate(**fields):
                if speaker in broken:
                    raise RuntimeError("no preview")
                made.append(speaker)
                return make(**fields)
            with patch.object(engine, "generate_voice_design", generate):
                return real(root, engine, voice_config, speaker, *values, **options)
        import generate_personas
        with patch.object(elinalise_advanced_personas, "_save_generated_preview", save_preview), \
                patch.object(generate_personas, "_save_generated_preview", save_preview), \
                patch("external_tts_design.is_external_design_engine", return_value=external), \
                patch.object(elinalise_advanced_personas, "_discover_batch_characters", return_value=[]), \
                patch("builtins.print", lambda *values, **_: log.write(" ".join(map(str, values)) + "\n")), \
                self.assertRaisesRegex(RuntimeError, "Persona generation failed") if broken else contextlib.nullcontext():
            run_main(str(self.root), arguments, engine=self.engine, reply=lambda *_, **__: dict(text))
        return made, log.getvalue()

    def get_run_cards(self):
        """The cards as a run sees them."""
        return FailedPreviews(str(self.root), "active_book").get_voices_without_texts(self.get_cards())

    def get_pending(self):
        """The characters that the page counts as without a voice. The book overview counts the same."""
        rows = self.client.get("/api/voice_config/snapshot").json()["voices"]
        pending = {row["name"] for row in rows if row["persona_pending"]}
        overview = get_book_workspace(str(self.root), {}, voices.get_voice_rows, lambda _path: None)
        self.assertEqual(len(pending), overview["cast"]["pending"])
        return pending


class RetryTests(FailedPreviewCase):
    CARDS = {"BOB": PRESET, "CARA": DESIGNED, "DAN": TRAINED}
    NAMES = ("ALICE", *CARDS)

    def test_a_retry_makes_the_voices_that_failed_and_no_others(self):
        for arguments in MODES:
            for external in (False, True):
                for is_saved_by_page in (False, True):
                    with self.subTest(arguments=arguments, external=external, is_saved_by_page=is_saved_by_page):
                        self.open_cards(self.CARDS, self.NAMES)
                        self.assertEqual({"ALICE", "BOB"}, self.get_pending())
                        self.assertEqual([], self.run_personas(*RETRY, *arguments, broken=self.NAMES, external=external)[0])
                        failed = self.get_cards()
                        self.assertEqual([TEXT["description"]] * 2, [failed[name]["description"] for name in ("ALICE", "BOB")])
                        if is_saved_by_page:
                            self.rewrites = True
                            self.save_page()
                            self.save_page({"BOB": {"voice-select": "Serena"}})  # another preset is no voice either
                            self.rewrites = False
                        self.assertEqual({"ALICE", "BOB"}, self.get_pending())
                        before = self.get_cards()
                        self.finish_lines()
                        self.assertEqual(["ALICE", "BOB"], self.run_personas(*RETRY, *arguments)[0])
                        after = self.get_cards()
                        self.assertEqual(["clone"] * 2, [after[name]["type"] for name in ("ALICE", "BOB")])
                        self.assertEqual("Serena" if is_saved_by_page else "Ryan", after["BOB"]["voice"])
                        self.assertEqual({name: before[name] for name in ("CARA", "DAN")}, {name: after[name] for name in ("CARA", "DAN")})
                        self.assertEqual({"ALICE", "BOB"}, self.get_reset_speakers())
                        self.assertEqual(set(), self.get_pending())
                        self.assertEqual([], self.run_personas(*RETRY, *arguments)[0])
                        self.assertEqual(after, self.get_cards())

    def test_a_retry_gives_the_book_that_a_first_run_would_have_given(self):
        """The names, spellings and links that matter to a run are the same as before the failure."""
        def get_result(*runs):
            self.open_cards(cards, speakers)
            for broken in runs:
                self.run_personas(*RETRY, *arguments, broken=broken)
            saved = self.get_cards()
            for card in saved.values():
                for version in (card, *card.get("candidates", [])):
                    for field in ("ref_audio", "persona_ref", "candidate_id", "saved_at"):
                        version.pop(field, None)
                card.pop("active_candidate", None)
            return saved
        for cards, speakers in (({}, ("PIP", "Pip")), ({"PIP": PRESET, "Pip": PRESET}, ("PIP", "Pip")),
                                ({"Pip.": PRESET}, ("PIP", "Pip")),  # a leftover preset of a spelling without lines
                                ({"PIP": {"alias": "nobody"}}, ("PIP", "TOM")), ({"PIP": {"alias": "PIP"}}, ("PIP",)),
                                ({"TOM": {"alias_of": "PIP"}}, ("PIP", "TOM")), ({"NARRATOR": PRESET}, ("Narrator", "PIP")),
                                ({"PIP": {}, "TOM": None}, ("PIP", "TOM")),
                                ({"PIP": {}, "Pip.": TRAINED}, ("PIP", "TOM"))):  # PIP has its own card, so not the voice of "Pip."
            for arguments in MODES:
                with self.subTest(cards=cards, speakers=speakers, arguments=arguments):
                    expected = get_result(())
                    self.assertTrue(any(card.get("type") == "clone" for card in expected.values()))
                    self.assertEqual(expected, get_result(speakers, ()))

    def test_a_retry_that_fails_again_keeps_the_new_text_and_can_run_again(self):
        self.open_cards(self.CARDS, self.NAMES)
        self.run_personas(*RETRY, broken=self.NAMES)
        self.run_personas(*RETRY, broken=("BOB",), text={**TEXT, "description": "Dry, quick voice."})
        saved = self.get_cards()
        self.assertEqual(("clone", "custom", "Dry, quick voice."), (saved["ALICE"]["type"], saved["BOB"]["type"], saved["BOB"]["description"]))
        self.assertEqual({"BOB"}, self.get_pending())
        self.assertEqual(["BOB"], self.run_personas(*RETRY)[0])

    def test_a_retry_for_one_character_leaves_the_text_of_the_others(self):
        for arguments in MODES:
            for one, other in (("BOB", "ALICE"), ("ALICE", "BOB")):
                with self.subTest(arguments=arguments, one=one):
                    self.open_cards(self.CARDS, self.NAMES)
                    self.run_personas(*RETRY, *arguments, broken=self.NAMES)
                    self.write_cards(dict(sorted(self.get_cards().items())))  # the new card of ALICE is the first
                    before = self.get_cards()
                    self.assertEqual([one], self.run_personas(*RETRY, *arguments, "--speakers", one)[0])
                    after = self.get_cards()
                    self.assertEqual({**before, one: after[one]}, after)
                    self.assertEqual({other}, self.get_pending())
                    if one == "BOB":  # a new card goes last
                        self.assertEqual([*before], [*after])

    def test_a_failure_in_a_run_for_all_characters_or_one_can_be_retried(self):
        voiced = {"CARA": DESIGNED, "DAN": {**TRAINED, **TEXT, "persona_status": "generated"}}  # DAN still has an old text
        for first in ([], ["--speaker", "ALICE"]):
            with self.subTest(first=first):
                self.open_cards({"BOB": PRESET, **voiced}, self.NAMES)
                self.run_personas(*first, broken=self.NAMES)
                self.assertEqual(voiced, {name: self.get_cards()[name] for name in voiced})
                self.assertEqual(["ALICE", "BOB"], self.run_personas(*RETRY)[0])

    def test_a_run_without_that_option_also_takes_the_failed_ones_as_new(self):
        """A failed text is no voice of a person whose other spelling gets one. Two voices would stop the next run."""
        for cards, speakers, second in (({"NARRATOR": PRESET}, ("Narrator", "NARRATOR"), ["--speaker", "Narrator"]),
                                        ({}, ("PIP", "Pip"), ["--speaker", "Pip"]), ({"PIP": PRESET}, ("PIP", "Pip"), [])):
            with self.subTest(cards=cards, second=second):
                results = []
                for broken in ((), speakers):
                    self.open_cards(cards, speakers)
                    if broken:
                        self.run_personas(*RETRY, broken=broken)
                    made = self.run_personas(*second)[0]
                    results.append((made, {name: (card.get("type"), card.get("alias_of")) for name, card in self.get_cards().items()}))
                    self.assertEqual(1, len(made))
                    self.assertEqual([], self.run_personas(*RETRY)[0])
                self.assertEqual(*results)

    def test_a_chosen_line_is_spoken_with_the_failed_description(self):
        self.open_cards({}, ("ALICE",))
        self.run_personas(*RETRY, broken=("ALICE",))
        self.assertEqual(["ALICE"], self.run_personas("--speaker", "ALICE", "--ref-text=" + TEXT["ref_text"], text={})[0])
        saved = self.get_cards()["ALICE"]
        self.assertEqual(("clone", TEXT["description"]), (saved["type"], saved["description"]))
        self.assertEqual(set(), self.get_pending())

    def test_a_resumed_run_is_refused_for_a_person_with_two_voices_as_before(self):
        """A resumed run makes a voice from the text on the card, so the page must refuse it before it starts."""
        self.open_cards({}, ("ALICE", "Alice"))
        self.run_personas(*RETRY, broken=("ALICE", "Alice"))
        [failed] = [name for name, card in self.get_cards().items() if card.get("description")]
        [other] = {"ALICE", "Alice"} - {failed}
        self.write_cards({failed: self.get_cards()[failed], other: TRAINED})
        before = self.get_cards()
        with patch.object(voices, "run_process") as start:
            reply = self.client.post("/api/persona/recover", json={"speaker": failed, "resume": True, "persona_json": json.dumps(TEXT)})
        self.assertEqual(409, reply.status_code, reply.text)
        start.assert_not_called()
        self.assertEqual(before, self.get_cards())
        self.assertIsNone(voices._refuse_split_persona_run(GeneratePersonasRequest(speaker=failed)))  # a new run starts

    def test_a_link_to_a_failed_name_that_has_a_voice_stays(self):
        """PIP has the voice of the card "Pip.", so the link that the LLM proposed for TOM is still saved."""
        for card, links in ((TRAINED, {"TOM": {"alias_of": "PIP", "seed": -1}}), (PRESET, {})):
            with self.subTest(card=card):
                result = run_book(make_case({"Pip.": card}, ("PIP", "TOM"), ["--alias-check"], ["preview"], links={"TOM": "PIP"}))
                self.assertEqual({"Pip.": card, **links}, result["saved"])

    def test_the_lines_are_compared_with_the_card_that_had_the_failed_text(self):
        """The run sees that PIP has the voice of the card "Pip.", but the lines of PIP were made with its own text."""
        self.open_cards({}, ("PIP",))
        self.run_personas(*RETRY, broken=("PIP",))
        self.finish_lines()
        self.write_cards({**self.get_cards(), "Pip.": TRAINED})
        shown = self.get_run_cards()
        self.assertEqual({"Pip.": TRAINED}, shown)
        save_generated_voice_config(str(self.root / "voice_config.json"), {**shown, "PIP": TRAINED}, shown, ["PIP"], {},
                                    book_snapshot=get_book_snapshot(str(self.root)), failed_text_hidden=True)
        self.assertEqual({"Pip.": TRAINED, "PIP": TRAINED}, self.get_cards())
        self.assertEqual({"PIP"}, self.get_reset_speakers())

    def test_a_voice_that_the_user_chose_after_the_failure_stays(self):
        def approve():
            self.request("post", "/api/voices/ALICE/approval", json={"persona_status": "approved"})
        def change(dropped=(), **fields):
            cards = self.get_cards()
            cards["ALICE"] = {**{field: value for field, value in cards["ALICE"].items() if field not in dropped}, **fields}
            self.write_cards(cards)
        for label, choose in (("another description", lambda: self.save_page({"ALICE": {"design-description": "My own words."}})),
                              ("approval", approve), ("another line", lambda: change(ref_text=LINES[0])),
                              ("another type", lambda: change(type="lora", adapter_id="warm_tenor")),
                              ("another type without the text", lambda: change(TEXT, type="lora", adapter_id="warm_tenor")),
                              ("a clip", lambda: change(ref_audio="designed_voices/fern.wav")), ("a link", lambda: change(alias_of="DAN"))):
            with self.subTest(label):
                self.open_cards(self.CARDS, self.NAMES)
                self.run_personas(*RETRY, broken=self.NAMES)
                failed = self.get_cards()["ALICE"]
                choose()
                chosen = self.get_cards()["ALICE"]
                self.assertNotEqual(failed, chosen)
                self.assertEqual(chosen, self.get_run_cards()["ALICE"])
                self.assertEqual({"BOB"}, self.get_pending())
                self.assertEqual(["BOB"], self.run_personas(*RETRY)[0])
                self.assertEqual(chosen, self.get_cards()["ALICE"])

    def test_approving_only_the_voice_keeps_it_on_retry(self):
        self.open_cards({}, ("ALICE", "BOB"))
        self.run_personas(*RETRY, broken=("ALICE", "BOB"))
        self.request("post", "/api/voices/ALICE/approval", json={"voice_status": "approved"})
        self.request("post", "/api/voices/BOB/approval", json={"voice_status": "reviewed"})
        approved = self.get_cards()["ALICE"]
        self.assertEqual("generated", approved["persona_status"])
        self.assertEqual("approved", approved["voice_status"])
        self.assertEqual({"BOB"}, self.get_pending())
        self.assertEqual(["BOB"], self.run_personas(*RETRY)[0])
        self.assertEqual(approved, self.get_cards()["ALICE"])

    def test_pre_approved_bare_preset_stays_pending_and_retries_after_failed_preview(self):
        pre_approved_preset = {**PRESET, "voice_status": "approved"}
        for arguments in MODES:
            with self.subTest(arguments=arguments):
                self.open_cards({"BOB": pre_approved_preset}, ("BOB",))
                self.assertEqual({"BOB"}, self.get_pending())
                self.assertEqual([], self.run_personas(*RETRY, *arguments, broken=("BOB",))[0])
                after_fail = self.get_cards()["BOB"]
                self.assertEqual("approved", after_fail["voice_status"])
                self.assertEqual(TEXT["description"], after_fail["description"])
                self.assertTrue(self.get_record_path().exists())
                record = json.loads(self.get_record_path().read_text())["characters"]["BOB"]
                self.assertIs(True, record.get("pre_approved"))
                self.assertEqual({"BOB"}, self.get_pending())
                # A second failure preserves pre_approved and keeps BOB pending.
                self.run_personas(*RETRY, *arguments, broken=("BOB",), text={**TEXT, "description": "Dry, crisp voice."})
                self.assertEqual({"BOB"}, self.get_pending())
                # A subsequent retry generates BOB's voice and clears the failure record.
                self.assertEqual(["BOB"], self.run_personas(*RETRY, *arguments)[0])
                final = self.get_cards()["BOB"]
                self.assertEqual("clone", final["type"])
                self.assertEqual(set(), self.get_pending())
                self.assertEqual({}, json.loads(self.get_record_path().read_text())["characters"])

    def test_pre_approved_bare_preset_keeps_user_changes_and_rejects_spoofed_record_flag(self):
        pre_approved_preset = {**PRESET, "voice_status": "approved"}
        self.open_cards({"BOB": pre_approved_preset, "ALICE": PRESET}, ("BOB", "ALICE"))
        self.run_personas(*RETRY, broken=("BOB", "ALICE"))
        # Approving the persona (or editing the description) still keeps BOB.
        self.request("post", "/api/voices/BOB/approval", json={"persona_status": "approved"})
        self.assertEqual({"ALICE"}, self.get_pending())

        # Corrupt non-bool pre_approved values cannot override post-failure voice approval.
        self.request("post", "/api/voices/ALICE/approval", json={"voice_status": "approved"})
        self.assertEqual(set(), self.get_pending())
        data = json.loads(self.get_record_path().read_text())
        for spoof in ("true", 1, [True], {"yes": True}):
            with self.subTest(spoof=spoof):
                data["characters"]["ALICE"]["pre_approved"] = spoof
                self.get_record_path().write_text(json.dumps(data))
                self.assertEqual(set(), self.get_pending())

        # An already-voiced approved card (even without ref_audio) never receives pre_approved=True on direct save.
        voiced = {"CARA": {"type": "design", **TEXT, "persona_status": "generated", "voice_status": "approved"}}
        previews = FailedPreviews(str(self.root), "direct_book")
        previews.save(voiced, voiced, ["CARA"])
        self.assertFalse(Path(previews.path).exists())

    def test_a_second_voice_approval_of_a_pre_approved_preset_does_not_end_the_retry(self):
        """The approval gives the same card as the failure, so only "Approve persona" can keep it (#4596)."""
        notice = "The voice was approved before its preview failed: BOB. "
        pre_approved = {**PRESET, "voice_status": "approved"}
        for arguments in MODES:
            for first in ("unreviewed", "rejected", "reviewed"):
                with self.subTest(arguments=arguments, first=first):
                    self.open_cards({"BOB": pre_approved, "ALICE": PRESET}, ("BOB", "ALICE"))
                    log = self.run_personas(*RETRY, *arguments, broken=("BOB", "ALICE"))[1]
                    self.assertEqual(1, log.count(notice), log)
                    self.assertIn('select "Approve persona"', log)
                    failed = self.get_cards()["BOB"]
                    for status in (first, "approved"):
                        self.request("post", "/api/voices/BOB/approval", json={"voice_status": status})
                        self.assertEqual({"BOB", "ALICE"}, self.get_pending())
                    self.assertEqual(failed, self.get_cards()["BOB"])
                    # The same failure again changes no record, and the log still says what to do.
                    record = self.get_record_path().read_bytes()
                    self.assertIn(notice, self.run_personas(*RETRY, *arguments, broken=("BOB", "ALICE"))[1])
                    self.assertEqual(record, self.get_record_path().read_bytes())
                    made, log = self.run_personas(*RETRY, *arguments)
                    self.assertEqual(["ALICE", "BOB"], sorted(made))
                    self.assertNotIn(notice, log)
                    self.assertEqual("clone", self.get_cards()["BOB"]["type"])

    def test_what_the_log_says_about_a_pre_approved_preset_is_true(self):
        notice = "The voice was approved before its preview failed: "
        pre_approved = {**PRESET, "voice_status": "approved"}
        self.open_cards({"BOB": pre_approved}, ("BOB",))
        self.run_personas(*RETRY, broken=("BOB",))
        self.request("post", "/api/voices/BOB/approval", json={"persona_status": "approved"})
        kept = self.get_cards()["BOB"]
        self.assertEqual(set(), self.get_pending())
        self.assertEqual([], self.run_personas(*RETRY)[0])
        self.assertEqual(kept, self.get_cards()["BOB"])
        # No approval came before this failure, so a later one keeps the voice and the log has no such line.
        self.open_cards({"BOB": PRESET}, ("BOB",))
        self.assertNotIn(notice, self.run_personas(*RETRY, broken=("BOB",))[1])
        # A run names only the characters whose previews it could not make.
        self.open_cards({"BOB": pre_approved, "CARA": pre_approved}, ("BOB", "CARA"))
        self.assertIn(notice + "BOB, CARA. ", self.run_personas(*RETRY, broken=("BOB", "CARA"))[1])
        self.assertIn(notice + "BOB. ", self.run_personas(*RETRY, "--speaker", "BOB", broken=("BOB",))[1])
        # Without a record, a next run skips the character. The log must not promise a retry then.
        self.open_cards({"BOB": pre_approved}, ("BOB",))
        with patch.object(elinalise_failed_previews, "atomic_json_write", side_effect=PermissionError(13, "denied")):
            log = self.run_personas(*RETRY, broken=("BOB",))[1]
        self.assertIn("will skip them", log)
        self.assertNotIn(notice, log)

    def test_a_failed_character_whose_card_was_removed_gets_a_voice(self):
        for cards in ({}, {"ALICE": None}):
            with self.subTest(cards=cards):
                self.open_cards({}, ("ALICE",))
                self.run_personas(*RETRY, broken=("ALICE",))
                self.write_cards(cards)
                self.assertEqual({"ALICE"}, self.get_pending())
                self.assertEqual(["ALICE"], self.run_personas(*RETRY)[0])

    def test_a_described_voice_without_a_failure_stays(self):
        """The same card, but no preview failed: the user chose to describe the voice."""
        card = {"type": "design", **TEXT, "persona_status": "generated"}
        self.open_cards({"ALICE": card}, ("ALICE", "BOB"))
        self.assertEqual({"BOB"}, self.get_pending())
        self.assertEqual(["BOB"], self.run_personas(*RETRY)[0])
        self.assertEqual(card, self.get_cards()["ALICE"])

    def test_a_described_voice_whose_new_preview_failed_stays(self):
        """The failure leaves the old description on the card. That is still the voice that the user has."""
        card = {"type": "design", **TEXT, "description": "My own voice.", "persona_status": "generated"}
        for first in (["--speaker", "ALICE"], *MODES):
            with self.subTest(first=first):
                self.open_cards({"ALICE": card}, ("ALICE", "BOB"))
                self.run_personas(*first, broken=("ALICE", "BOB"))
                self.assertEqual({"BOB"}, self.get_pending())
                self.assertEqual(["BOB"], self.run_personas(*RETRY)[0])
                self.assertEqual(card, self.get_cards()["ALICE"])

    def test_a_retry_keeps_what_else_the_user_set_after_the_failure(self):
        styles = [{"from_index": 1, "from_uid": "u1", "character_style": "Hushed"}]
        for arguments in MODES:
            with self.subTest(arguments=arguments):
                self.open_cards(self.CARDS, self.NAMES)
                self.run_personas(*RETRY, *arguments, broken=self.NAMES)
                cards = self.get_cards()
                self.write_cards({**cards, **{name: {**cards[name], "style_timeline": styles} for name in ("ALICE", "BOB")}})
                self.assertEqual(["ALICE", "BOB"], self.run_personas(*RETRY, *arguments)[0])
                saved = self.get_cards()
                self.assertEqual([("clone", styles)] * 2, [(saved[name]["type"], saved[name]["style_timeline"]) for name in ("ALICE", "BOB")])

    def test_a_text_that_the_user_goes_back_to_after_the_voice_was_made_stays(self):
        self.open_cards({}, ("ALICE",))
        self.run_personas(*RETRY, broken=("ALICE",))
        failed = self.get_cards()
        self.run_personas(*RETRY)
        self.write_cards(failed)
        self.assertEqual(set(), self.get_pending())
        self.assertEqual([], self.run_personas(*RETRY)[0])

    def test_a_run_that_resumes_from_the_saved_text_still_has_it(self):
        self.open_cards({}, ("ALICE",))
        self.run_personas(*RETRY, broken=("ALICE",))
        self.assertEqual([], self.run_personas(*RETRY, "--recovered-speaker", "ALICE", text={})[0])  # as before: it has a text
        self.assertEqual(["ALICE"], self.run_personas("--speaker", "ALICE", "--recovered-speaker", "ALICE", text={})[0])
        self.assertEqual(TEXT["description"], self.get_cards()["ALICE"]["description"])


class RecordTests(FailedPreviewCase):
    def test_hiding_failed_text_without_a_snapshot_preserves_saved_cards(self):
        self.open_cards({}, ("ALICE", "BOB"))
        self.run_personas("--speaker", "ALICE", broken=("ALICE",))
        before = self.get_cards()
        record = self.get_record_path().read_bytes()
        expected = {**before, "BOB": TRAINED}
        saved = save_generated_voice_config(str(self.root / "voice_config.json"), {"BOB": TRAINED}, before,
                                            ["ALICE", "BOB"], {}, book_snapshot=None, failed_text_hidden=True)
        self.assertEqual(expected, saved)
        self.assertEqual(expected, self.get_cards())
        self.assertEqual(record, self.get_record_path().read_bytes())

    def test_a_failed_preview_copy_without_text_writes_no_record(self):
        self.open_cards({}, ("ALICE",))
        with patch.object(elinalise_advanced_personas.shutil, "copy2", side_effect=OSError("storage full")) as copy, \
                self.assertRaisesRegex(RuntimeError, "Persona generation failed"):
            self.run_personas("--advanced")
        copy.assert_called_once()
        self.assertEqual({"persona_ref"}, self.get_cards()["ALICE"].keys())
        self.assertEqual({"ALICE"}, self.get_pending())
        self.assertFalse(self.get_record_path().exists())

    def test_a_damaged_record_hides_no_voice(self):
        self.open_cards({"BOB": {"type": "design", **TEXT, "persona_status": "approved"}}, ("ALICE", "BOB"))
        self.run_personas(*RETRY, broken=("ALICE",))
        path = self.get_record_path()
        self.assertEqual(["ALICE"], [*json.loads(path.read_text())["characters"]])
        for damaged in ("{broken", "[]", "null", '{"characters": []}', '{"characters": {"ALICE": null, "BOB": null}}',
                        '{"characters": {"ALICE": 5}}', '{"characters": {"ALICE": {}, "BOB": {"text": null}}}', "[" * 5000 + "]" * 5000):
            with self.subTest(damaged[:40]):
                path.write_text(damaged)
                self.assertEqual(set(), self.get_pending())
                self.assertEqual([], self.run_personas(*RETRY)[0])

    def test_a_save_puts_back_the_failed_texts_only(self):
        self.open_cards({"BOB": {}, "CARA": PRESET}, ("ALICE", "BOB", "CARA"))
        self.run_personas("--speaker", "ALICE", broken=("ALICE",))
        saved = self.get_cards()
        record = FailedPreviews(str(self.root), "active_book")
        self.assertEqual({"BOB": {}, "CARA": PRESET}, record.get_voices_without_texts(saved))
        self.assertEqual({"ALICE": saved["ALICE"], "CARA": PRESET}, record.get_voices_with_texts(saved, {"CARA": PRESET}, ()))  # the run removed BOB

    def test_a_record_that_cannot_be_saved_does_not_stop_the_run(self):
        self.open_cards({}, ("ALICE",))
        with patch.object(elinalise_failed_previews, "atomic_json_write", side_effect=PermissionError(13, "denied", str(self.root))):
            log = self.run_personas(*RETRY, broken=("ALICE",))[1]
        self.assertEqual(TEXT["description"], self.get_cards()["ALICE"]["description"])
        self.assertIn("Warning: the failed voice previews could not be recorded, so a run for only the characters without a voice yet will skip them", log)
        self.assertNotIn(str(self.root), log)

    def test_a_run_without_a_failure_writes_no_record(self):
        self.open_cards({}, ("ALICE",))
        self.run_personas(*RETRY)
        self.assertFalse(self.get_record_path().exists())
        get_rows = Mock()
        rows = FailedPreviews(str(self.root), "active_book").get_marked_rows(get_rows, [], self.get_cards())
        self.assertIs(get_rows.return_value, rows)  # the page makes its rows only once
        get_rows.assert_called_once()

    def test_each_book_has_its_own_record(self):
        self.open_cards({}, ("ALICE",))
        self.run_personas(*RETRY, broken=("ALICE",))
        (self.root / "state.json").write_text(json.dumps({"active_book_id": "another book"}))
        self.assertEqual(set(), self.get_pending())


class PersonaPartTests(FailedPreviewCase):
    """The three separate parts of an advanced run (#4307) also cover the characters whose previews failed."""

    def test_the_parts_make_the_failed_voices_and_the_first_two_change_no_card(self):
        def fail(description, sample_text):
            raise RuntimeError("no preview")
        with tempfile.TemporaryDirectory() as folder:
            book = PersonaBook(folder, {"CARL": TRAINED, "NARRATOR": TRAINED})
            self.assertEqual(1, book.run(None, "--new-only", design=fail)[0])
            failed = book.get_voices()
            self.assertEqual(("design", TRAINED), (failed["BETH"]["type"], failed["CARL"]))
            self.assertNotIn("ARTHUR", failed)  # the failed voice of a state leaves no text
            for stage in ("personas", "descriptions"):
                code, log = book.run(stage, "--new-only")
                self.assertEqual(0, code, log)
                self.assertEqual(failed, book.get_voices())
            book.clear_calls()
            code, log = book.run("voices", "--new-only")
            self.assertEqual(0, code, log)
            saved = book.get_voices()
            self.assertEqual((3, "clone", "clone", TRAINED), (len(book.voice_calls), saved["ARTHUR"]["type"], saved["BETH"]["type"], saved["CARL"]))
            self.assertEqual(2, len(saved["ARTHUR"]["versions"]))
            book.clear_calls()
            self.assertEqual(0, book.run("voices", "--new-only")[0])
            self.assertEqual((saved, []), (book.get_voices(), book.voice_calls))

    def test_the_voices_of_two_ages_replace_the_failed_text(self):
        """The failed run made one voice for ARTHUR, and the advanced run makes one for each age."""
        with tempfile.TemporaryDirectory() as folder:
            book = PersonaBook(folder, {"BETH": TRAINED, "CARL": TRAINED, "NARRATOR": TRAINED})
            text = {"description": "An old text.", "ref_text": book.script[1]["text"]}
            with self.assertRaisesRegex(RuntimeError, "Persona generation failed for: ARTHUR"):
                run_main(folder, RETRY, engine=Mock(generate_voice_design=Mock(side_effect=RuntimeError("no preview"))),
                         reply=lambda *_, **__: text)
            self.assertEqual("An old text.", book.get_voices()["ARTHUR"]["description"])
            self.assertEqual(0, book.run(None, "--new-only")[0])
            self.assertEqual(2, len(book.get_voices()["ARTHUR"]["versions"]))
            self.assertNotIn("An old text.", json.dumps(book.get_voices()))

    def test_the_page_asks_for_a_description_of_a_failed_character_first(self):
        self.open_cards({"BOB": TRAINED}, ("ALICE", "BOB"))
        self.run_personas(*RETRY, broken=("ALICE",))
        request = GeneratePersonasRequest(advanced=True, new_only=True, stage="voices")
        with self.assertRaises(AppError) as refusal, \
                patch.object(rudeus_voice_common, "get_run_targets", wraps=rudeus_voice_common.get_run_targets) as get_targets:
            voices._refuse_split_persona_run(request)
        self.assertEqual({"BOB": TRAINED}, get_targets.call_args.args[2])  # the cards as the run sees them
        self.assertEqual("error.voice.persona_part_needs_descriptions", refusal.exception.message_key)

    def test_a_failed_text_is_no_second_voice_of_a_person(self):
        for failures in (1, 2):
            with self.subTest(failures=failures):
                self.open_cards({}, ("ALICE", "Alice", "BOB"))
                for _ in range(failures):
                    self.run_personas(*RETRY, broken=("ALICE", "BOB"))
                self.write_cards({**self.get_cards(), "Alice": DESIGNED})  # the user gives the other spelling a voice
                self.assertEqual({"BOB"}, self.get_pending())
                self.assertIsNone(voices._refuse_split_persona_run(GeneratePersonasRequest(new_only=True)))
                self.assertEqual(["BOB"], self.run_personas(*RETRY)[0])


if __name__ == "__main__":
    import unittest
    unittest.main()
