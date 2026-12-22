"""Saved voice candidates never lose the voice a card holds (#1297), and list
newest first (#1300)."""
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException

import generate_personas
import routers.voices as voices_module
from tests.test_voice_design_text_range import FakeEngine
import tts
import voice_candidates
from voice_candidates import get_entry_using_candidate, get_entry_with_current_candidate, get_voice_candidate

DESIGNED = {"type": "clone", "ref_audio": "designed_voices/persona/new/preview.wav",
            "ref_text": "Bring the second lantern.", "description": "Bright, quick voice.",
            "character_style": "Bright, quick voice.", "seed": 7}
OLD = {"type": "clone", "ref_audio": "designed_voices/persona/old/preview.wav",
       "ref_text": "Okay then.", "description": "Bright, quick voice.",
       "character_style": "Bright, quick voice.", "seed": 7}


class CurrentCandidateTests(unittest.TestCase):
    def test_the_current_voice_is_added_once_and_made_active(self):
        entry = {**DESIGNED, "persona_status": "approved", "ready": True}
        once = get_entry_with_current_candidate(entry)
        twice = get_entry_with_current_candidate(once)
        [candidate] = twice["candidates"]
        self.assertEqual(candidate["ref_audio"], DESIGNED["ref_audio"])
        self.assertEqual(twice["active_candidate"], candidate["candidate_id"])
        self.assertNotIn("ready", candidate)  # character fields stay off candidates
        self.assertNotIn("candidates", entry)  # the input is not changed

    def test_resaving_keeps_the_original_place_in_the_list(self):
        old = get_voice_candidate(OLD)
        entry = {**DESIGNED, "candidates": [old, get_voice_candidate(DESIGNED)]}
        updated = get_entry_with_current_candidate(entry)
        self.assertEqual([c["candidate_id"] for c in updated["candidates"]],
                         [c["candidate_id"] for c in entry["candidates"]])

    def test_the_save_time_is_recorded_once_and_is_not_part_of_the_voice(self):
        first = datetime(2026, 10, 17, 23, 52, 43, tzinfo=timezone.utc)
        later = datetime(2026, 10, 18, 1, 0, 0, tzinfo=timezone.utc)
        once = get_entry_with_current_candidate(DESIGNED, now=first)
        again = get_entry_with_current_candidate(once, now=later)
        [candidate] = again["candidates"]
        self.assertEqual(candidate["saved_at"], "2026-10-17T23:52:43Z")
        self.assertEqual(candidate["candidate_id"], get_voice_candidate(DESIGNED)["candidate_id"])

    def test_a_voice_saved_under_another_id_is_not_saved_twice(self):
        lora = {"type": "lora", "adapter_path": "lora_models/warm_tenor", "seed": 3}
        entry = {**lora, "candidates": [{**lora, "candidate_id": "warm_tenor", "rank": 1}]}
        updated = get_entry_with_current_candidate(entry)
        self.assertEqual([c["candidate_id"] for c in updated["candidates"]], ["warm_tenor"])
        self.assertEqual(updated["active_candidate"], "warm_tenor")

    def test_a_seedless_candidate_is_the_same_voice_whatever_the_current_seed(self):
        for current_seed in (3, -1):
            with self.subTest(seed=current_seed):
                entry = {"type": "lora", "adapter_path": "lora_models/warm_tenor",
                         "seed": current_seed,
                         "candidates": [{"type": "lora",
                                         "adapter_path": "lora_models/warm_tenor",
                                         "candidate_id": "warm_tenor", "rank": 1}]}
                updated = get_entry_with_current_candidate(entry)
                self.assertEqual([c["candidate_id"] for c in updated["candidates"]],
                                 ["warm_tenor"])
                self.assertEqual(updated["active_candidate"], "warm_tenor")

    def test_a_saved_seed_is_part_of_the_voice(self):
        entry = {"type": "lora", "adapter_path": "lora_models/warm_tenor", "seed": 5,
                 "candidates": [{"type": "lora", "adapter_path": "lora_models/warm_tenor",
                                 "seed": 3, "candidate_id": "warm_tenor", "rank": 1}]}
        updated = get_entry_with_current_candidate(entry)
        self.assertEqual(len(updated["candidates"]), 2)
        self.assertEqual(updated["candidates"][0]["candidate_id"], "warm_tenor")
        self.assertEqual(updated["active_candidate"], updated["candidates"][1]["candidate_id"])
        self.assertNotEqual(updated["active_candidate"], "warm_tenor")

    def test_each_saved_voice_has_its_own_id(self):
        """A cast writes a seed into a saved voice, which keeps its id (#3673)."""
        voice = {"type": "lora", "adapter_id": "alto"}
        first = get_voice_candidate(voice)["candidate_id"]
        entry = {**voice, "candidates": [{**voice, "candidate_id": first, "seed": 5}]}
        for _ in range(2):
            entry = get_entry_with_current_candidate({**entry, "seed": -1})
            self.assertEqual([(first, 5), (first + "-2", -1)], [(item["candidate_id"], item["seed"]) for item in entry["candidates"]])
            self.assertEqual(first + "-2", entry["active_candidate"])
        taken = [{"candidate_id": name, "seed": 5, **voice} for name in (first, first + "-2")]
        self.assertEqual(first + "-3", get_entry_with_current_candidate({**voice, "seed": -1, "candidates": taken})["active_candidate"])

    def test_a_seedless_candidate_with_another_adapter_is_another_voice(self):
        entry = {"type": "lora", "adapter_path": "lora_models/cool_baritone", "seed": 3,
                 "candidates": [{"type": "lora", "adapter_path": "lora_models/warm_tenor",
                                 "candidate_id": "warm_tenor", "rank": 1}]}
        updated = get_entry_with_current_candidate(entry)
        self.assertEqual(len(updated["candidates"]), 2)
        self.assertEqual(updated["candidates"][0]["candidate_id"], "warm_tenor")
        self.assertEqual(updated["active_candidate"], updated["candidates"][1]["candidate_id"])
        self.assertNotEqual(updated["active_candidate"], "warm_tenor")

    def test_using_a_candidate_installs_exactly_its_voice(self):
        lora = {"candidate_id": "warm_tenor", "type": "lora", "adapter_path": "lora_models/warm_tenor",
                "rank": 1, "favorite": True}
        card = {**OLD, "ready": True, "persona_state": "teen", "description": "Teen voice."}
        used = get_entry_using_candidate(card, lora, kept={"description", "persona_state"})
        self.assertEqual(used["type"], "lora")
        for leftover in ("ref_audio", "ref_text", "character_style"):
            self.assertNotIn(leftover, used)  # nothing left from the clone voice
        self.assertEqual(used["seed"], OLD["seed"])  # the character's seed survives
        self.assertEqual((used["description"], used["persona_state"], used["ready"]),
                         ("Teen voice.", "teen", True))  # protected and character fields stay
        self.assertNotIn("rank", used)
        self.assertEqual(used["active_candidate"], "warm_tenor")

    def test_an_entry_without_a_voice_adds_nothing(self):
        entry = {"type": "custom"}
        self.assertEqual(get_entry_with_current_candidate(entry), entry)


MISSING = object()


def get_with(entry, /, **fields):
    """`entry` with these fields; MISSING takes one away."""
    return {key: value for key, value in {**entry, **fields}.items() if value is not MISSING}


class SameVoiceTests(unittest.TestCase):
    """#3658: the page save rewrites a card. Forms the renderer reads alike are one voice, unless
    "Use" refuses one of them. No others are."""
    CUSTOM = {"type": "custom", "voice": "Serena", "description": "Bright, quick voice."}
    LORA = {"type": "lora", "adapter_id": "warm", "adapter_path": "lora_models/warm", "seed": 7}
    CROWD = {"type": "ensemble", "members": ["CARA", "BOB"], "seed": 7}

    def check(self, same, saved, card, same_id=None):
        """The comparison, the id and the trace give one answer, and the saved copy is not rewritten.
        `same_id` is for a field the comparison leaves out and the id does not."""
        with self.subTest(saved=saved, card=card):
            candidate = {**saved, "candidate_id": "saved"}
            updated = get_entry_with_current_candidate({**card, "candidates": [candidate]})
            self.assertEqual(candidate, updated["candidates"][0])
            self.assertEqual(1 if same else 2, len(updated["candidates"]))
            self.assertEqual(same, updated["active_candidate"] == "saved")
            self.assertEqual(same, not voice_candidates._get_diff_keys(candidate, card))
            self.assertEqual(same if same_id is None else same_id,
                             get_voice_candidate(saved)["candidate_id"] == get_voice_candidate(card)["candidate_id"])

    def test_seeds_are_compared_as_the_renderer_reads_them(self):
        def get_rendered(seed):
            return tts.get_custom_voice_request({"A": get_with(self.CUSTOM, seed=seed)}, "A", "").seed
        for saved, card in ((7, "7"), ("7", 7), ("007", 7), (0, "0"), (0, "-0"), (-1, "-1"), ("-1", MISSING), (-1, MISSING),
                            (4294967295, "4294967295")):
            self.assertEqual(get_rendered(saved), get_rendered(card))
            self.check(True, get_with(self.CUSTOM, seed=saved), get_with(self.CUSTOM, seed=card))
        for saved, card in ((7, "8"), (7, "-1"), (-1, "7"), (0, "-1"), ("-2", -1), (7, MISSING),
                            (5, 5 + 2 ** 32), (-1, 4294967295)):
            self.assertNotEqual(get_rendered(saved), get_rendered(card))
            self.check(False, get_with(self.CUSTOM, seed=saved), get_with(self.CUSTOM, seed=card))

    def test_a_copy_that_use_refuses_never_stands_in_for_a_usable_one(self):
        """It would leave the user no way back to the voice on the card."""
        def is_refused(voice):
            """What the route says to "Use" on a saved copy of `voice` while another voice is on the card."""
            card = {**OLD, "seed": 5}
            try:
                voices_module._validate_candidate_use("ALICE", card, get_entry_using_candidate(card, {**voice, "candidate_id": "saved"}))
            except HTTPException:
                return True
            return False
        def get_rendered(voice):
            """The seed and the members that tts.py reads, or no seed when it refuses this one."""
            try:
                seed = tts.get_custom_voice_request({"A": {**self.CUSTOM, "seed": voice["seed"]}}, "A", "").seed
            except (TypeError, ValueError, OverflowError):
                seed = None
            return seed, sorted(tts.get_ensemble_member_names(voice))
        voices = []
        for number, (field, usable, refused) in enumerate((
                # Each row is one voice: the forms of a value that "Use" takes, and those it refuses.
                ("seed", (7, "7", "007"), (" 7 ", "+7", 7.0, 7.9)), ("seed", (1,), (True,)), ("seed", (10,), ("1_0",)),
                ("seed", (0,), (False,)), ("seed", (-1,), ()), ("seed", ("9" * 5000,), ()),  # too long a number for int()
                *(("seed", (), (seed,)) for seed in (None, "", "abc", "true", "7.0", [7], float("inf"), float("nan"))),
                ("members", (["BOB"], {"BOB": 1}), (["BOB", None], ["BOB", 5])), ("members", ([],), ([None],)),
                ("members", (["BOB", ""],), ()))):
            voices += [(number, set(), {**self.CROWD, field: value}) for value in usable]
            voices += [(number, {field}, {**self.CROWD, field: value}) for value in refused]
        for _, refused, voice in voices:
            self.assertEqual((bool(refused), refused), (is_refused(voice), voice_candidates.get_refused_fields(voice)), voice)
            try:
                get_entry_with_current_candidate({**voice, "candidates": [{**self.CROWD, "candidate_id": "saved"}]})
            except (TypeError, ValueError, OverflowError) as error:
                self.fail(f"the user could not replace the voice on this card: {error!r}")
        for number, refused, saved in voices:
            for card_number, card_refused, card in voices:
                alike = number == card_number
                if alike:
                    self.assertEqual(get_rendered(saved), get_rendered(card))
                self.check(alike and not (refused and not card_refused), saved, card, same_id=alike and refused == card_refused)
        self.check(False, {**self.CROWD, "seed": None}, get_with(self.CROWD, seed=MISSING))
        self.check(False, {**OLD, "members": ["BOB", None]}, OLD)  # left on the card by an earlier voice

    def test_empty_null_and_missing_text_are_one_voice(self):
        def get_rendered(voice):
            """What the engine takes from the text fields, for the type of voice that uses each one."""
            return (tts.voice_is_set(voice), tts.active_character_style(voice), tts.anchored_instruct(voice, ""),
                    tts.get_lora_served_instruct(voice, "Whisper."), tts.get_lora_voice_request(voice, ""),
                    (voice.get("description") or "").strip(), bool(voice.get("ref_audio") and voice.get("ref_text")))
        # Written out, so a name that leaves BLANK_WHEN_ABSENT fails here.
        for field in ("voice_presentation", "character_style", "default_style", "description",
                      "ref_text", "ref_audio", "adapter_id", "adapter_path"):
            full = next(voice for voice in (OLD, {**self.LORA, "voice_presentation": "Feminine.", "default_style": "Calm."})
                        if field in voice)
            forms = [get_with(full, **{field: value}) for value in (MISSING, None, "")]
            for saved in forms:
                for card in forms:
                    self.assertEqual(get_rendered(saved), get_rendered(card))
                    self.check(True, saved, card)
                self.check(False, full, saved)
                self.check(False, saved, full)

    def test_other_fields_are_compared_as_written(self):
        names = [tts.get_custom_voice_request({"A": get_with(self.CUSTOM, voice=name)}, "A", "").voice
                 for name in (MISSING, "", None, "Aiden")]
        self.assertEqual(["Ryan", "", None, "Aiden"], names)  # an empty preset name is not a missing one
        for saved, card in (
                (get_with(self.CUSTOM, voice=MISSING), {**self.CUSTOM, "voice": "Aiden"}),
                (get_with(self.CUSTOM, voice=MISSING), {**self.CUSTOM, "voice": ""}),
                (get_with(self.CUSTOM, voice=MISSING), {**self.CUSTOM, "voice": None}),
                (OLD, {**OLD, "ref_audio": OLD["ref_audio"].replace("/", "\\")}),
                ({**OLD, "ref_text": "Okay.\nThen."}, {**OLD, "ref_text": "Okay.Then."}),
                ({**OLD, "ref_text": "Okay.\nThen."}, {**OLD, "ref_text": "Okay. Then."}),
                (OLD, {**OLD, "gender": "female"}),
                (OLD, {**OLD, "gender": ""}),
                (self.LORA, {**self.LORA, "type": "builtin_lora"}),
                (self.LORA, {**self.LORA, "adapter_generation_sha256": ""}),
                (self.LORA, {**self.LORA, "adapter_generation_sha256": "a" * 64}),
                (get_with(self.LORA, type=MISSING, description="Low."), {**self.LORA, "description": "Low."})):
            self.check(False, saved, card)
            self.check(False, card, saved)

    def test_a_missing_type_is_a_custom_voice(self):
        for kind in (MISSING, None, ""):
            untyped = get_with(self.CUSTOM, type=kind)
            self.assertEqual("custom", tts.voice_category(untyped))
            self.check(True, untyped, self.CUSTOM)
            self.check(True, self.CUSTOM, untyped)

    def test_ensemble_members_are_compared_in_any_order(self):
        self.check(True, self.CROWD, {**self.CROWD, "members": ["BOB", "CARA"]})
        for members in (["BOB"], ["BOB", "DAN"], ["BOB", "CARA", "CARA"], [], MISSING):
            self.check(False, self.CROWD, get_with(self.CROWD, members=members))

    def test_a_field_the_type_does_not_use_may_be_gone_from_the_card(self):
        """Saving a character state drops what an earlier type of voice left on it."""
        left_over = {"voice": "Serena", "members": ["BOB"], "ref_audio": "a.wav", "ref_text": "Okay then.",
                     "adapter_id": "warm", "adapter_path": "lora_models/warm"}
        voices = {"clone": OLD, "custom": self.CUSTOM, "lora": self.LORA, "builtin_lora": {**self.LORA, "type": "builtin_lora"},
                  "ensemble": self.CROWD, "design": {"type": "design", "description": "Bright, quick voice."},
                  "unknown": {**self.CUSTOM, "type": "unknown"}}  # rendered as a custom voice
        for voice in voices.values():
            for field, value in left_over.items():
                if field in voice:  # its own field: another voice without it
                    self.check(False, voice, get_with(voice, **{field: MISSING}))
                else:
                    self.check(True, {**voice, field: value}, voice, same_id=False)
                    self.check(False, voice, {**voice, field: value})  # the card may hold the only copy
                    self.check(False, {**voice, field: value}, {**voice, field: ["other"]})
        pinned = {**OLD, "adapter_generation_sha256": "a" * 64}
        self.check(False, pinned, OLD)  # the page save keeps a pin

    def test_a_state_keeps_its_own_description_and_gender(self):
        self.assertEqual(voice_candidates.KEPT_BY_STATE,  # what "Use" leaves alone and a voice can carry
                         set(voice_candidates.get_voice_fields(dict.fromkeys(voices_module._get_candidate_kept_fields("v1", OLD, self.LORA)))))
        own = {"description": "Teen voice.", "gender": "male"}
        state = {"persona_state": {"version_id": "state_1"}, "age_group": "teen"}
        for voice in (self.LORA, OLD, self.CUSTOM, {**self.LORA, "description": "Warm.", "gender": "female"}):
            self.check(True, voice, {**voice, **own, **state}, same_id=False)
            self.check(False, voice, {**voice, **own})  # a main card takes both from the candidate
            for field in ("character_style", "default_style", "voice_presentation", "ref_text", "seed", "adapter_generation_sha256"):
                self.check(False, {"seed": 7, **voice}, {"seed": 7, **voice, **own, **state, field: "9"})
        design = {"type": "design", "description": "Bright, quick voice."}  # rendered from its description
        self.check(True, design, {**design, "gender": "male", **state}, same_id=False)
        self.check(False, design, {**design, **own, **state})

    def test_the_copy_the_card_names_stays_active(self):
        """A book saved before #3658 can hold one voice twice."""
        copies = [{**OLD, "candidate_id": "number"}, {**OLD, "seed": "7", "candidate_id": "text"},
                  {**DESIGNED, "candidate_id": "other"}]
        for active, expected in (("text", "text"), ("number", "number"), ("other", "number"), (None, "number")):
            for seed in (7, "7"):
                with self.subTest(active=active, seed=seed):
                    updated = get_entry_with_current_candidate(
                        {**OLD, "seed": seed, "candidates": copies, "active_candidate": active})
                    self.assertEqual((copies, expected), (updated["candidates"], updated["active_candidate"]))


class UseKeepsTheReplacedVoiceTests(unittest.TestCase):
    """#1297: Design, then press "Use" on an older candidate."""

    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Path(folder.name, "voices.json")
        script = Path(folder.name, "script.json")
        script.write_text(json.dumps([{"speaker": "ALICE", "text": "Okay then."}]))
        for field, path in (("SCRIPT_PATH", script), ("VOICE_CONFIG_PATH", self.config)):
            patcher = patch.object(voices_module, field, str(path))
            patcher.start()
            self.addCleanup(patcher.stop)
        api = FastAPI()
        api.include_router(voices_module.router)
        self.client = TestClient(api)
        self.addCleanup(self.client.close)

    def use(self, candidate_id):
        response = self.client.post(f"/api/voices/ALICE/candidates/{candidate_id}/select")
        self.assertEqual(200, response.status_code, response.text)
        return json.loads(self.config.read_text())["ALICE"]

    def test_the_designed_voice_survives_using_an_older_candidate(self):
        # The state #1284 left behind: the designed voice is current, only the
        # replaced voice is a candidate.
        old = get_voice_candidate(OLD)
        self.config.write_text(json.dumps({"ALICE": {**DESIGNED, "candidates": [old]}}))
        after_use = self.use(old["candidate_id"])
        self.assertEqual(after_use["ref_audio"], OLD["ref_audio"])
        designed_id = get_voice_candidate(DESIGNED)["candidate_id"]
        self.assertIn(designed_id, [c["candidate_id"] for c in after_use["candidates"]])
        restored = self.use(designed_id)
        self.assertEqual((restored["ref_audio"], restored["ref_text"]),
                         (DESIGNED["ref_audio"], DESIGNED["ref_text"]))
        self.assertEqual(restored["active_candidate"], designed_id)

    def test_use_keeps_candidate_bookkeeping_off_the_card_and_adds_no_duplicates(self):
        lora = {"type": "lora", "adapter_path": "lora_models/warm_tenor", "seed": 3}
        ranked = {**lora, "candidate_id": "warm_tenor", "rank": 1, "favorite": True,
                  "saved_at": "2026-10-17T23:52:43Z"}
        old = get_voice_candidate(OLD)
        self.config.write_text(json.dumps({"ALICE": {**OLD, "candidates": [old, ranked]}}))
        on_lora = self.use("warm_tenor")
        for field in ("rank", "favorite", "saved_at", "candidate_id"):
            self.assertNotIn(field, on_lora)
        back = self.use(old["candidate_id"])
        self.assertEqual(sorted(c["candidate_id"] for c in back["candidates"]),
                         sorted([old["candidate_id"], "warm_tenor"]))


class CandidateBoundaryTests(unittest.TestCase):
    """#1799: candidates carry a voice, never character control fields, and
    their consumed values are validated like any other voice save."""
    setUp = UseKeepsTheReplacedVoiceTests.setUp
    use = UseKeepsTheReplacedVoiceTests.use
    LORA = {"type": "lora", "adapter_id": "warm", "adapter_path": "lora_models/warm"}
    CONTROL = {"alias_of": "BOB", "alias": "BOB", "versions": {"v": {"type": "lora", "adapter_id": "evil"}},
               "active_version": "v", "version_timeline": [{"from_index": 0, "version_id": "v"}]}
    MALFORMED = {"seed": True, "adapter_generation_sha256": "MALFORMED"}

    def add(self, config, candidate_id="c1"):
        return self.client.post("/api/voices/ALICE/candidates",
                                json={"candidate_id": candidate_id, "config": config})

    def test_add_refuses_control_fields_and_malformed_values(self):
        self.config.write_text(json.dumps({"ALICE": {**OLD}}))
        before = self.config.read_bytes()
        cases = {f"control {key}": {**self.LORA, key: value} for key, value in self.CONTROL.items()}
        cases.update({f"malformed {key}": {**self.LORA, key: value} for key, value in self.MALFORMED.items()})
        cases["malformed description"] = {"type": "design", "description": 123}
        for label, config in cases.items():
            with self.subTest(label):
                response = self.add(config)
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual(before, self.config.read_bytes())
        clean = self.add({**self.LORA, "seed": 5, "rank": 2, "favorite": True})
        self.assertEqual(200, clean.status_code, clean.text)
        [saved] = json.loads(self.config.read_text())["ALICE"]["candidates"]
        self.assertEqual((2, True), (saved["rank"], saved["favorite"]))
        on_clean = self.use("c1")
        self.assertEqual(("warm", "5"), (on_clean["adapter_id"], str(on_clean["seed"])))

    def test_select_never_installs_stored_control_fields(self):
        import tts
        legacy = {**self.LORA, **self.CONTROL, "candidate_id": "legacy"}
        self.config.write_text(json.dumps({"ALICE": {**OLD, "candidates": [legacy]}}))
        card = self.use("legacy")
        for key in self.CONTROL:
            self.assertNotIn(key, card, key)
        saved = json.loads(self.config.read_text())
        self.assertEqual("ALICE", tts.get_resolved_speaker("ALICE", saved))
        self.assertEqual("warm", tts.voice_config_for_chunk(saved, "ALICE", 0)["ALICE"]["adapter_id"])

    def test_select_refuses_a_stored_malformed_value(self):
        for key, value in {**self.MALFORMED, "description": 123}.items():
            with self.subTest(key):
                stored = ({"type": "design", "description": 123} if key == "description"
                          else {**self.LORA, key: value})
                self.config.write_text(json.dumps({"ALICE": {**OLD, "candidates": [{**stored, "candidate_id": "bad"}]}}))
                before = self.config.read_bytes()
                response = self.client.post("/api/voices/ALICE/candidates/bad/select")
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual(before, self.config.read_bytes())


class GeneratedVoicesAreSavedTests(unittest.TestCase):
    def test_a_generated_persona_voice_is_a_saved_active_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            voice_config = {"ALICE": {"type": "custom"}}
            saved = generate_personas._save_generated_preview(
                tmp, FakeEngine(tmp), voice_config, "ALICE", "Bright, quick voice.", "Okay then.",
                book_id="book")
            self.assertTrue(saved)
            entry = voice_config["ALICE"]
        [candidate] = entry["candidates"]
        self.assertEqual(candidate["ref_audio"], entry["ref_audio"])
        self.assertEqual(entry["active_candidate"], candidate["candidate_id"])

    def test_designing_keeps_both_voices_and_makes_the_new_one_active(self):
        lines = ["Okay then.", "Bring the second lantern."]
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_personas.design_from_chosen_line(
                {"ALICE": copy.deepcopy(OLD)}, "ALICE", "Bring the second lantern.", lines,
                FakeEngine(tmp), tmp, book_id="book")
        entry = result["ALICE"]
        ids = [c["candidate_id"] for c in entry["candidates"]]
        self.assertEqual(ids[0], get_voice_candidate(OLD)["candidate_id"])  # replaced voice first
        self.assertEqual(len(ids), 2)
        self.assertEqual(entry["active_candidate"], ids[1])  # the new voice, active
        self.assertEqual(entry["candidates"][1]["ref_audio"], entry["ref_audio"])


class NewestFirstListTests(unittest.TestCase):
    """#1300, through the real app-core.js functions in node."""

    def test_newest_first_with_ranked_runs_in_rank_order_and_in_use_marked(self):
        core = Path(__file__).resolve().parent.parent / "static/js/app-core.js"
        code = r'''const fs=require('fs'),vm=require('vm'),assert=require('assert');
const s=fs.readFileSync(process.argv[1],'utf8');
const c={window:{},escapeHtml:x=>String(x),getInlineStringArgument:x=>JSON.stringify(x),getLocalAudioUrl:p=>'/'+p,getLoraModelsById:()=>new Map()};vm.createContext(c),c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]]));
const start=s.indexOf('function getVoiceCandidateMarkup(');
vm.runInContext(s.slice(start,s.indexOf('function getLibraryVoiceReference(')),c);
const saved=[{candidate_id:'design-old'},{candidate_id:'lora-a',rank:1},{candidate_id:'lora-b',rank:2},
             {candidate_id:'lora-c',rank:1},{candidate_id:'design-new'}];
const order=c.getCandidatesNewestFirst(saved).map(x=>x.candidate_id);
assert.strictEqual(JSON.stringify(order),JSON.stringify(['design-new','lora-c','lora-a','lora-b','design-old']));
const html=c.getVoiceCandidateMarkup(saved,'design-new');
assert(html.indexOf('design-new')<html.indexOf('design-old'),'newest is listed first');
assert.strictEqual((html.match(/>In use</g)||[]).length,1,'exactly one In use');
assert(/is in use">In use</.test(html));
assert(!/selectVoiceCandidate\(this, "design-new"\)/.test(html),'the active voice has no Use button');
assert(/selectVoiceCandidate\(this, "design-old"\)/.test(html));
const stamped={candidate_id:'design-9f312197a74e',saved_at:'2026-10-17T23:55:37Z'};
assert.strictEqual(c.getCandidateLabel(stamped),'design-20261017-235537');
assert.strictEqual(c.getCandidateLabel({candidate_id:'design-01d13709db0f'}),'design-01d13709db0f');
const labelled=c.getVoiceCandidateMarkup([stamped],'');
assert(labelled.includes('>design-20261017-235537'),'the list shows the save time');
assert(labelled.includes('title="design-9f312197a74e"'),'the id stays on hover');'''
        result = subprocess.run(["node", "-e", code, str(core)], capture_output=True, text=True,
                                timeout=15, env={**os.environ, "TZ": "UTC"})
        self.assertEqual(result.returncode, 0, result.stderr)



class CandidatePlaybackTests(unittest.TestCase):
    """#1299: one Play/Stop button per candidate, one candidate playing at a time."""

    def test_play_stop_switches_and_only_one_candidate_plays(self):
        core = Path(__file__).resolve().parent.parent / "static/js/app-core.js"
        code = r'''const fs=require('fs'),vm=require('vm'),assert=require('assert');
const s=fs.readFileSync(process.argv[1],'utf8');
const played=[];
class Audio{constructor(url){this.url=url;this.paused=true;this.listeners={};played.push(this);}
  addEventListener(name,fn){this.listeners[name]=fn;} async play(){this.paused=false;} pause(){this.paused=true;}}
function button(){return{dataset:{label:'candidate x'},innerHTML:'',attrs:{},classes:new Set(['btn-outline-primary']),
  setAttribute(k,v){this.attrs[k]=v;},classList:{toggle:(c,on)=>{}},closest:()=>({})};}
const candidates=[{candidate_id:'design-a',type:'clone',ref_audio:'designed_voices/a.wav'},
  {candidate_id:'design-b',type:'clone',ref_audio:'designed_voices/b.wav'},
  {candidate_id:'warm_tenor',type:'lora',adapter_id:'warm_tenor'},
  {candidate_id:'builtin_tenor',type:'builtin_lora',adapter_id:'builtin_tenor'},
  {candidate_id:'builtin_silent',type:'builtin_lora',adapter_id:'builtin_silent'},
  {candidate_id:'bare',type:'lora',adapter_id:'missing'}];
let toasts=[];
const c={window:{},Audio,escapeHtml:x=>String(x),getInlineStringArgument:x=>JSON.stringify(x),
  getLocalAudioUrl:(p)=>'/'+p,getLoraModelsById:()=>new Map([
    ['warm_tenor',{id:'warm_tenor',preview_audio_url:'/lora/warm.wav'}],
    ['builtin_tenor',{id:'builtin_tenor',builtin:true,preview_audio_url:'/builtin_lora/builtin_tenor/preview_sample.wav'}],
    ['builtin_silent',{id:'builtin_silent',builtin:true,preview_audio_url:null}]]),
  getVoiceCardMetadata:()=>({candidates}),showToast:(m)=>toasts.push(m)};
vm.createContext(c),c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]]));
vm.runInContext(s.slice(s.indexOf('function getVoiceCandidateMarkup('),s.indexOf('// Gender/age per line (#653)')),c);
(async()=>{
  const a=button(),b=button();
  await c.window.toggleCandidatePlayback(a,'design-a');
  assert.strictEqual(played[0].url,'/designed_voices/a.wav'); assert(a.innerHTML.includes('fa-stop'));
  await c.window.toggleCandidatePlayback(b,'design-b');
  assert(played[0].paused,'starting another candidate stops the first'); assert(a.innerHTML.includes('fa-play'));
  assert(b.innerHTML.includes('fa-stop')); assert.strictEqual(played.length,2);
  await c.window.toggleCandidatePlayback(b,'design-b');
  assert(played[1].paused,'pressing the playing one stops it'); assert(b.innerHTML.includes('fa-play'));
  assert.strictEqual(played.length,2,'stopping does not start anything');
  await c.window.toggleCandidatePlayback(a,'design-a'); played[2].listeners.ended();
  assert(a.innerHTML.includes('fa-play'),'the end of the audio resets the button');
  assert.strictEqual(c.window._voicePreviewPlayback,null);
  await c.window.toggleCandidatePlayback(button(),'warm_tenor');
  assert.strictEqual(played[3].url,'/lora/warm.wav','a LoRA candidate plays its adapter preview');
  await c.window.toggleCandidatePlayback(button(),'builtin_tenor');
  assert.strictEqual(played.length,5,'a built-in LoRA candidate starts its preview');
  assert.strictEqual(played[4].url,'/builtin_lora/builtin_tenor/preview_sample.wav');
  assert(played[3].paused,'a built-in preview stops the previously playing user LoRA');
  const html=c.getVoiceCandidateMarkup(candidates,'');
  assert.strictEqual((html.match(/candidate-play/g)||[]).length,4,'only candidates with audio get a Play button');
  assert(/toggleCandidatePlayback\(this, "builtin_tenor"\)/.test(html));
  assert(!/toggleCandidatePlayback\(this, "builtin_silent"\)/.test(html));
  assert(!/toggleCandidatePlayback\(this, "bare"\)/.test(html));
  process.stdout.write('ok');
})().catch(e=>{console.error(e);process.exitCode=1;});'''
        result = subprocess.run(["node", "-e", code, str(core)], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "ok")

if __name__ == "__main__":
    unittest.main()
