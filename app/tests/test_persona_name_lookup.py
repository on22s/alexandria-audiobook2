"""Regression tests for spelling lookup, legacy aliases, and person grouping in voices and personas.

Covers #3729 (with #3752), #3772, #3841, #3846, #3699, and #3728 through the real routes,
Voices page save round-trip, persona recovery, persona main(), and voice suggestions.
All text and names are synthetic.
"""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import book_state_transaction as bst
import generate_personas as gp
from project import ProjectManager
from replaced_voice_lines import get_voices_with_kept_names
from routers import voices as rv
from tests.test_voice_candidate_page_save import LINES
from tests.test_voice_design_text_range import FakeEngine, run_main
from tests.test_voice_page_unedited_save import FinishedBookCase
import tts
from voice_collisions import require_one_voice_per_person

LORA_OAK = {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7}
LORA_ELM = {"type": "lora", "adapter_id": "dark_alto", "adapter_path": "lora_models/dark_alto", "seed": 7}
RYAN = {"type": "custom", "voice": "Ryan"}
VIVIAN = {"type": "custom", "voice": "Vivian"}
SERENA = {"type": "custom", "voice": "Serena"}


def _run_main_with_fake_llm(
    root: Path,
    voice_config: dict,
    speakers: list[str],
    arguments: list[str],
) -> tuple[dict, list[str]]:
    script = [{"speaker": s, "text": line} for s in speakers for line in LINES]
    (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
    (root / "voice_config.json").write_text(json.dumps(voice_config), encoding="utf-8")
    (root / "state.json").write_text(
        json.dumps({"active_book_id": "book", "book_generation": "one"}), encoding="utf-8"
    )
    (root / "config.json").write_text("{}", encoding="utf-8")
    engine = FakeEngine(str(root))
    llm_speakers: list[str] = []

    def fake_reply(_client, _model, _system, _build_prompt, _evidence, _params, label):
        llm_speakers.append(label)
        return {"description": "Bright clear voice.", "ref_text": LINES[0]}

    run_main(str(root), arguments, engine=engine, reply=fake_reply)
    return json.loads((root / "voice_config.json").read_text(encoding="utf-8")), llm_speakers


class VoicesPageSpellingLookupTests(FinishedBookCase):
    """#3729 and #3752: Voices tab and unedited saves resolve alternate spellings via get_voice_config_key."""

    def test_accent_spelling_keeps_saved_preset_and_audio_on_open_and_save(self):
        self.speaker = "Jose"
        self.open_book({"Jose": RYAN}, ["JOSÉ"])
        (self.root / "chunks.json").unlink(missing_ok=True)
        self.finish_lines()

        snapshot = self.client.get("/api/voice_config/snapshot").json()
        rows = {row["name"]: row for row in snapshot["voices"]}
        self.assertEqual(RYAN, rows["JOSÉ"]["config"])
        # Bare custom presets have persona_pending=True by design (#602) on both exact and resolved spellings.
        self.assertEqual(rows["Jose"]["persona_pending"], rows["JOSÉ"]["persona_pending"])

        self.save_page()
        saved = json.loads((self.root / "voice_config.json").read_text(encoding="utf-8"))
        self.assertEqual({"Jose"}, set(saved))
        self.assertEqual(("custom", "Ryan"), (saved["Jose"]["type"], saved["Jose"]["voice"]))
        self.assertEqual(set(), self.get_reset_speakers())
        self.assertEqual("Jose", tts.get_resolved_speaker("JOSÉ", saved))
        require_one_voice_per_person(saved, ["Jose", "JOSÉ"], ["Jose", "JOSÉ"])

    def test_narrator_case_spelling_keeps_lora_and_finished_audio_on_unedited_save(self):
        self.speaker = "Narrator"
        self.open_book({"NARRATOR": LORA_OAK})
        (self.root / "chunks.json").unlink(missing_ok=True)
        self.finish_lines()

        snapshot = self.client.get("/api/voice_config/snapshot").json()
        row = snapshot["voices"][0]
        self.assertEqual("Narrator", row["name"])
        self.assertEqual(LORA_OAK, row["config"])
        self.assertFalse(row["persona_pending"])

        self.save_page()
        saved = json.loads((self.root / "voice_config.json").read_text(encoding="utf-8"))
        self.assertEqual({"NARRATOR": LORA_OAK}, saved)
        self.assertEqual(set(), self.get_reset_speakers())

        # Explicit edit still saves the new voice and resets the affected speaker's lines.
        self.save_page({"Narrator": {"voice-type": "custom", "voice-select": "Serena"}})
        saved_after_edit = json.loads((self.root / "voice_config.json").read_text(encoding="utf-8"))
        self.assertEqual("Serena", saved_after_edit["Narrator"]["voice"])
        self.assertEqual({"Narrator"}, self.get_reset_speakers())

    def test_nfd_spelling_and_split_person_behavior_in_voice_rows(self):
        # NFD accent spelling resolves to the NFC card.
        rows = rv.get_voice_rows(
            [{"speaker": "Jose\u0301", "text": "Hello."}],
            {"José": LORA_OAK},
        )
        self.assertEqual(LORA_OAK, rows[0]["config"])
        self.assertFalse(rows[0]["persona_pending"])

        # Two differing saved cards for one person: never silently pick one.
        split_rows = rv.get_voice_rows(
            [{"speaker": "JOSÉ", "text": "Hello."}],
            {"Jose": RYAN, "JOSE": VIVIAN},
        )
        self.assertEqual({}, split_rows[0]["config"])
        self.assertTrue(split_rows[0]["persona_pending"])

        # Malformed entry reached via alternate spelling fails loudly instead of returning a non-dict.
        with self.assertRaises(ValueError):
            rv.get_voice_rows([{"speaker": "Jose", "text": "Hello."}], {"JOSE": "broken"})


class PersonaRecoverySpellingTests(unittest.TestCase):
    """#3772: recover_persona starts from the speaking card instead of an empty card."""

    def _run_recover(
        self,
        voice_config: dict,
        speaker: str,
        *,
        with_state: bool = True,
    ) -> tuple[dict, str | None]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            if with_state:
                script = (
                    [{"speaker": speaker, "text": f"Young line {i}.", "speaker_gender": "male", "speaker_age_group": "teen"} for i in range(15)]
                    + [{"speaker": speaker, "text": f"Old line {i}.", "speaker_gender": "male", "speaker_age_group": "adult"} for i in range(15)]
                )
            else:
                script = [{"speaker": speaker, "text": LINES[0]}]
            (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
            (root / "voice_config.json").write_text(json.dumps(voice_config), encoding="utf-8")
            pm = ProjectManager(td)
            with patch.object(rv, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch.object(rv, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch.object(rv, "project_manager", pm):
                tok = bst.get_book_snapshot_token(
                    bst.get_book_snapshot(td, allow_missing_script=True, include_voices=False)
                )
                vid = None
                if with_state:
                    targets = rv.get_persona_state_targets(script)
                    vid = [t["version_id"] for t in targets[speaker] if t["age_group"] == "adult"][0]
                req = rv.PersonaRecoveryRequest(
                    speaker=speaker,
                    state_version=vid,
                    book_token=tok if with_state else None,
                    persona_json=json.dumps({"description": "Warm adult male voice.", "ref_text": "Hello there friend."}),
                    resume=False,
                )
                res = asyncio.run(rv.recover_persona(rv.BackgroundTasks(), req))
                self.assertEqual("saved", res["status"])
            return json.loads((root / "voice_config.json").read_text(encoding="utf-8")), vid

    def test_recover_state_keeps_uppercase_lora_voice(self):
        saved, vid = self._run_recover({"PIP": LORA_OAK}, "Pip", with_state=True)
        self.assertEqual("lora", saved["Pip"]["type"])
        self.assertEqual("warm_tenor", saved["Pip"]["adapter_id"])
        self.assertEqual("lora_models/warm_tenor", saved["Pip"]["adapter_path"])
        self.assertIn(vid, saved["Pip"]["versions"])
        self.assertEqual("Warm adult male voice.", saved["Pip"]["versions"][vid]["description"])

    def test_recover_state_follows_alias_on_alternate_spelling(self):
        saved, vid = self._run_recover({"PIP": {"alias_of": "TOM"}, "TOM": LORA_OAK}, "Pip", with_state=True)
        self.assertEqual("lora", saved["Pip"]["type"])
        self.assertEqual("warm_tenor", saved["Pip"]["adapter_id"])
        self.assertNotIn("alias_of", saved["Pip"])
        self.assertIn(vid, saved["Pip"]["versions"])

    def test_recover_base_without_resume_keeps_lora_voice(self):
        saved, _ = self._run_recover({"PIP": LORA_OAK}, "Pip", with_state=False)
        self.assertEqual("lora", saved["Pip"]["type"])
        self.assertEqual("warm_tenor", saved["Pip"]["adapter_id"])
        self.assertEqual("Warm adult male voice.", saved["Pip"]["description"])

    def test_recover_split_person_never_overwrites_saved_cards(self):
        saved, vid = self._run_recover({"PIP": LORA_OAK, "pip": LORA_ELM}, "Pip", with_state=True)
        self.assertEqual(LORA_OAK, saved["PIP"])
        self.assertEqual(LORA_ELM, saved["pip"])
        self.assertIn(vid, saved["Pip"]["versions"])


class LegacyAliasPersonaTests(unittest.TestCase):
    """#3841 and #3846: persona validation, save, and main() honor legacy `alias` links."""

    def test_save_generated_voice_config_clears_legacy_alias_for_new_voice(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "voice_config.json"
            initial = {"TOM": RYAN, "PIP": {"alias": "TOM"}}
            path.write_text(json.dumps(initial), encoding="utf-8")
            generated = {"PIP": {**initial["PIP"], "type": "clone", "ref_audio": "pip.wav", "ref_text": "Hi."}}
            gp.save_generated_voice_config(str(path), generated, initial, ["TOM", "PIP"], {})
            after = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("alias", after["PIP"])
            self.assertEqual("PIP", tts.get_resolved_speaker("PIP", after))

    def test_save_generated_voice_config_keeps_legacy_alias_when_preview_fails(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "voice_config.json"
            initial = {"TOM": RYAN, "PIP": {"alias": "TOM"}}
            path.write_text(json.dumps(initial), encoding="utf-8")
            generated = {"PIP": {**initial["PIP"], "description": "Warm.", "ref_text": "Hi.", "persona_status": "generated"}}
            gp.save_generated_voice_config(str(path), generated, initial, ["TOM", "PIP"], {}, failed=["PIP"])
            after = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual("TOM", after["PIP"].get("alias"))
            self.assertEqual("TOM", tts.get_resolved_speaker("PIP", after))

    def test_main_clears_legacy_alias_so_designed_voice_is_used(self):
        with tempfile.TemporaryDirectory() as td:
            saved, llm_calls = _run_main_with_fake_llm(
                Path(td), {"TOM": RYAN, "PIP": {"alias": "TOM"}}, ["TOM", "PIP"], ["--speaker", "PIP"]
            )
            self.assertEqual(1, len(llm_calls))
            self.assertNotIn("alias", saved["PIP"])
            self.assertEqual("clone", saved["PIP"]["type"])
            self.assertEqual("PIP", tts.get_resolved_speaker("PIP", saved))

    def test_main_breaks_no_loop_on_legacy_alias_and_designs_target_speaker(self):
        with tempfile.TemporaryDirectory() as td:
            saved, llm_calls = _run_main_with_fake_llm(
                Path(td), {"JOSÉ": {"alias": "José"}}, ["José"], []
            )
            self.assertEqual(1, len(llm_calls))
            self.assertEqual("clone", saved["José"]["type"])
            self.assertNotIn("alias_of", saved["José"])
            self.assertEqual("José", tts.get_resolved_speaker("José", saved))
            self.assertEqual("José", tts.get_resolved_speaker("JOSÉ", saved))
            self.assertEqual({}, gp.get_validated_voice_alias_map(saved))

    def test_validated_alias_map_and_save_refuse_same_key_and_legacy_cycles(self):
        with self.assertRaises(ValueError):
            gp.get_validated_voice_alias_map({"Jose": {"alias_of": "JOSE"}, "JOSE": {"alias_of": "Jose"}})
        with self.assertRaises(ValueError):
            gp.get_validated_voice_alias_map({"JOSÉ": {"alias_of": "\u00ad"}})
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "voice_config.json"
            initial = {"JOSÉ": {"alias": "José"}}
            path.write_text(json.dumps(initial), encoding="utf-8")
            gp.save_generated_voice_config(str(path), {}, initial, ["José", "JOSÉ"], {"José": "JOSÉ"})
            after = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("alias_of", after.get("José", {}))
            self.assertEqual("José", tts.get_resolved_speaker("José", after))

    def test_exact_alias_proposal_skips_multihop_legacy_chain_to_speaker(self):
        voices = {"JOSÉ": {"alias": "TOM"}, "TOM": {"alias": "José"}}
        self.assertIsNone(gp.get_exact_alias_proposal("José", voices))

    def test_kept_names_avoids_cycle_with_legacy_alias(self):
        before = {"JOSÉ": RYAN}
        after = {"JOSÉ": {"alias": "José"}}
        kept = get_voices_with_kept_names(before, after, ["José"])
        self.assertEqual("José", tts.get_resolved_speaker("José", kept))
        self.assertEqual("José", tts.get_resolved_speaker("JOSÉ", kept))
        self.assertEqual("Ryan", kept["José"].get("voice"))


class PersonKeyCollisionAndBatchGroupingTests(unittest.TestCase):
    """#3699 and #3728: space-split people stay distinct; same-person spellings get one voice."""

    def test_space_split_configured_people_keep_separate_voices(self):
        with tempfile.TemporaryDirectory() as td:
            saved, llm_calls = _run_main_with_fake_llm(
                Path(td),
                {"ANNA BELL": VIVIAN, "ANN ABELL": SERENA},
                ["ANNA BELL", "ANN ABELL"],
                ["--speaker", "ANNA BELL"],
            )
            self.assertEqual(1, len(llm_calls))
            self.assertNotIn("alias_of", saved["ANNA BELL"])
            self.assertEqual("ANNA BELL", tts.get_resolved_speaker("ANNA BELL", saved))
            self.assertEqual("ANN ABELL", tts.get_resolved_speaker("ANN ABELL", saved))
            self.assertEqual(SERENA, saved["ANN ABELL"])

    def test_exact_alias_proposal_prefers_same_person_and_keeps_mary_ann_control(self):
        vc = {"ANNA BELL": VIVIAN, "ANN ABELL": SERENA}
        self.assertIsNone(gp.get_exact_alias_proposal("ANNA BELL", vc))
        self.assertIsNone(gp.get_exact_alias_proposal("ANN ABELL", vc))
        self.assertEqual("ANNA BELL", gp.get_exact_alias_proposal("Anna Bell", vc))
        self.assertEqual("Maryann", gp.get_exact_alias_proposal("MARY ANN", {"Maryann": RYAN}))

    def test_batch_run_designs_one_voice_for_two_and_three_spellings(self):
        for speakers in (["Maria", "MARIA"], ["Maria", "MARIA", "María"], ["Jose", "JOSÉ", "Jose\u0301"]):
            with self.subTest(speakers=speakers), tempfile.TemporaryDirectory() as td:
                saved, llm_calls = _run_main_with_fake_llm(Path(td), {}, speakers, [])
                self.assertEqual(1, len(llm_calls))
                resolved_roots = {tts.get_resolved_speaker(s, saved) for s in speakers}
                self.assertEqual(1, len(resolved_roots))
                require_one_voice_per_person(saved, speakers, speakers)

    def test_new_only_after_partial_run_links_remaining_spellings_with_zero_designs(self):
        with tempfile.TemporaryDirectory() as td:
            speakers = ["Maria", "MARIA", "María"]
            saved, llm_calls = _run_main_with_fake_llm(Path(td), {"Maria": LORA_OAK}, speakers, ["--new-only"])
            self.assertEqual([], llm_calls)
            for s in speakers:
                self.assertEqual("Maria", tts.get_resolved_speaker(s, saved))
            require_one_voice_per_person(saved, speakers, speakers)

    def test_resumed_recovered_speaker_is_chosen_as_group_representative(self):
        with tempfile.TemporaryDirectory() as td:
            speakers = ["MARIA", "Maria"]
            initial = {"Maria": {"description": "Warm soprano.", "ref_text": LINES[0]}}
            saved, llm_calls = _run_main_with_fake_llm(
                Path(td), initial, speakers, ["--recovered-speaker", "Maria"]
            )
            self.assertEqual([], llm_calls)
            self.assertEqual("Maria", tts.get_resolved_speaker("MARIA", saved))
            self.assertEqual("Maria", tts.get_resolved_speaker("Maria", saved))
            require_one_voice_per_person(saved, speakers, speakers)

    def test_protected_narrator_duplicate_spellings_get_at_most_one_new_voice(self):
        with tempfile.TemporaryDirectory() as td:
            speakers = ["Narrator", "NARRATOR"]
            saved, llm_calls = _run_main_with_fake_llm(Path(td), {}, speakers, [])
            self.assertEqual(1, len(llm_calls))
            self.assertEqual(
                tts.get_resolved_speaker("Narrator", saved),
                tts.get_resolved_speaker("NARRATOR", saved),
            )
            require_one_voice_per_person(saved, speakers, speakers)

    def test_distinct_people_still_get_separate_voices_in_batch_run(self):
        for speakers in (["ANNA BELL", "ANN ABELL"], ["JOSE GARCIA", "JOSÉ LOPEZ"]):
            with self.subTest(speakers=speakers), tempfile.TemporaryDirectory() as td:
                saved, llm_calls = _run_main_with_fake_llm(Path(td), {}, speakers, [])
                self.assertEqual(2, len(llm_calls))
                self.assertEqual(2, len({tts.get_resolved_speaker(s, saved) for s in speakers}))
                require_one_voice_per_person(saved, speakers, speakers)

    def test_suggest_voices_shares_adapter_for_one_person_and_splits_two_people(self):
        catalog = [
            {"adapter_id": "alto_1", "type": "lora", "name": "Alto 1", "gender": "female", "age_group": "adult", "description": "Warm female."},
            {"adapter_id": "alto_2", "type": "lora", "name": "Alto 2", "gender": "female", "age_group": "adult", "description": "Soft female."},
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            speakers = ["Maria", "MARIA", "ANNA BELL", "ANN ABELL"]
            script = [{"speaker": s, "text": f"{line} ({i})"} for s in speakers for i in range(10) for line in LINES]
            (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
            (root / "voice_config.json").write_text("{}", encoding="utf-8")
            (root / "state.json").write_text(
                json.dumps({"active_book_id": "book", "book_generation": "one"}), encoding="utf-8"
            )
            (root / "voice_library.json").write_text(
                json.dumps({"favorites": [], "casts": {}, "shared": {}}), encoding="utf-8"
            )
            with patch.object(rv, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch.object(rv, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch.object(rv, "VOICE_LIBRARY_PATH", str(root / "voice_library.json")), \
                 patch.object(rv, "_build_lora_candidates", return_value=catalog), \
                 patch.object(rv, "_make_llm_client", side_effect=RuntimeError("offline")):
                res = rv._suggest_voices_impl(rv.SuggestVoicesRequest())
                suggestions = res["suggestions"]
                self.assertEqual(suggestions["Maria"]["adapter_id"], suggestions["MARIA"]["adapter_id"])
                self.assertNotEqual(suggestions["ANNA BELL"]["adapter_id"], suggestions["ANN ABELL"]["adapter_id"])

                # only_unset skips MARIA when Maria already has a LoRA voice.
                (root / "voice_config.json").write_text(json.dumps({"Maria": LORA_OAK}), encoding="utf-8")
                unset_res = rv._suggest_voices_impl(rv.SuggestVoicesRequest(only_unset=True))
                self.assertNotIn("Maria", unset_res["suggestions"])
                self.assertNotIn("MARIA", unset_res["suggestions"])


class HeldOutSpellingAndAliasTests(unittest.TestCase):
    """Held-out cases written after the fix to verify generalization across scripts, chains, and arities."""

    def test_cyrillic_and_greek_accented_spellings_share_one_voice_in_rows_and_main(self):
        for saved_name, script_name in (("ИВАН", "ИВАН\u0301"), ("ΘΕΟΔΩΡΟΣ", "ΘΕΟΔΩΡΟΣ\u0301")):
            with self.subTest(saved_name=saved_name):
                rows = rv.get_voice_rows([{"speaker": script_name, "text": "Hello."}], {saved_name: LORA_OAK})
                self.assertEqual(LORA_OAK, rows[0]["config"])
                self.assertFalse(rows[0]["persona_pending"])
                with tempfile.TemporaryDirectory() as td:
                    saved, llm_calls = _run_main_with_fake_llm(Path(td), {}, [saved_name, script_name], [])
                    self.assertEqual(1, len(llm_calls))
                    self.assertEqual(
                        tts.get_resolved_speaker(saved_name, saved),
                        tts.get_resolved_speaker(script_name, saved),
                    )
                    require_one_voice_per_person(saved, [saved_name, script_name], [saved_name, script_name])

    def test_four_spellings_and_multiword_accent_vs_space_split(self):
        with tempfile.TemporaryDirectory() as td:
            four = ["Maria", "MARIA", "María", "MARÍA"]
            saved, llm_calls = _run_main_with_fake_llm(Path(td), {}, four, [])
            self.assertEqual(1, len(llm_calls))
            self.assertEqual({"Maria"}, {tts.get_resolved_speaker(s, saved) for s in four})
            require_one_voice_per_person(saved, four, four)

        with tempfile.TemporaryDirectory() as td:
            # Multi-word accent pair shares one voice; re-spaced pair stays two separate voices.
            same = ["JOSÉ MARÍA", "Jose Maria"]
            saved_same, calls_same = _run_main_with_fake_llm(Path(td), {}, same, [])
            self.assertEqual(1, len(calls_same))
            self.assertEqual(1, len({tts.get_resolved_speaker(s, saved_same) for s in same}))

        with tempfile.TemporaryDirectory() as td:
            split = ["JOSE MARIA", "JO SEMARIA"]
            saved_split, calls_split = _run_main_with_fake_llm(Path(td), {}, split, [])
            self.assertEqual(2, len(calls_split))
            self.assertEqual(2, len({tts.get_resolved_speaker(s, saved_split) for s in split}))

    def test_three_hop_legacy_alias_chain_and_nfd_state_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            chain = {"A": {"alias": "B"}, "B": {"alias": "C"}, "C": {"alias": "a"}}
            self.assertIsNone(gp.get_exact_alias_proposal("a", chain))
            saved, llm_calls = _run_main_with_fake_llm(Path(td), chain, ["a"], [])
            self.assertEqual(1, len(llm_calls))
            self.assertEqual("a", tts.get_resolved_speaker("a", saved))
            self.assertEqual("a", tts.get_resolved_speaker("A", saved))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nfd_speaker = "Jose\u0301"
            script = (
                [{"speaker": nfd_speaker, "text": f"Young line {i}.", "speaker_gender": "male", "speaker_age_group": "teen"} for i in range(15)]
                + [{"speaker": nfd_speaker, "text": f"Old line {i}.", "speaker_gender": "male", "speaker_age_group": "adult"} for i in range(15)]
            )
            (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
            (root / "voice_config.json").write_text(json.dumps({"JOSÉ": LORA_OAK}), encoding="utf-8")
            pm = ProjectManager(td)
            with patch.object(rv, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch.object(rv, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch.object(rv, "project_manager", pm):
                tok = bst.get_book_snapshot_token(
                    bst.get_book_snapshot(td, allow_missing_script=True, include_voices=False)
                )
                vid = [t["version_id"] for t in rv.get_persona_state_targets(script)[nfd_speaker] if t["age_group"] == "adult"][0]
                req = rv.PersonaRecoveryRequest(
                    speaker=nfd_speaker, state_version=vid, book_token=tok,
                    persona_json=json.dumps({"description": "Warm adult voice.", "ref_text": "Hello friend."}),
                    resume=False,
                )
                self.assertEqual("saved", asyncio.run(rv.recover_persona(rv.BackgroundTasks(), req))["status"])
            saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
            self.assertEqual(("lora", "warm_tenor"), (saved[nfd_speaker]["type"], saved[nfd_speaker]["adapter_id"]))
            self.assertIn(vid, saved[nfd_speaker]["versions"])


if __name__ == "__main__":
    unittest.main()
