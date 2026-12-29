"""Regression tests for spelling lookup, legacy aliases, and person grouping in voices and personas.

Covers #3729 (with #3752), #3772, #3841, #3846, #3699, and #3728 through the real routes,
Voices page save round-trip, persona recovery, persona main(), and voice suggestions.
All text and names are synthetic.
"""
import asyncio
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import book_state_transaction as bst
import core
from core import AppError
import generate_personas as gp
import elinalise_advanced_personas
from tests.refactor_patch_helpers import patch_family
from project import ProjectManager
from replaced_voice_lines import get_speaking_name, get_voice_card_entry, get_voices_with_kept_names, is_same_person_card
from routers import voice_library as vl, voices as rv
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from tests.test_voice_candidate_page_save import LINES
from tests.test_voice_design_text_range import FakeEngine, run_main
from tests.test_voice_page_unedited_save import FinishedBookCase
import tts
from voice_collisions import require_one_voice_per_person
from tests.frontend_source import build_frontend_js_dir
import generate_personas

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

        # A damaged card of another spelling is no voice, and the other rows stay readable (#3729 / Finding 7).
        rows = rv.get_voice_rows([{"speaker": "Jose", "text": "Hello."}], {"JOSE": "broken"})
        self.assertEqual(({}, True), (rows[0]["config"], rows[0]["persona_pending"]))
        # A damaged card under the exact script spelling still fails loudly.
        with self.assertRaises(ValueError):
            rv.get_voice_rows([{"speaker": "JOSE", "text": "Hello."}], {"JOSE": "broken"})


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
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", pm):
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

    def test_recover_absent_spelling_strips_idle_states_and_keeps_manual_and_playback_versions(self):
        active_id = "_".join(("state", "active", "kept"))
        timeline_id = "_".join(("state", "timeline", "kept"))
        clip_id = "_".join(("state", "clip", "kept"))
        idle_id = "_".join(("state", "idle", "dropped"))
        source = {
            **LORA_OAK,
            "active_version": "_".join(("state", "active", "kept")),
            "version_timeline": [
                {"from_index": 0, "version_id": timeline_id},
                {"from_index": 1, "version_id": f"delivery:whisper:{clip_id}"},
            ],
            "versions": {
                "manual_ver": VIVIAN,
                active_id: {"persona_state": {"speaker": "Amelie", "version_id": active_id}, **SERENA},
                timeline_id: {"persona_state": {"speaker": "Amelie", "version_id": timeline_id}, **RYAN},
                clip_id: {"persona_state": {"speaker": "Amelie", "version_id": clip_id}, **LORA_ELM},
                idle_id: {"persona_state": {"speaker": "Amelie", "version_id": idle_id}, **VIVIAN},
            },
        }
        # State recovery onto an absent accent spelling strips only the idle persona_state.
        saved, vid = self._run_recover({"Amelie": source}, "AMELIE\u0301", with_state=True)
        self.assertEqual(source, saved["Amelie"])
        self.assertEqual(
            {"manual_ver", active_id, timeline_id, clip_id, vid},
            set(saved["AMELIE\u0301"]["versions"]),
        )
        self.assertNotIn(idle_id, saved["AMELIE\u0301"]["versions"])

        # Base recovery onto an absent spelling with ONLY idle states omits `versions` completely.
        only_idle = {**LORA_OAK, "versions": {idle_id: {"persona_state": {"speaker": "Amelie", "version_id": idle_id}, **VIVIAN}}}
        saved_base, _ = self._run_recover({"Amelie": only_idle}, "AMELIE\u0301", with_state=False)
        self.assertEqual(only_idle, saved_base["Amelie"])
        self.assertNotIn("versions", saved_base["AMELIE\u0301"])

        # Following an alias on an alternate spelling also strips idle states from the target card.
        saved_alias, vid_alias = self._run_recover({"PIP": {"alias_of": "TOM"}, "TOM": source}, "Pip", with_state=True)
        self.assertNotIn(idle_id, saved_alias["Pip"]["versions"])
        self.assertEqual({"manual_ver", active_id, timeline_id, clip_id, vid_alias}, set(saved_alias["Pip"]["versions"]))

        # Existing card on the exact spelling keeps its own idle persona_state versions untouched.
        saved_own, vid_own = self._run_recover({"AMELIE\u0301": only_idle}, "AMELIE\u0301", with_state=True)
        self.assertEqual({idle_id, vid_own}, set(saved_own["AMELIE\u0301"]["versions"]))

    def test_recover_absent_spelling_still_refuses_malformed_versions_on_source(self):
        with self.assertRaises(rv.HTTPException) as exc:
            self._run_recover({"Amelie": {**LORA_OAK, "versions": 7}}, "AMELIE\u0301", with_state=True)
        self.assertEqual(400, exc.exception.status_code)

    def test_advanced_run_with_kept_voices_uses_shared_filter_and_tolerates_bad_timeline(self):
        idle_id = "_".join(("state", "idle", "adv"))
        active_id = "_".join(("state", "active", "adv"))
        source = {
            **LORA_OAK,
            "active_version": "_".join(("state", "active", "adv")),
            "version_timeline": [None, {}, {"version_id": ["bad"]}],
            "versions": {
                "manual_keep": VIVIAN,
                active_id: {"persona_state": {"speaker": "Amelie", "version_id": active_id}, **SERENA},
                idle_id: {"persona_state": {"speaker": "Amelie", "version_id": idle_id}, **RYAN},
            },
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = (
                [{"speaker": "AMELIE\u0301", "text": line, "speaker_gender": "female", "speaker_age_group": age}
                 for age in ("teen", "adult") for line in LINES * 5]
                + [{"speaker": "Amelie", "text": LINES[0]}]
            )
            for name, data in (
                ("annotated_script", script),
                ("voice_config", {"Amelie": source, "AMELIE\u0301": {}}),
                ("config", {}),
                ("state", {"active_book_id": "book", "book_generation": "one"}),
            ):
                (root / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
            run_main(
                folder,
                ["--advanced", "--speaker", "AMELIE\u0301"],
                engine=FakeEngine(folder),
                reply=lambda *_a, **_kw: {"description": "Bright clear voice.", "ref_text": LINES[0]},
            )
            saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
            self.assertEqual(source, saved["Amelie"])
            versions = saved["AMELIE\u0301"]["versions"]
            self.assertIn("manual_keep", versions)
            self.assertIn(active_id, versions)
            self.assertNotIn(idle_id, versions)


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

    def test_an_invisible_link_is_refused_and_the_save_closes_no_loop(self):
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
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_LIBRARY_PATH", str(root / "voice_library.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=catalog), \
                 patch_family(VOICE_ROUTE_MODULES, "_make_llm_client", side_effect=RuntimeError("offline")):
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
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(root / "voice_config.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "project_manager", pm):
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


class AlternateSpellingPageFlowTests(FinishedBookCase):
    """The voice is saved as one spelling and the script uses another. Each case also runs with one spelling, as the control."""

    def open_with(self, saved, script, card, *others):
        self.speaker = script
        self.open_book({saved: card}, others)
        (self.root / "chunks.json").unlink(missing_ok=True)
        (self.root / "state.json").write_text(json.dumps({"active_book_id": "book", "book_generation": "one"}), encoding="utf-8")
        (self.root / "config.json").write_text("{}", encoding="utf-8")
        self.finish_lines()

    def read_voices(self):
        return json.loads((self.root / "voice_config.json").read_text(encoding="utf-8"))

    def design(self, *arguments):
        designed = []

        def reply(_client, _model, _system, _prompt, _evidence, _params, label):
            designed.append(label.removeprefix("PERSONA "))
            return {"description": "Bright clear voice.", "ref_text": LINES[0]}

        run_main(str(self.root), list(arguments), engine=FakeEngine(str(self.root)), reply=reply)
        return designed

    def test_one_person_gets_one_new_voice_after_the_voices_tab_was_opened(self):
        # The tab saves a preset for every name without a voice, so every spelling has a card before the run.
        for names in (["JOSÉ", "JOSE"], ["Maria", "MARIA", "María"], ["Narrator", "NARRATOR"]):
            for arguments in ([], ["--new-only"]):
                with self.subTest(names=names, arguments=arguments):
                    self.open_with(names[0], names[0], None, *names[1:])
                    self.save_page()
                    self.assertEqual(set(names), set(self.read_voices()))
                    self.assertEqual(1, len(self.design(*arguments)))
                    saved = self.read_voices()
                    require_one_voice_per_person(saved, names, names)
                    self.assertEqual({"clone"}, {saved[tts.get_resolved_speaker(name, saved)]["type"] for name in names})

    def test_the_second_narrator_spelling_gets_the_new_voice_and_keeps_its_saved_voices(self):
        kept = {**SERENA, "candidate_id": "mine"}
        with tempfile.TemporaryDirectory() as folder:
            saved, designed = _run_main_with_fake_llm(Path(folder), {"Narrator": RYAN, "NARRATOR": {**RYAN, "candidates": [kept]}}, ["Narrator", "NARRATOR"], [])
        self.assertEqual(1, len(designed))
        self.assertEqual(saved["Narrator"]["ref_audio"], saved["NARRATOR"]["ref_audio"])
        self.assertIn(kept, saved["NARRATOR"]["candidates"])

    def test_a_narrator_without_a_card_gets_the_new_voice_without_the_saved_ones(self):
        # A saved voice belongs to the card on which the user made it.
        old = {**LORA_OAK, "alias": "narrator", "candidates": [{**SERENA, "candidate_id": "mine"}]}
        with tempfile.TemporaryDirectory() as folder:
            saved, designed = _run_main_with_fake_llm(Path(folder), {"Narrator": {"alias": "Narrator"}, "narrator": old}, ["narrator", "NARRATOR"], ["--speaker", "narrator"])
        self.assertEqual(1, len(designed))
        self.assertEqual(saved["narrator"]["ref_audio"], saved["NARRATOR"]["ref_audio"])
        self.assertIn("mine", [voice["candidate_id"] for voice in saved["narrator"]["candidates"]])
        self.assertEqual([saved["narrator"]["ref_audio"]], [voice["ref_audio"] for voice in saved["NARRATOR"]["candidates"]])

    def test_the_card_of_a_narrator_is_the_one_that_the_renderer_uses(self):
        for voices, card, voice in (
                ({"Narrator": {"alias_of": "TOM"}, "narrator": LORA_OAK, "TOM": SERENA}, "Narrator", "TOM"),
                ({"Narrator": RYAN, "narrator": LORA_OAK}, None, None)):  # two voices without a link: nobody chose one
            with self.subTest(voices=voices):
                self.assertEqual((card, voice), (get_voice_card_entry(voices, "NARRATOR")[0], get_speaking_name("NARRATOR", voices)))

    def test_a_button_on_the_row_keeps_the_voice_and_the_finished_lines(self):
        clone = {"type": "clone", "ref_audio": "designed_voices/a.wav", "ref_text": LINES[0], "seed": 7}
        card = {**clone, "candidates": [{**clone, "candidate_id": "one"},
                                        {**clone, "ref_audio": "designed_voices/b.wav", "candidate_id": "two"}],
                "active_candidate": "one"}
        for saved, script in (("Jose", "JOSÉ"), ("JOSÉ", "JOSÉ"), ("NARRATOR", "Narrator")):
            for path, body, voice in (
                    ("approval", {"voice_status": "approved"}, "a.wav"),
                    ("candidates/two/favorite", {"favorite": True}, "a.wav"),
                    ("versions", {"version_id": "ill", "age_group": "adult", "config": SERENA}, "a.wav"),
                    ("candidates/two/select", {}, "b.wav")):
                with self.subTest(saved=saved, script=script, path=path):
                    self.open_with(saved, script, card)
                    response = self.client.post(f"/api/voices/{script}/{path}", json=body)
                    self.assertEqual(200, response.status_code, response.text)
                    voices = self.read_voices()
                    self.assertEqual(f"designed_voices/{voice}", voices[tts.get_resolved_speaker(script, voices)]["ref_audio"])
                    self.assertEqual({script} if voice == "b.wav" else set(), self.get_reset_speakers())
                    self.assertEqual(card, voices[saved] if saved != script else card)

    def test_a_save_that_changes_no_sound_keeps_the_finished_lines(self):
        styled = {**LORA_OAK, "style_timeline": [{"from_index": 0, "character_style": "Hushed"}]}
        aged = {**LORA_OAK, "versions": {"storm": LORA_ELM}, "version_timeline": [{"from_index": 0, "version_id": "storm"}]}
        for saved in ("Jose", "JOSÉ"):
            for card in (LORA_OAK, styled, aged):
                for edit in ({}, {"voice-ready": "on"}, {"voice-presentation": "male"}):
                    with self.subTest(saved=saved, card=card, edit=edit):
                        self.open_with(saved, "JOSÉ", card)
                        self.save_page({"JOSÉ": edit})
                        self.assertEqual(set(), self.get_reset_speakers())
                        if not edit:
                            self.assertEqual({saved}, set(self.read_voices()))

    def test_every_edit_on_the_row_is_saved(self):
        for saved in ("Jose", "JOSÉ"):
            for edit, field, value in (({"voice-ready": "on"}, "ready", True), ({"voice-presentation": "male"}, "voice_presentation", "male"),
                                       ({"alias-select": "PEPE"}, "alias_of", "PEPE")):
                with self.subTest(saved=saved, edit=edit):
                    self.open_with(saved, "JOSÉ", LORA_OAK, "PEPE")
                    self.save_page({"JOSÉ": edit})
                    self.assertEqual(value, self.read_voices()["JOSÉ"].get(field))

    def test_a_seed_that_another_client_sends_is_saved_and_null_seed_echo_writes_nothing(self):
        # Unedited Voices page save on an alternate spelling with seed=None writes nothing (Finding 8c).
        self.open_with("Jose", "JOSÉ", {**LORA_OAK, "seed": None})
        before_bytes = (self.root / "voice_config.json").read_bytes()
        self.save_page()
        self.assertEqual(before_bytes, (self.root / "voice_config.json").read_bytes())
        self.assertEqual(set(), self.get_reset_speakers())

        for saved in ("Jose", "JOSÉ"):
            with self.subTest(saved=saved):
                self.open_with(saved, "JOSÉ", {**LORA_OAK, "seed": None})
                snapshot = rv._ensure_voice_snapshot()
                rv._apply_voice_save({"JOSÉ": rv.VoiceConfigItem.model_validate({"seed": None})}, snapshot["revision"], snapshot["book_token"])
                self.assertEqual({saved}, set(self.read_voices()))
                self.assertEqual(set(), self.get_reset_speakers())

                snapshot = rv._ensure_voice_snapshot()
                rv._apply_voice_save({"JOSÉ": rv.VoiceConfigItem.model_validate({"seed": "9"})}, snapshot["revision"], snapshot["book_token"])
                card = self.read_voices()["JOSÉ"]
                self.assertEqual(("warm_tenor", "9"), (card.get("adapter_id"), str(card["seed"])))

    def test_the_space_makes_two_people_and_the_second_one_still_needs_a_voice(self):
        rows = rv.get_voice_rows([{"speaker": name, "text": "Hello."} for name in ("ANNA BELL", "ANN ABELL")], {"ANNA BELL": LORA_OAK})
        self.assertEqual({"ANNA BELL": False, "ANN ABELL": True}, {row["name"]: row["persona_pending"] for row in rows})
        self.assertFalse(is_same_person_card("ANN ABELL", "ANNA BELL"))
        self.assertEqual((None, None), get_voice_card_entry({"ANNA BELL": LORA_OAK}, "ANN ABELL", same_person_only=True))

    def test_a_chosen_line_needs_a_persona_of_the_same_person(self):
        described = {**LORA_OAK, "description": "Warm voice."}
        self.open_with("NOR ABELL", "NORA BELL", described)
        with self.assertRaises(rv.HTTPException) as refused:
            rv.require_chosen_design_line(rv.GeneratePersonasRequest(speaker="NORA BELL", ref_text=LINES[0]))
        self.assertEqual(409, refused.exception.status_code)

    def test_a_suggestion_keeps_the_details_of_the_other_spelling(self):
        self.open_with("Jose", "JOSÉ", {**LORA_OAK, "description": "Warm voice.", "voice_presentation": "male"})
        adapter = {**LORA_ELM, "name": "Dark alto"}
        with patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=[adapter]), patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", lambda: {"JOSÉ": len(LINES)}):
            response = self.client.post("/api/suggest_voices/apply", json={"character": "JOSÉ", "suggestion": {"adapter_id": "dark_alto"}})
        self.assertEqual((200, ["JOSÉ"]), (response.status_code, response.json().get("applied")), response.text)
        card = self.read_voices()["JOSÉ"]
        self.assertEqual(("dark_alto", "Warm voice.", "male"), (card["adapter_id"], card.get("description"), card.get("voice_presentation")))
        self.assertEqual(["warm_tenor"], [voice.get("adapter_id") for voice in card["candidates"]])  # the replaced voice stays in the list

    def test_one_voice_for_the_book_lists_no_change_for_a_spelling_that_has_it(self):
        script = [{"speaker": name, "text": "Hi."} for name in ("JOSÉ", "BOB")]
        proposal = rv.build_single_voice_proposal({"Jose": {**LORA_OAK, "ready": True}, "BOB": LORA_OAK}, script, "BOB")
        changes = {row["name"]: row["changes"] for row in proposal["speakers"]}
        self.assertNotIn("voice changed", changes["JOSÉ"])
        self.assertTrue(any(change.startswith("ready reset") for change in changes["JOSÉ"]), changes)

    def test_new_states_do_not_replace_the_voice_that_a_link_of_another_spelling_gives(self):
        for link in ("alias", "alias_of"):
            with self.subTest(link=link), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                script = [{"speaker": "ZOË", "text": line, "speaker_gender": "female", "speaker_age_group": age}
                          for age in ("teen", "adult") for line in LINES * 15]
                voices = {"LEE": LORA_OAK, "Zoe": {"type": "custom", "voice": "Aiden", "seed": "-1", link: "LEE"}}
                for name, data in (("annotated_script", script), ("voice_config", voices), ("config", {}), ("state", {"active_book_id": "book", "book_generation": "one"})):
                    (root / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
                run_main(folder, ["--advanced", "--speaker", "ZOË"], engine=FakeEngine(folder),
                         reply=lambda *_arguments, **_options: {"description": "Bright clear voice.", "ref_text": LINES[0]})
                card = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))["ZOË"]
                self.assertEqual("warm_tenor", card.get("adapter_id"))
                self.assertEqual(2, len(card["versions"]))

    def test_the_other_narrator_spelling_gets_no_strategy_with_the_new_voice(self):
        with tempfile.TemporaryDirectory() as folder:
            saved, designed = _run_main_with_fake_llm(Path(folder), {"Narrator": RYAN, "NARRATOR": {**RYAN, "narrator_strategy": "scene"}}, ["Narrator", "NARRATOR"], [])
        self.assertEqual(1, len(designed))
        self.assertEqual(saved["Narrator"]["ref_audio"], saved["NARRATOR"]["ref_audio"])
        self.assertEqual({"NARRATOR": "scene"}, {name: card["narrator_strategy"] for name, card in saved.items() if "narrator_strategy" in card})

    def test_a_name_that_follows_the_link_of_another_spelling_gets_no_card(self):
        before = {"Jose": {"alias_of": "ANA"}, "ANA": LORA_OAK, "BOB": LORA_ELM}
        after = {**before, "ANA": {"alias_of": "BOB"}}
        self.assertEqual(after, get_voices_with_kept_names(before, after, ["JOSÉ", "ANA", "BOB"]))

    def test_a_run_for_one_name_says_why_it_made_no_voice(self):
        for card in (None, {"alias_of": "Lee"}):
            with self.subTest(card=card), tempfile.TemporaryDirectory() as folder, patch("builtins.print") as printed:
                saved, designed = _run_main_with_fake_llm(Path(folder), {"Lee": LORA_OAK, **({"LEE": card} if card else {})}, ["LEE", "Lee"], ["--speaker", "LEE"])
                self.assertEqual(([], LORA_OAK, "Lee"), (designed, saved["Lee"], saved["LEE"]["alias_of"]))
                self.assertIn("No new voice was made for LEE, because it uses the voice of Lee. To change the voice of both, regenerate Lee.",
                              [str(call.args[0]) for call in printed.call_args_list if call.args])

    def test_unified_card_lookup_covers_narrator_preview_chosen_line_and_single_voice(self):
        # preview_narrator finds NARRATOR when script says Narrator.
        self.open_with("NARRATOR", "Narrator", LORA_OAK)
        res = self.client.post("/api/narrator/preview", json={"strategy": "global"})
        self.assertEqual(200, res.status_code, res.text)
        self.assertEqual("warm_tenor", res.json()["selected"]["adapter_id"])

        # require_chosen_design_line and design_from_chosen_line find Jose when script says JOSÉ.
        described = {"type": "clone", "ref_audio": "designed_voices/a.wav", "ref_text": LINES[0], "description": "Warm voice.", "seed": 7}
        self.open_with("Jose", "JOSÉ", described)
        token = rv.get_book_snapshot_token(rv.get_book_snapshot(str(self.root), allow_missing_script=True, include_voices=False))
        req = rv.GeneratePersonasRequest(speaker="JOSÉ", ref_text=LINES[0], book_token=token)
        rv.require_chosen_design_line(req)
        designed = gp.design_from_chosen_line(
            {"Jose": described}, "JOSÉ", LINES[0], LINES, FakeEngine(str(self.root)), str(self.root), book_id="book"
        )
        self.assertEqual("clone", designed["JOSÉ"]["type"])

        # build_single_voice_proposal finds Jose when source_speaker is JOSÉ.
        proposal = rv.build_single_voice_proposal(
            {"Jose": LORA_OAK},
            [{"speaker": "JOSÉ", "text": "Hi."}, {"speaker": "BOB", "text": "Hey."}],
            "JOSÉ",
        )
        self.assertEqual("warm_tenor", proposal["voices"]["BOB"]["adapter_id"])

    def test_save_to_cast_and_keep_current_voices_count_match_alternate_spellings(self):
        # Finding 8(b) / issue_2: _save_voice_library_sync finds Jose for JOSÉ and NARRATOR for Narrator,
        # and refuses to copy ANNA BELL onto ANN ABELL.
        for cards, speakers, expected_cast, expected_shared in (
            ({"Jose": LORA_OAK}, ["JOSÉ"], ["JOSÉ"], []),
            ({"NARRATOR": LORA_OAK}, ["Narrator"], [], ["Narrator"]),
            ({"ANNA BELL": LORA_OAK}, ["ANNA BELL", "ANN ABELL"], ["ANNA BELL"], []),
        ):
            with self.subTest(cards=list(cards), speakers=speakers):
                self.open_with(next(iter(cards)), speakers[0], next(iter(cards.values())), *speakers[1:])
                lib_path = self.root / "voice_library.json"
                lib_path.write_text(json.dumps({"favorites": [], "casts": {"series": {"members": {}}}, "shared": {}}), encoding="utf-8")
                with patch.object(vl, "VOICE_CONFIG_PATH", str(self.root / "voice_config.json")), \
                     patch.object(vl, "SCRIPT_PATH", str(self.root / "annotated_script.json")), \
                     patch.object(vl, "VOICE_LIBRARY_PATH", str(lib_path)), \
                     patch.object(core, "VOICE_LIBRARY_PATH", str(lib_path)):
                    res = vl._save_voice_library_sync(vl.LibrarySaveRequest(cast="series", characters=speakers, cast_specific=[]))
                self.assertEqual({"cast": expected_cast, "shared": expected_shared}, res["saved"])

        # Frontend keepCurrentVoicesIfAsked uses the server's saved counts, not have.length.
        js_path = (build_frontend_js_dir() / 'app-core.js')
        harness = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');
const toasts = [];
const ctx = {
  document: { getElementById: id => id === 'voices-keep-wrap' ? {style: {display: ''}} : id === 'voices-keep-in-library' ? {checked: true} : null },
  _voicesScopeState: () => ({have: ['JOSÉ', 'ANN ABELL']}),
  _keepCastName: () => 'series',
  t: (_k, e, vals = {}) => e.replace(/\{(\w+)\}/g, (_, n) => String(vals[n])),
  showToast: (msg, level) => toasts.push({msg, level}),
  showActionError: (_m, e) => { throw e; },
  loadCastLibrary: async () => {},
  API: { post: async (url) => url.endsWith('/save') ? {status: 'saved', cast: 'series', saved: {cast: ['JOSÉ'], shared: []}} : {status: 'ok'} }
};
vm.createContext(ctx);
vm.runInContext(src.slice(src.indexOf('async function keepCurrentVoicesIfAsked()'), src.indexOf('async function generatePersonas()')), ctx);
(async () => {
  assert.strictEqual(await ctx.keepCurrentVoicesIfAsked(), true);
  assert.strictEqual(toasts.length, 1);
  assert.strictEqual(toasts[0].msg, 'Saved 1 current voices to the library as "series".');
  assert.strictEqual(toasts[0].level, 'success');
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        proc = subprocess.run(["node", "-e", harness, str(js_path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)


class Finding8AndSurvivingMutantTests(unittest.TestCase):
    """Covers Finding 8(a), both sides of Item 5 (rejected links / manual voices), and the scorer's surviving mutants."""

    def test_failed_preview_keeps_existing_voice_or_names_all_voiceless_spellings(self):
        # No spelling has a voice -> failed preview writes no dangling alias and names every voiceless spelling.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            speakers = ["Maria", "MARIA", "María"]
            with patch_family((generate_personas, elinalise_advanced_personas), "_save_generated_preview", return_value=False):
                with self.assertRaises(RuntimeError) as exc:
                    _run_main_with_fake_llm(root, {}, speakers, [])
            for name in speakers:
                self.assertIn(name, str(exc.exception))
            saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
            for name in speakers:
                self.assertNotIn("alias_of", saved.get(name, {}))

        # One spelling already has a voice -> failed preview leaves every spelling speaking with that voice.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            speakers = ["Maria", "MARIA", "María"]
            with patch_family((generate_personas, elinalise_advanced_personas), "_save_generated_preview", return_value=False):
                with self.assertRaises(RuntimeError):
                    _run_main_with_fake_llm(root, {"Maria": {}, "MARIA": LORA_OAK}, speakers, [])
            saved = json.loads((root / "voice_config.json").read_text(encoding="utf-8"))
            for name in speakers:
                self.assertEqual("MARIA", tts.get_resolved_speaker(name, saved))
                self.assertEqual(("lora", "warm_tenor"), tts.get_voice_sound(saved, name, 0))

    def test_item5_one_person_rule_and_user_rejected_link_or_hand_set_voices(self):
        # Owner's rule: unset / same-preset ANNA+Anna and JOSÉ+JOSE become one person.
        for speakers, initial in (
            (["ANNA", "Anna"], {"ANNA": RYAN, "Anna": RYAN}),
            (["JOSÉ", "JOSE"], {"JOSÉ": RYAN, "JOSE": RYAN}),
        ):
            with self.subTest(mode="merged", speakers=speakers), tempfile.TemporaryDirectory() as td:
                saved, calls = _run_main_with_fake_llm(Path(td), initial, speakers, [])
                self.assertEqual(1, len(calls))
                require_one_voice_per_person(saved, speakers, speakers)

        # User rejected link by linking Anna to BOB (both alias_of and legacy alias): both stay as they are.
        for link_field in ("alias_of", "alias"):
            # Same effective voice via BOB: --new-only designs nothing and keeps the link to BOB.
            with self.subTest(mode="rejected_link_same_voice", link_field=link_field), tempfile.TemporaryDirectory() as td:
                initial = {"BOB": LORA_OAK, "ANNA": LORA_OAK, "Anna": {link_field: "BOB"}}
                saved, calls = _run_main_with_fake_llm(Path(td), initial, ["ANNA", "Anna", "BOB"], ["--new-only"])
                self.assertEqual([], calls)
                self.assertEqual(initial, saved)
            # Different effective voice via BOB: run refuses or skips, leaving both ANNA and Anna->BOB intact.
            with self.subTest(mode="rejected_link_diff_voice", link_field=link_field), tempfile.TemporaryDirectory() as td:
                initial = {"BOB": LORA_ELM, "ANNA": LORA_OAK, "Anna": {link_field: "BOB"}}
                if link_field == "alias_of":
                    with self.assertRaises(SystemExit) as ex:
                        _run_main_with_fake_llm(Path(td), initial, ["ANNA", "Anna", "BOB"], ["--new-only"])
                    self.assertEqual(1, ex.exception.code)
                    self.assertEqual(initial, json.loads((Path(td) / "voice_config.json").read_text(encoding="utf-8")))
                else:
                    saved, calls = _run_main_with_fake_llm(Path(td), initial, ["ANNA", "Anna", "BOB"], ["--new-only"])
                    self.assertEqual([], calls)
                    self.assertEqual(initial, saved)

        # User gave each spelling its own voice by hand: both stay as they are on --new-only and on all (refused).
        for speakers, initial in (
            (["ANNA", "Anna"], {"ANNA": LORA_OAK, "Anna": LORA_ELM}),
            (["JOSÉ", "JOSE"], {"JOSÉ": LORA_OAK, "JOSE": LORA_ELM}),
        ):
            with self.subTest(mode="hand_split_new_only", speakers=speakers), tempfile.TemporaryDirectory() as td:
                saved, calls = _run_main_with_fake_llm(Path(td), initial, [*speakers, "BOB"], ["--new-only"])
                self.assertEqual(1, len(calls))
                self.assertEqual(LORA_OAK, saved[speakers[0]])
                self.assertEqual(LORA_ELM, saved[speakers[1]])
            with self.subTest(mode="hand_split_all_refused", speakers=speakers), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(SystemExit) as ex:
                    _run_main_with_fake_llm(Path(td), initial, speakers, [])
                self.assertEqual(1, ex.exception.code)
                self.assertEqual(initial, json.loads((Path(td) / "voice_config.json").read_text(encoding="utf-8")))

        # User gave both spellings their own hand-set trained voice (same voice): --new-only keeps both as they are.
        with tempfile.TemporaryDirectory() as td:
            initial = {"JOSÉ": LORA_OAK, "JOSE": LORA_OAK}
            saved, calls = _run_main_with_fake_llm(Path(td), initial, ["JOSÉ", "JOSE"], ["--new-only"])
            self.assertEqual([], calls)
            self.assertEqual(initial, saved)

    def test_a_spelling_that_the_run_links_gets_no_copy_of_the_voice(self):
        with tempfile.TemporaryDirectory() as td:
            saved, calls = _run_main_with_fake_llm(
                Path(td), {"MARIA": RYAN, "Mar\u00eda": {"alias": "MARIA"}}, ["Maria", "MARIA", "Mar\u00eda"], ["--speaker", "Maria"]
            )
            self.assertEqual(["PERSONA Maria"], calls)
            self.assertEqual({**RYAN, "alias_of": "Maria"}, {field: value for field, value in saved["MARIA"].items() if field != "seed" or "seed" in RYAN})
            self.assertEqual(["Maria"] * 3, [get_speaking_name(name, saved) for name in ("Maria", "MARIA", "Mar\u00eda")])

    def test_old_link_to_preset_target_is_also_preserved_until_named(self):
        for target_card in (RYAN, {"voice": "Serena"}):
            with self.subTest(target_card=target_card), tempfile.TemporaryDirectory() as td:
                saved, calls = _run_main_with_fake_llm(
                    Path(td), {"TOM": target_card, "PIP": {"alias": "TOM"}}, ["TOM", "PIP"], ["--new-only"]
                )
                self.assertEqual(1, len(calls))
                self.assertEqual({"alias": "TOM"}, saved["PIP"])
                self.assertEqual("TOM", tts.get_resolved_speaker("PIP", saved))

    def test_property_found_narrator_new_only_unused_spelling_and_legacy_loop_group(self):
        # Found by 20k-step property test: --new-only must not design Narrator when NARRATOR already has a voice.
        with tempfile.TemporaryDirectory() as td:
            saved, calls = _run_main_with_fake_llm(
                Path(td), {"NARRATOR": LORA_OAK}, ["Narrator", "NARRATOR", "TOM"], ["--new-only"]
            )
            self.assertEqual(["PERSONA TOM"], calls)
            self.assertEqual("NARRATOR", tts.get_resolved_speaker("Narrator", saved))
            require_one_voice_per_person(saved, ["Narrator", "NARRATOR", "TOM"], ["Narrator", "NARRATOR", "TOM"])

        # Found by Hypothesis: when Jose is being designed beside unused JOSÉ, José must join Jose (not old JOSÉ).
        with tempfile.TemporaryDirectory() as td:
            saved, calls = _run_main_with_fake_llm(
                Path(td), {"Jose": RYAN, "JOSÉ": RYAN}, ["Jose", "José"], []
            )
            self.assertEqual(1, len(calls))
            require_one_voice_per_person(saved, ["Jose", "José"], ["Jose", "José"])

        # Found by Hypothesis: a mutual legacy alias loop between two spellings of one person gets 1 voice, not 2.
        with tempfile.TemporaryDirectory() as td:
            saved, calls = _run_main_with_fake_llm(
                Path(td), {"TOM": LORA_OAK, "JOSÉ": {"alias": "Jose"}, "Jose": {"alias": "JOSÉ"}},
                ["Jose", "JOSÉ", "TOM"], [],
            )
            designed_jose = [c for c in calls if "TOM" not in c]
            self.assertEqual(1, len(designed_jose))
            require_one_voice_per_person(saved, ["Jose", "JOSÉ", "TOM"], ["Jose", "JOSÉ", "TOM"])

        # Found by 20k-step workflow: a saved link (José -> Jose) ends at a preset that has no lines. The person gets one
        # voice, and the preset gets it too, because the link stays. A voice for JOSE alone would stop the audio start (409).
        with tempfile.TemporaryDirectory() as td:
            initial = {"Jose": {"type": "custom", "voice": "Aiden", "seed": "-1"}, "Jose\u0301": {"alias_of": "Jose", "seed": -1}}
            speakers = ["Jose\u0301", "JOSE", "JOSÉ"]
            saved, calls = _run_main_with_fake_llm(Path(td), initial, speakers, ["--new-only"])
            self.assertEqual(["PERSONA JOSE"], calls)
            self.assertEqual("Jose", saved["Jose\u0301"]["alias_of"])
            self.assertEqual([True] * 3, [tts.voice_is_set(saved[get_speaking_name(name, saved)]) for name in speakers])
            require_one_voice_per_person(saved, speakers, speakers)

    def test_surviving_mutants_legacy_alias_save_guards(self):
        # Mutant 14: newly created card from generated dict strips legacy `alias`.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "voice_config.json"
            path.write_text("{}", encoding="utf-8")
            generated = {"PIP": {"alias": "TOM", "type": "clone", "ref_audio": "p.wav", "ref_text": "Hi."}}
            gp.save_generated_voice_config(str(path), generated, {}, ["PIP"], {})
            after = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("alias", after["PIP"])

        # Mutant 16: mid-run voice replacement on disk keeps the user's legacy `alias`.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "voice_config.json"
            initial = {"TOM": RYAN, "PIP": {"alias": "TOM"}}
            on_disk = {"TOM": RYAN, "PIP": {**LORA_OAK, "alias": "TOM"}}
            path.write_text(json.dumps(on_disk), encoding="utf-8")
            generated = {"PIP": {**initial["PIP"], "type": "clone", "ref_audio": "p.wav", "ref_text": "Hi."}}
            gp.save_generated_voice_config(str(path), generated, initial, ["TOM", "PIP"], {})
            after = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual("TOM", after["PIP"].get("alias"))

        # Mutant 17: mid-run edit to legacy `alias` on disk is preserved.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "voice_config.json"
            initial = {"TOM": RYAN, "BOB": SERENA, "PIP": {"alias": "TOM"}}
            on_disk = {"TOM": RYAN, "BOB": SERENA, "PIP": {"alias": "BOB"}}
            path.write_text(json.dumps(on_disk), encoding="utf-8")
            generated = {"PIP": {**initial["PIP"], "type": "clone", "ref_audio": "p.wav", "ref_text": "Hi."}}
            gp.save_generated_voice_config(str(path), generated, initial, ["TOM", "BOB", "PIP"], {})
            after = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual("BOB", after["PIP"].get("alias"))

        # Mutant 19: saving a bare preset (not voice_is_set) does NOT clear legacy `alias`.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "voice_config.json"
            initial = {"TOM": LORA_OAK, "PIP": {"alias": "TOM"}}
            path.write_text(json.dumps(initial), encoding="utf-8")
            generated = {"PIP": {"alias": "TOM", "type": "custom", "voice": "Serena"}}
            gp.save_generated_voice_config(str(path), generated, initial, ["TOM", "PIP"], {})
            after = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual("TOM", after["PIP"].get("alias"))

    def test_surviving_mutants_grouping_representative_and_alias_of_target(self):
        # Mutant 20: recovered speaker is preferred even when another spelling is configured after it.
        with tempfile.TemporaryDirectory() as td:
            initial = {
                "Maria": {**RYAN, "description": "Warm soprano.", "ref_text": LINES[0]},
                "MARIA": {**RYAN, "description": "Old note."},
            }
            saved, calls = _run_main_with_fake_llm(Path(td), initial, ["Maria", "MARIA"], ["--recovered-speaker", "Maria"])
            self.assertEqual([], calls)
            self.assertEqual(saved["Maria"]["ref_audio"], saved["MARIA"]["ref_audio"])
            self.assertIn("Old note.", [candidate.get("description") for candidate in saved["MARIA"]["candidates"]])

        # Mutant 22: saved spelling with a card is preferred over an earlier unsaved spelling.
        with tempfile.TemporaryDirectory() as td:
            kept = {**SERENA, "candidate_id": "keep"}
            initial = {"MARIA": {**RYAN, "candidates": [kept]}}
            saved, calls = _run_main_with_fake_llm(Path(td), initial, ["Maria", "MARIA"], [])
            self.assertEqual(1, len(calls))
            self.assertEqual("MARIA", tts.get_resolved_speaker("Maria", saved))
            self.assertIn(kept, saved["MARIA"]["candidates"])

        # Mutant 24: recovered narrator spelling is preferred over another configured narrator spelling.
        with tempfile.TemporaryDirectory() as td:
            initial = {
                "Narrator": {**RYAN, "description": "Calm narrator.", "ref_text": LINES[0]},
                "NARRATOR": {**RYAN, "description": "Old note."},
            }
            saved, calls = _run_main_with_fake_llm(Path(td), initial, ["Narrator", "NARRATOR"], ["--recovered-speaker", "Narrator"])
            self.assertEqual([], calls)
            self.assertEqual(saved["Narrator"]["ref_audio"], saved["NARRATOR"]["ref_audio"])

        # Mutant 31: unconfigured target of an `alias_of` link (same main key) is still designed.
        with tempfile.TemporaryDirectory() as td:
            initial = {"JOSÉ": {"alias_of": "José"}}
            saved, calls = _run_main_with_fake_llm(Path(td), initial, ["José"], [])
            self.assertEqual(1, len(calls))
            self.assertEqual("clone", saved["José"]["type"])
            self.assertEqual("José", tts.get_resolved_speaker("JOSÉ", saved))


if __name__ == "__main__":
    unittest.main()
