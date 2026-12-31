import importlib.util
import asyncio
import copy
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import core as core_module
import tts as tts_module
from routers import voice_library as voice_library_module
from routers import voices as voices_module
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES


class VoicesTests(unittest.TestCase):
    def setUp(self):
        state = copy.deepcopy(core_module.process_state)
        for value in state.values():
            value['running'] = False
        for owner, name, value in ((core_module, 'process_state', state),
                                  (voices_module, 'process_state', state),
                                  (core_module, '_task_claims', {}),
                                  (core_module, '_gpu_leases', {})):
            context = patch.object(owner, name, value)
            context.start()
            self.addCleanup(context.stop)
        for context in (patch.object(core_module, 'acquire_gpu_lock', return_value=None),
                        patch.object(core_module, 'llm_is_on_this_gpu', return_value=True)):
            context.start()
            self.addCleanup(context.stop)
        self.addCleanup(core_module.release_pending_task_claims)

    def test_persona_recovery_requires_integrity_fields(self):
        with self.assertRaises(voices_module.HTTPException) as missing:
            voices_module._validate_persona_recovery('{"description":"only"}')
        self.assertEqual(422, missing.exception.status_code)
        self.assertEqual(
            ("warm and measured", "Hello there."),
            voices_module._validate_persona_recovery(
                'prefix {"description":"warm and measured", "ref_text":"Hello there."} suffix'))

    def test_persona_recovery_saves_without_clobbering_existing_voice_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            config_path = os.path.join(tmp, "voice_config.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Hero"}]), encoding="utf-8")
            Path(config_path).write_text(json.dumps({"Hero": {"type": "custom", "voice": "Ryan"}}), encoding="utf-8")
            request = voices_module.PersonaRecoveryRequest(
                speaker="Hero", persona_json=json.dumps({"description": "steady", "ref_text": "I am ready."}))
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", config_path):
                result = asyncio.run(voices_module.recover_persona(voices_module.BackgroundTasks(), request))
            saved = json.loads(Path(config_path).read_text(encoding="utf-8"))
            self.assertEqual({"status": "saved", "speaker": "Hero"}, result)
            self.assertEqual("custom", saved["Hero"]["type"])
            self.assertEqual("steady", saved["Hero"]["description"])
            self.assertEqual("I am ready.", saved["Hero"]["ref_text"])

    def test_persona_recovery_rejects_unknown_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Hero"}]), encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path):
                with self.assertRaises(voices_module.HTTPException) as error:
                    asyncio.run(voices_module.recover_persona(voices_module.BackgroundTasks(), voices_module.PersonaRecoveryRequest(
                        speaker="Typo", persona_json='{"description":"steady", "ref_text":"I am ready."}')))
            self.assertEqual(422, error.exception.status_code)

    def test_persona_recovery_resume_queues_single_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            config_path = os.path.join(tmp, "voice_config.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Hero"}]), encoding="utf-8")
            tasks = voices_module.BackgroundTasks()
            try:
                with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", config_path), \
                     patch.object(voices_module, "check_global_gpu_lock"), \
                     patch.object(core_module, "DATA_DIR", tmp), \
                     patch.object(core_module, "claim_gpu_task", wraps=core_module.claim_gpu_task), \
                     patch.object(voices_module, "run_process"):
                    result = asyncio.run(voices_module.recover_persona(tasks, voices_module.PersonaRecoveryRequest(
                        speaker="Hero", resume=True,
                        persona_json='{"description":"steady", "ref_text":"I am ready."}')))
                self.assertEqual("resuming", result["status"])
                self.assertEqual(1, len(tasks.tasks))
                self.assertIn("--recovered-speaker", tasks.tasks[0].args[2].args[0])
            finally:
                core_module.release_pending_task_claims()

    def test_dynamic_narrator_strategy_resolves_focus_voice(self):
        narrator = {"type": "custom", "voice": "Ryan", "narrator_strategy": "focus"}
        config = {"NARRATOR": narrator, "HERO": {"type": "custom", "voice": "Serena"}}
        resolved = tts_module.resolve_narrator_voice_config(
            "NARRATOR", config, {"focus_speaker": "HERO"})
        self.assertEqual("Serena", resolved["NARRATOR"]["voice"])
        self.assertEqual("Ryan", config["NARRATOR"]["voice"])

    def test_dynamic_narrator_strategy_resolves_chapter_version(self):
        config = {"NARRATOR": {"type": "custom", "voice": "Ryan",
                                "narrator_strategy": "chapter",
                                "versions": {"battle": {"type": "custom", "voice": "Dylan"}}}}
        resolved = tts_module.resolve_narrator_voice_config(
            "NARRATOR", config, {"narrator_version": "battle"})
        self.assertEqual("Dylan", resolved["NARRATOR"]["voice"])

    def test_dynamic_narrator_strategy_accepts_title_case_narrator(self):
        config = {"Narrator": {"type": "custom", "voice": "Ryan", "narrator_strategy": "chapter",
                                "versions": {"teen": {"type": "custom", "voice": "Dylan", "age_group": "teen"}}}}
        resolved = tts_module.resolve_narrator_voice_config(
            "Narrator", config, {"narrator_version": "teen"})
        self.assertEqual("Dylan", resolved["NARRATOR"]["voice"])

    def test_dynamic_narrator_combined_strategy_honors_age_and_gender(self):
        config = {
            "NARRATOR": {"type": "custom", "voice": "Ryan", "narrator_strategy": "character_gender_age"},
            "ALICE": {"type": "custom", "voice": "Dylan", "gender": "female", "age_group": "teen"},
        }
        resolved = tts_module.resolve_narrator_voice_config(
            "NARRATOR", config, {"focus_speaker": "ALICE", "focus_gender": "male", "focus_age_group": "teen"})
        self.assertEqual("Ryan", resolved["NARRATOR"]["voice"])

    def test_dynamic_narrator_strategy_matches_gender_version(self):
        config = {"NARRATOR": {"voice": "Ryan", "narrator_strategy": "gender",
                                "versions": {"f": {"type": "custom", "voice": "Serena", "gender": "female"}}}}
        resolved = tts_module.resolve_narrator_voice_config(
            "NARRATOR", config, {"narrator_gender": "female"})
        self.assertEqual("Serena", resolved["NARRATOR"]["voice"])

    def test_empty_version_config_inherits_voice_without_nested_version_bookkeeping(self):
        for base in [{"type": "custom", "voice": "Serena", "seed": "42"},
                     {"type": "clone", "ref_audio": "reference.wav", "ref_text": "Words"}]:
            with self.subTest(base=base), tempfile.TemporaryDirectory() as tmp:
                script_path = os.path.join(tmp, "script.json")
                voice_path = os.path.join(tmp, "voices.json")
                Path(script_path).write_text(json.dumps([{"speaker": "Hero"}]))
                current = {**base, "age_group": "adult", "versions": {"old": {"voice": "Ryan"}},
                           "version_timeline": [{"from_index": 1}], "style_timeline": [],
                           "candidates": [{"voice": "Ryan"}], "active_version": "old", "active_candidate": "c"}
                Path(voice_path).write_text(json.dumps({"Hero": current}))
                with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path):
                    result = asyncio.run(voices_module.save_voice_version(
                        "Hero", voices_module.VoiceVersionRequest(version_id="teen", age_group="teen")))
                self.assertEqual({**base, "age_group": "teen"}, result["versions"]["teen"])
                saved = json.loads(Path(voice_path).read_text())["Hero"]
                self.assertEqual(result["versions"]["teen"], saved["versions"]["teen"])
                self.assertEqual(current["versions"]["old"], saved["versions"]["old"])
                self.assertEqual(current["active_version"], saved["active_version"])
                self.assertEqual(base["type"], saved["type"])

    def test_saved_version_does_not_override_card_alias_with_null_or_copy_alias(self):
        """A saved version never wipes a later alias with alias_of=None and save_voice_version omits alias (#3701)."""
        ben = {
            "type": "custom", "voice": "Eric", "alias_of": "ANNA",
            "versions": {"v1": {"type": "custom", "voice": "Eric", "alias_of": None}},
            "version_timeline": [{"from_index": 3, "version_id": "v1"}],
        }
        anna = {"type": "custom", "voice": "Ryan"}
        voices = {"BEN": ben, "ANNA": anna}
        # Lines 0..2 and line 3+ (with version v1) all resolve through BEN's alias to ANNA.
        for chunk_index in (0, 3):
            effective = tts_module.voice_config_for_chunk(voices, "BEN", chunk_index)
            resolved = tts_module.get_resolved_speaker("BEN", effective)
            self.assertEqual("ANNA", resolved, chunk_index)
            self.assertEqual("Ryan", effective[resolved]["voice"], chunk_index)
        # Explicit non-empty version alias and explicit empty-string alias clear both stay supported.
        explicit = {"type": "custom", "voice": "Eric", "versions": {"v1": {"type": "custom", "alias_of": "ANNA"}}}
        self.assertEqual("ANNA", tts_module.get_voice_config_for_version(explicit, "v1").get("alias_of"))
        cleared = {"type": "custom", "voice": "Eric", "alias_of": "ANNA",
                   "versions": {"v1": {"type": "custom", "voice": "Dylan", "alias_of": ""}}}
        self.assertEqual("", tts_module.get_voice_config_for_version(cleared, "v1").get("alias_of"))
        # A card from an old release has its link in `alias`. An empty text ends it, also beside a null.
        old = {"type": "custom", "voice": "Eric", "alias": "ANNA", "versions": {
            "ended": {"type": "custom", "alias_of": "", "alias": None}, "kept": {"type": "custom", "alias": None}}}
        self.assertIsNone(tts_module.get_voice_alias(tts_module.get_voice_config_for_version(old, "ended")))
        self.assertEqual("ANNA", tts_module.get_voice_alias(tts_module.get_voice_config_for_version(old, "kept")))
        # Saving a version from a card with alias_of=None or alias_of='ANNA' never copies alias_of into the version.
        for link in ({"alias_of": None}, {"alias_of": "ANNA"}, {"alias": "ANNA"}):
            with self.subTest(link=link), tempfile.TemporaryDirectory() as tmp:
                script_path = os.path.join(tmp, "script.json")
                voice_path = os.path.join(tmp, "voices.json")
                Path(script_path).write_text(json.dumps([{"speaker": "BEN"}, {"speaker": "ANNA"}]))
                Path(voice_path).write_text(json.dumps({
                    "BEN": {"type": "custom", "voice": "Eric", **link},
                    "ANNA": anna,
                }))
                with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path):
                    result = asyncio.run(voices_module.save_voice_version(
                        "BEN", voices_module.VoiceVersionRequest(version_id="v1", age_group="adult")))
                self.assertNotIn("alias_of", result["versions"]["v1"])
                self.assertNotIn("alias", result["versions"]["v1"])

    def test_narrator_strategy_on_title_case_survives_uppercase_card(self):
        """A strategy saved on Narrator still runs after NARRATOR gets its own card (#3843)."""
        narrator = {
            "type": "custom", "voice": "Aiden", "narrator_strategy": "gender",
            "versions": {
                "f": {"type": "custom", "voice": "Serena", "gender": "female"},
                "m": {"type": "custom", "voice": "Dylan", "gender": "male"},
            },
        }
        own = {"type": "custom", "voice": "Ryan"}
        for card in (own, {**own, "narrator_strategy": "global"}, {**own, "narrator_strategy": ""}):
            config = {"NARRATOR": card, "Narrator": narrator, "narrator": {"type": "custom", "voice": "Eric"}}
            self.assertEqual("Narrator", tts_module.get_configured_narrator_spelling(config))
            # The strategy is for Narrator. Another spelling with its own card keeps its own voice.
            for speaker, voice in (("Narrator", "Serena"), ("NARRATOR", "Ryan"), ("narrator", "Eric")):
                resolved = tts_module.resolve_narrator_voice_config(speaker, config, {"narrator_gender": "female"})
                self.assertEqual((voice, "Ryan"), (resolved[speaker]["voice"], resolved["NARRATOR"]["voice"]), speaker)
                row = {"speaker": speaker, "narrator_gender": "female"}
                name, rendered, _ = tts_module.get_chunk_render_voice_selection(config, speaker, row, 0)
                self.assertEqual(voice, rendered[name]["voice"], speaker)
        alone = tts_module.resolve_narrator_voice_config("NARRATOR", {"Narrator": narrator}, {"narrator_gender": "male"})
        self.assertEqual("Dylan", alone["NARRATOR"]["voice"])
        selection = tts_module.get_row_narrator_selection(config, {"narrator_gender": "male"}, 0)
        self.assertIsNotNone(selection)
        self.assertEqual("Dylan", selection[1]["voice"])
        # Guards: NARRATOR still wins when both hold a strategy, when NARRATOR holds an alias, or when malformed.
        both = {"NARRATOR": {"type": "custom", "voice": "Ryan", "narrator_strategy": "focus"},
                "Narrator": narrator, "HERO": {"type": "custom", "voice": "Eric"}}
        self.assertEqual("NARRATOR", tts_module.get_configured_narrator_spelling(both))
        self.assertEqual("Eric", tts_module.resolve_narrator_voice_config(
            "NARRATOR", both, {"focus_speaker": "HERO", "narrator_gender": "female"})["NARRATOR"]["voice"])
        aliased = {"NARRATOR": {"alias_of": "HERO"}, "Narrator": narrator, "HERO": {"type": "custom", "voice": "Eric"}}
        self.assertEqual("NARRATOR", tts_module.get_configured_narrator_spelling(aliased))
        malformed = {"NARRATOR": "broken", "Narrator": narrator}
        self.assertEqual("NARRATOR", tts_module.get_configured_narrator_spelling(malformed))
        self.assertIs(malformed, tts_module.resolve_narrator_voice_config("Narrator", malformed, {"narrator_gender": "female"}))

    def test_voice_versions_and_candidates_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            voice_path = os.path.join(tmp, "voices.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Hero"}, {"speaker": "NARRATOR"}]), encoding="utf-8")
            Path(voice_path).write_text("{}", encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path):
                asyncio.run(voices_module.save_voice_version(
                    "Hero", voices_module.VoiceVersionRequest(
                        version_id="teen", age_group="teen",
                        config={"type": "lora", "adapter_id": "hero-teen"})))
                asyncio.run(voices_module.add_voice_candidate(
                    "Hero", voices_module.VoiceCandidateRequest(
                        candidate_id="hero-alt", config={"type": "lora", "adapter_id": "hero-alt"})))
                selected = asyncio.run(voices_module.select_voice_version("Hero", "teen"))
                self.assertEqual("teen", selected["config"]["active_version"])
                self.assertEqual("teen", selected["config"]["age_group"])
                self.assertEqual("hero-teen", selected["config"]["adapter_id"])
                selected = asyncio.run(voices_module.select_voice_candidate("Hero", "hero-alt"))
                self.assertEqual("hero-alt", selected["config"]["active_candidate"])
                self.assertEqual("hero-alt", selected["config"]["adapter_id"])

    def test_narrator_strategy_requires_narrator_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            voice_path = os.path.join(tmp, "voices.json")
            Path(script_path).write_text(json.dumps([{"speaker": "NARRATOR"}]), encoding="utf-8")
            Path(voice_path).write_text("{}", encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path):
                result = asyncio.run(voices_module.save_narrator_strategy(
                    voices_module.NarratorStrategyRequest(strategy="chapter")))
                self.assertEqual("chapter", result["strategy"])
                self.assertEqual("chapter", json.loads(Path(voice_path).read_text())["NARRATOR"]["narrator_strategy"])

    def test_voice_version_rejects_unknown_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Hero"}]), encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", os.path.join(tmp, "voices.json")), \
                 self.assertRaises(voices_module.HTTPException) as caught:
                asyncio.run(voices_module.save_voice_version(
                    "Missing", voices_module.VoiceVersionRequest(version_id="v1")))
            self.assertEqual(404, caught.exception.status_code)

    def test_voice_candidate_can_be_deleted_and_clears_active_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            voice_path = os.path.join(tmp, "voices.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Hero"}]), encoding="utf-8")
            Path(voice_path).write_text(json.dumps({"Hero": {"candidates": [
                {"candidate_id": "alt", "type": "lora"}], "active_candidate": "alt"}}), encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path):
                result = asyncio.run(voices_module.delete_voice_candidate("Hero", "alt"))
            self.assertEqual("deleted", result["status"])
            saved = json.loads(Path(voice_path).read_text(encoding="utf-8"))["Hero"]
            self.assertEqual([], saved["candidates"])
            self.assertNotIn("active_candidate", saved)

    def test_persona_generation_can_target_one_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Hero"}]), encoding="utf-8")
            tasks = voices_module.BackgroundTasks()
            try:
                with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", os.path.join(tmp, "voices.json")), \
                     patch.object(voices_module, "check_global_gpu_lock"), \
                     patch.object(core_module, "DATA_DIR", tmp), \
                     patch.object(core_module, "claim_gpu_task", wraps=core_module.claim_gpu_task), \
                     patch_family(VOICE_ROUTE_MODULES, "project_manager", SimpleNamespace(engine=None)), \
                     patch.object(voices_module, "run_process"):
                    result = asyncio.run(voices_module.generate_personas(
                        tasks, voices_module.GeneratePersonasRequest(speaker="Hero", age_group="teen")))
                self.assertEqual("started", result["status"])
                self.assertIn("--speaker", tasks.tasks[0].args[2].args[0])
                self.assertIn("Hero", tasks.tasks[0].args[2].args[0])
                self.assertIn("--age-group", tasks.tasks[0].args[2].args[0])
                self.assertIn("teen", tasks.tasks[0].args[2].args[0])
            finally:
                core_module.release_pending_task_claims()

    def test_has_a_voice_means_a_persona_or_an_assigned_voice_not_a_bare_entry(self):
        """The Voices tab writes a default custom entry for every character on
        render, so "in voice_config" is not the test; /api/voices and
        --new-only share tts.voice_is_set."""
        import tts
        self.assertFalse(tts.voice_is_set(None))
        self.assertFalse(tts.voice_is_set({"type": "custom", "voice": "Aiden", "character_style": "", "seed": "-1"}))
        self.assertTrue(tts.voice_is_set({"type": "custom", "voice": "Aiden", "description": "warm baritone"}))
        self.assertTrue(tts.voice_is_set({"type": "custom", "ref_audio": "x.wav"}))
        self.assertTrue(tts.voice_is_set({"type": "lora", "adapter_id": "a"}))
        self.assertTrue(tts.voice_is_set({"type": "design", "description": ""}))
        with tempfile.TemporaryDirectory() as tmp:
            # Canonical book layout (get_book_snapshot reads
            # annotated_script.json + voice_config.json + state.json);
            # the listing is read-only and must not write defaults.
            root = Path(tmp)
            script_path = root / 'annotated_script.json'
            voice_path = root / 'voice_config.json'
            (root / 'state.json').write_text('{"active_book_id": "book", "book_generation": "one"}', encoding='utf-8')
            script_path.write_text(json.dumps([{"speaker": "Hero"}, {"speaker": "Bare"}, {"speaker": "New"}]), encoding="utf-8")
            voice_path.write_text(json.dumps({"Hero": {"type": "lora", "adapter_id": "a"},
                                                    "Bare": {"type": "custom", "voice": "Aiden", "seed": "-1"}}), encoding="utf-8")
            before = {p: p.read_bytes() for p in (script_path, voice_path)}
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script_path)), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(voice_path)):
                rows = {r["name"]: r["persona_pending"] for r in asyncio.run(voices_module.get_voices())}
            self.assertEqual(before, {p: p.read_bytes() for p in (script_path, voice_path)})
        self.assertEqual({"Hero": False, "Bare": True, "New": True}, rows)

    def test_persona_generation_can_be_limited_to_characters_without_a_voice(self):
        """#602: new_only reaches generate_personas.py as --new-only; the
        default regenerates everyone, as before."""
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Hero"}]), encoding="utf-8")
            commands = []
            for new_only in (True, False):
                tasks = voices_module.BackgroundTasks()
                with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", os.path.join(tmp, "voices.json")), \
                     patch.object(voices_module, "check_global_gpu_lock"), \
                     patch.object(core_module, "DATA_DIR", tmp), \
                     patch.object(core_module, "claim_gpu_task", wraps=core_module.claim_gpu_task), \
                     patch_family(VOICE_ROUTE_MODULES, "project_manager", SimpleNamespace(engine=None)), \
                     patch.object(voices_module, "run_process"):
                    asyncio.run(voices_module.generate_personas(
                        tasks, voices_module.GeneratePersonasRequest(new_only=new_only)))
                commands.append(tasks.tasks[0].args[2].args[0])
                self.assertTrue(core_module.is_task_running("persona"))
                core_module.release_pending_task_claims()
                self.assertFalse(core_module.is_task_running("persona"))
            self.assertIn("--new-only", commands[0])
            self.assertNotIn("--new-only", commands[1])
            self.assertFalse(voices_module.GeneratePersonasRequest().new_only)

    def test_voice_candidate_favorite_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            voice_path = os.path.join(tmp, "voices.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Hero"}]), encoding="utf-8")
            Path(voice_path).write_text(json.dumps({"Hero": {"candidates": [{"candidate_id": "alt"}]}}), encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path):
                result = asyncio.run(voices_module.favorite_voice_candidate(
                    "Hero", "alt", voices_module.VoiceCandidateFavoriteRequest(favorite=True)))
            self.assertTrue(result["favorite"])
            self.assertTrue(json.loads(Path(voice_path).read_text(encoding="utf-8"))["Hero"]["candidates"][0]["favorite"])

    def test_narrator_preview_reports_selected_version_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            voice_path = os.path.join(tmp, "voices.json")
            Path(script_path).write_text(json.dumps([{"speaker": "NARRATOR"}]), encoding="utf-8")
            Path(voice_path).write_text(json.dumps({"NARRATOR": {
                "voice": "Ryan", "versions": {"dramatic": {"type": "custom", "voice": "Dylan"}}}}), encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path):
                result = asyncio.run(voices_module.preview_narrator(
                    voices_module.NarratorPreviewRequest(strategy="chapter", narrator_version="dramatic")))
            self.assertEqual("Dylan", result["selected"]["voice"])
            self.assertEqual("dramatic", result["narrator_version"])
            self.assertEqual("Dylan", json.loads(Path(voice_path).read_text(encoding="utf-8"))["NARRATOR"]["versions"]["dramatic"]["voice"])

    def test_gender_marker_does_not_treat_digit_suffix_as_gender(self):
        self.assertEqual("unknown", voices_module._infer_lora_gender({"name": "voice_f1"}))
        self.assertEqual("unknown", voices_module._infer_lora_gender({"name": "voice_m1"}))
        self.assertEqual("female", voices_module._infer_lora_gender({"name": "voice_f"}))

    def test_pitch_is_not_used_as_a_gender_classifier(self):
        low = {"voice_features": {"mean_f0": 90}}
        high = {"voice_features": {"mean_f0": 260}}
        self.assertEqual("unknown", voices_module._infer_lora_gender(low))
        self.assertEqual("unknown", voices_module._infer_lora_gender(high))
        self.assertEqual(
            "female", voices_module._infer_lora_gender(
                {"description": "warm mezzo voice",
                 "voice_features": {"mean_f0": 90}}))

    def test_voice_library_mutations_hold_lock_across_load_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            library_path = os.path.join(tmp, "voice_library.json")
            Path(library_path).write_text(
                json.dumps({"shared": {}, "casts": {}}), encoding="utf-8")
            barrier = threading.Barrier(8)

            def add_cast(index):
                barrier.wait()
                voice_library_module._mutate_voice_library(
                    lambda lib: lib["casts"].update({f"cast-{index}": {"members": {}}}))

            with patch.object(core_module, "VOICE_LIBRARY_PATH", library_path), \
                 patch.object(voice_library_module, "VOICE_LIBRARY_PATH", library_path):
                threads = [threading.Thread(target=add_cast, args=(index,)) for index in range(8)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()

            saved = json.loads(Path(library_path).read_text(encoding="utf-8"))
            self.assertEqual({f"cast-{index}" for index in range(8)}, set(saved["casts"]))

    def test_ready_flag_round_trips_and_survives_a_cast_apply(self):
        item = voices_module.VoiceConfigItem(type="custom", voice="Ryan", ready=True)
        self.assertTrue(item.model_dump()["ready"])
        self.assertFalse(voices_module.VoiceConfigItem(type="custom").model_dump()["ready"])
        lib = {"shared": {}, "casts": {"c": {"members": {"ELENA": {"config": {"type": "custom", "voice": "Ryan", "ready": True}}}}}}
        current = {"ELENA": {"type": "custom", "voice": "Aiden", "ready": True},
                   "BOB": {"type": "custom", "voice": "Aiden"}}
        out, applied = voice_library_module._apply_cast_mapping(lib, "c", {"ELENA": "ELENA", "BOB": "ELENA"}, current)
        self.assertEqual(["ELENA", "BOB"], applied)
        self.assertTrue(out["ELENA"]["ready"])       # the book's own approval is kept
        self.assertNotIn("ready", out["BOB"])        # the library entry's flag never leaks

    def test_voice_config_rejects_empty_ensemble_before_save(self):
        for members in (None, [], ["  "]):
            with self.subTest(members=members), self.assertRaises(ValueError):
                voices_module.VoiceConfigItem(type="ensemble", members=members)

        configured = voices_module.VoiceConfigItem(
            type="ensemble", members=["Delna", "Vunaro"])
        self.assertEqual(["Delna", "Vunaro"], configured.members)

    def test_voice_suggestion_honors_max_lines(self):
        captured = {}
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"Hero": {"adapter_id": "voice", "reason": "fit"}}'
            ))]
        )

        def create(**kwargs):
            captured["prompt"] = kwargs["messages"][1]["content"]
            return response

        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)
        ))
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            with open(script_path, "w", encoding="utf-8") as f:
                json.dump([{"speaker": "Hero", "text": f"distinct line {i}"}
                           for i in range(12)], f)
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", os.path.join(tmp, "missing.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=[{
                     "adapter_id": "voice", "name": "Voice", "gender": "unknown",
                     "description": "neutral", "type": "lora",
                 }]), \
                 patch_family(VOICE_ROUTE_MODULES, "_make_llm_client", return_value=(client, "model")):
                voices_module._suggest_voices_impl(voices_module.SuggestVoicesRequest(max_lines=12))
        for i in range(12):
            self.assertIn(f"distinct line {i}", captured["prompt"])

    def test_generic_cast_keys_are_book_scoped(self):
        self.assertEqual(core_module.get_cast_member_key("Man", "book-01"), "man::book-01")
        self.assertEqual(core_module.get_cast_member_key("Man", "book-05"), "man::book-05")
        self.assertEqual(core_module.get_cast_member_key("Holo", "book-01"), "holo")
        with self.assertRaises(ValueError):
            core_module.get_cast_member_key("Guard", None)

    def test_cast_usage_counts_distinct_members_not_books(self):
        lib = {"shared": {}, "casts": {"series": {"members": {
            "holo": {"name": "Holo", "config": {"adapter_id": "v1"},
                     "assignments": {"b1": {"line_count": 10}, "b2": {"line_count": 20}}},
            "man::b1": {"name": "Man", "config": {"adapter_id": "v1"},
                        "assignments": {"b1": {"line_count": 3}}},
        }}}}
        usage = core_module.get_cast_adapter_usage(lib, "series")
        self.assertEqual(usage["v1"]["character_count"], 2)
        self.assertEqual(usage["v1"]["total_lines"], 33)

    def test_major_characters_get_distinct_voices_before_minor_reuse(self):
        script = ([{"speaker": "Major A", "text": f"a{i}"} for i in range(30)]
                  + [{"speaker": "Major B", "text": f"b{i}"} for i in range(25)]
                  + [{"speaker": "Man", "text": f"m{i}"} for i in range(3)])
        parsed = {"characters": [
            {"name": name, "ranked_adapter_ids": ["v1", "v2"],
             "character_style": f"style {name}", "reason": "book evidence",
             "character_gender": "unknown", "age_group": "unknown",
             "trait_evidence": "none", "trait_confidence": "unknown"}
            for name in ("Major A", "Major B", "Man")
        ]}
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(parsed)))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **_kwargs: response)))
        candidates = [
            {"adapter_id": "v1", "name": "V1", "type": "lora", "gender": "unknown", "description": ""},
            {"adapter_id": "v2", "name": "V2", "type": "lora", "gender": "unknown", "description": ""},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            with open(script_path, "w", encoding="utf-8") as f:
                json.dump(script, f)
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", os.path.join(tmp, "missing.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="book-01"), \
                 patch_family(VOICE_ROUTE_MODULES, "_load_voice_library", return_value={"shared": {}, "casts": {"series": {"members": {}}}}), \
                 patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=candidates), \
                 patch_family(VOICE_ROUTE_MODULES, "_make_llm_client", return_value=(client, "model")):
                result = voices_module._suggest_voices_impl(
                    voices_module.SuggestVoicesRequest(cast="series", max_lines=4))
        self.assertEqual(result["suggestions"]["Major A"]["adapter_id"], "v1")
        self.assertEqual(result["suggestions"]["Major B"]["adapter_id"], "v2")
        self.assertTrue(result["suggestions"]["Man"]["reused"])
        self.assertEqual(list(result["suggestions"])[0], "Major A")
        self.assertEqual(result["method"], "llm")
        self.assertEqual(result["suggestions"]["Major A"]["character_style"], "style Major A")

    def test_casting_enforces_gender_and_prefers_closest_age(self):
        script = [{"speaker": "Old Man", "text": f"He spoke wearily line {i}"} for i in range(30)]
        parsed = {"characters": [{
            "name": "Old Man", "ranked_adapter_ids": ["female_old", "male_adult", "male_old"],
            "character_style": "Weathered and deliberate", "reason": "book evidence",
            "character_gender": "female", "age_group": "young_adult", "trait_evidence": "Conflicting LLM evidence",
            "trait_confidence": "high",
        }]}
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(parsed)), finish_reason="stop")])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **_kwargs: response)))
        candidates = [
            {"adapter_id": "female_old", "name": "F", "type": "lora", "gender": "female", "age_group": "elderly", "description": ""},
            {"adapter_id": "male_adult", "name": "MA", "type": "lora", "gender": "male", "age_group": "adult", "description": ""},
            {"adapter_id": "male_old", "name": "MO", "type": "lora", "gender": "male", "age_group": "elderly", "description": ""},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            Path(script_path).write_text(json.dumps(script), encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", os.path.join(tmp, "missing.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="b1"), \
                 patch_family(VOICE_ROUTE_MODULES, "_load_voice_library", return_value={"shared": {}, "casts": {}}), \
                 patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=candidates), \
                 patch_family(VOICE_ROUTE_MODULES, "_make_llm_client", return_value=(client, "model")), \
                 patch_family(VOICE_ROUTE_MODULES, "get_current_status", return_value={"context_length": None}):
                result = voices_module._suggest_voices_impl(voices_module.SuggestVoicesRequest(max_lines=4))
        suggestion = result["suggestions"]["Old Man"]
        self.assertEqual(suggestion["adapter_id"], "male_old")
        self.assertEqual(suggestion["character_gender"], "male")
        self.assertEqual(suggestion["character_age_group"], "elderly")
        self.assertEqual(suggestion["gender_confidence"], "high")
        self.assertEqual(suggestion["age_confidence"], "high")
        self.assertIn("character label: male", suggestion["trait_evidence"])
        self.assertEqual(suggestion["llm_trait_evidence"], "Conflicting LLM evidence")
        self.assertFalse(suggestion["gender_fallback"])

    def test_lora_age_normalization(self):
        self.assertEqual(voices_module._infer_lora_age({"id": "warm_baritone_40s_m"}), "middle_aged")
        self.assertEqual(voices_module._infer_lora_age({"description": "elderly gravelly bass"}), "elderly")
        self.assertEqual(voices_module._infer_lora_age({"age": "40s"}), "middle_aged")
        self.assertEqual(voices_module._infer_lora_age({"age": 67}), "elderly")

    def test_numeric_age_boundaries_and_precedence(self):
        expected = {"aged 12": "child", "13 years old": "teen", "19-year-old": "teen",
                    "20 years old": "young_adult", "aged 39": "adult",
                    "40-year-old": "middle_aged", "aged 60": "elderly"}
        for text, group in expected.items():
            self.assertEqual(voices_module._infer_age_group(text), group, text)
        self.assertEqual(voices_module._infer_age_group("young man, aged 50"), "middle_aged")

    def test_age_parser_handles_invalid_ambiguous_and_decade_values(self):
        expected = {
            "0": "unknown", "1": "child", "67": "elderly", "120": "elderly",
            "121": "unknown", "aged 12 then aged 60": "child", "under 12": "child",
            "20s": "young_adult", "30s": "adult", "40s": "middle_aged",
            "50s": "middle_aged", "60s": "elderly", "70s": "elderly", "80s": "elderly",
            "90s": "elderly",
        }
        for text, group in expected.items():
            self.assertEqual(voices_module._infer_age_group(text), group, text)

    def test_llm_traits_replace_local_traits_only_with_stronger_authority(self):
        candidates = [
            {"adapter_id": "female", "name": "F", "type": "lora", "gender": "female",
             "age_group": "adult", "description": ""},
            {"adapter_id": "male", "name": "M", "type": "lora", "gender": "male",
             "age_group": "adult", "description": ""},
        ]

        def suggest(confidence):
            parsed = {"characters": [{
                "name": "HERO", "ranked_adapter_ids": ["male", "female"],
                "character_style": "Direct", "reason": "book evidence",
                "character_gender": "male", "age_group": "young_adult",
                "trait_evidence": "The text identifies him as male",
                "trait_confidence": confidence,
            }]}
            response = SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(parsed)), finish_reason="stop")])
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                create=lambda **_kwargs: response)))
            with tempfile.TemporaryDirectory() as tmp:
                script_path = os.path.join(tmp, "script.json")
                # The speaker LABEL carries the trait, not the dialogue. This
                # test used to give "Hero" the line "She was an old woman who
                # kept a shop" and assert Hero was therefore female and
                # elderly - encoding the inverted inference as correct. A
                # character's words describe whoever they are talking about, so
                # dialogue was removed as a trait source; the label is a
                # legitimate one and keeps this test's actual subject, which is
                # the authority ordering between local and LLM traits.
                Path(script_path).write_text(json.dumps([
                    {"speaker": "HERO",
                     "text": "She was an old woman who entered quietly."}
                ]), encoding="utf-8")
                with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", os.path.join(tmp, "missing.json")), \
                     patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="b1"), \
                     patch_family(VOICE_ROUTE_MODULES, "_load_voice_library", return_value={"shared": {}, "casts": {}}), \
                     patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=candidates), \
                     patch_family(VOICE_ROUTE_MODULES, "_make_llm_client", return_value=(client, "model")), \
                     patch_family(VOICE_ROUTE_MODULES, "get_current_status", return_value={"context_length": None}):
                    return voices_module._suggest_voices_impl(
                        voices_module.SuggestVoicesRequest(max_lines=4)
                    )["suggestions"]["HERO"]

        # "HERO" carries no gender and the dialogue is no longer a trait
        # source, so local traits are unknown. A non-authoritative LLM claim
        # must not be adopted on top of that - "unknown" is a real answer, and
        # every consumer treats it as do-not-filter, do-not-penalise.
        for confidence in ("unknown", "low"):
            suggestion = suggest(confidence)
            self.assertEqual(suggestion["character_gender"], "unknown", confidence)
        for confidence in ("medium", "high"):
            suggestion = suggest(confidence)
            self.assertEqual(suggestion["character_gender"], "male", confidence)
            self.assertEqual(suggestion["gender_confidence"], confidence)
            self.assertEqual(suggestion["character_age_group"], "young_adult", confidence)
            self.assertEqual(suggestion["age_confidence"], confidence)

    def test_mixed_llm_trait_acceptance_does_not_merge_conflicting_evidence(self):
        parsed = {"characters": [{
            "name": "King", "ranked_adapter_ids": ["male_old"],
            "character_style": "Measured", "reason": "book evidence",
            "character_gender": "female", "age_group": "elderly",
            "trait_evidence": "An elderly woman speaks", "trait_confidence": "high",
        }]}
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(parsed)), finish_reason="stop")])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **_kwargs: response)))
        candidates = [{"adapter_id": "male_old", "name": "MO", "type": "lora",
                       "gender": "male", "age_group": "elderly", "description": ""}]
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "script.json")
            Path(script_path).write_text(json.dumps([
                {"speaker": "King", "text": "The crown is mine."}
            ]), encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", os.path.join(tmp, "missing.json")), \
                 patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="b1"), \
                 patch_family(VOICE_ROUTE_MODULES, "_load_voice_library", return_value={"shared": {}, "casts": {}}), \
                 patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=candidates), \
                 patch_family(VOICE_ROUTE_MODULES, "_make_llm_client", return_value=(client, "model")), \
                 patch_family(VOICE_ROUTE_MODULES, "get_current_status", return_value={"context_length": None}):
                suggestion = voices_module._suggest_voices_impl(
                    voices_module.SuggestVoicesRequest(max_lines=4))["suggestions"]["King"]
        self.assertEqual(suggestion["character_gender"], "male")
        self.assertEqual(suggestion["character_age_group"], "elderly")
        self.assertIn("LM accepted age=elderly", suggestion["trait_evidence"])
        self.assertNotIn("elderly woman", suggestion["trait_evidence"])
        self.assertEqual(suggestion["llm_trait_evidence"], "An elderly woman speaks")

    def test_favorite_wins_from_lm_rank_two_but_not_over_a_hard_mismatch(self):
        first = {"adapter_id": "first", "gender": "male", "age_group": "adult", "description": ""}
        starred = {"adapter_id": "starred", "gender": "male", "age_group": "adult", "description": "", "favorite": True}
        traits = {"gender": "male", "gender_confidence": "high",
                  "age_group": "adult", "age_confidence": "high"}
        chosen, ranked, *_ = voices_module.get_voice_allocation(
            "", [first, starred], ["first", "starred"], traits, None, {}, "minor")
        self.assertEqual(chosen, "starred")
        self.assertEqual(ranked[0], "starred")
        # a starred voice of the wrong age (authoritative) does not jump the queue
        old_star = dict(starred, age_group="elderly")
        chosen, *_ = voices_module.get_voice_allocation(
            "", [first, old_star], ["first", "starred"], traits, None, {}, "minor")
        self.assertEqual(chosen, "first")
        # the heuristic ranker also puts favorites first within an age tier
        order = voices_module._rank_heuristic_candidates("", [first, starred], "male", "adult")
        self.assertEqual(order[0], "starred")

    def test_favorite_toggle_round_trips_through_the_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "voice_library.json")
            with patch.object(voice_library_module, "VOICE_LIBRARY_PATH", path), \
                 patch.object(core_module, "VOICE_LIBRARY_PATH", path):
                import asyncio
                first = asyncio.run(voice_library_module.voice_library_toggle_favorite("alto"))
                self.assertEqual(first, {"favorite": True, "favorites": ["alto"]})
                second = asyncio.run(voice_library_module.voice_library_toggle_favorite("alto"))
                self.assertEqual(second, {"favorite": False, "favorites": []})

    def test_low_confidence_traits_do_not_hard_filter(self):
        candidates = [
            {"adapter_id": "male", "gender": "male", "age_group": "adult", "description": ""},
            {"adapter_id": "female", "gender": "female", "age_group": "elderly", "description": ""},
        ]
        traits = {"gender": "female", "gender_confidence": "low",
                  "age_group": "elderly", "age_confidence": "low"}
        chosen, _ranked, _new, fallback, _mismatch = voices_module.get_voice_allocation(
            "", candidates, ["male", "female"], traits, None, {}, "minor")
        self.assertEqual(chosen, "male")
        self.assertFalse(fallback)

    def test_gender_fallback_and_recurring_mismatch(self):
        male = {"adapter_id": "male", "gender": "male", "age_group": "adult", "description": ""}
        traits = {"gender": "female", "gender_confidence": "high",
                  "age_group": "young_adult", "age_confidence": "high"}
        chosen, _ranked, _new, fallback, mismatch = voices_module.get_voice_allocation(
            "", [male], ["male"], traits, None, {}, "major")
        self.assertEqual(chosen, "male")
        self.assertTrue(fallback)
        self.assertFalse(mismatch)
        chosen, _ranked, is_new, _fallback, mismatch = voices_module.get_voice_allocation(
            "", [male], ["male"], traits, "male", {}, "major")
        self.assertFalse(is_new)
        self.assertTrue(mismatch)

    def test_authoritative_gender_prefers_exact_then_unknown_then_opposite(self):
        female = {"adapter_id": "female", "gender": "female", "age_group": "adult", "description": ""}
        unknown = {"adapter_id": "unknown", "gender": "unknown", "age_group": "adult", "description": ""}
        male = {"adapter_id": "male", "gender": "male", "age_group": "adult", "description": ""}
        traits = {"gender": "female", "gender_confidence": "high",
                  "age_group": "adult", "age_confidence": "high"}
        cases = [
            ([male, unknown, female], "female", False),
            ([male, unknown], "unknown", True),
            ([male], "male", True),
        ]
        for candidates, expected, expected_fallback in cases:
            chosen, _ranked, _new, fallback, _mismatch = voices_module.get_voice_allocation(
                "", candidates, [c["adapter_id"] for c in candidates],
                traits, None, {}, "major")
            self.assertEqual(chosen, expected)
            self.assertEqual(fallback, expected_fallback)

    def test_recurring_mismatch_requires_authoritative_trait_confidence(self):
        male = {"adapter_id": "male", "gender": "male", "age_group": "child", "description": ""}
        for confidence in ("unknown", "low", "medium", "high"):
            traits = {"gender": "female", "gender_confidence": confidence,
                      "age_group": "elderly", "age_confidence": confidence}
            _chosen, _ranked, _new, _fallback, mismatch = voices_module.get_voice_allocation(
                "", [male], ["male"], traits, "male", {}, "major")
            self.assertEqual(mismatch, confidence in ("medium", "high"), confidence)

    def test_character_trait_evidence_prefers_label_over_dialogue(self):
        traits = voices_module._infer_character_traits(
            "Young Man", "", ["She told her mother that the queen had arrived."])
        self.assertEqual(traits["gender"], "male")
        self.assertEqual(traits["gender_confidence"], "high")
        self.assertEqual(traits["age_group"], "young_adult")

    def test_apply_suggestion_persists_style_and_book_scoped_cast_member(self):
        candidate = {"adapter_id": "v1", "name": "V1", "type": "lora",
                     "gender": "unknown", "description": ""}
        suggestion = {"adapter_id": "v1", "character_style": "Brief wary delivery", "book_id": "book-05",
                      "priority": "minor", "reason": "small suspicious role",
                      "character_gender": "male", "character_age_group": "adult",
                      "voice_gender": "male", "voice_age_group": "middle_aged",
                      "gender_confidence": "high", "age_confidence": "medium",
                      "trait_evidence": "label evidence", "local_trait_evidence": "label evidence",
                      "llm_trait_evidence": "", "gender_fallback": False,
                      "existing_trait_mismatch": True}
        with tempfile.TemporaryDirectory() as tmp:
            voice_path = os.path.join(tmp, "voice_config.json")
            library_path = os.path.join(tmp, "voice_library.json")
            with open(library_path, "w", encoding="utf-8") as f:
                json.dump({"shared": {}, "casts": {"series": {"members": {}}}}, f)
            with patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_LIBRARY_PATH", library_path), \
                 patch.object(core_module, "VOICE_LIBRARY_PATH", library_path), \
                 patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="book-05"), \
                 patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", return_value={"Man": 4}), \
                 patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=[candidate]):
                result = voices_module._apply_voice_suggestions({"Man": suggestion}, "series")
            voice = json.loads(Path(voice_path).read_text(encoding="utf-8"))
            library = json.loads(Path(library_path).read_text(encoding="utf-8"))
        self.assertEqual(voice["Man"]["character_style"], "Brief wary delivery")
        self.assertEqual("v1", voice["Man"]["persona_voice_audit"]["voice_adapter_id"])
        self.assertEqual("small suspicious role", voice["Man"]["persona_voice_audit"]["suggestion_reason"])
        for field in core_module.get_trait_assignment_metadata(suggestion):
            self.assertEqual(voice["Man"][field], suggestion[field], field)
        member = library["casts"]["series"]["members"]["man::book-05"]
        self.assertEqual(member["config"]["adapter_id"], "v1")
        for field in core_module.get_trait_assignment_metadata(suggestion):
            self.assertEqual(member["config"][field], suggestion[field], field)
            self.assertEqual(member["assignments"]["book-05"][field], suggestion[field], field)
        self.assertEqual(member["assignments"]["book-05"]["character_style"], "Brief wary delivery")
        self.assertEqual(member["assignments"]["book-05"]["character_gender"], "male")
        self.assertEqual(member["assignments"]["book-05"]["age_confidence"], "medium")
        self.assertTrue(member["assignments"]["book-05"]["existing_trait_mismatch"])
        self.assertEqual(result["adapter_usage"]["v1"]["character_count"], 1)

    def test_cast_apply_uses_book_specific_style(self):
        assignment_traits = {
            "character_gender": "female", "character_age_group": "adult",
            "voice_gender": "female", "voice_age_group": "middle_aged",
            "trait_evidence": "book five evidence", "local_trait_evidence": "local evidence",
            "llm_trait_evidence": "LM evidence", "gender_confidence": "high",
            "age_confidence": "medium", "gender_fallback": False,
            "existing_trait_mismatch": True,
        }
        lib = {"shared": {}, "casts": {"series": {"members": {"holo": {
            "name": "Holo", "config": {"type": "lora", "adapter_id": "v1",
                                         "character_style": "default style",
                                         "character_gender": "female",
                                         "character_age_group": "young_adult"},
            "assignments": {"book-05": {"character_style": "book five style",
                                           **assignment_traits}},
        }}}}}
        config, applied = voice_library_module._apply_cast_mapping(
            lib, "series", {"Holo": "holo"}, {}, book_id="book-05")
        self.assertEqual(applied, ["Holo"])
        self.assertEqual(config["Holo"]["character_style"], "book five style")
        self.assertEqual(config["Holo"]["character_age_group"], "adult")
        self.assertEqual(config["Holo"]["age_confidence"], "medium")
        self.assertEqual(config["Holo"]["trait_evidence"], "book five evidence")
        for field, value in assignment_traits.items():
            self.assertEqual(config["Holo"][field], value, field)

    def test_cast_apply_never_imports_source_book_approvals(self):
        # #1802: approvals are per book. A different effective voice/persona
        # resets them; an unchanged one keeps the TARGET's own review.
        source = {"type": "lora", "adapter_id": "v1", "description": "warm", "ref_text": "hi",
                  "voice_status": "approved", "persona_status": "approved"}
        lib = {"shared": {}, "casts": {"series": {"members": {"holo": {"name": "Holo", "config": source}}}}}
        apply = lambda current: voice_library_module._apply_cast_mapping(
            lib, "series", {"Holo": "holo"}, {"Holo": current} if current is not None else {},
            book_id="b2")[0]["Holo"]
        changed = apply({"type": "lora", "adapter_id": "old", "description": "cold", "ref_text": "yo",
                         "voice_status": "unassigned", "persona_status": "unreviewed"})
        self.assertEqual(("unassigned", "unreviewed"), (changed["voice_status"], changed["persona_status"]))
        self.assertEqual("v1", changed["adapter_id"])
        # Previously approved here for a different voice: that review no longer applies.
        replaced = apply({"type": "lora", "adapter_id": "old", "description": "cold", "ref_text": "yo",
                          "voice_status": "approved", "persona_status": "approved"})
        self.assertEqual(("unassigned", "unreviewed"), (replaced["voice_status"], replaced["persona_status"]))
        fresh = apply(None)
        self.assertEqual(("unassigned", "unreviewed"), (fresh["voice_status"], fresh["persona_status"]))
        # Same effective voice and persona: the target's own review stands, whatever the source says.
        same = apply({"type": "lora", "adapter_id": "v1", "description": "warm", "ref_text": "hi",
                      "voice_status": "assigned", "persona_status": "reviewed"})
        self.assertEqual(("assigned", "reviewed"), (same["voice_status"], same["persona_status"]))
        # Voice unchanged, persona text changed: only the persona review resets.
        mixed = apply({"type": "lora", "adapter_id": "v1", "description": "cold", "ref_text": "hi",
                       "voice_status": "approved", "persona_status": "approved"})
        self.assertEqual(("approved", "unreviewed"), (mixed["voice_status"], mixed["persona_status"]))
        # Provenance is not a review decision: a catalog persona stays "generated".
        source.update(persona_status="generated", voice_status="assigned")
        provenance = apply(None)
        self.assertEqual(("assigned", "generated"), (provenance["voice_status"], provenance["persona_status"]))

    def test_legacy_generic_cast_member_is_not_auto_matched(self):
        lib = {"shared": {}, "casts": {"series": {"members": {
            "man": {"name": "Man", "config": {"type": "lora", "adapter_id": "v1"}}
        }}}}
        self.assertNotIn("man", voice_library_module._cast_match_pool(lib, "series", "book-05"))

    def test_numbered_generic_cast_keys_are_book_scoped(self):
        self.assertEqual(core_module.get_cast_member_key("Man 1", "b5"), "man 1::b5")
        self.assertEqual(core_module.get_cast_member_key("Guard #2", "b5"), "guard #2::b5")

    def test_shared_narrator_is_reused_and_counted(self):
        lib = {"shared": {"narrator": {"name": "Narrator", "config": {"adapter_id": "v1"},
                                         "assignments": {"b1": {"line_count": 100}}}},
               "casts": {"series": {"members": {}}}}
        self.assertEqual(core_module.get_cast_adapter_usage(lib, "series")["v1"]["character_count"], 1)
        self.assertIs(core_module.get_cast_storage_pool(lib, "series", "Narrator"), lib["shared"])

    def test_bulk_generic_mapping_resolves_per_book_member(self):
        lib = {"shared": {}, "casts": {"series": {"members": {
            "man::b1": {"name": "Man", "config": {"adapter_id": "v1"}, "generic": True,
                         "book_id": "b1", "assignments": {"b1": {"character_style": "one"}}},
            "man::b5": {"name": "Man", "config": {"adapter_id": "v2"}, "generic": True,
                         "book_id": "b5", "assignments": {"b5": {"character_style": "five"}}},
        }}}}
        config, _ = voice_library_module._apply_cast_mapping(
            lib, "series", {"Man": "man::b1"}, {}, chars={"Man": 2}, book_id="b5")
        self.assertEqual(config["Man"]["adapter_id"], "v2")
        self.assertEqual(config["Man"]["character_style"], "five")

    def test_cast_member_matches_by_remembered_label_and_alias(self):
        lib = {"shared": {}, "casts": {"series": {"members": {
            "ventari vunaro": {"name": "VENTARI VUNARO", "known_as": ["VENTARI VUNARO", "Vunaro"],
                               "config": {"type": "lora", "adapter_id": "v1"}},
            "lea": {"name": "LEA", "config": {"type": "lora", "adapter_id": "v2"}},
        }}}}
        aliases = {"VENTO": "VENTARI VUNARO"}
        pool = voice_library_module._cast_match_pool(lib, "series", "b2", aliases=aliases)
        self.assertEqual(pool["ventari vunaro"]["labels"], ["VENTARI VUNARO", "Vunaro", "VENTO"])
        # A legacy member without known_as answers to its name only.
        self.assertEqual(pool["lea"]["labels"], ["LEA"])
        by_char = {p["character"]: p["match"] for p in voice_library_module._build_match_proposals(
            {"VUNARO": 50, "Vento": 3, "Leau": 2, "NELORA": 9}, pool)}
        self.assertEqual((by_char["VUNARO"]["key"], by_char["VUNARO"]["score"], by_char["VUNARO"]["via"]),
                         ("ventari vunaro", 1.0, "known_as"))
        self.assertTrue(by_char["VUNARO"]["exact"])
        self.assertEqual((by_char["Vento"]["key"], by_char["Vento"]["via"]), ("ventari vunaro", "alias"))
        self.assertEqual((by_char["Leau"]["key"], by_char["Leau"]["via"]), ("lea", "name"))
        self.assertFalse(by_char["Leau"]["exact"])
        self.assertIsNone(by_char["NELORA"])

    def test_applying_a_cast_remembers_the_new_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            library_path = os.path.join(tmp, "voice_library.json")
            with open(library_path, "w", encoding="utf-8") as f:
                json.dump({"shared": {"narrator": {"name": "Narrator", "config": {}}},
                           "casts": {"series": {"members": {
                               "vunaro": {"name": "Vunaro", "config": {"adapter_id": "v1"}},
                               "man 1::b1": {"name": "Man 1", "generic": True, "book_id": "b1",
                                             "config": {"adapter_id": "v3"}},
                           }}}}, f)
            mapping = {"VENTARI VUNARO": "vunaro", "Man 2": "man 1::b1", "Chronicler": "narrator",
                       "Ghost": "missing-key"}
            with patch.object(voice_library_module, "VOICE_LIBRARY_PATH", library_path), \
                 patch.object(core_module, "VOICE_LIBRARY_PATH", library_path):
                for _ in range(2):  # idempotent
                    voice_library_module._remember_applied_labels(
                        "series", mapping, ["VENTARI VUNARO", "Man 2", "Chronicler", "Ghost"])
            with open(library_path, encoding="utf-8") as f:
                lib = json.load(f)
            self.assertEqual(lib["casts"]["series"]["members"]["vunaro"]["known_as"],
                             ["Vunaro", "VENTARI VUNARO"])
            # Generic labels are not identities and are never remembered.
            self.assertNotIn("known_as", lib["casts"]["series"]["members"]["man 1::b1"])
            self.assertEqual(lib["shared"]["narrator"]["known_as"], ["Narrator", "Chronicler"])
            # The next book's match sees the remembered label as exact.
            pool = voice_library_module._cast_match_pool(lib, "series", "b3", aliases={})
            match = voice_library_module._build_match_proposals({"Ventari Vunaro": 1}, pool)[0]["match"]
            self.assertEqual((match["key"], match["exact"], match["via"]), ("vunaro", True, "known_as"))

    def test_library_entry_records_known_as_and_tolerates_legacy_entries(self):
        entry = core_module._make_library_entry("Holo", {"type": "lora"}, 3, "b1")
        self.assertEqual(entry["known_as"], ["Holo"])
        resaved = core_module._make_library_entry("HOLO", {"type": "lora"}, 5, "b2", existing=entry)
        self.assertEqual(resaved["known_as"], ["Holo"])  # same identity, different casing
        self.assertEqual(core_module.get_member_labels({"name": "Holo"}), ["Holo"])
        self.assertEqual(core_module.add_known_label(["Holo"], "Man 1"), ["Holo"])

    def test_voice_library_folds_dotless_i_consistently_with_speaker_identity(self):
        for lower_name, upper_name in (("Ayşe", "AYŞE"), ("Kılıç", "KILIÇ")):
            with self.subTest(pair=(lower_name, upper_name)):
                self.assertEqual(1.0, voice_library_module._name_similarity(lower_name, upper_name))
                # The stored key keeps main's lower() bytes; the speaker it names is shared.
                self.assertEqual(
                    core_module.get_cast_member_identity(core_module.get_cast_member_key(lower_name, None)),
                    core_module.get_cast_member_identity(core_module.get_cast_member_key(upper_name, None)),
                )
                self.assertEqual([lower_name], core_module.add_known_label([lower_name], upper_name))
                member_key = core_module.get_cast_member_key(lower_name, None)
                lib = {"shared": {}, "casts": {"series": {"members": {
                    member_key: {"name": lower_name, "config": {"type": "lora", "adapter_id": "v1"}}
                }}}}
                pool = voice_library_module._cast_match_pool(lib, "series", "b2", aliases={})
                match = voice_library_module._build_match_proposals({upper_name: 4}, pool)[0]["match"]
                self.assertEqual((member_key, 1.0, True, "name"),
                                 (match["key"], match["score"], match["exact"], match["via"]))
        self.assertNotEqual(
            core_module.get_cast_member_identity(core_module.get_cast_member_key("Kılıç", None)),
            core_module.get_cast_member_identity(core_module.get_cast_member_key("Kalıç", None)),
        )
        self.assertLess(voice_library_module._name_similarity("Kılıç", "Kalıç"), 0.999)

    def test_stale_suggestion_is_rejected(self):
        with patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=[]), \
             patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", return_value={"Narrator": 2}), \
             patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="book-b"):
            with self.assertRaisesRegex(Exception, "different book"):
                voices_module._apply_voice_suggestions(
                    {"Narrator": {"adapter_id": "v1", "book_id": "book-a"}}, None)

    def test_apply_narrator_suggestion_uses_shared_pool(self):
        candidate = {"adapter_id": "v1", "name": "V1", "type": "lora",
                     "gender": "unknown", "description": ""}
        suggestion = {"adapter_id": "v1", "book_id": "b1",
                      "character_style": "steady", "priority": "major"}
        with tempfile.TemporaryDirectory() as tmp:
            voice_path = os.path.join(tmp, "voice.json")
            library_path = os.path.join(tmp, "library.json")
            Path(library_path).write_text(
                json.dumps({"shared": {}, "casts": {"series": {"members": {}}}}), encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path), \
                 patch_family(VOICE_ROUTE_MODULES, "VOICE_LIBRARY_PATH", library_path), \
                 patch.object(core_module, "VOICE_LIBRARY_PATH", library_path), \
                 patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="b1"), \
                 patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", return_value={"Narrator": 100}), \
                 patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=[candidate]):
                voices_module._apply_voice_suggestions({"Narrator": suggestion}, "series")
            library = json.loads(Path(library_path).read_text(encoding="utf-8"))
        self.assertEqual(library["shared"]["narrator"]["config"]["adapter_id"], "v1")
        self.assertNotIn("narrator", library["casts"]["series"]["members"])

    def test_persona_to_voice_audit_can_be_updated_without_clobbering_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, "annotated_script.json")
            voice_path = os.path.join(tmp, "voice_config.json")
            Path(script_path).write_text(json.dumps([{"speaker": "Man"}]), encoding="utf-8")
            Path(voice_path).write_text(json.dumps({"Man": {
                "persona_voice_audit": {"voice_adapter_id": "old", "persona_ref": "p1"}}}), encoding="utf-8")
            request = voices_module.PersonaVoiceAuditRequest(suggestion_reason="corrected")
            with patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", script_path), \
                    patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path):
                result = asyncio.run(voices_module.update_persona_voice_audit("Man", request))
            self.assertEqual("corrected", result["persona_voice_audit"]["suggestion_reason"])
            self.assertEqual("old", result["persona_voice_audit"]["voice_adapter_id"])
            self.assertEqual("p1", result["persona_voice_audit"]["persona_ref"])

    def test_prompt_construction_errors_return_marked_copy_without_calling_model(self):
        from unittest.mock import Mock
        fake_llama = SimpleNamespace(Llama=object, llama_supports_gpu_offload=lambda: True)
        path = Path(__file__).resolve().parent.parent.parent / "llm_enricher.py"
        with patch.dict(sys.modules, {"llama_cpp": fake_llama}):
            spec = importlib.util.spec_from_file_location("test_llm_enricher_prompt_errors", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        enricher = module.LLMEnricher.__new__(module.LLMEnricher)
        enricher.fields = ["emotional_tone"]
        enricher.llm = Mock(return_value={"choices": [{"text": '{"emotional_tone":"calm"}'}]})
        for field in ("start", "end"):
            for value in (None, "bad timestamp", [], {}):
                with self.subTest(field=field, value=value):
                    chunk = {"text": "Keep this original.", "speaker": "Alice",
                             "start": 0.0, "end": 1.0, "user_metadata": {"keep": True}}
                    chunk[field] = value
                    original = json.loads(json.dumps(chunk))
                    with self.assertLogs(module.logger, level="ERROR") as logs:
                        result = enricher.enrich_transcript_chunk(chunk)
                    self.assertEqual({**original, "_enrichment_failed": True}, result)
                    self.assertIsNot(chunk, result)
                    self.assertEqual(original, chunk)
                    self.assertTrue(any("Error during LLM enrichment" in line for line in logs.output))
                    enricher.llm.assert_not_called()
        chunk = {"text": "A valid line.", "speaker": "Alice", "start": 0.0, "end": 1.0}
        result = enricher.enrich_transcript_chunk(chunk)
        self.assertEqual({**chunk, "emotional_tone": "calm"}, result)
        enricher.llm.assert_called_once()
        self.assertIn("Start Time: 0.00s", enricher.llm.call_args.args[0])
        self.assertEqual({"max_tokens": 150, "stop": ["</s>"], "temperature": 0.7}, enricher.llm.call_args.kwargs)
        self.assertNotIn("emotional_tone", chunk)

    def test_selective_enrichment_prompt(self):
        fake_llama = SimpleNamespace(Llama=object, llama_supports_gpu_offload=lambda: True)
        path = Path(__file__).resolve().parent.parent.parent / "llm_enricher.py"
        with patch.dict(sys.modules, {"llama_cpp": fake_llama}):
            spec = importlib.util.spec_from_file_location("test_llm_enricher", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        enricher = module.LLMEnricher.__new__(module.LLMEnricher)
        enricher.fields = ["emotional_tone"]
        prompt = enricher._create_prompt({"text": "hello", "start": 0, "end": 1})
        self.assertIn("emotional_tone", prompt)
        self.assertNotIn("speaker_attribution", prompt)
        self.assertNotIn("narration_style", prompt)
        self.assertEqual(
            enricher._parse_llm_output('{"emotional_tone": "calm"}')["emotional_tone"],
            "calm",
        )

    def test_enrichment_write_failure_preserves_previous_output(self):
        fake_llama = SimpleNamespace(Llama=object, llama_supports_gpu_offload=lambda: True)
        path = Path(__file__).resolve().parent.parent.parent / "llm_enricher.py"
        with patch.dict(sys.modules, {"llama_cpp": fake_llama}):
            spec = importlib.util.spec_from_file_location("test_llm_enricher_atomic", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp, "enriched.json")
            output.write_text('[{"old": true}]')
            with patch.object(module.os, "replace", side_effect=OSError("rename failed")):
                with self.assertRaisesRegex(OSError, "rename failed"):
                    module.save_enriched_transcript([{"new": True}], str(output))
            self.assertEqual('[{"old": true}]', output.read_text())
            self.assertEqual(["enriched.json"], sorted(p.name for p in Path(tmp).iterdir()))


class VoiceMetadataIdentityTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.script = Path(directory.name)/'script.json'
        self.config = Path(directory.name)/'voices.json'
        self.script.write_text(json.dumps([{'speaker': 'Hero', 'text': 'Hello.'}]), encoding='utf-8')
        self.config.write_text(json.dumps({'Hero': {'type': 'custom', 'voice': 'Ryan',
            'candidates': [{'candidate_id': 'other', 'type': 'custom', 'voice': 'Serena'}]},
            'Unrelated': {'voice': 'Dylan'}}), encoding='utf-8')
        self.script_bytes = self.script.read_bytes()
        for field, path in (('SCRIPT_PATH', self.script), ('VOICE_CONFIG_PATH', self.config)):
            patcher = patch_family(VOICE_ROUTE_MODULES, field, str(path))
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)
        api = FastAPI()
        api.include_router(voices_module.router)
        self.client = TestClient(api)
        self.addCleanup(self.client.close)

    def test_explicit_version_age_wins_nested_config_on_save_and_select(self):
        for index, nested_age in enumerate((None, 7, [], {}, '', 'elderly')):
            with self.subTest(nested_age=nested_age):
                version = 'v' + str(index)
                payload = {'version_id': version, 'age_group': 'teen',
                           'config': {'type': 'custom', 'voice': 'Serena', 'age_group': nested_age}}
                before = json.dumps(payload)
                response = self.client.post('/api/voices/Hero/versions', json=payload)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual('teen', response.json()['versions'][version]['age_group'])
                selected = self.client.post('/api/voices/Hero/versions/'+version+'/select')
                self.assertEqual(200, selected.status_code, selected.text)
                self.assertEqual('teen', selected.json()['config']['age_group'])
                stored = json.loads(self.config.read_text())
                self.assertEqual('teen', stored['Hero']['versions'][version]['age_group'])
                self.assertEqual('Serena', stored['Hero']['voice'])
                self.assertEqual({'voice': 'Dylan'}, stored['Unrelated'])
                self.assertEqual(before, json.dumps(payload))
        self.assertEqual(self.script_bytes, self.script.read_bytes())
        before = self.config.read_bytes()
        rejected = self.client.post('/api/voices/Hero/versions',
                                    json={'version_id': 'bad', 'age_group': None, 'config': {}})
        self.assertEqual(422, rejected.status_code)
        self.assertEqual(before, self.config.read_bytes())

    def test_explicit_candidate_id_supports_replace_select_favorite_and_delete(self):
        for index, nested_id in enumerate(('other', None, [], {}, 7)):
            with self.subTest(nested_id=nested_id):
                payload = {'candidate_id': 'wanted', 'config': {
                    'candidate_id': nested_id, 'type': 'custom', 'voice': 'Dylan',
                    'character_style': 'variant '+str(index)}}
                before = json.dumps(payload)
                response = self.client.post('/api/voices/Hero/candidates', json=payload)
                self.assertEqual(200, response.status_code, response.text)
                candidates = response.json()['candidates']
                self.assertEqual(1, len([c for c in candidates if c['candidate_id']=='wanted']))
                self.assertEqual({'candidate_id': 'other', 'type': 'custom', 'voice': 'Serena'},
                                 next(c for c in candidates if c['candidate_id']=='other'))
                selected = self.client.post('/api/voices/Hero/candidates/wanted/select')
                self.assertEqual(200, selected.status_code, selected.text)
                self.assertEqual('wanted', selected.json()['config']['active_candidate'])
                self.assertEqual('variant '+str(index), selected.json()['config']['character_style'])
                favorite = self.client.post('/api/voices/Hero/candidates/wanted/favorite', json={'favorite': True})
                self.assertEqual(200, favorite.status_code, favorite.text)
                self.assertTrue(favorite.json()['favorite'])
                stored = json.loads(self.config.read_text())
                self.assertTrue(next(c for c in stored['Hero']['candidates'] if c['candidate_id']=='wanted')['favorite'])
                self.assertEqual(before, json.dumps(payload))
        deleted = self.client.delete('/api/voices/Hero/candidates/wanted')
        self.assertEqual(200, deleted.status_code, deleted.text)
        stored = json.loads(self.config.read_text())
        # Each save replaced the voice in use, so Use kept that voice under an id of its own.
        self.assertEqual([None, 'variant 0', 'variant 1', 'variant 2', 'variant 3'],
                         [c.get('character_style') for c in stored['Hero']['candidates']])
        self.assertEqual('other', stored['Hero']['candidates'][0]['candidate_id'])
        self.assertNotIn('active_candidate', stored['Hero'])
        self.assertEqual({'voice': 'Dylan'}, stored['Unrelated'])
        self.assertEqual(self.script_bytes, self.script.read_bytes())


class VoiceListShapeTests(unittest.TestCase):
    def test_wrong_top_level_script_shapes_refuse_without_writes(self):
        # Canonical layout: get_book_snapshot reads annotated_script.json
        # + voice_config.json (+ state.json), not script.json/voices.json.
        # A present wrong-shape script is fail-closed 400; a missing
        # script stays the ordinary empty roster (200 []).
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        api = FastAPI()
        api.include_router(voices_module.router)
        with tempfile.TemporaryDirectory() as tmp, TestClient(api) as client:
            root = Path(tmp)
            script = root / 'annotated_script.json'
            config = root / 'voice_config.json'
            (root / 'state.json').write_text('{"active_book_id": "book", "book_generation": "one"}')
            config.write_text('{"Hero": {"type": "lora", "adapter_id": "a"}}')
            original_config = config.read_bytes()
            with patch_family(VOICE_ROUTE_MODULES, 'SCRIPT_PATH', str(script)), \
                 patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(config)):
                # Missing script: ordinary empty roster, no writes.
                script.unlink(missing_ok=True)
                response = client.get('/api/voices')
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual([], response.json())
                self.assertEqual(original_config, config.read_bytes())
                for value in ({'speaker': 'Hero'}, 'Hero', 7, True, None):
                    with self.subTest(value=value):
                        script.write_text(json.dumps(value))
                        original_script = script.read_bytes()
                        response = client.get('/api/voices')
                        self.assertEqual(400, response.status_code, response.text)
                        self.assertEqual(original_script, script.read_bytes())
                        self.assertEqual(original_config, config.read_bytes())

    def test_non_object_rows_do_not_hide_valid_speakers_or_change_source(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        api = FastAPI()
        api.include_router(voices_module.router)
        with tempfile.TemporaryDirectory() as tmp, TestClient(api) as client:
            root = Path(tmp)
            script = root / 'annotated_script.json'
            config = root / 'voice_config.json'
            (root / 'state.json').write_text('{"active_book_id": "book", "book_generation": "one"}')
            script.write_text(json.dumps([None, 'bad', 7, True, [],
                {'speaker': 'Hero'}, {'type': 'Narrator'}, {'speaker': 'Hero'}]))
            original_script = script.read_bytes()
            voice = {'type': 'lora', 'adapter_id': 'a', 'extra': {'preserve': 1}}
            config.write_text(json.dumps({'Hero': voice}))
            original_config = config.read_bytes()
            with patch_family(VOICE_ROUTE_MODULES, 'SCRIPT_PATH', str(script)), \
                 patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(config)):
                response = client.get('/api/voices')
            self.assertEqual(200, response.status_code)
            # Narrator first, then most lines (owner 2026-10-09); these rows have no text, so 0 lines.
            self.assertEqual([{'name': 'Narrator', 'config': {}, 'line_count': 0, 'persona_pending': True},
                {'name': 'Hero', 'config': voice, 'line_count': 0, 'persona_pending': False}], response.json())
            self.assertEqual(original_script, script.read_bytes())
            self.assertEqual(original_config, config.read_bytes())

    def test_wrong_config_shapes_refuse_without_overwriting_file(self):
        # Present-but-wrong-shape voice config is fail-closed 400 with
        # bytes unchanged (not 200 + empty config); missing/empty config
        # stays the ordinary unconfigured roster.
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        api = FastAPI()
        api.include_router(voices_module.router)
        with tempfile.TemporaryDirectory() as tmp, TestClient(api) as client:
            root = Path(tmp)
            script = root / 'annotated_script.json'
            config = root / 'voice_config.json'
            (root / 'state.json').write_text('{"active_book_id": "book", "book_generation": "one"}')
            script.write_text('[{"speaker":"Hero"}]')
            original_script = script.read_bytes()
            with patch_family(VOICE_ROUTE_MODULES, 'SCRIPT_PATH', str(script)), \
                 patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(config)):
                # Missing config file: ordinary unconfigured roster.
                config.unlink(missing_ok=True)
                response = client.get('/api/voices')
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual([{'name': 'Hero', 'config': {}, 'line_count': 0,
                    'persona_pending': True}], response.json())
                self.assertFalse(config.exists())
                # Empty object config: same ordinary roster, bytes unchanged.
                config.write_text('{}')
                original_config = config.read_bytes()
                response = client.get('/api/voices')
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual([{'name': 'Hero', 'config': {}, 'line_count': 0,
                    'persona_pending': True}], response.json())
                self.assertEqual(original_config, config.read_bytes())
                for value in ([], ['bad'], 'bad', 7, True, None):
                    with self.subTest(value=value):
                        config.write_text(json.dumps(value))
                        original_config = config.read_bytes()
                        response = client.get('/api/voices')
                        self.assertEqual(400, response.status_code, response.text)
                        self.assertEqual(original_script, script.read_bytes())
                        self.assertEqual(original_config, config.read_bytes())


class MalformedFieldShapeTests(unittest.TestCase):
    def _client(self, root, stack):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        script = root / 'annotated_script.json'
        config = root / 'voice_config.json'
        (root / 'state.json').write_text('{"active_book_id": "book", "book_generation": "one"}')
        api = FastAPI()
        api.include_router(voices_module.router)
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, 'SCRIPT_PATH', str(script)))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(config)))
        return stack.enter_context(TestClient(api)), script, config

    def test_malformed_active_description_and_trait_shapes_refuse_400(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            cases = [
                ('active_description_int', [{"speaker": "Hero"}], {"Hero": {"type": "custom", "description": 123}}),
                ('active_description_list', [{"speaker": "Hero"}], {"Hero": {"type": "custom", "description": ["x"]}}),
                ('gender_list', [{"speaker": "Hero", "speaker_gender": ["male"], "speaker_age_group": "adult"}], {}),
                ('age_list', [{"speaker": "Hero", "speaker_gender": "male", "speaker_age_group": ["adult"]}], {}),
                ('gender_only', [{"speaker": "Hero", "speaker_gender": "male"}], {}),
                ('legacy_type_gender_list', [{"type": "Hero", "speaker_gender": ["male"], "speaker_age_group": "adult"}], {}),
                ('whitespace_speaker_gender_list', [{"speaker": "  ", "speaker_gender": ["male"], "speaker_age_group": "adult"}], {}),
            ]
            for label, script_rows, voice in cases:
                with self.subTest(case=label):
                    script.write_text(json.dumps(script_rows))
                    config.write_text(json.dumps(voice))
                    before = {p: p.read_bytes() for p in (script, config)}
                    response = client.get('/api/voices')
                    self.assertEqual(400, response.status_code, response.text)
                    self.assertEqual(before, {p: p.read_bytes() for p in (script, config)})

    def test_unconsumed_trait_and_noncustom_description_controls(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            # Age-only rows are ignored by both consumers (gender absent).
            script.write_text(json.dumps([{"speaker": "Hero", "speaker_age_group": ["adult"]}]))
            config.write_text('{}')
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            # Speakerless gender metadata is consumed by neither consumer.
            script.write_text(json.dumps([{"speaker_gender": ["male"], "speaker_age_group": "adult"}]))
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([], response.json())
            # Non-custom unused numeric description stays readable and
            # byte-preserved; only custom description is consumed.
            script.write_text(json.dumps([{"speaker": "Hero"}]))
            config.write_text(json.dumps({"Hero": {"type": "lora", "adapter_id": "a", "description": 123}}))
            before = config.read_bytes()
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(response.json()[0]["persona_pending"])
            self.assertEqual(before, config.read_bytes())

    def test_preview_deep_stored_script_refuses_400_no_writes(self):
        deep = b'{"n":' * 3000 + b'1' + b'}' * 3000
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text(json.dumps([{"speaker": "Alice"}]))
            config.write_text(json.dumps({"Alice": {"type": "custom", "voice": "Serena",
                                                     "description": "A steady synthetic voice."}}))
            script.write_bytes(deep)
            # Book token is content-derived: recompute it (and the voice
            # revision) for the deep-script snapshot via the module's own
            # helpers, so the preview reaches the script JSON parse seam.
            snap_obj = voices_module.get_book_snapshot(str(root), allow_missing_script=True)
            snap = {"book_token": voices_module.get_book_snapshot_token(snap_obj),
                    "revision": voices_module.get_voice_config_revision(snap_obj["voices"])}
            state = root / 'state.json'
            before = {p: p.read_bytes() for p in (script, config, state)}
            response = client.post('/api/voice_config/single-voice-preview', json={
                "source_speaker": "Alice", "revision": snap["revision"],
                "book_token": snap["book_token"]})
            self.assertEqual(400, response.status_code, response.text)
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})

    def test_preview_proposal_recursion_error_propagates_not_masked_as_400(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text(json.dumps([{"speaker": "Alice"}]))
            config.write_text(json.dumps({"Alice": {"type": "custom", "voice": "Serena",
                                                     "description": "A steady synthetic voice."}}))
            snapshot = client.get('/api/voice_config/snapshot')
            self.assertEqual(200, snapshot.status_code, snapshot.text)
            snap = snapshot.json()
            with patch_family(VOICE_ROUTE_MODULES, 'build_single_voice_proposal',
                             side_effect=RecursionError('injected programmer recursion')):
                with self.assertRaises(RecursionError):
                    client.post('/api/voice_config/single-voice-preview', json={
                        "source_speaker": "Alice", "revision": snap["revision"],
                        "book_token": snap["book_token"]})

    def test_type_activation_preview_and_ordinary_save_refuse_before_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text(json.dumps([{"speaker": "Alice"}, {"speaker": "Bob"}]))
            bob_entry = {"type": "lora", "adapter_id": "old",
                         "adapter_path": "lora_models/old", "description": 123,
                         "seed": "7", "adapter_generation_sha256": "f" * 64,
                         "history": [{"note": "keep"}],
                         "versions": {"v1": {"type": "lora", "adapter_id": "old"}}}
            inactive_entry = {"type": "custom", "description": 123, "seed": "9",
                              "history": [{"note": "inactive"}]}
            config.write_text(json.dumps({
                "Alice": {"type": "custom", "voice": "Serena",
                          "description": "A steady synthetic voice."},
                "Bob": bob_entry, "Inactive": inactive_entry}))
            state = root / 'state.json'
            before = {p: p.read_bytes() for p in (script, config, state)}
            # Before: Bob's unused legacy numeric description is readable.
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            rows = {row["name"]: row for row in response.json()}
            self.assertEqual(123, rows["Bob"]["config"]["description"])
            self.assertFalse(rows["Bob"]["persona_pending"])
            snapshot = client.get('/api/voice_config/snapshot')
            self.assertEqual(200, snapshot.status_code, snapshot.text)
            snap = snapshot.json()
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})
            # Preview: resulting Bob entry would consume description 123.
            response = client.post('/api/voice_config/single-voice-preview', json={
                "source_speaker": "Alice", "revision": snap["revision"],
                "book_token": snap["book_token"]})
            self.assertEqual(422, response.status_code, response.text)
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})
            # Ordinary save converting Bob -> custom: same resulting entry.
            response = client.post('/api/voice_config/save', json={
                "voices": {"Bob": {"type": "custom", "voice": "Serena"}},
                "revision": snap["revision"], "book_token": snap["book_token"]})
            self.assertEqual(400, response.status_code, response.text)
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})
            self.assertEqual(bob_entry, json.loads(config.read_bytes())["Bob"])
            self.assertEqual(inactive_entry, json.loads(config.read_bytes())["Inactive"])
            # Valid control: Bob stays non-custom, numeric description kept.
            response = client.post('/api/voice_config/save', json={
                "voices": {"Bob": {"type": "lora", "adapter_id": "old",
                                   "adapter_path": "lora_models/old"}},
                "revision": snap["revision"], "book_token": snap["book_token"]})
            self.assertEqual(200, response.status_code, response.text)
            saved = json.loads(config.read_bytes())
            self.assertEqual("lora", saved["Bob"]["type"])
            self.assertEqual(123, saved["Bob"]["description"])
            self.assertEqual("7", saved["Bob"]["seed"])
            self.assertEqual([{"note": "keep"}], saved["Bob"]["history"])
            self.assertEqual(inactive_entry, saved["Inactive"])
            self.assertEqual(before[script], script.read_bytes())
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            rows = {row["name"]: row for row in response.json()}
            self.assertEqual(123, rows["Bob"]["config"]["description"])
            self.assertFalse(rows["Bob"]["persona_pending"])

    def test_malformed_design_description_refuses_400_active_and_saved(self):
        from speaker_traits import get_persona_state_targets
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            # Active design with numeric description -> 400, no writes.
            script.write_text(json.dumps([{"speaker": "Hero"}]))
            config.write_text(json.dumps({"Hero": {"type": "design", "description": 123}}))
            before = {p: p.read_bytes() for p in (script, config)}
            response = client.get('/api/voices')
            self.assertEqual(400, response.status_code, response.text)
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config)})
            # Valid textual design remains readable (set, not pending).
            config.write_text(json.dumps({"Hero": {"type": "design", "description": "Warm baritone"}}))
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(response.json()[0]["persona_pending"])
            # Saved-state design version with numeric description -> 400.
            rows = []
            for age in ('teen', 'adult'):
                rows.extend({"speaker": "Hero", "text": f"{age} line {i}.", "speaker_gender": "male",
                             "speaker_age_group": age} for i in range(10))
            version_id = get_persona_state_targets(rows)["Hero"][0]["version_id"]
            script.write_text(json.dumps(rows))
            config.write_text(json.dumps({"Hero": {"versions": {version_id: {"type": "design", "description": 123}}}}))
            before = {p: p.read_bytes() for p in (script, config)}
            response = client.get('/api/voices')
            self.assertEqual(400, response.status_code, response.text)
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config)})

    def test_malformed_saved_state_description_refuses_400(self):
        from speaker_traits import get_persona_state_targets
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            rows = []
            for age in ('teen', 'adult'):
                rows.extend({"speaker": "Hero", "text": f"{age} line {i}.", "speaker_gender": "male",
                             "speaker_age_group": age} for i in range(10))
            targets = get_persona_state_targets(rows)
            self.assertTrue(targets.get("Hero"), targets)
            version_id = targets["Hero"][0]["version_id"]
            script.write_text(json.dumps(rows))
            config.write_text(json.dumps({"Hero": {"versions": {version_id: {"description": 123}}}}))
            before = {p: p.read_bytes() for p in (script, config)}
            response = client.get('/api/voices')
            self.assertEqual(400, response.status_code, response.text)
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config)})

    def test_valid_absent_null_and_inactive_controls(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            # Valid string description + string traits: ordinary rows.
            script.write_text(json.dumps([{"speaker": "Hero", "speaker_gender": "male",
                                           "speaker_age_group": "adult"}]))
            config.write_text(json.dumps({"Hero": {"type": "custom", "description": "A voice"},
                                          "Inactive": {"type": "custom", "description": 123}}))
            before = {p: p.read_bytes() for p in (script, config)}
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            rows = response.json()
            self.assertEqual("Hero", rows[0]["name"])
            self.assertFalse(rows[0]["persona_pending"])
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config)})
            # Absent traits + null description: legitimate unconfigured contract.
            script.write_text(json.dumps([{"speaker": "Hero"}]))
            config.write_text(json.dumps({"Hero": {"type": "custom", "description": None}}))
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(response.json()[0]["persona_pending"])

    def test_active_null_is_readable_unconfigured_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text(json.dumps([{"speaker": "Hero"}]))
            config.write_text(json.dumps({"Hero": None, "Inactive": None}))
            before = {p: p.read_bytes() for p in (script, config)}
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            rows = response.json()
            self.assertIsNone(rows[0]['config'])
            self.assertTrue(rows[0]['persona_pending'])
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config)})
            # Guarded snapshot likewise readable with null preserved.
            response = client.get('/api/voice_config/snapshot')
            self.assertEqual(200, response.status_code, response.text)
            self.assertIsNone(response.json()['config']['Hero'])
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config)})

    def test_null_target_apply_initializes_and_null_source_refuses(self):
        from routers.voices import build_single_voice_proposal
        from fastapi import HTTPException
        # Null source cannot be chosen as a direct asset.
        with self.assertRaises(HTTPException) as caught:
            voices_module.build_single_voice_proposal(
                {"Hero": None, "Other": {"type": "custom", "voice": "Serena"}},
                [{"speaker": "Hero"}, {"speaker": "Other"}], "Hero")
        self.assertEqual(422, caught.exception.status_code)
        # Null target initializes through the explicit proposal/apply path.
        proposal = voices_module.build_single_voice_proposal(
            {"ALICE": None, "OTHER": {"type": "custom", "voice": "Serena"}},
            [{"speaker": "ALICE"}, {"speaker": "OTHER"}], "OTHER")
        self.assertIn('ALICE', proposal['voices'])
        self.assertEqual('custom', proposal['voices']['ALICE']['type'])

    def test_state_input_file_path_nonstring_refuses_clearly_when_consumed(self):
        # A3: state input_file_path={...} with no active_book_id is
        # consumed by the book-id fallback and must be a clear 400, never
        # an unmapped TypeError; str/None/missing fallbacks preserve.
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text('[{"speaker": "Hero"}]')
            config.write_text('{"Hero": {"type": "custom", "description": "x"}}')
            state = root / 'state.json'
            for bad in ({"a": 1}, ["book.txt"], 42):
                with self.subTest(bad=bad):
                    state.write_text(json.dumps({"input_file_path": bad}))
                    before = {p: p.read_bytes() for p in (script, config, state)}
                    response = client.get('/api/voices')
                    self.assertEqual(400, response.status_code, response.text)
                    self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})
            for good in ("book.txt", None):
                with self.subTest(good=good):
                    state.write_text(json.dumps({"input_file_path": good}))
                    response = client.get('/api/voices')
                    self.assertEqual(200, response.status_code, response.text)
            state.write_text('{}')
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)

    def test_malformed_versions_container_refuses_save_and_preview_no_writes(self):
        # C: versions=['bad'] with no persona targets reads fine, but the
        # canonical save must clear-refuse (never AttributeError) and the
        # preview must not offer a proposal its own save would refuse.
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text(json.dumps([{"speaker": "Hero"}, {"speaker": "Other"}]))
            config.write_text(json.dumps({
                "Hero": {"type": "custom", "voice": "Serena", "versions": ["bad"]},
                "Other": {"type": "custom", "voice": "Serena"}}))
            state = root / 'state.json'
            before = {p: p.read_bytes() for p in (script, config, state)}
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            snapshot = client.get('/api/voice_config/snapshot')
            self.assertEqual(200, snapshot.status_code, snapshot.text)
            snap = snapshot.json()
            preview = client.post('/api/voice_config/single-voice-preview', json={
                "source_speaker": "Other", "revision": snap["revision"],
                "book_token": snap["book_token"]})
            self.assertEqual(400, preview.status_code, preview.text)
            self.assertIn("malformed voice versions", preview.json()["detail"])
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})
            save = client.post('/api/voice_config/save', json={
                "voices": {"Hero": {"type": "custom", "voice": "Serena"}},
                "revision": snap["revision"], "book_token": snap["book_token"]})
            self.assertEqual(400, save.status_code, save.text)
            self.assertIn("malformed voice versions", save.json()["detail"])
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})
            # Valid controls: canonical null/absent versions and a
            # legitimate dict history all save and preserve.
            for versions in (None, {"v1": {"type": "custom", "voice": "Jenny", "seed": "1"}}):
                with self.subTest(versions=versions):
                    entry = {"type": "custom", "voice": "Serena"}
                    if versions is not None:
                        entry["versions"] = versions
                    config.write_text(json.dumps({"Hero": entry, "Other": {"type": "custom", "voice": "Serena"}}))
                    snap = client.get('/api/voice_config/snapshot').json()
                    save = client.post('/api/voice_config/save', json={
                        "voices": {"Hero": {"type": "custom", "voice": "Serena"}},
                        "revision": snap["revision"], "book_token": snap["book_token"]})
                    self.assertEqual(200, save.status_code, save.text)
                    saved = json.loads(config.read_bytes())
                    if versions is not None:
                        self.assertEqual(versions, saved["Hero"]["versions"])

    def test_null_target_metadata_only_update_does_not_pick_default_voice(self):
        # E: canonical null and {} are unconfigured equivalents. A
        # ready-only update must not materialize Pydantic defaults
        # (custom/Ryan) on null, matching the {} behavior; an explicit
        # valid asset still initializes the null target.
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text(json.dumps([{"speaker": "Hero"}]))
            for initial in (None, {}):
                with self.subTest(initial=initial):
                    config.write_text(json.dumps({"Hero": initial}))
                    snap = client.get('/api/voice_config/snapshot').json()
                    save = client.post('/api/voice_config/save', json={
                        "voices": {"Hero": {"ready": True}},
                        "revision": snap["revision"], "book_token": snap["book_token"]})
                    self.assertEqual(200, save.status_code, save.text)
                    saved = json.loads(config.read_bytes())["Hero"]
                    self.assertTrue(saved["ready"])
                    self.assertNotIn("voice", saved, "metadata-only update must not pick a voice")
                    self.assertNotIn("type", saved, "metadata-only update must not pick a type")
            config.write_text(json.dumps({"Hero": None}))
            snap = client.get('/api/voice_config/snapshot').json()
            save = client.post('/api/voice_config/save', json={
                "voices": {"Hero": {"type": "custom", "voice": "Serena"}},
                "revision": snap["revision"], "book_token": snap["book_token"]})
            self.assertEqual(200, save.status_code, save.text)
            saved = json.loads(config.read_bytes())["Hero"]
            self.assertEqual("custom", saved["type"])
            self.assertEqual("Serena", saved["voice"])

    def test_explicit_null_source_refuses_as_unconfigured_not_malformed(self):
        # A index2 copy: canonical null source is unconfigured (422, no
        # direct voice selected), not malformed/corrupt; non-null
        # malformed shapes still refuse as malformed; bytes preserved.
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text(json.dumps([{"speaker": "Hero"}, {"speaker": "Other"}]))
            config.write_text(json.dumps({
                "Hero": None, "Other": {"type": "custom", "voice": "Serena"}}))
            state = root / 'state.json'
            before = {p: p.read_bytes() for p in (script, config, state)}
            snap = client.get('/api/voice_config/snapshot').json()
            preview = client.post('/api/voice_config/single-voice-preview', json={
                "source_speaker": "Hero", "revision": snap["revision"],
                "book_token": snap["book_token"]})
            self.assertEqual(422, preview.status_code, preview.text)
            self.assertIn("no custom voice selected", preview.json()["detail"])
            self.assertNotIn("malformed", preview.json()["detail"])
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})
            config.write_text(json.dumps({
                "Hero": "not-a-dict", "Other": {"type": "custom", "voice": "Serena"}}))
            # Snapshot GET itself refuses malformed active data, so derive
            # the guards canonically via the module helpers instead.
            snap_obj = voices_module.get_book_snapshot(str(root), allow_missing_script=True)
            snap = {"revision": voices_module.get_voice_config_revision(snap_obj["voices"]),
                    "book_token": voices_module.get_book_snapshot_token(snap_obj)}
            preview = client.post('/api/voice_config/single-voice-preview', json={
                "source_speaker": "Hero", "revision": snap["revision"],
                "book_token": snap["book_token"]})
            self.assertEqual(422, preview.status_code, preview.text)
            self.assertIn("malformed", preview.json()["detail"])

    def test_voice_map_depth_above_shared_bound_refuses_on_any_decoder(self):
        # Deterministic #11078 portability case: nesting well above the
        # shared 100 bound but far below every decoder's recursion
        # ceiling, so json.loads succeeds on BOTH Python 3.10 and 3.12.
        # The structured read boundary must refuse 400 with no writes
        # regardless of decoder runtime (the response encoder must never
        # be the component that fails outside the route mapping).
        deep = b'{"n":' * 200 + b'1' + b'}' * 200
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text('[{"speaker": "Hero"}]')
            config.write_bytes(b'{"Hero":' + deep + b'}')
            state = root / 'state.json'
            before = {p: p.read_bytes() for p in (script, config, state)}
            response = client.get('/api/voices')
            self.assertEqual(400, response.status_code, response.text)
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})
            response = client.get('/api/voice_config/snapshot')
            self.assertEqual(400, response.status_code, response.text)
            self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})

    def test_voice_map_depth_under_shared_bound_is_readable_and_preserved(self):
        # Under-limit control: deep-but-legitimate unused metadata
        # (inactive key, nesting well under 100) stays readable and
        # byte-preserved; the shared bound must not refuse valid maps.
        deep = b'{"n":' * 50 + b'1' + b'}' * 50
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            script.write_text('[{"speaker": "Hero"}]')
            config.write_bytes(b'{"Hero": {"type": "custom", "description": "x"}, "Inactive": ' + deep + b'}')
            before = config.read_bytes()
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(before, config.read_bytes())
            response = client.get('/api/voice_config/snapshot')
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(before, config.read_bytes())

    def test_deep_stored_json_refuses_400_no_writes(self):
        deep = b'{"n":' * 3000 + b'1' + b'}' * 3000
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, script, config = self._client(root, stack)
            for name, data in (('voice', deep), ('script', b'[' + deep + b']')):
                with self.subTest(case=name):
                    script.write_text('[{"speaker": "Hero"}]')
                    config.write_text('{"Hero": {"type": "custom", "description": "x"}}')
                    state = root / 'state.json'
                    state.write_text('{"active_book_id": "book", "book_generation": "one"}')
                    if name == 'voice':
                        config.write_bytes(b'{"Hero":' + deep + b'}')
                    else:
                        script.write_bytes(deep)
                    before = {p: p.read_bytes() for p in (script, config, state)}
                    response = client.get('/api/voices')
                    self.assertIn(response.status_code, (400, 409), response.text)
                    self.assertEqual(before, {p: p.read_bytes() for p in (script, config, state)})
            # Valid shape control.
            script.write_text('[{"speaker": "Hero"}]')
            config.write_text('{"Hero": {"type": "custom", "description": "x"}}')
            response = client.get('/api/voices')
            self.assertEqual(200, response.status_code, response.text)

    def test_malformed_adapter_path_and_empty_strategy_and_long_speaker(self):
        from routers.voices import _direct_source_asset, build_single_voice_proposal
        from fastapi import HTTPException
        # Whitespace-only and non-string present adapter_path refuse 422.
        for bad in ('   ', 123, ['x']):
            with self.subTest(bad=bad), self.assertRaises(HTTPException) as caught:
                _direct_source_asset('Hero', {'type': 'lora', 'adapter_id': 'a', 'adapter_path': bad})
            self.assertEqual(422, caught.exception.status_code)
        # Legitimate nonblank path preserved exactly; absent/None/empty
        # keep canonical fallback; pin P unchanged.
        asset = _direct_source_asset('Hero', {'type': 'lora', 'adapter_id': 'a',
                                            'adapter_path': ' C:\\private\\a ', 'adapter_generation_sha256': 'f' * 64})
        self.assertEqual(' C:\\private\\a ', asset['adapter_path'])
        self.assertEqual('f' * 64, asset['adapter_generation_sha256'])
        for absent in (None, ''):
            asset = _direct_source_asset('Hero', {'type': 'lora', 'adapter_id': 'a', 'adapter_path': absent})
            self.assertTrue(asset['adapter_path'], 'canonical fallback required')
        # Empty narrator_strategy is the legacy global spelling.
        asset = _direct_source_asset('Hero', {'type': 'custom', 'voice': 'Serena', 'narrator_strategy': ''})
        self.assertEqual('custom', asset['type'])
        with self.assertRaises(HTTPException):
            _direct_source_asset('Hero', {'type': 'custom', 'voice': 'Serena', 'narrator_strategy': 'dynamic'})
        with self.assertRaises(HTTPException):
            _direct_source_asset('Hero', {'type': 'custom', 'voice': 'Serena', 'narrator_strategy': 7})
        # Long Unicode speaker through preview+proposal with exact identity.
        long_name = 'Astrid-日本語-' + 'x' * 250
        proposal = build_single_voice_proposal(
            {long_name: {'type': 'custom', 'voice': 'Serena'}},
            [{'speaker': long_name}], long_name)
        self.assertEqual(long_name, proposal['source_speaker'])
        self.assertIn(long_name, proposal['voices'])

    def test_genuine_programmer_error_still_propagates(self):
        with patch_family(VOICE_ROUTE_MODULES, 'get_speaker_trait_summary',
                          side_effect=AttributeError('injected programmer error')):
            with self.assertRaisesRegex(AttributeError, 'injected programmer error'):
                voices_module.get_voice_rows([{"speaker": "Hero"}], {"Hero": {}})


class LibraryConfigShapeTests(unittest.TestCase):
    def test_unusable_config_is_not_saved_to_cast_or_changed(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        api = FastAPI()
        api.include_router(voice_library_module.router)
        library = {'favorites': [], 'shared': {}, 'casts': {'series': {'members': {'existing': {
            'name': 'Existing', 'config': {'type': 'custom', 'voice': 'Ryan'}}}}}}
        with tempfile.TemporaryDirectory() as tmp, TestClient(api) as client:
            config = Path(tmp) / 'voices.json'
            library_path = Path(tmp) / 'library.json'
            library_path.write_text(json.dumps(library))
            with patch.object(voice_library_module, 'VOICE_CONFIG_PATH', str(config)), \
                 patch.object(voice_library_module, 'SCRIPT_PATH', str(Path(tmp) / 'script.json')), \
                 patch.object(voice_library_module, 'VOICE_LIBRARY_PATH', str(library_path)), \
                 patch.object(core_module, 'VOICE_LIBRARY_PATH', str(library_path)), \
                 patch.object(voice_library_module, '_script_line_counts', return_value={'Hero': 1}), \
                 patch.object(voice_library_module, 'get_active_book_id', return_value='book'):
                for value in ([], ['bad'], 'bad', 7, True, None):
                    with self.subTest(value=value):
                        config.write_text(json.dumps(value))
                        original = config.read_bytes()
                        response = client.post('/api/voice_library/save', json={
                            'cast': 'series', 'characters': ['Hero']})
                        self.assertEqual(409, response.status_code)
                        self.assertEqual(
                            'Book storage could not be accessed; check the server log and retry.',
                            response.json().get('detail'))
                        self.assertEqual(original, config.read_bytes())
                        self.assertEqual(library, json.loads(library_path.read_bytes()))
                voice = {'type': 'custom', 'voice': 'Ryan', 'description': 'steady'}
                config.write_text(json.dumps({'Hero': voice}))
                original = config.read_bytes()
                response = client.post('/api/voice_library/save', json={
                    'cast': 'series', 'characters': ['Hero']})
                self.assertEqual(200, response.status_code)
                self.assertEqual({'cast': ['Hero'], 'shared': []}, response.json()['saved'])
                saved = json.loads(library_path.read_bytes())
                self.assertEqual(voice, saved['casts']['series']['members']['hero']['config'])
                self.assertEqual(library['casts']['series']['members']['existing'],
                    saved['casts']['series']['members']['existing'])
                self.assertEqual(original, config.read_bytes())


class SuggestionSelectionMetadataTests(unittest.TestCase):
    def test_a_suggestion_for_a_cast_never_makes_the_voice_file_too_large_to_read(self):
        """#4663: a cast is saved together with the book, always with indents."""
        import voice_config_store
        candidate = {'adapter_id': 'new', 'type': 'lora', 'name': 'New'}
        suggestion = {'adapter_id': 'new', 'character_style': 'calm', 'book_id': 'book'}
        with tempfile.TemporaryDirectory() as tmp:
            config, library_path = Path(tmp, 'voices.json'), Path(tmp, 'library.json')
            library = json.dumps({'shared': {}, 'casts': {'series': {'members': {}}}})
            with patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(config)), \
                 patch_family(VOICE_ROUTE_MODULES, 'VOICE_LIBRARY_PATH', str(library_path)), \
                 patch.object(core_module, 'VOICE_LIBRARY_PATH', str(library_path)), \
                 patch_family(VOICE_ROUTE_MODULES, '_script_line_counts', return_value={'Hero': 1}), \
                 patch_family(VOICE_ROUTE_MODULES, 'get_active_book_id', return_value='book'), \
                 patch_family(VOICE_ROUTE_MODULES, '_build_lora_candidates', return_value=[candidate]):
                def apply(limit):
                    config.write_text('{"Hero":{}}')
                    library_path.write_text(library)
                    with patch.object(voice_config_store, 'MAX_VOICE_CONFIG_BYTES', limit, create=True):
                        voices_module._apply_voice_suggestions({'Hero': suggestion}, 'series')
                    return config.stat().st_size
                size = apply(16 * 1024**2)
                self.assertEqual(size, apply(size))
                with self.assertRaisesRegex(Exception, 'The voices were not saved') as refused:
                    apply(size - 1)
            self.assertEqual(400, refused.exception.status_code)
            self.assertEqual(('{"Hero":{}}', library), (config.read_text(), library_path.read_text()))

    def test_new_adapter_clears_active_markers_and_preserves_history(self):
        candidate = {'adapter_id': 'new', 'type': 'lora', 'name': 'New'}
        suggestion = {'adapter_id': 'new', 'character_style': 'calm', 'book_id': 'book'}
        for cast in (None, 'series'):
            with self.subTest(cast=cast), tempfile.TemporaryDirectory() as tmp:
                config = Path(tmp) / 'voices.json'
                library_path = Path(tmp) / 'library.json'
                history = {'old-version': {'type': 'lora', 'adapter_id': 'old'}}
                candidates = [{'candidate_id': 'old-candidate', 'config': {'adapter_id': 'old'}}]
                old_voice = {'type': 'lora', 'adapter_id': 'old',
                    'active_candidate': 'old-candidate', 'active_version': 'old-version',
                    'versions': history, 'candidates': candidates, 'description': 'steady'}
                other = {'type': 'custom', 'voice': 'Ryan'}
                config.write_text(json.dumps({'Hero': old_voice, 'Other': other}))
                library_path.write_text(json.dumps({'shared': {}, 'casts': {'series': {'members': {}}}}))
                with patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(config)), \
                     patch_family(VOICE_ROUTE_MODULES, 'VOICE_LIBRARY_PATH', str(library_path)), \
                     patch.object(core_module, 'VOICE_LIBRARY_PATH', str(library_path)), \
                     patch_family(VOICE_ROUTE_MODULES, '_script_line_counts', return_value={'Hero': 1}), \
                     patch_family(VOICE_ROUTE_MODULES, 'get_active_book_id', return_value='book'), \
                     patch_family(VOICE_ROUTE_MODULES, '_build_lora_candidates', return_value=[candidate]):
                    result = voices_module._apply_voice_suggestions({'Hero': suggestion}, cast)
                self.assertEqual(['Hero'], result['applied'])
                saved = json.loads(config.read_bytes())
                voice = saved['Hero']
                self.assertEqual('new', voice['adapter_id'])
                self.assertEqual('lora_models/new', voice['adapter_path'])
                self.assertEqual('calm', voice['character_style'])
                self.assertNotIn('active_candidate', voice)
                self.assertNotIn('active_version', voice)
                # The old voice has no seed, and what stays keeps that when the new voice brings one.
                self.assertEqual({'old-version': {**history['old-version'], 'seed': -1}}, voice['versions'])
                kept, replaced = voice['candidates']
                self.assertEqual({**candidates[0], 'seed': -1}, kept)
                self.assertEqual(('lora', 'old', 'steady', -1),
                                 tuple(replaced[key] for key in ('type', 'adapter_id', 'description', 'seed')))
                self.assertEqual('steady', voice['description'])
                self.assertEqual(other, saved['Other'])
                if cast:
                    member = json.loads(library_path.read_bytes())['casts']['series']['members']['hero']
                    self.assertEqual('new', member['config']['adapter_id'])
                    self.assertNotIn('active_candidate', member['config'])
                    self.assertNotIn('active_version', member['config'])


class DialogueCollectionWorkTests(unittest.TestCase):
    def test_per_character_uniqueness_is_linear_and_keeps_first_seen_order(self):
        class StopBeforeInference(Exception):
            pass

        class CountedText(str):
            comparisons = 0
            __hash__ = str.__hash__

            def strip(self):
                return self

            def __eq__(self, other):
                type(self).comparisons += 1
                return super().__eq__(other)

        for count in (128, 512):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                lines = [CountedText('line-%04d' % index) for index in range(count)]
                repeated = [CountedText(str(line)) for line in lines]
                rows = [{'speaker': 'Hero', 'text': line} for line in lines + repeated]
                rows += [{'speaker': 'Other', 'text': CountedText('line-0000')}]
                script = Path(tmp) / 'script.json'
                script.write_text('[]')
                before = script.read_bytes()
                collected = {}

                def capture(speaker, _profile, dialogue):
                    collected[speaker] = [str(line) for line in dialogue]
                    if speaker == 'Other':
                        raise StopBeforeInference()
                    return {'gender': 'unknown', 'age_group': 'unknown',
                        'gender_confidence': 'unknown', 'age_confidence': 'unknown'}

                CountedText.comparisons = 0
                with patch_family(VOICE_ROUTE_MODULES, 'SCRIPT_PATH', str(script)), \
                     patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(Path(tmp) / 'missing.json')), \
                     patch_family(VOICE_ROUTE_MODULES, 'load_bounded', return_value=rows), \
                     patch_family(VOICE_ROUTE_MODULES, '_build_lora_candidates', return_value=[{'adapter_id': 'a'}]), \
                     patch_family(VOICE_ROUTE_MODULES, '_load_voice_library', return_value={'shared': {}, 'casts': {}}), \
                     patch_family(VOICE_ROUTE_MODULES, '_script_line_counts', return_value={}), \
                     patch_family(VOICE_ROUTE_MODULES, 'get_active_book_id', return_value='book'), \
                     patch_family(VOICE_ROUTE_MODULES, '_infer_character_traits', side_effect=capture), \
                     patch_family(VOICE_ROUTE_MODULES, '_make_llm_client') as client:
                    with self.assertRaises(StopBeforeInference):
                        voices_module._suggest_voices_impl(voices_module.SuggestVoicesRequest())
                self.assertEqual([str(line) for line in lines], collected['Hero'])
                self.assertEqual(['line-0000'], collected['Other'])
                self.assertLessEqual(CountedText.comparisons, 3 * count)
                self.assertEqual(before, script.read_bytes())
                client.assert_not_called()


class MissingBulkBookTests(unittest.TestCase):
    def test_missing_selected_books_report_errors_without_blocking_valid_books(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        api = FastAPI()
        api.include_router(voice_library_module.router)
        with tempfile.TemporaryDirectory() as tmp, TestClient(api) as client:
            root = Path(tmp)
            scripts = root / 'scripts'
            scripts.mkdir()
            (scripts / 'directory.json').mkdir()
            (scripts / 'missing.voice_config.json').write_text('{"Orphan":{"preserve":true}}')
            (scripts / 'directory.voice_config.json').write_text('{"Other":{"preserve":true}}')
            (scripts / 'valid.json').write_text('[{"speaker":"Hero","text":"A line."}]')
            (scripts / 'empty.json').write_text('[{"speaker":"Other","text":"Other line."}]')
            (scripts / 'valid.voice_config.json').write_text('{"Other":{"type":"custom","voice":"Ryan"}}')
            voice = {'type': 'lora', 'adapter_id': 'new', 'adapter_path': 'lora_models/new'}
            library = root / 'library.json'
            library.write_text(json.dumps({'favorites': [], 'shared': {}, 'casts': {'series': {
                'members': {'hero': {'name': 'Hero', 'config': voice}}}}}))
            preserved = {p.name: p.read_bytes() for p in scripts.iterdir()
                         if p.is_file() and p.name != 'valid.voice_config.json'}
            with patch.object(voice_library_module, 'SCRIPTS_DIR', str(scripts)), \
                 patch.object(core_module, 'SCRIPTS_DIR', str(scripts)), \
                 patch.object(voice_library_module, 'VOICE_LIBRARY_PATH', str(library)), \
                 patch.object(core_module, 'VOICE_LIBRARY_PATH', str(library)):
                response = client.post('/api/voice_library/apply_bulk', json={
                    'cast': 'series', 'mapping': {'Hero': 'hero'},
                    'script_names': ['missing', 'valid', 'directory', 'empty']})
            self.assertEqual(200, response.status_code, response.text)
            results = response.json()['results']
            self.assertEqual(['missing', 'valid', 'directory', 'empty'], [r['name'] for r in results])
            for index in (0, 2):
                self.assertEqual([], results[index]['applied'])
                self.assertEqual(0, results[index]['count'])
                self.assertIn('not found', results[index]['error'])
            self.assertEqual({'name': 'valid', 'applied': ['Hero'], 'count': 1}, results[1])
            self.assertEqual({'name': 'empty', 'applied': [], 'count': 0}, results[3])
            saved = json.loads((scripts / 'valid.voice_config.json').read_bytes())
            self.assertEqual(voice, saved['Hero'])
            self.assertEqual({'type': 'custom', 'voice': 'Ryan'}, saved['Other'])
            self.assertEqual(preserved, {p.name: p.read_bytes() for p in scripts.iterdir()
                if p.is_file() and p.name not in {'valid.voice_config.json',
                    'valid.voice_config.json.lock', 'empty.voice_config.json.lock',
                    'missing.json.lock', 'valid.json.lock', 'directory.json.lock', 'empty.json.lock',
                    '.active_book_transaction.json.lock'}})
            # A released Windows byte-range lease leaves one NUL byte in the lock
            # sidecar; POSIX leaves it empty. Neither is user-data mutation.
            transaction_lock = (scripts / '.active_book_transaction.json.lock').read_bytes()
            if transaction_lock == b'\x00':
                transaction_lock = b''
            self.assertEqual(b'', transaction_lock)
            for name in ('missing', 'valid', 'directory', 'empty'):
                sidecar = (scripts / f'{name}.json.lock').read_bytes()
                if sidecar == b'\x00':
                    sidecar = b''
                self.assertEqual(b'', sidecar)
            from tests.test_support import assert_file_lock_released
            for name in ('valid.voice_config.json', 'empty.voice_config.json'):
                assert_file_lock_released(str(scripts / name))
            self.assertTrue((scripts / 'directory.json').is_dir())
            self.assertFalse((scripts / 'empty.voice_config.json').exists())


class TranscriptContainerValidationTests(unittest.TestCase):
    def test_actual_enricher_cli_refuses_bad_shapes_and_preserves_prior_output(self):
        from unittest.mock import Mock
        fake_llama = SimpleNamespace(Llama=object, llama_supports_gpu_offload=lambda: True)
        path = Path(__file__).resolve().parent.parent.parent / "llm_enricher.py"
        with patch.dict(sys.modules, {"llama_cpp": fake_llama}):
            spec = importlib.util.spec_from_file_location("test_llm_enricher_shape", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        enricher = module.LLMEnricher.__new__(module.LLMEnricher)
        enricher._gpu_lease = None
        enricher.fields = ["emotional_tone"]
        enricher.llm = Mock(return_value={"choices": [{"text": '{"emotional_tone":"calm"}'}]})
        valid = {"text": "Keep this text.", "speaker": "Alice", "start": 0.0, "end": 1.0}
        cases = (None, True, 7, "text", {}, {"chunks": [valid]}, [None], ["text"], [7], [valid, None])
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "input.json", Path(tmp) / "output.json"
            prior = b'[{"old": true}]'
            for payload in cases:
                with self.subTest(payload=payload):
                    source.write_text(json.dumps(payload))
                    original = source.read_bytes()
                    output.write_bytes(prior)
                    enricher.llm = Mock(return_value={"choices": [{"text": '{"emotional_tone":"calm"}'}]})
                    model = enricher.llm
                    with patch.object(sys, "argv", ["llm_enricher.py", "--model-path", "unused.gguf", "--input-file", str(source), "--output-file", str(output)]), \
                         patch.object(module, "LLMEnricher", return_value=enricher), \
                         self.assertLogs(module.logger, level="ERROR") as logs:
                        with self.assertRaises(SystemExit) as raised:
                            module.main()
                    self.assertEqual(1, raised.exception.code)
                    self.assertTrue(any("list of transcript objects" in line for line in logs.output))
                    enricher.llm.assert_not_called()
                    self.assertEqual(prior, output.read_bytes())
                    self.assertEqual(original, source.read_bytes())
            for payload in ([], [valid]):
                with self.subTest(valid_payload=payload):
                    source.write_text(json.dumps(payload))
                    original = source.read_bytes()
                    enricher.llm = Mock(return_value={"choices": [{"text": '{"emotional_tone":"calm"}'}]})
                    model = enricher.llm
                    with patch.object(sys, "argv", ["llm_enricher.py", "--model-path", "unused.gguf", "--input-file", str(source), "--output-file", str(output)]), \
                         patch.object(module, "LLMEnricher", return_value=enricher):
                        module.main()
                    expected = [] if not payload else [{**valid, "emotional_tone": "calm"}]
                    self.assertEqual(expected, json.loads(output.read_text()))
                    self.assertEqual(len(payload), model.call_count)
                    model.close.assert_called_once()
                    self.assertIsNone(enricher.llm)
                    self.assertEqual(original, source.read_bytes())


class VoiceLibraryCaseFoldUpgradeTests(unittest.TestCase):
    """#2665 changed how names compare, not the member keys on disk.

    Every library here is written the way main wrote it, with `lower()` keys,
    and then saved and matched through the real routes.
    """
    # The spelling saved before the upgrade, then the spellings used after it.
    # Each pair differs from `lower()` under the shared fold: dotless i, Greek
    # final sigma, sharp s and long s, dotted capital I and a Malayalam chillu
    # in its atomic and older encoding (#2705). `Hero` is the control.
    NAMES = {"Kılıç": ("Kılıç", "KILIÇ", "Kiliç"), "Γιώργος": ("Γιώργος", "ΓΙΏΡΓΟΣ"),
             "Strauß": ("Strauß", "STRAUSS"), "ſam": ("ſam", "Sam"),
             "İbrahim": ("İbrahim", "IBRAHIM", "Ibrahim"),
             "\u0d30\u0d3e\u0d1c\u0d7b": ("\u0d30\u0d3e\u0d1c\u0d7b", "\u0d30\u0d3e\u0d1c\u0d28\u0d4d\u200d"),
             "Hero": ("Hero", "HERO")}

    @staticmethod
    def _main_key(name):
        return " ".join(name.strip().lower().split())  # main's _norm_name

    def _write_main_library(self, path, names, book_id):
        members = {self._main_key(name): core_module._make_library_entry(
            name, {"type": "custom", "voice": "Ryan", "description": f"{name} {book_id}"}, 3, book_id)
            for name in names}
        path.write_text(json.dumps({"favorites": [], "shared": {}, "casts": {"series": {"members": members}}}),
                        encoding="utf-8")

    def _save(self, path, book_id, names, shared=()):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        api = FastAPI()
        api.add_exception_handler(core_module.AppError, core_module.handle_app_error)
        api.include_router(voice_library_module.router)
        with tempfile.TemporaryDirectory() as tmp, TestClient(api) as client:
            config = Path(tmp) / "voice_config.json"
            config.write_text(json.dumps({name: {"type": "custom", "voice": "Ryan", "description": f"{name} {book_id}"}
                                          for name in names}), encoding="utf-8")
            with patch.object(voice_library_module, "VOICE_CONFIG_PATH", str(config)), \
                 patch.object(voice_library_module, "SCRIPT_PATH", str(Path(tmp) / "annotated_script.json")), \
                 patch.object(voice_library_module, "VOICE_LIBRARY_PATH", str(path)), \
                 patch.object(core_module, "VOICE_LIBRARY_PATH", str(path)), \
                 patch.object(voice_library_module, "_script_line_counts", return_value={n: 3 for n in names}), \
                 patch.object(voice_library_module, "get_active_book_id", return_value=book_id):
                return client.post("/api/voice_library/save", json={"cast": "series", "characters": list(names),
                                                                    "shared": list(shared)})

    def _match(self, path, names):
        lib = json.loads(path.read_text(encoding="utf-8"))
        pool = voice_library_module._cast_match_pool(lib, "series", "book3", aliases={})
        proposals = voice_library_module._build_match_proposals({name: 1 for name in names}, pool)
        members = lib["casts"]["series"]["members"]
        return {p["character"]: (p["match"]["key"], p["match"]["exact"],
                                 members[p["match"]["key"]]["config"]["description"])
                for p in proposals}

    def test_member_keys_keep_mains_bytes(self):
        for name, key in (("Kılıç", "kılıç"), ("KILIÇ", "kiliç"), ("Γιώργος", "γιώργος"),
                          ("ΓΙΏΡΓΟΣ", "γιώργος"), ("Strauß", "strauß"), ("STRAUSS", "strauss"),
                          ("ſam", "ſam"), ("  Hero   Two ", "hero two")):
            with self.subTest(name=name):
                self.assertEqual(key, core_module.get_cast_member_key(name, None))
                self.assertEqual(self._main_key(name), core_module.get_cast_member_key(name, None))
        self.assertEqual("man 1::Book-A", core_module.get_cast_member_key("Man 1", "Book-A"))

    def test_three_books_resave_on_upgrade_and_book_three_gets_book_two(self):
        # The scorer's repro: book 1 saved on main, book 2 on this tree, book 3 matched.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice_library.json"
            self._write_main_library(path, self.NAMES, "book1")
            main_keys = sorted(json.loads(path.read_text(encoding="utf-8"))["casts"]["series"]["members"])
            response = self._save(path, "book2", list(self.NAMES))
            self.assertEqual(200, response.status_code, response.text)
            members = json.loads(path.read_text(encoding="utf-8"))["casts"]["series"]["members"]
            self.assertEqual(main_keys, sorted(members))
            for key, member in members.items():
                self.assertEqual(["book1", "book2"], sorted(member["assignments"]), key)
            spellings = [s for group in self.NAMES.values() for s in group]
            for spelling, (key, exact, description) in self._match(path, spellings).items():
                with self.subTest(spelling=spelling):
                    original = next(n for n, group in self.NAMES.items() if spelling in group)
                    self.assertEqual((self._main_key(original), True, f"{original} book2"),
                                     (key, exact, description))

    def test_saving_another_spelling_updates_the_stored_member(self):
        for original, spellings in self.NAMES.items():
            for spelling in spellings[1:]:
                with self.subTest(spelling=spelling), tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "voice_library.json"
                    self._write_main_library(path, [original], "book1")
                    response = self._save(path, "book2", [spelling, "Νίκος"])
                    self.assertEqual(200, response.status_code, response.text)
                    members = json.loads(path.read_text(encoding="utf-8"))["casts"]["series"]["members"]
                    # A new member is stored under main's key, not the fold `νίκοσ`.
                    self.assertEqual(sorted([self._main_key(original), "νίκος"]), sorted(members))
                    member = members[self._main_key(original)]
                    self.assertEqual((spelling, f"{spelling} book2", ["book1", "book2"]),
                                     (member["name"], member["config"]["description"],
                                      sorted(member["assignments"])))
                    self.assertEqual({original: (self._main_key(original), True, f"{spelling} book2")},
                                     self._match(path, [original]))

    def test_members_saved_apart_before_the_upgrade_refuse_instead_of_choosing(self):
        # Members are named in stored-key order, each in double quotes, so a
        # name with `, ` stays one name. Only names that would look alike on
        # screen, such as the two chillu spellings, also show their code
        # points (#2717).
        for pair, named in (
                (("Kılıç", "KILIÇ"), '"KILIÇ", "Kılıç"'),
                (("Strauß", "STRAUSS"), '"STRAUSS", "Strauß"'),
                (("ſam", "Sam"), '"Sam", "ſam"'),
                (("İbrahim", "Ibrahim"), '"Ibrahim", "İbrahim"'),
                (("\u0d30\u0d3e\u0d1c\u0d28\u0d4d\u200d", "\u0d30\u0d3e\u0d1c\u0d7b"),
                 '"\u0d30\u0d3e\u0d1c\u0d28\u0d4d\u200d" (U+0D30 U+0D3E U+0D1C U+0D28 U+0D4D U+200D), '
                 '"\u0d30\u0d3e\u0d1c\u0d7b" (U+0D30 U+0D3E U+0D1C U+0D7B)'),
                (("Strauß, Anna", "STRAUSS, ANNA"), '"STRAUSS, ANNA", "Strauß, Anna"'),
                (('O"Strauß', 'O"STRAUSS'), '"O\\"STRAUSS", "O\\"Strauß"')):
            with self.subTest(pair=pair), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "voice_library.json"
                self._write_main_library(path, pair + ("Hero",), "book1")
                before = path.read_bytes()
                for spelling in pair:
                    response = self._save(path, "book2", [spelling, "Hero"])
                    self.assertEqual(409, response.status_code, response.text)
                    detail = response.json()["detail"]
                    self.assertEqual("error.voice.cast_members_one_speaker", response.json()["message_key"])
                    self.assertEqual({"members": named}, response.json()["message_values"])
                    self.assertIn(named, detail)
                    self.assertEqual(before, path.read_bytes())
                with self.assertRaises(voice_library_module.HTTPException) as refused:
                    self._match(path, [pair[0]])
                self.assertEqual(409, refused.exception.status_code)
                self.assertIn(named, refused.exception.detail)
                # The refusal covers the whole request: `Hero` in the refused
                # saves above was not saved either. A match without the doubled
                # speaker still works.
                self.assertEqual({"Hero": ("hero", True, "Hero book1")}, self._match(path, ["Hero"]))
                with self.assertRaises(core_module.AppError):
                    core_module.get_stored_member_key(
                        json.loads(before)["casts"]["series"]["members"],
                        core_module.get_cast_member_key(pair[0], None))

    def test_a_fuzzy_match_to_a_doubled_speaker_refuses_too(self):
        # `Kilic` is no member's exact spelling, so the match is fuzzy.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice_library.json"
            self._write_main_library(path, ("Kılıç", "KILIÇ", "Hero"), "book1")
            before = path.read_bytes()
            with self.assertRaises(voice_library_module.HTTPException) as refused:
                self._match(path, ["Kilic"])
            self.assertEqual(409, refused.exception.status_code)
            self.assertIn('one speaker: "KILIÇ", "Kılıç". Remove', refused.exception.detail)
            self.assertEqual(before, path.read_bytes())
            # With one member for the speaker, the same fuzzy match is kept.
            self._write_main_library(path, ("Kılıç", "Hero"), "book1")
            self.assertEqual({"Kilic": ("kılıç", False, "Kılıç book1")}, self._match(path, ["Kilic"]))

    def test_cast_member_beats_the_shared_member_it_folds_to(self):
        lib = {"shared": {"strauß": {"name": "Strauß", "config": {"type": "custom"}}},
               "casts": {"series": {"members": {"strauss": {"name": "STRAUSS", "config": {"type": "lora"}}}}}}
        pool = voice_library_module._cast_match_pool(lib, "series", "book3", aliases={})
        self.assertEqual(["strauss"], sorted(pool))
        match = voice_library_module._build_match_proposals({"Strauß": 1}, pool)[0]["match"]
        self.assertEqual(("strauss", "cast", True), (match["key"], match["source"], match["exact"]))

    def test_shared_choice_compares_the_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice_library.json"
            self._write_main_library(path, [], "book1")
            response = self._save(path, "book2", ["Strauß"], shared=["STRAUSS"])
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual({"cast": [], "shared": ["Strauß"]}, response.json()["saved"])

    def test_stored_member_lookup_folds_the_name_and_keeps_the_book_scope_exact(self):
        lib = {"casts": {"series": {"members": {"strauß": {"name": "Strauß"}}}}}
        self.assertEqual("strauß", core_module.get_stored_member_key(
            lib["casts"]["series"]["members"], core_module.get_cast_member_key("STRAUSS", None)))
        self.assertEqual("strauss", core_module.get_stored_member_key(
            {"straus": {"name": "Straus"}}, core_module.get_cast_member_key("STRAUSS", None)))
        self.assertEqual("man::b2", core_module.get_stored_member_key(
            {"man::B2": {"name": "Man"}}, core_module.get_cast_member_key("Man", "b2")))

    def test_applied_suggestion_updates_the_member_stored_under_mains_key(self):
        candidate = {"adapter_id": "v1", "name": "V1", "type": "lora", "gender": "unknown", "description": ""}
        # The last row creates a new member: it is stored under main's key
        # `strauß`, not the fold `strauss`.
        for members, character, expected in (
                ({"strauß": {"name": "Strauß", "config": {"type": "custom"}}}, "STRAUSS", ["strauß"]),
                ({"strauß": {"name": "Strauß"}, "strauss": {"name": "STRAUSS"}}, "STRAUSS", 409),
                ({"hero": {"name": "Hero", "config": {"type": "custom"}}}, "Strauß", ["hero", "strauß"])):
            with self.subTest(members=sorted(members)), tempfile.TemporaryDirectory() as tmp:
                voice_path = os.path.join(tmp, "voice_config.json")
                library_path = Path(tmp) / "voice_library.json"
                library_path.write_text(json.dumps({"shared": {}, "casts": {"series": {"members": members}}}),
                                        encoding="utf-8")
                before = library_path.read_bytes()
                with patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", voice_path), \
                     patch_family(VOICE_ROUTE_MODULES, "VOICE_LIBRARY_PATH", str(library_path)), \
                     patch.object(core_module, "VOICE_LIBRARY_PATH", str(library_path)), \
                     patch_family(VOICE_ROUTE_MODULES, "get_active_book_id", return_value="book2"), \
                     patch_family(VOICE_ROUTE_MODULES, "_script_line_counts", return_value={character: 4}), \
                     patch_family(VOICE_ROUTE_MODULES, "_build_lora_candidates", return_value=[candidate]):
                    try:
                        voices_module._apply_voice_suggestions(
                            {character: {"adapter_id": "v1", "book_id": "book2"}}, "series")
                        status = None
                    except voices_module.HTTPException as error:
                        status = error.status_code
                stored = json.loads(library_path.read_text(encoding="utf-8"))["casts"]["series"]["members"]
                if expected == 409:
                    self.assertEqual(409, status)
                    self.assertEqual(before, library_path.read_bytes())
                else:
                    self.assertIsNone(status)
                    self.assertEqual(expected, sorted(stored))
                    self.assertEqual((character, "v1"), (stored["strauß"]["name"],
                                                         stored["strauß"]["config"]["adapter_id"]))


class MemberSpellingListTests(unittest.TestCase):
    """The `{members}` value of the doubled-member 409 (#2717). Synthetic names."""

    OLD, ATOMIC = "രാജന്‍", "രാജൻ"
    OLD_POINTS = "U+0D30 U+0D3E U+0D1C U+0D28 U+0D4D U+200D"
    ATOMIC_POINTS = "U+0D30 U+0D3E U+0D1C U+0D7B"

    def test_code_points_go_only_to_names_that_would_look_alike(self):
        # N3: case, `ı` and `ß` show on screen, so those names need none.
        nfd = "Zoë"
        for names, value in (
                (["KILIÇ", self.OLD, "Kılıç", self.ATOMIC],
                 f'"KILIÇ", "{self.OLD}" ({self.OLD_POINTS}), "Kılıç", '
                 f'"{self.ATOMIC}" ({self.ATOMIC_POINTS})'),
                (["Zoë", nfd], f'"Zoë" (U+005A U+006F U+00EB), "{nfd}" (U+005A U+006F U+0065 U+0308)'),
                (["i̇bo", "ibo"], '"i̇bo" (U+0069 U+0307 U+0062 U+006F), "ibo" (U+0069 U+0062 U+006F)'),
                (["Sam", "S​am"], '"Sam" (U+0053 U+0061 U+006D), "S​am" (U+0053 U+200B U+0061 U+006D)'),
                (["Sam", "Sam"], '"Sam", "Sam"'),
                (["STRAUSS", "Strauß", "Kılıç", "KILIÇ"], '"STRAUSS", "Strauß", "Kılıç", "KILIÇ"')):
            with self.subTest(names=ascii(names)):
                self.assertEqual(value, core_module.get_member_spelling_list(names))

    def test_dotted_dotless_i_ligatures_and_micro_sign_show_code_points(self):
        for plain, other, points in (("Mira", "Mı̇ra", "U+0131 U+0307"),
                                     ("Mira", "Mı\u0307\u0307ra", "U+0131 U+0307 U+0307"),
                                     ("Griffin", "Griﬃn", "U+FB03"),
                                     ("μara", "µara", "U+00B5")):
            with self.subTest(name=other):
                labels = core_module.get_member_spelling_list([plain, other]).split(", ")
                self.assertIn("U+", labels[0])
                self.assertIn(points, labels[1])
        self.assertEqual('"Mira", "Mıra"', core_module.get_member_spelling_list(["Mira", "Mıra"]))

    def test_the_first_difference_needs_no_deprecated_path_function(self):
        # Python 3.15 deprecates os.path.commonprefix(), which gave these positions before.
        for names, position in (({"abc", "abd", "abca"}, 2), (["Sam", "S\u200bam"], 1), (["Mira", "Mirabel"], 4),
                                (["x", "a"], 0), ({"same"}, 4), (["", "a"], 0)):
            with self.subTest(names=names):
                self.assertEqual(position, core_module._get_first_difference(names))
        with patch.object(os.path, "commonprefix", side_effect=AssertionError("deprecated")):
            self.assertIn("U+0131", core_module.get_member_spelling_list(["Mira", "M\u0131\u0307ra"]))
            self.assertIn("123=U+0307", core_module.get_member_spelling_list(
                ["Mi" + "\u0307" * count for count in (120, 121)]))

    def test_cut_members_show_differences_far_apart_and_missing_suffixes(self):
        first = "A" * 85 + "x" + "B" * 60
        names = [first, first.replace("x", "X"), first[:129] + "b" + first[130:]]
        for group in (names, names[::-1], names + [first[:-1], first + "B"]):
            labels = core_module.get_member_spelling_list(group).split(", ")
            self.assertEqual(len(group), len(set(labels)))
            self.assertIn("U+0078", labels[group.index(first)])
            self.assertIn("U+0062", labels[group.index(names[2])])
            self.assertTrue(all(label.count("U+") <= 32 for label in labels))

        # If a run of dots ends near the cut, both windows can contain
        # exactly the same suffix despite having different start offsets.
        for suffix in ("", "ra"):
            pair = ["Mi" + "\u0307" * count + suffix for count in (120, 121)]
            labels = core_module.get_member_spelling_list(pair).split(", ")
            self.assertEqual(2, len(set(labels)))
            self.assertIn("123=U+0307", labels[1])

    def test_a_long_name_is_cut_and_marked(self):
        # N2: two 1,005-character members gave a 16,194-character detail.
        names = ["Kılıç" + "a" * 1000, "KILIÇ" + "A" * 1000]
        self.assertEqual(f'"{names[0][:80]}"…, "{names[1][:80]}"…',
                         core_module.get_member_spelling_list(names))
        pool = {name.lower(): {"name": name} for name in names}
        with self.assertRaises(core_module.AppError) as refused:
            core_module.get_stored_member_key(pool, names[0].lower())
        self.assertLess(len(refused.exception.detail), 400)

    def test_long_look_alikes_show_the_code_points_where_they_differ(self):
        # A cut keeps each member readable: the code-point window starts at
        # the first difference, so the two names still read apart.
        for names, tails in (
                (["A" * 1000 + self.ATOMIC, "A" * 1000 + self.OLD],
                 (" U+0D7B)", " U+0D28 U+0D4D U+200D)")),
                # These differ only after the cut, so the cut text looks alike.
                (["A" * 100 + "b", "A" * 100 + "B"], (" U+0062)", " U+0042)"))):
            with self.subTest(names=ascii(names)[-30:]):
                value = core_module.get_member_spelling_list(names)
                labels = value.split(", ")
                self.assertEqual(2, len(labels))
                for name, label, tail in zip(names, labels, tails):
                    self.assertTrue(label.startswith(f'"{name[:80]}"… (… U+0041'), label[:120])
                    self.assertTrue(label.endswith(tail), label[-60:])
                    self.assertEqual(32, label.count("U+"))
                self.assertLess(len(value), 800)

    def test_a_long_code_point_list_is_marked_where_it_is_cut(self):
        # 41 and 43 code points: each name is shown whole, but the code-point
        # lists pass the cap of 32. `…` marks the code points left out.
        ra, chillu, old = "\u0d30", "\u0d7b", "\u0d28\u0d4d\u200d"
        for names, labels in (
                # They differ at the end: the window ends there.
                ([ra * 40 + chillu, ra * 40 + old],
                 [f'"{ra * 40 + chillu}" (… ' + "U+0D30 " * 31 + "U+0D7B)",
                  f'"{ra * 40 + old}" (… ' + "U+0D30 " * 29 + "U+0D28 U+0D4D U+200D)"]),
                # They differ at the start: the window starts there.
                ([chillu + ra * 40, old + ra * 40],
                 [f'"{chillu + ra * 40}" (U+0D7B ' + "U+0D30 " * 31 + "…)",
                  f'"{old + ra * 40}" (U+0D28 U+0D4D U+200D ' + "U+0D30 " * 29 + "…)"])):
            with self.subTest(names=ascii(names)[:40]):
                self.assertEqual(", ".join(labels), core_module.get_member_spelling_list(names))

    def test_members_past_the_cap_are_counted(self):
        names = [f"N{i}" for i in range(11)]
        self.assertEqual(", ".join(f'"N{i}"' for i in range(8)) + ", … +3",
                         core_module.get_member_spelling_list(names))
        self.assertEqual(", ".join(f'"N{i}"' for i in range(8)),
                         core_module.get_member_spelling_list(names[:8]))


class VoiceWriteMissingScriptTokenTests(unittest.TestCase):
    """#3410: voice-write routes with book_token refuse with 422 when no script is open."""

    def test_voice_write_routes_return_422_without_active_script(self):
        from fastapi.testclient import TestClient
        import app as app_mod
        import book_state_transaction as books
        import routers.voices as vr

        token = "0" * 64
        routes = (
            ("DELETE", f"/api/voices/0/delivery_clips/whisper?book_token={token}", None),
            ("DELETE", f"/api/voices/0/style_timeline/0?book_token={token}", None),
            ("DELETE", f"/api/voices/0/version_timeline?book_token={token}&expected_timeline_revision={token}", None),
            ("DELETE", f"/api/voices/0/versions/0?book_token={token}", None),
            ("POST", "/api/narrator/strategy", {"strategy": "global", "book_token": token}),
            ("POST", "/api/voices/0/delivery_clips/whisper",
             {"ref_audio": "a.wav", "ref_text": "hi", "book_token": token}),
            ("POST", "/api/voices/0/delivery_clips/whisper/freeze",
             {"preview_file": "p.wav", "book_token": token}),
            ("POST", "/api/voices/0/delivery_lines",
             {"lines": [{"from_index": 0, "clip": "whisper"}], "book_token": token}),
            ("POST", "/api/voices/0/style_timeline",
             {"from_index": 0, "character_style": "calm", "book_token": token}),
            ("POST", "/api/voices/0/version_timeline", {"points": [], "book_token": token}),
            ("POST", "/api/voices/0/versions",
             {"version_id": "v1", "label": "v1", "type": "custom", "voice": "Ryan", "book_token": token}),
            ("POST", "/api/voices/0/delivery_clips/whisper/preview", {"book_token": token}),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice_path = root / "voice_config.json"
            script_path = root / "annotated_script.json"
            with patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(voice_path)), \
                 patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script_path)):
                client = TestClient(app_mod.app, raise_server_exceptions=False)
                for method, url, body in routes:
                    with self.subTest(method=method, path=url.split("?")[0]):
                        response = (client.request(method, url, json=body)
                                    if body is not None else client.request(method, url))
                        self.assertEqual(422, response.status_code, response.text)
                        self.assertEqual({"detail": "Generate or open an active script first"},
                                         response.json())
                        self.assertNotIn(str(root), response.text)

                # _require_book_token uses include_voices=False, so corrupt voice_config.json
                # must not turn missing-script refusal into a JSONDecodeError 500.
                voice_path.write_text("{corrupt", encoding="utf-8")
                corrupt_missing = client.post("/api/narrator/strategy",
                                              json={"strategy": "global", "book_token": token})
                self.assertEqual(422, corrupt_missing.status_code, corrupt_missing.text)
                self.assertEqual({"detail": "Generate or open an active script first"},
                                 corrupt_missing.json())

                # Positive & stale-token controls once an active script exists.
                script_path.write_text(json.dumps([{"speaker": "NARRATOR", "text": "Once."}]),
                                       encoding="utf-8")
                voice_path.write_text(json.dumps({"NARRATOR": {"type": "custom", "voice": "Ryan"}}),
                                      encoding="utf-8")
                stale = client.post("/api/narrator/strategy",
                                    json={"strategy": "global", "book_token": token})
                self.assertEqual(409, stale.status_code, stale.text)
                self.assertEqual("safety.voice.book_changed_before_save",
                                 stale.json().get("message_key"))

                valid_token = books.get_book_snapshot_token(
                    books.get_book_snapshot(str(root), include_voices=False))
                ok = client.post("/api/narrator/strategy",
                                 json={"strategy": "global", "book_token": valid_token})
                self.assertEqual(200, ok.status_code, ok.text)
