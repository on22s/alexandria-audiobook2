"""Issue #3608: Persona and Voice Design prompts, their presets and the SYSTEM text reach real runs.

Every prompt and line in this module is synthetic. Nothing here quotes a published book.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid
import wave

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, strategies as st

import elinalise_advanced_personas
import elinalise_persona_llm
from elinalise_persona_llm import (
    PERSONA_GROUNDING_RULES, VOICE_DESIGN_SYSTEM_PROMPT, get_voice_design_system_message)
import experimental_prompts
import generate_personas as personas
from config_settings import AppConfig, PromptConfig
from perugius_http_errors import AppError, handle_app_error
from persona_prompts import load_persona_prompts
from routers import system
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from tests import hypothesis_profile  # noqa: F401
from tests.refactor_patch_helpers import patch_family
from tests.test_state_personas import state_script

SHIPPED_SYSTEM, SHIPPED_USER, SHIPPED_ADVANCED = load_persona_prompts()
CUSTOM_RULES = "Synthetic rule: name the timbre first.\nKeep {braces} as written."
PERSONA_PRESET = {"name": "Synthetic persona", "description": "why", "system_prompt": "Synthetic JSON only.",
                  "user_prompt": "Describe {speaker} from {sample_lines}."}
DESIGN_PRESET = {"name": "Synthetic design", "description": "", "system_prompt": CUSTOM_RULES,
                 "user_prompt": "Write a voice from {character_ref}."}
PROFILE = {"base_url": "http://localhost:1/v1", "api_key": "local", "model_name": "fixture"}


class SystemMessageTests(unittest.TestCase):
    def test_shipped_text_is_the_old_message_byte_for_byte(self):
        for blank in (None, "", "  \r\n\t"):
            with self.subTest(blank=blank):
                self.assertEqual("Synthetic persona." + PERSONA_GROUNDING_RULES,
                                 get_voice_design_system_message("Synthetic persona.", blank))
        self.assertEqual("Synthetic persona." + PERSONA_GROUNDING_RULES,
                         get_voice_design_system_message("Synthetic persona.", VOICE_DESIGN_SYSTEM_PROMPT))

    @given(st.text(max_size=80), st.text(max_size=80))
    def test_any_custom_text_replaces_the_rules_and_keeps_the_persona_text(self, persona, rules):
        message = get_voice_design_system_message(persona, rules)
        self.assertTrue(message.startswith(persona + " "))
        self.assertEqual(rules.strip() or PERSONA_GROUNDING_RULES.strip(), message[len(persona) + 1:])


class RuntimeTests(unittest.TestCase):
    """Drive generate_personas.main() from saved config text to the model request."""

    def run_main(self, root, prompts, script, *flags, voices=None):
        requests = []

        class Engine:
            def generate_voice_design(self, description, sample_text):
                path = root / "designed_voices/previews" / f"preview_{uuid.uuid4().hex}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(path), "wb") as stream:
                    stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                    stream.writeframes(b"\0\0" * 160)
                return str(path), None

        def reply(client, model, system_prompt, prompt, params, **kwargs):
            rows = re.findall(r"^\[(\d+)\] ARTHUR: ([^\n]+)", prompt, re.M)
            if rows:
                return {"ARTHUR": {"evidence": [{"entry_index": int(i), "quote": text} for i, text in rows],
                                   "sample_lines": [text for _, text in rows], "voice_clues": ["steady tone"]}}
            requests.append((system_prompt, prompt))
            line = next(row["text"] for row in script if row["text"] in prompt)
            return {"description": "Steady adult voice.", "ref_text": line}

        (root / "annotated_script.json").write_text(json.dumps(script), encoding="utf-8")
        (root / "voice_config.json").write_text(json.dumps(voices or {}), encoding="utf-8")
        with ExitStack() as stack:
            for name, value in (("get_runtime_data_dir", str(root)), ("load_app_config", {"prompts": prompts}),
                                ("get_active_llm_config", {"model_name": "fixture"}),
                                ("ensure_ideal_settings", (False, {"context_length": 32768}, "fixture")),
                                ("make_run_client", object()), ("TTSEngine", Engine())):
                stack.enter_context(patch.object(personas, name, return_value=value))
            stack.enter_context(patch_family((personas, elinalise_persona_llm, elinalise_advanced_personas),
                                             "call_llm_for_object", side_effect=reply))
            stack.enter_context(patch("sys.argv", ["generate_personas.py", *flags]))
            personas.main()
        return requests

    def get_requests(self, prompts, *flags, script=None):
        with tempfile.TemporaryDirectory() as directory:
            return self.run_main(Path(directory), prompts, script or state_script()[:11], *flags)

    def test_saved_text_replaces_the_rules_in_every_advanced_request(self):
        requests = self.get_requests({"persona_system_prompt": "Synthetic JSON only.",
                                      "voice_design_system_prompt": CUSTOM_RULES}, "--advanced")
        self.assertEqual({"Synthetic JSON only. " + CUSTOM_RULES}, {system for system, _ in requests})

    def test_configs_without_the_field_send_the_same_message_as_before(self):
        for saved in ({}, {"voice_design_system_prompt": None}, {"voice_design_system_prompt": " \n"}):
            with self.subTest(saved=saved):
                requests = self.get_requests(saved, "--advanced")
                self.assertEqual({SHIPPED_SYSTEM + PERSONA_GROUNDING_RULES}, {system for system, _ in requests})

    def test_every_state_of_a_character_uses_the_saved_text(self):
        script = state_script()
        requests = self.get_requests({"voice_design_system_prompt": CUSTOM_RULES}, "--advanced", script=script)
        for age in ("teen", "adult", "elderly"):
            self.assertTrue(any(f"{age} dialogue" in prompt for _, prompt in requests), age)
        self.assertGreaterEqual(len(requests), 4)
        self.assertEqual({SHIPPED_SYSTEM + " " + CUSTOM_RULES}, {system for system, _ in requests})

    def test_basic_personas_do_not_get_the_voice_design_text(self):
        requests = self.get_requests({"persona_system_prompt": "Synthetic JSON only.",
                                      "voice_design_system_prompt": CUSTOM_RULES})
        self.assertTrue(requests)
        for system_prompt, _ in requests:
            self.assertTrue(system_prompt.startswith("Synthetic JSON only."))
            self.assertNotIn("name the timbre first", system_prompt)


class PresetApiTests(unittest.TestCase):
    """Create, select, update, delete and reset through the routes Setup calls."""

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name, "config.json")
        config = patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats),
                              "CONFIG_PATH", str(self.path))
        config.__enter__()
        self.addCleanup(config.__exit__, None, None, None)
        manager = patch.object(system, "project_manager", SimpleNamespace(reset_engine=lambda: None, engine=None))
        manager.start()
        self.addCleanup(manager.stop)
        app = FastAPI()
        app.add_exception_handler(AppError, handle_app_error)
        app.include_router(system.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def payload(self, **prompts):
        return {"llm": PROFILE, "llm_local": PROFILE, "llm_mode": "local", "tts": {}, "prompts": prompts}

    def save(self, expected=200, **prompts):
        response = self.client.post("/api/config", json=self.payload(**prompts))
        self.assertEqual(expected, response.status_code, response.text)
        return response.json()

    def saved(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["prompts"]

    def shown(self):
        response = self.client.get("/api/config")
        self.assertEqual(200, response.status_code, response.text)
        return response.json()["prompts"]

    def write(self, **prompts):
        self.path.write_text(json.dumps(self.payload(**prompts)), encoding="utf-8")

    def test_presets_are_created_updated_selected_and_deleted(self):
        for family, preset, texts in (
                ("persona", PERSONA_PRESET, ("persona_system_prompt", "persona_user_prompt")),
                ("voice_design", DESIGN_PRESET, ("voice_design_system_prompt", "persona_advanced_prompt"))):
            with self.subTest(family=family):
                active = {texts[0]: preset["system_prompt"], texts[1]: preset["user_prompt"]}
                keys = (f"{family}_preset", f"{family}_prompt_presets")
                self.save(**active, **{keys[0]: preset["name"], keys[1]: [preset]})
                for prompts in (self.saved(), self.shown()):
                    self.assertEqual(preset["name"], prompts[keys[0]])
                    self.assertEqual([preset], prompts[keys[1]])
                    self.assertEqual(active, {key: prompts[key] for key in texts})

                edited = {**preset, "system_prompt": "Synthetic update."}
                self.save(**{**active, texts[0]: "Synthetic update."}, **{keys[0]: preset["name"], keys[1]: [edited]})
                self.assertEqual([edited], self.saved()[keys[1]])
                self.assertEqual("Synthetic update.", self.saved()[texts[0]])

                defaults = self.client.get("/api/default_prompts").json()
                self.save(**{texts[0]: defaults[f"{family}_system_prompt"], texts[1]: defaults[f"{family}_user_prompt"],
                             keys[0]: "default", keys[1]: []})
                self.assertEqual([], self.saved()[keys[1]])
                self.assertEqual("default", self.shown()[keys[0]])
                self.assertEqual(defaults[f"{family}_system_prompt"], self.shown()[texts[0]])

    def test_default_prompts_name_the_shipped_pair_of_each_family(self):
        defaults = self.client.get("/api/default_prompts").json()
        self.assertEqual((SHIPPED_SYSTEM, SHIPPED_USER),
                         (defaults["persona_system_prompt"], defaults["persona_user_prompt"]))
        self.assertEqual((PERSONA_GROUNDING_RULES.strip(), SHIPPED_ADVANCED),
                         (defaults["voice_design_system_prompt"], defaults["voice_design_user_prompt"]))
        self.assertEqual(SHIPPED_ADVANCED, defaults["persona_advanced_prompt"])

    def test_old_config_loads_with_the_shipped_text_and_no_presets(self):
        self.assertEqual(VOICE_DESIGN_SYSTEM_PROMPT, self.shown()["voice_design_system_prompt"], "no config file yet")
        self.write(persona_system_prompt="Synthetic old system.")
        shown = self.shown()
        self.assertEqual("Synthetic old system.", shown["persona_system_prompt"])
        self.assertEqual(VOICE_DESIGN_SYSTEM_PROMPT, shown["voice_design_system_prompt"])
        self.write(voice_design_system_prompt="Synthetic saved rules.")
        self.assertEqual("Synthetic saved rules.", self.shown()["voice_design_system_prompt"])
        model = PromptConfig(persona_system_prompt="Synthetic old system.")
        self.assertIsNone(model.voice_design_system_prompt)
        self.assertEqual(("default", [], "default", []), (model.persona_preset, model.persona_prompt_presets,
                                                          model.voice_design_preset, model.voice_design_prompt_presets))

    def test_an_unedited_copy_is_not_stored_but_edits_and_presets_are(self):
        copies = (VOICE_DESIGN_SYSTEM_PROMPT, VOICE_DESIGN_SYSTEM_PROMPT.replace(" ", "\r\n", 1) + "\n", "", None)
        for text in copies:
            with self.subTest(text=text and text[-20:]):
                self.save(voice_design_system_prompt=text)
                self.assertIsNone(self.saved()["voice_design_system_prompt"])
                self.assertEqual(VOICE_DESIGN_SYSTEM_PROMPT, self.shown()["voice_design_system_prompt"])
        self.save(voice_design_system_prompt=CUSTOM_RULES)
        self.assertEqual(CUSTOM_RULES, self.saved()["voice_design_system_prompt"])
        pinned = {**DESIGN_PRESET, "system_prompt": VOICE_DESIGN_SYSTEM_PROMPT}
        self.save(voice_design_system_prompt=VOICE_DESIGN_SYSTEM_PROMPT, voice_design_preset=pinned["name"],
                  voice_design_prompt_presets=[pinned])
        self.assertEqual(VOICE_DESIGN_SYSTEM_PROMPT, self.saved()["voice_design_system_prompt"],
                         "a named preset keeps the text it was saved with")

    def test_a_save_without_prompts_still_works(self):
        payload = self.payload()
        del payload["prompts"]
        response = self.client.post("/api/config", json=payload)
        self.assertEqual(200, response.status_code, response.text)

    def test_new_text_with_a_stray_brace_is_refused_and_nothing_is_saved(self):
        cases = {
            "Persona": {"persona_user_prompt": "Return {bad json} for {speaker}."},
            "Voice Design": {"persona_advanced_prompt": "Return {speaker} for {character_ref}."},
        }
        for step, active in cases.items():
            family, user = ("persona", "persona_user_prompt") if step == "Persona" else (
                "voice_design", "persona_advanced_prompt")
            preset = {"name": "Synthetic bad", "system_prompt": "", "user_prompt": active[user]}
            for prompts in (active, {f"{family}_prompt_presets": [preset]}):
                with self.subTest(step=step, keys=list(prompts)):
                    self.write(persona_system_prompt="Synthetic old system.")
                    before = self.path.read_bytes()
                    error = self.save(422, **prompts)
                    self.assertEqual("error.prompts.unescaped_braces", error["message_key"])
                    self.assertEqual((step, "default" if prompts is active else "Synthetic bad"),
                                     (error["message_values"]["step"], error["message_values"]["preset"]))
                    self.assertEqual(before, self.path.read_bytes())

    def test_a_new_preset_must_carry_the_characters_text(self):
        cases = (("persona", "Persona", "Describe {speaker}.", "{narrator_context}, {sample_lines}, {ref_candidates}"),
                 ("persona", "Persona", "No placeholder.", "{narrator_context}, {sample_lines}, {ref_candidates}"),
                 ("persona", "Persona", "Escaped {{sample_lines}}.", "{narrator_context}, {sample_lines}, {ref_candidates}"),
                 ("voice_design", "Voice Design", "No placeholder.", "{character_ref}"))
        for family, step, text, needed in cases:
            with self.subTest(text=text):
                preset = {"name": "Synthetic empty", "system_prompt": "", "user_prompt": text}
                error = self.save(400, **{f"{family}_prompt_presets": [preset]})
                self.assertEqual("error.prompts.missing_evidence", error["message_key"])
                self.assertEqual({"step": step, "preset": "Synthetic empty", "needed": needed},
                                 error["message_values"])
                self.assertIn(needed, error["detail"])
                self.assertFalse(self.path.exists())
        for field in ("narrator_context", "sample_lines", "ref_candidates", "sample_lines[0]"):
            with self.subTest(field=field):
                self.save(persona_prompt_presets=[
                    {"name": "Synthetic one", "system_prompt": "", "user_prompt": "Use {%s}." % field}])

    def test_a_preset_with_a_blank_user_text_means_the_shipped_text(self):
        blank = {"name": "Synthetic rules only", "description": "", "system_prompt": "Synthetic rules.", "user_prompt": ""}
        self.save(persona_prompt_presets=[blank], voice_design_prompt_presets=[blank])
        self.assertEqual([blank], self.saved()["persona_prompt_presets"])
        self.assertEqual([blank], self.saved()["voice_design_prompt_presets"])

    def test_the_active_text_alone_needs_no_placeholder(self):
        self.save(persona_user_prompt="Synthetic plain text.", persona_advanced_prompt="Synthetic plain text.")
        self.assertEqual("Synthetic plain text.", self.saved()["persona_advanced_prompt"])

    def test_text_that_is_already_saved_never_blocks_a_save(self):
        old = "Synthetic {odd text}\nwithout a placeholder"
        for family, key in (("persona", "persona_user_prompt"), ("voice_design", "persona_advanced_prompt")):
            preset = {"name": "default (edited)", "system_prompt": "", "user_prompt": old.replace("\n", "\r\n")}
            with self.subTest(family=family, source="active text"):
                self.write(**{key: old})
                self.save(**{key: old, f"{family}_preset": preset["name"], f"{family}_prompt_presets": [preset]})
            with self.subTest(family=family, source="saved preset"):
                self.write(**{f"{family}_prompt_presets": [preset]})
                self.save(**{key: old, f"{family}_prompt_presets": [preset]})
            with self.subTest(family=family, source="the other family"):
                other = "persona_advanced_prompt" if family == "persona" else "persona_user_prompt"
                self.write(**{other: old})
                self.save(422, **{key: old})

    def test_limits_match_the_other_preset_families(self):
        for prompts in ({"voice_design_system_prompt": "x" * 100_001}, {"persona_preset": ""},
                        {"voice_design_preset": "x" * 81}, {"persona_prompt_presets": [PERSONA_PRESET] * 51},
                        {"voice_design_prompt_presets": [{**DESIGN_PRESET, "name": ""}]},
                        {"voice_design_prompt_presets": [{**DESIGN_PRESET, "system_prompt": "x" * 100_001}]}):
            with self.subTest(prompts=list(prompts)), self.assertRaises(ValueError):
                PromptConfig(**prompts)
        PromptConfig(voice_design_system_prompt="x" * 100_000, persona_prompt_presets=[PERSONA_PRESET] * 50)

    def test_saving_the_loaded_form_again_previews_no_change(self):
        self.save()
        shown = self.shown()
        response = self.client.post("/api/config/preview", json=self.payload(
            voice_design_system_prompt=shown["voice_design_system_prompt"], voice_design_preset="default",
            voice_design_prompt_presets=[], persona_preset="default", persona_prompt_presets=[]))
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual([], response.json()["changes"])

    def test_preview_names_the_chosen_presets_but_never_the_prompt_text(self):
        self.save()
        response = self.client.post("/api/config/preview", json=self.payload(
            persona_preset=PERSONA_PRESET["name"], persona_prompt_presets=[PERSONA_PRESET],
            voice_design_preset=DESIGN_PRESET["name"], voice_design_prompt_presets=[DESIGN_PRESET],
            voice_design_system_prompt=CUSTOM_RULES))
        rows = {row["path"]: row["after"] for row in response.json()["changes"]}
        self.assertIn(PERSONA_PRESET["name"], rows["prompts.persona_preset"])
        self.assertIn(DESIGN_PRESET["name"], rows["prompts.voice_design_preset"])
        self.assertNotIn("name the timbre first", response.text)


class SavedTextScopeTests(unittest.TestCase):
    def test_damaged_saved_config_shapes_are_treated_as_empty(self):
        for saved in (None, [], "text", {}, {"prompts": None}, {"prompts": {"persona_prompt_presets": 7}}, {"prompts": {
                "persona_prompt_presets": "bad", "voice_design_prompt_presets": [None, 3, {"user_prompt": 4}],
                "persona_user_prompt": 5}}):
            with self.subTest(saved=saved):
                scopes = experimental_prompts._get_saved_prompt_texts_by_scope(saved)
                self.assertEqual(frozenset(), scopes["persona"])
                self.assertEqual(frozenset(), scopes["voice_design"])
                self.assertEqual({"user_box", "pass1", "pass3", "step2", "persona", "voice_design"}, set(scopes))

    def test_starting_a_script_run_does_not_judge_persona_text(self):
        prompts = {"persona_user_prompt": "Synthetic {odd text}", "persona_prompt_presets": [
            {"name": "Synthetic", "user_prompt": "No placeholder."}]}
        config = AppConfig.model_validate({"llm": PROFILE, "tts": {}, "prompts": prompts})
        checks = experimental_prompts.get_prompt_templates_to_check(config.model_dump(), mode="start")
        self.assertNotIn("Persona", {check.step for check in checks})


if __name__ == "__main__":
    unittest.main()
