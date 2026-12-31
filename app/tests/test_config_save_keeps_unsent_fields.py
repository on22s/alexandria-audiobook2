"""A Setup-tab save must not reset settings the tab does not render."""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import routers.system as system_module
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from tests import hypothesis_profile
from tests.refactor_patch_helpers import patch_family
from attribution_prompt_variants import resolve_attribution_preset
from config_settings import AppConfig


def _saved_config(tmp, generation, tts=None):
    profile = {"base_url": "http://localhost:1234/v1", "api_key": "k", "model_name": "m"}
    doc = {"llm": profile, "llm_mode": "local", "llm_local": profile,
           "tts": tts or {"mode": "local"}, "generation": generation}
    path = os.path.join(tmp, "config.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return path


class KeepUnsentFieldsTests(unittest.TestCase):
    def _save(self, tmp, payload):
        path = os.path.join(tmp, "config.json")
        with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", path), \
             patch.object(system_module.project_manager, "invalidate_config_cache"), \
             patch.object(system_module.project_manager, "engine", None):
            asyncio.run(system_module.save_config(AppConfig.model_validate(payload)))
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def test_hand_set_three_pass_and_rescue_values_survive_a_save_that_omits_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            _saved_config(tmp, {"chunk_size": 3000, "three_pass_chunk_size": 9000,
                                "context_rescue_windows": [1500], "context_rescue_retries": 5},
                          tts={"mode": "local", "external_timeout_seconds": 42})
            profile = {"base_url": "http://localhost:1234/v1", "api_key": "k", "model_name": "m"}
            # What an older Setup tab posts: generation with only the fields it shows.
            saved = self._save(tmp, {"llm": profile, "llm_mode": "local", "llm_local": profile,
                                     "tts": {"mode": "local"},
                                     "generation": {"chunk_size": 2500, "temperature": 0.4}})
            self.assertEqual(2500, saved["generation"]["chunk_size"], "sent fields are applied")
            self.assertEqual(0.4, saved["generation"]["temperature"])
            self.assertEqual(9000, saved["generation"]["three_pass_chunk_size"], "unsent field kept")
            self.assertEqual([1500], saved["generation"]["context_rescue_windows"])
            self.assertEqual(5, saved["generation"]["context_rescue_retries"])
            self.assertEqual(42, saved["tts"]["external_timeout_seconds"])

    def test_a_field_sent_at_its_default_value_is_applied_not_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            _saved_config(tmp, {"three_pass_chunk_size": 9000})
            profile = {"base_url": "http://localhost:1234/v1", "api_key": "k", "model_name": "m"}
            saved = self._save(tmp, {"llm": profile, "llm_mode": "local", "llm_local": profile,
                                     "tts": {"mode": "local"},
                                     "generation": {"three_pass_chunk_size": 3000}})
            self.assertEqual(3000, saved["generation"]["three_pass_chunk_size"],
                             "the client sent the default on purpose; the request decides, not equality with the default")

    def test_keep_unsent_fields_ignores_unknown_saved_keys(self):
        profile = {"base_url": "http://localhost:1234/v1", "api_key": "k", "model_name": "m"}
        cfg = AppConfig.model_validate({"llm": profile, "llm_mode": "local", "llm_local": profile,
                                        "tts": {"mode": "local"}, "generation": {"chunk_size": 3000}})
        merged = system_module.keep_unsent_fields(cfg, {"generation": {"not_a_field": 1, "top_k": 33}})
        self.assertEqual(33, merged.generation.top_k)
        self.assertFalse(hasattr(merged.generation, "not_a_field"))

    def test_form_save_preserves_hidden_llm_options_and_profile_identity(self):
        import copy
        from generate_script import get_generation_fingerprint, LLMGenParams
        from lmstudio_settings import get_active_llm_config
        def fingerprint(doc):
            profile = get_active_llm_config(doc)
            params = LLMGenParams('system','{chunk}',structured_output=profile['structured_output'])
            return get_generation_fingerprint('source',['source'],profile['model_name'],
                                              profile['base_url'],params,3000)
        for mode in ('local','remote'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                local = {'base_url':'http://localhost:1234/v1','model_name':'local-model',
                         'api_key':'local-key','structured_output':'off'}
                remote = {'base_url':'https://fixture.thundercompute.net/v1','model_name':'remote-model',
                          'api_key':'remote-key','structured_output':'off'}
                existing = {'llm_mode':mode,'llm_local':local,'llm_remote':remote,
                            'llm':copy.deepcopy(remote if mode == 'remote' else local),'tts':{'mode':'local'}}
                with open(os.path.join(tmp,'config.json'),'w') as handle:json.dump(existing,handle)
                payload = copy.deepcopy(existing)
                for section in ('llm','llm_local','llm_remote'):
                    payload[section].pop('structured_output');payload[section]['api_key']=system_module._REDACTED_SECRET
                payload['tts']['pause_same_speaker_ms'] = 321
                saved = self._save(tmp,payload)
                for section in ('llm','llm_local','llm_remote'):
                    self.assertEqual('off',saved[section]['structured_output'])
                    self.assertEqual(existing[section]['api_key'],saved[section]['api_key'])
                self.assertEqual(321,saved['tts']['pause_same_speaker_ms'])
                self.assertEqual(fingerprint(existing),fingerprint(saved))
                # An explicitly sent default is an edit, including after a mode switch.
                other = 'remote' if mode == 'local' else 'local'
                payload['llm_mode'] = other
                payload['llm_'+other]['structured_output'] = 'auto'
                switched = self._save(tmp,payload)
                self.assertEqual('auto',switched['llm']['structured_output'])
                self.assertEqual(other+'-key',switched['llm']['api_key'])
                self.assertEqual('off',switched['llm_'+mode]['structured_output'])

    def test_hidden_option_preservation_does_not_copy_headers_to_an_edited_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = {'base_url':'http://localhost:1234/v1','api_key':'old','model_name':'m',
                       'structured_output':'off','provider_headers':{'Authorization':'old-header'}}
            existing = {'llm_mode':'local','llm':profile,'llm_local':profile,'tts':{'mode':'local'}}
            with open(os.path.join(tmp,'config.json'),'w') as handle:json.dump(existing,handle)
            new = {'base_url':'http://localhost:4321/v1','api_key':'new','model_name':'m'}
            saved = self._save(tmp,{'llm_mode':'local','llm':new,'llm_local':new,'tts':{'mode':'local'}})
            self.assertEqual('off',saved['llm']['structured_output'])
            self.assertEqual({},saved['llm']['provider_headers'])
            self.assertEqual('new',saved['llm']['api_key'])




class AttributionPresetSaveTests(unittest.TestCase):
    """Saving Setup derives the run's prompt variant from the active preset,
    keeps a preset the client did not resend, and refuses a broken template."""

    def _save(self, tmp, payload):
        path = os.path.join(tmp, "config.json")
        with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", path), \
             patch.object(system_module.project_manager, "invalidate_config_cache"), \
             patch.object(system_module.project_manager, "engine", None):
            asyncio.run(system_module.save_config(AppConfig.model_validate(payload)))
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def _payload(self, **extra):
        profile = {"base_url": "http://localhost:1234/v1", "api_key": "k", "model_name": "m"}
        return {"llm": profile, "llm_mode": "local", "llm_local": profile,
                "tts": {"mode": "local"}, "generation": {}, **extra}

    def test_variant_is_derived_from_the_active_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            _saved_config(tmp, {})
            saved = self._save(tmp, self._payload(
                prompts={"attribution_preset": "mine"},
                prompt_presets=[{"name": "mine", "variant": "michel2_full",
                                 "system_prompt": "S", "user_prompt": "U"}]))
            self.assertEqual("michel2_full", saved["generation"]["three_pass_attribute_prompt_variant"])
            self.assertEqual("mine", saved["prompts"]["attribution_preset"])
            # a later save that names a builtin and does not resend presets
            # keeps the user's preset on disk and derives the builtin's variant
            saved = self._save(tmp, self._payload(prompts={"attribution_preset": "michel"}))
            self.assertEqual("michel", saved["generation"]["three_pass_attribute_prompt_variant"])
            self.assertEqual(["mine"], [p["name"] for p in saved["prompt_presets"]])

    def test_a_default_template_without_placeholders_is_refused(self):
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory() as tmp:
            _saved_config(tmp, {})
            with self.assertRaises(HTTPException) as ctx:
                self._save(tmp, self._payload(
                    prompts={"attribution_preset": "broken"},
                    prompt_presets=[{"name": "broken", "variant": "default",
                                     "system_prompt": "S", "user_prompt": "no placeholders"}]))
            self.assertEqual(400, ctx.exception.status_code)
            self.assertIn("{batch}", ctx.exception.detail)

    def test_preview_respects_experimental_alias_switch(self):
        legacy = asyncio.run(system_module.attribution_preview(
            system_module.AttributionPreviewRequest(cast_aliases=False)))
        experimental = asyncio.run(system_module.attribution_preview(
            system_module.AttributionPreviewRequest(cast_aliases=True)))
        self.assertNotIn('VALIDATED CAST ALIASES', legacy['user_message'])
        self.assertIn('VALIDATED CAST ALIASES', experimental['user_message'])
        self.assertIn('OLD PIET', experimental['user_message'])
        self.assertIn('sample cast aliases', experimental['note'])
        self.assertIn('Save Configuration', experimental['note'])

    def test_builtins_and_preview(self):
        builtins = system_module._builtin_prompt_presets()
        self.assertEqual(10, len(builtins))
        self.assertTrue(all(b["builtin"] and b["system_prompt"] for b in builtins))
        preview = asyncio.run(system_module.attribution_preview(
            system_module.AttributionPreviewRequest(variant="michel2_full", context_chars=1500)))
        self.assertIn("|n|", preview["system_prompt"])
        self.assertIn("BEFORE THE PASSAGE", preview["user_message"])
        self.assertIn('|1|"We sail at dawn, Lena."|1|', preview["user_message"])
        self.assertIn("PIET (also: OLD PIET)", preview["user_message"])
        spoken_preview = asyncio.run(system_module.attribution_preview(
            system_module.AttributionPreviewRequest(variant="michel2_spoken", context_chars=1500)))
        self.assertIn('Label only the spoken quotations', spoken_preview["system_prompt"])
        self.assertNotIn('[0]', spoken_preview["user_message"])
        self.assertIn('|1|', spoken_preview["user_message"])

        edited = asyncio.run(system_module.attribution_preview(
            system_module.AttributionPreviewRequest(
                variant="michel2", user_prompt="MY INSTRUCTION", cast_aliases=False)))
        self.assertTrue(edited["user_message"].endswith("MY INSTRUCTION"))
        with_aliases = asyncio.run(system_module.attribution_preview(
            system_module.AttributionPreviewRequest(variant="michel2", user_prompt="MY INSTRUCTION")))
        self.assertTrue(with_aliases["user_message"].startswith(
            edited["user_message"] + "\n\nVALIDATED CAST ALIASES "))
        from fastapi import HTTPException
        with self.assertRaises(HTTPException):
            asyncio.run(system_module.attribution_preview(
                system_module.AttributionPreviewRequest(variant="default", user_prompt="no placeholders")))


PROFILE = {"base_url": "http://localhost:1234/v1", "api_key": "k", "model_name": "m"}
SENT = {"llm": PROFILE, "llm_mode": "local", "llm_local": PROFILE, "tts": {"mode": "local"}}
GENERATION = {"cast_list_incremental": False, "temperature": 0.123, "three_pass_chunk_size": 9000}
VARIANT = "three_pass_attribute_prompt_variant"
OWN_PRESET = {"name": "mine", "variant": "michel", "system_prompt": "S", "user_prompt": "U"}
PROMPTS = {"cast_preset": "short", "review_labels_only": True,
           "cast_prompt_presets": [{"name": "short", "description": "", "whole_book_prompt": "W", "incremental_prompt": "I"}]}


class SectionLeftOutTests(unittest.TestCase):
    """A client that leaves out a whole section did not ask to reset it (#4636)."""

    def _post(self, body, route="/api/config", **saved):
        app = FastAPI()
        app.include_router(system_module.router)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({**SENT, "generation": GENERATION, "prompts": PROMPTS, **saved}, handle)
            with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), "CONFIG_PATH", path), \
                    patch.object(system_module.project_manager, "invalidate_config_cache"), \
                    patch.object(system_module.project_manager, "engine", None):
                reply = TestClient(app).post(route, json={**SENT, **body})
            self.assertEqual(200, reply.status_code, reply.text)
            with open(path, encoding="utf-8") as handle:
                return reply.json(), json.load(handle)

    def test_a_save_without_a_section_keeps_all_that_was_saved_in_it(self):
        for body in ({}, {"generation": {}}, {"prompts": {}}):
            with self.subTest(body=body):
                _, saved = self._post(body)
                for section, expected in (("generation", GENERATION), ("prompts", PROMPTS)):
                    for name, value in expected.items():
                        self.assertEqual(value, (saved[section] or {}).get(name), f"{section}.{name}")

    def test_the_preview_of_that_save_lists_no_change(self):
        _, complete = self._post({"generation": GENERATION, "prompts": PROMPTS})
        preview, _ = self._post({}, "/api/config/preview", **complete)
        self.assertEqual([], preview["changes"])

    def test_a_sent_value_and_a_sent_null_still_replace_the_saved_one(self):
        _, saved = self._post({"generation": {"cast_list_incremental": True}, "prompts": {"cast_preset": "default"}})
        self.assertEqual((True, 0.123), (saved["generation"]["cast_list_incremental"], saved["generation"]["temperature"]))
        self.assertEqual(("default", PROMPTS["cast_prompt_presets"]),
                         (saved["prompts"]["cast_preset"], saved["prompts"]["cast_prompt_presets"]))
        _, saved = self._post({"generation": None, "prompts": None})
        self.assertEqual((True, 0.6), (saved["generation"]["cast_list_incremental"], saved["generation"]["temperature"]))
        self.assertIsNone(saved["prompts"])

    def test_a_save_keeps_the_variant_from_before_preset_selection(self):
        legacy_generation = {**GENERATION, "three_pass_attribute_prompt_variant": "michel"}
        for body, expected in (
            ({}, "michel"),
            ({"generation": {}}, "michel"),
            ({"prompts": {"review_labels_only": False}}, "michel"),
            ({"generation": {"three_pass_attribute_prompt_variant": "default"}}, "default"),
            ({"prompts": {"attribution_preset": "michel2_full"}}, "michel2_full"),
        ):
            with self.subTest(body=body):
                _, saved = self._post(body, generation=legacy_generation)
                self.assertEqual(expected, saved["generation"]["three_pass_attribute_prompt_variant"])
                self.assertEqual(expected, saved["prompts"]["attribution_preset"])
                self.assertEqual(PROMPTS["cast_prompt_presets"], saved["prompts"]["cast_prompt_presets"])
                self.assertIs(False, saved["generation"]["cast_list_incremental"])

    def test_a_variant_sent_without_a_preset_replaces_the_saved_preset(self):
        for preset, body, expected in (
                ("michel", {"generation": {VARIANT: "default"}}, ("default", "default")),
                ("mine", {"generation": {VARIANT: "default"}, "prompts": {}}, ("default", "default")),
                ("mine", {"generation": {VARIANT: "michel"}}, ("michel", "mine")),       # It is the variant of this preset.
                ("michel", {"generation": {VARIANT: "michel"}, "prompts": {"attribution_preset": "default"}}, ("default", "default"))):
            with self.subTest(preset=preset, body=body):
                _, saved = self._post(body, generation={**GENERATION, VARIANT: "michel"}, prompt_presets=[OWN_PRESET],
                                      prompts={**PROMPTS, "attribution_preset": preset})
                self.assertEqual(expected, (saved["generation"][VARIANT], saved["prompts"]["attribution_preset"]))
                self.assertEqual(expected[0], resolve_attribution_preset(saved)[0], "the variant that a run uses")
                self.assertEqual(PROMPTS["cast_prompt_presets"], saved["prompts"]["cast_prompt_presets"])
        for prompts in ({"prompts": None}, {}):          # A sent null, and prompts that were never saved.
            _, saved = self._post({"generation": {VARIANT: "default"}, **prompts}, prompts=None)
            self.assertEqual(("default", None), (saved["generation"][VARIANT], saved["prompts"]))

    @given(variant=st.sampled_from((None, "michel", "default", "michel2_full")),
           preset=st.sampled_from((None, "michel", "default", "mine", "deleted")),
           sent=st.sampled_from((None, "michel", "default", "michel2_full")),
           sections=st.sets(st.sampled_from(("generation", "prompts"))))
    @example(variant="michel", preset=None, sent=None, sections=set())
    @example(variant="michel", preset="michel", sent="default", sections=set())
    @example(variant="michel", preset="deleted", sent=None, sections=set())
    def test_a_save_changes_the_attribution_prompt_only_on_request(self, variant, preset, sent, sections):
        """A run uses the same prompt after a save that names no variant and no preset, and the sent variant otherwise."""
        existing = {**SENT, "generation": {VARIANT: variant} if variant else {}, "prompt_presets": [OWN_PRESET],
                    "prompts": {**PROMPTS, **({"attribution_preset": preset} if preset else {})}}
        body = {**{section: {} for section in sections}, **({"generation": {VARIANT: sent}} if sent else {})}
        saved = julie_config_secrets.get_config_to_save(AppConfig.model_validate({**SENT, **body}), existing).model_dump()
        used, before = resolve_attribution_preset(saved), resolve_attribution_preset(existing)
        self.assertEqual(used[0], saved["generation"][VARIANT])
        if sent in (None, before[0]):
            self.assertEqual(before, used)
            self.assertEqual(preset or before[2], saved["prompts"]["attribution_preset"])
        else:
            self.assertEqual((sent, None), used[:2])

    def test_without_saved_values_the_defaults_are_written(self):
        for nothing in (None, "damaged", []):
            with self.subTest(nothing=nothing):
                _, saved = self._post({}, generation=nothing, prompts=nothing)
                self.assertIs(True, saved["generation"]["cast_list_incremental"])
                self.assertIsNone(saved["prompts"])

    @given(generation=st.fixed_dictionaries({}, optional={
               "cast_list_incremental": st.booleans(), "temperature": st.floats(0, 2), "top_k": st.integers(0, 200),
               "three_pass_turn_slip_recheck": st.booleans(), "cast_list_max_tokens": st.integers(1, 10**6)}),
           prompts=st.fixed_dictionaries({}, optional={
               "review_labels_only": st.booleans(), "system_prompt": st.text(max_size=20), "cast_preset": st.text(min_size=1, max_size=20)}),
           sent=st.sets(st.sampled_from(("generation", "prompts"))))
    @example(generation={"cast_list_incremental": False}, prompts={}, sent=set())
    def test_no_save_changes_a_value_that_the_client_did_not_send(self, generation, prompts, sent):
        existing = {**SENT, "generation": generation, "prompts": prompts}
        config = AppConfig.model_validate({**SENT, **{section: {} for section in sent}})
        saved = julie_config_secrets.get_config_to_save(config, existing).model_dump()
        for section, expected in (("generation", generation), ("prompts", prompts)):
            self.assertEqual(expected, {name: (saved[section] or {}).get(name) for name in expected})

    def test_uses_shared_hypothesis_profile(self):
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS] * 2,
                         list(hypothesis_profile.given_test_settings(sys.modules[__name__]).values()))


if __name__ == "__main__":
    unittest.main()
