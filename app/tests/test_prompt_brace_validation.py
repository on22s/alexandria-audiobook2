"""Issue #3925: refuse custom prompt templates with unescaped JSON braces at save time.

Covers single-pass user_prompt, Step 1 (pass1_prompt_presets), Step 3
(pass3_prompt_presets), canonical Step 2 presets, already-saved config loading
+ start refusal, and four-language UI catalog messages. All inputs are synthetic.
"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
from pydantic import ValidationError

from tests import hypothesis_profile
from attribution_prompt_variants import MICHEL2_INSTRUCTION, builtin_texts, validate_preset_texts
import config_settings as cs
from core import AppError, handle_app_error
from experimental_prompts import (
    PromptTemplateBraceError,
    validate_active_saved_script_prompts,
    validate_prompt_template_braces,
)
from routers import script as script_router
from routers import system

I18N_DIR = Path(__file__).resolve().parent.parent / "static" / "i18n"


def _config_payload(prompts, prompt_presets=None):
    profile = {"base_url": "http://localhost:1/v1", "api_key": "local", "model_name": "fixture"}
    body = {
        "llm": profile, "llm_local": profile, "llm_mode": "local",
        "tts": {}, "prompts": prompts,
    }
    if prompt_presets is not None:
        body["prompt_presets"] = prompt_presets
    return body


class PromptBraceValidationTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.add_exception_handler(AppError, handle_app_error)
        self.app.include_router(system.router)
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.path = Path(self.root.name, "config.json")
        self.path.write_text("{}", encoding="utf-8")
        for patcher in (
            patch.object(system, "CONFIG_PATH", str(self.path)),
            patch.object(system, "project_manager", SimpleNamespace(reset_engine=lambda: None, engine=None)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(self.app)

    def test_json_example_is_refused_by_prompt_config_and_save_endpoint(self):
        cases = (
            ("single_pass", {"user_prompt": 'Return JSON like {"speaker": "Alice"}\n{context}\n{chunk}'}, "{context}, {chunk}"),
            ("pass1", {
                "pass1_preset": "custom1",
                "pass1_prompt_presets": [{"name": "custom1", "system_prompt": "S",
                                          "user_prompt": 'Return JSON like {"type": "SPOKEN", "text": "Hi"}\n{chunk}'}],
            }, "{chunk}"),
            ("pass3", {
                "pass3_preset": "custom3",
                "pass3_prompt_presets": [{"name": "custom3", "system_prompt": "S",
                                          "user_prompt": 'Return JSON like {"n": 0, "instruct": "calm"}\n{batch}'}],
            }, "{batch}"),
            ("unmatched_open", {"user_prompt": "Broken { brace\n{context}\n{chunk}"}, "{context}, {chunk}"),
            ("unmatched_close", {
                "pass1_preset": "c1",
                "pass1_prompt_presets": [{"name": "c1", "system_prompt": "S", "user_prompt": "Broken } brace {chunk}"}],
            }, "{chunk}"),
        )
        for label, prompts, expected_allowed in cases:
            with self.subTest(case=label):
                with self.assertRaises(ValidationError) as raised:
                    cs.PromptConfig(**prompts)
                self.assertIn("curly braces", str(raised.exception))
                self.assertIn("{{ and }}", str(raised.exception))

                before = self.path.read_bytes()
                resp = self.client.post("/api/config", json=_config_payload(prompts))
                self.assertEqual(422, resp.status_code, resp.text)
                body = resp.json()
                self.assertEqual("error.prompts.unescaped_braces", body.get("message_key"))
                self.assertEqual({"allowed": expected_allowed}, body.get("message_values"))
                self.assertIn("curly braces", body["detail"])
                self.assertEqual(before, self.path.read_bytes())

    def test_doubled_braces_and_builtin_passage_instructions_are_accepted(self):
        valid_cases = (
            ("escaped_single_pass", {"user_prompt": 'Return JSON like {{"speaker": "Alice"}}\n{context}\n{chunk}'}, None),
            ("escaped_pass1", {
                "pass1_preset": "custom1",
                "pass1_prompt_presets": [{"name": "custom1", "system_prompt": "S",
                                          "user_prompt": 'Return JSON like {{"type": "SPOKEN"}}\n{chunk}'}],
            }, None),
            ("escaped_pass3", {
                "pass3_preset": "custom3",
                "pass3_prompt_presets": [{"name": "custom3", "system_prompt": "S",
                                          "user_prompt": 'Return JSON like {{"n": 0, "instruct": "calm"}}\n{batch}'}],
            }, None),
            ("builtin_michel2_full", {"attribution_preset": "michel2_full", "user_prompt": MICHEL2_INSTRUCTION}, None),
            ("builtin_default_attr", {"attribution_preset": "default", "user_prompt": builtin_texts("default")["user"]}, None),
            ("custom_passage_preset", {
                "attribution_preset": "my-michel",
                "user_prompt": 'Custom passage instruction returning {"n", "speaker"}.',
            }, [{
                "name": "my-michel", "variant": "michel2_full", "system_prompt": "S",
                "user_prompt": 'Custom passage instruction returning {"n", "speaker"}.',
            }]),
            ("custom_named_canonical_preset", {
                "attribution_preset": "My Step 2",
                "user_prompt": 'ROSTER: {roster}\nReturn {{"n", "speaker"}}\n{batch}',
            }, [{
                "name": "My Step 2", "variant": "default", "system_prompt": "S",
                "user_prompt": 'ROSTER: {roster}\nReturn {{"n", "speaker"}}\n{batch}',
            }]),
        )
        for label, prompts, prompt_presets in valid_cases:
            with self.subTest(case=label):
                resp = self.client.post("/api/config", json=_config_payload(prompts, prompt_presets=prompt_presets))
                self.assertEqual(200, resp.status_code, resp.text)

    def test_canonical_step2_preset_with_json_braces_is_refused(self):
        problem = validate_preset_texts(
            "default", {"user": 'Return {"speaker": "Alice"}\n{roster}\n{batch}'}
        )
        self.assertIsNotNone(problem)
        self.assertIn("curly braces", problem)
        self.assertIsNone(validate_preset_texts(
            "default", {"user": 'Return {{"speaker": "Alice"}}\n{roster}\n{batch}'}
        ))

    def test_already_saved_bad_prompt_still_loads_and_fails_clearly_at_generation_start(self):
        bad_pass1 = 'Return JSON like {"type": "SPOKEN"}\n{chunk}'
        self.path.write_text(json.dumps(_config_payload({
            "pass1_preset": "legacy-bad",
            "pass1_prompt_presets": [{"name": "legacy-bad", "system_prompt": "S", "user_prompt": bad_pass1}],
        })), encoding="utf-8")
        # Existing saved config still loads so Setup can open and repair it.
        loaded = cs.load_app_config_result(str(self.path))
        self.assertEqual((), loaded.warnings)
        plain = cs.load_app_config(str(self.path))
        self.assertEqual(bad_pass1, plain["prompts"]["pass1_prompt_presets"][0]["user_prompt"])
        self.assertEqual(200, self.client.get("/api/config").status_code)

        # Active check refuses clearly with a localized key before generation starts.
        with self.assertRaises(PromptTemplateBraceError):
            validate_active_saved_script_prompts(loaded.data)
        with self.assertRaises(AppError) as raised:
            script_router._validate_saved_script_prompts(plain)
        self.assertEqual(400, raised.exception.status_code)
        self.assertEqual("error.prompts.saved_unescaped_braces", raised.exception.message_key)
        self.assertEqual({"allowed": "{chunk}"}, raised.exception.message_values)

    def test_all_four_languages_define_both_prompt_brace_error_keys(self):
        for locale in ("en", "es-419", "ja", "zh-CN"):
            catalog = json.loads((I18N_DIR / f"ui.{locale}.json").read_text(encoding="utf-8"))
            for key in ("error.prompts.unescaped_braces", "error.prompts.saved_unescaped_braces"):
                with self.subTest(locale=locale, key=key):
                    self.assertIn(key, catalog)
                    self.assertIn("{allowed}", catalog[key])
                    self.assertIn("{{", catalog[key])
                    self.assertIn("}}", catalog[key])


class PromptBracePropertyTests(unittest.TestCase):
    def test_property_tests_use_the_shared_profile(self):
        import sys
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, item in configured.items():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item, name)

    @given(
        text=st.text(alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")), max_size=60),
        allowed=st.sampled_from((("chunk",), ("batch",), ("context", "chunk"), ("roster", "batch"))),
    )
    @example(text='Return JSON like {"speaker": "Alice"}\n{context}\n{chunk}', allowed=("context", "chunk"))
    @example(text='Return JSON like {{"speaker": "Alice"}}\n{context}\n{chunk}', allowed=("context", "chunk"))
    def test_accepted_template_never_crashes_str_format(self, text, allowed):
        try:
            validate_prompt_template_braces(text, allowed)
        except PromptTemplateBraceError:
            return
        rendered = text.format(**{name: "SAMPLE" for name in allowed})
        self.assertIsInstance(rendered, str)

    @given(
        json_key=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12),
        json_val=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12),
        allowed=st.sampled_from((("chunk",), ("batch",), ("context", "chunk"))),
    )
    @example(json_key="speaker", json_val="Alice", allowed=("context", "chunk"))
    @example(json_key="text", json_val="Hello", allowed=("chunk",))
    def test_unescaped_json_example_is_always_refused(self, json_key, json_val, allowed):
        placeholders = "\n".join(f"{{{name}}}" for name in allowed)
        bad = f'Return JSON like {{"{json_key}": "{json_val}"}}\n{placeholders}'
        with self.assertRaises(PromptTemplateBraceError):
            validate_prompt_template_braces(bad, allowed)
        good = f'Return JSON like {{{{"{json_key}": "{json_val}"}}}}\n{placeholders}'
        self.assertEqual(good, validate_prompt_template_braces(good, allowed))


if __name__ == "__main__":
    unittest.main()
