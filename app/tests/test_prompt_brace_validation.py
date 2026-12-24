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

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from attribution_prompt_variants import MICHEL2_INSTRUCTION, builtin_texts, validate_preset_texts
import config_settings as cs
from core import AppError, handle_app_error
from experimental_prompts import (
    PromptTemplateBraceError,
    get_prompt_templates_to_check,
    validate_active_saved_script_prompts,
    validate_prompt_template_braces,
)
from routers import script as script_router
from routers import system

I18N_DIR = Path(__file__).resolve().parent.parent / "static" / "i18n"


def _config_payload(prompts, prompt_presets=None, generation=None):
    profile = {"base_url": "http://localhost:1/v1", "api_key": "local", "model_name": "fixture"}
    body = {
        "llm": profile, "llm_local": profile, "llm_mode": "local",
        "tts": {}, "prompts": prompts,
    }
    if prompt_presets is not None:
        body["prompt_presets"] = prompt_presets
    if generation is not None:
        body["generation"] = generation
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

    def test_json_example_is_refused_by_save_endpoint_naming_step_and_preset(self):
        cases = (
            ("single_pass", {"user_prompt": 'Return JSON like {"speaker": "Alice"}\n{context}\n{chunk}'},
             None, "Single-pass", "User Prompt", "{context}, {chunk}"),
            ("pass1", {
                "pass1_preset": "custom1",
                "pass1_prompt_presets": [{"name": "custom1", "system_prompt": "S",
                                          "user_prompt": 'Return JSON like {"type": "SPOKEN", "text": "Hi"}\n{chunk}'}],
            }, None, "Step 1", "custom1", "{chunk}"),
            ("pass3", {
                "pass3_preset": "custom3",
                "pass3_prompt_presets": [{"name": "custom3", "system_prompt": "S",
                                          "user_prompt": 'Return JSON like {"n": 0, "instruct": "calm"}\n{batch}'}],
            }, None, "Step 3", "custom3", "{batch}"),
            ("unselected_step2_template", {}, [{
                "name": "unselected-s2", "variant": "aliases", "system_prompt": "S",
                "user_prompt": 'Return {"speaker": "Alice"}\n{roster}\n{batch}',
            }], "Step 2", "unselected-s2", "{roster}, {batch}"),
            ("unmatched_open", {"user_prompt": "Broken { brace\n{context}\n{chunk}"},
             None, "Single-pass", "User Prompt", "{context}, {chunk}"),
            ("unmatched_close", {
                "pass1_preset": "c1",
                "pass1_prompt_presets": [{"name": "c1", "system_prompt": "S", "user_prompt": "Broken } brace {chunk}"}],
            }, None, "Step 1", "c1", "{chunk}"),
        )
        for label, prompts, prompt_presets, expected_step, expected_preset, expected_allowed in cases:
            with self.subTest(case=label):
                before = self.path.read_bytes()
                resp = self.client.post("/api/config", json=_config_payload(prompts, prompt_presets=prompt_presets))
                self.assertEqual(422, resp.status_code, resp.text)
                body = resp.json()
                self.assertEqual("error.prompts.unescaped_braces", body.get("message_key"))
                self.assertEqual(
                    {"step": expected_step, "preset": expected_preset, "allowed": expected_allowed},
                    body.get("message_values"),
                )
                self.assertIn(expected_step, body["detail"])
                self.assertIn(expected_preset, body["detail"])
                self.assertIn("curly braces", body["detail"])
                self.assertEqual(before, self.path.read_bytes())

    def test_doubled_braces_format_specs_and_builtin_passage_instructions_are_accepted(self):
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
            ("pass1_conversion_s", {
                "pass1_preset": "fmt1",
                "pass1_prompt_presets": [{"name": "fmt1", "system_prompt": "S", "user_prompt": "Text {chunk!s}"}],
            }, None),
            ("pass1_spec_s", {
                "pass1_preset": "fmt2",
                "pass1_prompt_presets": [{"name": "fmt2", "system_prompt": "S", "user_prompt": "Text {chunk:s}"}],
            }, None),
            ("pass1_index_0", {
                "pass1_preset": "fmt3",
                "pass1_prompt_presets": [{"name": "fmt3", "system_prompt": "S", "user_prompt": "First {chunk[0]}"}],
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

        # Unsafe or failing format expressions remain refused.
        for bad_expr in ("{chunk:d}", "{chunk.__class__}", "{chunk:999999999}", "{chunk[99]}"):
            with self.subTest(bad_expr=bad_expr):
                with self.assertRaises(PromptTemplateBraceError):
                    validate_prompt_template_braces(f"Text {bad_expr}", ("chunk",), step="Step 1", preset="bad")

    def test_text_that_is_saved_already_never_blocks_a_save_or_delete(self):
        """Setup sends every preset with each save/delete, including untouched old broken ones."""
        broken = [{"name": f"old {n}", "system_prompt": "S", "user_prompt": f'Give {{"n": {n}}}\n{{chunk}}'} for n in (1, 2)]
        mine = [
            {"name": "mine", "variant": "default", "system_prompt": "S", "user_prompt": "{roster}\n{batch}"},
            {"name": "words", "variant": "michel2_full", "system_prompt": "S", "user_prompt": 'Return {"n", "speaker"}.'},
        ]
        stored = _config_payload({"pass1_prompt_presets": broken}, prompt_presets=mine)
        repaired = {**broken[0], "user_prompt": 'Give {{"n": 1}}\n{chunk}'}
        cases = {
            "change unrelated setting": ({"pass1_prompt_presets": broken}, mine, {"chunk_size": 4000, "max_tokens": 5000}),
            "select old broken preset": ({"pass1_preset": "old 1", "pass1_prompt_presets": broken}, mine, None),
            "delete one of two broken presets": ({"pass1_prompt_presets": broken[1:]}, mine, None),
            "repair one of two broken presets": ({"pass1_prompt_presets": [repaired, broken[1]]}, mine, None),
            # deletePromptPreset switches to michel2_full while leaving the deleted preset's text in #user-prompt.
            "delete own Step 2 template preset": (
                {"attribution_preset": "michel2_full", "user_prompt": mine[0]["user_prompt"]}, mine[1:], None),
            "delete own Step 2 passage preset": (
                {"attribution_preset": "michel2_full", "user_prompt": mine[1]["user_prompt"]}, mine[:1], None),
        }
        for label, (prompts, presets, gen) in cases.items():
            with self.subTest(case=label):
                self.path.write_text(json.dumps(stored), encoding="utf-8")
                resp = self.client.post("/api/config", json=_config_payload(prompts, prompt_presets=presets, generation=gen))
                self.assertEqual(200, resp.status_code, resp.text)

        # Editing the single-pass box while a custom passage preset is selected (text differs) is still checked,
        # and uses Single-pass ({context}, {chunk}) rather than mistakenly treating the passage preset as default Step 2.
        for label, bad_box in (
            ("json_in_box", 'Edited {"bad": 1}\n{context}\n{chunk}'),
            ("step2_fields_in_passage_box", "ROSTER {roster}\nLINES {batch}"),
        ):
            with self.subTest(case=label):
                self.path.write_text(json.dumps(stored), encoding="utf-8")
                resp_edited_box = self.client.post("/api/config", json=_config_payload(
                    {"attribution_preset": "words", "user_prompt": bad_box},
                    prompt_presets=mine,
                ))
                self.assertEqual(422, resp_edited_box.status_code, resp_edited_box.text)

        # Adding a new broken Step 2 template preset (unselected) or pasting old Step 1 text into Step 3 is refused.
        for label, payload in (
            ("new unselected Step 2 template", _config_payload({}, prompt_presets=[*mine, {
                "name": "new-s2", "variant": "aliases", "system_prompt": "S", "user_prompt": '{"a": 1}{roster}{batch}',
            }])),
            ("old Step 1 text pasted into Step 3", _config_payload({
                "pass3_preset": "copied",
                "pass3_prompt_presets": [{"name": "copied", "system_prompt": "S", "user_prompt": broken[0]["user_prompt"]}],
            }, prompt_presets=mine)),
        ):
            with self.subTest(case=label):
                self.path.write_text(json.dumps(stored), encoding="utf-8")
                resp = self.client.post("/api/config", json=payload)
                self.assertEqual(422, resp.status_code, resp.text)

    def test_one_decision_function_drives_start_routes_and_modes(self):
        """Start routes check Step 1 only when the model performs Step 1, plus active Step 2/3 templates."""
        bad1 = {"name": "old1", "system_prompt": "S", "user_prompt": 'Give {"type": "x"}\n{chunk}'}
        bad2 = {"name": "old2", "variant": "default", "system_prompt": "S", "user_prompt": 'Give {"speaker": "A"}\n{roster}\n{batch}'}
        bad3 = {"name": "old3", "system_prompt": "S", "user_prompt": 'Give {"n": 1}\n{batch}'}
        # Default selection ignores even a preset literally named "default".
        default_named = {"prompts": {"pass1_preset": "default", "pass1_prompt_presets": [{**bad1, "name": "default"}]},
                         "generation": {"three_pass_segmentation": "llm"}}
        self.assertEqual([], get_prompt_templates_to_check(default_named, mode="start"))
        # Auto/quotes defer Step 1 until sizing knows llm_chunks > 0; llm checks immediately.
        for mode in ("auto", "quotes"):
            cfg = {"prompts": {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]},
                   "generation": {"three_pass_segmentation": mode}}
            validate_active_saved_script_prompts(cfg)
        for cfg, known in (
            ({"prompts": {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]},
              "generation": {"three_pass_segmentation": "llm"}}, None),
            ({"prompts": {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]}}, True),
            ({"prompts": {"attribution_preset": "old2"}, "prompt_presets": [bad2]}, None),
            ({"prompts": {"pass3_preset": "old3", "pass3_prompt_presets": [bad3]}}, None),
        ):
            with self.assertRaises(PromptTemplateBraceError):
                validate_active_saved_script_prompts(cfg, step1_uses_model=known)

        # Exercise both real start routes: start_script_generation and get_prepared_batch_script_jobs.
        clear_quotes = "Chapter 1\n\n" + "\n\n".join(
            f'Anna closed the door. “I will wait here, number {i},” said Anna. The rain fell.' for i in range(12)
        )
        broken_quotes = clear_quotes.replace("“", '"', 3).replace("”", "")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.json"
            state_path = root / "state.json"
            clear_file = root / "clear.txt"
            broken_file = root / "broken.txt"
            clear_file.write_text(clear_quotes, encoding="utf-8")
            broken_file.write_text(broken_quotes, encoding="utf-8")

            def run_single(seg, source_file, prompts_extra, prompt_presets=None, *, fail_before_admission=False):
                state_path.write_text(json.dumps({
                    "input_file_path": str(source_file), "active_book_id": "b", "book_generation": "g",
                }), encoding="utf-8")
                cfg_path.write_text(json.dumps(_config_payload(
                    {"attribution_preset": "default", **prompts_extra},
                    prompt_presets=prompt_presets or [],
                    generation={"chunk_size": 3000, "max_tokens": 4096, "three_pass_segmentation": seg},
                )), encoding="utf-8")
                admission_stub = (
                    (lambda c, s: (_ for _ in ()).throw(AssertionError("should refuse before admission")))
                    if fail_before_admission else (lambda c, s: (32768, None))
                )
                with patch.object(script_router, "DATA_DIR", str(root)), \
                     patch.object(script_router, "CONFIG_PATH", str(cfg_path)), \
                     patch.object(script_router, "SCRIPT_PATH", str(root / "script.json")), \
                     patch.object(script_router, "get_three_pass_admission_context", admission_stub), \
                     patch.object(script_router, "check_global_gpu_lock"), \
                     patch.object(script_router, "build_generate_script_command", side_effect=HTTPException(299, "reached")):
                    try:
                        script_router.start_script_generation(BackgroundTasks(), str(source_file), None)
                    except (AppError, HTTPException) as exc:
                        return exc
                raise AssertionError("Expected route to raise sentinel 299 or refusal")

            self.assertEqual(299, run_single("auto", clear_file, {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]}).status_code)
            self.assertEqual(299, run_single("quotes", broken_file, {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]}).status_code)
            for label, seg, src, p_extra, p_presets, step_name, preset_name, early in (
                ("auto_broken_quotes", "auto", broken_file, {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]}, [], "Step 1", "old1", False),
                ("llm_clear_quotes", "llm", clear_file, {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]}, [], "Step 1", "old1", True),
                ("step2_active", "quotes", clear_file, {"attribution_preset": "old2"}, [bad2], "Step 2", "old2", True),
                ("step3_active", "quotes", clear_file, {"pass3_preset": "old3", "pass3_prompt_presets": [bad3]}, [], "Step 3", "old3", True),
            ):
                with self.subTest(route="single", case=label):
                    err = run_single(seg, src, p_extra, p_presets, fail_before_admission=early)
                    self.assertIsInstance(err, AppError)
                    self.assertEqual(400, err.status_code)
                    self.assertEqual("error.prompts.saved_unescaped_braces", err.message_key)
                    self.assertEqual(step_name, err.message_values["step"])
                    self.assertEqual(preset_name, err.message_values["preset"])

            # Batch start route: get_prepared_batch_script_jobs
            def run_batch(seg, source_file, prompts_extra, prompt_presets=None, *, fail_before_jobs=False):
                cfg_path.write_text(json.dumps(_config_payload(
                    {"attribution_preset": "default", **prompts_extra},
                    prompt_presets=prompt_presets or [],
                    generation={"chunk_size": 3000, "max_tokens": 4096, "three_pass_segmentation": seg},
                )), encoding="utf-8")
                req = SimpleNamespace(tasks=[SimpleNamespace(filename=source_file.name)])
                fake_job = {"filename": source_file.name, "input_path": str(source_file),
                            "output_action": "write", "output_path": str(root / "out.json"),
                            "first_person_narrator": None}
                jobs_stub = (
                    (lambda r, c: (_ for _ in ()).throw(AssertionError("should refuse before job prep")))
                    if fail_before_jobs else (lambda r, c: [dict(fake_job)])
                )
                with patch.object(script_router, "DATA_DIR", str(root)), \
                     patch.object(script_router, "CONFIG_PATH", str(cfg_path)), \
                     patch.object(script_router, "get_batch_script_request_jobs", jobs_stub), \
                     patch.object(script_router, "get_three_pass_admission_context", lambda c, s: (32768, None)):
                    return script_router.get_prepared_batch_script_jobs(req)

            self.assertEqual(1, len(run_batch("auto", clear_file, {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]})))
            self.assertEqual(1, len(run_batch("quotes", clear_file, {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]})))
            for label, seg, src, p_extra, p_presets, step_name, early in (
                ("batch_auto_broken", "auto", broken_file, {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]}, [], "Step 1", False),
                ("batch_llm", "llm", clear_file, {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]}, [], "Step 1", True),
                ("batch_step3", "quotes", clear_file, {"pass3_preset": "old3", "pass3_prompt_presets": [bad3]}, [], "Step 3", True),
            ):
                with self.subTest(route="batch", case=label):
                    with self.assertRaises(AppError) as raised:
                        run_batch(seg, src, p_extra, p_presets, fail_before_jobs=early)
                    self.assertEqual(400, raised.exception.status_code)
                    self.assertEqual(step_name, raised.exception.message_values["step"])

    def test_canonical_step2_preset_with_json_braces_is_refused(self):
        problem = validate_preset_texts(
            "default", {"user": 'Return {"speaker": "Alice"}\n{roster}\n{batch}'}
        )
        self.assertIsNotNone(problem)
        self.assertIn("Step 2", problem)
        self.assertIn("curly braces", problem)
        self.assertIsNone(validate_preset_texts(
            "default", {"user": 'Return {{"speaker": "Alice"}}\n{roster}\n{batch}'}
        ))

    def test_already_saved_bad_prompt_still_loads_and_fails_clearly_at_generation_start(self):
        bad_pass1 = 'Return JSON like {"type": "SPOKEN"}\n{chunk}'
        self.path.write_text(json.dumps(_config_payload(
            {
                "pass1_preset": "legacy-bad",
                "pass1_prompt_presets": [{"name": "legacy-bad", "system_prompt": "S", "user_prompt": bad_pass1}],
            },
            generation={"chunk_size": 3000, "max_tokens": 4096, "three_pass_segmentation": "llm"},
        )), encoding="utf-8")
        # Existing saved config still loads so Setup can open and repair it.
        loaded = cs.load_app_config_result(str(self.path))
        self.assertEqual((), loaded.warnings)
        plain = cs.load_app_config(str(self.path))
        self.assertEqual(bad_pass1, plain["prompts"]["pass1_prompt_presets"][0]["user_prompt"])
        self.assertEqual(200, self.client.get("/api/config").status_code)

        # Active check refuses clearly with a localized key naming step and preset.
        with self.assertRaises(PromptTemplateBraceError):
            validate_active_saved_script_prompts(loaded.data)
        with self.assertRaises(AppError) as raised:
            script_router._validate_saved_script_prompts(plain)
        self.assertEqual(400, raised.exception.status_code)
        self.assertEqual("error.prompts.saved_unescaped_braces", raised.exception.message_key)
        self.assertEqual(
            {"step": "Step 1", "preset": "legacy-bad", "allowed": "{chunk}"},
            raised.exception.message_values,
        )

    def test_all_four_languages_define_both_prompt_brace_error_keys(self):
        for locale in ("en", "es-419", "ja", "zh-CN"):
            catalog = json.loads((I18N_DIR / f"ui.{locale}.json").read_text(encoding="utf-8"))
            for key in ("error.prompts.unescaped_braces", "error.prompts.saved_unescaped_braces"):
                with self.subTest(locale=locale, key=key):
                    self.assertIn(key, catalog)
                    for placeholder in ("{step}", "{preset}", "{allowed}", "{{", "}}"):
                        self.assertIn(placeholder, catalog[key])
            if locale == "ja":
                self.assertIn("対応しているプレースホルダー", catalog["error.prompts.unescaped_braces"])
                self.assertNotIn("対応していない", catalog["error.prompts.unescaped_braces"])
                self.assertIn("セットアップを開き", catalog["error.prompts.saved_unescaped_braces"])
            if locale == "es-419":
                self.assertIn("prompt", catalog["error.prompts.unescaped_braces"])
                self.assertNotIn("instrucción", catalog["error.prompts.unescaped_braces"])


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
    @example(text="Format {chunk!s} {chunk:s} {chunk[0]}", allowed=("chunk",))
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
