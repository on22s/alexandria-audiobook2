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
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY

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
        config_ctx = patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats),
                                  "CONFIG_PATH", str(self.path))
        config_ctx.__enter__()
        self.addCleanup(config_ctx.__exit__, None, None, None)
        patcher = patch.object(system, "project_manager", SimpleNamespace(reset_engine=lambda: None, engine=None))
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
        stored = _config_payload({"pass1_prompt_presets": [dict(item) for item in broken]}, prompt_presets=list(mine))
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
        broken2 = {"name": "old 3", "variant": "aliases", "system_prompt": "S", "user_prompt": '{"a": 1}\n{roster}\n{batch}'}
        box2 = {"attribution_preset": "old 3", "user_prompt": broken2["user_prompt"]}
        cases |= {
            "old broken Step 2 preset is selected": (box2, [*mine, broken2], {"max_tokens": 5000}),
            "add a good Step 1 preset beside it": (
                {**box2, "pass1_prompt_presets": [*broken, {**repaired, "name": "new"}]}, [*mine, broken2], None),
            "passage text typed in the box, preset deleted": (
                {"attribution_preset": "michel2_full", "user_prompt": mine[1]["user_prompt"] + " Be brief."}, mine[:1], None),
        }
        stored["prompt_presets"].append(broken2)
        # config.json can hold CRLF; a browser text box always gives LF back.
        for preset in stored["prompts"]["pass1_prompt_presets"]:
            preset["user_prompt"] = preset["user_prompt"].replace("\n", "\r\n")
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
                with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                     patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(cfg_path)), \
                     patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(root / "script.json")), \
                     patch_family(SCRIPT_ROUTER_FAMILY, "get_three_pass_admission_context", admission_stub), \
                     patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"), \
                     patch_family(SCRIPT_ROUTER_FAMILY, "build_generate_script_command", side_effect=HTTPException(299, "reached")):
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
                with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                     patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(cfg_path)), \
                     patch_family(SCRIPT_ROUTER_FAMILY, "get_batch_script_request_jobs", jobs_stub), \
                     patch_family(SCRIPT_ROUTER_FAMILY, "get_three_pass_admission_context", lambda c, s: (32768, None)):
                    return script_router.get_prepared_batch_script_jobs(req)

            # An unrelated problem keeps its own message in both quotes and auto modes,
            # even when the unused Step 1 preset itself raises ValueError in str.format().
            bad1_fmt_val = {"name": "old1v", "system_prompt": "S", "user_prompt": "Give {chunk:d}"}
            with patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", side_effect=ValueError("no such narrator")):
                for preset in (bad1, bad1_fmt_val):
                    for seg_mode in ("quotes", "auto"):
                        for run in (run_single, run_batch):
                            with self.assertRaises(HTTPException) as raised:
                                result = run(seg_mode, clear_file, {"pass1_preset": preset["name"], "pass1_prompt_presets": [preset]})
                                raise result
                            self.assertEqual("no such narrator", raised.exception.detail)
            with patch_family(SCRIPT_ROUTER_FAMILY, "get_batch_script_source_identity", side_effect=ValueError("not a file")):
                for seg_mode in ("quotes", "auto"):
                    with self.assertRaises(HTTPException) as raised:
                        run_batch(seg_mode, clear_file, {"pass1_preset": "old1", "pass1_prompt_presets": [bad1]})
                    self.assertEqual("not a file", raised.exception.detail)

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

    def test_edited_step2_preset_checks_braces_even_without_prompts(self):
        preset = {"name": "mine", "variant": "default", "system_prompt": "S", "user_prompt": "{roster} {batch}"}
        initial = _config_payload({"attribution_preset": "mine"}, [preset])
        self.path.write_text(json.dumps(initial), encoding="utf-8")
        before = self.path.read_bytes()
        body = {key: value for key, value in initial.items() if key != "prompts"}
        bad = {**preset, "user_prompt": '{roster} {batch} Return {"n": 1}'}
        for extra in ({"prompts": {}}, {}, {"prompts": None}):
            with self.subTest(extra=extra):
                self.path.write_bytes(before)
                result = self.client.post("/api/config", json={**body, **extra, "prompt_presets": [bad]})
                self.assertEqual(422, result.status_code, result.text)
                self.assertEqual("error.prompts.unescaped_braces", result.json()["message_key"])
                self.assertEqual("mine", result.json()["message_values"]["preset"])
                self.assertEqual(before, self.path.read_bytes())

        self.path.write_bytes(before)
        good = {**preset, "user_prompt": '{roster} {batch} Return {{"n": 1}}'}
        result = self.client.post("/api/config", json={**body, "prompt_presets": [good]})
        self.assertEqual(200, result.status_code, result.text)
        saved = cs.load_app_config(str(self.path))
        self.assertEqual("mine", saved["prompts"]["attribution_preset"])
        self.assertEqual(good["user_prompt"], saved["prompt_presets"][0]["user_prompt"])
        validate_active_saved_script_prompts(saved)

    def test_invalid_preset_shape_without_prompts_still_returns_validation_error(self):
        body = _config_payload({}, [{"name": "mine", "variant": ["default"]}])
        del body["prompts"]
        before = self.path.read_bytes()
        result = self.client.post("/api/config", json=body)
        self.assertEqual(422, result.status_code, result.text)
        self.assertEqual(before, self.path.read_bytes())

    def test_preview_and_save_refuse_single_braces_in_a_parsed_custom_preset(self):
        preset = {"name": "private-fixture-name", "variant": "default", "system_prompt": "S",
                  "user_prompt": "{roster} {batch}"}
        initial = _config_payload({"attribution_preset": preset["name"]}, [preset])
        body = {key: value for key, value in initial.items() if key != "prompts"}
        for builtin in (False, "false", "off"):
            for extra in ({}, {"prompts": {}}, {"prompts": None}):
                with self.subTest(builtin=builtin, extra=extra):
                    self.path.write_text(json.dumps(initial), encoding="utf-8")
                    before = self.path.read_bytes()
                    bad = {**preset, "builtin": builtin, "user_prompt": '{roster} {batch} Return {"n": 1}'}
                    proposal = {**body, **extra, "prompt_presets": [bad]}
                    preview = self.client.post("/api/config/preview", json=proposal)
                    self.assertEqual(before, self.path.read_bytes())
                    result = self.client.post("/api/config", json=proposal)
                    self.assertEqual((400, 422), (preview.status_code, result.status_code))
                    self.assertNotIn(preset["name"], preview.text)
                    self.assertEqual("error.prompts.unescaped_braces", result.json()["message_key"])
                    self.assertEqual(preset["name"], result.json()["message_values"]["preset"])
                    self.assertEqual(before, self.path.read_bytes())

    def test_invalid_step2_index_uses_the_brace_error_on_both_routes(self):
        name = "private-index-fixture"
        preset = {"name": name, "variant": "default", "system_prompt": "S",
                  "user_prompt": "{roster} {batch}"}
        initial = _config_payload({"attribution_preset": name}, [preset])
        before = json.dumps(initial).encode("utf-8")
        self.path.write_bytes(before)
        body = {key: value for key, value in initial.items() if key != "prompts"}

        with TestClient(self.app, raise_server_exceptions=False) as client:
            for field in ("{roster[]}", "{roster[0]x}"):
                with self.subTest(field=field):
                    bad = {**preset, "builtin": "off", "user_prompt": f"{{roster}} {{batch}} First: {field}"}
                    proposal = {**body, "prompt_presets": [bad]}
                    preview = client.post("/api/config/preview", json=proposal)
                    self.assertEqual(before, self.path.read_bytes())
                    saved = client.post("/api/config", json=proposal)
                    self.assertEqual((400, 422), (preview.status_code, saved.status_code))
                    self.assertIn("Settings preview did not pass Save validation", preview.json()["detail"])
                    self.assertNotIn(name, preview.text)
                    self.assertEqual("error.prompts.unescaped_braces", saved.json()["message_key"])
                    self.assertEqual(name, saved.json()["message_values"]["preset"])
                    self.assertEqual(before, self.path.read_bytes())

            good = {**preset, "user_prompt": "{roster} {batch} First: {roster[0]}"}
            proposal = {**body, "prompt_presets": [good]}
            preview = client.post("/api/config/preview", json=proposal)
            self.assertEqual(200, preview.status_code, preview.text)
            self.assertEqual(before, self.path.read_bytes())
            saved = client.post("/api/config", json=proposal)
            self.assertEqual(200, saved.status_code, saved.text)
            snapshot = cs.load_app_config(str(self.path))
            self.assertEqual(good["user_prompt"], snapshot["prompt_presets"][0]["user_prompt"])
            script_router._validate_saved_script_prompts(snapshot)

    def test_preview_hides_prompt_errors_that_save_localizes(self):
        name = "private-persona-name"
        for prompts, status, key in (
            ({"persona_preset": name, "persona_user_prompt": "Describe {speaker} with {bad}."},
             422, "error.prompts.unescaped_braces"),
            ({"persona_prompt_presets": [{"name": name, "user_prompt": "Describe {speaker}."}]},
             400, "error.prompts.missing_evidence"),
        ):
            with self.subTest(key=key):
                before = self.path.read_bytes()
                body = _config_payload(prompts)
                preview = self.client.post("/api/config/preview", json=body)
                self.assertEqual(400, preview.status_code, preview.text)
                self.assertIn("Settings preview did not pass Save validation", preview.json()["detail"])
                self.assertNotIn(name, preview.text)
                self.assertNotIn("Describe", preview.text)
                self.assertEqual(before, self.path.read_bytes())
                result = self.client.post("/api/config", json=body)
                self.assertEqual(status, result.status_code, result.text)
                self.assertEqual(key, result.json()["message_key"])
                self.assertEqual(name, result.json()["message_values"]["preset"])
                self.assertEqual(before, self.path.read_bytes())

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

    def test_single_pass_edit_on_default_passage_and_step2_missing_placeholders_and_passage_to_template(self):
        # 1. Editing #user-prompt from default michel2_full into a broken single-pass template -> 422.
        broken_single = 'Give {"b": 2}\n{context}\n{chunk}'
        resp = self.client.post("/api/config", json=_config_payload(
            {"attribution_preset": "michel2_full (edited)", "user_prompt": broken_single},
            prompt_presets=[{
                "name": "michel2_full (edited)", "variant": "michel2_full",
                "system_prompt": "S", "user_prompt": broken_single,
            }],
        ))
        self.assertEqual(422, resp.status_code, resp.text)
        self.assertEqual("Single-pass", resp.json()["message_values"]["step"])

        # 2. Step 2 template missing {roster}/{batch} keeps main's 400 placeholder error, not 422 Single-pass.
        resp_missing = self.client.post("/api/config", json=_config_payload(
            {"attribution_preset": "default (edited)", "user_prompt": 'Return {"n": 1} with no placeholders.'},
            prompt_presets=[{
                "name": "default (edited)", "variant": "default",
                "system_prompt": "S", "user_prompt": 'Return {"n": 1} with no placeholders.',
            }],
        ))
        self.assertEqual(400, resp_missing.status_code, resp_missing.text)
        self.assertIn("{roster}", resp_missing.json()["detail"])

        # 3. Saved passage preset text copied into a new template-shaped Step 2 preset -> 422.
        tpl_bad = 'ROSTER {roster}\nLINES {batch}\nReturn {"n": 1}'
        self.path.write_text(json.dumps(_config_payload(
            {},
            prompt_presets=[{
                "name": "old_passage", "variant": "michel2_full",
                "system_prompt": "S", "user_prompt": tpl_bad,
            }],
        )), encoding="utf-8")
        resp_promoted = self.client.post("/api/config", json=_config_payload(
            {"attribution_preset": "promoted", "user_prompt": tpl_bad},
            prompt_presets=[{
                "name": "promoted", "variant": "default",
                "system_prompt": "S", "user_prompt": tpl_bad,
            }],
        ))
        self.assertEqual(422, resp_promoted.status_code, resp_promoted.text)
        self.assertEqual("Step 2", resp_promoted.json()["message_values"]["step"])

    def test_all_four_languages_define_both_prompt_brace_error_keys(self):
        import subprocess
        for locale in ("en", "es-419", "ja", "zh-CN"):
            catalog = json.loads((I18N_DIR / f"ui.{locale}.json").read_text(encoding="utf-8"))
            for key in ("error.prompts.unescaped_braces", "error.prompts.saved_unescaped_braces"):
                with self.subTest(locale=locale, key=key):
                    self.assertIn(key, catalog)
                    for placeholder in ("{step}", "{preset}", "{allowed}", "{{", "}}"):
                        self.assertIn(placeholder, catalog[key])
            for step_key in ("step1", "step2", "step3", "single_pass"):
                self.assertIn(f"error.prompts.step.{step_key}", catalog)
            if locale == "ja":
                self.assertIn("対応しているプレースホルダー", catalog["error.prompts.unescaped_braces"])
                self.assertNotIn("対応していない", catalog["error.prompts.unescaped_braces"])
                self.assertIn("セットアップを開き", catalog["error.prompts.saved_unescaped_braces"])
                self.assertIn("プロンプトプリセット", catalog["error.prompts.unescaped_braces"])
                self.assertIn("プロンプトプリセット", catalog["error.prompts.saved_unescaped_braces"])
                self.assertNotIn("カスタムプロンプト", catalog["error.prompts.unescaped_braces"])
                self.assertNotIn("カスタムプロンプト", catalog["error.prompts.saved_unescaped_braces"])
            if locale == "es-419":
                self.assertIn("prompt", catalog["error.prompts.unescaped_braces"])
                self.assertNotIn("instrucción", catalog["error.prompts.unescaped_braces"])

        # Verify describeApiError localizes {step} into the page's own words in all four locales.
        js_root = I18N_DIR.parent / "js"
        script = r"""
const fs = require('fs'), vm = require('vm'), path = require('path');
const [jsRoot, i18nDir] = process.argv.slice(1);
const ctx = {console, document: {documentElement: {setAttribute(){}}, getElementById(){return null;}, querySelectorAll(){return [];}}, window: {}};
vm.createContext(ctx);
const run = c => vm.runInContext(c, ctx);
run(fs.readFileSync(path.join(jsRoot, 'app-i18n.js'), 'utf8'));
const core = require(path.join(jsRoot, '../../tests/frontend_source.cjs')).readCoreSource(path.join(jsRoot, '..'));
run(core.slice(core.indexOf('function formatServerValues('), core.indexOf('function setFieldFeedback(')));
for (const loc of ['es-419', 'ja', 'zh-CN']) {
  const raw = JSON.parse(fs.readFileSync(path.join(i18nDir, `ui.${loc}.json`), 'utf8'));
  const messages = {};
  for (const [k, v] of Object.entries(raw)) if (k !== '_meta') messages[k] = v;
  ctx._loc = loc; ctx._cat = {meta: raw._meta, messages};
  run('uiCatalogs.set(_loc, _cat);');
}
const out = {};
for (const loc of ['en', 'es-419', 'ja', 'zh-CN']) {
  run(`uiLocale = ${JSON.stringify(loc)};`);
  out[loc] = {};
  for (const [step, allowed] of [['Step 1', '{chunk}'], ['Step 2', '{roster}, {batch}'], ['Step 3', '{batch}'], ['Single-pass', '{context}, {chunk}']]) {
    out[loc][step] = ctx.describeApiError({
      message: `${step} prompt preset "old" has single curly braces ({ and }) that are not a supported placeholder (${allowed}).`,
      messageKey: 'error.prompts.unescaped_braces',
      messageValues: {step, preset: 'old', allowed},
    });
  }
}
process.stdout.write(JSON.stringify(out));
"""
        proc = subprocess.run(["node", "-e", script, str(js_root), str(I18N_DIR)],
                              capture_output=True, text=True, timeout=15)
        self.assertEqual(0, proc.returncode, proc.stderr)
        rendered = json.loads(proc.stdout)
        self.assertIn("paso 1", rendered["es-419"]["Step 1"])
        self.assertIn("una sola pasada", rendered["es-419"]["Single-pass"])
        self.assertNotIn("Step 1", rendered["es-419"]["Step 1"])
        self.assertIn("ステップ 1", rendered["ja"]["Step 1"])
        self.assertIn("プロンプトプリセット", rendered["ja"]["Step 1"])
        self.assertIn("シングルパス", rendered["ja"]["Single-pass"])
        self.assertNotIn("Step 1", rendered["ja"]["Step 1"])
        self.assertIn("步骤 1", rendered["zh-CN"]["Step 1"])
        self.assertIn("单遍", rendered["zh-CN"]["Single-pass"])
        self.assertNotIn("Step 1", rendered["zh-CN"]["Step 1"])

    def test_batch_preflight_refuses_single_brace_presets_as_localized_400(self):
        """#3957: POST /api/generate_script/batch/preflight returns localized 400, not 500."""
        clear_quotes = "Chapter 1\n\n" + "\n\n".join(
            f'Anna closed the door. “I will wait here, number {i},” said Anna. The rain fell.' for i in range(12)
        )
        broken_quotes = clear_quotes.replace("“", '"', 3).replace("”", "")
        bad1_key = {"name": "bad1-key", "system_prompt": "S", "user_prompt": 'Give {"type": "SPOKEN"}\n{chunk}'}
        bad1_idx = {"name": "bad1-idx", "system_prompt": "S", "user_prompt": "Head {0}\n{chunk}"}
        bad1_oob = {"name": "bad1-oob", "system_prompt": "S", "user_prompt": "Head {chunk[99999]}\n{chunk}"}
        bad1_val = {"name": "bad1-val", "system_prompt": "S", "user_prompt": "Broken { brace\n{chunk}"}
        bad1_attr = {"name": "bad1-attr", "system_prompt": "S", "user_prompt": "Attr {chunk.missing}\n{chunk}"}
        bad1_type = {"name": "bad1-type", "system_prompt": "S", "user_prompt": "Index {chunk[abc]}\n{chunk}"}
        bad1_width = {"name": "bad1-width", "system_prompt": "S", "user_prompt": "Pad {chunk:999999999999}\n{chunk}"}
        bad1_width_1001 = {"name": "bad1-1001", "system_prompt": "S", "user_prompt": "Pad {chunk:>1001}\n{chunk}"}
        good1_width_1000 = {"name": "good1-1000", "system_prompt": "S", "user_prompt": "Pad {chunk:>1000}\n{chunk}"}
        bad1_width_unclosed = {"name": "bad1-wu", "system_prompt": "S",
                               "user_prompt": "Pad {chunk:999999999999} {\n{chunk}"}
        bad1_width_stray_close = {"name": "bad1-wc", "system_prompt": "S",
                                  "user_prompt": "Pad {chunk:999999999999} }\n{chunk}"}
        bad1_nested_chunk = {"name": "bad1-nested", "system_prompt": "S",
                             "user_prompt": "Pad {chunk:{chunk}}\n{chunk}"}
        bad1_nested_gt = {"name": "bad1-nested-gt", "system_prompt": "S",
                          "user_prompt": "Pad {chunk:>{chunk}}\n{chunk}"}
        bad1_nested_unclosed = {"name": "bad1-nested-u", "system_prompt": "S",
                                "user_prompt": "Pad {chunk:{chunk}} {\n{chunk}"}
        huge_digits = "9" * 4500
        zero_padded_4500 = "0" * 4500 + "10"
        idx20 = "9" * 20
        good1_zpad_1000 = {"name": "good1-zpad-1000", "system_prompt": "S",
                           "user_prompt": "Pad {chunk:00001000}\n{chunk}"}
        bad1_huge_width = {"name": "bad1-huge", "system_prompt": "S",
                           "user_prompt": f"Pad {{chunk:{huge_digits}}}\n{{chunk}}"}
        bad1_zpad_width = {"name": "bad1-zpad", "system_prompt": "S",
                           "user_prompt": f"Pad {{chunk:{zero_padded_4500}}}\n{{chunk}}"}
        bad1_idx20 = {"name": "bad1-idx20", "system_prompt": "S",
                      "user_prompt": f"Head {{chunk[{idx20}]}}\n{{chunk}}"}
        bad2 = {"name": "bad2", "variant": "default", "system_prompt": "S",
                "user_prompt": 'Give {"speaker": "A"}\n{roster}\n{batch}'}
        bad2_huge_width = {"name": "bad2-huge", "variant": "default", "system_prompt": "S",
                           "user_prompt": f"Pad {{roster:{huge_digits}}}\n{{batch}}"}
        bad2_zpad_width = {"name": "bad2-zpad", "variant": "default", "system_prompt": "S",
                           "user_prompt": f"Pad {{roster:{zero_padded_4500}}}\n{{batch}}"}
        bad2_idx20 = {"name": "bad2-idx20", "variant": "default", "system_prompt": "S",
                      "user_prompt": f"Head {{roster[{idx20}]}}\n{{batch}}"}
        bad3 = {"name": "bad3", "system_prompt": "S", "user_prompt": 'Give {"n": 1}\n{batch}'}
        bad3_huge_width = {"name": "bad3-huge", "system_prompt": "S",
                           "user_prompt": f"Pad {{batch:{huge_digits}}}\n{{batch}}"}
        bad3_zpad_width = {"name": "bad3-zpad", "system_prompt": "S",
                           "user_prompt": f"Pad {{batch:{zero_padded_4500}}}\n{{batch}}"}
        bad3_idx20 = {"name": "bad3-idx20", "system_prompt": "S",
                      "user_prompt": f"Head {{batch[{idx20}]}}\n{{batch}}"}
        good3 = {"name": "good3", "system_prompt": "S", "user_prompt": 'Give {{"n": 1}}\n{batch}'}

        app = FastAPI()
        app.add_exception_handler(AppError, handle_app_error)
        app.include_router(script_router.router)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.json"
            clear_file = root / "clear.txt"
            broken_file = root / "broken.txt"
            digits_file = root / "digits.txt"
            clear_file.write_text(clear_quotes, encoding="utf-8")
            broken_file.write_text(broken_quotes, encoding="utf-8")
            digits_file.write_text("999999999999", encoding="utf-8")

            def post_preflight(seg, source_file, prompts_extra, prompt_presets=None, *,
                               output_action="write", preflight_side_effect=None, gen_extra=None):
                gen_cfg = {"chunk_size": 3000, "max_tokens": 4096}
                if seg is not None:
                    gen_cfg["three_pass_segmentation"] = seg
                if gen_extra:
                    gen_cfg.update(gen_extra)
                cfg_path.write_text(json.dumps(_config_payload(
                    {"attribution_preset": "default", **prompts_extra},
                    prompt_presets=prompt_presets or [],
                    generation=gen_cfg,
                )), encoding="utf-8")
                fake_job = {
                    "filename": source_file.name,
                    "input_path": str(source_file),
                    "output_action": output_action,
                    "output_path": str(root / "out.json"),
                    "first_person_narrator": None,
                }
                patchers = [
                    patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)),
                    patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(cfg_path)),
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_batch_script_request_jobs", lambda r, c: [dict(fake_job)]),
                    patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context",
                                 lambda c: {"parallel": 1, "context": 32768, "known": True}),
                ]
                if preflight_side_effect is not None:
                    patchers.append(patch_family(SCRIPT_ROUTER_FAMILY, "build_batch_script_preflight",
                                                 side_effect=preflight_side_effect))
                with TestClient(app, raise_server_exceptions=False) as client:
                    for p in patchers:
                        p.__enter__()
                    try:
                        return client.post(
                            "/api/generate_script/batch/preflight",
                            json={"tasks": [{"filename": source_file.name}]},
                        )
                    finally:
                        for p in reversed(patchers):
                            p.__exit__(None, None, None)

            refusal_cases = (
                ("step3_json_key_error", "quotes", clear_file,
                 {"pass3_preset": "bad3", "pass3_prompt_presets": [bad3]}, [], "Step 3", "bad3", "{batch}"),
                ("step2_json_key_error", "quotes", clear_file,
                 {"attribution_preset": "bad2"}, [bad2], "Step 2", "bad2", "{roster}, {batch}"),
                ("step1_llm_mode", "llm", clear_file,
                 {"pass1_preset": "bad1-key", "pass1_prompt_presets": [bad1_key]}, [], "Step 1", "bad1-key", "{chunk}"),
                ("step1_auto_broken_key_error", "auto", broken_file,
                 {"pass1_preset": "bad1-key", "pass1_prompt_presets": [bad1_key]}, [], "Step 1", "bad1-key", "{chunk}"),
                ("step1_auto_broken_index_error", "auto", broken_file,
                 {"pass1_preset": "bad1-idx", "pass1_prompt_presets": [bad1_idx]}, [], "Step 1", "bad1-idx", "{chunk}"),
                ("step1_auto_broken_oob_index_error", "auto", broken_file,
                 {"pass1_preset": "bad1-oob", "pass1_prompt_presets": [bad1_oob]}, [], "Step 1", "bad1-oob", "{chunk}"),
                ("step1_auto_broken_value_error", "auto", broken_file,
                 {"pass1_preset": "bad1-val", "pass1_prompt_presets": [bad1_val]}, [], "Step 1", "bad1-val", "{chunk}"),
                ("step1_auto_broken_attr_error", "auto", broken_file,
                 {"pass1_preset": "bad1-attr", "pass1_prompt_presets": [bad1_attr]}, [], "Step 1", "bad1-attr", "{chunk}"),
                ("step1_auto_broken_type_error", "auto", broken_file,
                 {"pass1_preset": "bad1-type", "pass1_prompt_presets": [bad1_type]}, [], "Step 1", "bad1-type", "{chunk}"),
                ("step1_auto_broken_width_guard", "auto", broken_file,
                 {"pass1_preset": "bad1-width", "pass1_prompt_presets": [bad1_width]}, [], "Step 1", "bad1-width", "{chunk}"),
                ("step1_auto_broken_width_1001", "auto", broken_file,
                 {"pass1_preset": "bad1-1001", "pass1_prompt_presets": [bad1_width_1001]}, [], "Step 1", "bad1-1001", "{chunk}"),
                ("step1_auto_broken_width_plus_unclosed", "auto", broken_file,
                 {"pass1_preset": "bad1-wu", "pass1_prompt_presets": [bad1_width_unclosed]}, [], "Step 1", "bad1-wu", "{chunk}"),
                ("step1_auto_broken_width_plus_stray_close", "auto", broken_file,
                 {"pass1_preset": "bad1-wc", "pass1_prompt_presets": [bad1_width_stray_close]}, [], "Step 1", "bad1-wc", "{chunk}"),
                ("step1_default_seg_width_guard", None, broken_file,
                 {"pass1_preset": "bad1-width", "pass1_prompt_presets": [bad1_width]}, [], "Step 1", "bad1-width", "{chunk}"),
                ("step1_auto_4500_digit_width_guard", "auto", broken_file,
                 {"pass1_preset": "bad1-huge", "pass1_prompt_presets": [bad1_huge_width]}, [], "Step 1", "bad1-huge", "{chunk}"),
                ("step1_llm_4500_digit_width_guard", "llm", clear_file,
                 {"pass1_preset": "bad1-huge", "pass1_prompt_presets": [bad1_huge_width]}, [], "Step 1", "bad1-huge", "{chunk}"),
                ("step2_quotes_4500_digit_width_guard", "quotes", clear_file,
                 {"attribution_preset": "bad2-huge"}, [bad2_huge_width], "Step 2", "bad2-huge", "{roster}, {batch}"),
                ("step3_quotes_4500_digit_width_guard", "quotes", clear_file,
                 {"pass3_preset": "bad3-huge", "pass3_prompt_presets": [bad3_huge_width]}, [], "Step 3", "bad3-huge", "{batch}"),
                ("step1_auto_digits_nested_width", "auto", digits_file,
                 {"pass1_preset": "bad1-nested", "pass1_prompt_presets": [bad1_nested_chunk]}, [], "Step 1", "bad1-nested", "{chunk}"),
                ("step1_auto_digits_nested_width_unclosed", "auto", digits_file,
                 {"pass1_preset": "bad1-nested-u", "pass1_prompt_presets": [bad1_nested_unclosed]}, [], "Step 1", "bad1-nested-u", "{chunk}"),
                ("step1_auto_broken_nested_gt_chunk", "auto", broken_file,
                 {"pass1_preset": "bad1-nested-gt", "pass1_prompt_presets": [bad1_nested_gt]}, [], "Step 1", "bad1-nested-gt", "{chunk}"),
                ("step1_llm_4500_leading_zero_width", "llm", clear_file,
                 {"pass1_preset": "bad1-zpad", "pass1_prompt_presets": [bad1_zpad_width]}, [], "Step 1", "bad1-zpad", "{chunk}"),
                ("step2_quotes_4500_leading_zero_width", "quotes", clear_file,
                 {"attribution_preset": "bad2-zpad"}, [bad2_zpad_width], "Step 2", "bad2-zpad", "{roster}, {batch}"),
                ("step3_quotes_4500_leading_zero_width", "quotes", clear_file,
                 {"pass3_preset": "bad3-zpad", "pass3_prompt_presets": [bad3_zpad_width]}, [], "Step 3", "bad3-zpad", "{batch}"),
                ("step1_llm_20_digit_index", "llm", clear_file,
                 {"pass1_preset": "bad1-idx20", "pass1_prompt_presets": [bad1_idx20]}, [], "Step 1", "bad1-idx20", "{chunk}"),
                ("step2_quotes_20_digit_index", "quotes", clear_file,
                 {"attribution_preset": "bad2-idx20"}, [bad2_idx20], "Step 2", "bad2-idx20", "{roster}, {batch}"),
                ("step3_quotes_20_digit_index", "quotes", clear_file,
                 {"pass3_preset": "bad3-idx20", "pass3_prompt_presets": [bad3_idx20]}, [], "Step 3", "bad3-idx20", "{batch}"),
                ("step1_auto_broken_20_digit_index", "auto", broken_file,
                 {"pass1_preset": "bad1-idx20", "pass1_prompt_presets": [bad1_idx20]}, [], "Step 1", "bad1-idx20", "{chunk}"),
            )
            for label, seg, src, p_extra, p_presets, step_name, preset_name, allowed in refusal_cases:
                with self.subTest(case=label):
                    resp = post_preflight(seg, src, p_extra, p_presets)
                    self.assertEqual(400, resp.status_code, resp.text)
                    body = resp.json()
                    self.assertEqual("error.prompts.saved_unescaped_braces", body.get("message_key"))
                    self.assertEqual(
                        {"step": step_name, "preset": preset_name, "allowed": allowed},
                        body.get("message_values"),
                    )
                    self.assertIn("{{", body["detail"])
                    self.assertIn("}}", body["detail"])
                    self.assertNotIn("Chapter 1", body["detail"])

            compact_resp = post_preflight(
                "llm", clear_file, {"pass1_preset": "bad1-width", "pass1_prompt_presets": [bad1_width]},
                gen_extra={"three_pass_pass1_format": "compact"},
            )
            self.assertEqual(400, compact_resp.status_code, compact_resp.text)
            self.assertEqual("error.prompts.saved_unescaped_braces", compact_resp.json().get("message_key"))

            for label, seg, src, p_extra, action in (
                ("escaped_step3", "quotes", clear_file, {"pass3_preset": "good3", "pass3_prompt_presets": [good3]}, "write"),
                ("auto_clear_unused_step1", "auto", clear_file, {"pass1_preset": "bad1-key", "pass1_prompt_presets": [bad1_key]}, "write"),
                ("auto_clear_unused_width_step1", "auto", clear_file, {"pass1_preset": "bad1-width", "pass1_prompt_presets": [bad1_width]}, "write"),
                ("auto_clear_unused_width_1001_step1", "auto", clear_file, {"pass1_preset": "bad1-1001", "pass1_prompt_presets": [bad1_width_1001]}, "write"),
                ("auto_clear_unused_4500_width_step1", "auto", clear_file, {"pass1_preset": "bad1-huge", "pass1_prompt_presets": [bad1_huge_width]}, "write"),
                ("auto_clear_unused_nested_step1", "auto", clear_file, {"pass1_preset": "bad1-nested", "pass1_prompt_presets": [bad1_nested_chunk]}, "write"),
                ("auto_clear_unused_4500_zero_padded_step1", "auto", clear_file, {"pass1_preset": "bad1-zpad", "pass1_prompt_presets": [bad1_zpad_width]}, "write"),
                ("auto_clear_unused_20_digit_index_step1", "auto", clear_file, {"pass1_preset": "bad1-idx20", "pass1_prompt_presets": [bad1_idx20]}, "write"),
                ("auto_broken_width_1000", "auto", broken_file, {"pass1_preset": "good1-1000", "pass1_prompt_presets": [good1_width_1000]}, "write"),
                ("auto_broken_zero_padded_width_1000", "auto", broken_file, {"pass1_preset": "good1-zpad-1000", "pass1_prompt_presets": [good1_zpad_1000]}, "write"),
                ("quotes_unused_width_step1", "quotes", clear_file, {"pass1_preset": "bad1-width", "pass1_prompt_presets": [bad1_width]}, "write"),
                ("all_skipped_with_broken_step3", "quotes", clear_file, {"pass3_preset": "bad3", "pass3_prompt_presets": [bad3]}, "skip"),
            ):
                with self.subTest(case=label):
                    resp = post_preflight(seg, src, p_extra, output_action=action)
                    self.assertEqual(200, resp.status_code, resp.text)

            # Unrelated internal KeyError / IndexError must NOT be masked even when a broken Step 1 preset is active,
            # and unused Step 1 presets in quotes mode must never rewrite matching internal KeyErrors or ValueErrors.
            for label, seg, p_extra, err in (
                ("unrelated_key_with_valid_preset", "auto",
                 {"pass3_preset": "good3", "pass3_prompt_presets": [good3]},
                 KeyError("internal_bug_key")),
                ("unrelated_key_with_broken_step1_preset", "auto",
                 {"pass1_preset": "bad1-key", "pass1_prompt_presets": [bad1_key]},
                 KeyError("internal_bug_key")),
                ("unrelated_index_with_broken_step1_preset", "auto",
                 {"pass1_preset": "bad1-idx", "pass1_prompt_presets": [bad1_idx]},
                 IndexError("internal_list_index")),
                ("quotes_mode_does_not_mask_matching_unused_step1_key", "quotes",
                 {"pass1_preset": "bad1-key", "pass1_prompt_presets": [bad1_key]},
                 KeyError('"type"')),
            ):
                with self.subTest(case=label):
                    resp = post_preflight(seg, clear_file, p_extra, preflight_side_effect=err)
                    self.assertEqual(500, resp.status_code, resp.text)
            for label, seg, p_extra, msg in (
                ("auto_unrelated_value_with_bad1_val", "auto",
                 {"pass1_preset": "bad1-val", "pass1_prompt_presets": [bad1_val]},
                 "unrelated preflight problem"),
                ("quotes_unrelated_value_with_unused_step1_4500_width", "quotes",
                 {"pass1_preset": "bad1-huge", "pass1_prompt_presets": [bad1_huge_width]},
                 "Source file is empty"),
                ("auto_unrelated_value_with_unused_step1_4500_width", "auto",
                 {"pass1_preset": "bad1-huge", "pass1_prompt_presets": [bad1_huge_width]},
                 "Source file is empty"),
            ):
                with self.subTest(case=label):
                    unrelated_val = post_preflight(
                        seg, clear_file, p_extra, preflight_side_effect=ValueError(msg),
                    )
                    self.assertEqual(400, unrelated_val.status_code, unrelated_val.text)
                    self.assertEqual(msg, unrelated_val.json().get("detail"))


if __name__ == "__main__":
    unittest.main()
