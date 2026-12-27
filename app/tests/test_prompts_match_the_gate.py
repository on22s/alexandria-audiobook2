"""Issues #609, #610, #616: the pass-1 prompt told the model to TTS-normalise
while pass-1's gate demands the source verbatim, and left unsaid that the
SPOKEN/NARRATOR split is checked mechanically against the quote marks; the
pass-2 michel2 prompt opened as a spoken-line task and models dropped the
narration entries. These pin the prompts to what the gates accept."""
import os
import unittest

from pass_quality import validate_segment_quality
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Pass1PromptMatchesItsGate(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(HERE, "default_prompts_segment.txt"), encoding="utf-8") as h:
            self.prompt = h.read()

    def test_the_prompt_no_longer_asks_for_a_rewrite_the_gate_rejects(self):
        for normalisation in ('"Chapter I" -> "Chapter One"', '"3rd" -> "third"', '"Dr." -> "Doctor"',
                              "TTS-normalize:"):
            self.assertNotIn(normalisation, self.prompt)
        self.assertIn("checked word for word against the source", self.prompt)

    def test_the_prompt_says_the_split_is_mechanical_and_names_both_traps(self):
        self.assertIn("quoted name, term or title", self.prompt)
        self.assertIn("printed without quotes is NARRATOR", self.prompt)

    def test_the_gate_rejects_the_normalised_reply_and_accepts_the_verbatim_one(self):
        # #610's shape: an ordinal expanded by the model.
        source = ('After each wagon, the clerk read the list. '
                  '"Second row, 3rd shelf. 1st, Crate C-. 2nd, Crate C+. 3rd, Crate C-." '
                  'Then the count went on. Haaaaaah! she screamed.')
        verbatim = [{"type": "NARRATOR", "text": "After each wagon, the clerk read the list."},
                    {"type": "SPOKEN", "text": "Second row, 3rd shelf. 1st, Crate C-. 2nd, Crate C+. 3rd, Crate C-."},
                    {"type": "NARRATOR", "text": "Then the count went on. Haaaaaah! she screamed."}]
        self.assertTrue(validate_segment_quality(source, verbatim)["passed"])
        # the unquoted scream tagged SPOKEN is exactly what the gate refuses
        split_scream = verbatim[:2] + [{"type": "NARRATOR", "text": "Then the count went on."},
                                       {"type": "SPOKEN", "text": "Haaaaaah!"},
                                       {"type": "NARRATOR", "text": "she screamed."}]
        report = validate_segment_quality(source, split_scream)
        self.assertFalse(report["passed"])
        self.assertTrue({"quote_region_misclassified", "crosses_quote_boundary"} & {f["code"] for f in report["findings"]},
                        report["findings"])

    def test_a_quoted_term_must_be_its_own_spoken_entry(self):
        # #609's shape: the gate splits on the marks, so a quoted term is SPOKEN.
        source = 'That wheel would leave something known as a "Copper Line". It was a mark.'
        as_spoken = [{"type": "NARRATOR", "text": "That wheel would leave something known as a"},
                     {"type": "SPOKEN", "text": "Copper Line"},
                     {"type": "NARRATOR", "text": ". It was a mark."}]
        self.assertTrue(validate_segment_quality(source, as_spoken)["passed"])
        merged = [{"type": "NARRATOR", "text": 'That wheel would leave something known as a "Copper Line". It was a mark.'}]
        report = validate_segment_quality(source, merged)
        self.assertFalse(report["passed"])
        self.assertIn("mixed_quote_region", {f["code"] for f in report["findings"]})

    def test_quoted_thought_and_mimicry_are_spoken_like_dialogue(self):
        # #3331: quoted thought and mimicry are the character's speech turn. The rule
        # names no tags and gives no example tags: a version that did made the model
        # drop the comma before the closing quote, which the gate rejects.
        rule = next((line for line in self.prompt.splitlines() if line.startswith("7. ")), None)
        self.assertIsNotNone(
            rule,
            "default_prompts_segment.txt is missing rule 7 ('7. ...') for quoted thought and mimicry",
        )
        self.assertIn("Thought and mimicry inside quote marks are speech", rule)
        self.assertIn("SPOKEN entry", rule)
        for unwanted in ('("', "NARRATOR", "title"):
            self.assertNotIn(unwanted, rule)
        source = 'She sat down. "I should leave now," Mara thought. "Leave now," Tom mimicked.'
        spoken = [{"type": "NARRATOR", "text": "She sat down."},
                  {"type": "SPOKEN", "text": "I should leave now,"},
                  {"type": "NARRATOR", "text": "Mara thought."},
                  {"type": "SPOKEN", "text": "Leave now,"},
                  {"type": "NARRATOR", "text": "Tom mimicked."}]
        self.assertTrue(validate_segment_quality(source, spoken)["passed"])
        narrated = [{"type": "NARRATOR", "text": "She sat down. I should leave now, Mara thought."}] + spoken[3:]
        report = validate_segment_quality(source, narrated)
        self.assertFalse(report["passed"])
        self.assertTrue({"quote_region_misclassified", "crosses_quote_boundary", "mixed_quote_region"}
                        & {f["code"] for f in report["findings"]}, report["findings"])

    def test_thought_and_mimicry_rule_reaches_step1_requests(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import three_pass_generate as tp
        from generate_script import LLMGenParams

        expected_rule = (
            "7. Thought and mimicry inside quote marks are speech: words a character thinks, "
            "or repeats in imitation of someone else, are that character's SPOKEN entry, "
            "exactly like quoted dialogue."
        )
        source = 'She sat down. "I should leave now," Mara thought. "Leave now," Tom mimicked.'
        reply = [
            {"type": "NARRATOR", "text": "She sat down."},
            {"type": "SPOKEN", "text": "I should leave now,"},
            {"type": "NARRATOR", "text": "Mara thought."},
            {"type": "SPOKEN", "text": "Leave now,"},
            {"type": "NARRATOR", "text": "Tom mimicked."},
        ]
        response = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(reply, ensure_ascii=False)),
                finish_reason="stop",
            )]
        )
        params = LLMGenParams(segmentation="llm")
        for label, call, extra_args in (
            ("segment_chunk", tp.segment_chunk, ()),
            ("segment_chunk_with_context", tp.segment_chunk_with_context, ("Earlier.", "Later.")),
        ):
            with self.subTest(call=label):
                client = MagicMock()
                client.chat.completions.create.return_value = response
                result = call(client, "test-model", source, *extra_args, params)
                self.assertEqual(reply, result)
                client.chat.completions.create.assert_called_once()
                messages = client.chat.completions.create.call_args.kwargs["messages"]
                self.assertEqual("system", messages[0]["role"])
                self.assertIn(expected_rule, messages[0]["content"])

    def test_line4_does_not_contradict_rule7_on_quoted_thought(self):
        # #4256: line 4 listed bare "thought" under NARRATOR, contradicting rule 7.
        type_line = next(
            (line for line in self.prompt.splitlines() if line.startswith('- "type":')),
            None,
        )
        self.assertIsNotNone(type_line)
        self.assertIn("(description, action, unquoted thought, scene-setting)", type_line)
        self.assertNotIn("(description, action, thought, scene-setting)", self.prompt)
        expected_rule = (
            "7. Thought and mimicry inside quote marks are speech: words a character thinks, "
            "or repeats in imitation of someone else, are that character's SPOKEN entry, "
            "exactly like quoted dialogue."
        )
        self.assertIn(expected_rule, self.prompt.splitlines())

    def test_auto_segment_prompt_keeps_quoted_thoughts_and_mimicry_spoken(self):
        # #4256: the Auto override must preserve quoted modifiers/labels/inscriptions
        # in NARRATOR while explicitly keeping quoted thoughts and mimicry SPOKEN.
        import three_pass_generate as tp
        from generate_script import LLMGenParams

        expected_rule = (
            "7. Thought and mimicry inside quote marks are speech: words a character thinks, "
            "or repeats in imitation of someone else, are that character's SPOKEN entry, "
            "exactly like quoted dialogue."
        )
        source = 'He took the "quiet" road. "Wait here," Mara thought. "Wait here," Tom mimicked.'
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True)
        auto_direct = tp.get_auto_segment_prompt(self.prompt)
        auto_req, _ = tp.get_segment_request_prompts(
            params, chunk=source, quote_analysis={"auto_quote_spans": [(12, 19)]}
        )
        for label, prompt in (("direct", auto_direct), ("request", auto_req)):
            with self.subTest(path=label):
                self.assertIn("(description, action, unquoted thought, scene-setting)", prompt)
                self.assertNotIn("(description, action, thought, scene-setting)", prompt)
                self.assertIn(expected_rule, prompt)
                self.assertIn("override the mechanical quote rule", prompt)
                self.assertIn(
                    "Keep quoted modifiers, names used as labels and inscriptions in NARRATOR.",
                    prompt,
                )
                self.assertIn(
                    "Spoken lines, quoted thoughts, and mimicked speech in either single or double quotes remain SPOKEN.",
                    prompt,
                )
                self.assertIn(
                    "Preserve every source word in order, including the reporting clause.",
                    prompt,
                )

    def test_default_prompts_sha256_changes_with_line4_fix(self):
        # #4256: fixing line 4 intentionally changes default_prompts_sha256 and
        # settings_sha256 so pre-fix checkpoints do not resume silently.
        import tempfile
        from unittest.mock import patch

        import default_prompts
        import three_pass_generate as tp
        from generate_script import LLMGenParams

        sys_prompt, usr_prompt = default_prompts.load_segment_prompts()
        old_sys_prompt = sys_prompt.replace(
            "(description, action, unquoted thought, scene-setting)",
            "(description, action, thought, scene-setting)",
            1,
        )
        self.assertNotEqual(sys_prompt, old_sys_prompt)

        source = 'She sat down. "I should leave now," Mara thought.'
        params = LLMGenParams(segmentation="llm")
        new_fp = tp.three_pass_fingerprint(source, "test-model", 1000, params)
        with patch_family(THREE_PASS_FAMILY, "load_segment_prompts", return_value=(old_sys_prompt, usr_prompt)):
            old_fp = tp.three_pass_fingerprint(source, "test-model", 1000, params)
        self.assertNotEqual(old_fp["settings_sha256"], new_fp["settings_sha256"])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "script.json")
            tp._save_three_pass_checkpoint(out_path, old_fp, "segment", [], 0, [], [])
            self.assertIsNotNone(tp._load_three_pass_checkpoint(out_path, old_fp, chunk_count=1))
            self.assertIsNone(tp._load_three_pass_checkpoint(out_path, new_fp, chunk_count=1))

    def test_pre_rule7_checkpoint_does_not_resume_silently_under_new_prompt(self):
        import contextlib
        import json
        import sys
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        import core
        import default_prompts
        import three_pass_generate as tp
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from generate_script import LLMGenParams
        from routers import script
        from utils import atomic_json_write

        sys_prompt, usr_prompt = default_prompts.load_segment_prompts()
        old_lines = [line for line in sys_prompt.splitlines() if not line.startswith("7. ")]
        old_sys_prompt = "\n".join(old_lines)
        self.assertNotEqual(sys_prompt, old_sys_prompt)

        source = 'She sat down. "I should leave now," Mara thought.'
        segments = [
            {"type": "NARRATOR", "text": "She sat down."},
            {"type": "SPOKEN", "text": "I should leave now,"},
            {"type": "NARRATOR", "text": "Mara thought."},
        ]
        params = LLMGenParams(segmentation="llm")
        new_fp = tp.three_pass_fingerprint(source, "test-model", 1000, params)
        with patch_family(THREE_PASS_FAMILY, "load_segment_prompts", return_value=(old_sys_prompt, usr_prompt)):
            old_fp = tp.three_pass_fingerprint(source, "test-model", 1000, params)

        self.assertEqual(old_fp["source_sha256"], new_fp["source_sha256"])
        self.assertNotEqual(old_fp["settings_sha256"], new_fp["settings_sha256"])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "script.json")
            saved_rows = [{"type": "NARRATOR", "text": "She sat down."}]
            tp._save_three_pass_checkpoint(out_path, old_fp, "segment", saved_rows, 1, [], [])
            self.assertIsNotNone(tp._load_three_pass_checkpoint(out_path, old_fp, chunk_count=1))
            self.assertIsNone(tp._load_three_pass_checkpoint(out_path, new_fp, chunk_count=1))
            self.assertTrue(os.path.exists(tp.three_pass_checkpoint_path(out_path)))

        class _StoppedInStep2(BaseException):
            pass

        def _stub_client():
            def create(**kwargs):
                if "speaker" in json.dumps(kwargs.get("messages", [])).lower():
                    raise _StoppedInStep2()
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(segments)),
                        finish_reason="stop",
                    )],
                    usage=None,
                )
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        claim_id = "b" * 32
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            (root / "uploads").mkdir()
            (root / "uploads" / "book.txt").write_text(source, encoding="utf-8")
            config_path = root / "config.json"
            atomic_json_write({
                "llm_mode": "local",
                "generation": {"three_pass_chunk_size": 50000, "three_pass_segmentation": "llm"},
                "llm": {
                    "model_name": "test-model",
                    "context_length": 262144,
                    "base_url": "http://localhost:1234/v1",
                    "retry_initial_delay_seconds": 0,
                },
            }, config_path)
            output_path = root / "annotated_script.json"
            states = {"script": {"running": False, "logs": [], "cancel": False}}
            scheduled = []

            def _reserve(_name, **_kwargs):
                core._task_claims["script"] = {"id": claim_id, "phase": "pending"}
                return claim_id

            for target, name, value in (
                (script, "DATA_DIR", str(root)),
                (core, "DATA_DIR", str(root)),
                (script, "SCRIPT_PATH", str(output_path)),
                (script, "CONFIG_PATH", str(config_path)),
                (script, "UPLOADS_DIR", str(root / "uploads")),
                (script, "SCRIPTS_DIR", str(root / "scripts")),
                (core, "API_LOG_DIR", str(root)),
                (core, "process_state", states),
                (script, "process_state", states),
                (core, "_task_claims", {}),
                (core, "_gpu_leases", {}),
            ):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, value) if target is script else patch.object(target, name, value))
            for target, name, options in (
                (script, "check_global_gpu_lock", {}),
                (script, "get_active_reasoning_effort", {"return_value": None}),
                (script, "reserve_background_task", {"side_effect": _reserve}),
                (script, "register_claimed_background_task",
                 {"side_effect": lambda *args, **kwargs: scheduled.append(args)}),
                (core, "acquire_gpu_lock", {"return_value": None}),
            ):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, **options) if target is script else patch.object(target, name, **options))
            stack.enter_context(patch_family(THREE_PASS_FAMILY, "get_runtime_data_dir", return_value=str(root)))
            stack.enter_context(patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}))
            app = FastAPI()
            app.add_exception_handler(core.AppError, core.handle_app_error)
            app.include_router(script.router)
            client = stack.enter_context(TestClient(app))
            stack.enter_context(contextlib.redirect_stdout(stack.enter_context(open(os.devnull, "w"))))

            selected = client.post("/api/uploads/select", json={"filename": "book.txt"})
            self.assertEqual(200, selected.status_code, selected.text)

            with (
                patch.object(default_prompts, "load_segment_prompts", return_value=(old_sys_prompt, usr_prompt)),
                patch_family(THREE_PASS_FAMILY, "load_segment_prompts", return_value=(old_sys_prompt, usr_prompt)),
                patch_family(SCRIPT_ROUTER_FAMILY, "load_segment_prompts", return_value=(old_sys_prompt, usr_prompt)),
            ):
                started = client.post("/api/generate_script", json={})
                self.assertEqual(200, started.status_code, started.text)
                command = scheduled.pop()[4]
                with patch.object(sys, "argv", [command[0]] + list(command[3:])):
                    try:
                        tp.main(client_factory=lambda *_args: _stub_client())
                    except (_StoppedInStep2, SystemExit):
                        pass
                core._task_claims.pop("script", None)
                states["script"]["running"] = True
                core._task_claims["script"] = {"id": claim_id, "phase": "started"}
                with patch_family(SCRIPT_ROUTER_FAMILY, "_cancel_task", return_value={"status": "cancelled"}):
                    cancelled = client.post("/api/generate_script/cancel", json={})
                self.assertEqual(200, cancelled.status_code, cancelled.text)
                states["script"]["running"] = False
                core._task_claims.pop("script", None)

            checkpoint_path = Path(tp.three_pass_checkpoint_path(str(output_path)))
            self.assertTrue(checkpoint_path.is_file(), "pre-rule-7 checkpoint must exist before retry")
            checkpoint_before = checkpoint_path.read_bytes()

            def _run_files():
                return {
                    path: path.read_bytes()
                    for path in root.rglob("*")
                    if path.is_file() and "logs" not in path.parts and path.suffix != ".log"
                }

            files_before = _run_files()
            self.assertEqual([], scheduled)

            retry = client.post("/api/generate_script/retry", json={})
            self.assertEqual(409, retry.status_code, retry.text)
            body = retry.json()
            self.assertEqual("safety.generation.recovery_identity_refusal", body.get("message_key"), body)
            detail = body.get("detail", "")
            self.assertIn("do not belong to the same saved run", detail, body)
            self.assertIn("checkpoint was preserved", detail, body)
            self.assertTrue(checkpoint_path.is_file(), "checkpoint file must remain on disk after 409")
            self.assertEqual(checkpoint_before, checkpoint_path.read_bytes())
            self.assertEqual(files_before, _run_files())
            self.assertEqual([], scheduled)

            diag_log = root / "logs" / "api" / "diagnostics-latest.log"
            self.assertTrue(diag_log.is_file(), "expected recovery_refused diagnostic log")
            refusals = [
                json.loads(line)["run"]
                for line in diag_log.read_text(encoding="utf-8").splitlines()
                if json.loads(line)["stage"] == "recovery_refused"
            ]
            self.assertEqual(
                [("identity", "receipt.fingerprint.settings_sha256")],
                [(record.get("refusal"), record.get("field")) for record in refusals],
                refusals,
            )
            self.assertNotEqual(refusals[0].get("expected"), refusals[0].get("found"), refusals)
            self.assertEqual({}, core._task_claims)


class Pass2PromptLabelsEveryEntry(unittest.TestCase):
    def test_michel2_opens_as_an_every_entry_task_and_names_narration_first(self):
        from attribution_prompt_variants import MICHEL2_SYSTEM
        opening = MICHEL2_SYSTEM.split("\n")[0]
        self.assertTrue(opening.startswith("You label EVERY marked entry"), opening)
        self.assertLess(opening.index("NARRATOR"), opening.index("roster name"),
                        "narration must be named before the spoken-line rule, not after it")
        self.assertIn("narration entries included", MICHEL2_SYSTEM)
        self.assertNotIn("assign speaker names to the spoken lines", MICHEL2_SYSTEM)


if __name__ == "__main__":
    unittest.main()
