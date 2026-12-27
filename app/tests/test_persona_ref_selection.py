"""Known-answer controls for indexed persona reference selection."""

import functools
import json
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from hypothesis import example, given
from hypothesis import strategies as st

import generate_personas as personas
import persona_validation as validation
from audio_validation import _count_speech_units
from tests import hypothesis_profile  # noqa: F401 - activates the bounded profile
from tests.test_voice_design_text_range import FakeEngine, run_main


class PersonaRefChoiceValidationTests(unittest.TestCase):
    def test_ref_choice_copies_exact_candidate_and_overrides_drifted_text(self):
        candidates = ["The lantern burns quietly.", "Keep the gate shut until I return."]
        for choice in (2, "2"):
            with self.subTest(choice=choice):
                result = validation.validate_persona_payload(
                    {"description": "Calm voice.", "ref_choice": choice,
                     "ref_text": "Keep a gate closed."}, ref_candidates=candidates)
                self.assertEqual({"description": "Calm voice.", "ref_text": candidates[1]}, result)

    def test_invalid_or_missing_candidate_choice_is_refused(self):
        for bad in (0, 3, -1, "0", "3", "two", True, False, 1.0, 1.5, "\u00b2", "\u0662", "  ",
                    "1.", [], [1], {}, "9" * 5000):
            with self.subTest(choice=bad), self.assertRaisesRegex(ValueError, "ref_choice"):
                validation.validate_persona_payload(
                    {"description": "Calm voice.", "ref_choice": bad},
                    ref_candidates=["First candidate.", "Second candidate."])
        with self.assertRaisesRegex(ValueError, "requires supplied reference candidates"):
            validation.validate_persona_payload({"description": "Calm voice.", "ref_choice": 1})
        with self.assertRaisesRegex(ValueError, "requires supplied reference candidates"):
            validation.validate_persona_payload(
                {"description": "Calm voice.", "ref_choice": "9" * 5000})

    def test_ref_choice_accepts_generator_candidates_once(self):
        candidates = (text for text in ("First candidate.", "Second candidate."))
        result = validation.validate_persona_payload(
            {"description": "Calm voice.", "ref_choice": 2}, ref_candidates=candidates)
        self.assertEqual("Second candidate.", result["ref_text"])
        compiled_candidates = (text for text in ("First candidate.", "Second candidate."))
        compiled = validation.validate_compiled_persona_payload(
            {"description": "Calm voice.", "ref_choice": 1},
            samples=["Other sample."], ref_candidates=compiled_candidates)
        self.assertEqual("First candidate.", compiled["ref_text"])

    def test_manual_recovery_route_accepts_ref_choice_with_ref_text_and_refuses_choice_alone(self):
        from fastapi import HTTPException
        from routers import voices

        desc, ref_text = voices._validate_persona_recovery(json.dumps(
            {"description": "Warm voice.", "ref_choice": 1, "ref_text": "Keep the gate shut."}))
        self.assertEqual(("Warm voice.", "Keep the gate shut."), (desc, ref_text))
        with self.assertRaises(HTTPException) as caught:
            voices._validate_persona_recovery(json.dumps(
                {"description": "Warm voice.", "ref_choice": 1}))
        self.assertEqual(422, caught.exception.status_code)
        self.assertIn("ref_choice", caught.exception.detail)

    def test_ref_text_backward_compatibility_and_exact_compiled_copy(self):
        candidates = ["The lantern burns quietly.", "Keep the gate shut until I return."]
        payload = {"description": "Calm voice.", "ref_text": "Keep the gate shut until I return."}
        self.assertEqual(payload, validation.validate_persona_payload(payload))
        self.assertEqual(payload, validation.validate_persona_payload(payload, ref_candidates=candidates))
        compiled = validation.validate_compiled_persona_payload(
            payload, [candidates[1]], ref_candidates=candidates)
        self.assertEqual(payload, compiled)
        chosen = validation.validate_compiled_persona_payload(
            {"description": "Calm voice.", "ref_choice": 1}, [candidates[1]], ref_candidates=candidates)
        self.assertEqual(candidates[0], chosen["ref_text"])
        for fabricated in ("Keep the gate closed.", " ".join(candidates)):
            with self.subTest(fabricated=fabricated), self.assertRaisesRegex(ValueError, "exactly copy"):
                validation.validate_compiled_persona_payload(
                    {"description": "Calm voice.", "ref_text": fabricated}, [candidates[1]])

    def assert_preview(self, script, expected, reply, *, speaker="ALICE", advanced=False, config=None):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import voices

        app = FastAPI()
        app.include_router(voices.router)
        with tempfile.TemporaryDirectory() as tmp, TestClient(app) as client:
            book, saved = Path(tmp, "annotated_script.json"), Path(tmp, "voice_config.json")
            book.write_text(json.dumps(script))
            saved.write_text("{}")
            engine = FakeEngine(tmp)
            request = Mock(return_value={"description": "Bright voice.", **reply})

            def schedule(tasks, task, runner, command, job):
                self.assertEqual(advanced, "--advanced" in command)
                tasks.add_task(run_main, tmp, command[3:], engine=engine, reply=request, config=config)

            with patch.multiple(voices, SCRIPT_PATH=str(book), VOICE_CONFIG_PATH=str(saved),
                                schedule_claimed_background_task=schedule, check_global_gpu_lock=Mock(),
                                process_state={"persona": {}}, project_manager=Mock(engine=None)), \
                 patch.object(personas, "_discover_batch_characters", return_value=[]):
                response = client.post("/api/generate_personas", json={"speaker": speaker, "advanced": advanced})
            self.assertEqual(200, response.status_code, response.text)
            voice = json.loads(saved.read_text())[speaker]
            self.assertEqual(([expected], expected), (engine.texts, voice["ref_text"]))
            preview = Path(tmp, voice["ref_audio"])
            self.assertEqual(b"RIFF", preview.read_bytes())
            self.assertEqual(expected, json.loads(preview.with_name("meta.json").read_text())["ref_text"])
            build_prompt, evidence = request.call_args.args[3:5]
            return build_prompt(evidence)

    def test_basic_generation_uses_numbered_ref_choice_without_copying_text(self):
        first, second = "Bring the second lantern before the wind rises.", "Keep the gate shut until I return."
        script = [{"speaker": "NARRATOR", "text": "The quiet hall waited for the morning."},
                  {"speaker": "ALICE", "text": first}, {"speaker": "ALICE", "text": second}]
        for reply in ({"ref_choice": 2}, {"ref_choice": "2", "ref_text": "Drifted words."}):
            prompt = self.assert_preview(script, second, reply)
            self.assertIn("1. " + first, prompt)
            self.assertIn("2. " + second, prompt)

    def test_second_passage_cut_between_spaces_survives_preview_and_save(self):
        selected = "Bring the  other lantern"
        lines = ["Keep the gate shut.", selected + "  afterwards"]
        config = {"tts": {"design_text_max_chars": len(selected) + 2}}
        script = [{"speaker": "ALICE", "text": line} for line in lines]
        for advanced in (False, True):
            for reply in ({"ref_choice": 2}, {"ref_text": selected}):
                with self.subTest(advanced=advanced, reply=reply):
                    self.assert_preview(script, selected, reply, advanced=advanced, config=config)

    def test_copied_passages_obey_the_spoken_limit_in_both_modes(self):
        wide = "灯" * 216
        self.assertEqual([wide], validation.get_selectable_design_texts([wide]))
        for advanced in (False, True):
            self.assert_preview([{"speaker": "ALICE", "text": wide}], wide[:125], {"ref_text": wide}, advanced=advanced)

    def test_numbered_preview_keeps_the_passage_with_reordered_combining_marks(self):
        passage = "Hi " + "灯" * 124 + "l\u0304\u0323"
        script = [{"speaker": "ALICE", "text": passage + " carry the lantern home."}]
        config = {"tts": {"design_text_max_chars": len(passage) + 2}}
        for advanced in (False, True):
            with self.subTest(advanced=advanced):
                self.assert_preview(script, passage, {"ref_choice": 1}, advanced=advanced, config=config)

    def test_numbered_preview_keeps_sentence_before_closing_quote_at_cap(self):
        for advanced in (False, True):
            for opener, closer in (('"', '"'), ("“", "”"), ("'", "'")):
                with self.subTest(advanced=advanced, closer=closer):
                    passage = f"Wait. The keeper told me, {opener}Bring both lanterns to the back gate!"
                    script = [{"speaker": "ALICE", "text": passage + closer + " Then she hurried home."}]
                    config = {"tts": {"design_text_max_chars": len(passage)}}
                    self.assert_preview(script, passage, {"ref_choice": 1}, advanced=advanced, config=config)

    def test_empty_cut_preserves_saved_voice_and_allows_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = {"ALICE": {"description": "Calm voice.", "ref_text": "Saved line."}}
            Path(tmp, "annotated_script.json").write_text(json.dumps([{"speaker": "ALICE", "text": "3.14"}]))
            voices = Path(tmp, "voice_config.json")
            voices.write_text(json.dumps(saved))
            engine, reply = FakeEngine(tmp), Mock(return_value={"description": "Bright.", "ref_text": "Invented."})
            config = {"tts": {"design_text_max_chars": 2}}
            with patch.object(personas, "print", create=True) as log, self.assertRaisesRegex(RuntimeError, "ALICE"):
                run_main(tmp, ["--speaker", "ALICE"], engine=engine, config=config, reply=reply)
            log.assert_any_call("No usable reference passage for ALICE within the design limits.")
            self.assertNotIn("Unhandled error", str(log.call_args_list))
            reply.assert_not_called()
            self.assertEqual([], engine.texts)
            self.assertEqual(saved, json.loads(voices.read_text()))
            run_main(tmp, ["--speaker", "ALICE", "--recovered-speaker", "ALICE"], engine=engine, config=config)
            self.assertEqual(["Saved line."], engine.texts)

    def test_preview_keeps_the_sentence_when_the_cap_splits_terminal_punctuation(self):
        cases = (
            ("Wait. The keeper asked, “Did you bring both lanterns to the gate?", "!” She looked outside."),
            ("等一下。你刚才说要把两盏灯都带到门口?", "……我没听清。"),
            ("等一下。你刚才说要把两盏灯都带到门口!", "我没听清。"),
            ("等一下。他刚才说“已经到了”?…", "…我没听清。"),
        )
        for passage, following in cases:
            script = [{"speaker": "ALICE", "text": passage + following}]
            config = {"tts": {"design_text_max_chars": len(passage)}}
            for advanced in (False, True):
                with self.subTest(passage=passage, advanced=advanced):
                    self.assert_preview(script, passage, {"ref_choice": 1}, advanced=advanced, config=config)

    def test_preview_keeps_paired_straight_quotes_with_their_own_sentence(self):
        sentence = "等一下。你刚才说要把两盏灯都带到门口!"
        for quote in ("'", '"'):
            for passage, tail in (
                (sentence, quote + "我没听清。" + quote),
                ("等一下。" + quote + sentence[len("等一下。"):] + quote, "她没听清。"),
            ):
                script = [{"speaker": "ALICE", "text": passage + tail}]
                config = {"tts": {"design_text_max_chars": len(passage) + 1}}
                for advanced in (False, True):
                    with self.subTest(quote=quote, passage=passage, advanced=advanced):
                        self.assert_preview(script, passage, {"ref_choice": 1}, advanced=advanced, config=config)

    def test_preview_keeps_a_latin_title_with_its_name_at_a_script_boundary(self):
        for passage, tail, cap in (
            ("等一下。", "请找Mr.李帮忙。", 11),
            ("Wait.", " Ask Mr.Ｓｍｉｔｈ for help.", 14),
        ):
            script = [{"speaker": "ALICE", "text": passage + tail}]
            config = {"tts": {"design_text_max_chars": cap}}
            for advanced in (False, True):
                with self.subTest(tail=tail, advanced=advanced):
                    self.assert_preview(script, passage, {"ref_choice": 1}, advanced=advanced, config=config)

    def test_request_persona_with_evidence_resolves_build_prompt_ref_candidates(self):
        def build_prompt(parts):
            return "Prompt for persona."

        build_prompt.ref_candidates = ["The lantern burns quietly.",
                                       "Keep the gate shut until I return."]

        def reply(*args, **kwargs):
            return kwargs["validate_object"]({"description": "Calm voice.", "ref_choice": 2})

        with patch.object(personas, "call_llm_for_object", side_effect=reply):
            result = personas.request_persona_with_evidence(
                object(), "fixture", "System prompt.", build_prompt, [],
                personas.LLMGenParams(), "PERSONA TEST")
        self.assertEqual("Keep the gate shut until I return.", result["ref_text"])

    def test_basic_and_advanced_runs_respect_the_length_range_and_offer_narration(self):
        narration = "The quiet road curved through the valley before sunrise."
        script = [{"speaker": "NARRATOR", "text": narration}, {"speaker": "ALICE", "text": "Hi."},
                  {"speaker": "BOB", "text": "Keep the gate shut until I return. " * 4}]
        config = {"tts": {"design_text_min_chars": 5, "design_text_max_chars": 60}}
        for speaker, expected in (("ALICE", narration), ("BOB", "Keep the gate shut until I return.")):
            for advanced in (False, True):
                self.assert_preview(script, expected, {"ref_choice": 1},
                                    speaker=speaker, advanced=advanced, config=config)

    def ask_basic(self, lines, context_length, payload, template=None):
        """Run the real basic request; only the LLM transport is faked. -> (result, prompts)"""
        prompts = []

        def transport(client, model, system, prompt, params, **kwargs):
            prompts.append(prompt)
            return kwargs["validate_object"](payload)

        params = personas._persona_params("System prompt.", context_length, {}, 400, 0.3)
        with patch.object(personas, "call_llm_for_object", side_effect=transport):
            result = personas.request_basic_persona(
                object(), "fixture", "System prompt.", template or personas.PERSONA_USER_PROMPT, "ALICE",
                [("sample_lines", line) for line in lines],
                validation.get_ref_choice_candidates(lines), params)
        return result, prompts

    def test_basic_request_resolves_a_number_and_shows_every_line_that_was_asked_for(self):
        lines = [f"The {word} lantern burns quietly tonight." for word in
                 ("red", "blue", "green", "old", "new", "tall", "small", "brass", "tin", "cracked",
                  "clean", "dusty", "warm", "cold", "last", "first", "round", "square", "heavy", "light")]
        result, prompts = self.ask_basic(lines, 32768, {"description": "Calm voice.", "ref_choice": 2})
        self.assertEqual(result["ref_text"], validation.get_ref_choice_candidates(lines)[1])
        self.assertEqual(len(prompts), 1)
        shown = prompts[0].split("Character lines:\n")[1].split("\n\nNumbered")[0]
        self.assertEqual(shown.split("\n"), lines)

    def test_a_small_context_drops_the_numbered_list_before_it_splits_the_lines(self):
        lines = [f"Lantern {chr(65 + index)} " + "keeps the gate lit until they come home again. " * 9
                 for index in range(20)]
        old_template = "{speaker}\n{narrator_context}\n{sample_lines}"
        payload = {"description": "Calm voice.", "ref_text": "copied"}
        for context_length in (2048, 3072, 4096, 8192):
            with self.subTest(context_length=context_length):
                result, prompts = self.ask_basic(lines, context_length, payload)
                self.assertEqual(result["description"], "Calm voice.")
                for line in lines:
                    self.assertTrue(any(line.strip()[:40] in prompt.split("Numbered reference")[0]
                                        for prompt in prompts))
                if len(prompts) > 1:
                    self.assertTrue(all(validation.REF_CANDIDATES_NOT_LISTED in prompt for prompt in prompts))
                padded = old_template + "." * (len(personas.PERSONA_USER_PROMPT) + 60)
                self.assertLessEqual(len(prompts), len(self.ask_basic(lines, context_length, payload, padded)[1]))

    def test_a_list_that_does_not_fit_is_shortened_instead_of_splitting_the_lines(self):
        lines = [f"Lantern {chr(65 + index)} " + "keeps the gate lit until they come home again. " * 9
                 for index in range(12)]
        shown = set()
        for context_length in range(3000, 6000, 250):
            _result, prompts = self.ask_basic(lines, context_length, {"description": "Calm voice.", "ref_text": "x"})
            if len(prompts) == 1:
                listed = prompts[0].split("Numbered reference")[1]
                shown.add(sum(f"\n{number}. Lantern" in listed for number in range(1, 13)))
        self.assertIn(12, shown)
        self.assertTrue(shown - {0, 12}, shown)

    def test_an_exact_copy_survives_a_bad_number(self):
        candidates = ["The lantern burns quietly.", "Keep the gate shut until I return."]
        for bad in (0, 9, True, False, "two", "\u00b2", "\u0662", "9" * 5000):
            with self.subTest(choice=bad):
                payload = {"description": "Calm voice.", "ref_choice": bad, "ref_text": candidates[1]}
                self.assertEqual(
                    validation.validate_persona_payload(payload, ref_candidates=candidates)["ref_text"],
                    candidates[1])
                payload["ref_text"] = "Drifted words."
                with self.assertRaisesRegex(ValueError, "ref_choice"):
                    validation.validate_persona_payload(payload, ref_candidates=candidates)
        for absent in (None, ""):
            payload = {"description": "Calm voice.", "ref_choice": absent, "ref_text": "Drifted words."}
            self.assertEqual(
                validation.validate_persona_payload(payload, ref_candidates=candidates)["ref_text"],
                "Drifted words.")
        pasted = {"description": "Calm voice.", "ref_choice": 1, "ref_text": "Hello there."}
        self.assertEqual(validation.validate_persona_payload(pasted)["ref_text"], "Hello there.")
        padded = {"description": "Calm voice.", "ref_choice": 0, "ref_text": f"  {candidates[1]}  "}
        self.assertEqual(
            validation.validate_persona_payload(padded, ref_candidates=candidates)["ref_text"],
            candidates[1])

    def test_shrunk_and_split_requests_validate_only_shown_ref_candidates(self):
        lines = [f"Lantern {chr(65 + index)} " + "keeps the gate lit until they come home again. " * 9
                 for index in range(12)]
        cands = validation.get_ref_choice_candidates(lines)
        rejected_shrunk = False
        for context_length in range(2500, 6000, 150):
            shown_count = None

            def reply(client, model, system, prompt, params, **kwargs):
                nonlocal shown_count
                listed = prompt.split("Numbered reference")[1]
                shown_count = sum(f"\n{number}. Lantern" in listed for number in range(1, 13))
                return kwargs["validate_object"]({"description": "Calm voice.", "ref_choice": 12})

            params = personas._persona_params("System prompt.", context_length, {}, 400, 0.3)
            with patch.object(personas, "call_llm_for_object", side_effect=reply):
                try:
                    personas.request_basic_persona(
                        object(), "fixture", "System prompt.", personas.PERSONA_USER_PROMPT,
                        "ALICE", [("sample_lines", line) for line in lines], cands, params)
                except ValueError:
                    if shown_count is not None and 0 < shown_count < 12:
                        rejected_shrunk = True
                        break
        self.assertTrue(rejected_shrunk)

        lines20 = [f"Lantern {chr(65 + index)} " + "keeps the gate lit until they come home again. " * 9
                   for index in range(20)]
        cands20 = validation.get_ref_choice_candidates(lines20)
        non_cand = next(line.strip() for line in lines20 if line.strip() not in cands20)
        with self.assertRaisesRegex(ValueError, "requires supplied reference candidates"):
            self.ask_basic(lines20, 2048, {"description": "Calm voice.", "ref_choice": 12})
        recovered, prompts = self.ask_basic(
            lines20, 2048, {"description": "Calm voice.", "ref_choice": 0, "ref_text": non_cand})
        self.assertGreater(len(prompts), 1)
        self.assertEqual(recovered["ref_text"], non_cand)
        old_template = "{speaker}\n{narrator_context}\n{sample_lines}"
        with self.assertRaisesRegex(ValueError, "requires supplied reference candidates"):
            self.ask_basic(lines[:2], 32768, {"description": "Calm voice.", "ref_choice": 1},
                           template=old_template)
        escaped_template = "{speaker}\n{narrator_context}\n{sample_lines}\n{{ref_candidates}}"
        with self.assertRaisesRegex(ValueError, "requires supplied reference candidates"):
            self.ask_basic(lines[:2], 32768, {"description": "Calm voice.", "ref_choice": 1},
                           template=escaped_template)

    def test_split_and_shrunk_compile_requests_reject_unshown_ref_choice(self):
        lines = [f"Passage {index:02d} " + "keeps the lantern burning softly " * 10 + "."
                 for index in range(26)]
        with self.assertRaises(personas.PersonaContextRecoveryError):
            self.compile(
                lines,
                lambda *args, **kwargs: kwargs["validate_object"](
                    {"description": "Low voice.", "ref_choice": 10}),
                context_length=4096)
        short_lines = lines[:10]
        rejected_shrunk = False
        for context_length in range(2500, 6000, 150):
            shown_count = None

            def reply(*args, **kwargs):
                nonlocal shown_count
                payload = json.JSONDecoder().raw_decode(args[3].split("Character reference:\n")[-1])[0]
                shown_count = len(payload.get("ref_candidates", []))
                return kwargs["validate_object"]({"description": "Low voice.", "ref_choice": 10})

            try:
                self.compile(short_lines, reply, context_length=context_length)
            except personas.PersonaContextRecoveryError:
                if shown_count is not None and 0 < shown_count < 10:
                    rejected_shrunk = True
                    break
        self.assertTrue(rejected_shrunk)

    def test_split_compile_requests_leave_the_numbered_list_out(self):
        lines = [f"Lantern {chr(65 + index)} " + "keeps the gate lit until they come home again. " * 6
                 for index in range(26)]
        payloads = []

        def reply(*args, **kwargs):
            payload = json.JSONDecoder().raw_decode(args[3].split("Character reference:\n")[-1])[0]
            payloads.append(payload)
            return kwargs["validate_object"](
                {"description": "Low voice.", "ref_text": payload["reference_sample"]})

        for context_length, most_calls in ((None, 1), (4096, 5)):
            payloads.clear()
            with self.subTest(context_length=context_length):
                self.compile(lines, reply, context_length=context_length)
                self.assertLessEqual(len(payloads), most_calls)
                for payload in payloads:
                    self.assertIn("source_cue_ledger", payload)
                    if payload.get("partial_evidence"):
                        self.assertNotIn("ref_candidates", payload)

    def test_default_prompts_request_numbered_ref_choice(self):
        self.assertIn("{sample_lines}", personas.PERSONA_USER_PROMPT)
        self.assertIn("{ref_candidates}", personas.PERSONA_USER_PROMPT)
        self.assertIn("ref_choice", personas.PERSONA_USER_PROMPT)
        self.assertIn("ref_choice", personas.PERSONA_ADVANCED_PROMPT)
        self.assertIn("ref_choice", personas._compile_character_prompt({"name": "ALICE"}))

    def test_basic_generation_keeps_exact_joined_candidate_text(self):
        script = [{"speaker": "ALICE", "text": "Okay"},
                  {"speaker": "ALICE", "text": "Bring the second lantern before the wind rises."}]
        joined = "Okay Bring the second lantern before the wind rises."
        self.assert_preview(script, joined, {"ref_text": joined})

    def test_basic_generation_uses_clean_narration_when_dialogue_is_too_short(self):
        narration = "The quiet road curved through the valley before sunrise."
        script = [{"speaker": "NARRATOR", "text": narration}, {"speaker": "ALICE", "text": "Hi."}]
        prompt = self.assert_preview(script, narration, {"ref_choice": 1})
        self.assertIn("1. " + narration, prompt)
        self.assertIn("Character lines:\nHi.\n", prompt)

    def compile(self, sample_lines, reply, narration_lines=None, context_length=None):
        seen = {}
        preview = Mock(return_value=True)
        with tempfile.TemporaryDirectory() as tmp:
            refs = Path(tmp) / "refs"
            refs.mkdir()
            Path(personas._character_ref_path(str(refs), "ALICE")).write_text(json.dumps(
                {"name": "ALICE", "voice_clues": ["low"], "sample_lines": sample_lines}))
            with patch.object(personas, "call_llm_for_object", side_effect=reply):
                result = personas._compile_persona(
                    object(), "fixture", object(), {}, tmp, str(refs), "ALICE", {},
                    None, None, context_length, preview_saver=preview,
                    narration_lines=narration_lines)
            if result:
                seen["ref_text"] = preview.call_args.args[5]
        return seen

    def test_compiled_generation_accepts_ref_choice_and_copies_exact_candidate(self):
        lines = ["Bring the second lantern before the wind rises.",
                 "Keep the gate shut until I return."]
        captured = {}

        def reply(*args, **kwargs):
            payload = json.JSONDecoder().raw_decode(
                args[3].split("Character reference:\n")[-1])[0]
            captured["candidates"] = payload["ref_candidates"]
            return kwargs["validate_object"]({"description": "Low, steady voice.", "ref_choice": 2})

        result = self.compile(lines, reply)
        self.assertEqual(captured["candidates"][1], lines[1])
        self.assertEqual(result["ref_text"], lines[1])

    def test_compiled_generation_refuses_out_of_range_ref_choice(self):
        def reply(*args, **kwargs):
            return {"description": "Low, steady voice.", "ref_choice": 9}

        with self.assertRaises(personas.PersonaContextRecoveryError):
            self.compile(["Keep the gate shut until I return."], reply)

    def test_compiled_generation_uses_clean_narration_when_dialogue_is_too_short(self):
        narration = "The quiet road curved through the valley before sunrise."

        def reply(*args, **kwargs):
            payload = json.JSONDecoder().raw_decode(
                args[3].split("Character reference:\n")[-1])[0]
            self.assertEqual(payload["ref_candidates"], [narration])
            return {"description": "Low, steady voice.", "ref_text": payload["reference_sample"]}

        result = self.compile(["Hi."], reply, narration_lines=[narration])
        self.assertEqual(result["ref_text"], narration)

    def test_compiled_generation_shrinks_ref_candidates_under_tight_budget(self):
        lines = [f"Passage {index:02d} " + "keeps the lantern burning softly " * 10 + "."
                 for index in range(10)]
        seen = {}
        with tempfile.TemporaryDirectory() as tmp:
            refs = Path(tmp) / "refs"
            refs.mkdir()
            Path(personas._character_ref_path(str(refs), "ALICE")).write_text(json.dumps(
                {"name": "ALICE", "voice_clues": ["low"], "sample_lines": lines}))
            preview = Mock(return_value=True)

            def fake_request(client, model_name, system_prompt, build_prompt, evidence,
                             params, label, ensure_prompt=None, **kwargs):
                shrunk = ensure_prompt(
                    lambda: build_prompt(evidence), lambda prompt: len(prompt) <= 6000)
                seen["count"] = len(
                    json.JSONDecoder().raw_decode(
                        shrunk.split("Character reference:\n")[-1])[0]["ref_candidates"])
                return {"description": "Low, steady voice.", "ref_text": lines[0]}

            with patch.object(personas, "request_persona_with_evidence", side_effect=fake_request):
                personas._compile_persona(
                    object(), "fixture", object(), {}, tmp, str(refs), "ALICE", {},
                    None, None, preview_saver=preview)
        self.assertGreater(seen["count"], 0)
        self.assertLess(seen["count"], len(lines))


class PersonaRefCandidateBuildingTests(unittest.TestCase):
    def test_short_adjacent_lines_are_joined_toward_target_length(self):
        lines = [f"Line {index:02d} waits quietly by the gate." for index in range(20)]
        candidates = validation.get_ref_choice_candidates(lines)
        self.assertTrue(candidates)
        self.assertTrue(all(len(text) <= validation.DESIGN_TEXT_MAX_CHARS for text in candidates))
        self.assertTrue(any("Line 00 waits quietly by the gate." in text
                            and "Line 01 waits quietly by the gate." in text
                            and len(text) >= validation.REF_TEXT_MIN_CHARS
                            for text in candidates))
        self.assertEqual(validation.get_ref_choice_candidates([], 12, 500), [])

    def test_cjk_lines_join_without_inserted_space_and_latin_joins_with_space(self):
        self.assertEqual(validation.join_reference_lines("我们明天早上出发。", "记得带上雨伞。"),
                         "我们明天早上出发。记得带上雨伞。")
        self.assertEqual(validation.join_reference_lines("Hello", "世界"), "Hello世界")
        self.assertEqual(validation.join_reference_lines("世界", "Hello"), "世界Hello")
        self.assertEqual(validation.join_reference_lines("First sentence.", "Second sentence."),
                         "First sentence. Second sentence.")
        self.assertEqual(validation.join_reference_lines("내일 만나요.", "우산을 챙기세요."),
                         "내일 만나요. 우산을 챙기세요.")
        candidates = validation.get_ref_choice_candidates(["我们明天早上出发。", "记得带上雨伞。"], 5, 50)
        self.assertIn("我们明天早上出发。记得带上雨伞。", candidates)

    def test_compact_scripts_aim_for_the_same_speaking_time_as_latin(self):
        """260 Han characters take over a minute to say; 65 take about as long as 260 letters."""
        marks = "天地人山川日月花鳥風雨雪春秋東西南北"
        books = {
            "Chinese": [f"{a}{b}的灯笼在门边亮着，今晚别出门。" for a in marks for b in marks],
            "Japanese": [f"{a}{b}の灯りは門のそばにあるから、忘れないで。" for a in marks for b in marks],
            "Korean": [f"{chr(0xAC00 + 28 * n)}동 등불은 문 옆에 있으니 잊지 마세요." for n in range(300)],
        }
        for name, lines in books.items():
            with self.subTest(language=name):
                candidates = validation.get_ref_choice_candidates(lines)
                self.assertEqual(12, len(candidates))
                for text in candidates:
                    self.assertGreaterEqual(validation.get_spoken_length(text), validation.REF_TEXT_MIN_CHARS)
                    self.assertLessEqual(validation.get_spoken_length(text), validation.REF_TEXT_MAX_CHARS)
                    self.assertLessEqual(len(text), 110)
        speech = "灯笼在门边亮着。" * 40
        self.assertEqual(["灯笼在门边亮着。" * 17], validation.get_ref_choice_candidates([speech]))
        latin = "The lantern burns by the gate. "
        self.assertEqual([(latin * 16).rstrip()], validation.get_ref_choice_candidates([latin * 40]))
        # Two 60-character lines would speak past the target, so they stay apart.
        apart = ["灯笼在门边亮着呀，" * 6 + "快来看看。", "今晚别出门好不好，" * 6 + "听话好吗。"]
        self.assertCountEqual(apart, validation.get_ref_choice_candidates(apart))
        # The user's own range still counts plain characters.
        long_range = validation.get_ref_choice_candidates(books["Chinese"], 120, 500)
        self.assertEqual(12, len(long_range))
        self.assertTrue(all(120 <= len(text) <= 140 for text in long_range), [len(text) for text in long_range])
        self.assertGreaterEqual(len(validation.get_ref_choice_candidates([speech], 200, 500)[0]), 192)

    def test_spoken_budget_uses_original_offsets_and_the_last_fitting_prefix(self):
        self.assertEqual(500, validation.DESIGN_TEXT_MAX_CHARS)
        kana = unicodedata.normalize("NFD", "ガ")
        stem = "灯" * 124 + "abc"
        marked = stem + "l\u0304\u0323"
        jamo = "\u1100\u1161\u11a8"
        for line, high, expected in (("灯" * 216 + "。" * 284, 500, "灯" * 125), ("灯" * 150, 80, "灯" * 80),
                                     ("灯" * 126, 125, "灯" * 125),
                                     ("灯" * 124 + "a\u0301bcdxx", 500, "灯" * 124 + "a\u0301bcd"),
                                     ("灯" * 150, 140, "灯" * 125), (kana * 150, 500, kana * 125),
                                     (marked, 128, stem), (marked, 129, stem), (marked + "x", 131, marked),
                                     ("灯" * 124 + jamo + "x", 500, "灯" * 124 + jamo),
                                     ("灯" + "\u0304" * 499, 500, ""),
                                     ("Hi. " + "灯" * 124 + " ", 500, "Hi. " + "灯" * 124),
                                     ("The " + "한" * 124 + "  next", 500, "The " + "한" * 124)):
            self.assertEqual(expected, validation._get_bounded_passage(line, 12, high))
        self.assertEqual("", validation._get_bounded_passage("", 12, 500))
        self.assertEqual("灯" * 150, validation._get_bounded_passage("灯" * 150, 200, 500))
        self.assertEqual("灯" * 200, validation._get_bounded_passage("灯" * 216, 200, 500))

    def test_hard_cuts_keep_whole_letters_and_look_past_dots(self):
        cut = validation.get_bounded_sample
        self.assertEqual("Go", cut("Go  ", 4))
        self.assertEqual("Go now", cut("Go now  faster", 11))
        self.assertEqual("", cut("abc", -1))
        self.assertEqual("Wait.", cut("Wait. Go! Next", 9))
        self.assertEqual("Bring both lamps!", cut('Bring both lamps!"', 17))
        self.assertEqual("Wait.", cut("Wait. Go! Next", 8, latest_boundary=True))
        self.assertEqual("Wait.", cut("Wait. Go!”again", 9, latest_boundary=True))
        self.assertEqual("Wait.", cut("Wait. Go!'again", 9, latest_boundary=True))
        self.assertEqual("先看。", cut("先看。然后", 3))
        self.assertEqual("先看。", cut("先看。「再来！」然后", 7))
        self.assertEqual("先看。「再来！", cut("先看。「再来！」然后", 7, latest_boundary=True))
        self.assertEqual("先看。「再来！」", cut("先看。「再来！」然后", 8, latest_boundary=True))
        self.assertEqual("Wait. Go!", cut("Wait. Go! Next", 9, latest_boundary=True))
        for mark in ("\u0301", "\u093e", "\u20dd"):
            for cap in (3, 4):
                self.assertEqual("ab", cut("abc" + mark + mark + "d", cap))
        for word, cap in (("3.14", 2), ("Mr.Smith", 3)):
            self.assertEqual("Wait.", cut("Wait. Next " + word, 11 + cap, latest_boundary=True))
            self.assertEqual("先看", cut("先看" + word, 2 + cap))
            self.assertEqual("Read", cut("Read " + word, 5 + cap))
            self.assertEqual([], validation.get_reference_samples({"sample_lines": [word]}, cap))
            self.assertEqual([], validation.get_design_text_candidates([word], 1, cap))

    def test_sentence_closers_at_the_character_limit(self):
        # The original prefix matcher kept a terminator at the cap for every closer.
        cut = validation.get_bounded_sample
        closers = [chr(i) for i in range(0x110000) if unicodedata.category(chr(i)) in {"Pe", "Pf", "Pi", "Ps"}]
        closers.extend("\"'＂＇>﹥＞′″\x60⸀⸁⸆⸇⸈⸋")
        # Quote ornaments and the Unicode 14 brackets missing from Python 3.10's data.
        for first, last in ((0x275B, 0x2760), (0x1F676, 0x1F678), (0x2E55, 0x2E5C)):
            closers.extend(map(chr, range(first, last + 1)))
        for terminal in ".!?。！？":
            passage = "Wait. Bring both lamps" + terminal
            for closer in closers:
                self.assertEqual(passage, cut(passage + closer + " Next.", len(passage), True), repr(closer))
        for stack in ("'”", "”)", "»】」"):
            line = "Wait. Go!" + stack
            for cap in range(9, len(line) + 1):
                self.assertEqual(line[:cap], cut(line + " Next.", cap, True))
                self.assertEqual("Wait.", cut(line + "again", cap, True))
        self.assertEqual("Wait.", cut("Wait. Go!, Next.", 9, True))
        self.assertEqual("先看。”", cut("先看。”“再来！”", 5))

    def test_stacked_endings_keep_the_next_opener_and_scan_each_run_once(self):
        cut = validation.get_bounded_sample
        for ending in ("！？", "？！", "。。", "…", "……", "…」", "!？", "！…", "!?…", "?……", "！？！」"):
            passage = "先看" + ending
            for cap in range(3, len(passage) + 2):
                for latest in (False, True):
                    self.assertEqual(passage[:cap], cut(passage + "「再来！」", cap, latest))
        self.assertEqual("!", cut("! Go! Next.", 6))
        passage = "Go" + "!”" * 64
        with patch.object(unicodedata, "category", wraps=unicodedata.category) as category:
            self.assertEqual(passage, cut(passage + " Next.", len(passage) + 1))
        self.assertLess(category.call_count, 2 * len(passage))

    def test_unspaced_endings_after_closing_quotes(self):
        cut = validation.get_bounded_sample
        lead = "等一下。"
        for stem in ("到了", "「到了」", "“到了”", '「到了」")', "着いた", "「123」", "“OK”"):
            for ending in ("?", "!", ".", "…", "……", "?……", "!…", "!?」", "…!", "…】?", "…”!", "!”…", "!”"):
                passage = stem + ending
                for tail in ("我没听清。", "「再来！」", "“再来！”"):
                    for cap in range(len(stem) + 1, len(passage) + 2):
                        self.assertEqual(passage[:cap], cut(passage + tail, cap))
                        self.assertEqual(lead + passage[:cap], cut(lead + passage + tail, len(lead) + cap, True))
        for stem in ("到了", "「到了」", "“到了”", '「到了」")'):
            for ending in ("…", "?……"):
                passage = lead + stem + ending
                self.assertEqual(passage, cut(passage + "OK?", len(passage), True))
        self.assertEqual("先…", cut("先…OK?", 3))
        self.assertEqual("先”…", cut("先”…OK?", 4))
        self.assertEqual("先看!", cut("先看!「“再来！”」", 5))
        for opener in "「“":
            self.assertEqual("先看。", cut("先看。" + opener + "OK?", 4))
        for ending in ("。", "!？", "！？！」"):
            self.assertEqual("先看" + ending, cut("先看" + ending + "OK?", 3 + len(ending)))
        for passage in ("Wait. Go」?…", "Wait. Go”!", "Wait. Go”…"):
            self.assertEqual("Wait.", cut(passage + "again", len(passage), True))
        for mark in "?!.":
            passage = lead + "到了" + mark
            self.assertEqual(lead, cut(passage + "again", len(passage), True))
        self.assertEqual(lead, cut(lead + "价格3.１４", len(lead) + 4, True))
        self.assertEqual(lead, cut(lead + "到了!，然后", len(lead) + 3, True))

    def test_target_and_short_groups_fill_in_book_order(self):
        target, short = "灯" * 65, "灯" * 64 + "。。。"
        self.assertEqual([target, short], validation.get_ref_choice_candidates([short, target]))
        clean, brief = [c * 270 for c in "ZCA"], [c * 180 for c in "ZCA"]
        hard, codes = [s + "7" for s in clean], [s + "7" for s in brief]
        self.assertEqual(clean + brief + hard + codes,
                         validation.get_ref_choice_candidates(codes + hard + brief + clean))
        for tag in ("", "7"):
            first, second, last = "Z" * 130 + tag, "A" * 129 + tag, "B" * 270 + tag
            self.assertEqual([first + " " + second, last],
                             validation.get_ref_choice_candidates([first, second, last], max_candidates=2))

    def test_spoken_length_uses_the_weights_of_the_audio_duration_checks(self):
        for text, length in (("Hello there.", 12), ("Мы выходим.", 11), ("世界", 8), ("かな", 8),
                             ("カナ", 8), ("우산", 8), ("世界, ok", 12), ("", 0)):
            with self.subTest(text=text):
                self.assertEqual(length, validation.get_spoken_length(text))
        for letters in ("Lantern", "灯笼", "우산", "カナ"):
            self.assertEqual(_count_speech_units(letters), validation.get_spoken_length(letters))
        for text in ("ガギ", "우산"):
            self.assertEqual(8, validation.get_spoken_length(unicodedata.normalize("NFD", text)))
        self.assertTrue(validation._is_target_length("A" * 60, 12, 60))
        self.assertFalse(validation._is_target_length("A" * 59, 12, 60))

    def test_joined_target_length_passages_outrank_short_single_lines(self):
        lines = [f"Sentence number {index:02d} stays quiet here now." for index in range(15)]
        candidates = validation.get_ref_choice_candidates(lines)
        self.assertGreaterEqual(len(candidates[0]), validation.REF_TEXT_MIN_CHARS)
        self.assertEqual(1, len(validation.get_ref_choice_candidates(lines, max_candidates=0)))
        self.assertEqual(1, len(validation.get_ref_choice_candidates(lines, max_candidates=-5)))
        self.assertEqual(
            [candidates[0]],
            validation.get_ref_choice_candidates(lines, max_candidates=1))

    def test_joined_passage_accepts_exact_target_max_length(self):
        part_a = "A" * 200
        part_b = "B" * 139
        self.assertEqual(len(part_a) + 1 + len(part_b), validation.REF_TEXT_MAX_CHARS)
        candidates = validation.get_ref_choice_candidates([part_a, part_b])
        self.assertEqual(len(candidates[0]), validation.REF_TEXT_MAX_CHARS)

    def test_joins_use_each_line_once_stay_in_range_and_skip_unsafe_text(self):
        lines = [f"Lantern {chr(65 + index)} is lit." for index in range(12)]
        candidates = validation.get_ref_choice_candidates(lines, 40, 80)
        self.assertTrue(all(40 <= len(text) <= 80 for text in candidates))
        for line in lines:
            self.assertEqual(sum(line in text for text in candidates), 1)
        unsafe = "Turn \u202eback now, before the storm."
        self.assertEqual(validation.get_ref_choice_candidates([unsafe, "Keep the gate shut."]),
                         ["Keep the gate shut."])
        self.assertEqual(validation.get_ref_choice_candidates(["Hi.", "Stop now."], 40, 80),
                         ["Stop now."])
        self.assertEqual(validation.REF_CANDIDATES_MAX, 12)

    def test_pick_ref_text_uses_joined_short_lines(self):
        self.assertEqual(personas.pick_ref_text(["Yes.", "No.", "Wait here."]),
                         "Yes. No. Wait here.")

    def test_target_length_tier_is_not_diluted_by_many_short_lines(self):
        def tag(index):
            return f"{chr(65 + (index // 26) % 26)}{chr(97 + index % 26)}"

        longs = [f"Long speech {tag(index)}: "
                 + "the valley road winds beside the quiet river toward the harbor. " * 4
                 for index in range(12)]
        shorts = [f"Short line {tag(index)} stays by the gate." for index in range(150)]
        interleaved = []
        for index, short in enumerate(shorts):
            if index % 12 == 0 and index // 12 < len(longs):
                interleaved.append(longs[index // 12])
            interleaved.append(short)
        mixed_cands = validation.get_ref_choice_candidates(interleaved)
        self.assertEqual(12, len(mixed_cands))
        self.assertTrue(all(len(text) >= validation.REF_TEXT_MIN_CHARS for text in mixed_cands))

        many_shorts = [f"Sentence {tag(index)} stays quiet by the river gate." for index in range(100)]
        joined_cands = validation.get_ref_choice_candidates(many_shorts)
        self.assertEqual(12, len(joined_cands))
        self.assertTrue(all(len(text) >= validation.REF_TEXT_MIN_CHARS for text in joined_cands))

        narration_cands = validation.get_ref_choice_candidates(["Hi."], narration_lines=many_shorts)
        self.assertEqual(12, len(narration_cands))
        self.assertTrue(all(len(text) >= validation.REF_TEXT_MIN_CHARS for text in narration_cands))

        # Hard-to-hear passages also prefer target-length entries before short ones.
        hard_longs = [f"Code {index:02d}: "
                      + "the valley road winds beside the quiet river toward the harbor. " * 4
                      for index in range(12)]
        hard_shorts = [f"Gate {index:02d} stays shut." for index in range(40)]
        hard_cands = validation.get_ref_choice_candidates(hard_longs + hard_shorts)
        self.assertEqual(12, len(hard_cands))
        self.assertTrue(all(len(text) >= validation.REF_TEXT_MIN_CHARS for text in hard_cands))

    def test_many_short_lines_do_not_push_out_the_longer_passages(self):
        names = [f"{chr(65 + index // 26)}{chr(65 + index % 26)}" for index in range(400)]
        lines = [f"Lantern {name} is lit." if index % 4
                 else f"Lantern {name} " + "stays warm by the gate. " * 12
                 for index, name in enumerate(names)]
        candidates = validation.get_ref_choice_candidates(lines)
        self.assertEqual(len(candidates), validation.REF_CANDIDATES_MAX)
        self.assertTrue(all(len(text) >= validation.REF_TEXT_MIN_CHARS for text in candidates),
                        [len(text) for text in candidates])
        places = [names.index(text.split()[1]) for text in candidates]
        self.assertEqual(places, sorted(places))
        self.assertLess(places[0], 20)
        self.assertGreater(places[-1], 380)
        few = validation.get_ref_choice_candidates(lines[:5] + lines[5:8] * 2)
        self.assertGreaterEqual(len(few[0]), validation.REF_TEXT_MIN_CHARS)
        self.assertTrue(any(len(text) < 60 for text in few))

    def test_candidates_spread_across_the_book_order(self):
        lines = [f"Book sentence number {index:02d} " + "keeps the lantern lit " * 12
                 for index in range(40)]
        candidates = validation.get_ref_choice_candidates(lines)
        self.assertEqual(len(candidates), validation.REF_CANDIDATES_MAX)
        numbers = [int(text.split()[3]) for text in candidates]
        self.assertEqual(numbers[0], 0)
        self.assertGreaterEqual(max(numbers), 30)
        self.assertEqual(numbers, sorted(numbers))
        self.assertNotEqual(numbers, list(range(validation.REF_CANDIDATES_MAX)))

    def test_digits_and_mixed_script_passages_are_deprioritized(self):
        hard = ["Call KRRJ-1211 at once.", "Room 42 is upstairs.",
                "Привет hello friend.", "Hello 世界.", "Alpha βeta.",
                "第４２章开始了。", "２０２４年の冬だった。", "الغرفة ٤٢ هنا",
                "अध्याय ४२ यहाँ है।", "E = mc²"]
        clean = ["The lantern burns quietly.", "Привет, друг.", "Café au lait.",
                 "日本語の文章です。", "Don\u02bct wake them.", "우산을 챙기세요.",
                 "第四十二章"]
        for text in hard:
            with self.subTest(text=text):
                self.assertTrue(validation.is_hard_to_hear(text))
        for text in clean:
            with self.subTest(text=text):
                self.assertFalse(validation.is_hard_to_hear(text))
        lines = ["Call KRRJ-1211 at once.", "The lantern burns quietly.",
                 "Room 42 is upstairs.", "Keep the gate shut until I return."]
        candidates = validation.get_ref_choice_candidates(lines, max_candidates=2)
        self.assertEqual(candidates, ["The lantern burns quietly.",
                                      "Keep the gate shut until I return."])
        ordered = validation.get_ref_choice_candidates(lines)
        self.assertEqual(ordered[:2], ["The lantern burns quietly.",
                                       "Keep the gate shut until I return."])
        self.assertTrue(all(validation.is_hard_to_hear(text) for text in ordered[2:]))

    def test_clean_narration_fallback_when_dialogue_is_short_or_hard_to_hear(self):
        narration = "The quiet road curved through the valley before sunrise."
        self.assertEqual(
            validation.get_ref_choice_candidates(["Hi.", "No."], narration_lines=[narration]),
            [narration])
        self.assertEqual(
            validation.get_ref_choice_candidates(
                ["Sector 7 reports pressure 4 on valve 2."], narration_lines=[narration]),
            [narration])
        mixed_narration = ["Room 42 was empty.", narration]
        self.assertEqual(
            validation.get_ref_choice_candidates(["Hi."], narration_lines=mixed_narration),
            [narration])
        self.assertEqual(
            validation.get_ref_choice_candidates(["No.", "Hi."],
                                                 narration_lines=["Room 42 was empty."]),
            ["No."])
        self.assertEqual(
            validation.get_ref_choice_candidates(["Keep the gate shut until I return."],
                                                 narration_lines=[narration]),
            ["Keep the gate shut until I return."])

    def test_narrator_context_scans_nearest_first_after_then_before(self):
        script = [
            {"speaker": "NARRATOR", "text": "Far before line."},
            {"speaker": "NARRATOR", "text": "Near before line."},
            {"speaker": "ALICE", "text": "Spoken line."},
            {"speaker": "NARRATOR", "text": "Immediate after attribution."},
        ]
        self.assertEqual(
            personas._collect_narrator_context(script, "ALICE", window=2),
            ["Immediate after attribution.", "Near before line."])

    def test_joined_narration_reads_in_book_order(self):
        told = ["One comes first.", "Two comes next.", "Three stands before.",
                "Four follows her.", "Five walks on.", "Six ends it."]
        script = ([{"speaker": "NARRATOR", "text": text} for text in told[:3]]
                  + [{"speaker": "ALICE", "text": "Hi."}]
                  + [{"speaker": "NARRATOR", "text": text} for text in told[3:]])
        narration = personas._collect_ref_narration(script, "ALICE")
        self.assertEqual(narration, told)
        self.assertEqual(
            validation.get_ref_choice_candidates(["Hi."], narration_lines=narration)[-1],
            " ".join(told))
        repeated_script = [
            {"speaker": "BOB", "text": "The bell tolled."},
            {"speaker": "NARRATOR", "text": "First morning in town."},
            {"speaker": "NARRATOR", "text": "Second morning in town."},
            {"speaker": "ALICE", "text": "Hi."},
            {"speaker": "NARRATOR", "text": "The bell tolled."},
            {"speaker": "NARRATOR", "text": "After the bell she left."},
        ]
        self.assertEqual(
            personas._collect_ref_narration(repeated_script, "ALICE"),
            ["First morning in town.", "Second morning in town.",
             "The bell tolled.", "After the bell she left."])


class PersonaRefCandidateRules(unittest.TestCase):
    @given(st.sampled_from(("?!", "!?", "...", '!”).', "!']!", "…", "……", "…!", "!…", ".”…")), st.integers(0, 8))
    @example("?!", 0)
    @example("...", 1)
    @example('!”).', 2)
    @example("…", 0)
    @example("!…", 0)
    def test_cap_inside_a_sentence_ending_preserves_the_fitting_prefix(self, ending, offset):
        stem = "Wait. Bring both lanterns to the gate"
        cap = len(stem) + 1 + offset % len(ending)
        passage = stem + ending
        self.assertEqual(passage[:cap], validation.get_bounded_sample(
            passage + " The keeper left.", cap, latest_boundary=True))
        self.assertEqual("Wait.", validation.get_bounded_sample(
            passage + "again", cap, latest_boundary=True))

    @given(st.sampled_from(('"', "'", "’", "”")), st.sampled_from(".!?"),
           st.sampled_from(("", "  The keeper left.", "\tThe keeper left.")), st.booleans())
    @example("”", "!", "  The keeper left.", False)
    @example("'", "!", "  The keeper left.", False)
    @example('"', ".", "", False)
    def test_closing_quote_at_cap_preserves_the_sentence(self, closer, terminal, tail, include_closer):
        passage = f"Wait. The keeper told me to carry the lantern to the gate{terminal}"
        source = passage + closer + tail
        expected = passage + closer if include_closer else passage
        self.assertEqual(expected, validation.get_bounded_sample(source, len(expected), latest_boundary=True))

    @given(st.sampled_from("lLrR"), st.sampled_from(("\u0304\u0323", "\u0323\u0304", "\u0304\u0323\u0301")),
           st.sampled_from((" ", "  ", "\t", "\u00a0")), st.integers(0, 12))
    @example("l", "\u0304\u0323", " ", 0)
    @example("l", "\u0304\u0323", " ", 2)
    @example("l", "\u0323\u0304", "\t", 2)
    def test_spoken_budget_keeps_the_whole_combining_sequence(self, letter, marks, gap, extra):
        intro = "H " if len(marks) == 3 else "Hi "
        passage = intro + "灯" * 124 + letter + marks
        line = passage + gap + "carry the lantern home."
        limit = len(passage) + extra
        self.assertEqual(500, validation.get_spoken_length(passage))
        self.assertEqual(passage, validation._get_bounded_passage(line, 12, limit))

    @given(
        st.lists(st.sampled_from([
            "Hi.", "No.", "Room 42 is upstairs.", "Keep the gate shut until I return.",
            "我们走吧。", "우산을 챙기세요.", "Мы выходим утром.", "  ", "x" * 700,
            "The lantern burns. " * 14, "Sentence forty characters long right now.",
            "灯笼在门边亮着。" * 40,
        ]), max_size=30),
        st.integers(1, 60),
        st.integers(60, 500),
    )
    @example(["Hi.", "No."], 12, 500)
    @example(["Sentence forty characters long right now."] * 15, 12, 500)
    @example([f"Lantern {chr(65 + index)} is lit, so keep the gate shut." for index in range(26)],
             12, 500)
    @example(["灯笼在门边亮着。" * 40, "我们走吧。"], 12, 500)
    def test_every_candidate_is_whole_source_lines_in_source_order(self, lines, low, high):
        candidates = validation.get_ref_choice_candidates(lines, low, high)
        def is_target(text):
            return validation._is_target_length(text, low, high)

        clean = [text for text in validation._build_ref_passages(lines, low, high)
                 if not validation.is_hard_to_hear(text)]
        if any(not is_target(text) and not validation.is_hard_to_hear(text) for text in candidates):
            self.assertLessEqual({text for text in clean if is_target(text)}, set(candidates))
        self.assertLessEqual(len(candidates), validation.REF_CANDIDATES_MAX)
        self.assertEqual(len(candidates), len(set(candidates)))
        self.assertEqual(bool(candidates), any(line.strip() for line in lines))
        pieces = [validation._get_bounded_passage(line.strip(), low, high)
                  for line in lines if line.strip()]
        for number, text in enumerate(candidates, 1):
            self.assertLessEqual(len(text), high)
            self.assertLessEqual(validation.get_spoken_length(text), max(500, 4 * low))
            chosen = validation.validate_persona_payload(
                {"description": "Calm voice.", "ref_choice": number}, ref_candidates=candidates)
            self.assertEqual(chosen["ref_text"], text.strip())
            self.assertTrue(any(
                functools.reduce(validation.join_reference_lines, pieces[start:end]) == text
                for start in range(len(pieces)) for end in range(start + 1, len(pieces) + 1)))


if __name__ == "__main__":
    unittest.main()
