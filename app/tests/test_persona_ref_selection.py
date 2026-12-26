"""Known-answer controls for indexed persona reference selection."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import generate_personas as personas
import persona_validation as validation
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
        for bad in (0, 3, -1, "0", "3", "two", True, 1.5):
            with self.subTest(choice=bad), self.assertRaisesRegex(ValueError, "ref_choice"):
                validation.validate_persona_payload(
                    {"description": "Calm voice.", "ref_choice": bad},
                    ref_candidates=["First candidate.", "Second candidate."])
        with self.assertRaisesRegex(ValueError, "requires supplied reference candidates"):
            validation.validate_persona_payload({"description": "Calm voice.", "ref_choice": 1})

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

    def test_basic_generation_uses_numbered_ref_choice_without_copying_text(self):
        script = [{"speaker": "NARRATOR", "text": "The quiet hall waited for the morning."},
                  {"speaker": "ALICE", "text": "Bring the second lantern before the wind rises."},
                  {"speaker": "ALICE", "text": "Keep the gate shut until I return."}]
        seen = {}
        for given in ({"description": "Bright voice.", "ref_choice": 2},
                      {"description": "Bright voice.", "ref_choice": "2", "ref_text": "Drifted words."}):
            with self.subTest(given=given), tempfile.TemporaryDirectory() as tmp:
                Path(tmp, "annotated_script.json").write_text(json.dumps(script))
                Path(tmp, "voice_config.json").write_text("{}")
                engine = FakeEngine(tmp)

                def reply(client, model, system, build_prompt, evidence, params, label,
                          _given=given):
                    prompt = build_prompt(evidence)
                    seen["prompt"] = prompt
                    return _given

                run_main(tmp, ["--speaker", "ALICE"], engine=engine, reply=reply)
                selected = "Keep the gate shut until I return."
                self.assertEqual(engine.texts, [selected])
                self.assertIn("1. Bring the second lantern before the wind rises.", seen["prompt"])
                self.assertIn("2. Keep the gate shut until I return.", seen["prompt"])
                saved = json.loads(Path(tmp, "voice_config.json").read_text())["ALICE"]
                self.assertEqual(saved["ref_text"], selected)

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

    def test_default_prompts_request_numbered_ref_choice(self):
        self.assertIn("{ref_candidates}", personas.PERSONA_USER_PROMPT)
        self.assertIn("ref_choice", personas.PERSONA_USER_PROMPT)
        self.assertIn("ref_choice", personas.PERSONA_ADVANCED_PROMPT)
        self.assertIn("ref_choice", personas._compile_character_prompt({"name": "ALICE"}))

    def test_basic_generation_keeps_exact_joined_candidate_text(self):
        script = [{"speaker": "ALICE", "text": "Okay"},
                  {"speaker": "ALICE", "text": "Bring the second lantern before the wind rises."}]
        joined = "Okay Bring the second lantern before the wind rises."
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "annotated_script.json").write_text(json.dumps(script))
            Path(tmp, "voice_config.json").write_text("{}")
            engine = FakeEngine(tmp)
            run_main(tmp, ["--speaker", "ALICE"], engine=engine,
                     reply=lambda *args, **kwargs: {"description": "Bright voice.", "ref_text": joined})
            self.assertEqual(engine.texts, [joined])
            saved = json.loads(Path(tmp, "voice_config.json").read_text())["ALICE"]
            self.assertEqual(saved["ref_text"], joined)

    def test_basic_generation_uses_clean_narration_when_dialogue_is_too_short(self):
        narration = "The quiet road curved through the valley before sunrise."
        script = [{"speaker": "NARRATOR", "text": narration},
                  {"speaker": "ALICE", "text": "Hi."}]
        seen = {}

        def reply(client, model, system, build_prompt, evidence, params, label):
            seen["prompt"] = build_prompt(evidence)
            return {"description": "Bright voice.", "ref_choice": 1}

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "annotated_script.json").write_text(json.dumps(script))
            Path(tmp, "voice_config.json").write_text("{}")
            engine = FakeEngine(tmp)
            run_main(tmp, ["--speaker", "ALICE"], engine=engine, reply=reply)
            self.assertIn("1. " + narration, seen["prompt"])
            self.assertEqual(engine.texts, [narration])

    def compile(self, sample_lines, reply, narration_lines=None):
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
                    None, None, preview_saver=preview, narration_lines=narration_lines)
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
        self.assertEqual(validation.join_reference_lines("First sentence.", "Second sentence."),
                         "First sentence. Second sentence.")
        candidates = validation.get_ref_choice_candidates(["我们明天早上出发。", "记得带上雨伞。"], 5, 50)
        self.assertIn("我们明天早上出发。记得带上雨伞。", candidates)

    def test_pick_ref_text_uses_joined_short_lines(self):
        self.assertEqual(personas.pick_ref_text(["Yes.", "No.", "Wait here."]),
                         "Yes. No. Wait here.")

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
                "Привет hello friend.", "Hello 世界.", "Alpha βeta."]
        clean = ["The lantern burns quietly.", "Привет, друг.", "Café au lait.",
                 "日本語の文章です。"]
        for text in hard:
            with self.subTest(text=text):
                self.assertTrue(validation.is_hard_to_hear(text))
                self.assertIs(validation._hard_to_hear, validation.is_hard_to_hear)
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


if __name__ == "__main__":
    unittest.main()
