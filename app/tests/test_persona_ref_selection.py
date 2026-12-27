"""Known-answer controls for indexed persona reference selection."""

import functools
import json
import re
import sys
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

    def test_basic_generation_keeps_the_second_passage_cut_at_two_spaces(self):
        selected = "Bring the  other lantern"
        high = len(selected) + 2
        lines = ["Keep the gate shut.", selected + "  afterwards"]
        script = [{"speaker": "ALICE", "text": line} for line in lines]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "annotated_script.json").write_text(json.dumps(script))
            Path(tmp, "voice_config.json").write_text("{}")
            engine = FakeEngine(tmp)
            run_main(tmp, ["--speaker", "ALICE"], engine=engine,
                     config={"tts": {"design_text_max_chars": high}},
                     reply=lambda *args, **kwargs: {"description": "Bright voice.", "ref_choice": 2})
            self.assertEqual([selected], engine.texts)
            saved = json.loads(Path(tmp, "voice_config.json").read_text())["ALICE"]
            self.assertEqual(selected, saved["ref_text"])
        self.assertEqual(selected, validation.get_ref_choice_candidates(lines, max_chars=high)[1])
        self.assertEqual(selected, validation.get_design_text_candidates(lines, max_chars=high)[1])

    def test_basic_generation_needs_a_whole_reference_unless_recovering(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = [{"speaker": "ALICE", "text": word} for word in ("12.5", "hello", "1234567890")]
            saved = {"ALICE": {"description": "Calm voice.", "ref_text": "Saved line."}}
            book, voices = Path(tmp, "annotated_script.json"), Path(tmp, "voice_config.json")
            book.write_text(json.dumps(script))
            voices.write_text(json.dumps(saved))
            engine = FakeEngine(tmp)
            config = {"tts": {"design_text_max_chars": 3}}
            reply = Mock(return_value={"description": "Bright voice.", "ref_text": "Invented."})
            args = ["--speaker", "ALICE"]
            with self.assertRaisesRegex(RuntimeError, "ALICE"):
                run_main(tmp, args, engine=engine, config=config, reply=reply)
            reply.assert_not_called()
            self.assertEqual([], engine.texts)
            self.assertEqual(saved, json.loads(voices.read_text()))

            run_main(tmp, [*args, "--recovered-speaker", "ALICE"], engine=engine, config=config)
            self.assertEqual(["Saved line."], engine.texts)
            book.write_text(json.dumps(script + [{"speaker": "ALICE", "text": "Go!"}]))
            run_main(tmp, args, engine=engine, config=config, reply=reply)
            self.assertEqual(["Saved line.", "Go!"], engine.texts)

    def test_automatic_literal_reference_obeys_the_spoken_limit(self):
        for advanced in ([], ["--advanced"]):
            for minimum, count, expected_count in ((12, 216, 125), (200, 216, 200), (12, 90, 90)):
                with self.subTest(advanced=advanced, minimum=minimum, count=count), \
                     tempfile.TemporaryDirectory() as tmp:
                    line = "灯" * count + "。"
                    expected = line if count == expected_count else "灯" * expected_count
                    book, voices = Path(tmp, "annotated_script.json"), Path(tmp, "voice_config.json")
                    book.write_text(json.dumps([{"speaker": "ALICE", "text": line}]))
                    voices.write_text("{}")
                    engine = FakeEngine(tmp)
                    with patch.object(personas, "_discover_batch_characters", return_value=[]):
                        run_main(tmp, ["--speaker", "ALICE", *advanced], engine=engine,
                                 config={"tts": {"design_text_min_chars": minimum}},
                                 reply=Mock(return_value={"description": "Calm voice.", "ref_text": line}))
                    saved = json.loads(voices.read_text())["ALICE"]["ref_text"]
                    self.assertEqual(([expected], expected), (engine.texts, saved))
                    self.assertEqual([line], validation.get_selectable_design_texts([line]))
                    if count > expected_count:
                        # A numbered fallback could mask a shorter literal candidate.
                        self.assertEqual([expected], validation.get_design_text_candidates(
                            [line], minimum, spoken_limit=True))

    def test_numbered_preview_and_saved_reference_keep_forms_whole_at_the_cut(self):
        prefix = "灯" * 124
        cases = [
            ("1000%", 500, prefix),
            ("１０００％", 500, prefix),
            ("1000\u202f%", 500, prefix),
            ("1000 %", 500, prefix),
            ("12:34", 500, prefix),
            ("12/26", 500, prefix),
            ("3/4", 126, prefix),
            ("US$1000", 127, prefix),
            ("HK$1000", 500, prefix),
            ("אבגד״ה", 500, prefix),
            ("€1\u2008234,56", 500, prefix),
            ("٫٥٩٠٠", 500, prefix),
            ("€\u00a01234", 500, prefix),
            ("well﹣known", 500, prefix),
            ("col·laborar", 500, prefix),
            ("abcｶﾞ", 500, prefix + "abc"),
            ("100%", 500, prefix + "100%"),
            ("100$", 500, prefix + "100$"),
            ("100% 1234", 500, prefix + "100%"),
            ("100€ 1234", 500, prefix + "100€"),
            ("か\u3099", 125, prefix),
            ("か\u3099", 126, prefix + "か\u3099"),
            ("각", 126, prefix),
            ("abc✈\ufe0f", 500, prefix + "abc"),
            ("ab👩\u200d🚀", 500, prefix + "ab"),
        ]
        for token, limit, expected in cases:
            with self.subTest(token=token, limit=limit), tempfile.TemporaryDirectory() as tmp:
                line = prefix + token + "到了。" + "x" * 300
                book, voices = Path(tmp, "annotated_script.json"), Path(tmp, "voice_config.json")
                book.write_text(json.dumps([{"speaker": "ALICE", "text": line}]))
                voices.write_text("{}")
                engine = FakeEngine(tmp)
                run_main(tmp, ["--speaker", "ALICE"], engine=engine,
                         config={"tts": {"design_text_max_chars": limit}},
                         reply=lambda *args, **kwargs: {"description": "Calm voice.", "ref_choice": 1})
                saved = json.loads(voices.read_text())["ALICE"]["ref_text"]
                self.assertEqual(([expected], expected), (engine.texts, saved))

    def test_extended_boundaries_keep_preview_and_saved_text_in_sync(self):
        prefix = "灯" * 124
        cases = (
            ('אב"גד', 500, prefix),
            ('אב\u05b0"גד', 500, prefix),
            ("S:t", 126, prefix),
            ("col\u0387laborar", 500, prefix),
            ("🇸🇪🇩🇰", 127, prefix + "🇸🇪"),
            ("abc🇸🇪", 500, prefix + "abc"),
            ("🏴\U000e0067\U000e0062\U000e0077\U000e006c\U000e0073\U000e007f", 127, prefix),
            ("ᄀ가", 125, prefix),
            ("€1 000,50", 500, prefix),
            ("(1,200)", 500, prefix),
            ("$(1 200.50)", 500, prefix),
            ("1 000 €", 500, prefix),
            ("1 000,50", 500, prefix),
            ("1.2e−3", 500, prefix),
            ("1.2E+3", 500, prefix),
            ("1.2e-3", 500, prefix),
        )
        for token, limit, expected in cases:
            with self.subTest(token=token), tempfile.TemporaryDirectory() as tmp:
                line = prefix + token + "到了。" + "x" * 300
                Path(tmp, "annotated_script.json").write_text(json.dumps([{"speaker": "ALICE", "text": line}]))
                voices = Path(tmp, "voice_config.json")
                voices.write_text("{}")
                engine = FakeEngine(tmp)
                run_main(tmp, ["--speaker", "ALICE"], engine=engine,
                         config={"tts": {"design_text_max_chars": limit}},
                         reply=lambda *args, **kwargs: {"description": "Calm voice.", "ref_choice": 1})
                self.assertEqual([expected], engine.texts)
                self.assertEqual(expected, json.loads(voices.read_text())["ALICE"]["ref_text"])

    def test_numbered_preview_and_save_drop_unfinished_amounts_and_hebrew_words(self):
        prefix = "灯" * 124
        cases = (("(.25)", 500), ("(-1.2e−3)", 500), ("( $ 1,200.00 )", 500),
                 ("1 000 %", 500), ("1 000\u202f000,50 €", 500), ("3⁄4", 126),
                 ('אָב"שׁם', 500), ("（＄－１．５）", 130), ("1 000 kg", 500), ("12 °C", 128),
                 ("1 000e−3", 500), ('שְׁ"אבגד', 500), ("ﬂ\u200e’ower", 500))
        for token, limit in cases:
            with self.subTest(token=token), tempfile.TemporaryDirectory() as tmp:
                line = prefix + token + "到了。" + "x" * 300
                Path(tmp, "annotated_script.json").write_text(json.dumps([{"speaker": "ALICE", "text": line}]))
                voices = Path(tmp, "voice_config.json")
                voices.write_text("{}")
                engine = FakeEngine(tmp)
                run_main(tmp, ["--speaker", "ALICE"], engine=engine,
                         config={"tts": {"design_text_max_chars": limit}},
                         reply=lambda *args, **kwargs: {"description": "Calm voice.", "ref_choice": 1})
                self.assertEqual([prefix], engine.texts)
                self.assertEqual(prefix, json.loads(voices.read_text())["ALICE"]["ref_text"])

    def test_automatic_references_keep_mixed_stops_and_possessive_names_whole(self):
        long_quote = '"Then, ' + "keep the lantern burning while I check the empty rooms. " * 5
        long_quote += 'We can leave when I return."'
        for prefix, tail, expected in (
            ("Wait. I interviewed Dr. A.", " He’s missing deputy at the station.", "Wait."),
            ("Wait. I visited Dr. A.", " He’s training center this morning.", "Wait."),
            ("Wait. I met Dr. A.", " He’s waiting for us outside.", "Wait. I met Dr. A."),
            ("Wait. I met Dr. A.", " He's training the new pilots.", "Wait. I met Dr. A."),
            ("Wait. Press A.", long_quote, "Wait. Press A."),
            ("灯亮了。「走吧！？?」", "3分钟后见。", "灯亮了。「走吧！？?」"),
            ("灯亮了。「走吧！？?", "」3分钟后见。", "灯亮了。"),
            ("انتبه. «هل أنت جاهز؟!", "» سنذهب الآن.", "انتبه."),
            ("灯亮了。看https://example.com，然后走吧!", "3分钟后见。", "灯亮了。看https://example.com，然后走吧!"),
            ("灯亮了。看（https://example.com）走吧!", "3分钟后见。", "灯亮了。看（https://example.com）走吧!"),
            ("灯亮了。看https://example.com?", "参数=你好", "灯亮了。"),
            ("灯亮了。看https://example.com/Item_(book)/read?", "参数=你好。", "灯亮了。"),
            ("灯亮了。看https://example.com/O'Connor/read?", "参数=你好。", "灯亮了。"),
            ("灯亮了。看https://example.com/O'康纳/read?", "语言=中文。", "灯亮了。"),
            ("灯亮了。看'https://example.com/O'康纳?", "语言=中文'。", "灯亮了。"),
            ("灯亮了。看https://example.com/path'再选A!", "3分钟后见。",
             "灯亮了。看https://example.com/path'再选A!"),
            ("灯亮了。看https://[2001:db8::1]/read?", "参数=你好。", "灯亮了。"),
            ("灯亮了。看www.example.com/(read?", "参数=" + "a" * 300 + ")。", "灯亮了。"),
            ("灯亮了。看(https://example.com/Item_(book))再选A!", "3分钟后见。",
             "灯亮了。看(https://example.com/Item_(book))再选A!"),
            ("灯亮了。看'https://example.com'再选A!", "3分钟后见。",
             "灯亮了。看'https://example.com'再选A!"),
            ("灯亮了。「走吧‼️?」", "3分钟后见。", "灯亮了。「走吧‼️?」"),
            ("灯亮了。「走吧‼️", "?」3分钟后见。", "灯亮了。"),
            ('Wait. She asked "Ready?"', "🙂 Then we left.", 'Wait. She asked "Ready?"'),
            ('Wait. She asked "Ready?"', "1️⃣ Then we left.", 'Wait. She asked "Ready?"'),
            ('Wait. She asked "Ready?"', "#️⃣ Then we left.", 'Wait. She asked "Ready?"'),
            ("Wait. Are you ready?", "🙂 Then we left.", "Wait. Are you ready?"),
            ("Wait. Go now!", "⟶ Then we left.", "Wait. Go now!"),
            ('Wait. Check "X?"', "1 or 2 times.", "Wait."),
            ("Wait. Type X?", "+Y on the next line.", "Wait."),
            ('Wait. She said "Done."', "🙂 Then we left.", 'Wait. She said "Done."'),
            ('Wait. She said "Maybe…"', "→ Then we left.", 'Wait. She said "Maybe…"'),
            ("Περίμενε. Είσαι έτοιμος;", " Πάμε τώρα.", "Περίμενε. Είσαι έτοιμος;"),
            ("Περίμενε. Κοστίζει 20;", " Πάμε τώρα.", "Περίμενε. Κοστίζει 20;"),
            ("Περίμενε. Είναι η πύλη B2;", " Πάμε τώρα.", "Περίμενε. Είναι η πύλη B2;"),
            ("Περίμενε. Βάλε 1;", "2 σε κάθε σειρά.", "Περίμενε."),
            ("Wait. Read the word λόγος;", " then leave.", "Wait."),
            ("Wait. Keep the lamp lit;", " then leave.", "Wait."),
            ("Wait. Play «πάμε τώρα αμέσως»;", " then leave.", "Wait."),
            ("Wait. She said “έλα εδώ τώρα”;", " then we left.", "Wait."),
            ("Wait. Call me (έλα εδώ τώρα);", " then leave.", "Wait."),
            ("Περίμενε. Θέλεις «coffee with warm milk»;", " Πάμε τώρα.",
             "Περίμενε. Θέλεις «coffee with warm milk»;"),
            ("Wait. He asked («Θα έρθεις;»)", " Then the door opened.", "Wait. He asked («Θα έρθεις;»)"),
            ("Wait. Πρωινή βάρδια: Bring snacks;", " we leave soon.", "Wait."),
            ("Περίμενε. Είναι για την A. B. Smith;", " Πάμε τώρα.", "Περίμενε. Είναι για την A. B. Smith;"),
            ("Стой. Подойди к проф.", " Иванову сегодня.", "Стой."),
            ("灯亮了。看https://example.test/O'康纳'Data/read?", "语言=中文。", "灯亮了。"),
            ("灯亮了。看https://example.test/O'康纳?", "中文。", "灯亮了。"),
            ("灯亮了。看https://example.test/O'康纳(book)/read?", "语言=中文。", "灯亮了。"),
            ("灯亮了。看https://example.test?q=O'康纳?", "language=ja。", "灯亮了。"),
            ("Warte. Spiel „πάμε τώρα αμέσως“;", " dann gehen wir.", "Warte."),
            ("Wait. Read «(έλα εδώ τώρα»;", " then leave.", "Wait."),
            ("Περίμενε. Θέλεις „coffee with warm milk“;", " Πάμε τώρα.",
             "Περίμενε. Θέλεις „coffee with warm milk“;"),
            ("Περίμενε. Θέλεις ‘the dogs’ warm winter coats’;", " Πάμε τώρα.",
             "Περίμενε. Θέλεις ‘the dogs’ warm winter coats’;"),
            ("Περίμενε. Θέλεις (‘the dogs’ warm winter coats’);", " Πάμε τώρα.",
             "Περίμενε. Θέλεις (‘the dogs’ warm winter coats’);"),
            ("Περίμενε. Θα μιλήσεις στον κ. Smith;", " Πάμε τώρα.",
             "Περίμενε. Θα μιλήσεις στον κ. Smith;"),
            ("Стой. Спроси у доц.", " Иванова сегодня.", "Стой."),
            ("Стой. Он давно уже проф.", " Потом поговорим.", "Стой. Он давно уже проф."),
            ("灯亮了。看https://example.test/O'東京?", "2026 then wait。", "灯亮了。"),
            ("灯亮了。看www.example.test?q=O'東京?", "2026。", "灯亮了。"),
            ("灯亮了。看www.example.test?q=O'東京?", "2026&lang=ja。", "灯亮了。"),
            ("灯亮了。看https://example.test/path'再选A/B?", " 3分钟后见。",
             "灯亮了。看https://example.test/path'再选A/B?"),
            ("灯亮了。看'https://example.test/path'再选A/B?", " 3分钟后见。",
             "灯亮了。看'https://example.test/path'再选A/B?"),
            ("灯亮了。看'https://example.test/read'再选(A)?", "3/4到达。",
             "灯亮了。看'https://example.test/read'再选(A)?"),
            ("灯亮了。看'https://example.test/read'再选「A」?", "3/4到达。",
             "灯亮了。看'https://example.test/read'再选「A」?"),
            ("Wait. She asked „ Θέλεις καφέ; “", " Then we left.", "Wait. She asked „ Θέλεις καφέ; “"),
            ("Wait. She asked „Θέλεις “coffee with warm milk”;“", " Then we left.",
             "Wait. She asked „Θέλεις “coffee with warm milk”;“"),
            ("Wait. She asked „Θέλεις (“coffee”);“", " Then we left.", "Wait. She asked „Θέλεις (“coffee”);“"),
            ("Wait. She asked ( Θέλεις καφέ; )", " Then we left.", "Wait. She asked ( Θέλεις καφέ; )"),
            ("Wait. She asked « Θέλεις καφέ; »", " Then we left.", "Wait. She asked « Θέλεις καφέ; »"),
            ("Стой. Спроси у проф.", " Там о проекте.", "Стой."),
            ("Стой. Он уже доц.", " Сегодня он выступает.", "Стой. Он уже доц."),
            ("Стой. Он — проф.", " Сегодня он выступает.", "Стой. Он — проф."),
            ("Стой. Она уже акад.", " Мария тоже преподаёт.", "Стой. Она уже акад."),
            ("Стой. Она уже проф.", " Почему он ещё доц.?", "Стой. Она уже проф."),
            ("灯亮了。打开https://example.test/D'東京?", "2026?lang=ja。", "灯亮了。"),
            ("灯亮了。打开https://example.test/D'東京?", "2026-04。", "灯亮了。"),
            ("灯亮了。打开https://example.test/D'東京?", "2026/04。", "灯亮了。"),
            ("灯亮了。打开https://example.test/D'東京?", "2026?语言=中文。", "灯亮了。"),
            ("灯亮了。看'https://example.test/read'再选（ A ）!", "3/4到达。",
             "灯亮了。看'https://example.test/read'再选（ A ）!"),
            ("Wait. Choose ( A )!", "3/4 complete.", "Wait."),
            ("等等。她问 „ Θέλεις καφέ; “", "然后走吧。", "等等。她问 „ Θέλεις καφέ; “"),
            ("Стой. Он уже доц.", " Завтра он выступает.", "Стой. Он уже доц."),
            ("Стой. Павел стал проф.", " Завтра он выступает.", "Стой. Павел стал проф."),
            ("Стой. Ольга — доц.", " Мария тоже преподаёт.", "Стой. Ольга — доц."),
            ("Стой. На встрече был проф.", " Там из Москвы.", "Стой."),
            ("Стой. Следующий — доц.", " Там из Казани.", "Стой."),
            ("灯亮了。打开https://example.test/D'東京?", "2026-04?语言.代码=中文。", "灯亮了。"),
            ("灯亮了。打开https://example.test/D'東京?", "2026?%E8%AF%AD=zh。", "灯亮了。"),
            ("灯亮了。打开www.example.test?q=D'東京?", "18:20??cafe\u0301=oui。", "灯亮了。"),
            ("灯亮了。再选（ A ） ?", "3/4到达。", "灯亮了。再选（ A ） ?"),
            ("灯亮了。再选（ ）!", "3/4到达。", "灯亮了。再选（ ）!"),
            ("灯亮了。再选［（ ）］!", "3/4到达。", "灯亮了。再选［（ ）］!"),
            ("灯亮了。现在出发🚀?", "3秒后走。", "灯亮了。现在出发🚀?"),
            ("灯亮了。现在出发🧑🏽‍🚀!", "3秒后走。", "灯亮了。现在出发🧑🏽‍🚀!"),
            ("Wait. Choose A🧑🏽‍🚀?", "3/4 complete.", "Wait."),
            ("灯亮了。现在出发🏳️‍🌈?", "3秒后走。", "灯亮了。现在出发🏳️‍🌈?"),
            ("Wait. Ready?", "*Then* go.", "Wait. Ready?"),
            ("Wait. Read («Πού πας;»);", " then go.", "Wait."),
            ('Wait. Read ("Where?"),', " then go.", "Wait."),
            ('Wait. Read ("Stop!"):', " next.", "Wait."),
            ("Περίμενε. Θέλεις «Πού πας;»;", " Πάμε τώρα.", "Περίμενε. Θέλεις «Πού πας;»;"),
            ("Стой. Наш сосед стал доц.", " Завтра он выступает.", "Стой. Наш сосед стал доц."),
            ("Стой. Борис стал доц.", " Завтра лекция.", "Стой. Борис стал доц."),
            ("Стой. Эта соседка стала доц.", " Скоро экзамен.", "Стой. Эта соседка стала доц."),
            ("Стой. Моя сестра — проф.", " Там конференция.", "Стой. Моя сестра — проф."),
            ("Стой. В аудитории — проф.", " Там ведёт семинар.", "Стой."),
            ("灯亮了。打开https://example.test/D'東京?", "2/lang=ja。", "灯亮了。"),
            ("灯亮了。打开https://[::1]:8080/D'東京?", "3?4#5。", "灯亮了。"),
            ("灯亮了。打开https://example.test/D'東京?", "2/a?b:c@d+e~f=%3F。", "灯亮了。"),
            ("灯亮了。看'https://example.test/read'再选A?", "3?4分钟后见。",
             "灯亮了。看'https://example.test/read'再选A?"),
            ("Wait. Press A.", " He's " + " " * 270 + "waiting for us.", "Wait. Press A."),
            ("Wait. I met Dr. A.", " He’s missing " + " " * 270 + "deputy.", "Wait."),
            ("灯亮了。先选A…", "3分钟后见。", "灯亮了。先选A…"),
            ("灯亮了。设为3．", "5再出发。", "灯亮了。"),
        ):
            count, extra = divmod(499 - validation.get_spoken_length(prefix), 4)
            padding = "灯" * count + "x" * extra + " "
            self.assertEqual(500, validation.get_spoken_length(padding + prefix))
            for lead, cap in (("", len(prefix)), (padding, 500)):
                for advanced in ([], ["--advanced"]):
                    for choice in ({"ref_choice": 1}, {"ref_text": lead + expected}):
                        with self.subTest(text=prefix, cap=cap, advanced=advanced, choice=choice), \
                             tempfile.TemporaryDirectory() as tmp:
                            book = Path(tmp, "annotated_script.json")
                            voices = Path(tmp, "voice_config.json")
                            line = lead + prefix + tail
                            book.write_text(json.dumps([{"speaker": "ALICE", "text": line}]))
                            voices.write_text("{}")
                            engine = FakeEngine(tmp)
                            reply = Mock(return_value={"description": "Calm voice.", **choice})
                            with patch.object(personas, "_discover_batch_characters", return_value=[]):
                                run_main(tmp, ["--speaker", "ALICE", *advanced], engine=engine,
                                         config={"tts": {"design_text_max_chars": cap}}, reply=reply)
                            self.assertEqual([lead + expected], engine.texts)
                            self.assertEqual(lead + expected, json.loads(voices.read_text())["ALICE"]["ref_text"])

    def test_numbered_and_literal_references_keep_complete_words_before_terminal_periods(self):
        cases = (
            ("灯" * 124 + "3.14", ". Then wait."),
            ("O’Connor", ". Then wait."),
            ("I spoke to Dr. A.", " Then we left."),
            ("I asked Mr. J.”", " Then we left."),
            ("Wait. I spoke to Dr. A.", " Then, we left."),
            ("Wait. I spoke to Dr. A.", " He'll call back."),
            ("Wait. I spoke to Dr. A.", " “Then we left,” I said."),
            ("Wait. I spoke to Dr. A.", " Then?"),
            ("Wait. I live in the U.S.", " Then, I travel."),
            ("待って。もう行くよ!", "「早く！」"),
            ("灯亮了。走吧!", "我等你。"),
            ("불이 켜졌다. 가자!", "“빨리 와!”"),
            ("I left the U.S.", " She followed."),
            ("Pay €1 000,50", ". Then wait."),
            ("Bring 12 kg,", " then wait."),
            ("I packed ink, etc.", " Then we left."),
        )
        limits = [(expected, tail, len(expected)) for expected, tail in cases]
        for whole, tail in (
            ("Wait. I spoke to Dr. A.", " “She’s the next speaker.”"),
            ("Wait. I met Dr. J.", " „Heʼs ready.“"),
            ("Wait. Press A.", " (It’s time to start.)"),
            ("Wait. Press A.", " If, after the beep, it still blinks, call me."),
            ("Wait. Press A.", " 2 seconds later, the light turns green."),
            ("Wait. Press A.", '"Then wait."'),
            ("Espera. Pulsa A.", " ¿Ya estás lista?"),
            ("灯亮了。请按A.", "现在可以出发了。"),
            ("灯亮了。走吧!", "3分钟后见。"),
            ("灯亮了。就按3!", "我等你。"),
            ("灯亮了。走吧!", "OK，我们出发。"),
            ("灯亮了。走吧!”", "3分钟后见。"),
            ("灯亮了。走吧…", "3分钟后见。"),
            ("انتبه. هل أنت جاهز؟", " سنذهب الآن."),
            ("रुको। चलो।", " हम तैयार हैं।"),
        ):
            count, extra = divmod(499 - validation.get_spoken_length(whole), 4)
            padded = "灯" * count + "x" * extra + " " + whole
            self.assertEqual(500, validation.get_spoken_length(padded))
            limits.extend(((whole, tail, len(whole)), (padded, tail, 500)))
        limits.extend((
            ("灯" * 119 + "xWait. I spoke to Dr. A.", " Then, we left.", 500),
            ("灯" * 122 + "xx。走吧!", "我等你。", 500),
            ("Hold", ' ["a very long word"]', 7),
            ("灯" * 124, " ‘some more words’", 500),
        ))
        for expected, tail, cap in limits:
            for advanced in ([], ["--advanced"]):
                for choice in ({"ref_choice": 1}, {"ref_text": expected}):
                    with self.subTest(text=expected, advanced=advanced, choice=choice), \
                         tempfile.TemporaryDirectory() as tmp:
                        book = Path(tmp, "annotated_script.json")
                        voices = Path(tmp, "voice_config.json")
                        book.write_text(json.dumps([{"speaker": "ALICE", "text": expected + tail}]))
                        voices.write_text("{}")
                        engine = FakeEngine(tmp)
                        with patch.object(personas, "_discover_batch_characters", return_value=[]):
                            run_main(tmp, ["--speaker", "ALICE", *advanced], engine=engine,
                                     config={"tts": {"design_text_max_chars": cap}},
                                     reply=Mock(return_value={"description": "Calm voice.", **choice}))
                        self.assertEqual([expected], engine.texts)
                        self.assertEqual(expected, json.loads(voices.read_text())["ALICE"]["ref_text"])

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
            for advanced in ([], ["--advanced"]):
                with self.subTest(speaker=speaker, advanced=advanced), tempfile.TemporaryDirectory() as tmp:
                    Path(tmp, "annotated_script.json").write_text(json.dumps(script))
                    Path(tmp, "voice_config.json").write_text("{}")
                    engine = FakeEngine(tmp)
                    with patch.object(personas, "_discover_batch_characters", return_value=[]):
                        run_main(tmp, ["--speaker", speaker, *advanced], engine=engine, config=config,
                                 reply=lambda *args, **kwargs: (
                                     {"description": "Bright voice.", "ref_choice": 1}))
                    self.assertEqual(engine.texts, [expected])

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
            self.assertIn("Character lines:\nHi.\n", seen["prompt"])
            self.assertEqual(engine.texts, [narration])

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
        # Each sentence costs 29 units. Exactly 17 fit in the 500-unit budget.
        candidates = validation.get_ref_choice_candidates([speech])
        self.assertEqual(["灯笼在门边亮着。" * 17], candidates)
        self.assertLessEqual(validation.get_spoken_length(candidates[0]), validation.DESIGN_TEXT_MAX_CHARS)
        # Two 60-character lines would speak past the target, so they stay apart.
        apart = ["灯笼在门边亮着呀，" * 6 + "快来看看。", "今晚别出门好不好，" * 6 + "听话好吗。"]
        self.assertCountEqual(apart, validation.get_ref_choice_candidates(apart))
        # The user's own range still counts plain characters.
        long_range = validation.get_ref_choice_candidates(books["Chinese"], 120, 500)
        self.assertEqual(12, len(long_range))
        self.assertTrue(all(120 <= len(text) <= 140 for text in long_range), [len(text) for text in long_range])
        self.assertGreaterEqual(len(validation.get_ref_choice_candidates([speech], 200, 500)[0]), 192)

    def test_long_passages_end_at_the_last_sentence_inside_both_limits(self):
        english = "The lantern burns by the gate. "
        chinese = "灯笼在门边亮着。"
        for line, expected in ((english * 40, (english * 16).rstrip()),
                               (chinese * 25 + "……" * 80 + "。", chinese * 17),
                               ("a" * 200 + "。" + "灯" * 299, "a" * 200 + "。")):
            with self.subTest(expected=expected):
                self.assertEqual([expected], validation.get_ref_choice_candidates([line]))

    def test_spoken_cut_checks_for_continuation_after_a_period(self):
        sentence = "灯" * 121 + " Hi."
        partial = sentence + " Walk to "
        for suffix in ("12.5 miles away。", "Mr.Smith for help。"):
            with self.subTest(suffix=suffix):
                self.assertEqual([sentence], validation.get_ref_choice_candidates([partial + suffix]))
        complete = sentence + " Walk to us."
        self.assertEqual(500, validation.get_spoken_length(complete))
        self.assertEqual([complete], validation.get_ref_choice_candidates([complete + " Wait。"]))

    def test_character_cut_checks_for_continuation_after_a_period(self):
        for fragment, continuation in (("12.", "5 miles."), ("Mr.", "Smith called.")):
            with self.subTest(fragment=fragment):
                prefix = "Wait. Next is " + fragment
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    prefix + continuation, len(prefix), latest_boundary=True))
                first = "Next is " + fragment
                self.assertEqual("Next is", validation.get_bounded_sample(first + continuation, len(first)))

    def test_no_space_fallback_does_not_keep_a_partial_number_or_name(self):
        prefix = "灯" * 124 + "，"
        for token in ("12.5", "Mr.Smith", "1234567890", "hello", "Привет", "κόσμος"):
            with self.subTest(token=token):
                self.assertEqual([prefix], validation.get_ref_choice_candidates([prefix + token]))
                self.assertEqual("Wait", validation.get_bounded_sample("Wait\t" + token, 8))
                self.assertEqual([], validation.get_reference_samples({"sample_lines": [token]}, 3))
                self.assertEqual([], validation.get_design_text_candidates([token], 1, 3))
                self.assertEqual([token], validation.get_design_text_candidates([token], 1, len(token)))

    def test_spoken_cut_keeps_only_the_prefix_before_a_partial_dotted_token(self):
        prefix = "灯" * 124
        self.assertEqual(496, validation.get_spoken_length(prefix))
        for suffix in ("12.59公里。", "Mr.Smith到了。", "U.S.A.到了。", "hello到了。", "1234567890到了。"):
            with self.subTest(suffix=suffix):
                for tail in ("", "x" * 300):
                    self.assertEqual([prefix], validation.get_ref_choice_candidates([prefix + suffix + tail]))
        complete = prefix + "cafe\u0301"
        self.assertEqual([complete], validation.get_ref_choice_candidates([complete + "到了。"]))

    def test_abbreviations_and_continuing_ellipses_do_not_end_a_sentence(self):
        for partial, following in (("Raise the U.S.A.", "flag."), ("Ask Mr.", "Smith for it."),
                                   ("I think...", "we should leave.")):
            with self.subTest(partial=partial):
                prefix = "Wait. " + partial
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    prefix + " " + following, len(prefix), latest_boundary=True))
        for end in ("He was in the U.S.A.", "He paused..."):
            prefix = "Wait. " + end
            self.assertEqual(prefix, validation.get_bounded_sample(
                prefix + " He left.", len(prefix), latest_boundary=True))
        prefix = "Wait. Ask Mr. Smith for it."
        line = prefix + " " * 300 + "Then go."
        self.assertEqual(["Wait."], validation.get_reference_samples(
            {"sample_lines": [line]}, len(prefix)))
        self.assertEqual([prefix], validation.get_design_text_candidates([line], 1, len(prefix)))

    def test_ellipsis_checks_the_next_word_across_the_whole_gap(self):
        for ending in ("...", "…", '...")', "…”"):
            prefix = "Wait. I think" + ending
            for gap in (" ", " " * 300, "\t\n\u2003" * 200):
                for following, expected in (("we should leave.", "Wait."), ("Then she left.", prefix)):
                    with self.subTest(ending=ending, gap=len(gap), following=following):
                        self.assertEqual(expected, validation.get_bounded_sample(
                            prefix + gap + following, len(prefix), latest_boundary=True))

    def test_grouping_spaces_only_join_decimal_digits(self):
        for space in ("\u00a0", "\u2007", "\u2008", "\u2009", "\u202f"):
            with self.subTest(space=repr(space)):
                for left, right in (("Take", "care"), ("Take", "234"), ("123", "more")):
                    self.assertEqual(left, validation.get_bounded_sample(
                        left + space + right, len(left) + 2))
                self.assertEqual("Take good", validation.get_bounded_sample(
                    "Take good" + space + "care", len("Take good") + 1))
                amount = "€1" + space + "234,56"
                self.assertEqual(amount, validation.get_bounded_sample(
                    amount + " more", len(amount) + 2))
        self.assertEqual("123", validation.get_bounded_sample("123 456", 5))

    def test_amount_affixes_stay_with_their_number_at_every_cut(self):
        for space in ("", " ", "\u00a0", "\u2007", "\u2008", "\u2009", "\u202f"):
            for mark in "%٪％‰‱$€₹+-−＋﹣－":
                for amount in (mark + space + "1234", "1234" + space + mark):
                    with self.subTest(amount=amount):
                        line = "灯" + amount + "到了。"
                        for cut in range(2, 1 + len(amount)):
                            self.assertEqual("灯", validation.get_bounded_sample(line, cut), cut)
                        self.assertEqual("灯" + amount, validation.get_bounded_sample(line, 1 + len(amount)))
        for first in ("100%", "100€", "100 %", "100\u202f€"):
            line = first + " 1234"
            for limit in range(len(first), len(line)):
                with self.subTest(first=first, limit=limit):
                    self.assertEqual(first, validation.get_bounded_sample(line, limit))
        for amount in ("$1234", "−1234", "€1234", "US$1234", "−US$1234", "$−.59"):
            line = "灯100 " + amount
            for cut in range(4, len(line)):
                self.assertEqual("灯100", validation.get_bounded_sample(line, cut), (amount, cut))
        for prefix in ("Pay 100%", "Pay 100", "US$ 1000后", "100 %到"):
            self.assertEqual(prefix, validation.get_bounded_sample(prefix + " next", len(prefix)))

    def test_clause_dashes_and_non_numeric_separators_allow_a_break(self):
        for separator in "—–―/∶−":
            with self.subTest(separator=separator):
                self.assertEqual("word", validation.get_bounded_sample("word" + separator + "word", 4))
                self.assertEqual("word" + separator, validation.get_bounded_sample("word" + separator + "word", 6))
        self.assertEqual("We know", validation.get_bounded_sample("We know—she said", 7))
        for word in ("אב״גד", "אב׳גד", "well֊known", "part‿two", "col·laborar", "O’Neil", "OʼBrien"):
            for cut in range(1, len(word)):
                self.assertEqual("", validation.get_bounded_sample(word, cut), (word, cut))

    def test_reference_cuts_preserve_clusters_including_the_last_complete_one(self):
        for unit in ("か\u3099", "ｶﾞ", "ﾊﾟ", "각", "각", "灯\U000e0100", "✈\ufe0f",
                     "👨\u200d👩\u200d👧", "👩🏽\u200d🚀", "क\u093e", "a\u0308\u0301"):
            with self.subTest(unit=unit):
                for offset in range(1, len(unit)):
                    self.assertEqual("", validation.get_bounded_sample(unit, offset))
                    self.assertEqual("灯", validation.get_bounded_sample("灯" + unit + "到了。", 1 + offset))
                self.assertEqual("灯" + unit, validation.get_bounded_sample(
                    "灯" + unit + "到了。", 1 + len(unit)))
        for unit in ("✈\ufe0f", "ｶﾞ", "灯\U000e0100", "か\u3099", "灯。\ufe0f", "👩\u200d🚀"):
            self.assertEqual(unit, validation.get_bounded_sample(unit + "hello", len(unit) + 1))

    def test_midletter_and_hebrew_quotes_need_matching_letters(self):
        for mark in ":··՟״׳‧︓︰﹕：":
            for token in ("S" + mark + "t", "a\u0301" + mark + "\u200eb", "a\u200d" + mark + "b"):
                for cut in range(1, len(token)):
                    self.assertEqual("", validation.get_bounded_sample(token, cut), (token, cut))
        for token in ('אב"גד', 'אב\u05b0"\u05b1גד', 'אב\u200e"\u200dגד', "1.2e−3", "1.2E+3", "1.2e-3"):
            for cut in range(1, len(token)):
                self.assertEqual("", validation.get_bounded_sample(token, cut), (token, cut))
        for left, right in (("Hi", '"Bob'), ("א", '"b'), ("a", '"ב'), ("9", ":a"), ("a", ":9"),
                            ("灯", ":ab"), ("ab", ":灯"), ("ab", ":\u0301"), ("one", "+42"),
                            ("2e", "+x"), ("23x", "+5"), ("e", "+3"), ("ab", "\u0387\u200e")):
            self.assertEqual(left, validation.get_bounded_sample(left + right, len(left)), (left, right))
        self.assertEqual("", validation.get_bounded_sample("23+5", 2))
        self.assertEqual("灯:", validation.get_bounded_sample("灯:abc", 3))
        self.assertFalse(validation._is_reference_joiner('\u200e"ב', 1))
        self.assertFalse(validation._is_reference_joiner('א"\u0301', 1))

    def test_flag_pairs_reset_and_tag_sequences_stay_whole(self):
        self.assertEqual("灯", validation.get_bounded_sample("灯🇸🇪", 1))
        self.assertEqual("", validation.get_bounded_sample("灯🇸🇪", 0))
        for line, complete in (("🇸🇪🇩🇰🇧🇪", (0, 2, 4, 6)), ("🇦灯🇨🇦", (0, 1, 2, 4)),
                               ("🏴\U000e0067\U000e0062\U000e0077\U000e006c\U000e0073\U000e007f", (0, 7))):
            for cut in range(1, len(line) + 1):
                expected = line[:max(end for end in complete if end <= cut)]
                self.assertEqual(expected, validation.get_bounded_sample(line + "后", cut), (line, cut))
        self.assertEqual("🇸🇪", validation.get_bounded_sample("🇸🇪hello", 4))

    def test_prepend_and_indic_conjuncts_keep_source_offsets(self):
        self.assertEqual("", validation.get_bounded_sample("\u0600١", 1))
        for text, offsets in (("\u0600١x", {0, 2}), ("क्\u093cषx", {0, 4}), ("क्\u200cषx", {0, 3, 4}),
                              ("क्aषx", {0, 2, 3, 4}), ("a्षx", {0, 2, 3}), ("क्षषx", {0, 3, 4})):
            self.assertEqual(offsets, validation._get_reference_cluster_ends(text, len(text) - 1), text)

    def test_conjoining_jamo_use_syllable_boundaries_even_without_nfc_composition(self):
        # Modern, extended-A and extended-B forms, including each range endpoint.
        groups = {"L": "\u1100\u115f\ua960\ua97c", "V": "\u1160\u11a7\ud7b0\ud7c6",
                  "T": "\u11a8\u11ff\ud7cb\ud7fb", "LV": "가하", "LVT": "각힣"}
        joined = {"L": ("L", "V", "LV", "LVT"), "V": ("V", "T"), "LV": ("V", "T"),
                  "T": ("T",), "LVT": ("T",)}
        for first, left in groups.items():
            for second, right in groups.items():
                for a in left:
                    for b in right:
                        expected = "" if second in joined[first] else a
                        self.assertEqual(expected, validation.get_bounded_sample(a + b, 1), (first, second, a, b))
        for syllable in ("ᄀ가", "각", "ᄀ각ᆨ", "가ᅡᆨ"):
            for cut in range(1, len(syllable)):
                self.assertEqual("灯", validation.get_bounded_sample("灯" + syllable, 1 + cut))

    def test_currency_class_tracks_the_runtime_unicode_database(self):
        self.assertEqual("灯", validation.get_bounded_sample("灯₹1 000", 4))
        currency = re.compile(validation._SC_CLASS)
        expected = {c for c in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(c) == "Sc"}
        actual = {c for c in map(chr, range(sys.maxunicode + 1)) if currency.fullmatch(c)}
        self.assertEqual(expected, actual)

    def test_formatted_amounts_keep_space_groups_and_accounting_parentheses(self):
        for token in ("€1 000,50", "₹ 1 000", "US$1 000", "−1 000,50", "1 000 €", "1 000,50", "1 234 567.89",
                      "1 000,50€", "1 000\u202f€", "(1,200)", "$(1 200.50)", "HK$(1 200)", "(€1 200)",
                      "(-£12.50)", "(1 000 %)", "(1 000)€", "(1,200) %", "€1 000,50 %", "1 000.50 %",
                      "1 000,50\u00a0€"):
            with self.subTest(token=token):
                for cut in range(1, len(token)):
                    self.assertEqual("灯", validation.get_bounded_sample("灯" + token + "后", 1 + cut), cut)
                for tail in (" next", "后"):
                    self.assertEqual(token, validation.get_bounded_sample(token + tail, len(token)))
                if token.endswith(("%", "€")):
                    # Cover the suffix in the protected span even when the word fallback also protects it.
                    self.assertIsNotNone(validation._FORMATTED_AMOUNT.fullmatch(token))
        for left, right in (("123", " 456"), ("123", " 4567.89"), ("1", " 23 €"), ("123", " 456 $20"),
                            ("1234", " 567.89"), ("€1", " 0000")):
            self.assertEqual(left, validation.get_bounded_sample(left + right, len(left) + 2))
        for amount in ("1 000 €", "1 000.50%", "1 000,50\u00a0€"):
            self.assertEqual(amount, validation.get_bounded_sample(amount + "net", len(amount) + 1))

    def test_only_complete_amounts_or_hebrew_words_fit_inside_a_character_limit(self):
        forms = ("(.25)", "(-1.2e−3)", "( $ 1,200.00 )", "1 000 %", "3⁄4",
                 "€1 000\u202f000,50", "1 000\u202f000,50 €", 'אָב"שׁם')
        for form in forms:
            with self.subTest(form=form):
                line = "灯" + form + "后"
                for offset in range(1, len(form)):
                    self.assertEqual("灯", validation.get_bounded_sample(line, 1 + offset), offset)
                self.assertEqual("灯" + form, validation.get_bounded_sample(line, 1 + len(form)))
        for left, tail in (("123", " 456"), ("123", " 456 $20"),
                           ('"Wait"', "שׁם"), ('"灯"', "שׁם")):
            with self.subTest(left=left, tail=tail):
                self.assertEqual(left, validation.get_bounded_sample(left + tail, len(left) + 1))

    def test_reference_amounts_preserve_numeric_separators_and_units(self):
        forms = ("($-1.20)", "(+ $ .50)", "€ −1 000.00", "1 000e−3", "1 000.5e−3%", "（１，２００）",
                 "100℃", "100° C", "1 000 kg", "1 000 ㎏", "12 m²", "20 m/s", "5 °F", "١٬٢٣٤٫٥٪",
                 "١٢؉", "10 ‱", "１﹒５﹪", "1 000.50 USD", "(1:20)", "(3⁄4)", "€(12.3E-2)", "($ ,25)",
                 "(-.12e+13 %)", "＄（－１．５）", "15′", "5′6″", "EUR 12 345,67", "1 234,50 EUR",
                 "3.5 km/h", "5\u202fmm", "1\u0301/2", "3\u200e:4", "﹢1.5e﹣3", "1\u200e 234 kg",
                 "1 234\u200f %", "(\u200e12\u061c.14)", "1 000\u0301.23", "(1.23e\u200e−3)", "€\u200e1 000",
                 "1 000 ml", "12 kWh", "12 Ω", "１２ ｋｇ", "1 000 kg/m²", "20 000.05元", "1 000,-",
                 "(1 000.5e−3)", "﹙﹩１２﹒５０﹚", "1234﹢")
        for token in (*forms, *("١" + mark + "٢" for mark in ",;;։،؍٬߸⁄﹐﹔，；.‘’․﹒＇．／∕")):
            with self.subTest(token=token):
                line = "灯" + token + "后"
                for offset in range(1, len(token)):
                    self.assertEqual("灯", validation.get_bounded_sample(line, 1 + offset), offset)
                self.assertEqual("灯" + token, validation.get_bounded_sample(line, 1 + len(token)))
        for tail in (" more", " slowly", " game", " King", " About", " EURope", " 456 $20", " $20",
                     " mañana", " géant", " US$ 1234", " R$ 567", " −%4", " −US$1234", " in March"):
            self.assertEqual("123", validation.get_bounded_sample("123" + tail, 5), tail)
        for first in ("100 USD", "100 kg", "100\u202f€"):
            for second in ("$1234", "US$ 1234", "12:34"):
                for cut in range(len(first), len(first) + 1 + len(second)):
                    self.assertEqual(first, validation.get_bounded_sample(first + " " + second, cut),
                                     (first, second, cut))

    def test_marked_presentation_letters_join_across_internal_punctuation(self):
        # Check both sides of the Hebrew-only quote rule, including all assigned presentation letters.
        for char in map(chr, range(0xfb1d, 0xfb50)):
            if not char.isalpha():
                continue
            for left, right in ((char, "ב"), ("ב", char)):
                for quote in ('"', "＂"):
                    token = left + "\u05b0" + quote + "\u05b1" + right
                    for cut in range(1, len(token)):
                        self.assertEqual("", validation.get_bounded_sample(token, cut), (token, cut))
        for char in "ﬂﬓﭗﻵשׁǅᵃ":
            for mark in "’'‘ʼ-_·．․":
                for extra in ("\u0301", "\u093e", "\u200e", "\u200d"):
                    for token in (char + extra + mark + char, char + mark + extra + char):
                        for cut in range(1, len(token)):
                            self.assertEqual("", validation.get_bounded_sample(token, cut), (token, cut))
        for char in "ﬂﬓﭗﻵ":
            for left, right in ((char, "שׁ"), ("שׁ", char)):
                for quote in ('"', "＂"):
                    self.assertEqual(left, validation.get_bounded_sample(left + quote + right, 1))
        self.assertEqual("灯\u0301", validation.get_bounded_sample("灯\u0301‘abc", 4))
        for char in "’‐.":
            self.assertEqual("灯\u0301" + char, validation.get_bounded_sample("灯\u0301" + char + "abc", 4))

    def test_ellipsis_keeps_its_full_run_and_closing_punctuation(self):
        for ending in ("…”）", "…»]", "…」", "…】", "…\ufe00）", "...》", "……", "…...", "…』”", "…›",
                       "⋯⋯”", "︙︙」", "‥”", "…＂", "…\u0301】", "...\u200e”", "…\U000e0100）"):
            with self.subTest(ending=ending):
                phrase = "I think" + ending
                for cut in range(8, len(phrase) + 1):
                    self.assertEqual("I think", validation.get_bounded_sample(phrase + " we left.", cut))
                    self.assertEqual(phrase if cut == len(phrase) else "I think",
                                     validation.get_bounded_sample(phrase + " Then we left.", cut))
        for ending in ("…!”", "…?]", "...!》"):
            phrase = "I think" + ending
            for cut in range(8, len(phrase) + 1):
                self.assertEqual(phrase if cut == len(phrase) else "I think",
                                 validation.get_bounded_sample(phrase + " we left.", cut), (ending, cut))

    def test_punctuation_joins_only_matching_neighbors(self):
        for prefix, token in (("Wait,", "Dr.O’Neil"), ("灯，", "１２．５９"),
                              ("'灯'", "well-known"), ("灯-", "Mr.Smith"), ("灯+", "Dr.Smith")):
            with self.subTest(prefix=prefix, token=token):
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + token, len(prefix) + 2))
        for token in ("well-known", "1,234", "Dr.O’Neil"):
            for mark in ("’", ",", "-", "!"):
                with self.subTest(token=token, mark=mark):
                    self.assertEqual(token, validation.get_bounded_sample(token + mark + " ", len(token)))

    def test_cut_next_to_an_ellipsis_keeps_all_or_none_of_the_dots(self):
        self.assertEqual("I think", validation.get_bounded_sample("I think...we should leave.", len("I think...w")))
        self.assertEqual("I think", validation.get_bounded_sample("I think...”) Then go.", len("I think...”")))
        self.assertEqual("Wait...", validation.get_bounded_sample("Wait...12345", len("Wait...1")))
        for prefix in ("灯" * 7, "Wait"):
            for offset in range(5):
                with self.subTest(prefix=prefix, offset=offset):
                    expected = prefix if offset < 3 else prefix + "..."
                    self.assertEqual(expected, validation.get_bounded_sample(
                        prefix + "...Wait。", len(prefix) + offset, latest_boundary=True))

    def test_numbered_preview_and_saved_reference_stop_before_the_dotted_token(self):
        prefix = "灯" * 124
        for token in ("hello", "Привет", "κόσμος", "1234567890", "１２３４５６７８９０",
                      "12.59", "１２.５９", "１２．５９", "-12.59", "+12.59", "1,234.56",
                      "Dr.O’Neil", "$12.59", "€1,234.56", "well-known",
                      "€1\u00a0234.56", "€1\u2009234,56", "€1\u202f234,56"):
            with self.subTest(token=token), tempfile.TemporaryDirectory() as tmp:
                book = Path(tmp, "annotated_script.json")
                line = prefix + token + "到了。" + "x" * 300
                book.write_text(json.dumps([{"speaker": "ALICE", "text": line}]))
                Path(tmp, "voice_config.json").write_text("{}")
                engine = FakeEngine(tmp)
                run_main(tmp, ["--speaker", "ALICE"], engine=engine,
                         reply=lambda *args, **kwargs: {"description": "Calm voice.", "ref_choice": 1})
                saved = json.loads(Path(tmp, "voice_config.json").read_text())["ALICE"]
                self.assertEqual(([prefix], prefix), (engine.texts, saved["ref_text"]))

    def test_sentence_closer_must_fit_and_be_followed_by_whitespace(self):
        for ending in ('."', "?”", "!)", ".]", '.")', ".”)"):
            with self.subTest(ending=ending):
                prefix = "Wait. Come back" + ending
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + " Next.", len(prefix), latest_boundary=True))
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    prefix + "Next.", len(prefix), latest_boundary=True))
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    prefix + " Next.", len(prefix) - 1, latest_boundary=True))

    def test_word_fallback_keeps_the_word_before_an_opening_mark(self):
        for word, opener, continuation in (
            ("Hold", "[", "a very long word]"),
            ("Say", "“", "something softly.”"),
            ("Wait", "([", "inside)]"),
            ("Read", '"', 'this"'),
            ("Read", "'", "this'"),
            ("Hold", "[( “\ufe0f", "the last word”)]"),
        ):
            prefix = word + " " + opener
            with self.subTest(prefix=prefix):
                self.assertEqual(word, validation.get_bounded_sample(
                    prefix + continuation, len(prefix), latest_boundary=True))

    def test_cjk_sentence_end_at_the_cut_needs_no_following_space(self):
        for mark in "。！？":
            prefix = "等一下。走吧" + mark
            for closers in ("」", "」』"):
                line = prefix + closers + "明天见。"
                for count in range(len(closers) + 1):
                    with self.subTest(mark=mark, closers=closers, count=count):
                        self.assertEqual(prefix + closers[:count], validation.get_bounded_sample(
                            line, len(prefix) + count, latest_boundary=True))
        for first, second, next_sentence in (
            ("等一下。", "走吧", "明天见。"),
            ("ちょっと。", "行こう", "「またね。」"),
            ("잠깐만요.", "가자", "“빨리 와!”"),
        ):
            for mark in "!?":
                prefix = first + second + mark
                with self.subTest(prefix=prefix):
                    self.assertEqual(prefix, validation.get_bounded_sample(
                        prefix + next_sentence, len(prefix), latest_boundary=True))
        # A mixed ending stays together when both marks fit.
        self.assertEqual("走吧！!", validation.get_bounded_sample("走吧！!明天见。", 4, latest_boundary=True))

    def test_word_ending_exactly_at_the_spoken_limit_is_kept(self):
        prefix = "The " + "한" * 124
        self.assertEqual([prefix], validation.get_ref_choice_candidates([prefix + " next"]))
        self.assertEqual(["The"], validation.get_ref_choice_candidates([prefix + "s next"]))

    def test_spoken_budget_stays_at_the_design_cap_for_smaller_character_limits(self):
        cap = validation.DESIGN_TEXT_MAX_CHARS
        self.assertEqual(500, cap)
        for high in (80, 125, 140, cap):
            with self.subTest(high=high):
                self.assertEqual(["灯" * min(high, 125)],
                                 validation.get_ref_choice_candidates(["灯" * 150], 12, high))
        kana = unicodedata.normalize("NFD", "ガ")
        self.assertEqual([kana * 125], validation.get_ref_choice_candidates([kana * 150]))

    def test_exactly_260_spoken_units_outrank_a_shorter_line(self):
        short, target = "灯" * 64 + "。。。", "灯" * 65
        self.assertEqual([target, short], validation.get_ref_choice_candidates([short, target]))

    def test_joined_and_single_target_passages_keep_book_order_in_each_group(self):
        for suffix in ("", "7"):
            with self.subTest(suffix=suffix):
                first, second = "Z" * 130 + suffix, "A" * 129 + suffix
                middle = "M" * 270 + suffix
                last, end = "C" * 130 + suffix, "B" * 129 + suffix
                self.assertEqual([first + " " + second, middle, last + " " + end],
                                 validation.get_ref_choice_candidates(
                                     [first, second, middle, last, end], max_candidates=3))

    def test_all_four_groups_fill_the_candidate_list_in_priority_order(self):
        # Even two short lines exceed the join target, so all twelve stay separate.
        clean = [tag * 270 for tag in "ZCA"]
        short = [tag * 180 for tag in "ZCA"]
        hard = [line + "7" for line in clean]
        hard_short = [line + "7" for line in short]
        lines = hard_short + hard + short + clean
        self.assertEqual(clean + short + hard + hard_short, validation.get_ref_choice_candidates(lines))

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
    @given(st.text(alphabet="！？!?؟।۔", min_size=2, max_size=6), st.sampled_from(("", "」", "”】")))
    @example("！？?", "」")
    @example("؟!", "”】")
    @example("।!", ")")
    @example("۔?", "»")
    @example("؟！?", "」")
    def test_adjacent_sentence_marks_and_closers_fit_together(self, marks, closer):
        first = "灯亮了。"
        sentence = first + "走吧" + marks + closer
        line = sentence + "3分钟后见。"
        for cap in range(len(first), len(sentence)):
            self.assertEqual(first, validation.get_bounded_sample(line, cap, latest_boundary=True))
        self.assertEqual(sentence, validation.get_bounded_sample(line, len(sentence), latest_boundary=True))
        # Without an earlier sentence the word fallback must also drop a partial ending.
        for cap in range(2, len(sentence) - len(first)):
            self.assertEqual("走吧", validation.get_bounded_sample(line[len(first):], cap))

    def test_legacy_cjk_stops_can_fit_before_optional_closers(self):
        for marks in ("。", "！", "？", "。。。"):
            prefix = "灯亮了。走吧" + marks
            for cap in range(len(prefix) - len(marks) + 1, len(prefix) + 2):
                line = prefix + "」】明天见。"
                self.assertEqual(line[:cap], validation.get_bounded_sample(line, cap, latest_boundary=True))

    def test_url_guard_ends_at_prose_delimiters_but_keeps_queries(self):
        for url in ("https://example.com", "www.example.com/path"):
            for delimiter in " \t，、。！？；：｡「」『』【】（）《》〈〉“”‘’«»<>()[]{}\"'＂＇":
                prefix = "灯亮了。看" + url + delimiter + "然后走吧!"
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + "3分钟后见。", len(prefix), latest_boundary=True), delimiter)
            for path, query in (("", "参数=你好"), ("/path", "a=1&b=2")):
                prefix = "灯亮了。看" + url + path + "?"
                self.assertEqual("灯亮了。", validation.get_bounded_sample(
                    prefix + query, len(prefix), latest_boundary=True))

    def test_url_punctuation_can_belong_to_the_path_or_to_the_surrounding_prose(self):
        for host in ("https://example.com", "www.example.com", "HTTPS://[2001:db8::1]:8080"):
            for path in ("/Item_(book)/read", "/a_(b_(c))/read", "/O'Connor/read", "/(read",
                         "/O'康纳/read", "/O'康纳", "/Book_(O'康纳)/read"):
                for left, right in (("", "，"), ("(", ")"), ("'", "'"), ("「", "」")):
                    for length in (1, 255, 256, 300):
                        prefix = "灯亮了。看" + left + host + path + "?"
                        query = "参数=" + "a" * length + (")" if path == "/(read" else "")
                        whole = prefix + query + right + "再选A!"
                        line = whole + "3分钟后见。"
                        self.assertEqual("灯亮了。", validation.get_bounded_sample(
                            line, len(prefix), latest_boundary=True), prefix)
                        self.assertEqual(whole, validation.get_bounded_sample(
                            line, len(whole), latest_boundary=True), whole)
            for delimiter in ("(", "'", "，", "」"):
                prefix = "灯亮了。看" + host + delimiter + "再选A!"
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + "3分钟后见。", len(prefix), latest_boundary=True))
            for prose in ("'再选A/B!", "'再选A/B?", "/path'再选A/B!", "/path'再选A!", "/path'现在走?"):
                prefix = "灯亮了。看" + host + prose
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + "3分钟后见。", len(prefix), latest_boundary=True), prefix)
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + "3/4到达。", len(prefix), latest_boundary=True), prefix)
            for prose in ("3分钟后走吧!", "A组准备好!", "Go!"):
                prefix = "灯亮了。看'" + host + "/O'Connor'" + prose
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + "3分钟后见。", len(prefix), latest_boundary=True), prefix)
            for path, tail in (("/εκεί;", "x=2"), ("/read?", "(参数)")):
                prefix = "灯亮了。看" + host + path
                self.assertEqual("灯亮了。", validation.get_bounded_sample(
                    prefix + tail, len(prefix), latest_boundary=True))

    def test_compact_url_components_can_start_at_the_host_and_continue_past_apostrophes(self):
        for host in ("https://example.test", "www.example.test"):
            for resource in ("/O'康纳'Data/read", "?q=O'康纳", "#O'康纳", "/O'康纳#section",
                             "?q=O'康纳(book)", "#O'康纳(v1)", "/O'康纳%20Li/read"):
                prefix = "灯亮了。看" + host + resource + "?"
                for query in ("中文", "lang=ja", "%20more", "3lang=ja"):
                    self.assertEqual("灯亮了。", validation.get_bounded_sample(
                        prefix + query + "。", len(prefix), latest_boundary=True), (prefix, query))
            for resource in ("?q=O'康纳", "#O'康纳", "?q=O'康纳(v1)&lang=ja", "#O'康纳(book)&lang=ja",
                             "/Book_(O'康纳!edition)", "/O'康纳?%20more", "/O'康纳#%20more", "?q=O'康纳(book)"):
                url = host + resource
                spans = validation._get_reference_url_spans(url + "。", len(url) + 1)
                self.assertEqual([len(url)], [end for _, end in spans], url)
            for quote in ("", "'"):
                link = "灯亮了。看" + quote + host + "/path"
                for prose in ("'再选A/B? 3分钟后见。", "'再选(A)? 3分钟后见。"):
                    spans = validation._get_reference_url_spans(link + prose, len(link + prose))
                    self.assertEqual([len(link)], [end for _, end in spans], prose)
                prefix = link + "'再选A/B?"
                for tail in (" 3分钟后见。", "3分钟后见。", "3/4到达。"):
                    self.assertEqual(prefix, validation.get_bounded_sample(
                        prefix + tail, len(prefix), latest_boundary=True))

    def test_marked_stops_keep_their_source_offsets_and_closers(self):
        first = "灯亮了。"
        for marks in ("⁉️", "‼️?", "?⁉️", "！\ufe0f?", "‼\u0301\ufe0f?️", "…\u034f⁉️", "?\ufe0f!\u0301"):
            prefix = first + "「走吧" + marks + "」"
            line = prefix + "3分钟后见。"
            for cap in range(len(first) + 3, len(prefix)):
                self.assertEqual(first, validation.get_bounded_sample(line, cap, latest_boundary=True), (line, cap))
            self.assertEqual(prefix, validation.get_bounded_sample(line, len(prefix), latest_boundary=True))
        for mark in "。！？":
            prefix = first + "走吧" + mark + "\ufe0f\u0301"
            line = prefix + "」明天见。"
            for cap in (len(prefix) - 2, len(prefix) - 1):
                self.assertEqual(first, validation.get_bounded_sample(line, cap, latest_boundary=True))
            self.assertEqual(prefix, validation.get_bounded_sample(line, len(prefix), latest_boundary=True))

    def test_closed_sentences_before_symbols_keep_period_and_abbreviation_rules(self):
        for tail in ("*Then* go.", "*Now* leave."):
            prefix = "Wait. Ready?"
            self.assertEqual(prefix, validation.get_bounded_sample(
                prefix + tail, len(prefix), latest_boundary=True), tail)
        for tail in ("*Y twice.", "*2* times.", "*X* 2.", "*Then*2.", "*Now go."):
            prefix = "Wait. Enter X?"
            self.assertEqual("Wait.", validation.get_bounded_sample(
                prefix + tail, len(prefix), latest_boundary=True), tail)
        for symbol in ("🙂", "→", "↔", "🚲", "👩🏽‍🚀", "⟶", "1️⃣", "#️⃣", "*️⃣", "9\u20e3"):
            for prefix in ("Wait. Ready?", "Wait. Go!"):
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + symbol + " Then we left.", len(prefix), latest_boundary=True), symbol)
            for word in ("Ready?", "Go!", "Done.", "Maybe…", "Maybe...", "3.14."):
                prefix = 'Wait. She said "' + word + '"'
                line = prefix + symbol + " Then we left."
                self.assertEqual(prefix, validation.get_bounded_sample(line, len(prefix), latest_boundary=True))
                self.assertEqual("Wait.", validation.get_bounded_sample(line, len(prefix) - 1, latest_boundary=True))
            for word in ("Dr.", "No.", "U.S.", "A.", "E\u0301."):
                prefix = 'Wait. Read "' + word + '"'
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    prefix + symbol + " Smith.", len(prefix), latest_boundary=True), prefix)
        for prefix, tail in (('Read "X!"', "+Y."), ('Read "X?"', "=Y."), ('Say "3.', '14"🙂'), ("3.", "5 kg."),
                             ('Read "X?"', "1 or 2 times."), ("Type X?", "+Y."), ("Type X!", "*2."), ("X?", "1\ufe0f only.")):
            self.assertEqual("Wait.", validation.get_bounded_sample(
                "Wait. " + prefix + tail, 6 + len(prefix), latest_boundary=True))

    def test_initial_uses_the_whole_predicate_across_gaps(self):
        prefix = "Wait. I met Dr. A."
        for gap in (" ", " " * 270, "\t\u2009\n" * 300):
            for ending, fits in (("waiting for us.", True), ("waiting.", True), ("missing deputy.", False),
                                 ("training center.", False), ("training the pilots.", True)):
                line = prefix + " Heʼs" + gap + ending.replace(" ", gap)
                self.assertEqual(prefix if fits else "Wait.", validation.get_bounded_sample(
                    line, len(prefix), latest_boundary=True), ending)
        # A long word can still exhaust the context. Its cut must not finish a predicate.
        for last, rest in (("missing", " deputy."), ("the", "ater group.")):
            lead = "He's "
            suffix = "ly " + last
            context = lead + "a" * (validation._REFERENCE_LOOKAHEAD - len(lead + suffix)) + suffix
            self.assertEqual("Wait.", validation.get_bounded_sample(
                prefix + " " + context + rest, len(prefix), latest_boundary=True))

    def test_greek_question_marks_require_a_greek_letter(self):
        for mark in ";;":
            for word in ("Είσαι έτοιμος", "Είσαι εδώ", "Είσαι εδω\u0301", "Ἔστι",
                         "Κοστίζει 20", "Κοστίζει 1" + mark + "20", "Είναι η πύλη B2", "Πύλη B"):
                prefix = "Περίμενε. " + word + mark
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + " Πάμε τώρα.", len(prefix), latest_boundary=True))
            for word in ("Keep the lamp lit", "cafe\u0301", "3", "Α1", "Read the word λόγος",
                         "Read λόγος", "Read λο\u0301γος"):
                prefix = "Wait. " + word + mark
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    prefix + " then leave.", len(prefix), latest_boundary=True), prefix)
            prefix = "Περίμενε. Βάλε 1" + mark
            self.assertEqual("Περίμενε.", validation.get_bounded_sample(
                prefix + "2 σε κάθε σειρά.", len(prefix), latest_boundary=True))
            prefix = "Please wait here⁉️ Κοστίζει 20" + mark
            self.assertEqual(prefix, validation.get_bounded_sample(
                prefix + " Πάμε τώρα.", len(prefix), latest_boundary=True))
            prefix = "Πες μου πότε‼ Read λόγος" + mark
            self.assertEqual("Πες μου πότε‼", validation.get_bounded_sample(
                prefix + " then leave.", len(prefix), latest_boundary=True))

    def test_greek_questions_use_the_clause_outside_completed_quotes_and_asides(self):
        for mark in ";;":
            for clause in ("Look at the dogs' «πάμε τώρα αμέσως»", "Don't play «πάμε τώρα αμέσως»",
                           "Read the dogs’ λόγος", "Read the dogs' λόγος", "Read the note] λόγος",
                           "Read the note” λόγος", "Πρωινή βάρδια：Bring snacks", "Play 'έλα εδώ τώρα'",
                           "Πρωινή βάρδια: Bring snacks", "Play «έλα] εδώ τώρα»"):
                prefix = "Wait. " + clause + mark
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    prefix + " then leave.", len(prefix), latest_boundary=True), prefix)
            for clause in ("Θέλεις (coffee with warm milk)", "Έρχεσαι]", "Έρχεσαι)",
                           "Θέλεις 'coffee with warm milk'", "Είναι για την A. B. Smith",
                           "Θέλεις «coffee (with milk)»", "Θέλεις «coffee with milk» τώρα", "Έρχεσαι στις 10:30",
                           "Είναι για τον проф. Иванов", "Είναι«έτοιμη»η Mary Jones"):
                prefix = "Περίμενε. " + clause + mark
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + " Πάμε τώρα.", len(prefix), latest_boundary=True), prefix)
            for left, right in (("(", ")"), ("(«", "»)"), ("'", "'")):
                prefix = "Wait. He asked " + left + "Θα έρθεις" + mark + right
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + " Then we left.", len(prefix), latest_boundary=True), prefix)

    def test_quoted_titles_keep_literal_brackets_and_plural_possessives_inside(self):
        for title in ("«(coffee with warm milk»", "„coffee [with warm milk”", "‘the dogs’ warm winter coats’",
                      "'the dogs' warm winter coats'", "„coffee ‚without sugar‘ today“", "‘the dog’s coat’",
                      "‘the dogs’ coats (for winter)’", "‘the dogs’ coats’", "‘the dogs’ coats’ σήμερα",
                      "‚the dogs’ coats‘", "‘the dogs’ (warm winter coats’", "'the dogs' owner's coat'"):
            for left, right in (("", ""), ("(", ")"), ("[(", ")]")):
                prefix = "Περίμενε. Θέλεις " + left + title + right + ";"
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + " Πάμε τώρα.", len(prefix), latest_boundary=True), prefix)
        for title in ("«(έλα εδώ τώρα»", "‚[έλα εδώ τώρα’", "“[έλα εδώ τώρα”", "‘dogs’ and ‘cats’"):
            prefix = "Wait. Read " + title + ";"
            self.assertEqual("Wait.", validation.get_bounded_sample(
                prefix + " then leave.", len(prefix), latest_boundary=True), prefix)
        for quoted in ("„Θα έρθεις;“", "‚Θα έρθεις;‘", "(„Θα έρθεις;“)", "„Θα έρθεις;”",
                       "«Θέλεις „coffee with warm milk“;»"):
            prefix = "Wait. He asked " + quoted
            self.assertEqual(prefix, validation.get_bounded_sample(
                prefix + " Then we left.", len(prefix), latest_boundary=True), prefix)
        for prefix in ("Περίμενε. ‘dogs’ ή ‘cats’;", "Περίμενε. 'dogs' ή 'cats';", "Περίμενε. ‘dogs’ ή μήπως dog’s;"):
            self.assertEqual(prefix, validation.get_bounded_sample(
                prefix + " Πάμε τώρα.", len(prefix), latest_boundary=True), prefix)

    def test_nested_and_spaced_closers_stay_with_the_question(self):
        for question in ("„Θέλεις “coffee with warm milk”;“", "„Θέλεις (“coffee”);“",
                         "‚Θέλεις [‘coffee with milk’];‘", "„Θέλεις （“coffee”）;“",
                         "„Θέλεις “ coffee with warm milk ”;“", "‚ Θέλεις (‘ coffee ’); ‘",
                         "« Θέλεις καφέ; »", "( Θέλεις καφέ; )", "( « Θέλεις καφέ; » )",
                         "„\u202fΘέλεις καφέ;\u202f“", "「 Θέλεις καφέ; 」", "“ Ready? ”", "( Ready?  )"):
            prefix = "Wait. She asked " + question
            text = prefix + " Then we left."
            self.assertEqual(prefix, validation.get_bounded_sample(text, len(prefix), latest_boundary=True), prefix)
            self.assertEqual("Wait.", validation.get_bounded_sample(text, len(prefix) - 1, latest_boundary=True), prefix)
        for tail in (" ) Then we left.", " » Then we left.", " “Then we left.”"):
            prefix = "Wait. Θέλεις καφέ;"
            self.assertEqual(prefix, validation.get_bounded_sample(
                prefix + tail, len(prefix) + 2, latest_boundary=True), tail)
        prefix = "Wait. „Play “ καφές με ζεστό γάλα ”;“"
        self.assertEqual("Wait.", validation.get_bounded_sample(
            prefix + " then go.", len(prefix), latest_boundary=True))

    def test_closed_titles_follow_the_outer_clause_punctuation(self):
        for title in ("(«Πού πας;»)", "[«Πού πας;»]", "«Πού πας;»", '("Where?")', '("Stop!")',
                      "“Where?”", "「本当？」", "( [ „ Πού πας; “ ] )"):
            for gap in ("", " ", "\u202f"):
                phrase = "Wait. Read " + title
                for mark in ";;,:—–":
                    text = phrase + gap + mark + " then go."
                    for cap in (len(phrase), len(phrase + gap + mark)):
                        self.assertEqual("Wait.", validation.get_bounded_sample(
                            text, cap, latest_boundary=True), (text, cap))
                for mark in ";;":
                    outer = "Περίμενε. Θέλεις " + title + gap + mark
                    self.assertEqual(outer, validation.get_bounded_sample(
                        outer + " Πάμε τώρα.", len(outer), latest_boundary=True), outer)
            self.assertEqual(phrase, validation.get_bounded_sample(
                phrase + " Then we left.", len(phrase), latest_boundary=True), phrase)

    def test_russian_titles_after_possessive_and_demonstrative_subjects(self):
        for forms, predicate in (
            ("Мой Твой Наш Ваш Его Её Ее Их Этот Тот", "сосед стал доц."),
            ("Моя Твоя Наша Ваша Эта Та", "соседка стала проф."),
            ("Моё Мое Твоё Твое Наше Ваше Это То", "начальство — проф."),
            ("Мои Твои Наши Ваши Эти Те", "коллеги стали акад."),
            ("Борис", "стал доц."),
        ):
            for word in forms.split():
                prefix = f"Стой. {word} {predicate}"
                for clause in ("Завтра лекция.", "Вчера экзамен.", "Сегодня семинар!", "Скоро обед.",
                               "Потом бал?", "Там конференция.", "Здесь собрание.", "Завтра он выступает."):
                    self.assertEqual(prefix, validation.get_bounded_sample(
                        prefix + " " + clause, len(prefix), latest_boundary=True), (prefix, clause))
                for surname in ("Там из Москвы.", "Там ведёт семинар.", "Сегодняшний из Казани."):
                    self.assertEqual("Стой.", validation.get_bounded_sample(
                        prefix + " " + surname, len(prefix), latest_boundary=True), (prefix, surname))
        for phrase in ("В аудитории — проф.", "У нас был доц.", "После заседания выступил акад."):
            prefix = "Стой. " + phrase
            self.assertEqual("Стой.", validation.get_bounded_sample(
                prefix + " Там ведёт семинар.", len(prefix), latest_boundary=True), prefix)

    def test_russian_titles_need_a_predicate_before_a_sentence_starter(self):
        for phrase in ("Он уже проф.", "Он давно уже доц.", "Она теперь акад.", "Он — проф.", "Она — доц.",
                       "Он проф.", "Она доц.", "Они акад.", "Он стал проф.", "Она была доц.", "Они были проф.",
                       "Я уже проф.", "Ты ещё доц.", "Мы были доц.", "Вы стали проф.", "Она давно уже была акад."):
            prefix = "Стой. " + phrase
            for sentence in ("Сегодня он выступает.", "Почему он ушёл?", "Мария тоже преподаёт.", "Там тихо.",
                             "Завтра начнём.", "Вчера приехали.", "Я знаю.", "Ты уверен?", "Зачем спешить?",
                             "Кто пришёл?", "Что случилось?", "Где она?", "Когда начнём?", "Как дела?",
                             "Куда идём?", "Откуда знаешь?"):
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + " " + sentence, len(prefix), latest_boundary=True), (prefix, sentence))
        for phrase in ("Павел стал проф.", "Ольга — доц.", "Иван был акад."):
            prefix = "Стой. " + phrase
            for sentence in ("Завтра он выступает.", "Вчера мы узнали.", "Мария тоже преподаёт.",
                             "Там тихо.", "Здесь светло!"):
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + " " + sentence, len(prefix), latest_boundary=True), (prefix, sentence))
        for phrase in ("Он теперь проф.", "Он — доц.", "Он стал акад."):
            prefix = "Стой. " + phrase
            for name in ("Иванов", "Яшин", "Онегин", "Тамм"):
                self.assertEqual("Стой.", validation.get_bounded_sample(
                    prefix + " " + name + ", мой коллега.", len(prefix), latest_boundary=True), (prefix, name))
        for phrase, name in (("Спроси у проф.", "Там о проекте."), ("Отнеси доц.", "Тамму письмо."),
                             ("Позвони акад.", "Там сегодня."), ("На встрече был проф.", "Там из Москвы."),
                             ("Следующий — доц.", "Там из Казани."), ("Здесь был проф.", "Там из Омска."),
                             ("Здесь и проф.", "Мария тоже ждёт."), ("Мы встретили проф.", "Там на вокзале."),
                             ("После Марии был проф.", "Там тоже в очках.")):
            prefix = "Стой. " + phrase
            self.assertEqual("Стой.", validation.get_bounded_sample(
                prefix + " " + name, len(prefix), latest_boundary=True), (prefix, name))

    def test_abbreviated_titles_before_names_and_new_sentences(self):
        for title in ("στον κ.", "στον Κ.", "στην κα.", "στην Κα."):
            prefix = "Περίμενε. Θα μιλήσεις " + title
            self.assertEqual("Περίμενε.", validation.get_bounded_sample(
                prefix + " Smith αύριο;", len(prefix), latest_boundary=True))
            question = prefix + " Smith;"
            self.assertEqual(question, validation.get_bounded_sample(
                question + " Πάμε τώρα.", len(question), latest_boundary=True))
        for title in ("проф.", "доц.", "акад.", "ПРОФ."):
            prefix = "Стой. Спроси у " + title
            for name in ("Иванова", "Петрова", "И. П. Иванова", "Потомкина", "Онищенко", "Онегина"):
                self.assertEqual("Стой.", validation.get_bounded_sample(
                    prefix + " " + name + " сегодня.", len(prefix), latest_boundary=True), (title, name))
            prefix = "Стой. Он давно уже " + title
            for sentence in ("Потом поговорим.", "Затем он ушёл.", "После обеда вернусь.", "Теперь ясно.",
                             "Сейчас узнаем.", "Тогда идём.", "Однако, пора.", "Он кивнул.", "Она ушла.",
                             "Они пришли.", "Мы знаем.", "Вы правы.", "Это верно.", "Там тихо.", "Здесь тепло.",
                             "Скоро начнём.", "«Потом поговорим»", "Он?"):
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + " " + sentence, len(prefix), latest_boundary=True), (title, sentence))

    def test_numeric_query_values_end_at_url_delimiters(self):
        for host in ("https://example.test", "www.example.test"):
            for resource in ("/O'東京", "?q=O'東京", "#O'東京", "/O'東京(book)/read"):
                prefix = "灯亮了。看" + host + resource + "?"
                for query in ("2026", "2026 then wait。", "2026。", "2026#menu", "2026&lang=ja", "2026&more",
                              "2026)然后走。", "_lang=ja", "~index", "１２３。"):
                    self.assertEqual("灯亮了。", validation.get_bounded_sample(
                        prefix + query, len(prefix), latest_boundary=True), (prefix, query))
                for value in ("_lang=ja", "~index", "2026&lang=ja", "2026#menu"):
                    url = prefix + value
                    spans = validation._get_reference_url_spans(url, len(url))
                    self.assertEqual([len(url)], [end for _, end in spans], url)
            prefix = "灯亮了。看" + host + "/read'再选A?"
            for prose in ("3/4到达。", "3分钟后见。"):
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + prose, len(prefix), latest_boundary=True))
            prefix = "灯亮了。看'" + host + "/O'東京?"
            self.assertEqual("灯亮了。", validation.get_bounded_sample(
                prefix + "2026'再选A!", len(prefix), latest_boundary=True))

    def test_numeric_url_groups_and_following_parameter_names(self):
        for host in ("https://example.test", "www.example.test"):
            for path in ("/D'東京?", "?q=D'東京?", "/D'東京(book)/read?"):
                prefix = "灯亮了。打开" + host + path
                for value in ("2026-04", "2026/04", "2026.04", "2026-04-03", "2026?lang=ja", "2026?语言=中文",
                              "2026/04?γλώσσα=el", "2026.04?lang-code=ru", "2026?_lang=ja", "2026-04#view",
                              "2026/04?2name=ja", "2026-04?语言.代码=中文", "2026??语言=中文", "18:20", "18:20:05",
                              "2026?%E8%AF%AD=zh", "2026/04?cafe\u0301=oui", "18:20??re\u0301gion=ca", "2name=ja"):
                    text = prefix + value + "。"
                    self.assertEqual("灯亮了。", validation.get_bounded_sample(
                        text, len(prefix), latest_boundary=True), text)
                    self.assertEqual([len(text) - 1], [end for _, end in validation._get_reference_url_spans(
                        text, len(text))], text)
            prefix = "灯亮了。看" + host + "/read'再选A?"
            for prose in ("3/4到达。", "3.5分钟后见。", "3-4天后见。", "3?再选B。", "18:20出发。", "3??再选B。"):
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + prose, len(prefix), latest_boundary=True), prose)

    def test_compact_options_can_close_before_a_question_or_exclamation(self):
        for option in ("(A)", "「A」", "“A”", "（A）", "‘A’", "«A»", "「(A)」", "„A“", '"A"', "(A\u0301)",
                       "（ A ）", "( A )", "「 A 」", "“ A ”", "「 ( A\u0301 ) 」", "( A\u00a0\u202f)", "［（ ）］",
                       "（ A ） ", " [ B ]\u202f", "（ ）", "［（ ）］  ", "「( A\u0301 )」\u00a0", "“ ” "):
            for stop in "?!":
                prefix = "灯亮了。看'https://example.test/read'再选" + option + stop
                self.assertEqual(prefix, validation.get_bounded_sample(
                    prefix + "3/4到达。", len(prefix), latest_boundary=True), prefix)
                prefix = "Wait. Choose " + option + stop
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    prefix + "3/4 complete.", len(prefix), latest_boundary=True), prefix)

    def test_compact_stops_look_through_symbol_sequences(self):
        for symbol in ("🚀", "🧑🏽‍🚀", "❤️‍🔥", "🏳️‍🌈", "✈️", "🇯🇵", "☀", "©", "🧑🏽‍🚀🚀", "*️⃣", "#⃣", "3️⃣"):
            for stop in "?!":
                for phrase in ("现在出发", "再选「 A 」", "再选A\u0301", "再选（ ）"):
                    prefix = "灯亮了。" + phrase + symbol + stop
                    self.assertEqual(prefix, validation.get_bounded_sample(
                        prefix + "3秒后走。", len(prefix), latest_boundary=True), prefix)
                prefix = "Wait. Choose A" + symbol + stop
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    prefix + "3/4 complete.", len(prefix), latest_boundary=True), prefix)

    @given(st.sampled_from(("https://example.test", "https://[::1]:8080", "www.example.test")),
           st.sampled_from(("/D'東京?", "?q=D'東京?", "/資料/D'東京?", "/D'東京/資料?")),
           st.sampled_from(("2/lang=ja", "2026?2/lang=ja", "3?4#5", "12??34#5", "2/城市/%E5%90%8D=ja",
                            "2/a?b:c@d+e~f=%3F", "2:user@host+lang~a=ja", "2%3F/語=3?4/5",
                            "2?3?4/5:10#6", "2/lang?x/y=ja", "2+3", "2@4", "2~3", "2%2F4", "2/a+b@c~d",
                            "+lang=ja", "/a/b?lang=ja", "%3F=%21", "2?one/two?x=3")))
    @example("https://example.test", "/D'東京?", "2/lang=ja")
    @example("https://[::1]:8080", "/D'東京?", "3?4#5")
    @example("https://example.test", "/D'東京?", "2%2F4")
    @example("https://example.test", "/D'東京?", "2/a+b@c~d")
    @example("https://example.test", "/D'東京?", "2?one/two?x=3")
    @example("https://example.test", "/D'東京?", "2?3?4/5:10#6")
    def test_query_slashes_and_question_marks_keep_the_link_whole(self, host, path, query):
        prefix = "灯亮了。看" + host + path
        text = prefix + query + "。"
        self.assertEqual("灯亮了。", validation.get_bounded_sample(text, len(prefix), latest_boundary=True))
        self.assertEqual([len(text) - 1], [end for _, end in validation._get_reference_url_spans(
            text, len(text))])
        for option, prose in (("A?", "3?4分钟后见。"), ("A?", "3??4分后见。"), ("A/B!", "3/4到达。"),
                              ("A/B!", "3?4分钟后见。"), ("（ A ） ?", "12:34出发。"), ("「 A/B 」🚀!", "3?再选B。")):
            prefix = "灯亮了。看'" + host + "/read'再选" + option
            self.assertEqual(prefix, validation.get_bounded_sample(
                prefix + prose, len(prefix), latest_boundary=True), prefix)

    @given(st.sampled_from((("«", "»"), ("(", ")"), ("[", "]"), ("“", "”"), ('"', '"'), ("（", "）"),
                            ("'", "'"), ("„", "“"), ("‚", "‘"), ("„", "”"), ("‚", "’"))),
           st.sampled_from(("πάμε τώρα αμέσως", "έλα γρήγορα εδώ", "πες μου πότε")), st.sampled_from(";;"),
           st.sampled_from(("", " ", "\u00a0", "\u202f")))
    @example(("«", "»"), "πάμε τώρα αμέσως", ";", "")
    @example(("„", "“"), "πάμε τώρα αμέσως", ";", " ")
    @example(("‚", "’"), "έλα γρήγορα εδώ", ";", "\u00a0")
    def test_a_closed_foreign_title_does_not_determine_semicolon_meaning(self, marks, title, stop, gap):
        opening, closing = marks
        english = f"Wait. Play {opening}{title}{closing}{stop}"
        greek = f"Περίμενε. Θέλεις {opening}coffee with warm milk{closing}{stop}"
        self.assertEqual("Wait.", validation.get_bounded_sample(
            english + " then leave.", len(english), latest_boundary=True))
        self.assertEqual(greek, validation.get_bounded_sample(
            greek + " Πάμε τώρα.", len(greek), latest_boundary=True))
        question = f"Wait. She asked {opening}{gap}Θέλεις καφέ{stop}{gap}{closing}"
        self.assertEqual(question, validation.get_bounded_sample(
            question + " Then we left.", len(question), latest_boundary=True))

    @given(st.sampled_from((("„", "“", "”"), ("‚", "‘", "’"))), st.sampled_from((" ", "  ", "\u00a0", "\u202f")),
           st.sampled_from((";", ";")), st.sampled_from(("然后走吧。", "次に戻った。", "다음에 봐요.")))
    @example(("„", "“", "”"), " ", ";", "然后走吧。")
    def test_spaced_low_high_quotes_close_before_compact_narration(self, marks, gap, stop, continuation):
        opening, closing, inner_closing = marks
        for question in (f"Θέλεις καφέ{stop}", f"Θέλεις {closing}coffee{inner_closing}{stop}",
                         f"Θέλεις {closing}牛奶{inner_closing}{stop}", f"Θέλεις ({closing} coffee {inner_closing}){stop}"):
            through_stop = f"等等。她问 {opening}{gap}{question}"
            prefix = through_stop + gap + closing
            text = prefix + continuation
            self.assertEqual(prefix, validation.get_bounded_sample(text, len(prefix), latest_boundary=True))
            self.assertEqual("等等。", validation.get_bounded_sample(text, len(prefix) - 1, latest_boundary=True))
            self.assertEqual("等等。", validation.get_bounded_sample(text, len(through_stop), latest_boundary=True))

    def test_spaced_closer_keeps_the_opener_at_the_edge_of_the_window(self):
        clause = "„ Θέλεις καφέ;"
        prefix = "等等。她问 " + clause.ljust(validation._REFERENCE_LOOKAHEAD) + "“"
        text = prefix + "然后走吧。"
        self.assertEqual(prefix, validation.get_bounded_sample(text, len(prefix), latest_boundary=True))
        self.assertEqual("等等。", validation.get_bounded_sample(
            text, len(prefix) - 2, latest_boundary=True))

    def test_attached_quote_can_close_beyond_sentence_lookahead(self):
        prefix = "Wait. Press A."
        for mark in "\"'＂＇":
            for offset in (254, 255, 256, 257, 1024):
                speech = "Then, " + "go " * (offset // 3)
                line = prefix + mark + speech[:offset - 2] + "." + mark
                self.assertEqual(prefix, validation.get_bounded_sample(line, len(prefix), latest_boundary=True))
            self.assertEqual("Wait.", validation.get_bounded_sample(
                prefix + mark + "Then, go.", len(prefix), latest_boundary=True))

    def test_compact_text_can_touch_a_stop_through_a_code_or_number(self):
        for phrase, tail, fits in (
            ("先选A…", "3 minutes later.", True),
            ("Choose A…", "3分钟后见。", True),
            ("先选AB2!", "3 minutes later.", True),
            ("Choose A?", "12分钟后见。", True),
            ("再选A/B!", "3/4到达。", True),
            ("再选A/B!", "3?4分钟后见。", True),
            ("再选（ A ） ?", "12:34出发。", True),
            ("再选「 A/B 」🚀!", "3?再选B。", True),
            ("Choose ( A )!", "3?4 minutes later.", False),
            ("Choose A/B!", "3?4 minutes later.", False),
            ("Choose A/3!", "3?4 minutes later.", False),
            ("Choose ( A )!", "3分钟后见。", True),
            ("( A )!", "3分钟后见。", True),
            ("先选 A )?", "3?4分钟后见。", False),
            ("Choose A/B!", "3/4 complete.", False),
            ("Check X?", "3/A到达。", False),
            ("Choose A…", "3 minutes later.", False),
            ("Choose A!", "3 minutes later.", False),
            ("版本v3.", "5.2再试。", False),
            ("版本v3．", "5．2再试。", False),
            ("编号AB．", "CD再试。", False),
        ):
            prefix = "Wait. " + phrase
            self.assertEqual(prefix if fits else "Wait.", validation.get_bounded_sample(
                prefix + tail, len(prefix), latest_boundary=True), phrase + tail)

    @given(st.sampled_from(("...", "…", '...")', "…”")),
           st.text(alphabet=" \t\n\u00a0\u2009\u202f", min_size=1, max_size=20))
    @example("...", " " * 300)
    @example("…", " " * 300)
    @example(" ...", " ")
    @example("...”)", " " * 300)
    @example("…”)", " " * 300)
    def test_word_fallback_does_not_restore_a_continuing_ellipsis(self, ending, gap):
        partial = "I think" + ending
        line = partial + gap + "we should leave."
        end_of_ellipsis = len(partial.rstrip('"”)'))
        for limit in range(end_of_ellipsis, len(partial)):
            self.assertEqual(["I think"], validation.get_design_text_candidates([line], 1, limit))
            self.assertEqual(["I think"], validation.get_design_text_candidates(
                [partial + gap + "Then she left."], 1, limit))
        for limit in (len(partial), len(partial) + 2, len(partial + gap) + 1):
            self.assertEqual(["I think"], validation.get_design_text_candidates([line], 1, limit))
            self.assertEqual([partial], validation.get_design_text_candidates(
                [partial + gap + "Then she left."], 1, limit))
        # Once the next word fits, keep the ellipsis inside the passage.
        self.assertEqual(partial + gap + "we", validation.get_bounded_sample(
            line, len(partial + gap + "we s"), latest_boundary=True))

    @given(st.one_of(
        st.lists(st.text(alphabet="aBéñ0123456789", min_size=1, max_size=10),
                 min_size=2, max_size=4).map(".".join),
        st.text(alphabet="0123456789０１２３４５６７８９aBéñΔωЖяＸＹ", min_size=2, max_size=12),
        st.from_regex(r"[-+−＋－]?[$€£¥]?[0-9０-９]{1,3}"
                      r"([,，\u00a0\u2007\u2009\u202f][0-9０-９]{3}){0,2}[.．][0-9０-９]{2}",
                      fullmatch=True)))
    @example("12.59")
    @example("1234567890")
    @example("１２３４５６７８９０")
    @example("hello")
    @example("Привет")
    @example("κόσμος")
    @example("cafe\u0301teria")
    @example("ab123xy")
    @example("ＡＢＣＤＥＦ")
    @example("Mr.Smith")
    @example(".59")
    @example("U.S.A.")
    @example("Dr.Garci\u0301a")
    @example("Dr.O’Neil")
    @example("Dr.O'Neil")
    @example("Dr.Smith-Jones")
    @example("v1.2.3-beta")
    @example("v_1.2.3")
    @example('אב"גד')
    @example('אב\u05b0"גד')
    @example("S:t")
    @example("col\u0387laborar")
    @example("€1 000,50")
    @example("(1,200)")
    @example("$(1 200.50)")
    @example("1 000 €")
    @example("1 000,50")
    @example("1.2e−3")
    @example("1.2E+3")
    @example("1.2e-3")
    @example("１２.５９")
    @example("１２．５９")
    @example("－１２，３４５．６７")
    @example("-12.59")
    @example("+12.59")
    @example("−.59")
    @example("1,234.56")
    @example("1,234")
    @example("٢٬٥٣٠٫٩٩")
    @example("$12.59")
    @example("€1,234.56")
    @example("€1\u202f234,56")
    @example("€1\u00a0234.56")
    @example("€1\u2009234,56")
    @example("1\u2007234")
    @example("1'234.56")
    @example("-£12.59")
    @example("¥−１２．５９")
    @example("$1")
    @example("$123")
    @example("well-known")
    @example("O’Neil")
    @example("OʼBrien")
    @example("non‑breaking")
    @example("well﹣known")
    @example("well֊known")
    @example("col·laborar")
    @example("אב״גד")
    @example("אב׳גד")
    @example("12:34")
    @example("１２：３４")
    @example("3∶4")
    @example("3/4")
    @example("12/26")
    @example("1−5")
    @example("US$1000")
    @example("HK$1000")
    @example("R$1000")
    @example("MX$1000")
    @example("−US$\u00a01,000.50")
    @example("€1\u2008234,56")
    @example("٫٥٩٠٠")
    @example("€\u00a01234")
    @example("Ｄｒ．Ｏ＇Ｎｅｉｌ")
    @example("x" * 300 + ".net")
    def test_fallback_avoids_every_internal_cut_in_a_dotted_token(self, token):
        for prefix in ("", "灯" * 5, "灯ʼ", "カナ", "ｶﾅ", "한글", "Wait\t"):
            text = prefix + token + "到了。"
            for offset in range(1, len(token)):
                self.assertEqual(prefix.rstrip(), validation.get_bounded_sample(text, len(prefix) + offset), offset)
            self.assertEqual(prefix + token, validation.get_bounded_sample(text, len(prefix + token)))

    @given(st.sampled_from(("O’Connor", "non-breaking", "S:t", 'אָב"שׁם', "ﻻ·ﻟﻴ", "ﬗ՟աք",
                            "ﬂ’ower", "3.14", "1,234", "1.2e−3")),
           st.sampled_from(("", "灯灯", "Wait, ")), st.sampled_from((". Then wait.", '.” Then wait.')))
    @example("3.14", "灯灯", ". Then wait.")
    @example("O’Connor", "", ". Then wait.")
    def test_word_can_end_before_a_sentence_period(self, token, prefix, tail):
        expected = prefix + token
        self.assertEqual(expected, validation.get_bounded_sample(expected + tail, len(expected)))
        for cut in range(len(prefix) + 1, len(expected)):
            self.assertEqual(prefix.rstrip(), validation.get_bounded_sample(expected + tail, cut))

    def test_sentence_can_end_with_an_initial_before_a_clear_starter(self):
        previous = "Wait."
        phrase = previous + " I spoke to Dr. A."
        for continuation in (" Then we left.", " She walked away."):
            self.assertEqual(phrase, validation.get_bounded_sample(
                phrase + continuation, len(phrase), latest_boundary=True))
        for continuation in (" Smith arrived.", " He-Chen arrived.", " I. Smith arrived.", " He, the doctor, arrived."):
            self.assertEqual(previous, validation.get_bounded_sample(
                phrase + continuation, len(phrase), latest_boundary=True))

    @given(st.sampled_from(("I met Dr. A.", "I live in the U.S.", "We left at 5 p.m.")),
           st.text(alphabet=st.characters(categories=("Pi", "Ps")), min_size=1, max_size=5),
           st.sampled_from(("Then, we left.", "He'll call back.", "Then?", "She walked away.", "Sheʼs here.")))
    @example("I met Dr. A.", "「", "Sheʼs here.」")
    @example("I spoke to Dr. A.", "“", "Then we left.”")
    @example("I live in the U.S.", "[", "Then, we left.]")
    def test_openers_belong_to_the_following_words(self, sentence, marks, following):
        for whole in ("Wait. " + sentence, "Hold"):
            line = whole + " " + marks + following
            for cap in range(len(whole), len(whole) + len(marks) + 2):
                self.assertEqual(whole, validation._get_bounded_passage(line, 1, cap))

    def test_every_cut_preserves_complete_sentences_that_fit_both_limits(self):
        for sentence, tail in (
            ("The lamp stayed on.", " I left."),
            ("I met Dr. A.", " Then, we left."),
            ("I met Dr. E\u0301.", " However, she stayed."),
            ("I met Dr. A.", ' ["He’ll call."]'),
            ("I met Dr. J.", "“We’ll see.”"),
            ("I met Dr. J.", " “\ufe0fThen, we left.”"),
            ("I met Dr. J.", " “He’s already left.”"),
            ("I met Dr. A.", " 「Sheʼs ready.」"),
            ("I met Dr. A.", " (He's ready.)"),
            ("I met Dr. A.", " „She’s ready.“"),
            ("I met Dr. A.", " He's checking the lamp."),
            ("I met Dr. A.", " Heʼs checking the lamp."),
            ("I met Dr. A.", " When, if ever, will she arrive?"),
            ("I met Dr. A.", "'Then go.'"),
            ("I met Dr. A.", " ＂She’s ready.＂"),
            ("Press A.", '"(She’s ready.)"'),
            ("Press A.)", '"Then wait."'),
            ("Pulsa A.", '"¿Ya estás lista?"'),
            ("Press A.", " It's time to start."),
            ("Press A.", " If, after the beep, it still blinks, call me."),
            ("Press A.", " 2 seconds later, the light turns green."),
            ("Press A.", '"Then wait."'),
            ("Pulsa A.", " ¿Ya estás lista?"),
            ("Pulsa A.", " ¡Ya está!"),
            ("Press A.", " ٣ seconds later, it blinked."),
            ("走吧!”", "3分钟后见。"),
            ("走吧!)", "3分钟后见。"),
            ("走吧…", "3分钟后见。"),
            ("走吧...”", "3分钟后见。"),
            ("走吧．", "明天见。"),
            ("待って｡", "またね｡"),
            ("가자!", "2분 후에 봐요."),
            ("ไปเลย!", "3 นาที"),
            ("กดA?", "ไปเลย!"),
            ("いこか\u3099A.", "またね。"),
            ("သွားစို့A.", "မနက်!"),
            ("ទៅ!", "3 នាទី"),
            ("ໄປ!", "2 ນາທີ"),
            ("चलो।", "फिर आना।"),
            ("चलो॥", " फिर आना।"),
            ("چلو۔", " پھر آنا۔"),
            ("هل أنت جاهز؟”", " سنذهب الآن."),
            ("请按A.", "现在可以出发了。"),
            ("走吧!", "3分钟后见。"),
            ("就按3!", "我等你。"),
            ("就按A?", "我等你。"),
            ("走吧!", "OK，我们出发。"),
            ("هل أنت جاهز؟", " سنذهب الآن."),
            ("I met Dr. J.", " Yes, I did."),
            ("I met Dr. J.", " Then."),
            ("We left the U.S.", " " * 300 + "«Then?»"),
            ("I packed ink, etc.", " Then!"),
            ("We left at 5 p.m.", " ‘They’ll go.’"),
            ("走吧!", "明天见。"),
            ("「もう行くよ?」", "「早く！」"),
            ("가자!", "“여기요.”"),
            ("각?", "나중에요."),
            ("ｶﾞ?", "もう一度。"),
            ("走吧?!", "ｶﾞﾝﾊﾞﾚ!"),
            ("行こう!", '"またね。"'),
            ('Come back!")', ' "You can go."'),
            ('"行こう!"', '次に行こう。'),
        ):
            for first in ("", "Wait. "):
                whole = first + sentence
                line = whole + tail
                for cap in range(len(line) + 3):
                    result = validation._get_bounded_passage(line, 1, cap)
                    self.assertTrue(line[:cap].startswith(result), (line, cap, result))
                    self.assertLessEqual(validation.get_spoken_length(result), 500)
                    for prefix in (first.rstrip(), whole, line):
                        if cap >= len(prefix):
                            self.assertTrue(result.startswith(prefix), (line, cap, result))
                # Let the spoken limit fall exactly after the same complete sentence.
                count, extra = divmod(500 - validation.get_spoken_length(whole), 4)
                exact = "灯" * count + "x" * extra + whole
                self.assertEqual(500, validation.get_spoken_length(exact))
                self.assertEqual(exact, validation._get_bounded_passage(exact + tail, 1, 500))

    def test_no_cut_ends_at_an_opening_mark(self):
        openers = [chr(i) for i in range(sys.maxunicode + 1) if unicodedata.category(chr(i)) in ("Pi", "Ps")]
        for mark in [*openers, '"', "'", "＂", "＇", "¿", "¡"]:
            for word, gap in (("", ""), ("Hold", " "), ("Hold", " [\t"), ("Say:", ""), ("灯", "")):
                prefix = word + gap + mark + "\ufe0f"
                line = prefix + "word closing."
                for cap in range(len(line) + 3):
                    result = validation.get_bounded_sample(line, cap, latest_boundary=True)
                    if len(word) <= cap < len(prefix + "word"):
                        self.assertEqual(word, result, (line, cap, result))
                    self.assertFalse(len(word) < len(result) <= len(prefix), (line, cap, result))
        for whole in ('Say "hello"', "Say 'hello'", "O'Neil", "Read James'", "Pay (1,200)", '"Go!"'):
            self.assertEqual(whole, validation.get_bounded_sample(whole + " Next.", len(whole)))
        # Without an earlier matching quote the mark introduces the next word.
        for word, tail in (("Wait", '"שׁם'), ("灯", '"שׁם'), ("灯", "'well-known"), ("Hold", '"inside')):
            for offset in range(1, len(tail)):
                self.assertEqual(word, validation.get_bounded_sample(word + tail, len(word) + offset))
        self.assertEqual("Hold", validation.get_bounded_sample("Hold \u0600[inside]", 7))
        for mark in ('"', "'"):
            for prefix in ("灯亮了。", "灯亮了!", "Hold ", "Say:"):
                self.assertEqual(prefix.rstrip(), validation.get_bounded_sample(
                    prefix + mark + "明天见。", len(prefix) + 1))

    def test_contraction_and_possessive_boundaries_after_an_initial(self):
        whole = "Wait. I met Dr. A."
        for apostrophe in "'’ʼ":
            for opener in ('"', "“", "„", "「", "(", "[", "«"):
                for tail in (" ready.", ", in fact, here.", "!", "?", "…", "”", "'", "】", "۔", ""):
                    line = whole + " " + opener + "She" + apostrophe + "s" + tail
                    self.assertEqual(whole, validation._get_bounded_passage(line, 1, len(whole)), line)
            for tail in (" deputy.", " missing deputy.", " training center.", "-Huang arrived.", "mith arrived."):
                line = whole + " He" + apostrophe + "s" + tail
                self.assertEqual("Wait.", validation._get_bounded_passage(line, 1, len(whole)), line)
            for tail in (" waiting.", " waiting for us.", " training the new pilots.", " been here."):
                line = whole + " He" + apostrophe + "s" + tail
                self.assertEqual(whole, validation._get_bounded_passage(line, 1, len(whole)), line)
            for tail in ("-Huang", "‐Huang", "mith", "\u0301mith"):
                line = whole + " (He" + apostrophe + "s" + tail + ")"
                self.assertEqual("Wait.", validation._get_bounded_passage(line, 1, len(whole)), line)

    def test_mixed_stops_keep_internal_points_names_and_urls_intact(self):
        for point in ".．․﹒":
            self.assertEqual("灯", validation.get_bounded_sample("灯" + point + "５９", 2))
        for word, tail in (
            ("Dr.", " 2 seconds later."), ("Figure No.", " 2 is here."), ("Dr. A.", " He-Chen."),
            ("Dr. A.", " He's deputy."), ("Dr. A.", " I. Smith."), ("Dr. A.", " Smith."),
            ("3.", "5分钟"), ("3．", "5分钟"), ("a.", "b"), ("a．", "b"), ("v2.", "0.1"),
            ("https://example.", "com"), ("https://a.net/p?", "q=1"), ("https://a.net/p?", "搜索=1"),
            ("foo!", "bar"), ("foo?", "bar"), ("I think…", " we could go."), ("走吧!", "”3分钟后见。"),
        ):
            phrase = "Wait. " + word
            self.assertEqual("Wait.", validation._get_bounded_passage(phrase + tail, 1, len(phrase)), (word, tail))

    @given(st.sampled_from((*"؟۔।॥｡．։።။៕‼⁇", "‼\ufe0f?", "?⁉\ufe0f")), st.sampled_from(("", "”", "】", "）", "\ufe0f」")))
    @example("؟", "")
    @example("।", "”")
    @example("．", "\ufe0f」")
    @example("‼\ufe0f?", "」")
    def test_multilingual_stops_keep_source_offsets(self, stop, closer):
        prefix = "Wait. Read the sign" + stop + closer
        self.assertEqual(prefix, validation._get_bounded_passage(prefix + " Then go.", 1, len(prefix)))

    def test_every_cut_keeps_fitting_words_numbers_and_graphemes_around_punctuation(self):
        for token in ("word", "O’Connor", "well-known", "cafe\u0301", "S:t", "Dr.King", "J", "3.1", "3.14", "1,234",
                      "1.2e−3", "1 000 kg", "$12.50", "12 %", "(€1 000,50)", "👩🏽\u200d🚀", "🇩🇰", "か\u3099"):
            for ending in (".", ",", ";", ":", "!", "?", "…", "...", '"', "”", "]", ")", ".”)", "…】"):
                whole = "See " + token
                phrase = whole + ending
                text = phrase + " Then."
                # Only these source offsets are between complete tokens.
                valid = {0, 3, len(whole), len(phrase), len(text) - 1, len(text)}
                if ending == ".”)":
                    valid.update((len(whole) + 1, len(whole) + 2))
                for cut in range(len(text) + 3):
                    result = validation.get_bounded_sample(text, cut, latest_boundary=True)
                    self.assertIn(len(result), valid, (text, cut, result))
                    self.assertTrue(text[:cut].startswith(result), (text, cut, result))
                    expected = max((s for s in ("", "See", whole, phrase) if len(s) <= cut), key=len)
                    self.assertTrue(result.startswith(expected), (text, cut, result))

    def test_punctuation_with_marks_or_spacing_does_not_cost_the_previous_word(self):
        for word in ("moss", "cafe\u0301", "O’Connor", "J", "3.14", "1 000 kg"):
            whole = "See " + word
            for next_char in ("灯", "👋"):
                self.assertEqual(whole, validation.get_bounded_sample(whole + next_char, len(whole)))
            for ending in ("\u202f!", " ;", "\u00a0»", ",\u200e", "，\ufe0f", ")\u200e", "\u202f…"):
                phrase = whole + ending
                for limit in range(len(whole), len(phrase) + 2):
                    self.assertEqual(whole if limit < len(phrase) else phrase, validation.get_bounded_sample(
                        phrase + " Then go.", limit), (word, ending, limit))
        for amount in ("(1,200)", "($1,200.50)", "(123)", "(123%)", "£(1,200.50)"):
            phrase = "Say now " + amount
            self.assertEqual(phrase, validation.get_bounded_sample(phrase + " soon", len(phrase)))

    def test_sentence_ends_wrap_initials_abbreviations_and_numbers(self):
        for words in ("I spoke to Mr. J.", "I spoke to Dr. A.", "We left the U.S.", "It was 3.14.",
                      "I packed pens, etc.", "We left at 5 p.m.", "We chose Elm Inc.", "I met Dr. E\u0301.",
                      "We invited Smith Jr.", "We walked 50 ft."):
            for closing in ("", "”", ")]", "』"):
                phrase = "Wait. " + words + closing
                for gap in (" ", " " * 300):
                    text = phrase + gap + "Then we left."
                    for offset in (-1, 0, 1):
                        self.assertEqual("Wait." if offset < 0 else phrase, validation.get_bounded_sample(
                            text, len(phrase) + offset, latest_boundary=True), (text, offset))
        for continuation in ("Dr. Smith", "Mr. Who", "St. John", "U.S. Army", "Dr. A. I. Smith",
                             "Dr. J. He-Chen", "Dr. J. He’s", "Dr. J. Heron", "Dr. J. she"):
            phrase = "Wait. I saw " + continuation
            self.assertEqual("Wait.", validation.get_bounded_sample(
                phrase + " today.", phrase.rindex(" "), latest_boundary=True), phrase)
        for words in ("Dr. E\u0301.", "U.S.", "No.", "Jr.", "I met Dr. J."):
            phrase = "Wait. " + words
            for tail in (" I. Smith", " He-Chen", " He’s", " Smith", " She\u0301ran"):
                self.assertEqual("Wait.", validation.get_bounded_sample(
                    phrase + tail, len(phrase), latest_boundary=True), (words, tail))

    def test_spoken_budget_keeps_the_last_complete_token_before_punctuation(self):
        for token in ("lamp", "cafe\u0301", "O’Connor", "3.14", "€1 000", "12 kg", "Mr. J.", "U.S."):
            whole = "灯" * 120 + "x" * (19 - validation.get_spoken_length(token)) + " " + token
            self.assertEqual(500, validation.get_spoken_length(whole))
            tails = (" Then go.", "” Then go.") if token.endswith(".") else (
                ". Then go.", ", then go.", "… Then go.", "” Then go.")
            for tail in tails:
                line = whole + tail
                for limit in (len(whole), len(whole) + 1, 500):
                    result = validation._get_bounded_passage(line, 12, limit)
                    self.assertLessEqual(validation.get_spoken_length(result), 500, (token, tail, limit))
                    self.assertEqual(whole, result, (token, tail, limit))

    @given(st.sampled_from([".", "!", "?"]), st.sampled_from(["", '"', "”", ")", "]"]),
           st.characters(categories=("Lu", "Ll", "Nd")))
    @example(".", "", "5")
    def test_character_limit_cannot_turn_internal_punctuation_into_a_sentence_end(self, mark, closer, letter):
        prefix = "Wait. Take 12" + mark + closer
        self.assertEqual("Wait.", validation.get_bounded_sample(
            prefix + letter, len(prefix), latest_boundary=True))

    @given(st.sampled_from(["灯", "か", "カ", "한"]), st.integers(1, 499))
    @example("灯", 216)
    @example("한", 216)
    def test_dense_prefix_before_punctuation_fills_but_never_exceeds_the_budget(self, letter, count):
        line = letter * count + "。" * (500 - count)
        # Each letter costs four units. Only the remaining units can hold punctuation.
        expected = letter * min(count, 125) + "。" * max(0, 500 - 4 * count)
        self.assertEqual([expected], validation.get_ref_choice_candidates([line]))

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
    @example(["x" * 700], 12, 500)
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
        # All nonblank fixtures have a complete prefix except an oversized single word.
        usable = [line.strip() for line in lines if line.strip()
                  and not (line.isascii() and line.isalnum() and len(line) > high)]
        self.assertEqual(bool(candidates), bool(usable))
        pieces = [validation._get_bounded_passage(line, low, high) for line in usable]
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
