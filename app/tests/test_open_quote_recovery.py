"""Speech with a missing closer, and the limits of a marks-only recovery."""
import unittest

import dialogue_spans as ds
import pass_quality as pq
import three_pass_generate as tp


def rows(*parts):
    return [{"type": kind, "text": text} for kind, text in parts]


class OpenQuoteTests(unittest.TestCase):
    def assert_unvouched(self, source):
        for policy in (True, False):
            analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=policy)
            self.assertTrue(tp.is_marks_split_unvouched(analysis))
            for mode in ("auto", "lexical", "quotes"):
                self.assertEqual("quote_forced" if mode == "quotes" else None,
                                 tp.quote_regions_decision(mode, source, analysis, auto_quote_roles=policy)[1])

    def assert_certified(self, source, expected):
        analysis = pq.analyze_outer_quote_regions(source)
        self.assertFalse(tp.is_marks_split_unvouched(analysis))
        for mode in ("auto", "lexical", "quotes"):
            self.assertEqual((expected, "quote_presegmented"), tp.quote_regions_decision(mode, source, analysis))

    def test_second_corner_opener_leaves_the_tag_outside(self):
        for left, right in (("「", "」"), ("『", "』"), ("“", "”")):
            source = f"{left}もう時間がない。{left}わかっているよ。{right}と太郎が急いだ。"
            truth = rows(("SPOKEN", "もう時間がない。"), ("SPOKEN", "わかっているよ。"), ("NARRATOR", "と太郎が急いだ。"))
            with self.subTest(left=left):
                analysis = pq.analyze_outer_quote_regions(source)
                self.assertEqual(truth, analysis["regions"])
                self.assertTrue(pq.validate_segment_quality(source, truth, analysis)["passed"])
                later = source + f"{left}次。{right}"
                self.assertEqual(truth, pq.split_outer_quote_regions(later)[:3])
                wrong = rows(("SPOKEN", "".join(r["text"] for r in truth)))
                self.assertFalse(pq.validate_segment_quality(source, wrong, analysis)["passed"])
                nested = f"{left}彼は。{left}そう。{right}と答えた。{right}と話した。"
                self.assertEqual(["彼は。そう。と答えた。", "と話した。"],
                                 [r["text"] for r in pq.split_outer_quote_regions(nested)])

    def test_narration_after_a_blank_line_needs_a_closer(self):
        for gap in ("\n\n", "\r\n \r\n", "\u2029", "\u2028\n"):
            with self.subTest(gap=gap):
                self.assert_unvouched(f"王明喊道：“快躲开！{gap}石块滚落下来。")
        self.assert_certified("“Line one.\n\nLine two.” she said.",
                              rows(("SPOKEN", "Line one."), ("SPOKEN", "Line two."), ("NARRATOR", "she said.")))
        self.assertFalse(tp.is_marks_split_unvouched(pq.analyze_outer_quote_regions("“Wait!")))

    def test_plain_space_french_opener_matches_nonbreaking_space(self):
        for pad in (" ", "\xa0", "\u202f"):
            source = f"«{pad}Attends une seconde, cria-t-il.\nPuis elle répondit : «{pad}Je suis déjà prête.{pad}»"
            with self.subTest(pad=pad):
                self.assertEqual(["Je suis déjà prête."],
                                 [source[a:b] for a, b in ds.spoken_spans(source, "paired_quotes")])
                self.assertEqual("Je suis déjà prête.", pq.split_outer_quote_regions(source)[-1]["text"])

    def test_guillemets_across_lines_accept_the_truthful_split(self):
        for left, right, speech, tag, reply, tail in (
                ("»", "«", "Ich bleibe hier,", "sagte Karl.", "Gut", ", antwortete Lea."),
                ("«", "»", "Aspetta,", "disse Carlo.", "Va bene", ", rispose Maria."),
                ("«", "»", "Постой,", "сказал он.", "Хорошо", ", ответила она."),
                ("«", "»", "Espera,", "dijo Carlos.", "Bien", ", respondió Ana.")):
            with self.subTest(tag=tag):
                source = f"{left}{speech} {tag}\n{left}{reply}{right}{tail}"
                self.assert_unvouched(source)
                analysis = pq.analyze_outer_quote_regions(source)
                truth = rows(("SPOKEN", speech), ("NARRATOR", tag), ("SPOKEN", reply), ("NARRATOR", tail))
                self.assertEqual(truth[-2:], analysis["regions"][-2:])
                self.assertTrue(pq.validate_segment_quality(source, truth, analysis)["passed"])
                self.assertFalse(pq.validate_segment_quality(source, truth[:2] + rows(
                    ("SPOKEN", reply + tail)), analysis)["passed"])

        # An earlier hard wrap cannot prove the outer speech has ended.
        wrapped = "«Se lo digo\ncon estas palabras: «ven aquí» y después te vas."
        self.assertEqual(1, pq.analyze_outer_quote_regions(wrapped, allow_open_end=True)["final_depth"])

    def test_skip_refuses_unverified_dash_lines(self):
        for source in ("—No volveré —había respondido.", "— Je viens —disait—, mais attends, dit Emma.",
                       "— Quelle folie ! s'écria-t-elle. Ne fais pas cela.", "— Go — in the rain."):
            with self.subTest(source=source):
                self.assert_unvouched(source)
        for source in ("— Quelle folie ! s'écria-t-elle.", "— Sì, disse Marco.", "— Sim, disse ele.", "— Да, сказал он."):
            self.assertFalse(tp.is_marks_split_unvouched(pq.analyze_outer_quote_regions(source)))

    def test_tag_before_reopening_is_unvouched_in_all_styles(self):
        for left, right in ds.PAIRED:
            with self.subTest(left=left, right=right):
                self.assert_unvouched(f"{left}Go on, Tom asked.\n\n{left}Then we stopped,\n\n{left}Keep moving.{right}")
                clean = f"{left}We walked on.\n\n{left}Then we stopped.{right}"
                analysis = pq.analyze_outer_quote_regions(clean)
                self.assertFalse(tp.is_marks_split_unvouched(analysis))
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("quotes", clean, analysis)[1])

    def test_english_tag_at_repair_or_continuation(self):
        for source in ("“Then! he said.\n\n“Every day!” Jem called.", "“An’ ‘courtin’! – Jo said.",
                       "“Go home he said.\n\n“Yes!” Ma said.", "“Hurry, the old man asked quietly.",
                       "“Go home he said. “Yes!” Ma said."):
            with self.subTest(source=source):
                self.assert_unvouched(source)

    def test_low_quotes_with_reporting_tags(self):
        for first, second in (("Geh heim sagte er.", "„Ja!“ sagte Ma."),
                              ("Geh heim, sagte er.", "„Ja!“, sagte Ma."),
                              ("Idź do domu, powiedział.", "„Tak!” – powiedziała Ma.")):
            with self.subTest(first=first):
                self.assert_unvouched(f"„{first}\n\n{second}")
        self.assert_certified("„Wir gingen heim.\n\n„Dann schliefen wir“, sagte er.",
                              rows(("SPOKEN", "Wir gingen heim."), ("SPOKEN", "Dann schliefen wir"),
                                   ("NARRATOR", ", sagte er.")))

    def test_digit_ended_german_speech_requires_a_tag(self):
        for tag in (", sagte sie.", ", fragte Karl.", " antwortete er."):
            with self.subTest(tag=tag):
                self.assert_certified("„Wir treffen uns um 6“" + tag,
                                      rows(("SPOKEN", "Wir treffen uns um 6"), ("NARRATOR", tag.strip())))
        for source in ("„Wir treffen uns um 6“", "„Das Brett ist 6“ breit.", "„Wir gehen um 6“, sagte ich.",
                       "„Mam deskę 6” szeroką” powiedział."):
            with self.subTest(source=source):
                self.assert_unvouched(source)

    def test_spaced_ellipsis_closer_cannot_vouch_for_the_next_paragraph(self):
        self.assert_unvouched("She sang “Fall down, fall down . . . “\n\nThe lights went down.")

    def test_inner_line_owns_its_tag(self):
        first = "I met him at the gate. ‘Never,’ said I."
        self.assert_certified(f"“{first}\n\n“Then we left,” she said.",
                              rows(("SPOKEN", first), ("SPOKEN", "Then we left,"), ("NARRATOR", "she said.")))
        self.assert_unvouched("“I said ‘Never.’ Go home he said.\n\n“Yes!” Ma said.")

    def test_reopened_unclosed_speech_cannot_be_narrated_by_paragraph(self):
        first = "“Hold on, I told him, ‘do not go’ and then he said,"
        second = "“ ‘Well,’ says he, ‘come back tomorrow.’"
        source = first + "\n\n" + second
        analysis = pq.analyze_outer_quote_regions(source)
        for parts in ((first, second), (first[1:], second[1:].strip())):
            with self.subTest(parts=parts):
                wrong = rows(*[("NARRATOR", s) for s in parts])
                self.assertFalse(pq.validate_segment_quality(source, wrong, analysis, auto_quote_roles=True)["passed"])
        truth = rows(("SPOKEN", first[1:]), ("SPOKEN", second[1:].strip()))
        self.assertTrue(pq.validate_segment_quality(source, truth, analysis, auto_quote_roles=True)["passed"])
        damaged = "She sang “Fall down . . . “\n\nThe lights went down.\n\n“We close at ten, Mara said."
        truth = rows(("NARRATOR", "She sang"), ("SPOKEN", "Fall down . . ."), ("NARRATOR", "The lights went down."),
                     ("SPOKEN", "We close at ten,"), ("NARRATOR", "Mara said."))
        self.assertTrue(pq.validate_segment_quality(
            damaged, truth, pq.analyze_outer_quote_regions(damaged), auto_quote_roles=True)["passed"])

    def test_curly_term_in_straight_speech(self):
        source = '"He called it “home” then," Tom said.'
        self.assert_certified(source, rows(("SPOKEN", "He called it home then,"), ("NARRATOR", "Tom said.")))

    def test_numeric_term_cannot_certify_a_mismatched_close(self):
        self.assert_unvouched('“He wrote "aged 12" on it,” Tom said.')
        self.assertFalse(tp.is_marks_split_unvouched(pq.analyze_outer_quote_regions('“Hello," she said, "bye.”')))

    def test_wraps_and_paragraph_breaks(self):
        for gap in ("\n\n", "\u2029", "\u2028\u2028", "\u2028\n", "\n", "\u2028"):
            source = f"“The speech never closes{gap}Mara went home. “Go,” she said."
            with self.subTest(gap=gap):
                parts = pq.split_outer_quote_regions(source)
                self.assertEqual("The speech never closes" if ds.BLANK_LINE.search(gap)
                                 else source[1:source.rindex("“")].strip(), parts[0]["text"])

    def test_tag_identity_stops_at_paragraphs_and_questions(self):
        for gap in ("\n", "\u2028", "\u2029", "\u2028\n", "\n\n", "?", "？"):
            with self.subTest(gap=gap):
                same = pq._quote_source_matches_tag({"tokens": ["doctor"], "det": "the"}, ["the", "judge"],
                                                    "The doctor was the judge." + gap + "He spoke.")
                self.assertEqual(gap in ("\n", "\u2028"), same)

    def test_repeated_nested_term_belongs_to_its_source_position(self):
        source = "‘I said “go” before dawn. Another.’ “go”"
        truth = rows(*[("SPOKEN", s) for s in ("I said", "“go”", "before dawn. Another.", "go")])
        for analysis in (None, pq.analyze_outer_quote_regions(source)):
            self.assertTrue(pq.validate_segment_quality(source, truth, analysis)["passed"])
            wrong = truth[:-1] + rows(("SPOKEN", "“go”"))
            self.assertFalse(pq.validate_segment_quality(source, wrong, analysis)["passed"])

    def test_prose_is_not_a_printed_cue(self):
        for prefix, quote in (("Translation:", "Go!"), ("Says Mira:", "Wait!"), ("CHAPTER ONE:", "The Return"),
                              ("In English:", "Good day!"), ("From The Post:", "Fine!"), ("Again:", "Run!"),
                              ("Anne", "had never seen a brighter day."), ("Rusty", "weatherproof.")):
            with self.subTest(prefix=prefix):
                source = f"{prefix} “{quote}” Then rain."
                self.assertEqual({"type": "NARRATOR", "text": prefix}, pq.split_outer_quote_regions(source)[0])
        for cue in ("The Judge:", "Coroner:", "Emily:", "Anne"):
            self.assertEqual(cue.rstrip(":"), pq.split_outer_quote_regions(f"{cue} “Wait!”")[0]["source_label"])

    def test_skip_keeps_failed_state_or_saves_a_proven_german_close(self):
        from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads

        for source, expected in (("“Go on, Tom asked.\n\n“Then we left.”", None),
                                 ("— Quelle folie ! s'écria-t-elle. Ne fais pas cela.", None),
                                 ("王明喊道：“快躲开！\n\n石块滚落下来。", None),
                                 ("„Wir treffen uns um 6“, sagte sie.",
                                  rows(("SPOKEN", "Wir treffen uns um 6"), ("NARRATOR", ", sagte sie.")))):
            with self.subTest(source=source):
                harness = _Harness({}, config=_config(force_segment_llm=True), source_text=source)
                self.addCleanup(harness.close)
                command, *_ = harness.admit()
                self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
                before = harness.snapshot()
                response = harness.api("post", "/api/generate_script/skip", {"chunk": 1})
                if expected is None:
                    self.assertEqual(422, response.status_code, response.text)
                    self.assertEqual("unvouched_quote_split", response.json()["detail"]["findings"][0]["code"])
                    self.assertEqual(before, harness.snapshot())
                else:
                    self.assertEqual(200, response.status_code, response.text)
                    saved = tp.load_generation_delta_checkpoint(harness.artifact_paths()["checkpoint"])
                    self.assertEqual(1, saved["chunks_done"])
                    self.assertEqual(expected, saved["segmented"])
