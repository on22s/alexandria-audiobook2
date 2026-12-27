"""Shared quote marks in Step 1, the source map and recovery. Synthetic text only."""
import unittest

import dialogue_spans as ds
import pass_quality as pq
import three_pass_generate as tp
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY
import sylphiette_segment_step


def rows(*parts):
    return [{"type": "NARRATOR" if i % 2 else "SPOKEN", "text": part}
            for i, part in enumerate(parts)]


class NestedQuotePairingTests(unittest.TestCase):
    def assert_certified(self, source, expected):
        analysis = pq.analyze_outer_quote_regions(source)
        self.assertEqual([], analysis["repairs"])
        self.assertEqual(expected, analysis["regions"])
        for mode in ("auto", "lexical", "quotes"):
            self.assertEqual((expected, "quote_presegmented"),
                             tp.quote_regions_decision(mode, source, analysis), mode)

    def test_scene_continuation_keeps_the_title_and_measurement_inside(self):
        for speech in ("„He read “Home” again,”", "„He read “Home” again,“", "„Es ist 6“ breit“", "„Hallo“"):
            with self.subTest(speech=speech):
                source = f"‘Rain fell.\n\n* * *\n\nShe said {speech} and left.’ 'Who called?' Ada asked."
                spans = pq.get_single_quoted_speech_spans(source)
                self.assertEqual([source[1:source.index("’")], "Who called?"],
                                 [source[a:b] for _, a, b, _ in spans])

    def test_the_evidence_walk_keeps_the_whole_quote(self):
        # The English opener is at even offset 8 (#2985, S9).
        for speech in ("„We saw “Home” again,”", "„Es ist 6“ breit!“", "„Hallo“"):
            with self.subTest(speech=speech):
                source = speech + " Ma said."
                self.assertEqual([(0, len(speech) - 1)], pq._paired_quote_intervals(source, 0, len(source)))
                self.assertEqual([("quote", speech[1:-1], "“”." if speech.endswith("!“") else "“”"),
                                  ("plain", " Ma said.")], pq._split_nested_quote_segments(source))

    def test_a_guillemet_title_settles_the_term_but_not_the_unclosed_speech(self):
        # A guillemet cannot take the Polish closer (#2985, S2).
        source = "„He read «‘courtin’ an’ singin’» all night, Ma said."
        self.assertEqual([(source.index("«"), source.index("»"))],
                         pq._scan_single_quoted_speech_spans(source)[-1])
        analysis = pq.analyze_outer_quote_regions(source)
        self.assertFalse(analysis["uncertain_single_quoted_speech"])
        self.assertTrue(tp.is_marks_split_unvouched(analysis))

    def test_nested_titles_leave_the_tag_outside(self):
        for speech in ("«We read “Home” again,»", "»We read “Home” again,«", "«We read „Home” again,»",
                       "“We read „Home“ again,”", "„We read „Home“ again,”", "„We read “Home” again,”"):
            with self.subTest(speech=speech):
                self.assert_certified(speech + " Jem called.", rows("We read Home again,", "Jem called."))
        self.assert_certified("“„Home“!” Jem called. “Next,” Ma said.",
                              rows("Home!", "Jem called.", "Next,", "Ma said."))

    def test_an_unclosed_title_cannot_borrow_the_next_speech_closer(self):
        expected = rows("We read Home again,", "Jem called.", "Yes,", "Ma said.")
        for source, truth in (
                ("«We read “Home again,» Jem called. “Yes,” Ma said.", expected),
                ("»We read “Home again,« Jem called. “Yes,” Ma said.", expected),
                ("«We read “Home again,» Jem called. «Go,» Ma said. “Yes,” Jo said.",
                 rows("We read Home again,", "Jem called.", "Go,", "Ma said.", "Yes,", "Jo said.")),
                ("«We read “Home again,» Jem called.\n\n“Yes,” Ma said.", expected)):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source)
                self.assertEqual(truth, analysis["regions"])
                self.assertEqual((None, None), tp.quote_regions_decision("auto", source, analysis))
                for mode in ("lexical", "quotes"):
                    self.assertEqual((truth, "quote_presegmented"), tp.quote_regions_decision(mode, source, analysis))

    def test_the_source_map_counts_each_outer_speech_once(self):
        for speech in ("„We read “Home” again,”", "“We read „Home” again,”", "„“Home” is what we read,”",
                       "„We read „Home“ again,”", "„We read “Home” and “Away” again,”"):
            with self.subTest(speech=speech):
                source = speech + " Jem called."
                self.assertEqual([(1, len(speech) - 1)], ds.spoken_spans(source, "paired_quotes"))
                for count in (4, 5):
                    book = " ".join([source] * count)
                    self.assertEqual(count, ds._count_convention_pairs(book))
                    self.assertEqual("paired_quotes" if count == 5 else None, ds.detect_convention(book))
        self.assertEqual([], ds.spoken_spans("„“Hi”", "paired_quotes"))

    def test_each_polish_speech_keeps_its_own_closer(self):
        source = "„A” powiedziała. „B” powiedziała."
        truth = rows("A", "powiedziała.", "B", "powiedziała.")
        # A single letter can be a mention (#3076). The Polish boundaries
        # stay the same even when Auto asks the model for the roles.
        self.assertEqual((None, None), tp.quote_regions_decision("auto", source, pq.analyze_outer_quote_regions(source)))
        self.assert_certified("„Tak” powiedziała. „Nie” powiedziała.", rows("Tak", "powiedziała.", "Nie", "powiedziała."))
        for analysis in (None, pq.analyze_outer_quote_regions(source)):
            self.assertTrue(pq.validate_segment_quality(source, truth, analysis)["passed"])
            self.assertFalse(pq.validate_segment_quality(
                source, rows("A powiedziała. B powiedziała."), analysis)["passed"])
        mixed = source + " „Es ist 6“ breit“ sagte er."
        for text, expected in ((source, truth), (mixed, truth + rows("Es ist 6“ breit", "sagte er."))):
            analysis = pq.analyze_outer_quote_regions(text)
            self.assertEqual(expected, analysis["regions"])
            self.assertTrue(pq.validate_segment_quality(text, expected, analysis, auto_quote_roles=True)["passed"])
            for mode in ("lexical", "quotes"):
                self.assertEqual((expected, "quote_presegmented"), tp.quote_regions_decision(mode, text, analysis))
        self.assertEqual(["A", "B", "Es ist 6“ breit"], [mixed[a:b] for a, b in ds.spoken_spans(mixed, "paired_quotes")])
        self.assert_certified("„So then,” Ma said. „Then now,” Jo said.\n\n„Yes, “Home”!” he said.",
                              rows("So then,", "Ma said.", "Then now,", "Jo said.", "Yes, Home!", "he said."))

    def test_the_padded_closer_leaves_both_measurements_in_speech(self):
        text = "„Es ist 6“ x 8“ breit. “, sagte er."
        self.assertEqual(({23}, set(), {9, 14}), ds.classify_german_high_marks(text))
        self.assertEqual([(0, 23)], pq._paired_quote_intervals(text, 0, len(text)))
        self.assert_certified(text, rows("Es ist 6“ x 8“ breit.", ", sagte er."))
        self.assert_certified("„Es ist 6“ breit all night!“ he said.", rows("Es ist 6“ breit all night!", "he said."))

    def test_auto_checks_clear_straight_pairs_and_defers_on_ambiguous_marks(self):
        text = '"Run!" she called. "Stop!" he said.'
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertNotIn("auto_quote_spans", analysis)
        self.assertEqual([(0, 5, "SPOKEN"), (19, 25, "SPOKEN")], analysis.get("auto_quote_straight_defaults"))
        self.assertEqual("auto_quote_roles_agree", tp.quote_regions_decision(
            "auto", text, analysis, with_reason=True)[2])
        self.assertFalse(pq.validate_segment_quality(
            text, [{"type": "NARRATOR", "text": text}], analysis, auto_quote_roles=True)["passed"])
        # An older checkpoint may keep one narration row across a chunk
        # cut. Auto checks the split without rewriting that row layout.
        chunks = ['"Run!" she called.', 'It was late.']
        saved = rows("Run!", "she called. It was late.")
        self.assertTrue(pq.is_completed_prefix_matching(saved, chunks, 2, auto_quote_roles=True))
        self.assertFalse(pq.is_completed_prefix_matching(saved, chunks, 1, auto_quote_roles=True))
        for damaged in ('"Go, he said. "Stop.', '"We read "home" today," he said.'):
            with self.subTest(damaged=damaged):
                self.assertEqual((None, None), tp.quote_regions_decision(
                    "auto", damaged, pq.analyze_outer_quote_regions(damaged)))
        reopened = '"One.\n\n"Two.\n\n"Three."'
        self.assertEqual(([{"type": "SPOKEN", "text": t} for t in ("One.", "Two.", "Three.")], "quote_presegmented"),
                         tp.quote_regions_decision("auto", reopened, pq.analyze_outer_quote_regions(reopened)))
        named = 'He was known as "the Butcher" in the north. "Run," Mara said.'
        self.assertEqual(["NARRATOR", "SPOKEN"],
                         [role for _, _, role in pq.analyze_outer_quote_regions(named)["auto_quote_spans"]])
        for other in (pq.analyze_outer_quote_regions(text, auto_quote_roles=False),
                      pq.analyze_outer_quote_regions(text, auto_quote_roles=pq.LEGACY_AUTO_QUOTE_ROLES),
                      pq.analyze_outer_quote_regions('ALICE: "Go!"')):
            self.assertNotIn("auto_quote_straight_defaults", other)
            self.assertNotIn("auto_quote_spans", other)

    def test_auto_checks_only_the_plain_straight_speech_as_a_default(self):
        # A nested title needs the ordinary quote gate, which strips its marks.
        for source, reason in (('"We read Home again," Jem called.', "auto_quote_roles_agree"),
                               ('"We read „Home“ again," Jem called.', "auto_quote_roles_skipped_no_auto_quote_spans")):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source)
                self.assertEqual((rows("We read Home again,", "Jem called."), "quote_presegmented", reason),
                                 tp.quote_regions_decision("auto", source, analysis, with_reason=True))

    def test_deferred_speech_keeps_the_mechanical_prompt(self):
        params = tp.LLMGenParams(segmentation="auto")
        for source in ('"Run!"', "“Run!”"):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source)
                self.assertEqual((None, None), tp.quote_regions_decision("auto", source, analysis))
                self.assertEqual("BASE", tp.apply_segment_gate_controls("BASE", params, chunk=source))
                self.assertIsNone(pq.get_auto_quote_reply_spans(source, analysis, True))

    def test_deferred_speech_keeps_the_mechanical_repair_and_forecast(self):
        from unittest.mock import patch
        params = tp.LLMGenParams(segmentation="auto")
        for source in ('"Run!"', "\u201cRun!\u201d"):
            with self.subTest(source=source):
                with patch_family(THREE_PASS_FAMILY, "get_forecast_quote_entries",
                                  wraps=tp.get_forecast_quote_entries) as forecast:
                    plan = tp.get_three_pass_planning_entries(
                        source, {"chunk_size": 3000, "segmentation": "auto"}, params)
                self.assertEqual(0, forecast.call_count)
                self.assertEqual([{"type": "SPOKEN", "text": source}], plan[1])

                def reply(*args, **kwargs):
                    return kwargs["transform_entries"]([{"text": source, "type": "SPOKEN"}])
                with patch_family(THREE_PASS_FAMILY, "call_llm_for_entries", side_effect=reply):
                    result = sylphiette_segment_step._call_segment(None, "stub", source, "BASE", source, params, "SEGMENT", 0,
                                              None, quote_analysis=pq.analyze_outer_quote_regions(source))
                self.assertEqual([{"text": "Run!", "type": "SPOKEN"}], result["entries"])
                self.assertEqual(["stripped_dialogue_delimiters"], [c["code"] for c in result["changes"]])

    def test_deferred_speech_keeps_the_mechanical_failure_checkpoint(self):
        for source in ('"Run!"', "“Run!”"):
            with self.subTest(source=source):
                harness = _Harness({}, config=_config(custom_prompts=True), source_text=source)
                self.addCleanup(harness.close)
                command, *_ = harness.admit()
                self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
                saved = tp.load_generation_delta_checkpoint(harness.artifact_paths()["checkpoint"])
                self.assertEqual("segment_failed", saved["stage"])
                failed = saved["failed"]
                self.assertTrue(failed["attempts"])
                self.assertEqual({"pass": "segment", "chunk": 1, "chunks_total": 1, "source": source,
                                  "quoted_must_be_spoken": True, "unquoted_must_be_narrator": True,
                                  "failure_codes": ["api_error"], "stop_reason": "api_error",
                                  "attempts_omitted": 0, "rejection_evidence": []},
                                 {k: v for k, v in failed.items() if k != "attempts"})

    def test_empty_and_digit_ended_low_high_pairs_stay_unvouched(self):
        for source in ("„“Home we read «Pokój»! Jem called.", "„Wir treffen uns um 6“, dann gingen wir.",
                       "„Mam deskę 6” szeroką” powiedział.", "“So „Old Days“ it is 6” wide every day,” Ma said."):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source)
                for mode in ("auto", "lexical"):
                    self.assertEqual((None, None), tp.quote_regions_decision(mode, source, analysis))
                self.assertEqual("quote_forced", tp.quote_regions_decision("quotes", source, analysis)[1])
                self.assertTrue(tp.is_marks_split_unvouched(analysis))
        self.assert_certified("„Wir treffen uns um 6“, sagte sie.", rows("Wir treffen uns um 6", ", sagte sie."))
        self.assert_certified("„Wir treffen uns um sechs“, sagte sie.", rows("Wir treffen uns um sechs", ", sagte sie."))

    def test_a_lost_closer_cannot_turn_a_tag_into_speech(self):
        # The Polish title is closed. The English title is not. Keep
        # the tag out of the forced split even though Skip must refuse it.
        damaged = "«„Home” then “Away» he said."
        self.assertEqual(rows("Home then Away", "he said."), pq.analyze_outer_quote_regions(damaged)["regions"])
        for source in (damaged, "„Wait!” he said. “Wait. “No!” he said.”",
                       "„A” Ma said. „He read “Home!” Jem called.\n\n„Go!” Jo said.",
                       "„Look!” Ma said. „It is 6” wide, he said. „Yes!” Jo said.",
                       "“„Home“.” Ma said.\n\n“„Away.” he said.\n\n“Next!” Jo said."):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source)
                for mode in ("auto", "lexical"):
                    self.assertEqual((None, None), tp.quote_regions_decision(mode, source, analysis))
                self.assertEqual("quote_forced", tp.quote_regions_decision("quotes", source, analysis)[1])
                self.assertTrue(tp.is_marks_split_unvouched(analysis))

    def test_paste_and_skip_store_separate_tags(self):
        for action, source, truth in (
                ("inject", "„A” powiedziała. „B” powiedziała.", rows("A", "powiedziała.", "B", "powiedziała.")),
                ("skip", "«We read “Home again,» Jem called. “Yes,” Ma said.",
                 rows("We read Home again,", "Jem called.", "Yes,", "Ma said.")),
                ("skip", "„He read “Wojna”, then ‘courtin’ an’ «so» singin’ all night,” Ma said. „Fine,” he said.",
                 rows("He read Wojna, then ‘courtin’ an’ so singin’ all night,", "Ma said.", "Fine,", "he said."))):
            with self.subTest(action=action):
                harness = _Harness({}, config=_config(custom_prompts=True, force_segment_llm=True), source_text=source)
                self.addCleanup(harness.close)
                command, *_ = harness.admit()
                self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
                path = harness.artifact_paths()["checkpoint"]
                self.assertEqual("segment_failed", tp.load_generation_delta_checkpoint(path)["stage"])
                route = "/api/generate_script/" + action
                payload = {"chunk": 1}
                if action == "inject":
                    before = harness.snapshot()
                    bad = {**payload, "entries": rows("A powiedziała. B powiedziała.")}
                    self.assertEqual(422, harness.api("post", route, bad).status_code)
                    self.assertEqual(before, harness.snapshot())
                    payload["entries"] = truth
                response = harness.api("post", route, payload)
                self.assertEqual(200, response.status_code, response.text)
                saved = tp.load_generation_delta_checkpoint(path)
                self.assertEqual(1, saved["chunks_done"])
                self.assertEqual(truth, saved["segmented"])


class AmbiguousQuoteTests(unittest.TestCase):
    INCH = "«We read “Home again, it is 6” wide,» Jem called. “Yes,” Ma said."
    ELISION = "«An’ ‘courtin’! Jem called."
    TITLES = "«We read “Home again, and “Old Days” too,» Jem called."
    GUILLEMET = "“We read «Home again,” Jem called."
    STRAIGHT = '"He said "go" now," she said.'

    def assert_deferred(self, source):
        for policy in (True, False):
            analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=policy)
            for mode in ("auto", "lexical"):
                self.assertEqual((None, None), tp.quote_regions_decision(
                    mode, source, analysis, auto_quote_roles=policy))
            self.assertEqual("quote_forced", tp.quote_regions_decision("quotes", source, analysis)[1])
            self.assertTrue(tp.is_marks_split_unvouched(analysis))

    def test_a_damaged_low_quote_cannot_turn_its_words_into_a_label(self):
        for name in ("Big Wojna", "Old Days"):
            source = f"„Then “{name} “Home.” Ma said."
            analysis = pq.analyze_outer_quote_regions(source)
            self.assertIn(name, " ".join(row["text"] for row in analysis["regions"]))
            self.assert_deferred(source)
        alternate = '„Then “Big Wojna "Home." Ma said.'
        analysis = pq.analyze_outer_quote_regions(alternate)
        self.assertIn("Big Wojna", " ".join(row["text"] for row in analysis["regions"]))
        self.assert_deferred(alternate)
        padded = "„Ja “, sagte er."
        self.assertEqual((rows("Ja", ", sagte er."), "quote_presegmented"),
                         tp.quote_regions_decision("auto", padded, pq.analyze_outer_quote_regions(padded)))
        self.assertEqual("Big Wojna", pq.analyze_outer_quote_regions(
            "Big Wojna “Home.” Ma said.")["regions"][0]["source_label"])
        glued = "„Ja“sagte er."
        for mode in ("auto", "lexical", "quotes"):
            self.assertEqual((rows("Ja", "sagte er."), "quote_presegmented"),
                             tp.quote_regions_decision(mode, glued, pq.analyze_outer_quote_regions(glued)))

    def test_a_doubtful_closer_keeps_the_title_in_the_spoken_reply(self):
        source = "„Then “Big Wojna “Home.” Ma said."
        for mode in ("auto", "lexical", "quotes", "llm"):
            params = tp.LLMGenParams(segmentation=mode)
            policy = tp.get_segment_auto_quote_policy(params)
            analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=policy)
            if mode == "lexical":
                analysis = tp.classify_lexical_quote_regions(source, analysis)
            for reply, expected in ((rows("Then “Big Wojna “Home.", "Ma said."), True),
                                    (rows("Then Big Wojna Home.", "Ma said."), True),
                                    (rows("Then", "Big Wojna", "Home.", "Ma said."), False),
                                    (rows("Then “Big Wojna “Home. Ma said."), False)):
                with self.subTest(mode=mode, reply=reply):
                    result = tp.validate_segment_for_params(source, reply, params, quote_analysis=analysis)
                    self.assertEqual(expected, result["passed"], result["findings"])

    def _assert_inner_term_blocked(self, source, expected, merged=None):
        analysis = pq.analyze_outer_quote_regions(source)
        self.assertNotIn("inner_quote_terms", analysis)
        self.assertEqual(expected, analysis["regions"])
        self.assertEqual((expected, "quote_forced"), tp.quote_regions_decision("quotes", source, analysis))
        self.assert_deferred(source)
        if merged is not None:
            params = tp.LLMGenParams(segmentation="auto")
            self.assertTrue(tp.validate_segment_for_params(source, expected, params, quote_analysis=analysis)["passed"])
            self.assertFalse(tp.validate_segment_for_params(source, merged, params, quote_analysis=analysis)["passed"])

    def test_inner_term_branch_keeps_same_paragraph_name_title_in_speech(self):
        # Positive control (#3082): every guard in the #3017 inner-term branch holds.
        params = tp.LLMGenParams(segmentation="auto")
        for lead, name in (("Then ", "Big Wojna"), ("Then—", "Big Wojna"),
                           ("Then ", "Émile"), ("Then ", "Old Man River")):
            source = f"„{lead}“{name} “Home.” Ma said."
            with self.subTest(source=source):
                first = source.index("“")
                second = source.index("“", first + 1)
                analysis = pq.analyze_outer_quote_regions(source)
                expected = rows(f"{lead}“{name} “Home.", "Ma said.")
                self.assertEqual([(first, second + 1)], analysis.get("inner_quote_terms"))
                self.assertEqual(expected, analysis["regions"])
                self.assertEqual((expected, "quote_forced"), tp.quote_regions_decision("quotes", source, analysis))
                self.assert_deferred(source)
                self.assertTrue(
                    tp.validate_segment_for_params(source, expected, params, quote_analysis=analysis)["passed"])
                split_reply = rows(lead.strip(), name, "Home.", "Ma said.")
                self.assertFalse(
                    tp.validate_segment_for_params(source, split_reply, params, quote_analysis=analysis)["passed"])

    def test_inner_term_branch_requires_opener_shaped_second_left_quote(self):
        # Guard 1 (#3082): after is not None, text[after] == "“", _is_straight_opener_shaped(text, after).
        self._assert_inner_term_blocked("„Then “Big Wojna.", rows("Then", "Big Wojna."))
        for source, merged in (
                ("„Then “Big Wojna 「Home.” Ma said.", rows("Then “Big Wojna 「Home.", "Ma said.")),
                ("„Then “Big Wojna“Home.” Ma said.", rows("Then “Big Wojna“Home.", "Ma said.")),
                ("„Then “Big Wojna “ Home.” Ma said.", rows("Then “Big Wojna “ Home.", "Ma said."))):
            with self.subTest(source=source):
                self._assert_inner_term_blocked(source, rows("Then", "Big Wojna", "Home.", "Ma said."), merged)

    def test_inner_term_branch_requires_right_double_quote_closer(self):
        # Guard 2 (#3082): close := next_quote_after(after) exists and text[close] == "”".
        for source, expected, merged in (
                ("„Then “Big Wojna “Home. Ma said.", rows("Then", "Big Wojna", "Home. Ma said."),
                 rows("Then “Big Wojna “Home. Ma said.")),
                ("„Then “Big Wojna “Home.“ Ma said.", rows("Then", "Big Wojna", "Home. Ma said."),
                 rows("Then “Big Wojna “Home.", "Ma said.")),
                ('„Then “Big Wojna “Home." Ma said.', rows("Then", "Big Wojna", "Home.", "Ma said."),
                 rows("Then “Big Wojna “Home.", "Ma said."))):
            with self.subTest(source=source):
                self._assert_inner_term_blocked(source, expected, merged)

    def test_inner_term_branch_stops_at_paragraph_break(self):
        # Guard 3 (#3082): close < paragraph_end_after(index + 1), both before after and before close.
        for source, expected, merged in (
                ("„Then “Big Wojna\n\n“Home.” Ma said.", rows("Then", "Big Wojna", "Home.", "Ma said."),
                 rows("Then “Big Wojna\n\n“Home.", "Ma said.")),
                ("„Then “Big Wojna “Home.\n\nEnd.” Ma said.",
                 rows("Then", "Big Wojna", "Home.") + rows("End.", "Ma said."),
                 rows("Then “Big Wojna “Home.\n\nEnd.", "Ma said."))):
            with self.subTest(source=source):
                self._assert_inner_term_blocked(source, expected, merged)

    def test_inner_term_branch_rejects_colon_cue_and_non_name_lead(self):
        # Guards 4a & 4b (#3082): ASCII/full-width colon cues and non-name leads stay outside speech.
        for lead in ("Big Wojna: ", "Big Wojna： ", "Big Wojna:", "we read ", "The ", "Big, Wojna "):
            source = f"„Then “{lead}“Home.” Ma said."
            with self.subTest(source=source):
                self._assert_inner_term_blocked(
                    source, rows("Then", lead.strip(), "Home.", "Ma said."),
                    rows(f"Then “{lead}“Home.", "Ma said."))
        self._assert_inner_term_blocked(
            "„Hallo “sagte er “Nein.”", rows("Hallo", "sagte er", "Nein."), rows("Hallo “sagte er “Nein."))

    def test_inner_term_outer_and_flush_guards(self):
        # Outer guard (#3082): depth == 1, index in german_closes, next char isalnum, opener-shaped index.
        for source, label in (("„Then “??? “Home.” Ma said.", "???"),
                              ("„Then“Big Wojna “Home.” Ma said.", "Big Wojna")):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source)
                expected = [{"type": "SPOKEN", "text": "Then"},
                            {"type": "SPOKEN", "text": "Home.", "source_label": label},
                            {"type": "NARRATOR", "text": "Ma said."}]
                self.assertNotIn("inner_quote_terms", analysis)
                self.assertEqual(expected, analysis["regions"])
                self.assertEqual((expected, "quote_presegmented"), tp.quote_regions_decision("auto", source, analysis))
        nested = pq.analyze_outer_quote_regions("«We said „Then “Big Wojna “Home.” Ma said.»")
        self.assertNotIn("inner_quote_terms", nested)
        self.assertFalse(nested.get("unverified_quote_split"))
        self.assertEqual(rows("We said Then Big Wojna Home. Ma said."), nested["regions"])
        digit_skip = pq.analyze_outer_quote_regions("„It is 6“” “Big Wojna “Home.” Ma said.")
        self.assertNotIn("inner_quote_terms", digit_skip)
        self.assertEqual([{"type": "SPOKEN", "text": "It is 6"},
                          {"type": "SPOKEN", "text": "Home.", "source_label": "Big Wojna"},
                          {"type": "NARRATOR", "text": "Ma said."}], digit_skip["regions"])
        # Flush guard (#3017, pass_quality.py:2590): doubtful_close blocks only its own unseparated run.
        self.assertEqual("Big Wojna",
                         pq.analyze_outer_quote_regions("Big Wojna “Home.” Ma said.")["regions"][0].get("source_label"))
        for sep in ("\n\n", "\u2029"):
            with self.subTest(sep=sep):
                self.assertEqual(
                    "Big Wojna",
                    pq.analyze_outer_quote_regions(
                        f"„Then “First{sep}Big Wojna “Home.” Ma said.")["regions"][2].get("source_label"))
        later = pq.analyze_outer_quote_regions('„Then “Big Wojna "Home." Ada “Next.” Jo said.')["regions"]
        self.assertNotIn("source_label", later[2])
        self.assertEqual("Ada", later[3].get("source_label"))

    def test_an_unpunctuated_tag_ends_the_low_quote_continuation(self):
        self.assert_deferred("„That is all he said.\n\n„Then we slept,” he said.")
        self.assert_deferred("„I know what he said.\n\n„Then we slept,” he said.")
        for next_line in ("„Yes!” Ma said.", "„„Home“!” Ma said."):
            with self.subTest(next_line=next_line):
                text = "„Go home he said.\n\n" + next_line
                self.assert_deferred(text)
                truth = rows("Go home", "he said.", "Yes!" if "Yes" in next_line else "Home!", "Ma said.")
                self.assertTrue(pq.validate_segment_quality(text, truth, pq.analyze_outer_quote_regions(text))["passed"])
        source = "„We went home.\n\n„Then we slept,” he said."
        expected = rows("We went home.") + rows("Then we slept,", "he said.")
        for mode in ("auto", "lexical", "quotes"):
            self.assertEqual((expected, "quote_presegmented"), tp.quote_regions_decision(
                mode, source, pq.analyze_outer_quote_regions(source)))

    def test_an_unpunctuated_tag_can_also_end_a_guillemet_speech(self):
        self.assert_deferred("«Go home he said.\n\n«Yes!» Ma said.")
        source = "«We went home.\n\n«Then we slept,» he said."
        expected = rows("We went home.") + rows("Then we slept,", "he said.")
        for mode in ("auto", "lexical", "quotes"):
            self.assertEqual((expected, "quote_presegmented"), tp.quote_regions_decision(
                mode, source, pq.analyze_outer_quote_regions(source)))

    def test_a_measurement_cannot_supply_the_only_closer(self):
        for source in ("“It is 6” wide Ma said.", "«It is 6” wide! – Jo said.", self.INCH):
            with self.subTest(source=source):
                self.assert_deferred(source)
        source = "“It is 6” wide,” Ma said."
        self.assertEqual((rows("It is 6” wide,", "Ma said."), "quote_presegmented"),
                         tp.quote_regions_decision("auto", source, pq.analyze_outer_quote_regions(source)))
        source = "“Run!” Feet pounded the floor."
        analysis = pq.analyze_outer_quote_regions(source)
        for mode in ("auto", "lexical", "quotes"):
            self.assertEqual((rows("Run!", "Feet pounded the floor."), "quote_presegmented"),
                             tp.quote_regions_decision(mode, source, analysis))
        self.assertFalse(tp.is_marks_split_unvouched(analysis))

    def test_an_unclosed_guillemet_or_title_cannot_swallow_a_tag(self):
        for source in (self.ELISION, "«“Home”. Ma said.", self.TITLES + " “Yes,” Ma said.",
                       self.GUILLEMET + " “Yes,” Ma said.", self.GUILLEMET + " «Yes,» Ma said."):
            with self.subTest(source=source):
                self.assert_deferred(source)
        self.assertEqual((rows("We read Home again, and Old Days too,", "Jem called."), "quote_presegmented"),
                         tp.quote_regions_decision("lexical", self.TITLES, pq.analyze_outer_quote_regions(self.TITLES)))
        source = "and that was all,» she said. «Yes,» Ma said."
        analysis = pq.analyze_outer_quote_regions(source, initial_depth=1)
        for mode in ("lexical", "quotes"):
            self.assertEqual((rows("and that was all,", "she said.", "Yes,", "Ma said."),
                              "quote_presegmented_continuation"), tp.quote_regions_decision(mode, source, analysis))
        self.assertFalse(tp.is_marks_split_unvouched(analysis))

    def test_skip_keeps_the_failed_checkpoint_for_ambiguous_marks(self):
        for source in (self.INCH, self.ELISION, self.TITLES + " “Yes,” Ma said.",
                       self.GUILLEMET + " “Yes,” Ma said.", self.GUILLEMET + " «Yes,» Ma said.", self.STRAIGHT):
            with self.subTest(source=source):
                harness = _Harness({}, config=_config(custom_prompts=True, force_segment_llm=True), source_text=source)
                self.addCleanup(harness.close)
                command, *_ = harness.admit()
                self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
                before = harness.snapshot()
                response = harness.api("post", "/api/generate_script/skip", {"chunk": 1})
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual(["unvouched_quote_split"], [f["code"] for f in response.json()["detail"]["findings"]])
                self.assertEqual(before, harness.snapshot())

    def test_a_straight_term_can_stay_in_the_spoken_row(self):
        for term, following in (('"go"', ""), ('"go"', ' "Wait!" he said.'), ('"go" and "run"', "")):
            speech = f"He said {term} now,"
            source = f'"{speech}" she said.' + following
            rest = rows("Wait!", "he said.") if following else []
            with self.subTest(source=source):
                analyzed = pq.analyze_outer_quote_regions(source)
                self.assertTrue(analyzed.get("nested_straight"))
                for analysis in (None, analyzed):
                    truth = rows(speech, "she said.") + rest
                    self.assertTrue(pq.validate_segment_quality(source, truth, analysis)["passed"])
                    wrong = rows(speech + " she said.") + rest
                    self.assertFalse(pq.validate_segment_quality(source, wrong, analysis)["passed"])
                self.assert_deferred(source)

    def test_auto_checks_other_roles_beside_a_nested_straight_term(self):
        params = tp.LLMGenParams(segmentation="auto")
        for speech in ('He said "go" now,', "Go,"):
            for tail, truth, wrong in (
                    ("'Run,' he said. 'Now.'",
                     rows(speech, "she said.", "Run,", "he said.", "Now."),
                     rows(speech, "she said. 'Run,' he said. 'Now.'")),
                    ('The sign read "Keep out." "Go," Ma said.',
                     rows(speech, "she said. The sign read Keep out.", "Go,", "Ma said."),
                     rows(speech, "she said. The sign read", "Keep out.") + rows("Go,", "Ma said."))):
                source = f'"{speech}" she said. {tail}'
                analysis = pq.analyze_outer_quote_regions(source)
                for reply, expected in ((truth, True), (wrong, False)):
                    with self.subTest(source=source, reply=reply):
                        result = tp.validate_segment_for_params(source, reply, params, quote_analysis=analysis)
                        self.assertEqual(expected, result["passed"], result["findings"])
        source = self.STRAIGHT + ' "go" Jo replied.'
        for word, expected in (("go", True), ('"go"', False)):
            reply = rows('He said "go" now,', "she said.", word, "Jo replied.")
            self.assertEqual(expected, tp.validate_segment_for_params(source, reply, params)["passed"])

    def test_narration_can_split_at_unspaced_punctuation_inside_one_region(self):
        for first, second, bracket, question, tag in (
                ("He ran—", "and stopped.", "[Hello?]", "“Who?”", "she said."),
                ("彼は走った。", "彼は止まった。", "【レベルアップ】", "「誰？」", "と彼女は言った。"),
                ("He ran. ", "And stopped.", "[Hello?]", "“Who?”", "she said.")):
            with self.subTest(first=first):
                source = f"{first}{second}\n\n{bracket}\n\n{question}{tag}"
                narration = [{"type": "NARRATOR", "text": text} for text in (first.strip(), second + " " + bracket)]
                params = tp.LLMGenParams(segmentation="llm")
                truth = narration + rows(question[1:-1], tag)
                self.assertTrue(tp.validate_segment_for_params(source, truth, params)["passed"])
                wrapped = [narration[0], dict(narration[1], text=second + "\n" + bracket), *truth[2:]]
                self.assertTrue(tp.validate_segment_for_params(source, wrapped, params)["passed"])
                crossed = [narration[0], dict(narration[1], text=narration[1]["text"] + " " + question[1:-1]), truth[-1]]
                self.assertFalse(tp.validate_segment_for_params(source, crossed, params)["passed"])
