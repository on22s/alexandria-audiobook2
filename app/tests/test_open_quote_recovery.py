"""Speech with a missing closer, and the limits of a marks-only recovery."""
import unittest

import dialogue_spans as ds
import pass_quality as pq
import three_pass_generate as tp
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY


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

    def test_short_tag_cannot_borrow_words_from_a_previous_paragraph(self):
        for gap in (" ", "\n\n"):
            source = "“Go home." + gap + "he said."
            self.assertEqual(gap == " ", pq._is_reopen_after_attribution(source, len(source), at_boundary=True))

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
        for tag in (", sagte sie.", ", fragte Karl.", " antwortete er.", ", sagte ich.", ", sagte die Mutter."):
            with self.subTest(tag=tag):
                self.assert_certified("„Wir treffen uns um 6“" + tag,
                                      rows(("SPOKEN", "Wir treffen uns um 6"), ("NARRATOR", tag.strip())))
        for source in ("„Mam 6” powiedział ojciec.", "„Wir treffen uns um 6“", "„Das Brett ist 6“ breit.",
                       "„Wir gehen um 6“, ich sagte.", "„Mam deskę 6” szeroką” powiedział."):
            with self.subTest(source=source):
                self.assert_unvouched(source)

    def test_spaced_ellipsis_closer_cannot_vouch_for_the_next_paragraph(self):
        self.assert_unvouched("She sang “Fall down, fall down . . . “\n\nThe lights went down.")

    def test_inner_line_owns_its_tag(self):
        first = "I met him at the gate. ‘Never,’ said I."
        self.assert_certified(f"“{first}\n\n“Then we left,” she said.",
                              rows(("SPOKEN", first), ("SPOKEN", "Then we left,"), ("NARRATOR", "she said.")))
        self.assert_unvouched("“I said ‘Never.’ Go home he said.\n\n“Yes!” Ma said.")

    def test_unclosed_speech_starts_only_constrain_narrator_rows(self):
        source = "“Go.\n\n“Run."
        ranges = pq.analyze_outer_quote_regions(source)["auto_quote_unpaired_ranges"]
        entries = rows(("SPOKEN", "Go."), ("NARRATOR", "Run."))
        self.assertEqual({1}, pq._get_unverified_entry_numbers(
            source, entries, ranges, speech_starts={source.index("Go"), source.index("Run")}))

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

    def test_damaged_open_quote_stays_unverified_across_chunks(self):
        for first in ("“Go home.\n\nThe lights went down.", "王明喊道：“快躲开！\n\n石块滚落下来。",
                      "She sang “Fall down . . . “\n\nThe lights went down.", "“Hurry, the old man asked quietly."):
            chunks = [first, "Rain fell.", "Morning came. “Yes,” he said.", "“Good day,” she said."]
            for policy in (True, False):
                analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))
                for i, (chunk, analysis) in enumerate(zip(chunks, analyses, strict=True)):
                    with self.subTest(first=first, policy=policy, i=i):
                        self.assertEqual(i < 3, tp.is_marks_split_unvouched(analysis))
                        for mode in ("auto", "lexical", "quotes"):
                            reason = tp.quote_regions_decision(mode, chunk, analysis, auto_quote_roles=policy)[1]
                            self.assertEqual("quote_presegmented" if i == 3 else
                                             "quote_forced" if mode == "quotes" else None, reason)
        for middle in ("home.\n\nRain fell.\n\n“Yes!”", "home he said."):
            with self.subTest(middle=middle):
                carried = list(pq.iter_chunk_quote_analyses(["“Go", middle, "Dawn came."]))
                self.assertTrue(tp.is_marks_split_unvouched(carried[1]))
        for chunks in (["“Go home he said.", "“Wait!”"], ["“Go", "“Wait, he said.\n\n“Yes!”"]):
            with self.subTest(chunks=chunks):
                _, second = pq.iter_chunk_quote_analyses(chunks)
                self.assertTrue(tp.is_marks_split_unvouched(second))
        clean = ["“We walked on.", "“Then we slept.”"]
        for analysis in pq.iter_chunk_quote_analyses(clean):
            self.assertFalse(tp.is_marks_split_unvouched(analysis))

    def test_unmarked_cut_cannot_vouch_for_the_next_paragraph(self):

        for left, right in (("He spoke. “Go home.", "Rain fell."), ("“Go home.", "Rain fell. “Yes,” he said."),
                            ("“We walked", "home together.”")):
            for policy in (True, False):
                with self.subTest(right=right, policy=policy):
                    chunks = [left, right]
                    first, second = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy)
                    self.assertFalse(tp.is_marks_split_unvouched(first))
                    self.assertEqual(1, second["initial_depth"])
                    self.assertTrue(tp.is_marks_split_unvouched(second))
                    for mode in ("auto", "lexical", "quotes"):
                        reason = tp.quote_regions_decision(mode, right, second, auto_quote_roles=policy)[1]
                        self.assertEqual("quote_forced" if mode == "quotes" else None, reason)
        for left, right in (("“Go home.”", "Rain fell."), ("“Go home.", "  “Take the lantern,” he said.")):
            with self.subTest(left=left):
                _, second = pq.iter_chunk_quote_analyses([left, right])
                self.assertFalse(tp.is_marks_split_unvouched(second))
        with self.subTest(defer=False), patch_family(PASS_QUALITY_FAMILY, "_DEFER_UNMARKED_QUOTE_PARAGRAPHS", False):
            _, second = pq.iter_chunk_quote_analyses(["“Go home.", "Rain fell."])
            self.assertEqual(1, second["initial_depth"])
            self.assertFalse(tp.is_marks_split_unvouched(second))

    def test_only_the_outer_mark_reopens_a_carried_speech(self):
        first = "He spoke. “Go home."
        for right, doubtful in (("„Rain fell.“ Then he left.", True), ('"Rain fell," he said.', True),
                                ("«Rain» fell on the town.", True), ("「Rain fell.」", True),
                                ("  “Take the lantern,” he said.", False)):
            for middle in ([], ["“Keep walking."]):
                for at_cut in (False, True):
                    with self.subTest(right=right, middle=middle, at_cut=at_cut):
                        chunks = [first, *middle, right]
                        if not at_cut:
                            chunks[-2:] = ["\n\n".join(chunks[-2:])]
                        analysis = list(pq.iter_chunk_quote_analyses(chunks + ["Later."], auto_quote_roles=False))[-2]
                        self.assertEqual(doubtful, tp.is_marks_split_unvouched(analysis))
                        result, _ = tp.quote_regions_decision("lexical", chunks[-1], analysis, auto_quote_roles=False)
                        self.assertEqual(doubtful, result is None)

        # A caller with depth alone can still recognize a repeated opener
        # and check the preceding reporting tag.
        unknown = pq.analyze_outer_quote_regions("“Wait, he said.\n\n“Yes!”", initial_depth=1)
        self.assertTrue(tp.is_marks_split_unvouched(unknown))
        clean = pq.analyze_outer_quote_regions("“Wait.\n\n“Yes!”", initial_depth=1)
        self.assertFalse(tp.is_marks_split_unvouched(clean))

        plain = pq.analyze_outer_quote_regions("Go home.\n\nRain fell.", initial_depth=1)
        self.assertTrue(tp.is_marks_split_unvouched(plain))

    def test_nested_straight_pair_keeps_the_carried_guillemet(self):
        for end, deferred in (("«More of the letter.»", False), ('"Rain fell," he said.', True)):
            for cut in (True, False):
                with self.subTest(end=end, cut=cut):
                    start = ["«Go home.", 'He said "run" there.']
                    chunks = [*(start if cut else [" ".join(start)]), end]
                    analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=False))[-1]
                    self.assertEqual("«", analysis["initial_outer_opener"])
                    result, _ = tp.quote_regions_decision("lexical", end, analysis, auto_quote_roles=False)
                    self.assertEqual(deferred, result is None)

        # At depth three these can close two inner levels. The outer
        # guillemet alone cannot establish a new nested pair.
        deep = pq.analyze_outer_quote_regions('He said "run" there.', initial_depth=3,
                                               initial_outer_opener="«", allow_open_end=True)
        self.assertEqual(1, deep["final_depth"])

    def test_split_after_failed_continuation_gate_keeps_both_edges(self):
        from unittest.mock import patch
        from generate_script import LLMGenParams

        first = "“Keep going. " + " ".join(f"Pass gate {i}." for i in range(38))
        last = "“Walk on. " + " ".join(f"Pass lamp {i}." for i in range(38))
        for open_end, doubtful in ((True, False), (False, False), (True, True)):
            with self.subTest(open_end=open_end, doubtful=doubtful):
                left = first + ("”" if doubtful else "")
                source = left + "\n\n" + last
                parent = pq.analyze_outer_quote_regions(
                    source, initial_depth=1, initial_outer_opener="“", allow_open_end=open_end,
                    unverified_continuation=doubtful, auto_quote_roles=False)
                self.assertEqual(doubtful, tp.is_marks_split_unvouched(parent))
                with patch_family(THREE_PASS_FAMILY, "segment_chunk", return_value=[]) as attempt, \
                        patch_family(THREE_PASS_FAMILY, "validate_segment_for_params", return_value={"passed": False}) as gate:
                    self.assertEqual([], tp.segment_chunk_adaptively(
                        None, "m", source, LLMGenParams(segmentation="llm"), quote_analysis=parent))
                if not doubtful:
                    self.assertEqual(source, gate.call_args_list[0].args[0])
                self.assertEqual([source, left, last], [call.args[2] for call in attempt.call_args_list])
                # A close in the first half clears its own depth and doubt.
                # Only the parent's refusal can still bar the second fallback.
                edges = [(1, "“", int(not doubtful)), (int(not doubtful), None if doubtful else "“", int(open_end))]
                for call, expected in zip(attempt.call_args_list[1:], edges, strict=True):
                    part = call.kwargs["quote_analysis"]
                    self.assertEqual(expected, (part["initial_depth"], part.get("initial_outer_opener"),
                                                part["final_depth"]))
                    self.assertEqual(doubtful, tp.is_marks_split_unvouched(part))

    def test_carried_doubt_stops_at_a_marked_speech(self):
        from generate_script import LLMGenParams

        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            for start, prefix in ((["“Go home."], ""), ([], "“Go home.\n\n")):
                with self.subTest(mode=mode, cut=bool(start)):
                    text = prefix + "Rain fell.\n\n“Take shelter,” she said."
                    analysis = list(pq.iter_chunk_quote_analyses(
                        [*start, text], auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[-1]
                    entries = rows(("SPOKEN", "Go home.")) if prefix else []
                    entries += rows(("NARRATOR", "Rain fell."), ("SPOKEN", "Take shelter,"), ("NARRATOR", "she said."))
                    for role in ("NARRATOR", "SPOKEN"):
                        entries[-3]["type"] = role
                        self.assertTrue(tp.validate_segment_for_params(text, entries, params, analysis)["passed"])
                    for pos in (-2, -1):
                        wrong = [dict(entry) for entry in entries]
                        wrong[pos]["type"] = "NARRATOR" if pos == -2 else "SPOKEN"
                        self.assertFalse(tp.validate_segment_for_params(text, wrong, params, analysis)["passed"])

            # A number at the end of speech does not make the closing
            # quote an inch mark. The reporting clause stays outside.
            text = "Take gate 5” she said."
            _, analysis = pq.iter_chunk_quote_analyses(["“Go home.", text], auto_quote_roles=False)
            entries = rows(("SPOKEN", "Take gate 5"), ("SPOKEN", "she said."))
            self.assertFalse(tp.validate_segment_for_params(text, entries, params, analysis)["passed"])
            entries[1]["type"] = "NARRATOR"
            self.assertTrue(tp.validate_segment_for_params(text, entries, params, analysis)["passed"])
            entries[0]["type"] = "NARRATOR"
            self.assertFalse(tp.validate_segment_for_params(text, entries, params, analysis)["passed"])

    def test_worker_and_paste_can_finish_uncertain_speech(self):
        from unittest.mock import patch
        import tests.test_recovery_validation_matrix as matrix

        speech = "Go home. " + " ".join(f"Walk past gate {i}." for i in range(30))
        first = "“" + speech
        opening = rows(("SPOKEN", speech))
        lamps = " ".join(f"Lamp {i} went dark." for i in range(16))
        continuation = "Pass the lamps. Then rest,” she said."
        for mode in ("auto", "lexical", "llm"):
            for shape in ("cut", "whole", "continued", "protected"):
                source = first + (" " + continuation if shape == "continued" else "\n\n" + lamps)
                ending = (rows(("SPOKEN", "Pass the lamps. Then rest,"), ("NARRATOR", "she said."))
                          if shape == "continued" else rows(("NARRATOR", lamps)))
                protected = shape == "protected"
                if protected:
                    source += "\n\n“Take shelter,” she said."
                    ending += rows(("NARRATOR", "Take shelter,"), ("NARRATOR", "she said."))
                whole = shape == "whole"
                target = source if whole else source[len(first):].lstrip()
                expected = opening + ending
                for paste in (False, True):
                    with self.subTest(mode=mode, shape=shape, paste=paste):
                        config = matrix._config(custom_chunk=3000 if whole else len(first))
                        config["generation"]["three_pass_segmentation"] = mode
                        harness = matrix._Harness({}, config=config, source_text=source)
                        try:
                            command, _, _, receipt = harness.admit()
                            count = 1 if whole else 2
                            self.assertEqual(count, len(receipt["spec"]["chunk_digests"]))
                            reply = expected if whole else ending
                            payloads = dict(matrix._payloads(), segment_by_source={first: opening, target: reply})
                            pick = matrix._pick
                            prompts = []

                            def answer(tag, payloads, fail, calls, text, *, target=target, prompts=prompts,
                                       paste=paste, pick=pick):
                                if tag == "segment" and text.endswith(target):
                                    prompts.append(text)
                                    if paste:
                                        raise RuntimeError("No model reply")
                                return pick(tag, payloads, fail, calls, text)

                            with patch.object(matrix, "_pick", side_effect=answer):
                                harness.worker(command, matrix._factory(payloads, fail=("attribute",)), policy="fail")
                            checkpoint = harness.artifact_paths()["checkpoint"]
                            saved = tp.load_generation_delta_checkpoint(checkpoint)
                            if paste or protected:
                                self.assertEqual(("segment_failed", count - 1), (saved["stage"], saved["chunks_done"]))
                                if not paste:
                                    continue
                                response = harness.api("post", "/api/generate_script/inject",
                                                       {"chunk": count, "entries": reply})
                                if protected:
                                    self.assertEqual(422, response.status_code, response.text)
                                    self.assertEqual("quote_region_misclassified",
                                                     response.json()["detail"]["findings"][0]["code"])
                                    continue
                                self.assertEqual(200, response.status_code, response.text)
                                saved = tp.load_generation_delta_checkpoint(checkpoint)
                            self.assertEqual(count, saved["chunks_done"])
                            self.assertEqual(expected, saved["segmented"])
                            if not whole:
                                self.assertIn(first[-60:], prompts[0])
                                self.assertNotIn(first, prompts[0])
                        finally:
                            harness.close()

    def test_worker_and_paste_close_carried_low_quotes(self):
        from unittest.mock import patch
        import tests.test_recovery_validation_matrix as matrix

        for mode in ("auto", "lexical", "llm"):
            for start, words, tag in (("Geh nach Hause.", "Dann ruh dich aus", ", sagte sie. Die Tür fiel zu."),
                                      ("Jdi domů.", "Pak si odpočiň", ", řekla. Dveře se zavřely.")):
                first = "„" + start + " " + " ".join(f"Tor {i}." for i in range(90))
                opening = rows(("SPOKEN", first[1:]))
                for role, tag_role in (("SPOKEN", "NARRATOR"), ("NARRATOR", "NARRATOR"),
                                       ("SPOKEN", "SPOKEN"), ("NARRATOR", None), ("SPOKEN", None)):
                    target = words + "“" + tag if tag_role else tag.lstrip(", ")
                    ending = rows((role, words), (tag_role, tag)) if tag_role else rows((role, target))
                    for paste in (False, True):
                        with self.subTest(mode=mode, start=start, role=role, tag=tag_role, paste=paste):
                            config = matrix._config(custom_chunk=len(first))
                            config["generation"]["three_pass_segmentation"] = mode
                            harness = matrix._Harness({}, config=config, source_text=first + "\n\n" + target)
                            try:
                                command, _, _, receipt = harness.admit()
                                self.assertEqual(2, receipt["chunk_count"])
                                payloads = dict(matrix._payloads(), segment_by_source={first: opening, target: ending})
                                pick = matrix._pick

                                def answer(tag, payloads, fail, calls, text, *, paste=paste, target=target, pick=pick):
                                    if paste and tag == "segment" and text.endswith(target):
                                        raise RuntimeError("No model reply")
                                    return pick(tag, payloads, fail, calls, text)

                                with patch.object(matrix, "_pick", side_effect=answer):
                                    harness.worker(command, matrix._factory(payloads, fail=("attribute",)), policy="fail")
                                checkpoint = harness.artifact_paths()["checkpoint"]
                                wrong = tag_role and (tag_role == "SPOKEN" or role == "NARRATOR")
                                if paste or wrong:
                                    failed = tp.load_generation_delta_checkpoint(checkpoint)
                                    self.assertEqual(("segment_failed", 1), (failed["stage"], failed["chunks_done"]))
                                    if not paste:
                                        continue
                                    saved = harness.api("post", "/api/generate_script/inject",
                                                        {"chunk": 2, "entries": ending})
                                    if wrong:
                                        self.assertEqual(422, saved.status_code, saved.text)
                                        self.assertEqual("quote_region_misclassified",
                                                         saved.json()["detail"]["findings"][0]["code"])
                                        continue
                                    self.assertEqual(200, saved.status_code, saved.text)
                                result = tp.load_generation_delta_checkpoint(checkpoint)
                                self.assertEqual(2, result["chunks_done"])
                                self.assertEqual(opening + ending, result["segmented"])
                            finally:
                                harness.close()

    def test_worker_and_paste_keep_the_tag_after_a_lost_closer(self):
        for first, narration, quote, tag, *second in (
                ("„Geh.", "Die Tür fiel zu.", "„Lauf, Junge.\n\n„Lauf schneller.\n\n„Lauf weiter“", ", rief er."),
                ("»Geh.", "Die Tür fiel zu.", "»Lauf, Junge.\n\n»Lauf weiter«", ", rief er."),
                ("„Geh.", "Er rief:", "„Lauf, Junge.\n\n„Lauf weiter!“", " Dann ging er."),
                ("„Jdi.", "Dveře se zavřely.", "„Utíkej, chlapče.\n\n„Utíkej dál“", ", křikl."),
                ("„Idź.", "Drzwi się zamknęły.", "„Biegnij, chłopcze.\n\n„Biegnij dalej”", " – krzyknął."),
                ('"Go.', "The door shut.", '"Run, boy.\n\n"Run on,"', " he cried."),
                ("„Geh.", "Er drehte sich um und rief:", "„Lauf!“", " Dann ging er."),
                ("»Geh.", "Er rief:", "»Lauf!«", " Dann ging er."),
                ("„Jdi.", "Zavolal:", "„Utíkej!“", " Pak odešel."),
                ("„Idź.", "Zawołał:", "„Biegnij!”", " Potem wyszedł."),
                ("„Geh.", "Dann rief er", "„Lauf“", " und ging."),
                ("„Geh.", "Die Tür fiel zu.", "„Lauf“", ", rief er.", "Er ging hinaus.", "„Komm“", ", sagte sie."),
                ("«Va.", "La porte se ferma.", "« Cours »", ", cria-t-il.", "Il sortit.", "« Viens »", ", dit-elle."),
                ('"Go.', "The door shut.", '"Run,"', " he cried.", "He left.", '"Come,"', " she said."),
                ("„Geh.", "Die Tür fiel zu.", "„Lauf“", ", rief er."),
                ("„Jdi.", "Dveře se zavřely.", "„Utíkej“", ", křikl."),
                ("„Idź.", "Drzwi się zamknęły.", "„Biegnij”", " – krzyknął."),
                ("»Geh.", "Die Tür fiel zu.", "»Lauf«", ", rief er."),
                ("«Va.", "La porte se ferma.", "« Cours »", ", cria-t-il."),
                ("«Vamos.", "La puerta se cerró.", "«Corre»", ", gritó él."),
                ("“Go.", "The door shut.", "“Run,”", " he cried."),
                ('"Go.', "The door shut.", '"Run,"', " he cried.")):
            first += " " + " ".join(f"Tor {i}." for i in range(90))
            target = narration + " " + quote + tag
            paragraphs = quote[1:-1].split("\n\n" + quote[0])
            ending = rows(("NARRATOR", narration), *(("SPOKEN", part.strip()) for part in paragraphs),
                          ("NARRATOR", tag.strip()))
            wrong_ending = ending[:-1] + rows(("SPOKEN", tag.strip()))
            # Straight marks cannot prove whether the second paragraph reopens the speech.
            ambiguous = quote[0] == '"' and len(paragraphs) > 1
            if second:
                prose, speech, attribution = second
                target += "\n\n" + prose + " " + speech + attribution
                later = rows(("NARRATOR", prose), ("SPOKEN", speech[1:-1].strip()), ("NARRATOR", attribution.strip()))
                ending += later
                wrong_ending += later
            self.check_segment_replies(first, target, ending, wrong_ending, ambiguous=ambiguous,
                                       layouts=(True,) if ambiguous else (True, False))

    def check_segment_replies(self, first, target, ending, wrong_ending, *, ambiguous=False, layouts=(True, False),
                              opening=None):
        import tests.test_recovery_validation_matrix as matrix

        opening = opening or rows(("SPOKEN", first[1:]))
        source = first + "\n\n" + target
        for mode in ("auto", "lexical", "llm"):
            for cut in layouts:
                count = 2 if cut else 1
                truth = ending if cut else opening + ending
                wrong = wrong_ending if cut else opening + wrong_ending
                for paste in (False, True):
                    with self.subTest(target=target, mode=mode, cut=cut, paste=paste):
                        config = matrix._config(custom_chunk=len(first) if cut else len(source) + 1)
                        config["generation"]["three_pass_segmentation"] = mode
                        harness = matrix._Harness({}, config=config, source_text=source)
                        try:
                            command, _, _, receipt = harness.admit()
                            self.assertEqual(count, receipt["chunk_count"])
                            replies = {first: opening, target if cut else source: wrong if paste else truth}
                            payloads = dict(matrix._payloads(), segment_by_source=replies)
                            harness.worker(command, matrix._factory(payloads, fail=("attribute",)), policy="fail")
                            checkpoint = harness.artifact_paths()["checkpoint"]
                            if paste or ambiguous:
                                failed = tp.load_generation_delta_checkpoint(checkpoint)
                                self.assertEqual(("segment_failed", count - 1),
                                                 (failed["stage"], failed["chunks_done"]))
                                route = "/api/generate_script/inject"
                                refused = harness.api("post", route, {"chunk": count, "entries": wrong})
                                self.assertEqual(422, refused.status_code, refused.text)
                                self.assertEqual("quote_region_misclassified",
                                                 refused.json()["detail"]["findings"][0]["code"])
                                saved = harness.api("post", route, {"chunk": count, "entries": truth})
                                if ambiguous:
                                    self.assertEqual(422, saved.status_code, saved.text)
                                    self.assertEqual(count - 1, tp.load_generation_delta_checkpoint(
                                        checkpoint)["chunks_done"])
                                    continue
                                self.assertEqual(200, saved.status_code, saved.text)
                            result = tp.load_generation_delta_checkpoint(checkpoint)
                            self.assertEqual(count, result["chunks_done"])
                            self.assertEqual(opening + ending, result["segmented"])
                        finally:
                            harness.close()

    def test_worker_and_paste_after_two_lost_closers(self):
        for first, prose, speech, later, turn, tag in (
                ("„Geh.", "Die Tür fiel zu.", "„Lauf, Junge.", "Er ging.", "„Komm“", ", rief sie."),
                ("»Geh.", "Die Tür fiel zu.", "»Lauf, Junge.", "Er ging.", "»Komm«", ", rief sie."),
                ("„Geh.", "Er rief:", "„Lauf, Junge.", "Er ging.", "„Komm“", ", rief sie."),
                ("„Geh.", "Die Tür fiel zu.", "„Lauf, Junge.\n\n„Lauf weiter.", "Er ging.", "„Komm“", ", rief sie."),
                ("„Jdi.", "Dveře se zavřely.", "„Utíkej, chlapče.", "Odešel.", "„Pojď“", ", řekla."),
                ("„Idź.", "Drzwi się zamknęły.", "„Biegnij, chłopcze.", "Odszedł.", "„Chodź”", " – powiedziała."),
                ("«Va.", "La porte claqua.", "« Cours, garçon.", "Il partit.", "« Viens »", ", dit-elle."),
                ("“Go.", "The door shut.", "“Run, boy.", "He left.", "“Come,”", " she said."),
                ('"Go.', "The door shut.", '"Run, boy.', "He left.", '"Come,"', " she said."),
                ("”Gå.", "Dörren slog igen.", "”Spring, pojke.", "Han gick.", "”Kom”", ", sa hon.")):
            first += " " + " ".join(f"Tor {i}." for i in range(90))
            target = f"{prose} {speech}\n\n{later} {turn}{tag}"
            parts = speech[1:].split("\n\n" + speech[0])
            ending = rows(("NARRATOR", prose), *(("SPOKEN", part.strip()) for part in parts),
                          ("NARRATOR", later), ("SPOKEN", turn[1:-1].strip()), ("NARRATOR", tag.strip()))
            wrong = ending[:-1] + rows(("SPOKEN", tag.strip()))
            if first[0] in ('"', "”"):
                self.check_ambiguous_replies(first, target, ending, wrong)
            else:
                self.check_segment_replies(first, target, ending, wrong)

    def test_worker_and_paste_after_a_stale_guillemet(self):
        for first, prose, turn, after in (
                ("»Vengamos ahora a la casa del cura, que está cerca.",
                 "Hechas estas prevenciones, salió al campo. Y dijo así:", "«Apenas había salido el sol»",
                 ".\n\nY se fue al pueblo."),
                ("»Addio, ottimo giovane, vi scriveremo dalla Svizzera.",
                 "Il curato tornava a casa. Disse:", "«Signor curato, buona sera»", ".\n\nPoi si fermò."),
                ("Sie sah ihn an. «Geh nach Hause.",
                 "Er ging hinaus. Dann rief er:", "»Komm her!«", "\n\nUnd er lief.")):
            first += " " + " ".join(f"Tor {i}." for i in range(90))
            prefix, speech = first.split(turn[-1])
            opening = rows(("NARRATOR", prefix.strip())) if prefix else []
            opening += rows(("SPOKEN", speech))
            target = f"{prose} {turn}{after}"
            truth = rows(("NARRATOR", prose), ("SPOKEN", turn[1:-1]), ("NARRATOR", after.strip()))
            wrong = rows(("SPOKEN", prose)) + truth[1:]
            self.check_segment_replies(first, target, truth, wrong, opening=opening)

    def test_guillemet_direction_and_shape_must_agree(self):
        # A local opener can start with punctuation. Conversely the
        # majority can point the other way for a single embedded phrase.
        for text, direction, restart in (
                ("Dijo: «…Viva!»", "«", True),
                ("No vino, «paz», dijo. »Komm!« »Geh!«", "»", False),
                ("Y dijo: «Hola", "«", False),
                ("El título «Sol» figuraba allí.", "«", False)):
            with self.subTest(text=text):
                self.assertEqual(direction, ds.get_guillemet_direction(text)[0])
                _, analysis = pq.iter_chunk_quote_analyses(["»Vamos.", text], auto_quote_roles=False)
                self.assertIn((0, text.index("«")), analysis.get("unverified_carried_ranges", ()))
                self.assertEqual(restart, bool(analysis.get("carried_speech_restart")))

        # The period after a genuine close does not open another speech.
        text = "Se fue». La puerta se cerró.\n\nLuego dijo: «Ven»."
        self.assertFalse(pq.analyze_outer_quote_regions(text).get("unverified_carried_ranges"))

        # A dash can introduce speech before a quoted term. The local
        # pair alone cannot assign this paragraph to the narrator.
        text = "— Le contesté: «Ven».\n\nLuego se fue."
        _, analysis = pq.iter_chunk_quote_analyses(["»Vamos.", text], auto_quote_roles=False)
        self.assertFalse(analysis.get("carried_speech_restart"))
        self.assertIn((0, text.index("«")), analysis.get("unverified_carried_ranges", ()))

        # A real German closer settles the speech even with no later pair.
        _, analysis = pq.iter_chunk_quote_analyses(["»Geh.", "Ruh dich aus.« Er ging."], auto_quote_roles=False)
        self.assertFalse(analysis.get("unverified_carried_ranges"))

    def test_restart_after_repeated_interruptions_or_a_quoted_title(self):
        from generate_script import LLMGenParams

        # An unclosed title adds its own level. It cannot supply evidence
        # for another interruption of the original speech.
        text = "Die Tür fiel zu. „Lauf.\n\nEr las »Faust.\n\nSie wartete. „Komm“, rief sie."
        _, analysis = pq.iter_chunk_quote_analyses(["„Geh.", text], auto_quote_roles=False)
        self.assertFalse(analysis.get("carried_speech_restart"))

        for opener, closer, title in (("„", "“", "»Faust«"), ("»", "«", "„Faust“")):
            first = opener + "Geh nach Hause."
            for middle, parts in (
                    ("Er ging. " + opener + "Halt.", rows(("NARRATOR", "Er ging."), ("SPOKEN", "Halt."))),
                    ("Er las " + title + ".", rows(("NARRATOR", "Er las"), ("SPOKEN", "Faust"), ("NARRATOR", ".")))):
                text = (f"Die Tür fiel zu. {opener}Lauf, Junge.\n\n{middle}\n\n"
                        f"Sie wartete. {opener}Komm{closer}, rief sie.")
                ending = (rows(("NARRATOR", "Die Tür fiel zu."), ("SPOKEN", "Lauf, Junge.")) + parts
                          + rows(("NARRATOR", "Sie wartete."), ("SPOKEN", "Komm"), ("NARRATOR", ", rief sie.")))
                for mode in ("auto", "lexical", "llm"):
                    params = LLMGenParams(segmentation=mode)
                    for cut in (True, False):
                        with self.subTest(text=text, mode=mode, cut=cut):
                            chunks = [first, text] if cut else [first + "\n\n" + text]
                            analysis = list(pq.iter_chunk_quote_analyses(
                                chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[-1]
                            truth = ending if cut else rows(("SPOKEN", first[1:])) + ending
                            wrong = truth[:-1] + rows(("SPOKEN", ", rief sie."))
                            self.assertTrue(tp.validate_segment_for_params(chunks[-1], truth, params, analysis)["passed"])
                            self.assertFalse(tp.validate_segment_for_params(chunks[-1], wrong, params, analysis)["passed"])

    def check_ambiguous_replies(self, first, target, ending, wrong):
        from generate_script import LLMGenParams

        # The Swedish worker may stop before the cut. The straight Lexical
        # walk can bypass the gate in one chunk. Check both replies directly.
        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            for cut in (True, False):
                with self.subTest(mode=mode, cut=cut, target=target):
                    chunks = [first, target] if cut else [first + "\n\n" + target]
                    a = list(pq.iter_chunk_quote_analyses(
                        chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[-1]
                    for reply in (ending, wrong):
                        entries = reply if cut else rows(("SPOKEN", first[1:])) + reply
                        self.assertFalse(tp.validate_segment_for_params(chunks[-1], entries, params, a)["passed"])

    def test_worker_and_paste_require_speech_before_a_carried_closer(self):
        first = "“Go home. " + " ".join(f"Tor {i}." for i in range(90))
        target = "Pass lamp 3. Then rest,” she said. The door shut."
        truth = rows(("SPOKEN", "Pass lamp 3. Then rest,"), ("NARRATOR", "she said. The door shut."))
        wrong = rows(("NARRATOR", truth[0]["text"]), ("NARRATOR", truth[1]["text"]))
        self.check_segment_replies(first, target, truth, wrong, layouts=(True,))

    def test_carried_closer_settles_the_same_words_as_in_one_chunk(self):
        from generate_script import LLMGenParams

        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            for first, text, words, tag in (
                    ("“Go.", "Then rest,” she said.", "Then rest,", "she said."),
                    ("“Go.", "Rain fell.\n\nThen rest,” she said.", "Then rest,", "she said."),
                    ("「帰れ。", "休め」と彼女は言った。", "休め", "と彼女は言った。"),
                    ("„Idź.", "Potem odpocznij” powiedziała.", "Potem odpocznij", "powiedziała.")):
                for cut in (True, False):
                    with self.subTest(mode=mode, text=text, cut=cut):
                        chunks = [first, text] if cut else [first + "\n\n" + text]
                        a = list(pq.iter_chunk_quote_analyses(
                            chunks, auto_quote_roles=tp.get_segment_auto_quote_policy(params)))[-1]
                        reply = [] if cut else rows(("SPOKEN", first[1:]))
                        if text.startswith("Rain"):
                            reply += rows(("SPOKEN", "Rain fell."))
                        reply += rows(("SPOKEN", words), ("NARRATOR", tag))
                        self.assertTrue(tp.validate_segment_for_params(chunks[-1], reply, params, a)["passed"])
                        # A lost closer and a lost opener cannot justify narration before a real closer.
                        for pos in range(0 if cut else 1, len(reply) - 1):
                            bad = [dict(row) for row in reply]
                            bad[pos]["type"] = "NARRATOR"
                            self.assertFalse(tp.validate_segment_for_params(chunks[-1], bad, params, a)["passed"])

    def test_restart_after_a_paragraph_separator_or_indentation(self):
        from generate_script import LLMGenParams

        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            for gap in ("\u2029", "\n\n    "):
                with self.subTest(mode=mode, gap=gap):
                    text = "Die Tür fiel zu. „Lauf, Junge." + gap + "„Lauf weiter“, rief er."
                    _, analysis = pq.iter_chunk_quote_analyses(
                        ["„Geh.", text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
                    reply = rows(("NARRATOR", "Die Tür fiel zu."), ("SPOKEN", "Lauf, Junge."),
                                 ("SPOKEN", "Lauf weiter"), ("NARRATOR", ", rief er."))
                    self.assertTrue(tp.validate_segment_for_params(text, reply, params, analysis)["passed"])
                    reply[-1]["type"] = "SPOKEN"
                    self.assertFalse(tp.validate_segment_for_params(text, reply, params, analysis)["passed"])

    def test_wrong_reply_after_two_lost_closers_flags_only_the_narrated_speech(self):
        from generate_script import LLMGenParams

        text = "Die Tür fiel zu. „Lauf, Junge.\n\nEr ging. „Komm“, rief sie."
        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            _, analysis = pq.iter_chunk_quote_analyses(
                ["„Geh.", text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
            reply = rows(("NARRATOR", "Die Tür fiel zu."), ("SPOKEN", "Lauf, Junge."),
                         ("NARRATOR", "Er ging."), ("NARRATOR", "Komm"), ("NARRATOR", ", rief sie."))
            result = tp.validate_segment_for_params(text, reply, params, analysis)
            self.assertFalse(result["passed"])
            self.assertEqual([4], [finding["entry_number"] for finding in result["findings"]])

    def test_new_speech_and_nested_speech_after_a_sentence(self):
        from generate_script import LLMGenParams

        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            for text, reply in (
                    ("La porte se ferma. « Cours », cria-t-il.",
                     rows(("NARRATOR", "La porte se ferma."), ("SPOKEN", "Cours"), ("NARRATOR", ", cria-t-il."))),
                    ("Je le sais. « Cours », voilà son conseil. » dit Jean.",
                     rows(("SPOKEN", "Je le sais. Cours , voilà son conseil."), ("NARRATOR", "dit Jean.")))):
                with self.subTest(mode=mode, text=text):
                    _, analysis = pq.iter_chunk_quote_analyses(
                        ["«Va.", text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
                    self.assertTrue(tp.validate_segment_for_params(text, reply, params, analysis)["passed"])
                    wrong = reply[:-1] + rows(("SPOKEN", reply[-1]["text"]))
                    self.assertFalse(tp.validate_segment_for_params(text, wrong, params, analysis)["passed"])

    def test_french_cut_prefers_a_new_turn_over_nesting_without_an_outer_closer(self):
        from generate_script import LLMGenParams

        # Accepting both readings would let the model speak the reporting tag.
        text = "J'ai vu Paul. « Bonjour », m'a-t-il dit. Puis il est parti."
        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            _, analysis = pq.iter_chunk_quote_analyses(
                ["« Je suis allé au marché.", text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
            for role in ("NARRATOR", "SPOKEN"):
                with self.subTest(mode=mode, role=role):
                    reply = rows((role, "J'ai vu Paul."), ("SPOKEN", "Bonjour"), (role, ", m'a-t-il dit. Puis il est parti."))
                    self.assertEqual(role == "NARRATOR", tp.validate_segment_for_params(
                        text, reply, params, analysis)["passed"])

            # A French colon can introduce a nested quotation. Keeping that
            # reading costs a real new turn when the first closer was lost.
            colon = "Il se retourna et cria : « Cours ! » Puis il partit."
            _, analysis = pq.iter_chunk_quote_analyses(
                ["« Rentre.", colon], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
            reply = rows(("NARRATOR", "Il se retourna et cria :"), ("SPOKEN", "Cours !"), ("NARRATOR", "Puis il partit."))
            self.assertFalse(tp.validate_segment_for_params(colon, reply, params, analysis)["passed"])

    def test_restart_needs_the_outer_style_and_depth(self):
        # A misprinted closer after a comma cannot establish an earlier
        # turn. Restarting here would let the first tag pass as speech.
        text = "Ruh dich aus,» sagte er.\n\nEr ging. »Komm«, rief sie."
        for auto in (False, True):
            _, analysis = pq.iter_chunk_quote_analyses(["»Geh.", text], auto_quote_roles=auto)
            reply = rows(("SPOKEN", "Ruh dich aus,"), ("SPOKEN", "sagte er."), ("NARRATOR", "Er ging."),
                         ("SPOKEN", "Komm"), ("NARRATOR", ", rief sie."))
            self.assertFalse(pq.validate_segment_quality(text, reply, analysis, auto_quote_roles=auto)["passed"])

        # English curly quotes use the existing missing-closer repair.
        _, english = pq.iter_chunk_quote_analyses(["“Go.", "She went. “Run.\n\n“Run on,” she said."])
        self.assertFalse(english.get("carried_speech_restart"))
        self.assertEqual(rows(("NARRATOR", "she said.")), english["regions"][-1:])

        # A restart needs an uninterrupted chain and one final closer.
        for tail in ("„Lauf weiter.", "Lauf weiter“", "»Lauf weiter«", "»Lauf weiter“", "„Lies „Blau“ vor.", "„Lauf“, sagte sie.“"):
            with self.subTest(tail=tail):
                text = "Er rief: „Lauf.\n\n" + tail
                _, analysis = pq.iter_chunk_quote_analyses(["„Geh.", text], auto_quote_roles=False)
                self.assertFalse(analysis.get("carried_speech_restart"))

        for opener, closer in (("„", "“"), ("»", "«")):
            for text, speech in (
                    (f"Er hat gesagt, {opener}ich komme morgen{closer}, und ist gegangen.{closer} Sie weinte.",
                     "Er hat gesagt, ich komme morgen, und ist gegangen."),
                    (f"Er ging. {opener}Ich komme morgen{closer}, hat er gesagt.{closer} Sie weinte.",
                     "Er ging. Ich komme morgen, hat er gesagt.")):
                with self.subTest(text=text):
                    _, analysis = pq.iter_chunk_quote_analyses([opener + "Geh nach Hause.", text], auto_quote_roles=False)
                    reply = rows(("SPOKEN", speech), ("NARRATOR", "Sie weinte."))
                    self.assertTrue(pq.validate_segment_quality(text, reply, analysis)["passed"])

        for first, depth, text, speech in (
                ("“Go.", 1, "She called it “home” and I called it “prison.”", "She called it home and I called it prison."),
                ("„Geh.", 1, "Er kam. “Run,” he said. Dann ging er.“", "Er kam. Run, he said. Dann ging er."),
                ("„Das war «gut.", 2, "Er ging. „Lauf“, rief er.", "Er ging. Lauf, rief er.")):
            with self.subTest(first=first):
                _, analysis = pq.iter_chunk_quote_analyses([first, text], auto_quote_roles=False)
                self.assertEqual(depth, analysis["initial_depth"])
                self.assertTrue(pq.validate_segment_quality(text, rows(("SPOKEN", speech)), analysis)["passed"])

    def test_restart_with_a_nested_title_in_the_second_speech(self):
        text = "Die Tür fiel zu. „Lauf“, rief er. „Lies “Blau” vor“, sagte sie."
        _, analysis = pq.iter_chunk_quote_analyses(["„Geh.", text], auto_quote_roles=False)
        reply = rows(("NARRATOR", "Die Tür fiel zu."), ("SPOKEN", "Lauf"), ("NARRATOR", ", rief er."),
                     ("SPOKEN", "Lies Blau vor"), ("NARRATOR", ", sagte sie."))
        self.assertTrue(pq.validate_segment_quality(text, reply, analysis)["passed"])

    def test_straight_term_before_a_carried_closer(self):
        from generate_script import LLMGenParams

        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            for prefix, terms, split in (
                    ("Then rest.", '"Mercy" is the word,', rows(("NARRATOR", "is the word,"))),
                    ("Then rest.", '"Mercy" and "grace" are words,',
                     rows(("NARRATOR", "and"), ("SPOKEN", "grace"), ("NARRATOR", "are words,"))),
                    ("Then rest.", '"Mercy" was 6" wide,', rows(("NARRATOR", 'was 6" wide,'))),
                    ('The board is 5" wide.', '"Mercy" is the word,', rows(("NARRATOR", "is the word,"))),
                    ('The board is 5" wide.', '"Mercy" and "grace" are words,',
                     rows(("NARRATOR", "and"), ("SPOKEN", "grace"), ("NARRATOR", "are words,")))):
                speech = prefix + " " + terms
                text = speech + '" she said.'
                _, analysis = pq.iter_chunk_quote_analyses(
                    ['"Go home.', text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
                truth = rows(("SPOKEN", speech), ("NARRATOR", "she said."))
                wrong = rows(("NARRATOR", prefix), ("SPOKEN", "Mercy")) + split + rows(("SPOKEN", "she said."))
                for accepted, reply in ((True, truth), (False, wrong)):
                    with self.subTest(mode=mode, speech=speech, accepted=accepted):
                        self.assertEqual(accepted, tp.validate_segment_for_params(text, reply, params, analysis)["passed"])

            # A distant unmatched mark cannot turn intervening speech into
            # more terms or put its reporting tag inside the doubtful range.
            for prefix, quote in (('The sign said "closed".', "Run,"), ('The sign said "closed".', "Run"),
                                  ('The board is 5" wide.', "Run,")):
                text = f'{prefix}\n"{quote}" he said. "Stay." Then he left."'
                _, analysis = pq.iter_chunk_quote_analyses(
                    ['"Go home.', text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
                for role in ("NARRATOR", "SPOKEN"):
                    reply = rows(("NARRATOR", prefix), ("SPOKEN", quote),
                                 (role, "he said."), ("SPOKEN", "Stay."), ("NARRATOR", "Then he left."))
                    with self.subTest(mode=mode, prefix=prefix, quote=quote, role=role):
                        self.assertEqual(role == "NARRATOR", tp.validate_segment_for_params(
                            text, reply, params, analysis)["passed"])

    def test_straight_marks_after_a_paragraph_break(self):
        from generate_script import LLMGenParams

        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            for first in ('“Go home.', '"Go home.'):
                for paragraph in ('The sign said "closed" in red.', '"Closed" was written in red.',
                                  'The wall was 5" thick.', '"Run," he said.'):
                    text = "Lamp 0 went dark.\n\n" + paragraph + "\n\n“Wait,” she said."
                    _, analysis = pq.iter_chunk_quote_analyses(
                        [first, text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
                    middle = (rows(("SPOKEN", "Run,"), ("NARRATOR", "he said.")) if paragraph.startswith('"Run')
                              else rows(("NARRATOR", paragraph)))
                    with self.subTest(mode=mode, first=first, paragraph=paragraph):
                        reading = pq._get_carried_paragraph_reading(text, analysis)
                        self.assertLessEqual(reading["unverified_carried_ranges"][0][1], text.rindex("\n\n"))
                        for role in ("SPOKEN", "NARRATOR"):
                            reply = rows(("NARRATOR", "Lamp 0 went dark.")) + middle + rows(
                                (role, "Wait,"), ("NARRATOR", "she said."))
                            self.assertEqual(role == "SPOKEN",
                                             tp.validate_segment_for_params(text, reply, params, analysis)["passed"])

    def test_carried_low_quote_keeps_titles_digits_and_other_styles(self):
        for prefix, target, speech, tag in (
                ("„Geh.", "Lies “Blue Sky” vor“, sagte sie.", "Lies Blue Sky vor", ", sagte sie."),
                ("„Geh.", "Ein 6“ Brett.“ Dann ging sie.", "Ein 6“ Brett.", "Dann ging sie."),
                ("„Geh.", "Nimm Tor 6“, sagte sie.", "Nimm Tor 6", ", sagte sie."),
                ("„Idź.", "Potem odpocznij” powiedziała.", "Potem odpocznij", "powiedziała."),
                ("“Go.", "“Then rest,” she said.", "Then rest,", "she said.")):
            with self.subTest(target=target):
                _, analysis = pq.iter_chunk_quote_analyses([prefix, target], auto_quote_roles=False)
                self.assertEqual(rows(("SPOKEN", speech), ("NARRATOR", tag)), analysis["regions"])

        for text, words in (("Ein 6“ Brett.“ Dann ging sie.", "Ein 6“ Brett."),
                            ("Lies “Blue Sky” am 6“ Brett.“ Dann ging sie.", "Lies Blue Sky am 6“ Brett.")):
            _, analysis = pq.iter_chunk_quote_analyses(["„Geh.", text], auto_quote_roles=False)
            if text.startswith("Ein"):
                self.assertFalse(analysis.get("unverified_carried_ranges"))
            reply = rows(("SPOKEN", words), ("NARRATOR", "Dann ging sie."))
            self.assertTrue(pq.validate_segment_quality(text, reply, quote_analysis=analysis)["passed"])
            reply[0]["type"] = "NARRATOR"
            self.assertFalse(pq.validate_segment_quality(text, reply, quote_analysis=analysis)["passed"])

    def test_straight_marks_in_a_doubted_paragraph(self):
        from generate_script import LLMGenParams

        for phrase, stop in (('Then rest" wide awake, she nodded.', 'rest"'),
                             ('The board is 5" wide. "Mercy" means 6" more," she said.', 'more,"')):
            _, analysis = pq.iter_chunk_quote_analyses(['"Go.', phrase], auto_quote_roles=False)
            reading = pq._get_carried_paragraph_reading(phrase, analysis)
            self.assertEqual([(0, phrase.index(stop) + len(stop) - 1)], reading["unverified_carried_ranges"])

        # Without a separate speech closer, a sign does not extend the
        # doubtful range through unrelated measurements.
        sign = 'The sign read "closed" on a 5"x6" board.'
        _, analysis = pq.iter_chunk_quote_analyses(['"Go home.', sign], auto_quote_roles=False)
        reading = pq._get_carried_paragraph_reading(sign, analysis)
        self.assertEqual([(0, sign.index('"x'))], reading["unverified_carried_ranges"])

        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            for first in ('“Go home.', '"Go home.'):
                for text in ('Lamp 0 went dark. The sign said "closed" in red.', 'The wall was 5" thick.'):
                    with self.subTest(mode=mode, first=first, text=text):
                        _, analysis = pq.iter_chunk_quote_analyses(
                            [first, text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
                        self.assertTrue(tp.validate_segment_for_params(
                            text, rows(("NARRATOR", text)), params, analysis)["passed"])
                for prefix in ("Lamp 0 went dark.", 'The sign said "closed" in red.', 'The wall was 5" thick.',
                               'The wall was 5" by 6" thick.'):
                    text = prefix + ' "Run," he said.'
                    _, analysis = pq.iter_chunk_quote_analyses(
                        [first, text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
                    for speech, tag in (("SPOKEN", "NARRATOR"), ("NARRATOR", "NARRATOR"), ("SPOKEN", "SPOKEN")):
                        with self.subTest(mode=mode, first=first, prefix=prefix, speech=speech, tag=tag):
                            reply = rows(("NARRATOR", prefix), (speech, "Run,"), (tag, "he said."))
                            self.assertEqual((speech, tag) == ("SPOKEN", "NARRATOR"),
                                             tp.validate_segment_for_params(text, reply, params, analysis)["passed"])
            for text in ('Lamp 0 went dark and "Run" he said.', 'Lamp 0 went dark. Tom said, "Run home."'):
                _, analysis = pq.iter_chunk_quote_analyses(['"Go home.', text], auto_quote_roles=False)
                self.assertFalse(tp.validate_segment_for_params(
                    text, rows(("NARRATOR", text)), params, analysis)["passed"])
            for text in ('Take gate 5" she said.', 'Then rest," she said.'):
                _, analysis = pq.iter_chunk_quote_analyses(['"Go home.', text], auto_quote_roles=False)
                reply = rows(("SPOKEN", text.split('"')[0]), ("SPOKEN", "she said."))
                self.assertFalse(tp.validate_segment_for_params(text, reply, params, analysis)["passed"])

    def test_non_reopening_first_mark_starts_a_doubted_range(self):
        from generate_script import LLMGenParams

        for first, text in (("“Go.", '"Run," he said.'), ("“Go.", "«Run,» he said."),
                            ('"Go.', "“Run,” he said."), ("«Va.", '"Run," he said.')):
            for mode in ("auto", "lexical", "llm"):
                params = LLMGenParams(segmentation=mode)
                _, analysis = pq.iter_chunk_quote_analyses(
                    [first, text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
                with self.subTest(first=first, text=text, mode=mode):
                    self.assertFalse(analysis.get("unverified_carried_ranges"))
                    for role in ("SPOKEN", "NARRATOR"):
                        reply = rows((role, "Run,"), ("NARRATOR", "he said."))
                        self.assertEqual(role == "SPOKEN", tp.validate_segment_for_params(
                            text, reply, params, analysis)["passed"])

        # A leading » alone cannot settle the paragraph. The second » can.
        text = "»Luego volví a casa."
        for mode in ("auto", "lexical", "llm"):
            params = LLMGenParams(segmentation=mode)
            _, analysis = pq.iter_chunk_quote_analyses(
                ["«Vamos.", text], auto_quote_roles=tp.get_segment_auto_quote_policy(params))
            for role in ("NARRATOR", "SPOKEN"):
                self.assertTrue(tp.validate_segment_for_params(
                    text, rows((role, text[1:])), params, analysis)["passed"])

        text += "»"
        _, analysis = pq.iter_chunk_quote_analyses(["«Vamos.", text], auto_quote_roles=False)
        self.assertEqual([(0, 1)], analysis.get("unverified_carried_ranges"))
        self.assertTrue(tp.is_marks_split_unvouched(analysis))
        for role in ("NARRATOR", "SPOKEN"):
            self.assertEqual(role == "SPOKEN", tp.validate_segment_for_params(
                text, rows((role, text[1:-1])), LLMGenParams(segmentation="lexical"), analysis)["passed"])

        text += " dijo él."
        _, analysis = pq.iter_chunk_quote_analyses(["«Vamos.", text], auto_quote_roles=False)
        for role in ("NARRATOR", "SPOKEN"):
            reply = rows((role, "Luego volví a casa."), ("NARRATOR", "dijo él."))
            params = LLMGenParams(segmentation="lexical")
            self.assertEqual(role == "SPOKEN", tp.validate_segment_for_params(text, reply, params, analysis)["passed"])
            reply[-1]["type"] = "SPOKEN"
            self.assertFalse(tp.validate_segment_for_params(text, reply, params, analysis)["passed"])

        for first, text in (("“Go.", "” she said."), ("„Geh.", "“, sagte sie."), ("«Va.", "» dijo él.")):
            _, analysis = pq.iter_chunk_quote_analyses([first, text], auto_quote_roles=False)
            self.assertFalse(tp.validate_segment_for_params(
                text, rows(("SPOKEN", text[1:].strip())), LLMGenParams(segmentation="lexical"), analysis)["passed"])

    def test_previous_ending_only_suggests_narration_without_a_reopener(self):
        for opening in ("“", ""):
            _, analysis = pq.iter_chunk_quote_analyses(["“Go home.", opening + "Then rest.”"])
            prompt = tp.get_segment_user_prompt("TARGET", analysis)
            self.assertIn("“Go home.", prompt)
            self.assertEqual(not opening, "resume narration" in prompt)

    def test_large_target_counts_the_previous_ending_and_replays_saved_cuts(self):
        from generate_script import LLMGenParams
        from three_pass_run_spec import canonical_spec
        from unittest.mock import patch

        source = "Mira turned. “Go home. " + " ".join(
            f"Walk past gate {i} and count the stones." for i in range(2500))
        params = LLMGenParams(segmentation="lexical", context_length=8387, max_tokens=4096, hard_max_tokens=16384)
        threshold = canonical_spec(prepared_text=source, model_name="m", chunk_size=30000, params=params,
                                   options={}, relocate_source_cuts=True)
        self.assertEqual(tp.CONTEXT_BINARY_RANK_CUT_PLAN, tp.get_source_cut_plan(threshold["spec"]))
        previous = tp.get_segment_chunk_records(source, 31000, params, relocate_source_cuts=tp.EVENT_PHRASE_RANK_CUT_PLAN)
        self.assertEqual(14, len(previous))
        admitted = canonical_spec(prepared_text=source, model_name="m", chunk_size=31000, params=params,
                                  options={}, relocate_source_cuts=True)
        records = admitted["chunk_records"]
        replay = tp.get_segment_chunk_records(source, 31000, params, relocate_source_cuts=tp.get_source_cut_plan(admitted["spec"]))
        self.assertEqual(records, replay)
        for layout, fits in ((previous, False), (records, True)):
            chunks = [rec["text"] for rec in layout]
            results = []
            for chunk, analysis in zip(chunks, pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=False), strict=True):
                if not analysis.get("previous_quote_tail"):
                    continue
                system, template = tp.get_segment_request_prompts(params, chunk=chunk, quote_analysis=analysis)
                prompt = tp.get_segment_user_prompt(template.format(chunk=chunk), analysis)
                output = tp.resolve_completion_ceiling(len(chunk.split()), params, source_text=chunk)
                results.append(tp.does_request_fit_context(system, prompt, params, output, allow_retry_growth=True))
            self.assertTrue(results)
            self.assertEqual(fits, all(results))

        # Exercise the first piece of a relocation proposal, before the
        # final layout check can hide a missing tail by shrinking the target.
        first, second = (r["text"] for r in previous[:2])

        def propose(text, **options):
            fits = options["fits_relocated_group"]
            self.assertFalse(fits([second], 1, [first].__getitem__, True))
            return records

        with patch_family(THREE_PASS_FAMILY, "split_into_chunk_records", side_effect=propose):
            tp.get_segment_chunk_records(source, 31000, params, relocate_source_cuts=True)

    def test_worker_split_keeps_previous_ending_and_accepts_narration(self):
        from unittest.mock import patch
        import tests.test_recovery_validation_matrix as matrix

        first = "“Go home. " + " ".join(f"Walk past gate {i}." for i in range(65))
        left = " ".join(f"Lamp {i} went dark." for i in range(26))
        right = " ".join(f"Door {i} swung shut." for i in range(26))
        target = left + "\n\n" + right
        opening = rows(("SPOKEN", first[1:]))
        replies = {first: opening, left: rows(("NARRATOR", left)), right: rows(("NARRATOR", right))}
        config = matrix._config(custom_chunk=len(first))
        config["generation"]["three_pass_segmentation"] = "lexical"
        harness = matrix._Harness({}, config=config, source_text=first + "\n\n" + target)
        try:
            command, _, _, receipt = harness.admit()
            self.assertEqual(2, receipt["chunk_count"])
            prompts = []
            pick = matrix._pick

            def answer(tag, payloads, fail, calls, text):
                if tag == "segment":
                    prompts.append(text)
                    if text.endswith(target):
                        raise RuntimeError("Fail only the whole request")
                return pick(tag, payloads, fail, calls, text)

            with patch.object(matrix, "_pick", side_effect=answer):
                payloads = dict(matrix._payloads(), segment_by_source=replies)
                harness.worker(command, matrix._factory(payloads, fail=("attribute",)), policy="fail")
            saved = tp.load_generation_delta_checkpoint(harness.artifact_paths()["checkpoint"])
            self.assertTrue(any(prompt.endswith(target) for prompt in prompts))
            self.assertTrue(any(prompt.endswith(left) and first[-240:] in prompt and first not in prompt
                                for prompt in prompts))
            self.assertTrue(any(prompt.endswith(right) and not prompt.endswith(target) for prompt in prompts))
            self.assertEqual(2, saved["chunks_done"])
            self.assertEqual(opening + replies[left] + replies[right], saved["segmented"])
        finally:
            harness.close()

    def test_compact_lexical_uses_carried_speech(self):
        from compact_pass1 import segment_chunk_compact
        from generate_script import LLMGenParams
        from tests.test_pass_boundary_retry_regressions import client_for

        text = "Then rest.”"
        _, analysis = pq.iter_chunk_quote_analyses(["“Go now.", text], auto_quote_roles=False)
        client, calls = client_for([([{"n": 1, "type": "SPOKEN"}], "stop")])
        result = segment_chunk_compact(client, "m", text, LLMGenParams(segmentation="lexical", pass1_format="compact"),
                                       quote_analysis=analysis)
        self.assertIn("“Go now.", calls[0]["messages"][-1]["content"])
        self.assertEqual(rows(("SPOKEN", "Then rest.")), result)

    def test_segment_rejects_echoed_previous_ending(self):
        from generate_script import LLMGenParams
        from tests.test_pass_boundary_retry_regressions import client_for

        echo = "Walk past gate 28. Walk past gate 29."
        text = " ".join(f"Lamp {i} went dark." for i in range(20))
        _, analysis = pq.iter_chunk_quote_analyses(["“Go now. " + echo, text], auto_quote_roles=False)
        client, _ = client_for([(rows(("SPOKEN", echo), ("NARRATOR", text)), "stop")])
        failures = []
        self.assertEqual([], tp.segment_chunk(client, "m", text, LLMGenParams(segmentation="lexical"),
                                              max_retries=0, quote_analysis=analysis, failure_sink=failures))
        self.assertIn("context_bleed", failures[0])

    def test_preflight_counts_the_previous_ending(self):
        from generate_script import LLMGenParams

        params = LLMGenParams(segmentation="llm", pass1_format="compact", context_length=32768)
        settings = dict(segmentation="llm", chunk_size=600, max_tokens=params.max_tokens)
        sizes = []
        for mark in ("", "“"):
            first = mark + " ".join(f"Walk past gate {i}." for i in range(29))
            report = tp.build_three_pass_request_preflight(first + "\n\nThe lamps went out. The gate swung open. The road lay empty. Rain fell.", settings, 32768, 1,
                                                            params=params)
            self.assertEqual(2, report["chunk_count"])
            sizes.append({r["stage"]: r["prompt_tokens"] for r in report["requests"]})
        for stage in ("segment", "segment_compact"):
            self.assertGreater(sizes[1][stage], sizes[0][stage] + 80)

    def test_doubt_stays_with_its_own_speech(self):
        for middle, doubtful in (("Rain fell.", True), ("Rain fell.” She said, “Go", False),
                                 ("Rain fell. “Run", False)):
            with self.subTest(middle=middle):
                _, cut, last = pq.iter_chunk_quote_analyses(["“Go.", middle, "“Next.”"], auto_quote_roles=False)
                self.assertEqual(doubtful, bool(cut.get("unverified_open_end")))
                self.assertEqual(doubtful, tp.is_marks_split_unvouched(last))

        text = "“First.\n\nSecond,” she said. “Go.\n\nRain fell."
        analysis = pq.analyze_outer_quote_regions(text, auto_quote_roles=False)
        self.assertEqual([(text.index("Rain"), len(text))], analysis["unverified_carried_ranges"])
        settled = pq.analyze_outer_quote_regions('"Go.\n\nThen rest," she said.', auto_quote_roles=False)
        self.assertFalse(settled.get("unverified_carried_ranges"))
        text = "The board was 5” wide today.” Then she left."
        _, measured = pq.iter_chunk_quote_analyses(["“Go.", text], auto_quote_roles=False)
        self.assertFalse(measured.get("unverified_carried_ranges"))
        text = "The board was 5” wide today. “Run,” he said."
        _, measured = pq.iter_chunk_quote_analyses(["“Go.", text], auto_quote_roles=False)
        self.assertEqual([(0, text.index("“"))], measured.get("unverified_carried_ranges"))

    def test_closed_or_repaired_speech_clears_its_own_doubt(self):
        for left in ("“Go home.\n\nRain fell.\n\n“Yes,” he said. She began: “We",
                     "“Go home.\n\nRain fell.\n\n“Yes. “Then we"):
            for mark in ("", "“"):
                with self.subTest(left=left, mark=mark):
                    # The old speech is doubtful. Only the new cut can cast
                    # doubt on the independent speech that follows it.
                    chunks = [left, mark + "went home.” Then she slept."]
                    first, second = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=False)
                    self.assertTrue(tp.is_marks_split_unvouched(first))
                    self.assertFalse(first.get("unverified_open_end"))
                    self.assertEqual(1, second["initial_depth"])
                    self.assertEqual(not mark, tp.is_marks_split_unvouched(second))
                    self.assertEqual(rows(("SPOKEN", "went home."), ("NARRATOR", "Then she slept.")),
                                     second["regions"])

    def test_skip_cannot_save_narration_inside_a_carried_quote(self):
        speech = "“Go home. " + " ".join(f"Walk past gate {i}." for i in range(35)) + " Be safe."
        lights = " ".join(f"Lamp {i} went dark." for i in range(35)) + " Rain fell."
        for left in (speech, speech + "\n\n" + lights):
            with self.subTest(cut_after_speech=left == speech):
                self.check_skip_refusal(left)

    def check_skip_refusal(self, left):
        from unittest.mock import patch
        from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads

        right = "Morning came. The streets were empty."
        harness = _Harness({}, config=_config(force_segment_llm=True, custom_chunk=len(left)),
                           source_text=left + "\n\n" + right)
        self.addCleanup(harness.close)
        command, _, _, receipt = harness.admit()
        self.assertEqual(2, len(receipt["spec"]["chunk_digests"]))
        # Reproduce a saved failure on the second chunk of an admitted book.
        segment = tp.segment_chunk_adaptively
        with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=lambda *a, **kw: (
                [] if a[2] == right else segment(*a, **kw))):
            self.assertEqual(1, harness.worker(command, _factory(_payloads()), policy="fail"))
        saved = tp.load_generation_delta_checkpoint(harness.artifact_paths()["checkpoint"])
        self.assertEqual(("segment_failed", 1), (saved["stage"], saved["chunks_done"]))
        before = harness.snapshot()
        response = harness.api("post", "/api/generate_script/skip", {"chunk": 2})
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual("unvouched_quote_split", response.json()["detail"]["findings"][0]["code"])
        self.assertEqual(before, harness.snapshot())

    def test_failed_model_cannot_restore_a_damaged_continuation(self):
        from unittest.mock import patch
        from generate_script import LLMGenParams

        chunks = ["“Go home.", "Rain fell."]
        with patch_family(THREE_PASS_FAMILY, "segment_chunk", return_value=[]) as attempt:
            _, second = pq.iter_chunk_quote_analyses(chunks)
            with self.subTest(cut_after_speech=True):
                self.assertEqual([], tp.segment_chunk_adaptively(
                    None, "m", chunks[1], LLMGenParams(segmentation="llm"), quote_analysis=second))
                attempt.assert_called()
        chunks = ["“Go home.\n\nThe lights went down.", "Rain fell."]
        with patch_family(THREE_PASS_FAMILY, "segment_chunk", return_value=[]):
            for chunk, analysis in zip(chunks, pq.iter_chunk_quote_analyses(chunks), strict=True):
                with self.subTest(chunk=chunk):
                    self.assertEqual([], tp.segment_chunk_adaptively(
                        None, "m", chunk, LLMGenParams(segmentation="llm"), quote_analysis=analysis))

    def test_adaptive_split_keeps_the_parent_and_cut_in_doubt(self):
        from unittest.mock import patch
        from generate_script import LLMGenParams

        speech = "He turned. “Go home. " + " ".join(f"Walk past gate {i}." for i in range(30))
        lights = " ".join(f"Lamp {i} went dark." for i in range(35))
        rain = " ".join(f"Street {i} flooded." for i in range(35))
        marked = "“Take the lantern,” he said. " + lights + "\n\n" + rain
        for mode in ("lexical", "auto", "llm"):
            params = LLMGenParams(segmentation=mode)
            policy = tp.get_segment_auto_quote_policy(params)
            for chunks in ([speech + "\n\n" + lights], [speech, lights + "\n\n" + rain]):
                with self.subTest(mode=mode, carried=len(chunks) > 1):
                    analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))[-1]
                    self.assertTrue(tp.is_marks_split_unvouched(analysis))
                    with patch_family(THREE_PASS_FAMILY, "segment_chunk", return_value=[]) as attempt:
                        result = tp.segment_chunk_adaptively(None, "m", chunks[-1], params, quote_analysis=analysis)
                    self.assertEqual([], result)
                    self.assertEqual([chunks[-1], *chunks[-1].split("\n\n")],
                                     [call.args[2] for call in attempt.call_args_list])
                    for call in attempt.call_args_list[1:]:
                        self.assertTrue(tp.is_marks_split_unvouched(call.kwargs["quote_analysis"]))
            with self.subTest(mode=mode, marked=True):
                _, analysis = pq.iter_chunk_quote_analyses([speech, marked], auto_quote_roles=policy)
                with patch_family(THREE_PASS_FAMILY, "segment_chunk", return_value=[]) as attempt:
                    result = tp.segment_chunk_adaptively(None, "m", marked, params, quote_analysis=analysis)
                self.assertEqual(rows(("SPOKEN", "Take the lantern,"),
                                      ("NARRATOR", "he said. " + lights + "\n\n" + rain)), result)
                self.assertEqual(0 if mode == "lexical" else 1, attempt.call_count)

        # A known close settles the whole speech, but splitting removes
        # that evidence from the first half. The new cut still needs proof.
        source = speech + "\n\n" + lights + "”"
        self.assertFalse(tp.is_marks_split_unvouched(pq.analyze_outer_quote_regions(source)))
        with patch_family(THREE_PASS_FAMILY, "segment_chunk", return_value=[]) as attempt:
            self.assertEqual([], tp.segment_chunk_adaptively(None, "m", source, LLMGenParams(segmentation="llm")))
        self.assertTrue(tp.is_marks_split_unvouched(attempt.call_args.kwargs["quote_analysis"]))

    def test_worker_cannot_save_adaptive_halves_as_speech_after_failure(self):
        from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads

        speech = "He turned. “Go home. " + " ".join(f"Walk past gate {i}." for i in range(30))
        lights = " ".join(f"Lamp {i} went dark." for i in range(35))
        for mode in ("lexical", "auto", "llm"):
            with self.subTest(mode=mode):
                config = _config()
                config["generation"]["three_pass_segmentation"] = mode
                harness = _Harness({}, config=config, source_text=speech + "\n\n" + lights)
                self.addCleanup(harness.close)
                command, _, _, receipt = harness.admit()
                self.assertEqual(1, len(receipt["spec"]["chunk_digests"]))
                calls = []
                self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("segment",), calls=calls),
                                                   policy="fail"))
                saved = tp.load_generation_delta_checkpoint(harness.artifact_paths()["checkpoint"])
                self.assertEqual(("segment_failed", 0, []), (saved["stage"], saved["chunks_done"], saved["segmented"]))
                self.assertEqual({"segment"}, set(calls))

    def test_reopening_or_repair_does_not_clear_an_intervening_paragraph(self):
        for source in ("“Go home.\n\nThe lights went down. “Yes,” he said.",
                       "“Go home.\n\nThe lights went down.\n\n“Yes,” he said.",
                       "“We went on.\n\nIt rained.\n\n“Then we slept,” he said.",
                       "王明喊道：“快躲开！\n\n石块滚落下来。“好的。”他说。",
                       "「行こう。\n\n雨が降り出した。「うん。」と彼は言った。",
                       "“The speech never closes\u2029Mara went home. “Go,” she said.",
                       "“Dear friend,\n\nYour letter arrived.\n\n“Thank you.”"):
            with self.subTest(source=source):
                self.assert_unvouched(source)

    def test_reporting_tags_do_not_depend_on_the_opening_mark(self):
        for source in ("»Geh heim, sagte er.\n\n»Ja!«, sagte Ma.",
                       "“Geh heim, sagte er.\n\n“Ja!”, sagte Ma.",
                       "« Rentre, dit-il.\n\n« Oui ! », dit Ma.",
                       "«Va' a casa, disse lui.\n\n«Sì!», disse Ma.",
                       "«Иди домой, сказал он.\n\n«Да!» — сказала Ма.",
                       "«Vete a casa, dijo él.\n\n«¡Sí!», dijo Ma.",
                       "„Geh heim, sagte der Vater.\n\n„Ja!“ sagte Ma."):
            with self.subTest(source=source):
                self.assert_unvouched(source)

    def test_inverted_subjects_before_a_reopen_are_not_speech(self):
        for tag in ("sagte der alte Mann.", "sagte die Alte.", "сказал старик.", "сказал я.",
                    "powiedział stary ojciec.", "rzekł ojciec.", "disse o pai."):
            with self.subTest(tag=tag):
                self.assert_unvouched(f"“Ah, {tag}\n\n“Yes,” said Tom.")

    def test_english_verb_objects_belong_to_the_continued_speech(self):
        for first in ("He said so.", "Then the captain called me.", "So I said it.",
                      "Jim says hello.", "The judge demands it."):
            with self.subTest(first=first):
                source = f"“{first}\n\n“Then we left,” he said."
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=False)
                expected = rows(("SPOKEN", first), ("SPOKEN", "Then we left,"), ("NARRATOR", "he said."))
                for mode in ("lexical", "quotes"):
                    self.assertEqual((expected, "quote_presegmented"),
                                     tp.quote_regions_decision(mode, source, analysis, auto_quote_roles=False))
        self.assert_unvouched("“Go home, said Tom.\n\n“Yes,” he said.")

    def test_embedded_clauses_stay_with_the_speaker(self):
        for first in ("That is what he said.", "‘Go home!’ That’s what he said.",
                      "‘Go home,’ they says. ‘Come back!’ That’s what he said."):
            with self.subTest(first=first):
                source = f"“{first}\n\n“We went home.”"
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=False)
                self.assertFalse(tp.is_marks_split_unvouched(analysis))
                for mode in ("lexical", "quotes"):
                    self.assertEqual((rows(("SPOKEN", first), ("SPOKEN", "We went home.")), "quote_presegmented"),
                                     tp.quote_regions_decision(mode, source, analysis, auto_quote_roles=False))
        self.assert_certified("„Er sagte es.\n\n„Dann schliefen wir“, sagte er.",
                              rows(("SPOKEN", "Er sagte es."), ("SPOKEN", "Dann schliefen wir"),
                                   ("NARRATOR", ", sagte er.")))
        self.assert_certified("«Il m'a dit.\nEt puis : «Viens ici.» C'était tout.\n\n«Et après.»",
                              rows(("SPOKEN", "Il m'a dit.\nEt puis : Viens ici. C'était tout."),
                                   ("SPOKEN", "Et après.")))
        self.assert_unvouched("„Geh heim, sagte es.\n\n„Ja!“ sagte Ma.")

    def test_headings_are_not_printed_speakers(self):
        for heading in ("Act One", "Book Two", "Scene", "Contents", "Preface", "Volume Two"):
            with self.subTest(heading=heading):
                self.assertEqual(rows(("NARRATOR", heading + ":"), ("SPOKEN", "Wait!")),
                                 pq.split_outer_quote_regions(f"{heading}: “Wait!”"))

    def test_inch_and_mismatched_outer_closer_keep_their_roles(self):
        for source, expected, reason in (
                ('“Sure," the 6" board is fine.”', rows(("SPOKEN", "Sure,"), ("NARRATOR", 'the 6" board is fine.')),
                 "quote_presegmented_repaired"),
                ('"Go “home” now. "Fine," she said.', rows(("SPOKEN", "Go home"), ("NARRATOR", "now."),
                                                          ("SPOKEN", "Fine,"), ("NARRATOR", "she said.")),
                 "quote_presegmented")):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source)
                self.assertEqual((expected, reason), tp.quote_regions_decision("quotes", source, analysis))

    def test_bare_names_and_japanese_second_opener_keep_their_roles(self):
        for source, expected in (
                ("Jem “no, sir.”", rows(("NARRATOR", "Jem"), ("SPOKEN", "no, sir."))),
                ("MARY “well, I never.”", rows(("NARRATOR", "MARY"), ("SPOKEN", "well, I never."))),
                ("「彼は言った。「来い。」それだけだ。",
                 rows(("SPOKEN", "彼は言った。"), ("SPOKEN", "来い。"), ("NARRATOR", "それだけだ。")))):
            with self.subTest(source=source):
                analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=False)
                for mode in ("lexical", "quotes"):
                    entries, reason = tp.quote_regions_decision(mode, source, analysis, auto_quote_roles=False)
                    self.assertEqual(expected, entries)
                    self.assertTrue(reason.startswith("quote_presegmented"))
