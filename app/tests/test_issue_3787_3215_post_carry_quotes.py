"""Step 1 reads quotations after a carried speech in their own context (#3787, #3215)."""
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
import quotation_style as qs
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests.test_issue_2928_comma_quotes import get_client
from tests.test_issue_3784_long_single_quotes import read_rows
from tests.test_quote_role_parse_gate import CARD, HEARD, UNPARSED


SONG = "Idris hummed “The Old Grey Mare” to the horse."
# Book style (if read through a copy), first chunk, carried words, closing mark, title sentence.
TITLES = (
    ("", "“Stay out", "there.", "”", SONG),
    ("", '"Stay out', "there.", '"', 'Idris hummed "Great Expectations" to the horse.'),
    ("", "„Bleib hier", "stehen.", "“", "Er summte „Das alte Pferd“ vor sich hin."),
    ("‘’", "‘Stay out", "there.", "’", "Idris hummed ‘The Old Grey Mare’ to the horse."),
    ("«»", "«Reste", "ici.", "»", "Idris fredonna «Le vieux cheval gris» en chemin."),
    ("「」", "「そこに", "いて。", "」", "彼は「古い馬」を口ずさんだ。"),
)
FIRST = "“Go home."
DOOR = "The door shut."
MIDDLE = "she said.\n\nSkill Dash acquired.\n\nShe ran."
RESTART = f"“Come,” {MIDDLE} "
STOP = "‘Stop!’ Bob said."
SIGN = "The sign read ‘Closed’."
MODES = ("auto", "llm", "lexical", "quotes")


def get_book(pair):
    return [f"{pair[0]}Line {number},{pair[1]} she said." for number in range(15)]


def get_run(chunks, mode="auto", *, style=None, system=False):
    params = LLMGenParams(segmentation=mode, quotation_style=style, model_system=system)
    analyses = pq.iter_chunk_quote_analyses(
        chunks, auto_quote_roles=worker.get_segment_auto_quote_policy(params), style=style)
    return params, list(analyses)[-1]


class PostCarryQuoteTests(unittest.TestCase):
    def assert_roles(self, chunk, params, analysis, right, wrong):
        report = worker.validate_segment_for_params(chunk, right, params, analysis)
        self.assertTrue(report["passed"], report["findings"])
        rejected = worker.validate_segment_for_params(chunk, wrong, params, analysis)
        self.assertFalse(rejected["passed"], wrong)
        self.assertTrue({"quote_region_misclassified", "crosses_quote_boundary"}.intersection(
            f["code"] for f in rejected["findings"]), rejected["findings"])

    def test_title_survives_the_worker_and_the_gate_on_either_side_of_a_paragraph_break(self):
        for style, first, words, closer, title in TITLES:
            for gap in ("" if closer == "」" else " ", "\n\n"):
                with self.subTest(style=style, title=title, gap=gap):
                    chunk = words + closer + gap + title
                    params, analysis = get_run([first, chunk], style=style)
                    self.assertEqual((1, 0), (analysis["initial_depth"], analysis["final_depth"]))
                    self.assertTrue(analysis.get("auto_quote_unverified"))
                    rows = read_rows("+" + words, "-" + title)
                    client = get_client(rows)
                    saved = worker.segment_chunk_adaptively(client, "stub", chunk, params, quote_analysis=analysis)
                    self.assertEqual(1, client.chat.completions.create.call_count)
                    self.assertEqual(rows, saved)
                    self.assert_roles(chunk, params, analysis, rows, read_rows("-" + words, "-" + title))
                    self.assertEqual(len(words), analysis["outer_quote_closers"][0])
                    self.assertEqual(analysis["outer_quote_pairs"][0][:2], analysis["auto_quote_spans"][-1][:2])

    @given(words=st.lists(st.sampled_from(("there", "by", "the", "old", "mill", "today")), min_size=1, max_size=10),
           gap=st.sampled_from((" ", "\n", "\n\n", "  ")))
    @example(words=["there"], gap=" ")
    def test_cut_length_shifts_the_hint_but_never_moves_the_carried_words_into_narration(self, words, gap):
        tail = " ".join(words) + "."
        chunk = tail + "”" + gap + SONG
        params, analysis = get_run(["“Stay out", chunk])
        start, end = chunk.index("“"), chunk.rindex("”")
        self.assertIn((start, end, None), pq.get_auto_quote_reply_spans(chunk, analysis, True) or ())
        self.assert_roles(chunk, params, analysis, read_rows("+" + tail, "-" + SONG), read_rows("-" + tail, "-" + SONG))

    def test_real_speech_after_a_cut_remains_spoken(self):
        for text, right, wrong in (
                ("“Go home,” he said.", ["+Go home,", "-he said."], ["-Go home,", "-he said."]),
                ("“Go home!”", ["+Go home!"], ["-Go home!"]),
                (SONG + " “Go home!”", ["-" + SONG, "+Go home!"], ["-" + SONG, "-Go home!"]),
                (SONG + " “Go home,” he said.", ["-" + SONG, "+Go home,", "-he said."],
                 ["-" + SONG, "-Go home,", "-he said."])):
            with self.subTest(text=text):
                chunk = "there.” " + text
                params, analysis = get_run(["“Stay out", chunk])
                self.assert_roles(chunk, params, analysis, read_rows("+there.", *right), read_rows("+there.", *wrong))

    def test_a_german_cut_closer_can_stay_on_the_reply_beside_a_title(self):
        _, first, words, closer, title = TITLES[2]
        chunk = words + closer + " " + title
        params, analysis = get_run([first, chunk])
        rows = read_rows("+" + words + closer, "-" + title)
        self.assertTrue(worker.validate_segment_for_params(chunk, rows, params, analysis)["passed"])
        self.assertEqual(read_rows("+" + words, "-" + title), pq.get_book_spelled_rows(chunk, rows, analysis))

    def test_reopened_paragraphs_keep_chunk_offsets_on_both_sides_of_the_title(self):
        chunk = "“Stay here.\n\n“And wait.” " + SONG + " “Go now.\n\n“Don’t wait,” Bob said."
        params, analysis = get_run([FIRST, chunk])
        self.assertEqual((chunk.index("“And"), chunk.index("“Don’t")), analysis["auto_quote_continuations"])
        rows = read_rows("+Stay here.", "+And wait.", "-" + SONG, "+Go now.", "+Don’t wait,", "-Bob said.")
        self.assert_roles(chunk, params, analysis, rows, [*rows[:4], *read_rows("-Don’t wait,", "-Bob said.")])
        self.assertTrue(pq.is_completed_prefix_matching(
            read_rows("+Go home.") + rows, [FIRST, chunk], 2, auto_quote_roles=True))

    def test_single_speech_after_a_restart_or_on_its_own_in_an_american_book(self):
        for mode in MODES:
            for history, lead in (([FIRST], DOOR + " "), ([FIRST], ""), ([], DOOR + " ")):
                for book in ([], get_book("“”")):
                    chunk = lead + RESTART + STOP
                    chunks = book + history + [chunk]
                    with self.subTest(mode=mode, book=len(book), history=history, lead=lead):
                        if book:
                            source = "\n\n".join(chunks)
                            self.assertEqual("“”", qs.find_quotation_style(source))
                            self.assertEqual("", qs.get_book_style(source))
                        params, analysis = get_run(chunks, mode)
                        self.assertNotIn("marks", analysis)
                        self.assertEqual(int(bool(history)), analysis["initial_depth"])
                        prefix = (["-" + DOOR] if lead else []) + ["+Come,"]
                        right = read_rows(*prefix, "-" + MIDDLE, "+Stop!", "-Bob said.")
                        wrong = read_rows(*prefix, "-" + MIDDLE + " " + STOP)
                        self.assert_roles(chunk, params, analysis, right, wrong)
                        if history and lead:
                            self.assertEqual([(0, len(lead))], analysis["unverified_carried_ranges"])
                            self.assertTrue(worker.validate_segment_for_params(
                                chunk, read_rows("+" + DOOR) + right[1:], params, analysis)["passed"])
                        decided, _ = worker.quote_regions_decision(mode, chunk, analysis)
                        if decided or mode == "quotes":
                            self.assertIn(right[-2], decided)
                            self.assertIn(right[-1], decided)

    def test_standalone_singles_and_apostrophes_need_no_other_copy_of_the_words(self):
        for mode in MODES:
            for speech in ("Stop!", "Don’t run!", "’tis late,"):
                for lead in ("", "Bob’s dog barked. "):
                    with self.subTest(mode=mode, lead=lead, speech=speech):
                        chunk = f"{lead}‘{speech}’ Bob said."
                        params, analysis = get_run([chunk], mode)
                        prefix = ["-" + lead.strip()] if lead else []
                        right = read_rows(*prefix, "+" + speech, "-Bob said.")
                        self.assert_roles(chunk, params, analysis, right, read_rows("-" + chunk))
                        self.assert_roles(chunk, params, None, right, read_rows("-" + chunk))
                        self.assertEqual(right, worker.segment_chunk_adaptively(
                            get_client(right), "stub", chunk, params, quote_analysis=analysis))

    def test_straight_single_quotes_need_no_other_copy_of_the_words(self):
        for mode in MODES:
            for speech in ("Stop!", "Don't run!"):
                for lead in ("", "Bob's dog barked. "):
                    with self.subTest(mode=mode, lead=lead, speech=speech):
                        chunk = f"{lead}'{speech}' Bob said."
                        params, analysis = get_run([chunk], mode)
                        prefix = ["-" + lead.strip()] if lead else []
                        right = read_rows(*prefix, "+" + speech, "-Bob said.")
                        self.assert_roles(chunk, params, analysis, right, read_rows("-" + chunk))

    def test_carried_british_title_passes_plain_validation_in_other_modes(self):
        chunk = "there.’ Idris hummed ‘The Old Grey Mare’ to the horse."
        right = read_rows("+there.", "-Idris hummed ‘The Old Grey Mare’ to the horse.")
        for mode in ("llm", "lexical", "quotes"):
            with self.subTest(mode=mode):
                params, analysis = get_run(["‘Stay out", chunk], mode, style="‘’")
                self.assertNotIn("narrated_single_quote_ranges", analysis)
                report = worker.validate_segment_for_params(chunk, right, params, analysis)
                self.assertTrue(report["passed"], report["findings"])
                controls = worker.validate_segment_for_controls(
                    chunk, right, auto_quote_roles=False, quoted_must_be_spoken=True,
                    unquoted_must_be_narrator=True)
                self.assertTrue(controls["passed"], controls["findings"])

    def test_a_narrated_single_term_keeps_apostrophes_as_narration(self):
        for mode in MODES:
            for chunk in ("Bob’s sign read ‘Closed’.", "The boys’ sign read ‘Closed’."):
                before, after = chunk.split("‘Closed’")
                params, analysis = get_run([chunk], mode)
                right = read_rows("-" + chunk)
                wrong = read_rows("-" + before.strip(), "+Closed", "-" + after.strip())
                self.assert_roles(chunk, params, analysis, right, wrong)

    def test_narrated_single_term_cannot_be_given_a_voice(self):
        for mode in MODES:
            for head, lead, prefix in (([], "", []), ([FIRST], DOOR + " " + RESTART, ["-" + DOOR, "+Come,"]),
                                       ([FIRST], RESTART, ["+Come,"])):
                with self.subTest(mode=mode, lead=lead):
                    chunk = lead + SIGN
                    params, analysis = get_run(head + [chunk], mode)
                    frame = "-" + (MIDDLE + " " if lead else "")
                    right = read_rows(*prefix, frame + SIGN)
                    wrong = read_rows(*prefix, frame + "The sign read", "+Closed", "-.")
                    self.assert_roles(chunk, params, analysis, right, wrong)

    def test_a_british_book_keeps_its_own_marks(self):
        chunk = DOOR + " " + RESTART.replace("“Come,”", "‘Come,’") + STOP
        chunks = get_book("‘’") + ["‘Go home.", chunk]
        params, analysis = get_run(chunks)
        self.assertEqual("‘’", qs.get_book_style("\n\n".join(chunks)))
        self.assertIn("marks", analysis)
        prefix = ["-" + DOOR, "+Come,"]
        self.assert_roles(chunk, params, analysis, read_rows(*prefix, "-" + MIDDLE, "+Stop!", "-Bob said."),
                          read_rows(*prefix, "-" + MIDDLE + " " + STOP))

    def test_a_system_row_does_not_hide_the_new_speech(self):
        chunk = DOOR + " " + RESTART + STOP
        prefix = read_rows("-" + DOOR, "+Come,", "-she said.") + [{"type": "SYSTEM", "text": "Skill Dash acquired."}]
        for mode in MODES:
            with self.subTest(mode=mode):
                params, analysis = get_run([FIRST, chunk], mode, system=True)
                self.assert_roles(chunk, params, analysis, prefix + read_rows("-She ran.", "+Stop!", "-Bob said."),
                                  prefix + read_rows("-She ran. " + STOP))

    def test_no_reset_for_an_open_turn_or_an_unclosed_title(self):
        for mode in MODES:
            for tail in ("The door shut. She ran. " + STOP, "there.” Idris hummed “The Old Grey Mare"):
                with self.subTest(mode=mode, tail=tail):
                    _, analysis = get_run([FIRST, tail], mode)
                    self.assertEqual(1, analysis["initial_depth"])
                    self.assertNotIn("carried_speech_restart", analysis)
                    self.assertFalse(analysis.get("auto_quote_spans"))
            tail = "“Stay here.\n\n“And wait.”"
            with self.subTest(mode=mode, tail=tail):
                params, analysis = get_run([FIRST, tail], mode)
                self.assert_roles(tail, params, analysis, read_rows("+Stay here.", "+And wait."),
                                  read_rows("+Stay here.", "-And wait."))

    def test_earlier_reading_keeps_the_plain_single_quote_rows(self):
        text = "‘Stop!’ Bob said."
        now = pq.analyze_outer_quote_regions(text, auto_quote_roles=False, earlier_reading=False)
        before = pq.analyze_outer_quote_regions(text, auto_quote_roles=False, earlier_reading=True)
        self.assertTrue(now.get("tagged_single_speech"))
        self.assertFalse(before.get("tagged_single_speech"))
        self.assertFalse(before.get("regions"))

    def test_post_carry_fields_stay_in_chunk_offsets(self):
        boundary = len("there.” ")
        chunk = "there.” " + '"Run!" she called. "Stop!" he said.'
        _, analysis = get_run(["“Stay out", chunk])
        self.assertEqual(['"Run!"', '"Stop!"'],
                         [chunk[a:b + 1] for a, b, _ in analysis["auto_quote_straight_defaults"]])
        chunk = "there.” " + "“A” and “B and “C” end."
        _, analysis = get_run(["“Stay out", chunk])
        self.assertEqual(["“B and "], [chunk[a:b] for a, b in analysis["auto_quote_unpaired_ranges"]])
        chunk = "there.” " + "‘The boys’ dog ran and the girls’ dog ran. ‘Then he left."
        _, analysis = get_run(["“Stay out", chunk])
        speech = analysis["auto_quote_spans"][-1][2]
        self.assertTrue(speech.ends)
        self.assertTrue(all(end >= boundary and chunk[end] == "’" for end in speech.ends))
        chunk = "there.” " + "‘He said “Stop” and then kept going."
        _, analysis = get_run(["“Stay out", chunk])
        speech = analysis["auto_quote_spans"][-1][2]
        self.assertEqual(["“Stop”"], [chunk[a:b + 1] for a, b, _ in speech.inner])
        chunk = "there.” " + f"{UNPARSED}{CARD} ‘Shut the east gate!’ {HEARD}"
        _, analysis = get_run(["“Stay out", chunk])
        start = chunk.index("‘Shut")
        self.assertEqual([{"start": start, "end": start + len("‘Shut the east gate!’") - 1, "reason": "no_parse_verb"}],
                         analysis["auto_quote_abstentions"])

    def test_a_repaired_remainder_stays_unverified(self):
        chunk = "there.” " + "Tom left. Bye.” She waved.\n\n“Hi,” he said."
        _, analysis = get_run(["“Stay out", chunk])
        self.assertIsNone(analysis.get("post_carry_start"))
        self.assertIsNone(analysis.get("auto_quote_spans"))
        self.assertNotIn("auto_quote_unpaired_ranges", analysis)

    def test_a_carried_pause_has_no_post_carry_reading(self):
        chunk = "?”\n\nNela photocopied the “Keep these panes shut!” which occupied the center of the card."
        _, analysis = get_run(["“…", chunk])
        self.assertIsNone(analysis.get("post_carry_start"))
        self.assertIsNone(analysis.get("auto_quote_spans"))
        self.assertTrue(analysis.get("auto_quote_unverified"))

    def test_legacy_kept_single_marks_resume_after_a_carry(self):
        chunks = ["«…", "—» Then “Stay quiet.\n\n“Meet me", "at the gate!” Idris said. ‘Come in,’ he added."]
        rows = read_rows("+«…", "+—»", "-Then", "+Stay quiet.", "+Meet me",
                         "+at the gate!", "-Idris said.", "+‘Come in,’", "-he added.")
        self.assertTrue(pq.is_completed_prefix_matching(rows, chunks, 3, auto_quote_roles=True))
        wrong = read_rows("+«…", "+—»", "-Then", "+Stay quiet.", "+Meet me",
                          "+at the gate!", "-Idris said.", "-‘Come in,’ he added.")
        self.assertFalse(pq.is_completed_prefix_matching(wrong, chunks, 3, auto_quote_roles=True))
        params, analysis = get_run(chunks)
        self.assertFalse(worker.validate_segment_for_params(
            chunks[-1], rows[5:], params, analysis)["passed"])
        bare = read_rows("+at the gate!", "-Idris said.", "+Come in,", "-he added.")
        self.assertTrue(worker.validate_segment_for_params(
            chunks[-1], bare, params, analysis)["passed"])

    def test_resume_checks_the_tag_even_when_the_older_reading_would_lose_it(self):
        for lead in (DOOR + " ", ""):
            chunks = [FIRST, lead + RESTART + STOP]
            _, analysis = get_run(chunks)
            self.assertNotIn("auto_quote_spans", pq.get_earlier_quote_analysis(chunks[-1], analysis))
            prefix = ["+Go home."] + (["-" + DOOR] if lead else []) + ["+Come,"]
            for mode in MODES:
                params, _ = get_run(chunks, mode)
                marks = worker.get_step1_quote_resolutions(chunks, params)
                for suffix, accepted in ((["-" + MIDDLE, "+Stop!", "-Bob said."], True),
                                         (["-" + MIDDLE + " " + STOP], False),
                                         (["-" + MIDDLE, "-Stop!", "-Bob said."], False)):
                    rows = read_rows(*prefix, *suffix)
                    for options in ({}, dict(segment_controls=params, quote_resolutions=marks,
                                             resolutions=worker.get_missing_resolutions(marks),
                                             segment_chunk_counts=[1, len(rows) - 1])):
                        with self.subTest(mode=mode, lead=lead, suffix=suffix, controls=bool(options)):
                            self.assertEqual(accepted, pq.is_completed_prefix_matching(
                                rows, chunks, 2, auto_quote_roles=mode == "auto", **options))

    def test_resume_keeps_both_old_and_new_title_rows(self):
        chunks = ["“Stay out", "there.” " + SONG]
        _, analysis = get_run(chunks)
        self.assertNotIn("auto_quote_spans", pq.get_earlier_quote_analysis(chunks[-1], analysis))
        for rows in (read_rows("+Stay out", "+there.", "-" + SONG),
                     read_rows("+Stay out", "+there.", "-Idris hummed", "+The Old Grey Mare", "-to the horse.")):
            self.assertTrue(pq.is_completed_prefix_matching(rows, chunks, 2, auto_quote_roles=True))
        self.assertFalse(pq.is_completed_prefix_matching(
            read_rows("+Stay out", "-there.", "-" + SONG), chunks, 2, auto_quote_roles=True))

    def test_resume_checks_straight_quote_titles_without_carrying_narration(self):
        chunks = ['"Stay out', 'there." Idris hummed "Great Expectations" to the horse.']
        for rows in (read_rows("+Stay out", "+there.", '-Idris hummed "Great Expectations" to the horse.'),
                     read_rows("+Stay out", "+there.", "-Idris hummed", "+Great Expectations", "-to the horse.")):
            self.assertTrue(pq.is_completed_prefix_matching(rows, chunks, 2, auto_quote_roles=True))
        self.assertFalse(pq.is_completed_prefix_matching(
            read_rows("+Stay out", "-there.", '-Idris hummed "Great Expectations" to the horse.'),
            chunks, 2, auto_quote_roles=True))

    def test_resume_uses_quote_style_controls_on_a_british_book(self):
        book = get_book("‘’")
        book_rows = read_rows(*(row for number in range(15) for row in (f"+Line {number},", "-she said.")))
        params = LLMGenParams(segmentation="auto", quotation_style="‘’")
        cases = (
            ("‘Go home.", "The door shut. ‘Come,’ she said.\n\nShe ran. ‘Stop!’ Bob said.",
             read_rows("+Go home.", "-The door shut.", "+Come,", "-she said.\n\nShe ran.", "+Stop!", "-Bob said."),
             read_rows("+Go home.", "-The door shut.", "+Come,", "-she said.\n\nShe ran. ‘Stop!’ Bob said.")),
            ("‘Stay out", "there.’ Idris hummed ‘The Old Grey Mare’ to the horse.",
             read_rows("+Stay out", "+there.", "-Idris hummed ‘The Old Grey Mare’ to the horse."),
             read_rows("+Stay out", "-there.", "-Idris hummed ‘The Old Grey Mare’ to the horse.")),
        )
        for first, second, right_tail, wrong_tail in cases:
            with self.subTest(chunk=second):
                chunks = book + [first, second]
                marks = worker.get_step1_quote_resolutions(chunks, params)
                options = dict(segment_controls=params, quote_resolutions=marks,
                               resolutions=worker.get_missing_resolutions(marks))
                right = book_rows + right_tail
                wrong = book_rows + wrong_tail
                for rows, accepted in ((right, True), (wrong, False)):
                    counts = [2] * 15 + [1, len(rows) - 31]
                    self.assertEqual(accepted, pq.is_completed_prefix_matching(
                        rows, chunks, 17, auto_quote_roles=True, segment_chunk_counts=counts, **options))
