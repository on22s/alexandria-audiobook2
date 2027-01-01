"""Step 1 reads quotations after a carried speech in their own context (#3787, #3215)."""
import contextlib
import io
import itertools
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
import quotation_style as qs
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests.pass_quality_family import PASS_QUALITY_FAMILY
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
POLICIES = sorted({value for mod in PASS_QUALITY_FAMILY for name, value in vars(mod).items()
                   if name.endswith("_AUTO_QUOTE_ROLES") and isinstance(value, str)})
# A single-quoted part, its rows, and whether its marks or its tag settle it.
SINGLE_PARTS = (
    ("‘Come here.’", ["+Come here."]), ("‘Where are you going?’", ["+Where are you going?"]),
    ("Bob turned.", ["-Bob turned."]), ("The boys’ dog ran.", ["-The boys’ dog ran."]),
    ("‘Stop!’ Bob said.", ["+Stop!", "-Bob said."]), ("‘Don’t run,’ she said.", ["+Don’t run,", "-she said."]))
CARRIED_PARTS = (("‘Stop!’", "Bob said."), ("Idris hummed", "“The Old Grey Mare”", "to the horse."),
                 ("“Go now,”", "he said."), ("The sign read ‘Closed’.",))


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
                self.assertNotIn("single_quote_roles", analysis)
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
        self.assertEqual([(1, 6, "SPOKEN")], now.get("single_quote_roles"))
        self.assertEqual(read_rows("+Stop!", "-Bob said."), now.get("tagged_single_regions"))
        for options in (dict(earlier_reading=True), dict(earlier_reading=False, before_post_carry=True)):
            with self.subTest(options=options):
                before = pq.analyze_outer_quote_regions(text, auto_quote_roles=False, **options)
                self.assertNotIn("single_quote_roles", before)
                self.assertNotIn("reads_post_carry", before)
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
        # Only the split pause binds the copied quote, as its verb says (#3358).
        self.assertEqual([(-1, 1, "SPOKEN"), (25, 48, "NARRATOR")], analysis.get("auto_quote_spans"))
        self.assertTrue(analysis.get("auto_quote_unverified"))

    def test_legacy_kept_single_marks_resume_after_a_carry(self):
        chunks = ["«…", "—» Then “Stay quiet.\n\n“Meet me", "at the gate!” Idris said. ‘Come in,’ he added."]
        rows = read_rows("+«…", "+—»", "-Then", "+Stay quiet.", "+Meet me",
                         "+at the gate!", "-Idris said.", "+‘Come in,’", "-he added.")
        self.assertTrue(pq.is_completed_prefix_matching(rows, chunks, 3, auto_quote_roles=True))
        # The check of an earlier version accepted these rows too, so a saved run goes on with them.
        merged = rows[:5] + read_rows("+at the gate!", "-Idris said.", "-‘Come in,’ he added.")
        self.assertTrue(pq.is_completed_prefix_matching(merged, chunks, 3, auto_quote_roles=True))
        wrong = rows[:5] + read_rows("-at the gate!", "-Idris said.", "-‘Come in,’ he added.")
        self.assertFalse(pq.is_completed_prefix_matching(wrong, chunks, 3, auto_quote_roles=True))
        params, analysis = get_run(chunks)
        for old in (rows, merged):
            self.assertFalse(worker.validate_segment_for_params(chunks[-1], old[5:], params, analysis)["passed"])
        bare = read_rows("+at the gate!", "-Idris said.", "+Come in,", "-he added.")
        self.assertTrue(worker.validate_segment_for_params(
            chunks[-1], bare, params, analysis)["passed"])

    def test_resume_takes_the_new_split_and_the_rows_that_an_earlier_version_saved(self):
        for lead in (DOOR + " ", ""):
            chunks = [FIRST, lead + RESTART + STOP]
            _, analysis = get_run(chunks)
            self.assertNotIn("auto_quote_spans", pq.get_earlier_quote_analysis(chunks[-1], analysis))
            prefix = ["+Go home."] + (["-" + DOOR] if lead else []) + ["+Come,"]
            for mode in MODES:
                params, _ = get_run(chunks, mode)
                marks = worker.get_step1_quote_resolutions(chunks, params)
                # Marks-only rows have to be the marks' own rows. The marks alone read the door as speech.
                forced = mode == "quotes" and bool(lead)
                for suffix, saved, bare in ((["-" + MIDDLE, "+Stop!", "-Bob said."], True, True),
                                            (["-" + MIDDLE + " " + STOP], not forced, mode == "auto" or not lead),
                                            (["-" + MIDDLE, "-Stop!", "-Bob said."], mode in ("auto", "llm") or (
                                                mode == "lexical" and bool(lead)), False)):
                    rows = read_rows(*prefix, *suffix)
                    controls = dict(segment_controls=params, quote_resolutions=marks,
                                    resolutions=worker.get_missing_resolutions(marks),
                                    segment_chunk_counts=[1, len(rows) - 1])
                    for options, accepted in ((controls, saved), ({}, bare)):
                        with self.subTest(mode=mode, lead=lead, suffix=suffix, controls=bool(options)):
                            self.assertEqual(accepted, pq.is_completed_prefix_matching(
                                rows, chunks, 2, auto_quote_roles=mode == "auto", **options))
                rows = read_rows("+Go home.", *(["+" + DOOR] if lead else []), "-Come,", "-" + MIDDLE, "+Stop!", "-Bob said.")
                self.assertFalse(pq.is_completed_prefix_matching(
                    rows, chunks, 2, auto_quote_roles=mode == "auto", segment_controls=params, quote_resolutions=marks,
                    resolutions=worker.get_missing_resolutions(marks), segment_chunk_counts=[1, len(rows) - 1]))

    def test_resume_keeps_both_old_and_new_title_rows(self):
        chunks = ["“Stay out", "there.” " + SONG]
        _, analysis = get_run(chunks)
        self.assertNotIn("auto_quote_spans", pq.get_earlier_quote_analysis(chunks[-1], analysis))
        # An earlier version did not check the carried words here. Its saved rows go on, but no new reply can narrate them.
        old = read_rows("+Stay out", "-there.", "-" + SONG)
        for rows in (read_rows("+Stay out", "+there.", "-" + SONG), old,
                     read_rows("+Stay out", "+there.", "-Idris hummed", "+The Old Grey Mare", "-to the horse.")):
            self.assertTrue(pq.is_completed_prefix_matching(rows, chunks, 2, auto_quote_roles=True))
        self.assertFalse(pq.is_completed_prefix_matching(
            read_rows("+Stay out", "+there.", "-" + SONG.replace("Old ", "")), chunks, 2, auto_quote_roles=True))
        params, analysis = get_run(chunks)
        self.assertFalse(worker.validate_segment_for_params(chunks[1], old[1:], params, analysis)["passed"])

    def test_resume_keeps_saved_straight_quote_titles_and_the_gate_checks_the_carried_words(self):
        chunks = ['"Stay out', 'there." Idris hummed "Great Expectations" to the horse.']
        old = read_rows("+Stay out", "-there.", '-Idris hummed "Great Expectations" to the horse.')
        for rows in (read_rows("+Stay out", "+there.", '-Idris hummed "Great Expectations" to the horse.'), old,
                     read_rows("+Stay out", "+there.", "-Idris hummed", "+Great Expectations", "-to the horse.")):
            self.assertTrue(pq.is_completed_prefix_matching(rows, chunks, 2, auto_quote_roles=True))
        params, analysis = get_run(chunks)
        self.assertFalse(worker.validate_segment_for_params(chunks[1], old[1:], params, analysis)["passed"])

    def assert_answer_kept(self, chunk, truth, mode):
        params, analysis = get_run([chunk], mode)
        client = get_client(truth)
        with contextlib.redirect_stdout(io.StringIO()):
            saved = worker.segment_chunk_adaptively(client, "stub", chunk, params, quote_analysis=analysis)
        self.assertEqual(truth, saved)
        self.assertEqual(1, client.chat.completions.create.call_count)

    def test_untagged_speech_in_a_british_book_stays_with_the_model(self):
        for mode in ("llm", "lexical"):
            for chunk, truth in (
                    ("‘Come here.’", ["+Come here."]),
                    ("Bob turned. ‘Come here.’ The dog ran.", ["-Bob turned.", "+Come here.", "-The dog ran."]),
                    ("‘Stop!’ Bob said. ‘Come here.’", ["+Stop!", "-Bob said.", "+Come here."]),
                    ("‘Where are you going?’ she asked.\n\n‘Out,’ he said.\n\n‘Where?’\n\n‘Just out.’",
                     ["+Where are you going?", "-she asked.", "+Out,", "-he said.", "+Where?", "+Just out."])):
                with self.subTest(mode=mode, chunk=chunk):
                    self.assert_answer_kept(chunk, read_rows(*truth), mode)

    @given(parts=st.lists(st.sampled_from(SINGLE_PARTS), min_size=1, max_size=6),
           gap=st.sampled_from((" ", "\n\n")), mode=st.sampled_from(("llm", "lexical")))
    @example(parts=[SINGLE_PARTS[4], SINGLE_PARTS[0]], gap=" ", mode="lexical")
    def test_no_true_reply_in_single_quotes_is_refused_and_no_untagged_speech_is_certified(self, parts, gap, mode):
        chunk = gap.join(text for text, _ in parts)
        truth = read_rows(*(row for _, rows in parts for row in rows))
        params, analysis = get_run([chunk], mode)
        report = worker.validate_segment_for_params(chunk, truth, params, analysis)
        self.assertTrue(report["passed"], report["findings"])
        self.assertIsNone(worker.quote_regions_decision(mode, chunk, analysis)[0])
        for number, row in enumerate(truth):
            if row["text"] in ("Stop!", "Don’t run,"):
                wrong = [*truth[:number], dict(row, type="NARRATOR"), *truth[number + 1:]]
                self.assertFalse(worker.validate_segment_for_params(chunk, wrong, params, analysis)["passed"])

    def test_a_narrated_term_is_found_by_its_place_and_not_by_its_words(self):
        chunk = "‘Closed!’ Bob said. The sign read ‘Closed’."
        for mode in ("llm", "lexical"):
            with self.subTest(mode=mode):
                params, analysis = get_run([chunk], mode)
                self.assert_roles(chunk, params, analysis, read_rows("+Closed!", "-Bob said. The sign read ‘Closed’."),
                                  read_rows("+Closed!", "-Bob said. The sign read", "+Closed", "-."))
                self.assert_answer_kept(chunk, read_rows("+Closed!", "-Bob said. The sign read ‘Closed’."), mode)

    @given(parts=st.lists(st.sampled_from(CARRIED_PARTS), min_size=1, max_size=3),
           mode=st.sampled_from(("auto", "llm", "lexical")), door=st.booleans())
    @example(parts=[CARRIED_PARTS[0]], mode="auto", door=False)
    @example(parts=[CARRIED_PARTS[0], CARRIED_PARTS[1]], mode="llm", door=True)
    def test_a_run_goes_on_with_every_row_that_this_check_or_the_one_before_it_accepted(self, parts, mode, door):
        first, lead = (FIRST, [DOOR, "“Come,”", "she said."]) if door else ("“Stay out", ["there.”"])
        pieces = lead + [piece for part in parts for piece in part]
        chunks = [first, " ".join(pieces)]
        params, analysis = get_run(chunks, mode)
        policy = worker.get_segment_auto_quote_policy(params)
        before = pq._get_pre_carry_analysis(chunks[1], analysis, policy) or analysis
        marks = worker.get_step1_quote_resolutions(chunks, params)
        quoted = [number for number, piece in enumerate(pieces) if piece[0] in "“‘" or piece == "there.”"]
        accepted = 0
        # Each quotation is a speech or stays in the narrator's row.
        for spoken in itertools.product((True, False), repeat=len(quoted)):
            voiced = {number for number, is_speech in zip(quoted, spoken, strict=True) if is_speech}
            rows = []
            for number, piece in enumerate(pieces):
                if number in voiced or piece == "there.”":
                    rows.append(("+" if number in voiced else "-") + piece.strip("“”‘’"))
                elif rows and number - 1 not in voiced and pieces[number - 1] != "there.”":
                    rows[-1] += " " + piece
                else:
                    rows.append("-" + piece)
            rows = read_rows(*rows)
            if any(worker.validate_segment_for_params(chunks[1], rows, params, reading)["passed"]
                   for reading in (analysis, before)):
                accepted += 1
                self.assertTrue(pq.is_completed_prefix_matching(
                    read_rows("+" + first[1:]) + rows, chunks, 2, auto_quote_roles=policy, segment_controls=params,
                    quote_resolutions=marks, resolutions=worker.get_missing_resolutions(marks),
                    segment_chunk_counts=[1, len(rows)]), rows)
        self.assertTrue(accepted)

    def test_a_longer_row_and_a_control_that_is_off_stay_with_the_model(self):
        sign, stop = "The sign read ‘Closed’.", "‘Stop!’ Bob said."
        for chunk, rows, off in ((sign, read_rows("+" + sign), {}),
                                 (sign, read_rows("-The sign read", "+Closed", "-."), {"unquoted_must_be_narrator": False}),
                                 (stop, read_rows("-" + stop), {"quoted_must_be_spoken": False})):
            with self.subTest(chunk=chunk, off=off):
                params = LLMGenParams(segmentation="llm", **off)
                analysis = get_run([chunk], "llm")[1]
                self.assertTrue(worker.validate_segment_for_params(chunk, rows, params, analysis)["passed"])
                if off:
                    self.assertFalse(worker.validate_segment_for_params(
                        chunk, rows, LLMGenParams(segmentation="llm"), analysis)["passed"])

    def test_a_marks_only_run_resumes_with_its_own_split(self):
        chunk = "‘Stop!’ Bob said. She ran."
        params, analysis = get_run([chunk], "quotes")
        rows, resolution = worker.quote_regions_decision("quotes", chunk, analysis)
        self.assertEqual(read_rows("+Stop!", "-Bob said. She ran."), rows)
        marks = worker.get_step1_quote_resolutions([chunk], params)
        self.assertEqual([resolution], list(marks))
        for saved in (rows, read_rows("-" + chunk)):
            self.assertTrue(pq.is_completed_prefix_matching(
                saved, [chunk], 1, segment_controls=params, quote_resolutions=marks,
                resolutions=worker.get_missing_resolutions(marks), segment_chunk_counts=[len(saved)]))
        for bad in (read_rows("+Stop! Bob said. She ran."), read_rows("+" + chunk)):
            self.assertFalse(pq.is_completed_prefix_matching(
                bad, [chunk], 1, segment_controls=params, quote_resolutions=marks,
                resolutions=worker.get_missing_resolutions(marks), segment_chunk_counts=[1]))

    def test_pre_carry_resume_keeps_resolution_consistency_in_quotes_mode(self):
        filler = (
            "She walked slowly down the long stone corridor past the tall arched windows "
            "and stopped beside the heavy oak door at the far eastern end of the old gallery "
            "while the rain tapped softly against the narrow leaded glass panes outside."
        )
        dropped = filler.replace("tall arched windows", "arched windows")
        params = LLMGenParams(segmentation="quotes")
        for chunk, bad_rows in (
                (f"{SIGN} {filler}", read_rows(f"-{SIGN} {dropped}")),
                (f"{STOP} {filler}", read_rows(f"-{STOP} {dropped}")),
                (f"{STOP} {filler}", read_rows("+Stop!", f"-Bob said. {dropped}")),
        ):
            with self.subTest(chunk=chunk[:24], rows=len(bad_rows)):
                marks = worker.get_step1_quote_resolutions([chunk], params)
                self.assertEqual(["quote_forced"], list(marks))
                for resolutions in (worker.get_missing_resolutions(marks), ["clean"]):
                    self.assertFalse(pq.is_completed_prefix_matching(
                        bad_rows, [chunk], 1, segment_controls=params, quote_resolutions=marks,
                        resolutions=resolutions, segment_chunk_counts=[len(bad_rows)]))

    def test_marks_that_do_not_settle_after_a_carry_give_no_new_reading(self):
        for chunks in (['"…', 'The door shut. "Come," she said.\n\nthe "Mill"?'],
                       ["“Go home.", "“Wait.\n\n“And go.” — It was 6” long. Bye.” The sign read ‘Closed’."],
                       ["“Go home.", "The door shut. “Come,” she said. He left. “Go now"],
                       ['"Go home.', 'there"s "Go home," he said.']):
            with self.subTest(chunks=chunks):
                analysis = get_run(chunks)[1]
                for key in ("reads_post_carry", "auto_quote_spans", "auto_quote_unpaired_ranges"):
                    self.assertFalse(analysis.get(key), key)

    def test_a_title_after_a_paragraph_break_stays_a_hint_in_a_french_copy(self):
        chunk = "there,» she said.\n\nIdris hummed «The Old Mill» and sighed.\n\n‘Stop!’ Bob said."
        analysis = get_run(["«Stay out", chunk], style="«»")[1]
        self.assertIn((chunk.index("«"), chunk.rindex("»"), None), analysis["auto_quote_spans"])

    def test_a_single_speech_after_a_carry_can_go_on_in_the_next_chunk(self):
        chunks = ["“Stay out", "there.” The sign read ‘Closed’. ‘Stop!’ Bob said. ‘Then he left. —", "and away.” He left."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[1]
        self.assertTrue(analysis["auto_quote_spans"][-1][2].runs_on)
        chunks[1:] = ["there.” ‘Then he left. “Go home,” he said. The sign read ‘Closed’.", "He left."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[1]
        self.assertTrue(analysis["auto_quote_spans"])
        self.assertTrue(analysis["auto_quote_unverified"])

    def test_an_older_policy_keeps_the_reading_that_it_had(self):
        self.assertEqual(26, len(POLICIES))
        cases = (
            ([FIRST, DOOR + " " + RESTART + STOP], ["-" + DOOR, "+Come,"],
             [(["-" + MIDDLE + " " + STOP], True), (["-" + MIDDLE, "+Stop!", "-Bob said."], False)], True),
            (["“Go home", "at the gate!” Idris said. ‘Come in,’ he added."], [],
             [(["+at the gate!", "-Idris said. ‘Come in,’ he added."], True),
              (["+at the gate!", "-Idris said.", "+Come in,", "-he added."], False)], True),
            (["“Stay out", "there.” " + SONG], [],
             [(["+there.", "-" + SONG], True),
              (["+there.", "-Idris hummed", "+The Old Grey Mare", "-to the horse."], True)], False),
        )
        for policy in POLICIES:
            for chunks, prefix, checks, gate_matches in cases:
                with self.subTest(policy=policy, chunk=chunks[-1]):
                    analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy, style=""))[-1]
                    self.assertNotIn("reads_post_carry", analysis)
                    for suffix, accepted in checks:
                        rows = read_rows(*prefix, *suffix)
                        if gate_matches:
                            self.assertEqual(accepted, pq.validate_segment_for_controls(
                                chunks[-1], rows, quote_analysis=analysis, auto_quote_roles=policy)["passed"])
                        self.assertEqual(accepted, pq.is_completed_prefix_matching(
                            read_rows("+" + chunks[0][1:]) + rows, chunks, 2, auto_quote_roles=policy))

    def test_ambiguous_or_thought_single_quotes_stay_open_outside_auto(self):
        long_gap = "and then the wind blew across the wide plain until " * 10
        for chunk, right, wrong in (
                ("She thought, ‘I am doomed!’", ["-She thought,", "+I am doomed!"], ["-She thought, ‘I am doomed!’"]),
                ("She thought, 'I am doomed!'", ["-She thought,", "+I am doomed!"], ["-She thought, 'I am doomed!'"]),
                ("He heard ‘Go!’", ["-He heard", "+Go!"], ["-He heard ‘Go!’"]),
                ("He heard 'Go!'", ["-He heard", "+Go!"], ["-He heard 'Go!'"]),
                ("He read ‘Wait.’ aloud.", ["-He read", "+Wait.", "-aloud."], ["-He read ‘Wait.’ aloud."]),
                ("He wrote ‘Go!’ on the note.", ["-He wrote", "+Go!", "-on the note."], ["-He wrote ‘Go!’ on the note."]),
                ("‘Stop!’ — he waited.", ["+Stop!", "-— he waited."], ["-‘Stop!’ — he waited."]),
                ("He remembered ‘Wait for me’ and ran.",
                 ["-He remembered ‘Wait for me’ and ran."], ["-He remembered", "+Wait for me", "-and ran."]),
                (f"‘Stop!’ {long_gap}Bob said.", ["+Stop!", f"-{long_gap}Bob said."], [f"-‘Stop!’ {long_gap}Bob said."]),
                ("‘Hello,’ she said to ‘Bob’, waving.",
                 ["+Hello,", "-she said to ‘Bob’, waving."], ["-‘Hello,’ she said to ‘Bob’, waving."]),
                ("‘Stop!’ and ‘Run!’ she yelled.",
                 ["+Stop!", "-and", "+Run!", "-she yelled."], ["-‘Stop!’ and ‘Run!’ she yelled."]),
        ):
            for mode in ("llm", "lexical", "quotes"):
                with self.subTest(mode=mode, chunk=chunk):
                    params, analysis = get_run([chunk], mode)
                    self.assertTrue(worker.validate_segment_for_params(
                        chunk, read_rows(*right), params, analysis)["passed"], chunk)
                    self.assertTrue(worker.validate_segment_for_params(
                        chunk, read_rows(*wrong), params, analysis)["passed"], chunk)
        thought = "‘I am doomed!’ she thought."
        for mode in ("llm", "lexical", "quotes"):
            with self.subTest(mode=mode, chunk=thought):
                params, analysis = get_run([thought], mode)
                self.assert_roles(thought, params, analysis, read_rows("+I am doomed!", "-she thought."),
                                  read_rows("-" + thought))

    def test_narrated_single_term_matches_positionally_and_leaves_later_speech_open(self):
        for chunk, right, wrong in (
                ("The sign read ‘No Entry’. He screamed, ‘Entry!’",
                 ["-The sign read ‘No Entry’. He screamed,", "+Entry!"],
                 ["-The sign read", "+No Entry", "-. He screamed,", "+Entry!"]),
                ("The sign read 'No Entry'. He screamed, 'Entry!'",
                 ["-The sign read 'No Entry'. He screamed,", "+Entry!"],
                 ["-The sign read", "+No Entry", "-. He screamed,", "+Entry!"]),
                ("The sign read ‘No Entry’. He screamed, ‘Wait!’",
                 ["-The sign read ‘No Entry’. He screamed,", "+Wait!"],
                 ["-The sign read", "+No Entry", "-. He screamed,", "+Wait!"]),
                ("The sign read 'No Entry'. He screamed, 'Wait!'",
                 ["-The sign read 'No Entry'. He screamed,", "+Wait!"],
                 ["-The sign read", "+No Entry", "-. He screamed,", "+Wait!"]),
                ("The sign read ‘Open’. Bob said ‘Open!’",
                 ["-The sign read ‘Open’. Bob said", "+Open!"],
                 ["-The sign read", "+Open", "-. Bob said", "+Open!"]),
        ):
            for mode in ("llm", "lexical", "quotes"):
                with self.subTest(mode=mode, chunk=chunk):
                    params, analysis = get_run([chunk], mode)
                    self.assert_roles(chunk, params, analysis, read_rows(*right), read_rows(*wrong))

    def test_multi_paragraph_lead_before_restart_allows_tagged_single_speech_in_auto(self):
        chunk = "The door shut.\n\nHe sighed. “Come,” she said.\n\n‘Stop!’ Bob said."
        params, analysis = get_run([FIRST, chunk], "auto")
        right = read_rows("-The door shut.", "-He sighed.", "+Come,", "-she said.", "+Stop!", "-Bob said.")
        wrong = read_rows("-The door shut.", "-He sighed.", "+Come,", "-she said.\n\n‘Stop!’ Bob said.")
        self.assert_roles(chunk, params, analysis, right, wrong)

    def test_standalone_kept_single_marks_stay_refused_on_resume(self):
        for chunk, rows in (
                ("‘Come in,’ he added.", read_rows("+‘Come in,’", "-he added.")),
                ("'Come in,' he added.", read_rows("+'Come in,'", "-he added.")),
                ("He said, “hi.” ‘Come in,’ he added.", read_rows("-He said,", "+hi.", "+‘Come in,’", "-he added.")),
        ):
            with self.subTest(chunk=chunk):
                self.assertFalse(pq.is_completed_prefix_matching(rows, [chunk], 1, auto_quote_roles=True))

    def test_corrupted_system_row_after_carry_is_refused(self):
        chunk = "there.” " + SONG + " Skill Dash acquired."
        params, analysis = get_run([FIRST, chunk], "auto", system=True)
        self.assertTrue(analysis.get("post_carry_start"))
        right = read_rows("+there.", "-" + SONG) + [{"type": "SYSTEM", "text": "Skill Dash acquired."}]
        corrupted = read_rows("+there.", "-" + SONG) + [{"type": "SYSTEM", "text": "Dash Skill acquired."}]
        self.assertTrue(worker.validate_segment_for_params(chunk, right, params, analysis)["passed"])
        report = worker.validate_segment_for_params(chunk, corrupted, params, analysis)
        self.assertFalse(report["passed"], report)
        self.assertIn("segment_text_mismatch", {f["code"] for f in report["findings"]})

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
                # The check of an earlier version left the carried words beside a title to the model, so those saved rows go on.
                for rows, accepted in ((right, True), (wrong, "hummed" in second)):
                    counts = [2] * 15 + [1, len(rows) - 31]
                    self.assertEqual(accepted, pq.is_completed_prefix_matching(
                        rows, chunks, 17, auto_quote_roles=True, segment_chunk_counts=counts, **options))
                _, analysis = get_run(chunks, style="‘’")
                self.assertFalse(worker.validate_segment_for_params(second, wrong[31:], params, analysis)["passed"])

    def test_two_elisions_of_one_speech_are_not_a_term(self):
        reply = read_rows("+Rum fellow,", "-said Sam, as he left.", "+Think o’ his makin’ up to that ‘ere dog!", "+It bites.",
                          "+I didn’t think he’d ha’ done it, I didn’t think he’d ha’ done it!", "-Sam left.")
        chunk = ("‘Rum fellow,’ said Sam, as he left. ‘Think o’ his makin’ up to that ‘ere dog! It bites. "
                 "I didn’t think he’d ha’ done it, I didn’t think he’d ha’ done it!’ Sam left.")
        for mode in ("llm", "lexical"):
            with self.subTest(mode=mode):
                params, analysis = get_run([chunk], mode)
                self.assertTrue(worker.validate_segment_for_params(chunk, reply, params, analysis)["passed"])
                # The point after an initial does not end a sentence.
                plate = "The sign read ‘W. HARE’. ‘Come in,’ said Ann."
                params, analysis = get_run([plate], mode)
                self.assertFalse(worker.validate_segment_for_params(plate, read_rows(
                    "-The sign read", "+W. HARE", "+Come in,", "-said Ann."), params, analysis)["passed"])

    def test_a_tag_does_not_vouch_for_a_chunk_with_a_stray_closer(self):
        tail = "‘Stop!’ Bob said. ‘Come here.’ The dog ran."
        rows = ["+Stop!", "-Bob said. ‘Come here.’ The dog ran."]
        for lead, split, is_vouched in (
                ("He was tired.” ", ["-He was tired.", *rows], False),
                # These double quotes split the chunk without the tag.
                ("He was tired.” “Go,” she said. ", ["-He was tired.", "+Go,", "-she said.", *rows], True)):
            for mode in ("llm", "lexical", "quotes"):
                with self.subTest(lead=lead, mode=mode):
                    _, analysis = get_run([lead + tail], mode)
                    self.assertEqual(is_vouched, not worker.is_marks_split_unvouched(analysis))
                    with contextlib.redirect_stdout(io.StringIO()):
                        decision = worker.quote_regions_decision(mode, lead + tail, analysis)
                    label = "quote_presegmented_repaired" if is_vouched else "quote_forced"
                    self.assertEqual((None, None) if mode == "llm" or mode == "lexical" and not is_vouched
                                     else (read_rows(*split), label), decision)

    def test_the_marks_split_a_cut_speech_and_a_book_with_its_own_marks(self):
        # The carried speech has no opening mark here, so its span starts at -1, and it can stay open up to its last character.
        for style, chunks, rows in (
                (None, ['"Stay out', 'there," she said. The sign read "Closed".'],
                 ["+there,", '-she said. The sign read "Closed".']),
                (None, ["“Stay out", "she cried.“And wait.” 'Come here.'"], ["+she cried.", "+And wait.", "-'Come here.'"]),
                ("«»", ["«Stay out", "there,» she said. «Wait.\n\n«Then go,» he said."],
                 ["+there,", "-she said.", "+Wait.", "+Then go,", "-he said."]),
                ("‘’", ["‘Stay out", "there.’ ‘Yes’ was the answer. She cried ‘Go’."],
                 ["+there.", "+Yes", "-was the answer. She cried", "+Go", "-."])):
            with self.subTest(style=style, chunk=chunks[1]):
                _, analysis = get_run(chunks, style=style)
                self.assertIn("post_carry_start", analysis)
                self.assertEqual(read_rows(*rows), worker.get_settled_marks_regions(chunks[1], analysis))

    def test_the_marks_still_settle_a_carried_chunk_when_the_model_fails(self):
        carried = "“And wait.\n\n“And go there,” she said. "
        for tail, rows in (
                (SIGN.replace("‘", "“").replace("’", "”"), ["-she said. The sign read “Closed”."]),
                ("He knew the word “duty” well. “Go home,” he said.",
                 ["-she said. He knew the word “duty” well.", "+Go home,", "-he said."]),
                (STOP, ["-she said.", "+Stop!", "-Bob said."]),
                (SIGN + " He left.", ["-she said. The sign read ‘Closed’. He left."]),
                # No rule settles these, so they keep the default of their marks.
                (SONG, ["-she said. Idris hummed", "+The Old Grey Mare", "-to the horse."]),
                ("She thought, ‘I am doomed!’", ["-she said. She thought, ‘I am doomed!’"]),
                ("The sign read “Closed”. ‘Then he left. —", ["-she said. The sign read “Closed”. ‘Then he left. —"]),
                ("‘He heard “Go home,” she said.", ["-she said. ‘He heard", "+Go home,", "-she said."]),
                ("‘He said “Stop” and then kept going.", ["-she said. ‘He said", "+Stop", "-and then kept going."]),
                # An apostrophe that a word processor turned into `‘` never closes. The speeches behind it still split.
                ("‘Twas late. “Go home,” he said.", ["-she said. ‘Twas late.", "+Go home,", "-he said."]),
                ("‘Twas late. ‘Stop!’ Bob said. “Go home.” “Yes,” she said.",
                 ["-she said. ‘Twas late.", "+Stop!", "-Bob said.", "+Go home.", "+Yes,", "-she said."])):
            with self.subTest(tail=tail):
                chunks = ["“Stay out", carried + tail]
                params, analysis = get_run(chunks)
                client, labels = get_client(read_rows("-Other words.")), []
                with contextlib.redirect_stdout(io.StringIO()):
                    saved = worker.segment_chunk_adaptively(
                        client, "stub", chunks[1], params, quote_analysis=analysis, resolution_sink=labels)
                # #2772: a cleanly-paired carried chunk whose only other quote agrees
                # with the marks' split (`The sign read ‘Closed’.`) now certifies directly
                # without calling the model; every other case still falls back on model failure.
                expected_label = (
                    "quote_presegmented_continuation"
                    if tail == SIGN + " He left."
                    else "quote_continuation_fallback"
                )
                self.assertEqual([expected_label], labels)
                if expected_label == "quote_presegmented_continuation":
                    self.assertEqual(0, client.chat.completions.create.call_count)
                self.assertEqual(read_rows("+And wait.", "+And go there,", *rows), saved)
                marks = worker.get_step1_quote_resolutions(chunks, params)
                self.assertTrue(pq.is_completed_prefix_matching(
                    read_rows("+Stay out") + saved, chunks, 2, auto_quote_roles=True, segment_controls=params,
                    quote_resolutions=marks, resolutions=[worker.get_missing_resolutions(marks)[0], *labels],
                    segment_chunk_counts=[1, len(saved)]))

    def test_auto_post_carry_resume_rejects_tampered_quote_mark_resolutions(self):
        filler = (
            "She walked slowly down the long stone corridor past the tall arched windows "
            "and stopped beside the heavy oak door at the far eastern end of the old gallery "
            "while the rain tapped softly against the narrow leaded glass panes outside."
        )
        dropped = filler.replace("tall arched windows", "arched windows")
        chunks = [filler, "“Stay out", f"there.” The sign read “Closed”. {filler}"]
        params = LLMGenParams(segmentation="auto")
        marks = worker.get_step1_quote_resolutions(chunks, params)
        self.assertEqual([None, "quote_presegmented_continuation", None], list(marks))
        voiced = read_rows("-" + dropped, "+Stay out", "+there.", "-The sign read", "+Closed", f"-. {filler}")
        counts = [1, 1, 4]
        self.assertTrue(pq.is_completed_prefix_matching(
            voiced, chunks, 3, auto_quote_roles=True, segment_controls=params,
            quote_resolutions=marks, resolutions=["clean", marks[1], "clean"], segment_chunk_counts=counts))
        for fake in ("quote_forced", "quote_presegmented", "quote_presegmented_continuation", "quote_presegmented_repaired"):
            with self.subTest(fake=fake):
                self.assertFalse(pq.is_completed_prefix_matching(
                    voiced, chunks, 3, auto_quote_roles=True, segment_controls=params,
                    quote_resolutions=marks, resolutions=["clean", marks[1], fake], segment_chunk_counts=counts))

    def test_corrupted_system_row_after_zero_offset_post_carry_restart_is_refused(self):
        chunks = ["»Geh nach Hause.", "Die Tür fiel zu. «Komm,» sagte sie. Skill Dash acquired. ‘Stop!’ Bob said."]
        params, analysis = get_run(chunks, "auto", system=True)
        self.assertEqual(0, analysis.get("post_carry_start"))
        right = (read_rows("-Die Tür fiel zu.", "+Komm,", "-sagte sie.")
                 + [{"type": "SYSTEM", "text": "Skill Dash acquired."}]
                 + read_rows("+Stop!", "-Bob said."))
        self.assertTrue(worker.validate_segment_for_params(chunks[1], right, params, analysis)["passed"])
        for bad_text in ("Dash Skill acquired.", "skill dash acquired."):
            corrupted = (read_rows("-Die Tür fiel zu.", "+Komm,", "-sagte sie.")
                         + [{"type": "SYSTEM", "text": bad_text}]
                         + read_rows("+Stop!", "-Bob said."))
            report = worker.validate_segment_for_params(chunks[1], corrupted, params, analysis)
            self.assertFalse(report["passed"], report)
            self.assertIn("segment_text_mismatch", {f["code"] for f in report["findings"]})

    def test_plain_carried_speech_without_post_carry_spans_keeps_base_reading(self):
        # An unmarked carried start stays unverified and keeps the base reading.
        _, analysis = get_run(["“Stay out", "there.” “Go home,” he said."])
        self.assertNotIn("reads_post_carry", analysis)
        self.assertNotIn("post_carry_start", analysis)
        # #2772: a reopened carried speech whose other quotes pair cleanly now
        # certifies without post_carry_start and records reads_post_carry for resume parity.
        _, certified = get_run(["“Stay out", "“Wait.\n\n“And go.” “Go home,” he said."])
        self.assertTrue(certified.get("reads_post_carry"))
        self.assertFalse(certified.get("auto_quote_unverified"))
        self.assertNotIn("post_carry_start", certified)
