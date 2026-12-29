"""Lexical reads a single-quoted turn with its own dash tag as speech (#4466)."""
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import compact_pass1 as cp1
import generate_script as gs
import three_pass_generate as tp
from routers import script
from tests import hypothesis_profile  # noqa: F401
from tests.test_issue_3938_monotonic_role_match import _stub_client
from tests.test_issue_4311_plain_dash_beside_quotation import _get_decision, _get_params, _passes_gate, _resumes
from tests.test_nested_dash_dialogue import _rows


DOUBLE = "—They ran. “Stop!”—cried Ann."
CURLY = "—He left. ‘Go!’—said Paul."
STRAIGHT = "—He left. 'Go!'—said Paul."
LABEL = "quote_presegmented"


class LexicalDashSinglesTests(unittest.TestCase):
    def test_unlabelled_checkpoint_requires_the_whole_prior_split_or_a_valid_reply(self):
        lead = "—I stay.\n" + STRAIGHT
        nested = "—He left. 'She yelled \"Go!\"'—said Paul.\n‘Hello!’ Bob said.\nIt was named “Go!”"
        records = [{"text": lead}, {"text": nested}]
        params = _get_params("lexical")
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        old = _rows(("S", "I stay."), ("S", "He left. 'Go!'"), ("N", "said Paul."))
        current = _rows(("S", "I stay."), ("N", "—He left."), ("S", "Go!"), ("N", "—said Paul."))
        tail = _rows(("S", "He left. 'She yelled \"Go!\"'"), ("N", "said Paul."), ("S", "Hello!"),
                     ("N", "Bob said.\nIt was named"), ("S", "Go!"))
        for counted in (True, False):
            for first in (old, current):
                checkpoint = dict(stage="segment", chunks_done=2, segmented=first + tail)
                if counted:
                    checkpoint["segment_chunk_counts"] = [len(first), len(tail)]
                script._get_verified_checkpoint_cut(checkpoint, records, spec)
                for index in (1 if first is old else 2, -1):
                    rows = list(checkpoint["segmented"])
                    rows[index] = dict(rows[index], type="NARRATOR")
                    with self.assertRaises(HTTPException) as error:
                        script._get_verified_checkpoint_cut(dict(checkpoint, segmented=rows), records, spec)
                    self.assertEqual(409, error.exception.status_code)

    def test_step_one_separates_the_quote_and_keeps_the_old_checkpoint(self):
        for source, expected, saved in (
                (CURLY + "\n" + DOUBLE,
                 _rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul.\n—They ran."),
                       ("S", "Stop!"), ("N", "—cried Ann.")),
                 _rows(("N", CURLY + "\n—They ran."), ("S", "Stop!"), ("N", "—cried Ann."))),
                (STRAIGHT, _rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul.")),
                 _rows(("S", "He left. 'Go!'"), ("N", "said Paul.")))):
            with self.subTest(source=source):
                labels = []
                rows = tp.segment_chunk_adaptively(
                    _stub_client([]), "stub", source, _get_params("lexical"), resolution_sink=labels)
                self.assertEqual((expected, [LABEL]), (rows, labels))
                self.assertTrue(_passes_gate(source, rows, "lexical"))
                self.assertFalse(_passes_gate(source, saved, "lexical"))
                self.assertTrue(_resumes(source, rows, "lexical", LABEL))
                self.assertTrue(_resumes(source, saved, "lexical", LABEL))
                for reading in (rows, saved):
                    wrong = [*reading[:-1], dict(reading[-1], type="SPOKEN")]
                    self.assertFalse(_resumes(source, wrong, "lexical", LABEL))

    @given(st.sampled_from(("‘’", "''")), st.sampled_from(("He left.", "They turned!", "No.")),
           st.sampled_from(("Go!", "Don't move!", "Is it over?", "Wait,", "I won’t.")),
           st.sampled_from(("—said Paul.", " — she said.", "—asked Tom.")),
           st.sampled_from(("", "before", "after")), st.sampled_from(("\n", "\n\n", "\r\n")))
    @example("''", "No.", "Go!", " — she said.", "before", "\r\n")
    @example("‘’", "He left.", "Go!", "—said Paul.", "after", "\n")
    @example("''", "He left.", "Go!", "—said Paul.", "", "\n")
    def test_only_the_words_between_the_marks_are_spoken(self, pair, lead, speech, tag, neighbor, gap):
        source = f"—{lead} {pair[0]}{speech}{pair[1]}{tag}"
        before, after = "—" + lead, tag.strip()
        if neighbor == "before":
            source = DOUBLE + gap + source
            before = "—cried Ann." + gap + before
        if neighbor == "after":
            source += gap + DOUBLE
            after += gap + "—They ran."
        rows = _rows(("N", before), ("S", speech), ("N", after))
        if neighbor == "before":
            rows = _rows(("N", "—They ran."), ("S", "Stop!")) + rows
        if neighbor == "after":
            rows += _rows(("S", "Stop!"), ("N", "—cried Ann."))
        self.assertEqual((rows, LABEL), _get_decision(source, "lexical"))
        self.assertTrue(_resumes(source, rows, "lexical", LABEL))

    def test_a_plain_turn_or_credit_beside_single_marks_still_needs_the_reply(self):
        for source in (CURLY, STRAIGHT):
            for line in ("—I stay.", "—Alexander Pope"):
                text = line + "\n" + source
                self.assertEqual((None, None), _get_decision(text, "lexical"))
                for role, body in (("S", line[1:]), ("N", line)):
                    rows = _rows((role, body), ("N", "—He left."), ("S", "Go!"), ("N", "—said Paul."))
                    self.assertTrue(_passes_gate(text, rows, "lexical"))
                    self.assertTrue(_resumes(text, rows, "lexical", "clean"))

    def test_a_second_tagged_single_keeps_its_own_role_in_older_saves(self):
        source = CURLY + "\n‘Hello!’ Bob said.\n" + DOUBLE
        rest = (("S", "Hello!"), ("N", "Bob said.\n—They ran."), ("S", "Stop!"), ("N", "—cried Ann."))
        older = _rows(("N", CURLY), *rest)
        current = _rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul."), *rest)
        self.assertEqual((current, LABEL), _get_decision(source, "lexical"))
        self.assertTrue(_resumes(source, older, "lexical", LABEL))
        self.assertFalse(_resumes(source, [*older[:-1], dict(older[-1], type="SPOKEN")], "lexical", LABEL))

        title = CURLY + "\n‘Hello!’ Bob said.\nIt was named “Go!”"
        saved = _rows(("N", CURLY), ("S", "Hello!"), ("N", "Bob said.\nIt was named"), ("N", "Go!"))
        self.assertTrue(_resumes(title, saved, "lexical", LABEL))
        self.assertFalse(_resumes(title, [*saved[:-1], dict(saved[-1], type="SPOKEN")], "lexical", LABEL))

    @given(st.sampled_from((STRAIGHT, CURLY)), st.booleans(), st.booleans())
    @example(STRAIGHT, True, True)
    @example(CURLY, False, False)
    def test_tagged_singles_resume_with_either_reading_of_asked_her(self, turn, labelled, counted):
        source = turn + "\n‘Hello!’ Bob said.\nHe asked her “Where are you going?”"
        records = [{"text": source}]
        params = _get_params("lexical")
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        # Before #4466 the first line stayed together. Before #4305 the narrator read the question.
        older = _rows(("N", turn))
        current = _rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul."))
        middle = _rows(("S", "Hello!"), ("N", "Bob said.\nHe asked her"))
        question = _rows(("S", "Where are you going?"))
        narrated = [dict(question[0], type="NARRATOR", quote_role="LEXICAL_QUOTE")]
        self.assertEqual((current + middle + question, LABEL), _get_decision(source, "lexical"))
        for first in (older, current):
            for last in (narrated, question):
                rows = first + middle + last
                save = dict(stage="segment", chunks_done=1, segmented=rows)
                if labelled:
                    save["resolutions"] = [LABEL]
                if counted:
                    save["segment_chunk_counts"] = [len(rows)]
                self.assertIsNone(script._get_verified_checkpoint_cut(save, records, spec))
                for index, change in ((-3, dict(type="NARRATOR")), (-2, dict(type="SPOKEN")),
                                      (-1, dict(text="Where are you?"))):
                    edited = list(rows)
                    edited[index] = dict(rows[index], **change)
                    with self.assertRaises(HTTPException) as error:
                        script._get_verified_checkpoint_cut(dict(save, segmented=edited), records, spec)
                    self.assertEqual(409, error.exception.status_code)

    def test_cached_dash_singles_follow_the_requested_reading_of_asked_her(self):
        source = STRAIGHT + "\n‘Hello!’ Bob said.\nHe asked her “Where are you going?”"
        raw = tp.get_segment_analysis(source, _get_params("lexical"))
        current = tp.classify_lexical_quote_regions(source, raw)
        earlier = tp.classify_lexical_quote_regions(source, raw, earlier_reading=True)
        self.assertEqual("SPOKEN", current["regions"][-1]["type"])
        self.assertEqual("NARRATOR", earlier["regions"][-1]["type"])
        for cached, requested, expected in ((current, True, earlier), (earlier, False, current)):
            switched = tp.classify_lexical_quote_regions(source, cached, earlier_reading=requested)
            self.assertEqual(expected["regions"], switched["regions"])

    def test_two_single_quoted_turns_use_their_own_offsets(self):
        source = STRAIGHT + "\n—She stood. ‘Go!’—cried Mrs. Brown."
        rows = _rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul.\n—She stood."),
                     ("S", "Go!"), ("N", "—cried Mrs. Brown."))
        self.assertEqual((rows, LABEL), _get_decision(source, "lexical"))
        self.assertTrue(_resumes(source, rows, "lexical", LABEL))

    def test_repeated_words_keep_the_role_at_each_occurrence(self):
        source = STRAIGHT + "\nIt was named “Go!”"
        rows, label = _get_decision(source, "lexical")
        self.assertEqual(LABEL, label)
        self.assertEqual(_rows(("N", "—He left."), ("S", "Go!"), ("N", "—said Paul.\nIt was named")),
                         rows[:-1])
        self.assertEqual({"type": "NARRATOR", "text": "Go!", "quote_role": "LEXICAL_QUOTE"}, rows[-1])
        self.assertTrue(_resumes(source, rows, "lexical", label))

    def test_a_tag_does_not_settle_another_quotation_or_an_earlier_dash_clause(self):
        for source in (CURLY + "\n‘Is that all?’", "—I will wait—she said. 'Stay!'—said Paul.",
                       "—He left. ‘Go!’—said the sign.", "—He left. ‘Go!’—said Paul. Then he waved.",
                       "—He left. ‘Go!’—said Paul.\n—We stay—said Ann.", "—He paused. ‘Go!’ said Paul.",
                       "—Mr. ‘Go!’—said Paul.", "—He studied “The Gate” there. ‘Go!’—said Paul.",
                       "He left\n—her dog ran. ‘Go!’—said Paul."):
            with self.subTest(source=source):
                self.assertEqual((None, None), _get_decision(source, "lexical"))

        # A second dash with its own tag leaves the first line to the reply.
        # The lexical reading must not split the first quote out of that line.
        source = CURLY + "\n—We stay—said Ann."
        analysis = tp.get_segment_analysis(source, _get_params("lexical"))
        self.assertEqual(_rows(("N", CURLY), ("S", "We stay"), ("N", "said Ann.")),
                         tp.classify_lexical_quote_regions(source, analysis)["regions"])
        self.assertTrue(_passes_gate(
            source, _rows(("S", "He left. ‘Go!’"), ("N", "said Paul."), ("S", "We stay"), ("N", "said Ann.")),
            "lexical"))

    def test_a_quoted_word_in_a_dash_speech_stays_in_that_speech(self):
        for speech in ("I said 'Go!'", "I said, ‘Go!’", "Tell 'em to go!", "It's the boys' turn.", "I mentioned 'Emma'"):
            source = f"—{speech}—said Paul."
            self.assertEqual((_rows(("S", speech), ("N", "said Paul.")), LABEL), _get_decision(source, "lexical"))

    def test_auto_still_asks_and_resumes_its_saved_reply(self):
        for source, saved in (
                (CURLY + "\n" + DOUBLE,
                 _rows(("N", CURLY + "\n—They ran."), ("S", "Stop!"), ("N", "—cried Ann."))),
                (STRAIGHT, _rows(("S", "He left. 'Go!"), ("N", "said Paul.")))):
            self.assertEqual((None, None), _get_decision(source, "auto"))
            self.assertTrue(_resumes(source, saved, "auto", "clean"))

    def test_nested_double_quotes_in_dash_single_keep_adopted_spans(self):
        for source, reply_with_inner, reply_plain in (
                ("—He left. ‘She yelled “Go!”’—said Paul.",
                 _rows(("N", "—He left."), ("S", "She yelled “Go!”"), ("N", "—said Paul.")),
                 _rows(("N", "—He left."), ("S", "She yelled Go!"), ("N", "—said Paul."))),
                ("—He left. 'She yelled \"Go!\"'—said Paul.",
                 _rows(("N", "—He left."), ("S", 'She yelled "Go!"'), ("N", "—said Paul.")),
                 _rows(("N", "—He left."), ("S", "She yelled Go!"), ("N", "—said Paul."))),
                ("—He left. ‘She yelled “Go!”’—said Paul.\n" + DOUBLE,
                 _rows(("N", "—He left."), ("S", "She yelled “Go!”"), ("N", "—said Paul.\n—They ran."),
                       ("S", "Stop!"), ("N", "—cried Ann.")),
                 _rows(("N", "—He left."), ("S", "She yelled Go!"), ("N", "—said Paul.\n—They ran."),
                       ("S", "Stop!"), ("N", "—cried Ann.")))):
            with self.subTest(source=source):
                self.assertEqual((None, None), _get_decision(source, "lexical"))
                raw = tp.get_segment_analysis(source, _get_params("lexical"))
                classified = tp.classify_lexical_quote_regions(source, raw)
                self.assertTrue(classified["nested_single_quoted_speech"])
                self.assertEqual([(10, 11, 27, 27)], classified["adopted_single_quote_spans"])
                for reply in (reply_with_inner, reply_plain):
                    self.assertTrue(_passes_gate(source, reply, "lexical"))
                    labels = []
                    out = tp.segment_chunk_adaptively(
                        _stub_client([reply]), "stub", source, _get_params("lexical"), resolution_sink=labels)
                    self.assertEqual((reply, ["clean"]), (out, labels))
                    self.assertTrue(_resumes(source, reply, "lexical", "clean"))

        source = "—He left. ‘She yelled “Go!”’—said Paul.\nIt was named “She yelled Go!”"
        raw = tp.get_segment_analysis(source, _get_params("lexical"))
        rows = tp.classify_lexical_quote_regions(source, raw)["regions"]
        self.assertEqual({"type": "SPOKEN", "text": "She yelled Go!"}, rows[1])
        self.assertEqual("LEXICAL_QUOTE", rows[-1].get("quote_role"))

    def test_quotes_mode_resume_rejects_lexical_title_demotion(self):
        source = CURLY + "\n‘Hello!’ Bob said.\nIt was named “Stop!”"
        demoted = _rows(("N", CURLY), ("S", "Hello!"), ("N", "Bob said.\nIt was named"), ("N", "Stop!"))
        spoken = _rows(("N", CURLY), ("S", "Hello!"), ("N", "Bob said.\nIt was named"), ("S", "Stop!"))
        self.assertTrue(_resumes(source, spoken, "quotes", "quote_presegmented"))
        self.assertFalse(_resumes(source, demoted, "quotes", "quote_presegmented"))
        params = _get_params("quotes")
        records = [{"text": source}]
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        ckpt = dict(stage="segment", chunks_done=1, segmented=demoted, resolutions=["quote_presegmented"])
        with self.assertRaises(HTTPException) as ctx:
            script._get_verified_checkpoint_cut(ckpt, records, spec)
        self.assertEqual(409, ctx.exception.status_code)
        self.assertTrue(_resumes(source, demoted, "lexical", "quote_presegmented"))
        self.assertFalse(_resumes(source, spoken, "lexical", LABEL))

    def test_older_single_and_title_beside_a_turn_now_left_to_the_model(self):
        line = "—He left. ‘Go!’—said Paul, smiling."
        source = line + "\n‘Hello!’ Bob said.\nIt was named “Go!”"
        saved = _rows(("N", line), ("S", "Hello!"), ("N", "Bob said.\nIt was named"), ("N", "Go!"))
        changed = [*saved[:-1], dict(saved[-1], type="SPOKEN")]
        self.assertTrue(_resumes(source, saved, "lexical", LABEL))
        self.assertFalse(_resumes(source, changed, "lexical", LABEL))
        self.assertFalse(_resumes(source, saved, "quotes", LABEL))
        self.assertTrue(_resumes(source, changed, "quotes", LABEL))

        source = "—He left. 'She yelled \"Go!\"'—said Paul.\n‘Hello!’ Bob said.\nIt was named “Go!”"
        old = _rows(("S", "He left. 'She yelled \"Go!\"'"), ("N", "said Paul."), ("S", "Hello!"),
                    ("N", "Bob said.\nIt was named"), ("S", "Go!"))
        self.assertTrue(_resumes(source, old, "lexical", LABEL))
        self.assertFalse(_resumes(source, [*old[:-1], dict(old[-1], type="NARRATOR")], "lexical", LABEL))

    def test_plain_turn_beside_dash_single_rejects_tampered_resume_and_compact_narration(self):
        for source in ("—I stay.\n" + STRAIGHT, "—I stay.\n" + CURLY):
            with self.subTest(source=source):
                all_n = [{"type": "NARRATOR", "text": line} for line in source.splitlines()]
                if source.endswith(STRAIGHT):
                    self.assertFalse(_resumes(source, all_n, "lexical", "clean"))
                    rows = _rows(("N", "—I stay."), ("N", "—He left."), ("N", "'Go!'—said Paul."))
                    self.assertFalse(_passes_gate(source, rows, "lexical"))
                    self.assertFalse(_resumes(source, rows, "lexical", "clean"))
                    params = _get_params("lexical")
                    spec = dict(chunk_digests=tp.get_segment_chunk_digests([{"text": source}]), params=vars(params),
                                **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
                    checkpoint = dict(stage="segment", chunks_done=1, segmented=rows, resolutions=["clean"])
                    with self.assertRaises(HTTPException) as error:
                        script._get_verified_checkpoint_cut(checkpoint, [{"text": source}], spec)
                    self.assertEqual(409, error.exception.status_code)
                    old_base = _rows(("S", "I stay."), ("S", "He left. 'Go!'"), ("N", "said Paul."))
                    self.assertTrue(_resumes(source, old_base, "lexical", "quote_presegmented"))
                for model_system in (False, True):
                    params = gs.LLMGenParams(
                        segmentation="lexical", pass1_format="compact", model_system=model_system,
                        quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
                    analysis = tp.get_segment_analysis(source, params)
                    units, _ = cp1.get_compact_units(source, analysis)
                    for labels in (["NARRATOR"] * len(units), ["SPOKEN", "NARRATOR", "NARRATOR"]):
                        payload = [{"n": i, "type": role} for i, role in enumerate(labels, 1)]
                        attempts = []
                        self.assertEqual([], cp1.segment_chunk_compact(
                            _stub_client([payload]), "stub", source, params,
                            attempt_sink=attempts, quote_analysis=analysis))
                        self.assertTrue({"crosses_quote_boundary", "quote_region_misclassified"}.intersection(
                            attempts[0]["failure_codes"]))
                    correct = _rows(("S", "I stay."), ("N", "—He left."), ("S", "Go!"), ("N", "—said Paul."))
                    bad = [dict(n=i, type="NARRATOR") for i in range(1, len(units) + 1)]
                    labels = []
                    result = tp.segment_chunk_adaptively(
                        _stub_client([bad, correct]), "stub", source, params, resolution_sink=labels)
                    self.assertEqual((correct, ["clean"]), (result, labels))

    def test_inch_mark_does_not_certify_untagged_single_speech_as_narration(self):
        for source in (STRAIGHT + '\n‘Is that all?’\nHe stood 6" tall.',
                       CURLY + '\n‘Is that all?’\nHe stood 6" tall.'):
            with self.subTest(source=source):
                self.assertEqual((None, None), _get_decision(source, "lexical"))

    def test_unclaimed_tagged_curly_dash_defers_and_double_dash_splits(self):
        for line in ("—He left. ‘Go!’—said Paul. Then he waved.",
                     "—He left. ‘Go!’—said Paul, smiling.",
                     "—He left. ‘Go,’ Paul.",
                     "—He left. ‘Go!’—dijo Pablo."):
            source = line + "\n" + DOUBLE
            with self.subTest(source=source):
                self.assertEqual((None, None), _get_decision(source, "lexical"))
                before, speech = line.split("‘")
                speech, tag = speech.split("’")
                faithful = _rows(("N", before.strip()), ("S", speech), ("N", tag.strip() + "\n—They ran."),
                                 ("S", "Stop!"), ("N", "—cried Ann."))
                self.assertTrue(_passes_gate(source, faithful, "lexical"))
                self.assertTrue(_resumes(source, faithful, "lexical", "clean"))
                saved = _rows(("N", line + "\n—They ran."), ("S", "Stop!"), ("N", "—cried Ann."))
                self.assertTrue(_resumes(source, saved, "lexical", LABEL))
                self.assertEqual((saved, LABEL), _get_decision(source, "quotes"))
        for source, expected in (
                ("——He left. 'Go!'—said Paul.",
                 _rows(("N", "——He left."), ("S", "Go!"), ("N", "—said Paul."))),
                ("——He left. ‘Go!’—said Paul.\n" + DOUBLE,
                 _rows(("N", "——He left."), ("S", "Go!"), ("N", "—said Paul.\n—They ran."),
                       ("S", "Stop!"), ("N", "—cried Ann.")))):
            with self.subTest(source=source):
                self.assertEqual((expected, LABEL), _get_decision(source, "lexical"))

    def test_classify_lexical_quote_regions_is_idempotent(self):
        source = STRAIGHT + "\nIt was named “Go!”"
        analysis = tp.get_segment_analysis(source, _get_params("lexical"))
        first = tp.classify_lexical_quote_regions(source, analysis)
        second = tp.classify_lexical_quote_regions(source, first)
        self.assertEqual(first["regions"], second["regions"])
        self.assertEqual("SPOKEN", second["regions"][1]["type"])
        self.assertEqual("LEXICAL_QUOTE", second["regions"][-1].get("quote_role"))

        source = STRAIGHT + "\nIt was titled “Go!”"
        raw = tp.get_segment_analysis(source, _get_params("lexical"))
        first = tp.classify_lexical_quote_regions(source, raw)
        self.assertEqual("LEXICAL_QUOTE", first["regions"][-1].get("quote_role"))
        again = tp.classify_lexical_quote_regions(source, first, title_context=False)
        self.assertEqual("SPOKEN", again["regions"][-1]["type"])

    def test_en_dash_live_voice_carried_depth_and_metadata_invariants(self):
        # En-dash tag and live-voice subject (`attached=True`).
        en_source = "–He left. 'Go!'–said Paul."
        self.assertEqual((_rows(("N", "–He left."), ("S", "Go!"), ("N", "–said Paul.")), LABEL),
                         _get_decision(en_source, "lexical"))
        voice_source = "—He left. 'Go!'—said a voice."
        self.assertEqual((_rows(("N", "—He left."), ("S", "Go!"), ("N", "—said a voice.")), LABEL),
                         _get_decision(voice_source, "lexical"))
        # Non-dash comma before tag is not a dash-tagged single.
        self.assertEqual((None, None), _get_decision("—He left. ‘Go!’, said Paul.", "lexical"))
        # Auto mode never attaches lexical_dash_singles; Lexical records outer_quote_pairs/closers.
        self.assertNotIn("lexical_dash_singles", tp.get_segment_analysis(STRAIGHT, _get_params("auto")))
        lex_ana = tp.classify_lexical_quote_regions(STRAIGHT, tp.get_segment_analysis(STRAIGHT, _get_params("lexical")))
        self.assertEqual([(10, 14, ())], lex_ana["outer_quote_pairs"])
        self.assertEqual([14], lex_ana.get("outer_quote_closers"))
        # Carried open speech (`initial_depth=1`) does not split an inner dash single.
        carried = tp.analyze_outer_quote_regions(
            STRAIGHT + "”", initial_depth=1, initial_outer_opener="“",
            auto_quote_roles=False, earlier_reading=False)
        lex_carried = tp.classify_lexical_quote_regions(STRAIGHT + "”", carried)
        self.assertEqual([{"type": "SPOKEN", "text": STRAIGHT}], lex_carried["regions"])
        # The quote can still be open at the end of the chunk.
        carried = tp.analyze_outer_quote_regions(
            STRAIGHT, initial_depth=1, initial_outer_opener="“", allow_open_end=True,
            auto_quote_roles=False, earlier_reading=False)
        lex_carried = tp.classify_lexical_quote_regions(STRAIGHT, carried)
        self.assertEqual([{"type": "SPOKEN", "text": STRAIGHT}], lex_carried["regions"])
        self.assertEqual([], lex_carried["outer_quote_pairs"])
        # A quote carried into the chunk still establishes double marks beside an untagged single.
        chunks = ["“Hello there,", "friend.”\n" + CURLY + "\n‘Is that all?’"]
        analysis = list(tp.iter_chunk_quote_analyses(chunks, auto_quote_roles=False, style=""))[1]
        self.assertTrue(analysis.get("lexical_dash_singles"))
        self.assertEqual(_rows(("S", "friend."), ("N", "—He left."), ("S", "Go!"),
                               ("N", "—said Paul.\n‘Is that all?’")),
                         tp.classify_lexical_quote_regions(chunks[1], analysis)["regions"])

    @given(st.booleans(), st.booleans(), st.sampled_from(("Go!", "Stay here.", "Ready?", "Don't move!")))
    @example(True, False, "Go!")
    @example(False, False, "Go!")
    def test_compact_pass1_classifies_lexical_dash_singles_with_carried_depth_and_html_lines(
            self, carried, model_system, speech):
        source = "—I stay.\n" + CURLY.replace("Go!", speech)
        params = gs.LLMGenParams(
            segmentation="lexical", pass1_format="compact", model_system=model_system,
            quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        if carried:
            chunks = ["“Hello there,", "friend.”\n" + source]
            chunk = chunks[1]
            analysis = list(tp.iter_chunk_quote_analyses(chunks, auto_quote_roles=False, style=""))[1]
            self.assertEqual(1, analysis["initial_depth"])
            prefix = _rows(("S", "friend."))
        else:
            html = '<div class="box">\n<p>Note</p>\n</div>'
            chunk = html + "\n" + source
            params.bracket_roles = {"angle": "skip"}
            analysis = tp.get_segment_analysis(chunk, params)
            self.assertTrue(analysis["html_lines"])
            prefix = _rows(*[("N", line) for line in html.splitlines()])

        units, _ = cp1.get_compact_units(chunk, analysis)
        payload = [dict(n=i, type="SPOKEN" if carried and i == 1 else "NARRATOR")
                   for i in range(1, len(units) + 1)]
        attempts = []
        self.assertEqual([], cp1.segment_chunk_compact(
            _stub_client([payload]), "stub", chunk, params, attempt_sink=attempts, quote_analysis=analysis))
        self.assertIn("crosses_quote_boundary", attempts[0]["failure_codes"])
        faithful = prefix + _rows(("S", "I stay."), ("N", "—He left."), ("S", speech), ("N", "—said Paul."))
        self.assertEqual(faithful, tp.segment_chunk(
            _stub_client([faithful]), "stub", chunk, params, max_retries=0, quote_analysis=analysis))

    def test_unlabelled_checkpoint_resumes_repaired_continuation_and_pre3215_splits(self):
        params = _get_params("lexical")
        turn = "—He left. 'She yelled \"Go!\"'—said Paul.\n"
        prior = _rows(("S", "He left. 'She yelled \"Go!\"'"), ("N", "said Paul."))
        cases = [
            ([turn + "“Wait for me."], prior + _rows(("S", "Wait for me."))),
            ([turn + "“Wait for", "me now.”"], prior + _rows(("S", "Wait for"))),
            ([turn + "‘Hello!’ Bob said.\nIt was named “Stop!”"],
             prior + _rows(("N", "‘Hello!’ Bob said.\nIt was named"), ("N", "Stop!"))),
        ]
        for chunks, saved in cases:
            records = [{"text": chunk} for chunk in chunks]
            spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                        **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
            for counted in (True, False):
                with self.subTest(chunks=chunks, counted=counted):
                    ckpt = dict(stage="segment", chunks_done=1, segmented=saved)
                    if counted:
                        ckpt["segment_chunk_counts"] = [len(saved)]
                    self.assertIsNone(script._get_verified_checkpoint_cut(ckpt, records, spec))
                    for i, row in enumerate(saved):
                        changed = list(saved)
                        changed[i] = dict(row, type="NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN")
                        with self.assertRaises(HTTPException) as err:
                            script._get_verified_checkpoint_cut(dict(ckpt, segmented=changed), records, spec)
                        self.assertEqual(409, err.exception.status_code)

    def test_compact_llm_keeps_its_own_reading_after_a_carried_quote(self):
        chunks = ["“Hello,", "friend.”\n—I stay.\n" + CURLY]
        analysis = list(tp.iter_chunk_quote_analyses(chunks, auto_quote_roles=False, style=""))[1]
        params = _get_params("llm")
        params.pass1_format = "compact"
        units, _ = cp1.get_compact_units(chunks[1], analysis)
        payload = [dict(n=i, type="SPOKEN" if i == 1 else "NARRATOR") for i in range(1, len(units) + 1)]
        self.assertEqual(_rows(("S", "friend."), ("N", "I stay. He left. ‘Go!’—said Paul.")),
                         cp1.segment_chunk_compact(_stub_client([payload]), "stub", chunks[1], params,
                                                   quote_analysis=analysis))

    def test_a_missing_or_unsettled_prior_reading_cannot_supply_a_split(self):
        nested = """—He left. 'She yelled "Go!"'—said Paul."""
        saved = _rows(("S", """He left. 'She yelled "Go!"'"""), ("N", "said Paul."))
        with patch("roxy_checkpoint_prefix._get_pre_carry_analysis", return_value=None):
            self.assertTrue(_resumes(nested, saved, "lexical", "resumed"))
        current = _rows(("N", "—He left."), ("S", 'She yelled "Go!"'), ("N", "—said Paul."))
        self.assertTrue(_resumes(nested, current, "lexical", "resumed"))
        self.assertFalse(_resumes(nested, current, "lexical", "quote_presegmented_repaired"))
        # Neither earlier reading settled this chunk. It still needs a valid reply.
        reply = _rows(("S", "I stay."), ("N", "—He left."), ("S", "Go!"), ("N", "—said Paul."))
        self.assertTrue(_resumes("—I stay.\n" + CURLY, reply, "lexical", "resumed"))
        source = CURLY + "\n‘Hello!’ Bob said.\nIt was named “Stop!”"
        prior = _rows(("N", CURLY), ("S", "Hello!"), ("N", "Bob said.\nIt was named"), ("N", "Stop!"))
        self.assertTrue(_resumes(source, prior, "lexical", "resumed"))
        for label in ("clean", "compact", "llm"):
            self.assertFalse(_resumes(source, prior, "lexical", label))

    def test_quote_mark_saves_keep_tagged_speech_even_after_a_carried_quote(self):
        params = _get_params("lexical")
        turn = """—He left. 'She yelled "Go!"'—said Paul.\n‘Hello!’ Bob said."""
        prior = _rows(("S", """He left. 'She yelled "Go!"'"""), ("N", "said Paul."), ("S", "Hello!"))
        continuation = "quote_presegmented_continuation"
        for chunks, rows, labels, counts in (
                ([turn + "\nIt was named “Stop!”"], prior + _rows(("N", "Bob said.\nIt was named"), ("N", "Stop!")),
                 [LABEL], [5]),
                (["“Hello there,", "“The day is gone.”\n" + turn],
                 _rows(("S", "Hello there,"), ("S", "The day is gone.")) + prior + _rows(("N", "Bob said.")),
                 [continuation, continuation], [1, 5])):
            records = [{"text": chunk} for chunk in chunks]
            spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                        **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
            demoted = [dict(row, type="NARRATOR") if row["text"] == "Hello!" else row for row in rows]
            for counted in (True, False):
                save = dict(stage="segment", chunks_done=len(chunks), segmented=rows, resolutions=labels)
                if counted:
                    save["segment_chunk_counts"] = counts
                self.assertIsNone(script._get_verified_checkpoint_cut(save, records, spec))
                wrong_labels = ("quote_presegmented_repaired", "clean", "compact", "llm")
                spoofed = [dict(save, resolutions=labels[:-1] + [label]) for label in wrong_labels]
                for changed in [dict(save, segmented=demoted), *spoofed]:
                    with self.assertRaises(HTTPException) as error:
                        script._get_verified_checkpoint_cut(changed, records, spec)
                    self.assertEqual(409, error.exception.status_code)

    @given(st.booleans(), st.booleans(), st.booleans(), st.sampled_from((",", ".", "")))
    @example(True, True, True, ",")
    @example(False, False, False, ".")
    def test_resuming_a_prior_split_requires_every_spoken_word(self, nested, counted, labelled, ending):
        params = _get_params("lexical")
        narration = ("Today is a bright clear morning across the quiet northern valley where the old wooden "
                     "bridge crosses the narrow stone river beside the harbor wall.")
        if nested:
            turn = """—He left. 'She yelled "Go!"'—said Paul."""
            prior = _rows(("S", """He left. 'She yelled "Go!"'"""), ("N", "said Paul."))
        else:
            turn = "—He left. ‘Go!’—said Paul, smiling."
            prior = _rows(("N", turn))
        spoken = "Wait for me" + ending
        if ending == ",":
            chunks = [turn + "\n“Wait for me,” she said.\n" + narration]
            saved = prior + _rows(("S", spoken), ("N", "she said.\n" + narration))
            label = LABEL
        else:
            chunks = [turn + "\n" + narration + "\n“" + spoken]
            if not ending:
                chunks.append("right now.”")
            prefix = prior + _rows(("N", narration)) if nested else _rows(("N", turn + "\n" + narration))
            saved = prefix + _rows(("S", spoken))
            label = "quote_presegmented_repaired" if ending else "quote_presegmented_continuation"
        records = [{"text": chunk} for chunk in chunks]
        spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                    **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        save = dict(stage="segment", chunks_done=1, segmented=saved)
        if labelled:
            save["resolutions"] = [label]
        if counted:
            save["segment_chunk_counts"] = [len(saved)]
        self.assertIsNone(script._get_verified_checkpoint_cut(save, records, spec))
        edited = [dict(row, text="Wait for") if row["text"] == spoken else row for row in saved]
        with self.assertRaises(HTTPException) as error:
            script._get_verified_checkpoint_cut(dict(save, segmented=edited), records, spec)
        self.assertEqual(409, error.exception.status_code)

    def test_open_and_repaired_double_quotes_preserve_lexical_dash_singles_beside_other_singles(self):
        params = _get_params("lexical")
        for chunks, expected_label in (
            ([CURLY + "\n‘Is that all?’\nShe murmured Of course…”, folding the map again."],
             "quote_presegmented_repaired"),
            ([CURLY + "\n‘Hello!’ Bob said.\n“Wait for me."], "quote_presegmented_repaired"),
            ([CURLY + "\n‘Hello!’ Bob said.\n“Wait for", "me now.”"], "quote_presegmented_continuation"),
            ([CURLY + "\n‘Is that all?’\n“Wait for", "me now.”"], "quote_presegmented_continuation"),
        ):
            ana = list(tp.iter_chunk_quote_analyses(chunks, auto_quote_roles=False, style=""))[0]
            self.assertTrue(ana.get("lexical_dash_singles"))
            rows, label = tp.quote_regions_decision(
                "lexical", chunks[0], ana, True, True, auto_quote_roles=False, model_system=False)
            self.assertEqual(expected_label, label)
            self.assertIn({"type": "SPOKEN", "text": "Go!"}, rows)

        # Nested single-quoted dash speech still defers beside an open or repaired double quote.
        nested_turn = "—He left. 'She yelled \"Go!\"'—said Paul."
        for chunks in (
            [nested_turn + "\n‘Hello!’ Bob said.\n“Wait for me."],
            [nested_turn + "\n‘Hello!’ Bob said.\n“Wait for", "me now.”"],
        ):
            ana = list(tp.iter_chunk_quote_analyses(chunks, auto_quote_roles=False, style=""))[0]
            self.assertTrue(ana.get("lexical_dash_singles"))
            self.assertEqual((None, None), tp.quote_regions_decision(
                "lexical", chunks[0], ana, True, True, auto_quote_roles=False, model_system=False))

        # Stray, nested and inch marks do not establish an outer double quotation.
        for suffix in ('It was 6" by 8" wide.', "It was 6” wide.", "It was wide.”", "‘He ran.",
                       "‘She yelled “Go!” and “Run!’"):
            analysis = tp.get_segment_analysis(CURLY + "\n‘Is that all?’\n" + suffix, params)
            self.assertFalse(analysis.get("lexical_dash_singles"))

    def test_unlabelled_prior_checkpoint_preserves_bracket_role_splits_and_rejects_tampers(self):
        from bracket_roles import get_bracket_paragraphs, get_bracket_role_rows

        nested = """—He left. 'She yelled "Go!"'—said Paul."""
        narration = ("Today is a bright clear morning across the quiet northern valley where the old wooden "
                     "bridge crosses the narrow stone river beside the harbor wall.")
        for bracket_role, bracket_text in (("speech", "[Whispered voice]"), ("system", "[Level Up]"),
                                           ("skip", "[SFX: thunder]")):
            params = _get_params("lexical")
            params.bracket_roles = {"square": bracket_role}
            for chunks, done in (
                    ([f"{nested}\n\n{bracket_text}\n\nHe walked away.\n‘Hello!’ Bob said.\nIt was named “Stop!”"], 1),
                    ([f"{nested}\n\n{bracket_text}\n\nHe walked away.\n“Wait for me."], 1),
                    ([f"{nested}\n\n{bracket_text}\n\nHe walked away.\n“Wait for", "me now.”"], 1),
                    (["“Hello there,",
                      f"“The day is gone.”\n{nested}\n\n{bracket_text}\n\nHe walked away.\n‘Hello!’ Bob said."], 2),
                    ([f"{nested}\n\n{bracket_text}\n\nHe walked away.\n“Wait for me.”", "“Yes,” she said."], 2)):
                analyses = list(tp.iter_chunk_quote_analyses(
                    chunks, auto_quote_roles=False, bracket_roles=params.bracket_roles, style=""))
                saved_rows, labels, counts = [], [], []
                for chunk, ana in zip(chunks[:done], analyses[:done], strict=True):
                    prior_ana = dict(ana, lexical_dash_singles=None) if ana.get("lexical_dash_singles") else ana
                    dec_rows, dec_label = tp.quote_regions_decision(
                        "lexical", chunk, prior_ana, True, True, auto_quote_roles=False, model_system=False)
                    bp = get_bracket_paragraphs(chunk, prior_ana, params.bracket_roles, auto_quote_roles=False)
                    br_rows, _ = get_bracket_role_rows(chunk, dec_rows, bp, origin="marks")
                    saved_rows.extend(br_rows)
                    labels.append(dec_label)
                    counts.append(len(br_rows))
                records = [{"text": chunk} for chunk in chunks]
                spec = dict(chunk_digests=tp.get_segment_chunk_digests(records), params=vars(params),
                            **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
                for labelled in (True, False):
                    for counted in (True, False):
                        ckpt = dict(stage="segment", chunks_done=done, segmented=saved_rows)
                        if labelled:
                            ckpt["resolutions"] = labels
                        if counted:
                            ckpt["segment_chunk_counts"] = counts
                        self.assertIsNone(script._get_verified_checkpoint_cut(ckpt, records, spec))
                        # Demoting a spoken row or dropping a spoken word must still fail with 409.
                        for ri, row in enumerate(saved_rows):
                            if row["type"] == "SPOKEN" and not row.get("bracket_role"):
                                demoted = list(saved_rows)
                                demoted[ri] = dict(row, type="NARRATOR")
                                with self.assertRaises(HTTPException) as err:
                                    script._get_verified_checkpoint_cut(dict(ckpt, segmented=demoted), records, spec)
                                self.assertEqual(409, err.exception.status_code)
                                break
        # Pre-#3367 unlabelled printed speaker labels without `source_label` metadata still resume,
        # while a spoofed `source_label` or dropped word fails with 409.
        params = _get_params("lexical")
        source_sl = f"{nested}\n\nALICE: “Wait for me,” she said.\n{narration}"
        ana_sl = list(tp.iter_chunk_quote_analyses([source_sl], auto_quote_roles=False, style=""))[0]
        sl_rows, _ = tp.quote_regions_decision(
            "lexical", source_sl, dict(ana_sl, lexical_dash_singles=None), True, True, auto_quote_roles=False)
        stripped = [{k: v for k, v in row.items() if k != "source_label"} for row in sl_rows]
        records_sl = [{"text": source_sl}]
        spec_sl = dict(chunk_digests=tp.get_segment_chunk_digests(records_sl), params=vars(params),
                       **tp.get_saved_plan_fields(tp.NATIVE_AUTO_QUOTE_PLAN, params=params))
        for counted in (True, False):
            ckpt = dict(stage="segment", chunks_done=1, segmented=stripped)
            if counted:
                ckpt["segment_chunk_counts"] = [len(stripped)]
            self.assertIsNone(script._get_verified_checkpoint_cut(ckpt, records_sl, spec_sl))
            spoofed = [dict(row, source_label="FAKE") if row["text"].startswith("He left") else row for row in sl_rows]
            dropped = [dict(row, text="Wait for") if row["text"].startswith("Wait for") else row for row in sl_rows]
            for bad in (spoofed, dropped):
                with self.assertRaises(HTTPException) as err:
                    script._get_verified_checkpoint_cut(dict(ckpt, segmented=bad), records_sl, spec_sl)
                self.assertEqual(409, err.exception.status_code)


if __name__ == "__main__":
    unittest.main()
