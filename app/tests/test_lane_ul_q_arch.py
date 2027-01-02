"""Saved Step 1 plans, bounded quote scans and relocation carry (#4786, #4793, #4864)."""

from dataclasses import FrozenInstanceError
import re
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import aisha_dash_dialogue as dash
from generate_script import LLMGenParams
import lara_single_quote_marks as labels
import roxy_divider_rows as dividers
import roxy_quote_vocabulary as vocabulary
import roxy_segment_quality as quality
import roxy_system_quotes as quotes
import sylphiette_segment_cut_plan as planner
import sylphiette_segment_step as step
import three_pass_generate as worker
from tests import hypothesis_profile  # noqa: F401 - load the shared profile
from tests.test_text_check_growth import GrowthCase


class CutPlanTests(unittest.TestCase):
    def test_unknown_names_raise_but_fresh_and_disabled_flags_keep_their_meaning(self):
        for name in ("", "future_quote_roles_original_cuts", "typo_bounded_splits"):
            with self.subTest(name=name):
                with self.assertRaises(KeyError) as raised:
                    worker.get_auto_quote_policy(name)
                self.assertEqual((name,), raised.exception.args)
        self.assertIs(worker.get_auto_quote_policy(True), True)
        for flag in (None, False, 1):
            self.assertIs(worker.get_auto_quote_policy(flag), False)

    def test_frozen_registry_and_legacy_receipts(self):
        specs = planner.CUT_PLAN_SPECS
        self.assertIs(specs, step.CUT_PLAN_SPECS)
        with self.assertRaises(TypeError):
            specs["new"] = specs[step.AUTO_QUOTE_CUT_PLAN]
        with self.assertRaises(FrozenInstanceError):
            specs[step.AUTO_QUOTE_CUT_PLAN].native = True
        self.assertEqual(104, len(specs))
        for plan, spec in specs.items():
            with self.subTest(plan=plan):
                fields = worker.get_saved_plan_fields(plan)
                self.assertEqual(plan, worker.get_checkpoint_cut_plan(fields))
                self.assertEqual(spec.auto_policy is True, "auto_quote_parser" in fields)
                self.assertEqual(spec.native, "relocate_source_cuts" not in fields)
                self.assertEqual(spec.context_sized, plan in planner._CONTEXT_SIZED_PLANS)
                self.assertEqual(spec.binary_search, plan in planner._BINARY_CUT_PLANS)
        self.assertEqual({"relocate_source_cuts": True}, worker.get_saved_plan_fields("whole_layout"))
        self.assertIs(worker.get_auto_quote_policy("whole_layout"), False)

    def test_saved_classifier_versions_and_rank_rules(self):
        # Receipt spellings and classifier versions are independent of today's planner.
        versions = ("grounded attached governing clause reading bound reader_event adjacent_clause "
                    "grounded_reference scoped_reference context_reference utterance_source grounded_device "
                    "device_event event_time assertion_time main_clause aside_span ordered_aside host_predicate "
                    "qualified_predicate attached_qualifier timed_qualifier matrix_report report_subject")
        for prefix in versions.split():
            policy = "adjacent" if prefix == "adjacent_clause" else prefix
            for suffix in ("bounded_splits", "original_cuts"):
                name = f"{prefix}_quote_roles_{suffix}"
                self.assertEqual(policy + "_v1", worker.get_auto_quote_policy(name))
                self.assertEqual("event_phrase" if suffix == "bounded_splits" else None,
                                 planner.CUT_PLAN_SPECS[name].rank_policy)
        self.assertEqual("mixed_v1", worker.get_auto_quote_policy("auto_quote_roles_bounded_splits"))
        for stem, rank in (("terminal", "legacy"), ("clause", "clause_v1"), ("predicate", "clause"),
                           ("timed_placement", "timed_placement"), ("binary_tail_event_phrase", "event_phrase")):
            plan = stem + "_rank_bounded_splits"
            self.assertEqual(rank, planner.CUT_PLAN_SPECS[plan].rank_policy)
            self.assertIs(worker.get_auto_quote_policy(plan), False)

    def test_speech_and_context_capabilities_keep_their_saved_boundaries(self):
        current = (step.AUTO_QUOTE_CUT_PLAN, step.CONTEXT_BINARY_AUTO_CUT_PLAN)
        previous = (step.OPEN_SPEECH_AUTO_CUT_PLAN, step.OPEN_SPEECH_CONTEXT_AUTO_PLAN)
        self.assertEqual(current, step.OPEN_SPEECH_CUT_PLANS)
        self.assertEqual((*current, step.NATIVE_AUTO_QUOTE_PLAN), step.NOTE_BUDGET_CUT_PLANS)
        self.assertEqual((*current, *previous, step.SPEECH_AUTO_CUT_PLAN, step.SPEECH_CONTEXT_AUTO_PLAN,
                          step.NATIVE_AUTO_QUOTE_PLAN, step.SPEECH_NATIVE_AUTO_PLAN), step.SPEECH_CUT_PLANS)
        for plan, spec in planner.CUT_PLAN_SPECS.items():
            with self.subTest(plan=plan):
                self.assertEqual("parse_agreement" in plan, spec.auto_policy is True)
                self.assertEqual("open_speech" in plan, spec.counts_open_speech)
                self.assertEqual(plan.startswith("note_"), spec.counts_whole_request)
                self.assertEqual("binary_tail" in plan, spec.binary_search)
                self.assertEqual("context" in plan and "context_reference" not in plan
                                 and "contextual" not in plan, spec.context_sized)
                self.assertEqual(plan.endswith("original_cuts"), spec.native)


class RelocationTests(unittest.TestCase):
    @given(extra=st.integers(0, 3), final=st.booleans(),
           clean=st.sampled_from(("“The paper fell.” He smiled.", "“Look up!” She laughed.", "“Wait.” He nodded.")))
    @example(extra=0, final=True, clean="“The paper fell.” He smiled.")
    def test_closing_a_carried_speech_restores_presegmentation(self, extra, final, clean):
        chunks = ["“Keep walking. The road went on.", "Still walking along the lane.",
                  *(["The road turned north."] * extra), "The door was shut.” He paused.", clean]
        whole = list(quotes.iter_chunk_quote_analyses(chunks, allow_open_end=not final))
        self.assertIsNone(whole[-1].get("unverified_quote_split"))
        self.assertEqual("quote_presegmented", step.quote_regions_decision(
            "auto", clean, whole[-1], auto_quote_roles=True)[1])
        observed = []

        def decide(mode, text, analysis, *args, **kwargs):
            # An unmarked start can independently cause the same deferral. Check the incoming
            # carry too, so a planner that discards it before the closer cannot pass.
            expected = whole[2 + len(observed)]["chunk_quote_context"]["unverified_continuation"]
            self.assertEqual(expected, analysis["chunk_quote_context"]["unverified_continuation"])
            decision = step.quote_regions_decision(mode, text, analysis, *args, **kwargs)
            observed.append((text, analysis.get("unverified_quote_split"), decision[1]))
            return decision

        def split(source, **options):
            fits = options["fits_relocated_group"]
            self.assertTrue(fits(chunks[2:], 2, chunks.__getitem__, final))
            return [{"text": text, "continues_paragraph_from_previous": True} for text in chunks]

        params = LLMGenParams(segmentation="auto", quotation_style="")
        with patch.object(planner, "split_into_chunk_records", split), patch.object(
                planner, "quote_regions_decision", decide):
            worker.get_segment_chunk_records(" ".join(chunks), 600, params, relocate_source_cuts=step.AUTO_QUOTE_CUT_PLAN)
        self.assertEqual([(text, True, None) for text in chunks[2:-1]] +
                         [(clean, None, "quote_presegmented")], observed)

    def test_adaptive_split_parent_doubt_still_covers_all_children(self):
        children = ["The door was shut.” He paused.", "“The paper fell.” He smiled."]
        readings = list(quotes.iter_chunk_quote_analyses(
            children, initial_depth=1, initial_outer_opener="“", unverified_parent=True))
        self.assertTrue(all(part.get("unverified_quote_split") for part in readings))


class QuoteVocabularyTests(unittest.TestCase):
    def test_openers_keep_their_different_cue_rules(self):
        self.assertIs(labels._SENTENCE_STARTERS, vocabulary._SENTENCE_STARTERS)
        self.assertIs(labels._LINKING_ADVERBS, vocabulary._LINKING_ADVERBS)
        for word in ("Translation", "AGAIN", "Privately", "Seriously", "Nevertheless"):
            self.assertFalse(labels._is_cue_name(word))
        for word in ("She", "Tomas", "Moreover", "So"):
            self.assertTrue(labels._is_cue_name(word))
        self.assertFalse(labels._is_lead_in_word("She"))
        self.assertTrue(labels._is_lead_in_word("So"))
        self.assertTrue(labels._is_corner_bracket_thought_or_opener("Moreover"))
        self.assertFalse(labels._is_corner_bracket_thought_or_opener("She"))

    def test_period_and_tag_verbs_preserve_case_and_enclitic_rules(self):
        for verb in dash._DASH_TAG_FORMS:
            self.assertTrue(dash._DASH_VERB.fullmatch(verb))
            self.assertTrue(dash._DASH_TAG_VERB.fullmatch(verb))
            self.assertTrue(dash._DASH_TAG_GOES_ON.fullmatch(" " + verb))
        self.assertTrue(dash._DASH_VERB.fullmatch("preguntóle"))
        for verb in ("preguntóle", "Said", "unsaid", "saidmore"):
            self.assertIsNone(dash._DASH_TAG_VERB.search(verb))
        for prefix, ends in (("he said ", True), ("he Said ", False), ("dit ", False),
                             ("a b c whispered ", True), ("a b c d whispered ", False)):
            text = prefix + "Prof. I will go."
            self.assertEqual((text.index(".") + 1 if ends else len(text), "."),
                             dash._dash_tag_clause_end(text, 0, len(text)))


class QuoteScanTests(GrowthCase):
    def test_repeated_initials_and_titles(self):
        for phrase in ("M. I am ", "Prof. I am "):
            self.check_growth(lambda s: dash._dash_tag_clause_end(s, 0, len(s)),
                              lambda n, phrase=phrase: " " * n + phrase * n, start=125)
            text = phrase * 512
            with patch.object(dash._DASH_TAG_TOKEN, "finditer", wraps=dash._DASH_TAG_TOKEN.finditer) as scan:
                self.assertEqual((len(text), ""), dash._dash_tag_clause_end(text, 0, len(text)))
            self.assertLessEqual(scan.call_count, 1)

    def test_many_divider_gaps_share_one_reply_line_scan(self):
        for count in (4, 80):
            printed = "Rain\n\n〇 〇 〇\n\n◆\n\n"
            typed = "Rain 〇 〇 〇 [◆] "
            line = typed * count + "Sky"
            rows = [{"type": "NARRATOR", "text": s} for s in (line, "***", "falls")]
            with patch.object(dividers, "get_scene_break_text", wraps=dividers.get_scene_break_text) as read:
                repaired = dividers.get_divider_reconciled_rows(printed * count + "Sky falls", rows)
            self.assertEqual(printed * (count - 1) + typed + "Sky", repaired[0]["text"])
            self.assertEqual(rows[1:], repaired[1:])
            self.assertLessEqual(sum(call.args[0] == line for call in read.call_args_list), 3)

    def test_pause_windows_do_not_copy_neighbour_sequences(self):
        class Pieces(list):
            copies = 0

            def __getitem__(self, key):
                result = super().__getitem__(key)
                if isinstance(key, slice):
                    Pieces.copies += len(result)
                    return Pieces(result)
                return result

        sequence = quality._get_pause_sequence
        rows = [{"type": "SPOKEN", "text": text} for _ in range(64) for text in ("Go…", "…?", "…Stay")]
        source = " ".join("“" + row["text"] + "”" for row in rows)
        pauses = [(m.start(), m.end() - 1, "…?") for m in re.finditer(r"“…\?”", source)]
        with patch.object(quality, "_get_pause_sequence", side_effect=lambda *a: Pieces(sequence(*a))) as scan:
            self.assertIsNone(quality._get_printed_pause_mismatch(source, rows, pauses, False, rows))
        self.assertEqual(64, scan.call_count)
        self.assertEqual(0, Pieces.copies)
