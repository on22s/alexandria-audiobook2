"""Contracts for the shared Step 1 reading and its legacy mapping view (#4873)."""

from collections import UserDict
from dataclasses import FrozenInstanceError, fields, replace
import operator
import sys
from types import MappingProxyType
import unittest

from hypothesis import given, strategies as st

import pass_quality as pq
from quotation_style import BookMarks
from roxy_quote_regions import analyze_outer_quote_regions
import roxy_system_quotes as rsq_sys
from roxy_system_quotes import iter_chunk_quote_analyses
from sieg_chunk_analysis import ChunkAnalysis, ListSnapshot, as_chunk_analysis
import sylphiette_segment_step as sss
from tests import hypothesis_profile


class ChunkAnalysisTests(unittest.TestCase):
    def test_every_field_has_a_typed_default_and_round_trips(self):
        row = ({"type": "SPOKEN", "text": "Go!"},)
        span = ((0, 4, "SPOKEN"),)
        old = ChunkAnalysis(initial_depth=2)
        # Keep an independent list so a renamed, missing or silently added field fails here.
        groups = (
            (False, True, """
                nested_single_quoted_speech uncertain_single_quoted_speech unresolved_single_boundary
                joined_single_quote_paragraphs tagged_single_speech exact_sibling_regions exact_displayed_object
                nested_straight unverified_quote_split unverified_open_end carry_cut_word_roles check_cut_word_roles
                closes_carried_speech reads_post_carry reads_damaged_marks reads_later_marks reads_settled_marks
                later_quote_reading runs_on reserve_auto_note dash_title_hint released_dash_turns unverified_dash
                lexical_earlier_reading is_lexical_question auto_quote_unverified auto_quote_marks_agree
                auto_quote_strict_unbalanced auto_quote_pause_unverified auto_quote_literal_cut open_turn_after_pause
                html_attributes"""),
            (0, 1, "initial_depth final_depth"),
            ("", "before", "previous_quote_tail"),
            (None, "“", "initial_outer_opener final_outer_opener paired_text system_masked_source"),
            (None, True, "unmarked_start lexical_title_context"),
            (None, 3, "post_carry_start wrong_speech_end"),
            (None, (3, 0), "carried_speech_restart"),
            (None, span, "auto_quote_pauses"),
            (None, row, "unclosed_quote_regions"),
            (None, {1: None}, "lexical_dash_singles"),
            (None, {1: "markup"}, "html_lines"),
            (None, {"angle": "hint"}, "html_roles"),
            (None, {"regions": row}, "auto_quote_original"),
            (None, BookMarks("a", "b"), "marks"),
            (None, old, "unmasked_analysis older_quote_analysis unsettled_quote_analysis last_quote_analysis"),
            ({}, {"initial_depth": 1}, "chunk_quote_context"),
            ((), (old,), "system_mask_alternatives"),
            ((), row, """regions tagged_single_regions older_nested_regions older_tagged_single_regions
                         older_quote_first_dash_regions checkpoint_regions"""),
            ((), ({"code": "inferred_missing_close_quote", "position": 4},), "repairs"),
            ((), ({"reason": "uncertain", "start": 0},), "auto_quote_abstentions"),
            ((), ((0, 1, 2, 3),), "adopted_single_quote_spans unadopted_single_quote_spans"),
            ((), ((0, 3, (1,)),), "outer_quote_pairs single_speeches"),
            ((), (1,), """outer_quote_closers doubled_quote_closers source_label_hints carried_german_inches
                          unsettled_regions dialogue_dashes dash_quote_marks auto_quote_continuations
                          html_hints system_unverified_rows"""),
            ((), ((0, 3),), """inner_quote_terms quoted_term_ranges unverified_carried_ranges unverified_quote_ranges
                                dash_credit_ranges auto_quote_unpaired_ranges"""),
            ((), ((0, 3, (), False, 1),), "open_single_ranges"),
            ((), ((0, 3, True),), "reply_ranges"),
            ((), ("Here",), "unverified_dash_prefixes"),
            ((), span, """single_quote_roles dash_speeches auto_quote_spans auto_quote_defaults
                          auto_quote_straight_defaults older_quote_first_dash_speeches settled_single_roles"""),
        )
        empty = ChunkAnalysis()
        schema = {f.name: f.type for f in fields(empty) if not f.name.startswith("_")}
        self.assertEqual(set(schema), {key for _, _, names in groups for key in names.split()})
        for default, sample, names in groups:
            for key in names.split():
                with self.subTest(key=key):
                    self.assertNotIn("Any", str(schema[key]))
                    self.assertEqual(getattr(empty, key), default)
                    if default is False or default is None:
                        self.assertIs(getattr(empty, key), default)
                    changed = replace(empty, **{key: sample})
                    self.assertEqual(getattr(changed, key), sample)
                    self.assertEqual(changed[key], sample)
                    with self.assertRaises(FrozenInstanceError):
                        setattr(empty, key, sample)

    def test_frozen_rows_and_detached_legacy_reads(self):
        reading = analyze_outer_quote_regions("“Yes,” she said.")
        self.assertIsInstance(reading, ChunkAnalysis)
        self.assertEqual(reading.outer_quote_pairs, ((0, 5, ()),))
        self.assertEqual(reading.outer_quote_closers, (5,))
        self.assertIsInstance(reading.regions, tuple)
        self.assertFalse(hasattr(reading, "__dict__"))
        def set_item(container, key):
            operator.setitem(container, key, 1)

        for container, key in ((reading, "regions"), (reading.regions, 0),
                               (reading.regions[0], "text"), (reading.chunk_quote_context, "initial_depth")):
            with self.assertRaises(TypeError):
                set_item(container, key)
        for rows in (reading["regions"], reading.get("regions"), dict(reading)["regions"], reading.region_rows()):
            assert rows is not None
            rows[0]["text"] = "No"
            rows.clear()
        self.assertEqual(reading["regions"], [{"type": "SPOKEN", "text": "Yes,"},
                                              {"type": "NARRATOR", "text": "she said."}])

    def test_cache_retains_the_original_carry(self):
        stream = iter_chunk_quote_analyses(["“Come", "here.”"], auto_quote_roles=False)
        first = next(stream)
        self.assertIs(as_chunk_analysis(first), first)
        self.assertEqual(first.final_depth, 1)
        self.assertIn("unclosed_quote_regions", first)
        self.assertIsNone(first.unclosed_quote_regions)
        changed = replace(first, final_depth=0, regions=())
        self.assertIsNot(changed, first)
        self.assertEqual(changed.final_depth, 0)
        self.assertEqual(first.regions[0]["text"], "Come")
        second = next(stream)
        self.assertEqual((second.initial_depth, second.initial_outer_opener, second.final_depth), (1, "“", 0))
        self.assertEqual(second.previous_quote_tail, "“Come")
        self.assertEqual(first.final_depth, 1)

    def test_older_readings_and_pause_overrides(self):
        saved = {"regions": [{"type": "SPOKEN", "text": "Wait"}]}
        reading = as_chunk_analysis({"older_quote_analysis": saved, "system_mask_alternatives": [saved]})
        self.assertEqual(dict(reading), {"older_quote_analysis": saved, "system_mask_alternatives": (saved,)})
        self.assertIsInstance(reading["older_quote_analysis"], dict)
        self.assertFalse(as_chunk_analysis({}))
        saved["regions"].clear()
        for older in (reading.older_quote_analysis, *reading.system_mask_alternatives):
            self.assertIsInstance(older, ChunkAnalysis)
            assert older is not None
            self.assertEqual(older.regions[0]["text"], "Wait")
        paused = reading.with_pause({"auto_quote_pauses": [(1, 3, "SPOKEN")]})
        self.assertEqual(paused.auto_quote_pauses, ((1, 3, "SPOKEN"),))
        self.assertNotIn("auto_quote_pauses", reading)
        with self.assertRaises(KeyError):
            _ = reading["auto_quote_pauses"]
        self.assertIs(reading.with_pause({}), reading)
        self.assertEqual(paused.before_pause(), reading)
        explicit_none = as_chunk_analysis({"unclosed_quote_regions": None})
        self.assertIn("unclosed_quote_regions", explicit_none)
        self.assertIsNone(explicit_none["unclosed_quote_regions"])

    def test_empty_generator_tuples_and_before_pause_keep_consistent_keys(self):
        # CPython 3.10 allocates a fresh empty tuple for tuple(gen); normalize it identically to 3.14.
        generated = ChunkAnalysis(auto_quote_spans=tuple(x for x in ()))
        self.assertNotIn("auto_quote_spans", generated)
        self.assertFalse(rsq_sys.is_before_settled_marks(generated))

        base = ChunkAnalysis()
        restored = base.with_pause({"regions": [{"type": "SPOKEN", "text": "Hi"}]}).before_pause()
        self.assertIn("regions", restored)
        self.assertEqual(restored["regions"], ())
        self.assertEqual(restored, base)

        reading = analyze_outer_quote_regions("Hello.")
        depth_restored = reading.with_pause({"final_depth": 1}).before_pause()
        self.assertIn("final_depth", depth_restored)
        self.assertEqual(depth_restored, reading)

        quoted = analyze_outer_quote_regions("“Wait,” she said. “...”")
        paused = quoted.with_pause({"auto_quote_defaults": (), "auto_quote_pauses": [(18, 22, "SPOKEN")]})
        settled = replace(paused, auto_quote_original=dict(paused.auto_quote_original or {}, auto_quote_defaults=()))
        self.assertIn("auto_quote_defaults", settled.before_pause())

    def test_nested_unpacking_carried_regions_system_rows_and_facade_dicts(self):
        nested = ChunkAnalysis(
            older_quote_analysis=ChunkAnalysis(initial_depth=2),
            unmasked_analysis=ChunkAnalysis(initial_depth=1),
            system_mask_alternatives=(ChunkAnalysis(initial_depth=3),),
        )
        for rebuilt in (ChunkAnalysis(**nested), replace(ChunkAnalysis(), **nested)):
            self.assertIsInstance(rebuilt.older_quote_analysis, ChunkAnalysis)
            self.assertIsInstance(rebuilt.unmasked_analysis, ChunkAnalysis)
            self.assertIsInstance(rebuilt.system_mask_alternatives[0], ChunkAnalysis)
            assert rebuilt.older_quote_analysis is not None
            self.assertEqual(rebuilt.older_quote_analysis.initial_depth, 2)

        backing = UserDict({"k": [1, 2]})
        frozen = ChunkAnalysis(chunk_quote_context=backing)
        backing["k"].append(3)
        self.assertEqual(frozen.chunk_quote_context["k"], (1, 2))

        carried_in = ChunkAnalysis(
            regions=ListSnapshot([{"type": "SPOKEN", "text": "still speaking"},
                                  {"type": "NARRATOR", "text": 'He said "go."'}]),
            initial_depth=1, initial_outer_opener="“",
            carried_speech_restart=(15, 1), unverified_carried_ranges=ListSnapshot([(0, 15)]),
        )
        carried_out = rsq_sys._get_carried_paragraph_reading('still speaking He said "go."', carried_in)
        self.assertIsInstance(carried_out["regions"], list)
        self.assertIs(replace(carried_out, unsettled_regions=()).regions, carried_out.regions)

        masked_out = rsq_sys._get_system_masked_analysis(
            '“Hello” [HP: 10]', {0}, analyze_outer_quote_regions('“Hello” [HP: 10]'),
            {"initial_depth": 0, "initial_outer_opener": None}, False, [1],
        )
        self.assertIsInstance(masked_out["system_unverified_rows"], list)

        legacy = dict(analyze_outer_quote_regions("“Wait,” she said."))
        self.assertFalse(pq.is_turn_after_pause(legacy))
        self.assertIsInstance(pq.get_earlier_quote_analysis("“Wait,” she said.", legacy), ChunkAnalysis)
        self.assertIsNotNone(pq.get_auto_role_question("“Wait,” she said.", legacy, True))
        self.assertIsInstance(pq._get_cut_word_regions("“Wait,” she said.", legacy), list)
        self.assertFalse(rsq_sys.is_before_settled_marks(legacy))
        self.assertFalse(sss.is_marks_split_unvouched(legacy))
        self.assertTrue(sss.has_quote_boundaries(legacy))
        self.assertFalse(sss.is_single_quote_split_unvouched(legacy))
        self.assertFalse(sss.is_speech_end_doubtful(legacy))
        self.assertFalse(sss.has_voiced_label(legacy))

    def test_typos_fail_at_attribute_constructor_and_mapping_boundaries(self):
        reading = ChunkAnalysis()
        typo = "final_dept"
        with self.assertRaises(AttributeError):
            getattr(reading, typo)
        with self.assertRaises(KeyError):
            reading[typo]
        with self.assertRaises(TypeError):
            replace(reading, **{typo: 1})
        with self.assertRaises(TypeError):
            as_chunk_analysis({typo: 1})

    @given(st.lists(st.integers(min_value=0, max_value=1000), max_size=20))
    def test_nested_inputs_and_legacy_copies_cannot_change_a_reading(self, offsets):
        expected = tuple(offsets)
        context = {"joined_breaks": offsets}
        reading = ChunkAnalysis(chunk_quote_context=MappingProxyType(context))
        offsets.append(25)
        context.clear()
        reading["chunk_quote_context"]["joined_breaks"].append(26)
        self.assertEqual(reading.chunk_quote_context["joined_breaks"], expected)

    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(found)
        for name, settings in found.items():
            self.assertIs(settings, hypothesis_profile.ACTIVE_SETTINGS, name)
