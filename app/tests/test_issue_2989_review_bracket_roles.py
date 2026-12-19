"""Review bracket_role preservation (#2989) and excluded bracket counts (#2988).

All fixtures are synthetic (Rule 27).
"""
import copy
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import bracket_roles as br
import review_script as rs
from generate_script import LLMGenParams
from pass_quality import analyze_outer_quote_regions


def _synthetic_book():
    return [
        {"speaker": "NARRATOR", "text": "The goblin tilted its head.", "instruct": "calm"},
        {"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"},
        {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"},
        {"speaker": "NARRATOR", "text": "It was the only word it knew.", "instruct": "calm"},
        {"speaker": "MARA", "text": "Stay back,", "instruct": "sharp"},
        {"speaker": "NARRATOR", "text": "Mara said.", "instruct": "calm"},
    ]


def _book_with_character_named_system():
    return [
        {"speaker": "NARRATOR", "text": "The console flickered.", "instruct": "calm"},
        {"speaker": "SYSTEM", "text": "【Level up】", "instruct": "flat", "bracket_role": "system"},
        {"speaker": "SYSTEM", "text": "You cannot leave yet.", "instruct": "cold"},
        {"speaker": "THE SYSTEM", "text": "Try again.", "instruct": "cold"},
        {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy", "bracket_role": "speech"},
    ]


class ReviewBracketRolePreservationTests(unittest.TestCase):
    def test_classic_review_keeps_system_and_speech_roles_and_logs_warning(self):
        book = _synthetic_book()
        reply = [
            {"speaker": "NARRATOR", "text": "The goblin tilted its head.", "instruct": "calm"},
            {"speaker": "NARRATOR", "text": "【Level up】", "instruct": "crisp"},
            {"speaker": "NARRATOR", "text": "[Hello?]", "instruct": "raspy"},
            {"speaker": "NARRATOR", "text": "It was the only word it knew.", "instruct": "calm"},
            {"speaker": "MARA", "text": "Stay back,", "instruct": "sharp"},
            {"speaker": "NARRATOR", "text": "Mara said.", "instruct": "calm"},
        ]
        buf = io.StringIO()
        with patch.object(rs, "call_llm_for_entries", return_value=copy.deepcopy(reply)):
            with redirect_stdout(buf):
                out = rs.review_batch(None, "fake", copy.deepcopy(book), 1, 1, LLMGenParams())
        self.assertEqual("SYSTEM", out[1]["speaker"])
        self.assertEqual("system", out[1]["bracket_role"])
        self.assertEqual("crisp", out[1]["instruct"])
        self.assertEqual("GOBLIN", out[2]["speaker"])
        self.assertEqual("speech", out[2]["bracket_role"])
        self.assertIn("review_bracket_role_preserved", buf.getvalue())
        self.assertIn("Bracket system row kept speaker SYSTEM", buf.getvalue())
        self.assertIn("Bracket speech row kept speaker GOBLIN", buf.getvalue())

    def test_labels_only_review_keeps_system_and_speech_roles_and_blocks_conflicting_annotations(self):
        book = _synthetic_book()
        reply = [
            {"n": 0, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 1, "speaker": "MARA", "instruct": "flat", "type": "SPOKEN", "spoken": True},
            {"n": 2, "speaker": "NARRATOR", "instruct": "raspy", "type": "NARRATOR", "spoken": False},
            {"n": 3, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 4, "speaker": "MARA", "instruct": "sharp"},
            {"n": 5, "speaker": "NARRATOR", "instruct": "calm"},
        ]
        buf = io.StringIO()
        with patch.object(rs, "call_llm_for_entries", return_value=copy.deepcopy(reply)):
            with redirect_stdout(buf):
                out = rs.review_batch(
                    None, "fake", copy.deepcopy(book), 1, 1, LLMGenParams(review_labels_only=True))
        self.assertEqual("SYSTEM", out[1]["speaker"])
        self.assertEqual("system", out[1]["bracket_role"])
        self.assertNotIn("type", out[1])
        self.assertNotIn("spoken", out[1])
        self.assertEqual("GOBLIN", out[2]["speaker"])
        self.assertEqual("speech", out[2]["bracket_role"])
        self.assertNotIn("type", out[2])
        self.assertNotIn("spoken", out[2])
        self.assertIn("review_bracket_role_preserved", buf.getvalue())

    def test_speech_bracket_row_allows_character_correction_and_keeps_bracket_role(self):
        book = _synthetic_book()
        reply = [
            {"n": 0, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 1, "speaker": "SYSTEM", "instruct": "flat"},
            {"n": 2, "speaker": "MARA", "instruct": "quiet"},
            {"n": 3, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 4, "speaker": "MARA", "instruct": "sharp"},
            {"n": 5, "speaker": "NARRATOR", "instruct": "calm"},
        ]
        buf = io.StringIO()
        with patch.object(rs, "call_llm_for_entries", return_value=copy.deepcopy(reply)):
            with redirect_stdout(buf):
                out = rs.review_batch(
                    None, "fake", copy.deepcopy(book), 1, 1, LLMGenParams(review_labels_only=True))
        self.assertEqual("MARA", out[2]["speaker"])
        self.assertEqual("speech", out[2]["bracket_role"])
        self.assertEqual("quiet", out[2]["instruct"])
        self.assertNotIn("review_bracket_role_preserved", buf.getvalue())

    def test_classic_review_merge_across_system_bracket_row_keeps_system_speaker(self):
        book = _synthetic_book()
        reply = [
            {"speaker": "NARRATOR", "text": "The goblin tilted its head. 【Level up】", "instruct": "calm"},
            {"speaker": "GOBLIN", "text": "[Hello?]", "instruct": "raspy"},
            {"speaker": "NARRATOR", "text": "It was the only word it knew.", "instruct": "calm"},
            {"speaker": "MARA", "text": "Stay back,", "instruct": "sharp"},
            {"speaker": "NARRATOR", "text": "Mara said.", "instruct": "calm"},
        ]
        bound, quality = rs.get_review_source_binding(copy.deepcopy(book), reply)
        self.assertTrue(quality["passed"])
        self.assertEqual("SYSTEM", bound[1]["speaker"])
        self.assertEqual("system", bound[1]["bracket_role"])
        self.assertTrue(any(w["code"] == "review_bracket_role_preserved" for w in quality["warnings"]))

    def test_character_named_system_without_bracket_role_can_still_be_corrected_by_review(self):
        book = _book_with_character_named_system()
        reply = [
            {"n": 0, "speaker": "NARRATOR", "instruct": "calm"},
            {"n": 1, "speaker": "THE SYSTEM", "instruct": "flat"},
            {"n": 2, "speaker": "THE SYSTEM", "instruct": "cold"},
            {"n": 3, "speaker": "THE SYSTEM", "instruct": "cold"},
            {"n": 4, "speaker": "GOBLIN", "instruct": "raspy"},
        ]
        bound, warnings = rs.get_review_labelled_entries(copy.deepcopy(book), reply)
        # Bracket-system row stays SYSTEM and warns.
        self.assertEqual("SYSTEM", bound[1]["speaker"])
        self.assertEqual("system", bound[1]["bracket_role"])
        self.assertEqual(1, len(warnings))
        self.assertEqual("review_bracket_role_preserved", warnings[0]["code"])
        # Ordinary character named SYSTEM (no bracket_role) can be corrected to THE SYSTEM.
        self.assertEqual("THE SYSTEM", bound[2]["speaker"])
        self.assertNotIn("bracket_role", bound[2])

    def test_dedupe_excludes_system_bracket_rows_when_no_character_named_system(self):
        book = _synthetic_book()
        seen_prompts = []

        def fake_dedupe(_client, _model, _sys, user_prompt, _params, **_kw):
            seen_prompts.append(user_prompt)
            return {"SYSTEM": "MARA"}

        with patch.object(rs, "call_llm_for_object", side_effect=fake_dedupe):
            mapping, renamed, changes = rs.dedupe_speakers(None, "fake", copy.deepcopy(book))
        self.assertEqual({}, mapping)
        self.assertEqual(0, renamed)
        self.assertEqual([], changes)
        self.assertEqual(1, len(seen_prompts))
        self.assertNotIn('"SYSTEM"', seen_prompts[0])
        self.assertNotIn("【Level up】", seen_prompts[0])

    def test_dedupe_renames_character_named_system_without_touching_bracket_system_row(self):
        book = _book_with_character_named_system()
        seen_prompts = []

        def fake_dedupe(_client, _model, _sys, user_prompt, _params, **_kw):
            seen_prompts.append(user_prompt)
            return {"SYSTEM": "THE SYSTEM"}

        with patch.object(rs, "call_llm_for_object", side_effect=fake_dedupe):
            mapping, renamed, changes = rs.dedupe_speakers(None, "fake", copy.deepcopy(book))
        self.assertEqual({"SYSTEM": "THE SYSTEM"}, mapping)
        self.assertEqual(1, renamed)
        self.assertEqual([(2, "speaker", "THE SYSTEM")], changes)
        self.assertNotIn("【Level up】", seen_prompts[0])
        self.assertIn("You cannot leave yet.", seen_prompts[0])

    def test_remapped_voice_config_keeps_system_entry_when_preserved(self):
        cfg = {"SYSTEM": {"voice": "sys_v"}, "GOBLIN": {"voice": "gob_v"}}
        remapped, moved = rs._remapped_voice_config(
            cfg, {"SYSTEM": "THE SYSTEM"}, keep_sources=("SYSTEM",))
        self.assertEqual(1, moved)
        self.assertIn("SYSTEM", remapped)
        self.assertIn("THE SYSTEM", remapped)
        self.assertEqual({"voice": "sys_v"}, remapped["SYSTEM"])
        self.assertEqual({"voice": "sys_v"}, remapped["THE SYSTEM"])
        # Original input dict is untouched (Rule 17).
        self.assertNotIn("THE SYSTEM", cfg)

    def test_review_batch_appends_bracket_role_rule_only_when_batch_has_bracket_rows(self):
        seen_sys = []

        def fake_call(_client, _model, sys_prompt, _user_prompt, _params, **_kw):
            seen_sys.append(sys_prompt)
            return None

        plain_batch = [{"speaker": "NARRATOR", "text": "The hall was quiet.", "instruct": "calm"}]
        bracket_batch = _synthetic_book()
        with patch.object(rs, "call_llm_for_entries", side_effect=fake_call):
            rs.review_batch(None, "fake", plain_batch, 1, 1, LLMGenParams())
            rs.review_batch(None, "fake", plain_batch, 1, 1, LLMGenParams(review_labels_only=True))
            rs.review_batch(None, "fake", bracket_batch, 1, 1, LLMGenParams())
            rs.review_batch(None, "fake", bracket_batch, 1, 1, LLMGenParams(review_labels_only=True))
        # Plain batches leave the default review contract and prompt unchanged.
        self.assertNotIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[0])
        self.assertNotIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[1])
        # Batches with bracket_role rows append the rule in both classic and labels-only modes.
        self.assertIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[2])
        self.assertIn(rs.REVIEW_BRACKET_ROLE_RULE, seen_sys[3])


class ExcludedBracketParagraphCountTests(unittest.TestCase):
    def test_counts_html_markup_inside_quotation_and_ornaments_separately(self):
        chunk = "\n\n".join([
            "The hall was dark.",
            "<div>",
            "</div>",
            "<!-- comment -->",
            "<!-- -->",
            '<div id="broken>',
            "[...]",
            "【…】",
            "“Wait here.",
            "[Hello?]",
            "I will return.”",
            "[Over here.]",
            "【Level up】",
            "<MENU>",
        ])
        roles = br.get_bracket_roles({
            "square": "speech",
            "angle": "speech",
            "lenticular": "system",
            "double_angle": "narration",
        })
        analysis = analyze_outer_quote_regions(chunk)
        kept = br.get_bracket_paragraphs(chunk, analysis, roles)
        excluded = br.get_excluded_bracket_paragraph_counts(chunk, analysis, roles)
        # Kept: [Over here.], 【Level up】, <MENU>
        self.assertEqual(3, len(kept))
        # HTML markup: <div>, </div>, <!-- comment -->, <!-- -->, <div id="broken> = 5
        self.assertEqual(5, excluded["html_markup"])
        # Ornaments: [...], 【…】 = 2
        self.assertEqual(2, excluded["ornament"])
        # Inside quotation: [Hello?] = 1
        self.assertEqual(1, excluded["inside_quotation"])
        self.assertEqual(8, excluded["total"])

    def test_narration_shapes_and_none_roles_count_zero_excluded(self):
        chunk = "<div>\n\n</div>\n\n[...]\n\n【…】"
        analysis = analyze_outer_quote_regions(chunk)
        self.assertEqual(
            {"html_markup": 0, "inside_quotation": 0, "ornament": 0, "total": 0},
            br.get_excluded_bracket_paragraph_counts(chunk, analysis, None),
        )
        # Only lenticular configured: HTML angle tags and square ornaments are ignored.
        roles = br.get_bracket_roles({"lenticular": "system"})
        excluded = br.get_excluded_bracket_paragraph_counts(chunk, analysis, roles)
        self.assertEqual(0, excluded["html_markup"])
        self.assertEqual(1, excluded["ornament"])
        self.assertEqual(1, excluded["total"])


if __name__ == "__main__":
    unittest.main()
