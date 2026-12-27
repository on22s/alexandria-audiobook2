"""Tests for Step 1 unmarked Skip Unicode rules (#3398, #3397).

Zero top-level hypothesis imports so this module runs under bare Python CI.
Exercises both _is_unmarked_skip_source and the real POST /api/generate_script/skip route.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import unicodedata
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import review_startup
from routers import script
from tests import test_issue_2713_recovery_quote_depth as depth
from tests.test_recovery_validation_matrix import _factory
from three_pass_generate import three_pass_checkpoint_path, three_pass_manifest_path
import ruijerd_skip_source_check
from tests.refactor_patch_helpers import patch_family
from tests.review_startup_family import REVIEW_STARTUP_FAMILY


def _validate_fsync_fd(fd):
    os.fstat(fd)


class UnmarkedSkipAllowAndLookAlikeTests(depth._FailedSegment, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._class_stack = contextlib.ExitStack()
        app_version = review_startup.get_app_version()
        cls._class_stack.enter_context(
            patch_family(REVIEW_STARTUP_FAMILY, "get_app_version", return_value=app_version)
        )
        cls._class_stack.enter_context(patch.object(os, "fsync", _validate_fsync_fd))
        app = FastAPI()
        app.include_router(script.router)
        cls._shared_client = cls._class_stack.enter_context(TestClient(app))

    @classmethod
    def tearDownClass(cls):
        cls._class_stack.close()
        super().tearDownClass()

    def _skip(self, checkpoint):
        return self._shared_client.post(
            "/api/generate_script/skip",
            json={"chunk": checkpoint["failed"]["chunk"]},
        )

    def _assert_saved_and_published(self, harness, path, checkpoint, source):
        self.assertEqual(source, checkpoint["failed"]["source"])
        response = self._skip(checkpoint)
        self.assertEqual(200, response.status_code, response.text)
        saved = json.loads(path.read_bytes())
        self.assertIsNone(saved["failed"])
        self.assertEqual(checkpoint["chunks_done"] + 1, saved["chunks_done"])
        self.assertEqual([*checkpoint["segmented"], {"type": "NARRATOR", "text": source}], saved["segmented"])
        self.assertEqual("narrated_as_is", saved["resolutions"][-1])
        manifest = json.loads(Path(three_pass_manifest_path(str(harness.script_path))).read_bytes())
        self.assertEqual("incomplete", manifest["status"])
        self.assertEqual("narrated_as_is", manifest["chunks"][-1]["resolution"])

        retry = self._shared_client.post("/api/generate_script/retry", json={})
        self.assertEqual(200, retry.status_code, retry.text)
        calls = []
        with contextlib.redirect_stdout(io.StringIO()):
            code = harness.worker(
                harness.scheduled[-1][4], _factory({}, fail=("segment",), calls=calls), policy="fail"
            )
        self.assertEqual(0, code)
        self.assertNotIn("segment", calls)
        published = harness.rows()
        self.assertEqual(("NARRATOR", source), (published[-1]["speaker"], published[-1]["text"]))

    def _assert_refused_unchanged(self, source):
        harness, _, checkpoint = self._failed_segment(source)
        self.assertEqual(source, checkpoint["failed"]["source"])
        before = harness.snapshot()
        response = self._skip(checkpoint)
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(["missing_entries"], [f["code"] for f in response.json()["detail"]["findings"]])
        self.assertEqual(before, harness.snapshot())
        self.assertFalse((harness.root / books.JOURNAL).exists())

    def test_issue_3398_allows_cjk_devanagari_ordinals_and_micro_sign_through_skip_route(self):
        allowed_cases = (
            ("zh_fullstop_and_fullwidth_comma", "她推开木门，走了进去。"),
            ("zh_ideographic_comma", "她推开木门、走了进去。"),
            ("zh_with_one_and_cjk_punct", "他一走开，大家就笑了。"),
            ("zh_doubled_one_prose", "他一一检查了行李。"),
            ("zh_sentence_initial_one", "雨停了，一切都安静了。"),
            ("zh_fullstop_then_one", "雨停了。一个人走了进来。"),
            ("zh_fullwidth_parens_prose", "她走了进去（安静）。"),
            ("zh_fullwidth_parens_digits", "她走了进去（2026）。"),
            ("ja_kanji_hiragana_comma_stop", "彼女は扉を開けて、中に入った。"),
            ("ja_katakana_hiragana_kanji", "カメラを持って外に出た。"),
            ("ja_nfd_voiced_kana", unicodedata.normalize("NFD", "彼女は扉を開けて、中に入った。")),
            ("zh_indented_paragraphs", "她推开木门，走了进去。\n\u3000\u3000屋里很安静。"),
            ("ja_indented_paragraphs", "彼女は扉を開けた。\n\u3000中に入った。"),
            ("ja_long_vowel_mark", "彼はコーヒーを飲んで、ドアー、窓を閉めた。"),
            ("ja_nfd_long_vowel_mark", unicodedata.normalize("NFD", "彼はビールを飲んだ。")),
            ("ja_iteration_mark", "人々は時々、空を見上げた。"),
            ("ja_iteration_mark_after_one", "彼は笑った。一々気にするな。"),
            ("zh_one_after_ellipsis", "他愣住了……一切都安静了。"),
            ("zh_one_before_ellipsis", "这是第一……她笑了。"),
            ("ja_long_vowel_before_parens", "彼はコーヒー（2026）を飲んだ。"),
            ("zh_space_before_stop", "她推开木门 。她走了进去 。"),
            ("zh_stacked_marks", "门开了！？她走了进去！！！"),
            ("zh_double_excl", "她惊呆了！！"),
            ("zh_quest_excl", "真的吗？！"),
            ("zh_stop_inside_parens", "她走了进去（屋里很安静。）。"),
            ("zh_nl_cjk_inside_parens", "她走了进去（\n屋里很安静。）"),
            ("zh_comma_after_closed_parens", "她走了进去（屋里很安静。），然后坐下。"),
            ("zh_stop_then_paren_digits", "她走了进去。（2026）"),
            ("zh_leading_paren_digits", "（2026）她走了进去。"),
            ("zh_newline_leading_paren_digits", "她走了进去。\n（2026）她笑了。"),
            ("zh_digit_list", "那年是1984、1985。"),
            ("hi_stacked_dandas", "वह दरवाजा खोलकर अंदर गई।।"),
            ("hi_danda", "वह दरवाजा खोलकर अंदर गई।"),
            ("hi_double_danda", "वह दरवाजा खोलकर अंदर गई॥"),
            ("hi_with_spaced_latin_name", "मीरा ने देखा। Alice चली गई।"),
            ("es_feminine_ordinal", "La casa 1ª está allí."),
            ("pt_masculine_ordinal", "O 2º andar estava vazio."),
            ("es_dotted_ordinal", "La 1.ª casa estaba vacía."),
            ("es_abbreviation_ordinal", "El n.º 4 estaba cerrado."),
            ("pt_dona_ordinal", "Dª Maria chegou."),
            ("es_sra_dotted_ordinal", "La Sr.ª López llegó."),
            ("es_num_accented_ordinal", "El núm.º 4 estaba cerrado."),
            ("es_num_nfd_ordinal", "El nu\u0301m.º 4 estaba cerrado."),
            ("micro_sign_unit", "Mide 5 µm de ancho."),
            ("micro_sign_attached", "A 5µm filter kept the dust out."),
            ("micro_sign_liter_mol_sv", "The sample held 5 µL, 3 µmol, and 2 µSv."),
            ("micro_sign_digit_required_units", "The circuit drew 5 µA at 2 µbar for 3 µmin."),
        )
        for label, source in allowed_cases:
            with self.subTest(case=label, source=source):
                self.assertTrue(ruijerd_skip_source_check._is_unmarked_skip_source(source), source)
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()
        # Edges of the context rules, checked on the classifier itself.
        for label, source in (
            ("micro_unit_first_after_digit", "2\u00b5A was drawn."),
            ("micro_unit_first_in_text", "\u00b5m is a small unit"),
            ("micro_unit_after_one_letter_word", "Nia read a \u00b5m scale."),
            ("double_one_first_ascii_stop", "一一对应."),
            ("micro_unit_last", "Nia read 5 \u00b5m"),
            ("year_line_one_space", "（2026） 她走了,"),
            ("paren_comma_after_digit", "她走了。1（，她笑了。"),
            ("paren_stop_after_stop", "她走了。.（。她笑了。"),
            ("micro_and_ordinal_lines", "\u00b5m is small.\nBring the rope\nnúm.\u00ba 1"),
            ("ordinal_abbreviation_first", "núm.\u00ba 1 is on the door"),
            ("double_one_first", "一一对应。她笑了。"),
            ("one_before_comma", "她数到一，又走了。"),
            ("one_second_last", "她走了。一人"),
            ("paren_before_letter_after_digit", "她在2026（那年）走了。"),
            ("year_line_two_spaces", "（2026）\u3000 她走了。"),
            ("iteration_before_paren", "人々（7）は笑った。"),
            ("one_second_first", "她一"),
            ("one_repeated_then_one", "一一她一人"),
            ("ordinal_after_new_line_abbrev", "Vive no núm.\u00ba 1"),
            ("ellipsis_only", "…"),
        ):
            with self.subTest(case=label, source=source):
                self.assertTrue(ruijerd_skip_source_check._is_unmarked_skip_source(source), source)

    def test_issue_3398_still_refuses_quoted_cjk_devanagari_and_greek_mu_in_latin(self):
        # Genuine paired quotes never collapse to a single NARRATOR row via unmarked Skip.
        for label, source in (
            ("zh_corner_quotes", "她推开木门，说「进来吧」。"),
            ("zh_curly_quotes", "她推开木门，说“进来吧”。"),
            ("ja_corner_quotes", "彼女は「入ります」と言った。"),
            ("hi_curly_quotes", "उसने कहा “अंदर आओ।”"),
        ):
            with self.subTest(case=label, source=source):
                self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(source), source)
                harness, path, checkpoint = self._failed_segment(source)
                response = self._skip(checkpoint)
                if response.status_code == 200:
                    saved = json.loads(path.read_bytes())
                    self.assertIn("SPOKEN", [row["type"] for row in saved["segmented"]])
                else:
                    self.assertEqual(422, response.status_code, response.text)
                self.doCleanups()

        refused_cases = (
            ("zh_single_quotes", "她推开木门，说'进来吧'。"),
            ("ja_single_curly_quotes", "彼女は‘入ります’と言った。"),
            ("hi_single_curly_quotes", "उसने कहा ‘अंदर आओ।’"),
            ("greek_mu_in_latin_unit", "Mide 5 \u03bcm de ancho."),
            ("danda_wrapping_latin_speech", "Nia called \u0964Bring the rope.\u0964 The rain fell."),
            ("danda_spaced_in_latin_speech", "Nia called \u0964 Bring the rope. \u0964 The rain fell."),
            ("danda_wrapping_latin_with_hindi_tail", "Nia called \u0964Bring the rope.\u0964 मीरा ने देखा।"),
            ("danda_spaced_wrapping_latin_after_hindi", "मीरा ने देखा। Nia called \u0964 Bring the rope. \u0964 The rain fell."),
            ("double_danda_spaced_wrapping_latin_after_hindi", "मीरा ने देखा। Nia called \u0965 Bring the rope. \u0965 The rain fell."),
            ("danda_newline_isolated_after_hindi", "मीरा ने देखा।\n\u0964 Bring the rope.\n\u0964"),
            ("ideographic_comma_wrapping_latin", "Nia called\u3001Bring the rope\u3001and left."),
            ("ideographic_comma_spaced_in_latin", "Nia called \u3001 Bring the rope. \u3001 The rain fell."),
            ("ideographic_stop_spaced_in_latin", "Nia called \u3002 Bring the rope. \u3002 The rain fell."),
            ("ideographic_comma_wrapping_latin_with_cjk_tail", "Nia called\u3001Bring the rope\u3001她走了进去。"),
            ("cjk_comma_spaced_wrapping_latin_after_cjk", "她走了进去。 Nia called \u3001 Bring the rope. \u3001 The rain fell."),
            ("cjk_stop_spaced_wrapping_latin_after_cjk", "她走了进去。 Nia called \u3002 Bring the rope. \u3002 The rain fell."),
            ("cjk_fw_comma_spaced_wrapping_latin_after_cjk", "她走了进去。 Nia called \uff0c Bring the rope. \uff0c The rain fell."),
            ("cjk_fw_excl_spaced_wrapping_latin_after_cjk", "她走了进去。 Nia called \uff01 Bring the rope. \uff01 The rain fell."),
            ("cjk_fw_colon_spaced_wrapping_latin_after_cjk", "她走了进去。 Nia called \uff1a Bring the rope. \uff1a The rain fell."),
            ("cjk_fw_parens_wrapping_latin_after_cjk", "她走了进去。 Nia called \uff08Bring the rope.\uff09 The rain fell."),
            ("cjk_fw_parens_digits_wrapping_latin_after_cjk", "她走了进去。 Nia called \uff08 1 Bring the rope 2 \uff09 The rain fell."),
            ("cjk_fw_parens_comma_wrapping_latin", "她走了进去\uff08,Bring the rope,\uff08她笑了。"),
            ("cjk_fw_parens_excl_wrapping_latin", "她走了进去\uff08! Bring the rope ! \uff08她笑了。"),
            ("cjk_fw_parens_dot_wrapping_latin", "她走了进去\uff08. Bring the rope. \uff08她笑了。"),
            ("cjk_fw_parens_ascii_paren_wrapping_latin", "她走了进去\uff08(Bring the rope)\uff08她笑了。"),
            ("cjk_fw_parens_digit_wrapping_latin_after_cjk", "她走了进去\uff081 Bring the rope 2\uff08她笑了。"),
            ("cjk_fw_parens_digits_after_latin", "她走了进去。 Nia\uff082026\uff09"),
            ("cjk_fw_parens_unclosed_after_latin", "她走了进去。 Nia\uff08"),
            ("cjk_fw_parens_nl_open_open", "她走了进去\uff08\nBring the rope.\n\uff08她笑了。"),
            ("cjk_fw_parens_nl_open_close", "她走了进去\uff08\nBring the rope.\n\uff09她笑了。"),
            ("cjk_fw_parens_nl_close_close", "她走了进去\uff09\nBring the rope.\n\uff09她笑了。"),
            ("cjk_fw_parens_empty_nl", "她走了进去\uff08\uff09\nBring the rope.\n\uff08\uff09她笑了。"),
            ("cjk_fw_parens_orphan_leading_close", "\uff09她走了进去。"),
            ("cjk_fw_parens_orphan_nl_close", "她走了进去。\n\uff09她笑了。"),
            ("cjk_fw_parens_unclosed_eof", "她走了进去\uff08"),
            ("cjk_fw_parens_unclosed_nl_latin", "她走了进去\uff08\nBring the rope."),
            ("cjk_non_joining_ascii_bridge", "她说\u3002,.\u3001快走开\u3002,.\u3001他走了\u3002"),
            ("cjk_comma_glued_before_latin_word", "她走了进去\uff0cBring the rope."),
            ("cjk_one_spaced_dash", "他说 \u4e00 走开了。"),
            ("cjk_comma_newline_isolated_after_cjk", "她走了进去。\n\u3001 Bring the rope.\n\u3001"),
            ("cjk_comma_digit_wrapped_latin_after_cjk", "她走了进去。 1 \u3001 Bring the rope 2 \u3001"),
            ("ideographic_space_in_latin", "Nia called \u3000 Bring the rope."),
            ("cjk_comma_ideographic_spaced_latin", "她走了进去。 Nia called\u3000\u3001\u3000Bring the rope.\u3000\u3001"),
            ("cjk_stacked_marks_wrapping_latin", "她走了进去。 Nia called \u3002\u3001 Bring the rope. \u3002\u3001"),
            ("cjk_mark_spaced_after_stop", "她走了进去。 \uff01 Bring the rope."),
            ("cjk_comma_joined_to_stop", "她说\u3001快走开。\u3001他走了。"),
            ("cjk_one_ideographic_spaced_dash", "他说\u3000\u4e00\u3000走开了。"),
            ("long_vowel_mark_as_dash", "彼女は言った。\u30fc走れ。\u30fc"),
            ("long_vowel_mark_after_hiragana", "彼女は言った\u30fc走れ\u30fcと。"),
            ("long_vowel_mark_in_latin", "Nia called \u30fcBring the rope.\u30fc"),
            ("long_vowel_mark_joins_scripts", "ドア\u30fcNia waited."),
            ("iteration_mark_as_opener", "她走了进去。\u3005走开。\u3005"),
            ("fullwidth_comma_wrapping_latin", "Nia called \uff0cBring the rope.\uff0c The rain fell."),
            ("fullwidth_comma_spaced_in_latin", "Nia called \uff0c Bring the rope. \uff0c The rain fell."),
            ("ordinal_wrapping_latin_speech", "Nia called \u00aaBring the rope.\u00aa The rain fell."),
            ("ordinal_after_full_latin_word_wrapping", "Nia called\u00aa Bring the rope\u00aa"),
            ("ordinal_after_dotted_full_latin_word_wrapping", "Nia called.\u00aa Bring the rope.\u00aa"),
            ("ordinal_after_nfd_accented_word_wrapping", "Nia llamo\u0301n\u00aa Bring the rope\u00aa"),
            ("ordinal_glued_before_latin_word", "Nia called\u00baBring the rope\u00baand left."),
            ("ordinal_at_index_zero_trailing_digit", "\u00aa Nia waited 1"),
            ("ordinal_at_index_zero_plain", "\u00aa Nia waited."),
            ("ordinal_after_leading_dot_trailing_digit", ".\u00aa Nia waited 1"),
            ("ordinal_after_cjk_letter", "她\u00aa走了。 Nia waited."),
            ("ordinal_after_cjk_dot_and_latin_prefix", "她n\u00aa走了。 Nia waited."),
            ("ordinal_after_devanagari_digit", "मीरा ने देखा। Alice \u0967\u00aa"),
            ("ordinal_after_fullwidth_digit", "她走了进去。 Alice \uff11\u00aa"),
            ("ordinal_without_latin_word", "1\u00aa."),
            ("micro_wrapping_latin_capitalized", "Nia called \u00b5Bring the rope\u00b5"),
            ("micro_wrapping_latin_lowercase", "Nia called \u00b5wait here. \u00b5then left."),
            ("micro_wrapping_latin_short_cap", "Nia called \u00b5Go. \u00b5He ran."),
            ("micro_nfd_abrelo", "Nia called \u00b5a\u0301brelo.\u00b5a\u0301brelo."),
            ("micro_nfd_arbol", "Nia called \u00b5a\u0301rbol \u00b5a\u0301rbol."),
            ("micro_nfd_alvaro", "Nia called \u00b5A\u0301lvaro. \u00b5n\u0303o."),
            ("micro_nfd_si_letter_prefix", "Nia called \u00b5s\u0301wiat. \u00b5s\u0301wiat."),
            ("micro_unit_a_word", "Nia called \u00b5a boy came. \u00b5a dog ran."),
            ("micro_unit_A_without_digit", "Nia called \u00b5A man came. \u00b5A woman left."),
            ("micro_unit_bar_min_without_digit", "Nia called \u00b5bar the door. \u00b5min later he left."),
            ("micro_unit_A_after_devanagari_digit", "मीरा ने देखा। Alice \u0967 \u00b5A"),
            ("micro_unit_A_after_fullwidth_digit", "她走了进去。 Alice \uff11 \u00b5A"),
            ("micro_unit_A_after_devanagari_digit_latin", "It drew \u096b \u00b5A today."),
            ("micro_glued_after_latin_word", "Nia called\u00b5m Bring the rope\u00b5m."),
            ("micro_glued_after_nfd_latin_word", "Nia llamo\u0301\u00b5m Bring the rope."),
            ("micro_after_cjk_letter", "她\u00b5m走了。 Nia waited."),
        )
        for label, source in refused_cases:
            with self.subTest(case=label, source=source):
                self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(source), source)
                self._assert_refused_unchanged(source)
                self.doCleanups()
        # Pin ordinal helper boundaries directly (M35, M36) independent of the script-run check.
        self.assertFalse(ruijerd_skip_source_check._is_skip_ordinal_in_context("\u00aa 1", 0))
        self.assertFalse(ruijerd_skip_source_check._is_skip_ordinal_in_context(".\u00aa 1", 1))
        self.assertFalse(ruijerd_skip_source_check._is_skip_ordinal_in_context("她\u00aa", 1))
        self.assertFalse(ruijerd_skip_source_check._is_skip_ordinal_in_context("她n\u00aa", 2))
        # Edges of the context rules, checked on the classifier itself.
        for label, source in (
            ("micro_unit_first_digit_last", "\u00b5A reads 2"),
            ("stop_first_then_one", "。一人走了"),
            ("close_paren_after_ascii_first", ".）一人走了"),
            ("close_paren_first_iteration", "）々ー"),
            ("cjk_fw_parens_cr_open_open", "她走了进去\uff08\rBring the rope.\r\uff08她笑了。"),
            ("cjk_fw_parens_unclosed_with_digits", "她走了进去\uff082026"),
            ("open_paren_line_latin", "（\nBring the rope.\n1 "),
            ("one_between_stops", "她一。一"),
            ("year_last_line", "她走了॥\n（2026）"),
            ("ordinal_glued_last", "Nia saw m\u00aaa"),
            ("ordinal_after_new_line", "Nia read m\n\u00aa today."),
            ("micro_last", "Nia read 5 \u00b5"),
            ("micro_after_first_letter", "a\u00b5m is wrong."),
            ("mark_before_micro_unit", "她走了。\u00b5m 她笑了。"),
            ("stop_first_before_one", ".一她走了。"),
            ("one_before_spaced_stop", "她一 .走了。"),
            ("one_pair_last_after_space", "她走了 一一"),
            ("empty_parens_after_digit", "她走了。2（）她笑了。"),
            ("open_paren_last_after_line", "她走了。\n（"),
            ("spaced_close_paren", "她走了。 ）她笑了。"),
            ("close_paren_digit_on_new_line", "她走了。\n）2她笑了。"),
            ("comma_first", "，她走了。"),
            ("stop_first", "。她走了。"),
            ("close_paren_line_before_latin", "她走了。\n）\u3000Nia left."),
            ("digits_paren_after_ascii", "!\u3000（7） 她走了。"),
            ("syllabics_final_141e", "ᐊᓪᓚ ᐞᐊᓪᓚᐞ"),
            ("danda_in_cjk", "她走了।她笑了।"),
            ("paren_iteration_only", "（々ー"),
            ("non_joining_marks", "她走了。，。她笑了。"),
            ("one_iteration_one", "一々一"),
            ("one_letter_one_stop", "一她一."),
            ("ordinal_abbreviation_glued", "It drewnúm.\u00ba: today"),
            ("micro_before_ascii_letterless", "Nia ran. .\u00b5 Nia left."),
            ("syllabics_final_142a", "ᐊᓪᓚ ᐪᐊᓪᓚᐪ"),
            ("close_paren_line_end_space", "她走了\n）\u3000"),
            ("year_line_ends", "她走了\n）"),
        ):
            with self.subTest(case=label, source=source):
                self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(source), source)

    def test_issue_3397_refuses_same_script_look_alike_letters_through_skip_route(self):
        refused_cases = (
            ("latin_dental_click_u01c0", "Nia called \u01c0Bring the rope.\u01c0"),
            ("latin_lateral_click_u01c1", "Nia called \u01c1Bring the rope.\u01c1"),
            ("latin_retroflex_click_u01c3", "Nia called \u01c3Bring the rope.\u01c3"),
            ("latin_epigraphic_sideways_i", "Nia called \ua7f7Bring the rope.\ua7f7"),
            ("duployan_two_different_affixes_in_duployan", "\U0001bc00\U0001bc01 \U0001bc70\U0001bc02\U0001bc03\U0001bc71"),
            ("duployan_same_affix_in_duployan", "\U0001bc00\U0001bc01 \U0001bc70\U0001bc02\U0001bc03\U0001bc70"),
            ("duployan_two_different_affixes_in_latin", "Nia called \U0001bc80\U0001bc82 Bring the rope \U0001bc80\U0001bc82"),
            ("duployan_plain_shorthand_letters", "\U0001bc00\U0001bc01 \U0001bc02\U0001bc03."),
            ("cjk_one_dash_ascii_punct", "他说,一走开了.一"),
            ("cjk_one_dash_ascii_colon_space", "他说: 一走开了."),
            ("cjk_one_dash_ascii_trailing", "他说,走开了一."),
            ("cjk_one_dash_line_space", "他说。\n一 走开了。"),
            ("cjk_one_dash_trailing_after_fullstop", "他说，一走开了。一"),
            ("cjk_doubled_one_spaced_dash", "他说 一一 走开了。"),
            ("cjk_doubled_one_ascii_punct", "他说,一一走开了."),
            ("cjk_doubled_one_line_space", "他说。\n一一 走开了。"),
            ("sharada_headstroke", "\U00011183\U00011184 \U000111dc\U00011185\U00011186\U000111dc"),
            ("nandinagari_headstroke", "\U000119a0\U000119a1 \U000119e3\U000119a2\U000119a3\U000119e3"),
            ("devanagari_headstroke", "मीरा\ua8fbने देखा।"),
        )
        for label, source in refused_cases:
            with self.subTest(case=label, source=source):
                self.assertFalse(ruijerd_skip_source_check._is_unmarked_skip_source(source), source)
                self._assert_refused_unchanged(source)
                self.doCleanups()
        # Pin the structural " AFFIX " role guard independently of the Duployan script check (M26).
        self.assertTrue(ruijerd_skip_source_check._is_excluded_skip_letter("\U0001bc70", "Lo", unicodedata.name("\U0001bc70")))


if __name__ == "__main__":
    unittest.main()
