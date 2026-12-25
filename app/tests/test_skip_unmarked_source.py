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


def _validate_fsync_fd(fd):
    os.fstat(fd)


class UnmarkedSkipAllowAndLookAlikeTests(depth._FailedSegment, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._class_stack = contextlib.ExitStack()
        app_version = review_startup.get_app_version()
        cls._class_stack.enter_context(
            patch.object(review_startup, "get_app_version", return_value=app_version)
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
            ("zh_sentence_initial_one", "雨停了，一切都安静了。"),
            ("zh_fullstop_then_one", "雨停了。一个人走了进来。"),
            ("ja_kanji_hiragana_comma_stop", "彼女は扉を開けて、中に入った。"),
            ("ja_katakana_hiragana_kanji", "カメラを持って外に出た。"),
            ("ja_nfd_voiced_kana", unicodedata.normalize("NFD", "彼女は扉を開けて、中に入った。")),
            ("hi_danda", "वह दरवाजा खोलकर अंदर गई।"),
            ("hi_double_danda", "वह दरवाजा खोलकर अंदर गई॥"),
            ("es_feminine_ordinal", "La casa 1ª está allí."),
            ("pt_masculine_ordinal", "O 2º andar estava vazio."),
            ("es_dotted_ordinal", "La 1.ª casa estaba vacía."),
            ("es_abbreviation_ordinal", "El n.º 4 estaba cerrado."),
            ("micro_sign_unit", "Mide 5 µm de ancho."),
            ("micro_sign_attached", "A 5µm filter kept the dust out."),
        )
        for label, source in allowed_cases:
            with self.subTest(case=label, source=source):
                self.assertTrue(script._is_unmarked_skip_source(source), source)
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()

    def test_issue_3398_still_refuses_quoted_cjk_devanagari_and_greek_mu_in_latin(self):
        # Genuine paired quotes never collapse to a single NARRATOR row via unmarked Skip.
        for label, source in (
            ("zh_corner_quotes", "她推开木门，说「进来吧」。"),
            ("zh_curly_quotes", "她推开木门，说“进来吧”。"),
            ("ja_corner_quotes", "彼女は「入ります」と言った。"),
            ("hi_curly_quotes", "उसने कहा “अंदर आओ।”"),
        ):
            with self.subTest(case=label, source=source):
                self.assertFalse(script._is_unmarked_skip_source(source), source)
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
            ("ideographic_comma_wrapping_latin", "Nia called\u3001Bring the rope\u3001and left."),
            ("ideographic_comma_spaced_in_latin", "Nia called \u3001 Bring the rope. \u3001 The rain fell."),
            ("ideographic_stop_spaced_in_latin", "Nia called \u3002 Bring the rope. \u3002 The rain fell."),
            ("ideographic_comma_wrapping_latin_with_cjk_tail", "Nia called\u3001Bring the rope\u3001她走了进去。"),
            ("fullwidth_comma_wrapping_latin", "Nia called \uff0cBring the rope.\uff0c The rain fell."),
            ("fullwidth_comma_spaced_in_latin", "Nia called \uff0c Bring the rope. \uff0c The rain fell."),
            ("ordinal_wrapping_latin_speech", "Nia called \u00aaBring the rope.\u00aa The rain fell."),
            ("ordinal_glued_before_latin_word", "Nia called\u00baBring the rope\u00baand left."),
            ("ordinal_without_latin_word", "1\u00aa."),
        )
        for label, source in refused_cases:
            with self.subTest(case=label, source=source):
                self.assertFalse(script._is_unmarked_skip_source(source), source)
                self._assert_refused_unchanged(source)
                self.doCleanups()

    def test_issue_3397_refuses_same_script_look_alike_letters_through_skip_route(self):
        refused_cases = (
            ("latin_dental_click_u01c0", "Nia called \u01c0Bring the rope.\u01c0"),
            ("latin_lateral_click_u01c1", "Nia called \u01c1Bring the rope.\u01c1"),
            ("latin_retroflex_click_u01c3", "Nia called \u01c3Bring the rope.\u01c3"),
            ("latin_epigraphic_sideways_i", "Nia called \ua7f7Bring the rope.\ua7f7"),
            ("duployan_two_different_affixes_in_duployan", "\U0001bc00\U0001bc01 \U0001bc70\U0001bc02\U0001bc03\U0001bc71"),
            ("duployan_same_affix_in_duployan", "\U0001bc00\U0001bc01 \U0001bc70\U0001bc02\U0001bc03\U0001bc70"),
            ("duployan_two_different_affixes_in_latin", "Nia called \U0001bc80\U0001bc82 Bring the rope \U0001bc80\U0001bc82"),
            ("cjk_one_dash_ascii_punct", "他说,一走开了.一"),
            ("cjk_one_dash_ascii_colon_space", "他说: 一走开了."),
            ("cjk_one_dash_ascii_trailing", "他说,走开了一."),
            ("cjk_one_dash_line_space", "他说。\n一 走开了。"),
            ("cjk_one_dash_trailing_after_fullstop", "他说，一走开了。一"),
            ("sharada_headstroke", "\U00011183\U00011184 \U000111dc\U00011185\U00011186\U000111dc"),
            ("nandinagari_headstroke", "\U000119a0\U000119a1 \U000119e3\U000119a2\U000119a3\U000119e3"),
            ("devanagari_headstroke", "मीरा\ua8fbने देखा।"),
        )
        for label, source in refused_cases:
            with self.subTest(case=label, source=source):
                self.assertFalse(script._is_unmarked_skip_source(source), source)
                self._assert_refused_unchanged(source)
                self.doCleanups()


if __name__ == "__main__":
    unittest.main()
