"""Tests for the pre-TTS speech normaliser.

This exists because of a measured defect, not a theory: a 349-character table
of contents separated by U+2022 bullets produced 24.2 seconds of audio at
normal level that whisper transcribed as "* * * * * * * *" - Qwen3-TTS
vocalising instead of reading. It would have shipped, because nothing in this
project inspects generated audio.

The risk in fixing it is over-reach. This function runs on EVERY line of every
book, so a rule that mangles ordinary prose is far worse than the bug it fixes.
Most of these tests therefore check that normal text is left alone.
"""
import os
import re
import sys
import time
import unittest

from hypothesis import example, given, strategies as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests import hypothesis_profile  # noqa: F401 - installs the bounded CI profile
from tts import normalize_for_speech
from speech_policy import is_sentence_terminated
from speech_text import (SAVED_SPEECH_READINGS, SPEECH_BEFORE_4343, SPEECH_BEFORE_TCI3, get_speech_normalization,
                         get_speech_preparation, get_speech_risks)


class TestStructuralMarks(unittest.TestCase):
    """Bullets separate items; they must become breaks, not words."""

    def test_the_measured_defect(self):
        text = ("Contents. • Cover. • Insert. • Title Page. • Copyright. "
                "• Prologue The Blue Compass.")
        out = normalize_for_speech(text)
        self.assertNotIn("•", out)
        self.assertIn("Contents.", out)
        self.assertIn("Cover.", out)
        # The items must stay separated, not run into one another.
        self.assertIn("Cover. Insert.", out)

    def test_bullet_becomes_a_break_not_a_word(self):
        out = normalize_for_speech("Apples • Oranges")
        self.assertNotIn("bullet", out.lower())
        self.assertIn("Apples.", out)

    def test_all_structural_marks_removed(self):
        for mark in "•·▪◦‣∙■□◆●▲─━―*_~":
            out = normalize_for_speech(f"before {mark} after")
            self.assertNotIn(mark, out, f"{mark!r} survived")

    def test_runs_of_marks_collapse(self):
        # "■■■" is one scene break, not three sentence ends.
        self.assertEqual(normalize_for_speech("one ■■■ two"), "one. two.")

    def test_inline_asterisks_and_underscores_are_not_scene_breaks(self):
        for text in ("Use snake_case.", "The expression is A*B.",
                     "Use snake__case and A***B.", "He said _hello_ softly.",
                     "The name is 名_前."):
            with self.subTest(text=text):
                result = get_speech_normalization(text)
                self.assertEqual(text, result["text"])
                self.assertNotIn("structural_break", [
                    change["type"] for change in result["transformations"]])
                self.assertEqual(text, normalize_for_speech(result["text"]))

    def test_standalone_asterisk_and_underscore_scene_breaks_still_work(self):
        for marker in ("***", "___", "*_*", "* * *"):
            with self.subTest(marker=marker):
                self.assertEqual("One. Two.", normalize_for_speech(f"One {marker} Two"))
                self.assertEqual("one. two.", normalize_for_speech(f"one. {marker} two"))
                # The sentence runs on, so the marks hide a name or point to a note (#3794).
                self.assertEqual("one two.", normalize_for_speech(f"one {marker} two"))


class TestSpokenSymbols(unittest.TestCase):
    """Some symbols are words the writer expects read aloud."""

    def test_copyright_sign_is_spoken(self):
        self.assertIn("copyright", normalize_for_speech("© 2016 Holloway").lower())

    def test_ampersand_is_spoken(self):
        self.assertIn("and", normalize_for_speech("Tom & Jerry"))

    def test_already_spelled_word_is_not_doubled(self):
        # "Copyright © 2016" must not read "copyright copyright 2016".
        out = normalize_for_speech("Copyright © 2016 Holloway")
        self.assertEqual(out.lower().count("copyright"), 1)

    def test_copyright_symbol_does_not_erase_authored_repetition(self):
        text = "The heading says copyright copyright © 2016."
        self.assertEqual(
            "The heading says copyright copyright 2016.", normalize_for_speech(text))

    def test_redundant_copyright_symbol_is_recorded_as_a_drop(self):
        result = get_speech_normalization("COPYRIGHT © 2016.")
        self.assertEqual("COPYRIGHT 2016.", result["text"])
        self.assertEqual(
            [{"type": "dropped_redundant_symbol", "symbol": "©", "replacement": ""},
             {"type": "collapsed_spacing", "count": 1}],
            result["transformations"])

    def test_daggers_are_dropped_not_spoken(self):
        # A footnote dagger is a reference mark; reading it is nonsense.
        out = normalize_for_speech("a claim† here")
        self.assertNotIn("†", out)
        self.assertNotIn("dagger", out.lower())


class TestLeavesProseAlone(unittest.TestCase):
    """The function runs on every line; over-reach is worse than the bug."""

    def test_plain_sentence_is_unchanged(self):
        self.assertEqual(normalize_for_speech("Hello world."), "Hello world.")

    def test_authored_repetition_reaches_the_shared_tts_normalizer_intact(self):
        for text in ("She had had enough.", "It was very very emphatic.",
                     "No no no!", "He said GO go.", "はい はい。"):
            with self.subTest(text=text):
                expected = text
                self.assertEqual(expected, normalize_for_speech(text))
                self.assertNotIn("duplicate_spoken_word", [
                    change["type"] for change in get_speech_normalization(text)["transformations"]])

    def test_typographic_quotes_are_preserved(self):
        # 59,004 of the library's non-ASCII characters are U+2019 and the
        # model reads them correctly. Touching them would be pure risk.
        text = "She said “hello” and it’s fine."
        self.assertEqual(normalize_for_speech(text), text)

    def test_dialogue_with_dashes_survives(self):
        text = "Wait—what do you mean?"
        self.assertIn("Wait", normalize_for_speech(text))

    def test_ellipsis_is_preserved(self):
        self.assertIn("…", normalize_for_speech("I guess… maybe."))
        self.assertEqual("I thought…", normalize_for_speech("I thought…"))
        self.assertEqual('“I thought…”', normalize_for_speech('“I thought…”'))

    def test_a_decimal_point_without_a_zero_reaches_the_voice(self):
        """#3904: `.45 caliber` was read as `45 caliber`."""
        for text, spoken in (
                (".45 caliber", ".45 caliber."), (" .45 caliber", ".45 caliber."), (".45-caliber rounds.", ".45-caliber rounds."),
                (".45", ".45."), (".45 or .22?", ".45 or .22?"), ("Colt. .45 caliber, I think.", "Colt. .45 caliber, I think."),
                ("Rates: 1. .5 percent 2. .25 percent", "Rates: 1. .5 percent 2. .25 percent."),
                ("... .45 caliber", ".45 caliber."), ("He waited... .45 caliber.", "He waited. .45 caliber."),
                ("***\n.45 caliber", ".45 caliber."), ("one ■■■ .45 caliber", "one. .45 caliber."),
                (".٤٥ ملم", ".٤٥ ملم."), (".५ प्रतिशत", ".५ प्रतिशत.")):
            with self.subTest(text=text):
                self.assertEqual(spoken, normalize_for_speech(text))
                self.assertEqual(spoken, normalize_for_speech(spoken))

    def test_dots_that_are_no_decimal_point_are_still_removed(self):
        for text, spoken in (
                ("...45 men", "45 men."), ("..45 men", "45 men."), (". . . 45 men", "45 men."), (". . .45 men", "45 men."),
                (". 45 men", "45 men."), (". . 45 men", "45 men."), ("He waited...45 men.", "He waited. 45 men."),
                ("He waited. . .45 men.", "He waited. 45 men."), ("... and then", "and then."), ("...and then", "and then."),
                (".and then", "and then."), (".NET is old.", "NET is old."), ("*** ...45 men", "45 men."), ("...", "")):
            with self.subTest(text=text):
                self.assertEqual(spoken, normalize_for_speech(text))

    def test_other_numbers_with_a_point_stay_as_they_were(self):
        for text in ("0.45 caliber.", "-.5 degrees.", "“.45 caliber.”", "….45 caliber.", "．４５ caliber.", "Version 1.2.3."):
            with self.subTest(text=text):
                self.assertEqual(text, normalize_for_speech(text))

    def test_empty_and_none_are_safe(self):
        self.assertEqual(normalize_for_speech(""), "")
        self.assertEqual(normalize_for_speech(None), None)

    def test_symbol_only_text_does_not_become_a_bare_period(self):
        # A chunk that is nothing but marks has nothing to say.
        self.assertEqual(normalize_for_speech("• • •"), "")

    def test_terminal_punctuation_is_not_duplicated(self):
        self.assertEqual(normalize_for_speech("Done."), "Done.")
        self.assertFalse(normalize_for_speech("Done.").endswith(".."))


class TestTerminalBoundaryEvidence(unittest.TestCase):
    def test_authored_terminal_marks_survive_with_closing_marks_and_second_pass_is_clean(self):
        for text in ('Why?', 'Wait!', 'Really?!', 'Done.', 'はい。', '好的！', '继续？',
                     '"Okay?"', '“Wait!”', "‘Why?’", '«Pourquoi ?»',
                     '「はい。」', '『続けて？』', '(Okay!)', '[Continue?]',
                     '【继续！】', '（继续？）', '“[Really?!]”',
                     '« Pourquoi ? »', '« Pourquoi ?\u00a0»', '« Pourquoi ?\u202f»',
                     '(Okay. )', '[Continue? ]', '"Why? "'):
            with self.subTest(text=text):
                first = get_speech_normalization(text)
                self.assertEqual(text, first['text'])
                self.assertFalse(first['changed'])
                self.assertEqual([], first['transformations'])
                self.assertEqual(first, get_speech_normalization(first['text']))

    def test_marks_that_close_speech_in_one_language_and_open_it_in_another(self):
        """#3905: German, Danish and Swiss closing quotes were read as text, and a full stop was added."""
        for text in ('„Wirklich?“', '‚Wirklich?‘', '»Wirklich?«', '›Wirklich!‹', '‹Vraiment ?›', '„Er sagte: ‚Komm!‘“',
                     '»Ich gehe,«', '„Ich gehe …“', '„Wer sagt: ‚Ja‘?“', '„Ja.“ '):
            with self.subTest(text=text):
                result = get_speech_normalization(text)
                self.assertEqual(text.strip(), result['text'])
                self.assertFalse(any(change.get('appended_period') for change in result['transformations']))
        for text in ('„Ein Titel“', '‚Ja‘', '»Ein Titel«', '›Ja‹', '‹Oui›', '„Wer?“, fragte er'):
            with self.subTest(text=text):
                self.assertEqual(text + '.', normalize_for_speech(text))

    def test_a_damaged_line_that_ends_in_an_opening_mark_goes_by_its_words(self):
        """The mark itself is silent. What stands before it says whether a full stop is missing."""
        for text, spoken in (('Wait. “', 'Wait. “'), ('She said, “', 'She said, “'), ('Attends ! «', 'Attends ! «'),
                             ('Wait “', 'Wait “.'), ('Attends «', 'Attends «.'), ('Er rief „', 'Er rief „.')):
            with self.subTest(text=text):
                self.assertEqual(spoken, normalize_for_speech(text))

    def test_these_marks_do_not_change_how_a_book_is_cut_into_lines(self):
        """A line cut in another place would lose its finished audio. `is_sentence_terminated` decides that."""
        from orsted_chapter_headings import _is_structural_text
        for text in ('„Wirklich?“', '»Wirklich?«', '›Wirklich?‹'):
            with self.subTest(text=text):
                self.assertEqual((False, True), (is_sentence_terminated(text), _is_structural_text(text)))

    def test_whitespace_trim_reports_no_added_period_for_terminated_question(self):
        result = get_speech_normalization('  Why? \n')
        self.assertEqual('Why?', result['text'])
        self.assertEqual([{'type': 'collapsed_spacing', 'count': 1},
                          {'type': 'normalized_sentence_boundary',
                           'trimmed_characters': 3, 'appended_period': False}],
                         result['transformations'])
        self.assertEqual([], get_speech_normalization(result['text'])['transformations'])

    def test_existing_full_stop_is_retained_and_not_reported_as_new(self):
        result = get_speech_normalization(' Hello. ')
        self.assertEqual('Hello.', result['text'])
        self.assertEqual([{'type': 'normalized_sentence_boundary',
                          'trimmed_characters': 2, 'appended_period': False}],
                         result['transformations'])
        self.assertEqual([], get_speech_normalization(result['text'])['transformations'])
        for source, expected in [(' . Hello. ', 'Hello.'), (' ... ', ''), ('.', '')]:
            with self.subTest(source=source):
                self.assertEqual(expected, normalize_for_speech(source))

    def test_unterminated_prose_and_quoted_fragments_keep_existing_period_policy(self):
        for text in ('Plain prose', '"A title"', '“A fragment”',
                     '「Hello」', '「OK」', '【System Warning】', '『Skill Name』',
                     'She said 「Hello」', '"こんにちは"', '[こんにちは]',
                     '(こんにちは)', '「こんにちは」と彼は言った', '「」'):
            with self.subTest(text=text):
                result = get_speech_normalization(text)
                self.assertEqual(text + '.', result['text'])
                self.assertTrue(result['transformations'][-1]['appended_period'])
                self.assertEqual([], get_speech_normalization(result['text'])['transformations'])

    def test_japanese_closing_brackets_omit_ascii_period_for_cjk_dialogue(self):
        """#4343: Japanese light-novel dialogue omits ``。`` before ``」``/``』``/``】``."""
        for text in ('「失礼、噛みました」', '『失礼、噛みました』', '【警告】',
                     '「見出し」', '「これはOK」', '「レベルは10」', '大丈夫だよ」',
                     '太郎「Wait」', '「『了解』」', '「失礼、噛みました」\u3000',
                     '「ｶﾀｶﾅ」', '「𠮷」'):
            with self.subTest(text=text):
                result = get_speech_normalization(text)
                self.assertEqual(text, result['text'])
                self.assertFalse(result['changed'])
                self.assertEqual([], result['transformations'])
                self.assertEqual(result, get_speech_normalization(result['text']))
        trimmed = get_speech_normalization('「失礼、噛みました」  ')
        self.assertEqual('「失礼、噛みました」', trimmed['text'])
        self.assertFalse(any(change.get('appended_period') for change in trimmed['transformations']))
        # `is_sentence_terminated` stays unchanged so `project` line cuts do not shift.
        self.assertFalse(is_sentence_terminated('「失礼、噛みました」'))

    def test_paired_markdown_strikethrough_is_dropped_without_elongation_hint(self):
        """#4343: paired ``~~...~~`` drops struck text without adding an elongation cue."""
        from speech_policy import ELONGATION_HINT
        cases = (
            ('I ~~hate~~ love that.', 'I love that.'),
            ('~~deleted~~ kept.', 'kept.'),
            ('kept ~~deleted~~.', 'kept.'),
            ('kept ~~deleted~~', 'kept.'),
            ('Keep ~~first~~ and ~~second~~ here.', 'Keep and here.'),
            ('I ~~a~~ ~~b~~ love.', 'I love.'),
            ('I ~~a~~ ~~b~~.', 'I.'),
            ('~~a~~ ~~b~~ kept.', 'kept.'),
            ('~~hate~~', ''),
            ('~~a~~', ''),
            ('He said ~~nope~~, yes.', 'He said, yes.'),
            ('He waited ~~no, ran~~ home.', 'He waited home.'),
            ('「~~嘘~~ 本当だよ」', '「本当だよ」'),
            ('「~~嘘~~本当だよ」', '「本当だよ」'),
            ('~~a~b~~ done.', 'done.'),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                result = get_speech_normalization(source)
                self.assertEqual(expected, result['text'])
                self.assertTrue(result['changed'])
                cue_events = [c for c in result['transformations'] if c['type'] == 'delivery_cues']
                self.assertEqual([{'type': 'delivery_cues', 'hints': []}], cue_events)
                prepared = get_speech_preparation(source, 'Calm.')
                self.assertEqual(expected, prepared['text'])
                self.assertEqual('Calm.', prepared['instruct'])
                self.assertNotIn(ELONGATION_HINT, prepared['instruct'])
                self.assertEqual(expected, normalize_for_speech(source))
                self.assertEqual(expected, normalize_for_speech(expected))
        # Mixed strikethrough + genuine elongation still keeps the elongation hint.
        mixed = get_speech_preparation('I ~~hate~~ love that! And Yaaay~', 'Calm.')
        self.assertEqual('I love that! And Yaaay.', mixed['text'])
        self.assertIn(ELONGATION_HINT, mixed['instruct'])
        # Genuine wave dashes and paired elongations remain preserved.
        for source, expected, has_hint in (
            ('そ〜う', 'そ〜う.', False),
            ('〜hello〜', '〜hello〜.', False),
            ('あ~~', 'あ.', True),
            ('いや~~!', 'いや!', True),
            ('あ~~もう~~!', 'あもう!', True),
            ('No~~ Wait~~', 'No Wait.', True),
            ('Yaaay~~ Nooo~~', 'Yaaay Nooo.', True),
            ('Yaaay～', 'Yaaay.', True),
            ('～～hello～～', 'hello.', True),
            ('~~~not a fence~~~', 'not a fence.', True),
            ('I ~hate~ love that.', 'I hate love that.', True),
        ):
            with self.subTest(source=source):
                prepared = get_speech_preparation(source)
                self.assertEqual(expected, prepared['text'])
                if has_hint:
                    self.assertEqual(ELONGATION_HINT, prepared['instruct'])
                else:
                    self.assertIsNone(prepared['instruct'])

    def test_a_number_range_with_a_tilde_is_spoken_like_one_with_a_hyphen(self):
        """#4441: the voice said "35 days" for "3~5 days", in a drawn-out way."""
        for source, expected in (
            ('He waited 3~5 days.', 'He waited 3 to 5 days.'),
            ('Read pages 3～5 tonight.', 'Read pages 3 to 5 tonight.'),
            ('It costs $3~5.', 'It costs $3-5.'),
            ('It costs $3.50~4.50.', 'It costs 3 dollars and 50 cents to 4 dollars and 50 cents.'),
            ('约3.5～4.5小时。', '约3.5-4.5小时。'),
            ('需要 3~5 天。', '需要 3-5 天。'),
        ):
            with self.subTest(source=source):
                self.assertEqual({'text': expected, 'instruct': None}, get_speech_preparation(source))
                self.assertEqual(expected, normalize_for_speech(source.replace('~', '-').replace('～', '-')))
                self.assertEqual(expected, normalize_for_speech(expected))

    def test_the_minus_of_an_amount_of_money_is_kept(self):
        """#4526: the voice said "£ 500 million" for "£−500 million", without the sign."""
        for source, expected in (
            ('It lost £−500 million.', 'It lost £-500 million.'),
            ('A balance of $−50.', 'A balance of $-50.'),
            ('A balance of US$−50.', 'A balance of US$-50.'),
            ('€−3.50 and ¥−1,000.', '€-3.50 and ¥-1,000.'),
            ('₩−.5 a share.', '₩-.5 a share.'),
        ):
            with self.subTest(source=source):
                result = get_speech_normalization(source)
                self.assertEqual(expected, result['text'])
                self.assertEqual([{'type': 'normalized_minus_sign'}], result['transformations'])
                self.assertEqual(expected, normalize_for_speech(source.replace('−', '-')))
        # A minus that is not on an amount of money keeps its former reading.
        for source, expected in (('5 − 3', '5 3.'), ('£−abc', '£ abc.'), ('x−5', 'x 5.'), ('x =−5', 'x 5.')):
            with self.subTest(source=source):
                result = get_speech_normalization(source)
                self.assertEqual(expected, result['text'])
                self.assertNotIn({'type': 'normalized_minus_sign'}, result['transformations'])

    @given(sign=st.characters(categories=['Sc']), amount=st.decimals(0, 10**9, places=2),
           after=st.sampled_from(('', ' million', ' left.', '。')))
    @example(sign='£', amount=500, after=' million')
    @example(sign='$', amount=50, after='')
    def test_a_minus_after_any_currency_sign_reads_like_a_hyphen(self, sign, amount, after):
        text = f'It is {sign}−{amount}{after}'
        self.assertEqual(normalize_for_speech(text.replace('−', '-')), normalize_for_speech(text))
        self.assertIn(f'{sign}-{amount}', normalize_for_speech(text))

    def test_older_readings_keep_the_words_of_saved_takes(self):
        """Publication and the read-along export find an older take by the words that it says."""
        for source, expected in (('He waited 3~5 days.', 'He waited 35 days.'),
                                 ('It lost £−500 million.', 'It lost £ 500 million.'),
                                 (f"It cost ${'1' * 19}.00.", f"It cost {'1' * 19} dollars.")):
            self.assertNotEqual(expected, get_speech_normalization(source)['text'])
            for reading in (*SAVED_SPEECH_READINGS, False):
                with self.subTest(source=source, reading=reading):
                    self.assertEqual(expected, get_speech_normalization(source, reading)['text'])

    # Keep the delivery cue beside a word so concatenation cannot make a tilde range.
    @given(text=st.lists(st.sampled_from((
        'He ~~ran~~ waited', ' 3-5 days', ' £-500', ' $4.50', '「はい、そうです', '」', '――☆――', '❤️', '1️⃣', '♪', 'Oh~',
        '−', '…', '.', '\n',
    )), max_size=8).map(''.join))
    @example(text='「はい、そうです」')
    @example(text='He ~~ran~~ waited.')
    @example(text='――☆――')
    def test_the_newest_older_reading_has_todays_rules_for_all_else(self, text):
        today = get_speech_normalization(text)
        self.assertEqual(today, get_speech_normalization(text, SPEECH_BEFORE_TCI3))
        self.assertEqual(today['risk_categories'], get_speech_normalization(text, SPEECH_BEFORE_4343)['risk_categories'])

    def test_trailing_comma_and_semicolon_remain_authored_continuations(self):
        for text in ('I will go,', 'said her father;', '“I will go,”',
                     '"said her father;"', 'Kitty has no discretion in her coughs,'):
            with self.subTest(text=text):
                result = get_speech_normalization(text)
                self.assertEqual(text, result['text'])
                self.assertFalse(result['changed'])
                self.assertEqual([], result['transformations'])
                self.assertEqual(result, get_speech_normalization(result['text']))

    def test_trailing_clause_separator_with_whitespace_is_trimmed_without_period(self):
        for source, expected in [('I will go,  ', 'I will go,'),
                                 ('said her father;\n', 'said her father;'),
                                 ('I will go,\r\n', 'I will go,'),
                                 ('said her father;\r\n', 'said her father;')]:
            with self.subTest(source=source):
                result = get_speech_normalization(source)
                self.assertEqual(expected, result['text'])
                self.assertFalse(any(change.get('appended_period')
                                     for change in result['transformations']))
                self.assertEqual([], get_speech_normalization(result['text'])['transformations'])

    def test_trailing_colon_remains_an_authored_continuation(self):
        for source, expected in (('Note:', 'Note:'),
                                 ('She answered:', 'She answered:'),
                                 ('“Read this:”', '“Read this:”'),
                                 ('“Read this:”  ', '“Read this:”'),
                                 ('No:  ', 'No:'),
                                 ('No:\r\n', 'No:')):
            with self.subTest(source=source):
                result = get_speech_normalization(source)
                self.assertEqual(expected, result['text'])
                self.assertFalse(any(change.get('appended_period')
                                     for change in result['transformations']))
                self.assertEqual([], get_speech_normalization(expected)['transformations'])
                self.assertEqual(expected, get_speech_preparation(source)['text'])

    def test_prepared_tts_input_preserves_measured_source_fragments(self):
        for source in ('Kitty has no discretion in her coughs,',
                       'said her father;',
                       'I do not cough for my own amusement,',
                       'Ay, so it is,',
                       'cried her mother,',
                       'The girls stared at their father. Mrs. Bennet said only,'):
            with self.subTest(source=source):
                prepared = get_speech_preparation(source, 'Quietly.')
                self.assertEqual(source, prepared['text'])
                self.assertEqual('Quietly.', prepared['instruct'])


class TestIdempotence(unittest.TestCase):
    """It sits at several entry points; double application must be harmless."""

    def test_applying_twice_changes_nothing(self):
        for text in ["Contents. • Cover. • Insert.", "Copyright © 2016",
                     "Tom & Jerry", "Plain prose here.", "one ■■■ two"]:
            once = normalize_for_speech(text)
            self.assertEqual(normalize_for_speech(once), once, repr(text))


class TestSpeechEvidence(unittest.TestCase):
    def test_identifiers_and_dates_are_preserved(self):
        for text in ("ISBN 978-1-4028-9462-6.", "Model RX-78-2.",
                     "Published on 12 August 2026."):
            self.assertEqual(text, normalize_for_speech(text))

    def test_result_reports_transformations_without_mutating_input(self):
        text = "Copyright © 2016 • ISBN 978-1-4028-9462-6"
        result = get_speech_normalization(text)
        self.assertEqual("Copyright © 2016 • ISBN 978-1-4028-9462-6", text)
        self.assertTrue(result["changed"])
        self.assertIn("identifier", result["risk_categories"])
        self.assertEqual(
            {"dropped_redundant_symbol", "structural_break",
             "collapsed_spacing", "normalized_sentence_boundary"},
            {item["type"] for item in result["transformations"]})

    def test_risk_classifier_is_selective(self):
        self.assertEqual([], get_speech_risks("She arrived on 12 August 2026."))
        self.assertEqual(["url"], get_speech_risks("Visit https://example.com/help"))
        self.assertIn("identifier", get_speech_risks("Reference AB-1234-Z"))
        self.assertIn("list_or_table", get_speech_risks("One • Two • Three"))
        self.assertIn(
            "list_or_table",
            get_speech_risks("Contents. Cover. Insert. Title Page. Copyright."))

    def test_classifier_covers_locked_empirical_identifier_and_url_probes(self):
        identifiers = (
            "Identifiers LCCN 2099000001 ISBN 9780000000001 (v. 1 pbk.).",
            "978-0-000-00000-1 (ebook).", "E3-20990101-ZZ-PC.",
            "Classification LCC PZ7.1.Z99 Te 2099 DDC Fic—dc23.",
        )
        urls = ("www.yenpress.com/booklink", "yenpress.com",
                "facebook.com/yenpress", "https//lccn.loc.gov/2099000001")
        for text in identifiers:
            self.assertIn("identifier", get_speech_risks(text), text)
        for text in urls:
            self.assertIn("url", get_speech_risks(text), text)

    def test_a_compact_identifier_is_found_from_any_start(self):
        for text in ("-ab-123", ".ab-123", "foo--ab-123", "ab-c--12", "a..b-123", "a-b--c-d--123", "éab-cde-12", "ab-cd-٣", "x-y z-12345",
                     "Kab-12", "ab-cd-e1é"):
            with self.subTest(text=text):
                self.assertEqual(["identifier"], get_speech_risks(text))
        for text in ("a-1", "ab--1234", "well-known", "1-234567", "ab-cd ٣", "abc-é12", "ab_cd-ef-é1", "12--ab-cd"):
            with self.subTest(text=text):
                self.assertEqual([], get_speech_risks(text))

    def test_the_time_for_a_long_identifier_does_not_grow_with_its_square(self):
        started = time.perf_counter()
        for text in ("a:" * 8000 + "!", "a:b::" * 8000):
            self.assertEqual([], get_speech_risks(text))
        self.assertLess(time.perf_counter() - started, 2)

    def test_url_search_does_not_retry_each_hyphen_or_dot(self):
        for unit in ("a1-", "a1.", "a1-b2.", "a1.-."):
            with self.subTest(unit=unit):
                text = unit * 8000 + "z"
                started = time.process_time()
                self.assertNotIn("url", get_speech_risks(text))
                self.assertLess(time.process_time() - started, 1)
                self.assertIn("url", get_speech_risks(text + ".org:80/help"))

    @example(text="a1-" * 500 + "z")
    @example(text="...example.org")
    @example(text="-example.org")
    @example(text="_example.org")
    @example(text="éa-b.net")
    @example(text="éabc.x.co")
    @example(text="a..b.org")
    @example(text="a..-.org")
    @given(text=st.lists(st.sampled_from((
        "Read ", "Dr. ", "e.g.", "v1.2.3", "name@", "http://", "https//", "www.", "site",
        "a1", "-", ".", "..", "é", "_", ".org", ".xn--p1ai", ":8080", "/a?b=1", "!",
    )), max_size=12).map("".join))
    def test_url_risk_agrees_with_the_original_search(self, text):
        # Keep the old search on short inputs only. The optional path cannot change the verdict.
        before = re.search(
            r"(?:https?://|https?//|www\.)\S+|\b(?:[a-z0-9-]+\.)+"
            r"(?:[a-z]{2,63}|xn--[a-z0-9-]+)(?![a-z0-9-])", text, re.IGNORECASE)
        self.assertEqual(bool(before), "url" in get_speech_risks(text))



class SpeechControlAndRiskTests(unittest.TestCase):
    def test_nonwhitespace_control_characters_never_reach_shared_tts_text(self):
        from speech_text import verbalize_symbols
        controls = [chr(code) for code in (*range(32), *range(127, 160))
                    if not chr(code).isspace()]
        for control in controls:
            with self.subTest(control=repr(control)):
                result = get_speech_normalization('Alpha' + control + 'Beta.')
                self.assertEqual('Alpha Beta.', result['text'])
                self.assertEqual(result['text'], normalize_for_speech('Alpha' + control + 'Beta.'))
                drop = next(change for change in result['transformations']
                            if change['type'] == 'dropped_unspeakable')
                self.assertEqual([control], drop['symbols'])
                self.assertEqual(1, drop['count'])
        text = 'A\tB\nC\rD'
        self.assertEqual((text, []), verbalize_symbols(text))

    def test_dotted_numbers_and_versions_are_not_urls_but_real_url_forms_remain_risks(self):
        for text in ('Release 1.2', 'v1.2.3', 'The ratio is 12.34.',
                     'Version 10.20.30.40', 'Values 1.2 and 3.4.'):
            with self.subTest(text=text):
                self.assertNotIn('url', get_speech_risks(text))
                self.assertEqual(text.rstrip('.') + '.', normalize_for_speech(text))
        for text in ('example.com', 'sub.example.org/help', 'www.example.com',
                     'https://127.0.0.1/help', 'https//example.net/help',
                     'example.xn--p1ai/path'):
            with self.subTest(text=text):
                self.assertIn('url', get_speech_risks(text))


class SpeechFormattingEvidenceTests(unittest.TestCase):
    def test_each_formatting_change_has_specific_evidence_and_second_pass_is_clean(self):
        cases = (('Wait... Now.', 'Wait. Now.', 'collapsed_periods'),
                 ('Two   words.', 'Two words.', 'collapsed_spacing'),
                 ('No final period', 'No final period.', 'normalized_sentence_boundary'),
                 ('  Trim edges.  ', 'Trim edges.', 'normalized_sentence_boundary'))
        for source, expected, kind in cases:
            with self.subTest(source=source):
                result = get_speech_normalization(source)
                self.assertEqual(expected, result['text'])
                self.assertTrue(result['changed'])
                self.assertIn(kind, [change['type'] for change in result['transformations']])
                repeated = get_speech_normalization(result['text'])
                self.assertFalse(repeated['changed'])
                self.assertEqual([], repeated['transformations'])
                self.assertEqual(expected, normalize_for_speech(source))
        clean = get_speech_normalization('Plain prose.')
        self.assertFalse(clean['changed'])
        self.assertEqual([], clean['transformations'])


class SpeechEvidenceRegressionTests(unittest.TestCase):
    def test_inline_emphasis_is_not_list_evidence_but_bullets_and_tables_are(self):
        for emphasized in ('*hello*', '_hello_', '**hello**', '__hello__', '***hello***', '*hello world*'):
            with self.subTest(emphasized=emphasized):
                text = f'She said {emphasized} and left.'
                self.assertNotIn('list_or_table', get_speech_risks(text))
                self.assertNotIn('list_or_table', get_speech_normalization(text)['risk_categories'])
        for text in ('• item one\n• item two', '* item one\n* item two', '_ item one\n_ item two', '| **Name** | Words |\n| Alice | Hello |'):
            with self.subTest(text=text):
                self.assertIn('list_or_table', get_speech_risks(text))

    def test_copyright_symbol_is_redundant_on_either_side_without_deleting_authored_words(self):
        for source, expected in [('© Copyright.', 'Copyright.'), ('©copyright 2026.', 'copyright 2026.'),
                                 ('Copyright © 2026.', 'Copyright 2026.'), ('© 2026.', 'copyright 2026.'),
                                 ('The heading says copyright copyright © 2026.', 'The heading says copyright copyright 2026.'),
                                 ('© Copyright Copyright.', 'Copyright Copyright.')]:
            with self.subTest(source=source):
                result = get_speech_normalization(source)
                self.assertEqual(expected, result['text'])
                if '©' in source and 'Copyright' in source:
                    self.assertIn('dropped_redundant_symbol', {row['type'] for row in result['transformations']})


if __name__ == "__main__":
    unittest.main()
