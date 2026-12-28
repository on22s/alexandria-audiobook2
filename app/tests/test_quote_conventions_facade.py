"""A name replaced on aisha_quote_conventions reaches the lucy_* functions (#4403)."""

import importlib.util
import sys
import unittest
from unittest.mock import patch

import aisha_quote_conventions as facade

# The public names of the module before the split.
PUBLIC_NAMES = [
    "BLANK_LINE", "Counter", "HORIZONTAL_SPACE", "LINE_BREAK", "MIN_CONVENTION_PAIRS", "PAIRED",
    "QUOTE_MARKS", "QUOTE_OPENERS", "accumulate", "bisect_left", "bisect_right",
    "classify_german_high_marks", "defaultdict", "digit_ended_german_speech_closes",
    "get_guillemet_direction", "get_speaker_identity_key", "is_glued_cjk_closer", "is_inch_mark",
    "is_measurement_continuation", "is_number_char", "is_opener_shaped", "is_speaker_merge_allowed",
    "is_speech_opener_shaped", "lazy_compile", "low_high_closes_with_polish_quote", "re",
    "remove_silent_word_characters", "unicodedata",
]


class QuoteConventionsFacadeTest(unittest.TestCase):
    def test_a_replaced_name_reaches_every_part_and_comes_back(self):
        names = {name for part in facade._PARTS for name in vars(part)
                 if hasattr(facade, name) and not name.startswith("__")}
        self.assertGreater(len(names), 100)
        for name in names:
            holders = [part for part in facade._PARTS if name in vars(part)]
            original, replacement = getattr(facade, name), object()
            with self.subTest(name=name):
                self.assertTrue(all(vars(part)[name] is original for part in holders))
                with patch.object(facade, name, replacement):
                    self.assertIs(replacement, getattr(facade, name))
                    self.assertTrue(all(vars(part)[name] is replacement for part in holders))
                self.assertIs(original, getattr(facade, name))
                self.assertTrue(all(vars(part)[name] is original for part in holders))

    def test_a_mock_on_the_facade_changes_what_a_moved_function_answers(self):
        board = 'The board was 6"'
        self.assertTrue(facade.is_inch_mark(board, len(board) - 1, '"'))
        with patch.object(facade, "is_number_char", return_value=False):
            self.assertFalse(facade.is_inch_mark(board, len(board) - 1, '"'))
        self.assertTrue(facade.is_inch_mark(board, len(board) - 1, '"'))

    def test_a_deleted_name_leaves_every_part_until_it_is_set_again(self):
        for name in facade._FORWARDED_OWNERS:
            holders = [part for part in facade._PARTS if name in vars(part)]
            original = getattr(facade, name)
            with self.subTest(name=name):
                self.assertTrue(holders)
                delattr(facade, name)
                try:
                    self.assertFalse(hasattr(facade, name))
                    self.assertFalse([part for part in holders if name in vars(part)])
                    self.assertRaises(AttributeError, delattr, facade, name)
                finally:
                    setattr(facade, name, original)
                self.assertIs(original, getattr(facade, name))
                self.assertTrue(all(vars(part)[name] is original for part in holders))

    def test_a_moved_function_misses_a_deleted_name(self):
        original = facade.is_number_char
        facade.is_number_char = lambda _char: False
        self.assertFalse(facade.is_inch_mark('6"', 1, '"'))
        del facade.is_number_char
        try:
            with self.assertRaisesRegex(NameError, "is_number_char"):
                facade.is_inch_mark('6"', 1, '"')
        finally:
            facade.is_number_char = original
        self.assertTrue(facade.is_inch_mark('6"', 1, '"'))

    def test_a_name_that_no_part_binds_stays_on_the_facade(self):
        with patch.object(facade, "facade_only", 1, create=True):
            self.assertEqual(1, facade.facade_only)
            self.assertFalse([part for part in facade._PARTS if hasattr(part, "facade_only")])
        self.assertFalse(hasattr(facade, "facade_only"))

    def test_nested_mocks_unwind_in_order(self):
        for name in ("is_number_char", "_mark_index_cache"):
            original, outer, inner = getattr(facade, name), object(), object()
            with self.subTest(name=name):
                with patch.object(facade, name, outer):
                    with patch.object(facade, name, inner):
                        self.assertIs(inner, getattr(facade, name))
                    self.assertIs(outer, getattr(facade, name))
                self.assertIs(original, getattr(facade, name))

    def test_dir_shows_the_public_names_from_before_the_split(self):
        self.assertEqual(PUBLIC_NAMES, [name for name in dir(facade) if not name.startswith("_")])
        self.assertLessEqual(facade._CACHE_OWNERS.keys(), set(dir(facade)))

    def test_the_file_runs_from_a_spec_that_nobody_registered(self):
        name = "unregistered_quote_conventions"
        spec = importlib.util.spec_from_file_location(name, facade.__file__)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertNotIn(name, sys.modules)
        self.assertIs(facade._paired_spans, module._paired_spans)

    def test_the_facade_shows_and_resets_the_live_cache(self):
        text = 'She said "yes" twice.'
        found = facade._mark_index(text, '"')
        self.assertIs(text, facade._mark_index_cache[0])
        planted = ((1,), (2,))
        with patch.object(facade, "_mark_index_cache", (text, {'"': planted})):
            self.assertEqual(planted, facade._mark_index(text, '"'))
        self.assertEqual(found, facade._mark_index(text, '"'))

    def test_module_metadata_stays_with_its_own_module(self):
        docs = [part.__doc__ for part in facade._PARTS]
        with patch.object(facade, "__doc__", "replaced"):
            self.assertEqual(docs, [part.__doc__ for part in facade._PARTS])

    def test_an_unknown_name_is_still_an_error(self):
        self.assertRaisesRegex(AttributeError, "aisha_quote_conventions.*no_such_name",
                               getattr, facade, "no_such_name")


if __name__ == "__main__":
    unittest.main()
