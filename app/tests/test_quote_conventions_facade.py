"""A name replaced on aisha_quote_conventions reaches the lucy_* functions (#4403)."""

import unittest
from unittest.mock import patch

import aisha_quote_conventions as facade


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
