"""The four roxy_* files that were split into lara_* parts still act as one namespace each (#4403)."""

import ast
from importlib import import_module
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from lara_facade import get_facade_parts
import lazy_regex
from tests.refactor_patch_helpers import patch_family

APP = Path(__file__).parent.parent
FACADES = tuple(import_module(name) for name in (
    "roxy_speaker_phrases",
    "roxy_quote_source_evidence",
    "roxy_auto_quote_roles",
    "roxy_single_quote_spans",
))


def get_names(module):
    return {name for name in vars(module) if not name.startswith("__")}


class LaraFacadeTests(unittest.TestCase):
    def test_a_facade_has_every_name_of_its_parts(self):
        for facade in FACADES:
            for part in get_facade_parts(facade):
                with self.subTest(facade=facade.__name__, part=part.__name__):
                    changed = {name for name in get_names(part)
                               if vars(facade).get(name) is not vars(part)[name]}
                    self.assertEqual(set(), changed)

    def test_every_part_belongs_to_one_facade_and_does_not_import_it(self):
        listed = [part.__name__ for facade in FACADES for part in get_facade_parts(facade)]
        files = {path.stem for path in APP.glob("lara_*.py")} - {"lara_facade"}
        self.assertEqual(sorted(files), sorted(listed))
        for facade in FACADES:
            for part in get_facade_parts(facade):
                tree = ast.parse((APP / f"{part.__name__}.py").read_text(encoding="utf-8"))
                imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
                self.assertNotIn(facade.__name__, imported, part.__name__)

    def test_a_replaced_name_reaches_every_part_that_reads_it_and_is_restored(self):
        for facade in FACADES:
            parts = get_facade_parts(facade)
            for name in sorted(get_names(facade)):
                readers = [part for part in parts if name in vars(part)]
                original, replacement = vars(facade)[name], object()
                with patch.object(facade, name, replacement):
                    seen = [vars(part)[name] for part in (facade, *readers)]
                after = [vars(part)[name] for part in (facade, *readers)]
                self.assertTrue(all(value is replacement for value in seen), name)
                self.assertTrue(all(value is original for value in after), name)

    def test_a_family_patch_restores_a_facade_and_its_part_in_either_order(self):
        facade = FACADES[-1]
        name = "_paired_quote_intervals"
        parts = [part for part in get_facade_parts(facade) if name in vars(part)]
        self.assertGreater(len(parts), 1)
        original = vars(facade)[name]
        for family in ([facade, *parts], [*parts, facade]):
            with patch_family(family, name) as replacement:
                self.assertTrue(all(vars(module)[name] is replacement for module in family))
            self.assertTrue(all(vars(module)[name] is original for module in family))

    def test_a_mock_on_the_facade_reaches_the_moved_code(self):
        facade = FACADES[-1]
        with patch.object(facade, "is_double_quote_inside_span", return_value=True) as check:
            facade.get_adopted_single_quote_spans("‘Go now,’ she said. “Wait.”")
        self.assertTrue(check.called)

    def test_facades_hide_internal_helpers_and_keep_compile_all_scoped(self):
        for facade in FACADES:
            with self.subTest(facade=facade.__name__):
                self.assertNotIn("_FACADE_NAMES", vars(facade))
                self.assertNotIn("_forward_facade_writes", vars(facade))
                self.assertNotIn("_lara_parts", vars(facade))
                # No tuple, list or set in vars(facade) should hide a ModuleType,
                # which would bypass lazy_regex.compile_all's direct-module skip
                # and walk stdlib re (looping on enum.Flag in Python 3.11+).
                for name, value in vars(facade).items():
                    if isinstance(value, (tuple, list, set, frozenset)):
                        self.assertFalse(
                            any(isinstance(item, types.ModuleType) for item in value),
                            f"{facade.__name__}.{name} contains a ModuleType",
                        )
                self.assertGreater(lazy_regex.compile_all(facade), 0)

    def test_deleting_a_name_on_a_facade_reaches_parts_and_can_be_restored(self):
        facade = FACADES[-1]
        name = "_is_straight_utterance"
        binders = [part for part in get_facade_parts(facade) if name in vars(part)]
        self.assertTrue(binders)
        original = vars(facade)[name]
        try:
            delattr(facade, name)
            self.assertNotIn(name, vars(facade))
            self.assertTrue(all(name not in vars(part) for part in binders))
            with self.assertRaises(NameError):
                facade._get_same_mark_terms_end('"home" by the gate," he said.', 0, 30, stop_at_speech=True)

            sentinel = object()
            with patch.object(facade, name, sentinel, create=True):
                self.assertTrue(all(vars(part).get(name) is sentinel for part in binders))
            self.assertNotIn(name, vars(facade))
            self.assertTrue(all(name not in vars(part) for part in binders))
        finally:
            setattr(facade, name, original)
        self.assertIs(original, vars(facade)[name])
        self.assertTrue(all(vars(part)[name] is original for part in binders))

    def test_deleting_a_name_reaches_every_part_that_still_has_it(self):
        facade, name = FACADES[-1], "_paired_quote_intervals"
        binders = [part for part in get_facade_parts(facade) if name in vars(part)]
        self.assertGreater(len(binders), 1)
        original = vars(facade)[name]
        try:
            delattr(binders[0], name)
            delattr(facade, name)
            self.assertEqual([], [part.__name__ for part in binders if name in vars(part)])
        finally:
            setattr(facade, name, original)
        self.assertTrue(all(vars(part)[name] is original for part in binders))

    def test_non_part_and_dunder_writes_do_not_break_or_leak_to_parts(self):
        facade = FACADES[-1]
        parts = get_facade_parts(facade)
        orig_docs = [part.__doc__ for part in parts]
        orig_facade_doc = facade.__doc__
        try:
            facade._lara_parts = object()
            facade.__doc__ = "temporary test doc"
            self.assertEqual(orig_docs, [part.__doc__ for part in parts])
            with patch.object(facade, "is_double_quote_inside_span", return_value=True) as check:
                facade.get_adopted_single_quote_spans("‘Go now,’ she said. “Wait.”")
            self.assertTrue(check.called)
        finally:
            facade.__doc__ = orig_facade_doc
            if "_lara_parts" in vars(facade):
                delattr(facade, "_lara_parts")

    def test_a_second_loaded_copy_of_a_facade_keeps_its_own_parts(self):
        first, name = FACADES[-1], "is_double_quote_inside_span"
        text = "‘Go now,’ she said. “Wait.”"
        with patch.dict(sys.modules):
            for module in (first, *get_facade_parts(first)):
                del sys.modules[module.__name__]
            second = import_module(first.__name__)
        self.assertIsNot(first, second)
        self.assertFalse(set(get_facade_parts(first)) & set(get_facade_parts(second)))
        original = vars(second)[name]
        with patch.object(first, name, return_value=True) as check:
            second.get_adopted_single_quote_spans(text)
            self.assertFalse(check.called)
            first.get_adopted_single_quote_spans(text)
            self.assertTrue(check.called)
        for module in (second, *get_facade_parts(second)):
            self.assertIs(original, vars(module).get(name, original), module.__name__)


if __name__ == "__main__":
    unittest.main()
