"""The four roxy_* files that were split into lara_* parts still act as one namespace each (#4403)."""

import ast
from importlib import import_module
from pathlib import Path
import unittest
from unittest.mock import patch

from tests.refactor_patch_helpers import patch_family

APP = Path(__file__).parent.parent
FACADES = tuple(import_module(name) for name in (
    "roxy_speaker_phrases",
    "roxy_quote_source_evidence",
    "roxy_auto_quote_roles",
    "roxy_single_quote_spans",
))


def get_names(module):
    return {name for name in vars(module) if not name.startswith("__") and name != "_lara_parts"}


class LaraFacadeTests(unittest.TestCase):
    def test_a_facade_has_every_name_of_its_parts(self):
        for facade in FACADES:
            for part in facade._lara_parts:
                with self.subTest(facade=facade.__name__, part=part.__name__):
                    changed = {name for name in get_names(part)
                               if vars(facade).get(name) is not vars(part)[name]}
                    self.assertEqual(set(), changed)

    def test_every_part_belongs_to_one_facade_and_does_not_import_it(self):
        listed = [part.__name__ for facade in FACADES for part in facade._lara_parts]
        files = {path.stem for path in APP.glob("lara_*.py")} - {"lara_facade"}
        self.assertEqual(sorted(files), sorted(listed))
        for facade in FACADES:
            for part in facade._lara_parts:
                tree = ast.parse((APP / f"{part.__name__}.py").read_text(encoding="utf-8"))
                imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
                self.assertNotIn(facade.__name__, imported, part.__name__)

    def test_a_replaced_name_reaches_every_part_that_reads_it_and_is_restored(self):
        for facade in FACADES:
            for name in sorted(get_names(facade)):
                readers = [part for part in facade._lara_parts if name in vars(part)]
                original, replacement = vars(facade)[name], object()
                with patch.object(facade, name, replacement):
                    seen = [vars(part)[name] for part in (facade, *readers)]
                after = [vars(part)[name] for part in (facade, *readers)]
                self.assertTrue(all(value is replacement for value in seen), name)
                self.assertTrue(all(value is original for value in after), name)

    def test_a_family_patch_restores_a_facade_and_its_part_in_either_order(self):
        facade = FACADES[-1]
        name = "_paired_quote_intervals"
        parts = [part for part in facade._lara_parts if name in vars(part)]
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


if __name__ == "__main__":
    unittest.main()
