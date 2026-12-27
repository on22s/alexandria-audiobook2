"""A patch must reach the code under test, even after a split."""

import sys
from types import ModuleType
import unittest
from unittest.mock import call, patch

from tests.refactor_patch_helpers import find_dead_patches, patch_family


class PatchFamilyTests(unittest.TestCase):
    def test_one_mock_reaches_all_loaded_readers_and_restores_on_error(self):
        facade = ModuleType('sample')
        part = ModuleType('sample_worker')
        other = ModuleType('samples')
        empty = ModuleType('sample_empty')
        facade.fetch = part.fetch = other.fetch = str
        modules = {m.__name__: m for m in (facade, part, other, empty)}
        with patch.dict(sys.modules, modules):
            with patch.object(facade, 'fetch', return_value='mock'):
                self.assertEqual('1', part.fetch(1))
            with self.assertRaisesRegex(ValueError, 'injected'), patch_family(
                    'sample', 'fetch', return_value='mock') as replacement:
                self.assertEqual('mock', part.fetch(1))
                self.assertEqual('mock', facade.fetch(2))
                self.assertEqual([call(1), call(2)], replacement.call_args_list)
                self.assertIs(str, other.fetch)
                self.assertFalse(hasattr(empty, 'fetch'))
                raise ValueError('injected')
            self.assertIs(str, part.fetch)
            self.assertIs(str, facade.fetch)

    def test_explicit_modules_and_absent_target(self):
        first, second = ModuleType('one'), ModuleType('two')
        first.setting = 1
        second.setting = 2
        with patch_family([first, second], 'setting', None):
            self.assertIsNone(first.setting)
            self.assertIsNone(second.setting)
        self.assertEqual((1, 2), (first.setting, second.setting))
        with self.assertRaisesRegex(AttributeError, 'missing'), patch_family([first], 'missing', create=True):
            self.fail('invented a patch target')

    def test_reexport_does_not_keep_a_patch_alive(self):
        original = 'def helper(): return 1\ndef run(): return helper()\n'
        split = ('from worker import helper, run\n'
                 '__all__ = ["helper", "run"]\n'
                 'def unrelated(helper): return helper()\n')
        tests = ('from routers import script as facade\n'
                 'from unittest.mock import patch as replace\n'
                 'replace.object(facade, "helper")\n'
                 'mock.patch("app.routers.script.helper")\n'
                 'replace.multiple("routers.script", helper=DEFAULT, autospec=True)\n'
                 'patch("routers.other.helper")\n'
                 'patch.object(facade, dynamic)\n')
        self.assertEqual([], find_dead_patches('routers.script', original, tests))
        self.assertEqual([(3, 'helper'), (4, 'helper'), (5, 'helper')],
                         find_dead_patches('routers.script', split, tests))

    def test_module_alias_and_class_method_reader(self):
        tests = ('import routers.script as script\n'
                 'patch.object(script, "fetch")\n'
                 'patch.object(script, "save")\n')
        source = 'from helpers import fetch, save\nclass Reader:\n    def read(self): return fetch()'
        self.assertEqual([(3, 'save')], find_dead_patches('routers.script', source, tests))
