"""A patch must reach the code under test, even after a split."""

import sys
from types import ModuleType
import unittest
from unittest.mock import call, patch

import ariel_editor_views
from routers import editor
from tests.refactor_patch_helpers import find_dead_patches, patch_family, patch_target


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

    def test_editor_patch_reaches_the_passed_facade_and_not_its_twin(self):
        qualified = ModuleType('app.routers.editor')
        qualified.SCRIPT_PATH = 'qualified'
        original = editor.SCRIPT_PATH
        self.assertEqual(original, ariel_editor_views.SCRIPT_PATH)
        for target, twin, kept in ((qualified, editor, original), (editor, qualified, 'qualified')):
            before = target.SCRIPT_PATH
            with self.subTest(target=target.__name__):
                with patch_target(target, 'SCRIPT_PATH', 'mock'):
                    self.assertEqual('mock', target.SCRIPT_PATH)
                    self.assertEqual('mock', ariel_editor_views.SCRIPT_PATH)
                    self.assertEqual(kept, twin.SCRIPT_PATH)
                self.assertEqual((before, original), (target.SCRIPT_PATH, ariel_editor_views.SCRIPT_PATH))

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
                 'patch.object(facade, dynamic)\n'
                 'replace.object(target=facade, attribute="helper")\n'
                 'replace.multiple(target="routers.script", helper=DEFAULT)\n'
                 'replace(target="routers.script.helper")\n')
        self.assertEqual([], find_dead_patches('routers.script', original, tests))
        expected = [(3, 'helper'), (4, 'helper'), (5, 'helper'), (8, 'helper'), (9, 'helper'), (10, 'helper')]
        self.assertEqual(expected, find_dead_patches('routers.script', split, tests))
        self.assertEqual(expected, find_dead_patches('app.routers.script', split, tests))

    def test_module_alias_and_class_method_reader(self):
        tests = ('import routers.script as script\n'
                 'patch.object(script, "fetch")\n'
                 'patch.object(script, "save")\n')
        source = 'from helpers import fetch, save\nclass Reader:\n    def read(self): return fetch()'
        self.assertEqual([(3, 'save')], find_dead_patches('routers.script', source, tests))

    def test_keyword_and_mixed_calls_respect_local_aliases(self):
        source = 'from worker import helper, live\ndef call(): return live()'
        tests = ('import unittest.mock as mock\n'
                 'from app.routers import script as root\n'
                 'replace = mock.patch.object\n'
                 'replace(root, attribute="helper")\n'
                 'def first():\n'
                 '    import routers.script as local\n'
                 '    alias = local\n'
                 '    replace(attribute="helper", target=alias)\n'
                 '    mock.patch.multiple(helper=DEFAULT, target=local, live=DEFAULT, create=True)\n'
                 '    mock.patch(target="app.routers.script.helper")\n'
                 'def second():\n'
                 '    import unrelated as local\n'
                 '    replace(local, "helper")\n'
                 '    mock.patch.object(target=root, attribute="live")\n')
        self.assertEqual([(4, 'helper'), (8, 'helper'), (9, 'helper'), (10, 'helper')],
                         find_dead_patches('routers.script', source, tests))
        tests = ('from unittest.mock import patch\n'
                 'import unrelated as root\n'
                 '@patch.object(root, "helper")\n'
                 'def test_starts_later():\n'
                 '    with patch.object(root, "helper"):\n'
                 '        pass\n'
                 'import routers.script as root\n')
        self.assertEqual([(5, 'helper')], find_dead_patches('routers.script', source, tests))

    def test_closures_and_methods_resolve_late_aliases_but_decorators_run_earlier(self):
        source = 'from worker import helper'
        tests = ('from unittest.mock import patch as p\n'
                 'import routers.script as original\n'
                 'class Tests:\n'
                 '    import unrelated as root\n'
                 '    @p.object(original, "helper")\n'
                 '    async def test_method(self):\n'
                 '        p.object(root, "helper")\n'
                 'def test_nested():\n'
                 '    def later():\n'
                 '        change(**{"target": local, "attribute": "helper"})\n'
                 '    local: object = root\n'
                 '    change: object = p.object\n'
                 '    later()\n'
                 'def test_shadow(root):\n'
                 '    p.object(root, "helper")\n'
                 'import unrelated as original\n'
                 'from routers import script as root\n'
                 'p.multiple(root, **{"helper": DEFAULT, "create": True})\n')
        self.assertEqual([(5, 'helper'), (7, 'helper'), (10, 'helper'), (18, 'helper')],
                         find_dead_patches('routers.script', source, tests))
        preamble = 'from unittest.mock import patch\nimport routers.script as root\n'
        for shadow in (
            'def f():\n    with other() as root:\n        patch.object(root, "helper")',
            'def f():\n    for root in others:\n        patch.object(root, "helper")',
            'def f(): return [patch.object(root, "helper") for root in others]',
            'def f(patch):\n    patch.object(root, "helper")',
            'def root(): pass\ndef f(): patch.object(root, "helper")',
        ):
            with self.subTest(shadow=shadow):
                self.assertEqual([], find_dead_patches('routers.script', source, preamble + shadow))

    def test_shadowed_names_do_not_create_dead_facade_patches(self):
        source = 'from worker import helper'
        preamble = 'import routers.script as root\nfrom unittest.mock import patch\n'
        for shadow in (
            'async def f():\n    async with other() as root: patch.object(root, "helper")',
            'async def f():\n    async for root in rows: patch.object(root, "helper")',
            'async def root(): pass\npatch.object(root, "helper")',
            'class root: pass\npatch.object(root, "helper")',
            'def f(*, patch): patch.object(root, "helper")',
            'def f(root, /): patch.object(root, "helper")',
            'try: work()\nexcept Exception as root: patch.object(root, "helper")',
            'try: work()\nexcept Exception as patch: patch.object(root, "helper")',
            'a, root = other()\npatch.object(root, "helper")',
            'a, root = first, second\npatch.object(root, "helper")',
            'import unrelated as lib\nlib.patch.object(root, "helper")',
            'with other() as (a, root): patch.object(root, "helper")',
            'for _, root in rows: patch.object(root, "helper")',
            'def f():\n    import unrelated as patch\n    patch.object(root, "helper")',
            'lambda patch: patch.object(root, "helper")',
            'lambda root: patch.object(root, "helper")',
            '{patch.object(root, "helper") for root in rows}',
            '{x: patch.object(root, "helper") for x, root in rows}',
            '(patch.object(root, "helper") for root in rows)',
            '[x for x in rows for root in x if patch.object(root, "helper")]',
            'class C:\n    root = other\n    sites = [x for x in patch.object(root, "helper")]',
            'class C:\n    root = other\n    site = lambda p=patch.object(root, "helper"): p',
            'class C:\n    root = other\n    site = lambda root: patch.object(root, "helper")',
            'class C:\n    root = other\n    sites = [patch.object(root, "helper") for root in rows]',
            'if False: patch.object(root, "helper")',
            'if flag: import unrelated as root\nelse: patch.object(other, "helper")',
            'if flag: import unrelated as root\nelse: import other as root\npatch.object(root, "helper")',
            'if flag: import unrelated as patch\nelse: import unrelated as root\npatch.object(root, "helper")',
            'from typing import TYPE_CHECKING\nif TYPE_CHECKING: patch.object(root, "helper")',
            'from typing import TYPE_CHECKING\nif not TYPE_CHECKING: import unrelated as root\n'
            'patch.object(root, "helper")',
        ):
            with self.subTest(shadow=shadow):
                self.assertEqual([], find_dead_patches('routers.script', source, preamble + shadow))

    def test_inner_bindings_keep_the_outer_patch_visible(self):
        source = 'from worker import helper'
        tests = ('import routers.script as root\n'
                 'from unittest.mock import patch\n'
                 '[patch.object(root, "helper") for root in patch.object(root, "helper")]\n'
                 'lambda root: patch.object(root, "helper")\n'
                 'patch.object(root, "helper")\n'
                 'a, other = root, sample\n'
                 'patch.object(**{"target": a, "attribute": "helper"})\n'
                 '@patch.object(root, "helper")\n'
                 'def root(): pass\n'
                 'patch.object(root, "helper")\n')
        self.assertEqual([(3, 'helper'), (5, 'helper'), (7, 'helper'), (8, 'helper')],
                         find_dead_patches('routers.script', source, tests))

    def test_type_only_imports_and_class_scopes(self):
        source = 'from worker import helper'
        preamble = 'import routers.script as root\nfrom unittest.mock import patch\n'
        for snippet, line in (
            ('from typing import TYPE_CHECKING as TYPES\n'
             'if TYPES:\n    import unrelated as root\n'
             'def f(): patch.object(root, "helper")', 6),
            ('if False: import unrelated as root\npatch.object(root, "helper")', 4),
            ('import typing as t\nif t.TYPE_CHECKING: import unrelated as root\n'
             'else: patch.object(root, "helper")', 5),
            ('from typing_extensions import TYPE_CHECKING\n'
             'if not TYPE_CHECKING: patch.object(root, "helper")', 4),
            ('from typing_extensions import TYPE_CHECKING\n'
             'if TYPE_CHECKING: import unrelated as root\npatch.object(root, "helper")', 5),
            ('if not False:\n    patch.object(root, "helper")', 4),
            ('if flag: patch.object(root, "helper")', 3),
            ('if flag: import unrelated as root\ndef f(): patch.object(root, "helper")', 4),
            ('if flag: import unrelated as root\nelse: patch.object(root, "helper")', 4),
            ('if flag: import unrelated as patch\npatch.object(root, "helper")', 4),
            ('class C:\n    root = other\n    sites = [patch.object(root, "helper") for _ in rows]', 5),
            ('class C:\n    root = other\n    site = lambda: patch.object(root, "helper")', 5),
            ('class C:\n    root = other\n    sites = [i for x in rows for i in patch.object(root, "helper")]', 5),
            ('class C:\n    root = other\n    class D:\n        site = patch.object(root, "helper")', 6),
            ('def f():\n    import routers.script as target\n    class C:\n        target = other\n'
             '        site = lambda: patch.object(target, "helper")', 7),
        ):
            with self.subTest(snippet=snippet):
                self.assertEqual([(line, 'helper')], find_dead_patches('routers.script', source, preamble + snippet))

    def test_conditional_aliases_merge_only_reachable_paths(self):
        preamble = 'import routers.script as root\nfrom unittest.mock import patch\n'
        source = 'from worker import helper, live\ndef run(): return live()'
        for snippet, line in (
            ('if sys.platform == "win32": import unrelated as root\n'
             'def test(): patch.object(root, "helper")', 4),
            ('if flag: import unrelated as root\nelse: target = root\npatch.object(target, "helper")', 5),
            ('if flag: import unrelated as patch\npatch("routers.script.helper")', 4),
            ('if flag: import unrelated as root\nalias = root\npatch.multiple(alias, helper=1, live=2)', 5),
            ('if flag: import unrelated as root\nelif other: import another as root\n'
             'patch.object(root, "helper")', 5),
            ('if flag: import unrelated as root\nelse: import app.routers.script as root\n'
             'patch.object(root, "helper")', 5),
            ('import unrelated as root\nif flag: import routers.script as root\n'
             'patch.object(root, "helper")', 5),
            ('from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n'
             '    import unrelated as root\nelse:\n    patch.object(root, "helper")', 7),
            ('if flag: import app.routers.script as root\npatch.object(root, "helper")', 4),
            ('target = root if flag else other\npatch.object(target, "helper")', 4),
            ('patch.object(root if flag else other, "helper")', 3),
            ('if flag: import unrelated as root\npatch.object((alias := root), "helper")', 4),
        ):
            with self.subTest(snippet=snippet):
                self.assertEqual([(line, 'helper')], find_dead_patches('routers.script', source, preamble + snippet))
        for snippet in (
            'if True: import unrelated as root\npatch.object(root, "helper")',
            'from typing import TYPE_CHECKING\nif TYPE_CHECKING: patch.object(root, "helper")',
            'if flag: import unrelated as root\nroot = other\npatch.object(root, "helper")',
            'if flag: import unrelated as root\npatch.object(root, "live")',
            'patch.object(root if False else other, "helper")',
            'if flag: import unrelated as patch\nelse: import unrelated as root\npatch.object(root, "helper")',
        ):
            with self.subTest(snippet=snippet):
                self.assertEqual([], find_dead_patches('routers.script', source, preamble + snippet))

    def test_mock_target_tracks_optional_rebinding(self):
        initial = ('from unittest.mock import patch\nimport facade\nimport worker\n'
                   'target = facade\n')
        source = 'from worker import helper\n'
        for binding, expected in (
            ('for item in candidates:\n    target = worker', True),
            ('for item in []:\n    target = worker', True),
            ('for item in [0]:\n    target = worker', False),
            ('try:\n    run()\n    target = worker\nexcept Error:\n    pass', True),
            ('try:\n    run()\n    target = worker\nfinally:\n    pass', False),
            ('with suppress(Error):\n    run()\n    target = worker', True),
            ('with suppress(Error):\n    target = worker\n    run()', False),
            ('match item:\n    case 1 | _ if active:\n        target = worker', True),
            ('match item:\n    case (1 | _) as result:\n        target = worker', False),
            ('match item:\n    case 1:\n        target = worker\n    case _:\n        pass', True),
            ('match facade:\n    case target:\n        pass', True),
            ('match worker:\n    case target:\n        pass', False),
        ):
            tests = initial + binding + '\nwith patch.object(target, "helper"):\n    pass'
            with self.subTest(binding=binding):
                sites = find_dead_patches('facade', source, tests)
                line = len((initial + binding).splitlines()) + 1
                self.assertEqual([(line, 'helper')] if expected else [], sites)
        for body in (
            'try:\n    run()\n    target = worker\nfinally:\n    patch.object(target, "helper")',
            'try:\n    run()\nfinally:\n    patch.object(target, "helper")',
            'async def f():\n    target = facade\n    async with manager:\n'
            '        await run()\n        target = worker\n    patch.object(target, "helper")',
        ):
            with self.subTest(body=body):
                tests = initial + body
                self.assertEqual([(len(tests.splitlines()), 'helper')], find_dead_patches('facade', source, tests))
        # A scanner that always picks one of the two imports loses a site
        # when the other module is the one under review.
        tests = initial + 'with manager:\n    run()\n    target = worker\npatch.object(target, "helper")'
        for module in ('worker', 'facade'):
            with self.subTest(module=module):
                sites = find_dead_patches(module, 'from moved import helper', tests)
                self.assertEqual([(len(tests.splitlines()), 'helper')], sites)

    def test_failed_guard_keeps_the_selected_patch_target(self):
        for subject, pattern, guard, dead in (
            ('subject', '_', '(target := facade) and False', True),
            ('subject', '_', '(target := facade) or True', False),
            ('subject', '_', 'not ((target := facade) or True)', True),
            ('subject', '_', 'not ((target := facade) and False)', False),
            ('subject', '_', '((target := facade) and False) if active else False', True),
            ('subject', '_', '((target := facade) or True) if active else False', False),
            ('facade', 'target', 'False', True),
            ('worker', 'target', 'False', False),
            ('facade', 'target', '(target := worker) and False', False),
        ):
            source = ('from unittest.mock import patch\nimport facade\nimport worker\n'
                      'target = worker\n'
                      f'match {subject}:\n'
                      f'    case {pattern} if {guard}:\n'
                      '        pass\n'
                      '    case _:\n'
                      '        patch.object(target, "helper")\n')
            with self.subTest(subject=subject, pattern=pattern, guard=guard):
                expected = [(9, 'helper')] if dead else []
                self.assertEqual(expected, find_dead_patches('facade', 'from worker import helper', source))

    def test_literal_sequence_capture_resolves_the_patch_target(self):
        for subject, pattern, target in (
            ('(MODULE,)', '(selected,)', 'selected'),
            ("{'a': MODULE}", "{'a': selected} | {'b': selected}", 'selected'),
            ("{'b': MODULE}", "{'a': selected} | {'b': selected}", 'selected'),
            ("{'first': worker, 'other': MODULE}", "{'first': _, **rest}", "rest['other']"),
            ('[MODULE, worker, worker]', '[first, *rest, last]', 'first'),
            ('[worker, MODULE, worker, worker]', '[first, *rest, last]', 'rest[0]'),
            ('[worker, worker, worker, MODULE, worker]', '[first, *rest, last]', 'rest[-1]'),
            ('[worker, MODULE]', '[first, *rest, last]', 'last'),
            ('[worker, MODULE, worker, worker]', '[first, *rest, last]', 'selected'),
            ('[worker, worker, MODULE, worker]', '[first, *rest, last]', 'selected'),
            ("{'a': MODULE} if active else {'b': worker}", "{'a': selected} | {'b': selected}", 'selected'),
            ("{'a': worker} if active else {'b': MODULE}", "{'a': selected} | {'b': selected}", 'selected'),
        ):
            for module, expected in (('facade', True), ('worker', False)):
                loop = 'for selected in rest: ' if target == 'selected' and '*rest' in pattern else ''
                source = (
                    'from unittest.mock import patch\nimport facade\nimport worker\n'
                    f"subject = {subject.replace('MODULE', module)}\nalias = subject\n"
                    "match alias:\n    case _ if (alias := None): pass\n"
                    f"    case {pattern}:\n        {loop}patch.object({target}, 'helper')\n"
                )
                with self.subTest(subject=subject, module=module):
                    sites = find_dead_patches('facade', 'from worker import helper', source)
                    self.assertEqual([(9, 'helper')] if expected else [], sites)
