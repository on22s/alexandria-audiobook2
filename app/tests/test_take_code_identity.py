"""Which code changes stop a saved take from being restored, and which do not (#3251).

RealEditTests and RenderTraceTests use the app's own source and its real render.
ReviewTests list what take_code_identity cannot decide by reading names. When one
of them fails, check whether the new code can change audio before you add it.
"""
import ast
import asyncio
import builtins
from functools import lru_cache
import importlib
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import unittest
from unittest.mock import patch

import loaded_module_code
from synthesis_recovery_identity import RecoveryIdentityUnavailable
import take_code_identity as identity

APP = Path(__file__).resolve().parent.parent
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def get_app_source(name):
    """Read an app module from disk. A library has no source here."""
    paths = (folder / (name + '.py') for folder in (APP, APP.parent))
    return next((path.read_bytes() for path in paths if path.is_file()), None)


@lru_cache(maxsize=1)
def get_app_code():
    return identity._read_take_code(get_app_source)


def get_covered_modules():
    return sorted(name for name, module in get_app_code().modules.items() if module is not None)


def get_functions(name, tree):
    """Yield (identity key, node) for each module function and each method."""
    for node in tree.body:
        if isinstance(node, FUNCTIONS):
            yield f'{name}.{node.name}', node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, FUNCTIONS):
                    yield f'{name}.{node.name}.{item.name}', item


def get_assigned_names(node):
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else ()
    return [part.id for target in targets for part in ast.walk(target) if isinstance(part, ast.Name)]


def get_changed_targets(node):
    """Yield what a function assigns, deletes or changes in place, without any [index]."""
    changing = {'add', 'append', 'appendleft', 'clear', 'discard', 'extend', 'insert', 'move_to_end', 'pop',
                'popitem', 'remove', 'reset', 'set', 'setdefault', 'update'}
    module_names = {name for part in ast.walk(node) if isinstance(part, ast.Global) for name in part.names}
    for part in ast.walk(node):
        if isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute) and part.func.attr in changing:
            target, is_in_place = part.func.value, True
        elif isinstance(part, (ast.Name, ast.Attribute, ast.Subscript)) and not isinstance(part.ctx, ast.Load):
            target, is_in_place = part, isinstance(part, ast.Subscript)
        else:
            continue
        while isinstance(target, ast.Subscript):
            target = target.value
        if is_in_place or not isinstance(target, ast.Name) or target.id in module_names:
            yield target


class RealEditTests(unittest.TestCase):
    """Edit the app's own source. `edit` gets a module name and its syntax tree."""

    @staticmethod
    def read_edited(edit):
        def get_source(name):
            source = get_app_source(name)
            if source is None:
                return None
            tree = ast.parse(source)
            edit(name, tree)
            return ast.unparse(tree)  # Also drops comments and moves every line.
        return identity._read_take_code(get_source).get_definitions()

    def test_comments_docstrings_log_lines_and_new_helpers_do_not_count(self):
        def edit(name, tree):
            for node in ast.walk(tree):
                if isinstance(node, FUNCTIONS):
                    has_docstring = ast.get_docstring(node, clean=False) is not None
                    node.body[:has_docstring] = ast.parse("'Another text.'\nprint('Another log line', len('x'))").body
            tree.body += ast.parse("UNRELATED_NEW_VALUE = 2\ndef get_unrelated_new_value():\n    return 2").body
        self.assertEqual(get_app_code().get_definitions(), self.read_edited(edit))

    def test_functions_outside_the_identity_do_not_count(self):
        changed = set()

        def edit(name, tree):
            for key, node in get_functions(name, tree):
                if key not in get_app_code().found:
                    node.body.insert(0, ast.Return(ast.Constant('changed')))
                    changed.add(key)
        self.assertEqual(get_app_code().get_definitions(), self.read_edited(edit))
        self.assertIn('project.ProjectManager.merge_audio', changed)

    def test_every_covered_definition_counts(self):
        def edit(name, tree):
            for _, node in get_functions(name, tree):
                node.body.append(ast.Return(ast.Constant('changed')))
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    node.body.append(ast.parse('changed = True').body[0])
                elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    node.value = ast.Tuple([node.value, ast.Constant('changed')], ast.Load())
            tree.body += ast.parse('if True:\n    changed = True').body
        edited = self.read_edited(edit)
        unchanged = [key for key, digest in get_app_code().get_definitions().items()
                     if '.<import ' not in key and edited[key] == digest]
        self.assertEqual([], unchanged)

    def test_an_audio_edit_in_the_loaded_code_changes_the_digest(self):
        def get_edited_source(name):
            source = identity._get_loaded_app_source(name)
            if name == 'speech_policy':
                self.assertIn("'.!?。！？'".encode(), source)
                source = source.replace("'.!?。！？'".encode(), "'.!?。！？…'".encode())
            return source
        self.addCleanup(identity._get_loaded_take_code.cache_clear)
        identity._get_loaded_take_code.cache_clear()
        original = identity.get_take_code_sha256()
        self.assertRegex(original, '^[0-9a-f]{64}$')
        identity._get_loaded_take_code.cache_clear()
        with patch.object(identity, '_read_take_code', return_value=identity._read_take_code(get_edited_source)):
            self.assertNotEqual(original, identity.get_take_code_sha256())


def get_app(body, before=''):
    """Source of a small app module whose entry point runs `body`."""
    return before + '\nclass Render:\n    def render(self, value):\n' + textwrap.indent(body, ' ' * 8) + '\n'


def read_app(files, boundaries=()):
    return identity._CodeWalk(files.get, frozenset(boundaries)).read(['app.Render.render'])


HELPER = 'def helper():\n    return 1\n'
HELPER_CLASS = 'class Helper:\n    def helper(self):\n        return 1\n'


class WalkRuleTests(unittest.TestCase):
    """Small made-up apps. Each one holds a single 1, and the edit turns it into 2."""

    COUNTED = {
        'a function': {'app': get_app('helper()', HELPER)},
        'a constant': {'app': get_app('return LEVEL', 'LEVEL = 1')},
        'one of several names in an assignment': {'app': get_app('return LEVEL', 'LEVEL, OTHER = 1, 0')},
        'an annotated constant': {'app': get_app('return LEVEL', 'LEVEL: int = 1')},
        'an imported function': {'app': get_app('helper()', 'from other import helper'), 'other': HELPER},
        'a renamed import': {'app': get_app('run()', 'from other import helper as run'), 'other': HELPER},
        'an imported module': {'app': get_app('other.helper()', 'import other'), 'other': HELPER},
        'a renamed module': {'app': get_app('module.helper()', 'import other as module'), 'other': HELPER},
        'a relative import': {'app': get_app('helper()', 'from .other import helper'), 'other': HELPER},
        'an import inside a function': {'app': get_app('from other import helper\nhelper()'), 'other': HELPER},
        'a module imported inside a function': {'app': get_app('import other\nother.helper()'), 'other': HELPER},
        'a module that is only imported': {'app': get_app('import other'), 'other': 'if True:\n    LEVEL = 1'},
        'a name that another module passes on': {
            'app': get_app('helper()', 'from middle import helper'),
            'middle': 'from other import helper', 'other': HELPER},
        'a module that another module passes on': {
            'app': get_app('middle.other.helper()', 'import middle'), 'middle': 'import other', 'other': HELPER},
        'a name that is also a parameter': {'app': get_app('return LEVEL', 'LEVEL = 1\ndef run(LEVEL):\n    pass')},
        'both halves of a conditional definition': {
            'app': get_app('helper()', 'try:\n    from library import helper\nexcept ImportError:\n    '
                           + HELPER.replace('\n', '\n    '))},
        'a name from inside another statement': {
            'app': get_app('helper()', 'from other import helper'), 'other': 'if True:\n    helper = 1'},
        'a function from inside another statement': {
            'app': get_app('helper()', 'from other import helper'),
            'other': 'if True:\n    ' + HELPER.replace('\n', '\n    ')},
        'a name that two imports can bind': {
            'app': get_app('run()', 'import other as run\nfrom other import helper as run'), 'other': HELPER},
        'a module next to a name that Python gives it': {
            'app': get_app('return other.__file__, other.LEVEL', 'import other'), 'other': 'LEVEL = 1'},
        'a function that is defined twice': {'app': get_app('helper()', HELPER + 'def helper():\n    return 0')},
        'a default value': {'app': get_app('helper()', 'LEVEL = 1\ndef helper(level=LEVEL):\n    pass')},
        'a decorator': {'app': get_app('helper()', 'def mark(value):\n    return 1\n@mark\ndef helper():\n    pass')},
        'a nested function': {'app': get_app('def helper():\n    return 1\nreturn helper')},
        'a name looked up in globals()': {'app': get_app("globals()['helper']()", HELPER)},
        'a method': {'app': get_app('value.helper()', HELPER_CLASS)},
        'a method that is passed on': {'app': get_app('run(value.helper)', HELPER_CLASS)},
        'a method looked up by name': {'app': get_app("getattr(value, 'helper')()", HELPER_CLASS)},
        'a method in a table of names': {
            'app': get_app('getattr(value, NAMES[0])()', "NAMES = ('helper',)\n" + HELPER_CLASS)},
        'a method of a class in another covered module': {
            'app': get_app('value.helper(LEVEL)', 'from other import LEVEL'), 'other': 'LEVEL = 0\n' + HELPER_CLASS},
        'the class of a method that is used': {
            'app': get_app('value.helper()', 'class Helper:\n    level = 1\n    def helper(self):\n        pass')},
        'a method that Python calls': {
            'app': get_app('Helper()', 'class Helper:\n    def __init__(self):\n        self.level = 1')},
        'a method that a base class can call': {
            'app': get_app('Helper()', 'import library\nclass Helper(library.Base):\n'
                           '    def on_event(self):\n        return 1')},
        'a method that a metaclass can call': {
            'app': get_app('Helper()', 'import library\nclass Helper(metaclass=library.Meta):\n'
                           '    def on_event(self):\n        return 1')},
        'a base class': {
            'app': get_app('Helper()', 'class Base:\n    level = 1\nclass Helper(Base):\n    pass')},
        'a class attribute': {'app': get_app('Helper', 'class Helper:\n    level = 1')},
        'a statement that runs at import': {'app': get_app('pass', 'import library\nlibrary.set_threads(1)')},
        'a compound statement at import': {'app': get_app('pass', 'for number in range(1):\n    pass')},
        'an item that is set at import': {'app': get_app('pass', "TABLE = {}\nTABLE['level'] = 1")},
        'a block that runs in a child process': {
            'app': get_app('pass', HELPER + "if __name__ == '__main__':\n    helper()")},
        'import-time code of a module that is used': {
            'app': get_app('LEVEL', 'from other import LEVEL'), 'other': 'LEVEL = 0\nif True:\n    OTHER = 1'},
    }
    IGNORED = {
        'an unused function': {'app': get_app('pass', HELPER)},
        'an unused constant': {'app': get_app('pass', 'LEVEL = 1')},
        'an unused annotated constant': {'app': get_app('pass', 'LEVEL: int = 1')},
        'an unused pair of constants': {'app': get_app('pass', 'LEVEL, OTHER = 1, 0')},
        'an unused method': {'app': get_app('Helper()', HELPER_CLASS)},
        'an unused method with a private name': {'app': get_app('Helper()', HELPER_CLASS.replace('helper', '__helper'))},
        'an unused method with underscores after it': {
            'app': get_app('Helper()', HELPER_CLASS.replace('helper', 'helper__'))},
        'an unused class': {'app': get_app('pass', HELPER_CLASS)},
        'a module whose names are not used': {'app': get_app('pass', 'from other import helper'), 'other': HELPER},
        'a name that another function imports': {
            'app': get_app('helper = value\nreturn helper', 'def run():\n    from other import helper'), 'other': HELPER},
        'an unused function of a used module': {
            'app': get_app('other.LEVEL', 'import other'), 'other': 'LEVEL = 0\n' + HELPER},
        'a comment': {'app': get_app('pass  # 1')},
        'a docstring': {'app': get_app("'''Level 1'''\npass", "'''Level 1'''\nclass Helper:\n    '''Level 1'''")},
        'a log line': {'app': get_app("print('Level 1')")},
        'a function behind a boundary': {'app': get_app('stop()', HELPER + 'def stop():\n    return helper()')},
        'an imported boundary': {'app': get_app('stop()', 'from edge import stop'), 'edge': 'LEVEL = 1\nstop = LEVEL'},
        'a method behind a boundary': {
            'app': get_app('value.stop()', 'class Helper:\n    def stop(self):\n        return 1')},
        'a whole class behind a boundary': {
            'app': get_app('Stop().helper()', 'class Stop:\n    level = 1\n    def helper(self):\n        return 1')},
    }
    BOUNDARIES = ('app.stop', 'edge.stop', 'app.Helper.stop', 'app.Stop')

    def is_counted(self, files, boundaries=()):
        changed = {name: source.replace('1', '2') for name, source in files.items()}
        self.assertNotEqual(files, changed)
        return read_app(files, boundaries).get_definitions() != read_app(changed, boundaries).get_definitions()

    def test_what_a_render_can_reach_counts(self):
        for label, files in self.COUNTED.items():
            with self.subTest(label):
                self.assertTrue(self.is_counted(files))

    def test_what_a_render_cannot_reach_does_not_count(self):
        for label, files in self.IGNORED.items():
            with self.subTest(label):
                self.assertFalse(self.is_counted(files, self.BOUNDARIES))

    def test_an_import_from_another_place_counts(self):
        def read(owner):
            files = {'app': get_app('helper()', f'from {owner} import helper'), 'first': HELPER, 'second': HELPER}
            return read_app(files).get_definitions()
        self.assertNotEqual(read('first'), read('second'))
        # Libraries are not read, so only the import itself can show the change.
        self.assertNotEqual(read('library'), read('library.other'))
        dotted = read_app({'app': get_app('library.part.run()', 'import library.part')}).get_definitions()
        self.assertIn('app.<import library>', dotted)

    def test_a_used_boundary_is_recorded_once_it_stops_something(self):
        for boundary, app in (
                ('app.stop', get_app('stop()', 'def stop():\n    pass')),
                ('app.Helper.stop', get_app('value.stop()', 'class Helper:\n    def stop(self):\n        pass')),
                ('app.Helper', get_app('value.helper()', HELPER_CLASS))):
            with self.subTest(boundary):
                self.assertEqual({boundary}, read_app({'app': app}, (boundary, 'app.unused')).used_boundaries)

    def test_a_class_behind_a_boundary_hides_no_other_class(self):
        before = 'class Stop:\n    def helper(self):\n        pass\n' + HELPER_CLASS
        self.assertTrue(self.is_counted({'app': get_app('value.helper()', before)}, self.BOUNDARIES))

    def test_code_that_cannot_be_followed_refuses_an_identity(self):
        for reason, app in {
            'missing_take_entry_point': 'class Render:\n    pass',
            'unresolved_app_name': get_app('other.missing()', 'import other'),
            'unsupported_app_import': get_app('helper()', 'from other import *'),
        }.items():
            with self.subTest(reason), self.assertRaisesRegex(RecoveryIdentityUnavailable, f'^{reason}$'):
                read_app({'app': app, 'other': HELPER})
        for line in ('from other import missing', 'from .. import other', 'from ..other import helper', 'from . import other'):
            with self.subTest(line), self.assertRaises(RecoveryIdentityUnavailable):
                read_app({'app': get_app(line), 'other': HELPER})
        with self.assertRaisesRegex(RecoveryIdentityUnavailable, 'missing_take_entry_point'):
            read_app({})


class LogLineTests(unittest.TestCase):
    """A log line is dropped only when nothing but the log can notice it."""

    IMPORTS = ('import logging, os, sys, time\nfrom review_startup import get_safe_error\n'
               'logger = logging.getLogger(__name__)\n')

    def is_dropped(self, line, before=IMPORTS):
        read = [read_app({'app': get_app(body, before)}).get_definitions()['app.Render.render']
                for body in (line + '\nreturn value', 'return value')]
        return read[0] == read[1]

    def test_lines_that_only_write_a_log_are_dropped(self):
        for line in ("print('Rendered')", "print(f'{len(value)} of {round(value.size, 1)}', flush=True)",
                     "print('Rendered', file=sys.stderr)", "print('Rendered', file=sys.stdout)",
                     "print(os.path.basename(value), time.time() - value.start)",
                     'print(get_safe_error(value))', "logger.info('Rendered %s', value)",
                     "logger.warning('Slow', exc_info=True)", "logging.error('Failed')",
                     "logging.getLogger(__name__).debug('Rendered')"):
            with self.subTest(line):
                self.assertTrue(self.is_dropped(line))
        self.assertTrue(self.is_dropped('print(os.path.basename(value))', 'import os.path\n'))

    def test_lines_that_can_do_more_are_kept(self):
        for line in ('print(change(value))', 'print(value.pop())', 'print(level := 2)', "print('Rendered', file=value)",
                     "print('Rendered', end=change(value))", 'print((yield value))', 'print(await value)',
                     "value.info('Rendered')", 'logger.addHandler(value)', "logging.basicConfig(level='INFO')",
                     'logging.getLogger(__name__).addHandler(value)',
                     'logger.info(change(value))', "level = print('Rendered')", "[print('Rendered')]"):
            with self.subTest(line):
                self.assertFalse(self.is_dropped(line))
        # Not a log line: a missing import raises, and another object can do anything.
        self.assertFalse(self.is_dropped("logging.info('Rendered')", ''))
        for make in ('create_tracker', 'make_tracker'):
            before = f'import logging\ntracker = {make}()\n'
            self.assertFalse(self.is_dropped("tracker.info('Rendered')", before))

    def test_a_name_that_means_something_else_is_kept(self):
        for line, change in (
                ("print('Rendered')", 'def print(value):\n    pass\n'),
                ("print('Rendered')", 'from other import print\n'),
                ("print(len(value))", 'def run(len):\n    pass\n'),
                ("print(round(value))", 'from other import round\n'),
                ("print(os.path.basename(value))", 'from other import os\n'),
                ("print(get_safe_error(value))", 'def get_safe_error(value):\n    pass\n'),
                ("print(get_safe_error(value))", 'from other import get_safe_error\n'),
                ("logging.info('Rendered')", 'from other import logging\n'),
                ("logger.info('Rendered')", 'logger = make_logger()\n'),
                ("logger.info('Rendered')", 'def run(logger):\n    pass\n'),
                ("logger.info('Rendered')", 'logger = make_logger()\ndef run(logger):\n    pass\n'),
                ("logger.info('Rendered')", 'logger = make_logger()\ndef logger():\n    pass\n'),
                ("logger.info('Rendered')", 'try:\n    pass\nexcept ValueError as logger:\n    pass\n')):
            with self.subTest(change):
                self.assertTrue(self.is_dropped(line))
                self.assertFalse(self.is_dropped(line, self.IMPORTS + change))

    def test_the_statement_around_a_log_line_stays(self):
        def read(body):
            return read_app({'app': get_app(body)}).get_definitions()['app.Render.render']
        for head, tail in (('try:\n    run()\nexcept ValueError:\n    ', ''), ('if value:\n    ', ''),
                           ('if value:\n    run()\nelse:\n    ', ''), ('try:\n    run()\nfinally:\n    ', '\n    stop()')):
            with self.subTest(head):
                self.assertNotEqual(read('run()'), read(head + "print('x')" + tail))
        self.assertEqual(read('if value:\n    pass'), read("if value:\n    print('x')"))
        self.assertEqual(read('if value:\n    run()'), read("if value:\n    run()\nelse:\n    print('x')"))
        finish = 'try:\n    run()\nfinally:\n    '
        self.assertEqual(read(finish + 'stop()'), read(finish + "print('x')\n    stop()"))


class LoadedSourceTests(unittest.TestCase):
    """The identity reads the source that the app runs, not what is on disk now."""

    NAME = 'take_code_identity_fixture'
    STAMP = ('\nfrom loaded_module_code import save_loaded_module_code\n'
             '_LOADED_RECOVERY_CODE_SHA256 = save_loaded_module_code()\n')

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, self.NAME + '.py')
        path = patch.object(sys, 'path', [folder.name, *sys.path])
        path.start()
        self.addCleanup(path.stop)
        for table in (sys.modules, loaded_module_code._LOADED_SOURCES):
            self.addCleanup(table.pop, self.NAME, None)

    def load(self, source):
        self.path.write_text(source)
        importlib.invalidate_caches()
        return importlib.import_module(self.NAME)

    def test_the_source_of_the_running_code_survives_a_new_file(self):
        source = 'LEVEL = 1' + self.STAMP
        module = self.load(source)
        self.assertEqual(source.encode(), loaded_module_code.get_loaded_module_source(self.NAME))
        self.path.write_text('LEVEL = 2' + self.STAMP)
        self.assertEqual(source.encode(), loaded_module_code.get_loaded_module_source(self.NAME))
        module._LOADED_RECOVERY_CODE_SHA256 = 'f' * 64
        self.assertIsNone(loaded_module_code.get_loaded_module_source(self.NAME))

    def test_the_stamp_reads_code_and_leaves_open_alone(self):
        source = 'LEVEL = 1' + self.STAMP
        # Importing a script must not open a data file, and some tests replace open to prove it.
        with patch.object(builtins, 'open', side_effect=AssertionError('file read or write')):
            self.load(source)
        self.assertEqual(source.encode(), loaded_module_code.get_loaded_module_source(self.NAME))

    def test_a_module_without_a_stamp_has_no_proven_source(self):
        self.load('LEVEL = 1')
        self.assertIsNone(loaded_module_code.get_loaded_module_source(self.NAME))
        self.assertIsNone(loaded_module_code.get_loaded_module_source('no_such_module'))

    def test_a_file_that_differs_from_the_running_code_is_not_proven(self):
        for on_disk in (b'LEVEL = 2' + self.STAMP.encode(), b'LEVEL = (', b'LEVEL = 1\0'):
            with self.subTest(on_disk):
                module = self.load('LEVEL = 1' + self.STAMP)
                self.path.write_bytes(on_disk)  # An update between the import and the stamp.
                exec(compile('LEVEL = 1' + self.STAMP, str(self.path), 'exec'), module.__dict__)
                self.assertRegex(module._LOADED_RECOVERY_CODE_SHA256, '^[0-9a-f]{64}$')
                self.assertIsNone(loaded_module_code.get_loaded_module_source(self.NAME))
                del sys.modules[self.NAME]

    def test_a_file_that_cannot_be_read_does_not_stop_the_import(self):
        module = self.load('LEVEL = 1' + self.STAMP)
        self.path.unlink()
        exec(compile('LEVEL = 1' + self.STAMP, str(self.path), 'exec'), module.__dict__)
        self.assertEqual(1, module.LEVEL)
        self.assertIsNone(loaded_module_code.get_loaded_module_source(self.NAME))

    def test_code_that_cannot_be_stamped_has_no_proven_source(self):
        with patch.object(loaded_module_code, 'MAX_LOADED_CODE_BYTES', 8):
            module = self.load('LEVEL = 1' + self.STAMP)
        self.assertIsNone(module._LOADED_RECOVERY_CODE_SHA256)
        self.assertIsNone(loaded_module_code.get_loaded_module_source(self.NAME))

    def test_root_scripts_can_import_gpu_stats_without_the_app_folder(self):
        code = compile((APP.parent / 'gpu_stats.py').read_bytes(), 'gpu_stats.py', 'exec')
        find = builtins.__import__
        missing = 'loaded_module_code'

        def load(name, *args):
            if name == 'loaded_module_code':
                raise ModuleNotFoundError(name=missing)
            return find(name, *args)
        names = {'__name__': self.NAME}
        with patch.object(builtins, '__import__', load):
            exec(code, names)
            self.assertIsNone(names.get('_LOADED_RECOVERY_CODE_SHA256', 'not set'))
            missing = 'a_library_of_that_module'
            with self.assertRaises(ModuleNotFoundError):
                exec(code, names)

    def test_every_covered_module_is_proven_and_matches_its_file(self):
        loaded = identity._read_take_code(identity._get_loaded_app_source)
        self.assertEqual(get_app_code().get_definitions(), loaded.get_definitions())

    def test_only_libraries_are_left_out(self):
        self.assertIsNone(identity._get_loaded_app_source('json'))
        self.assertIsNone(identity._get_loaded_app_source('os.path'))
        for name, reason in (('scene_breaks', 'unproven_loaded_app_code'), ('routers.editor', 'unsupported_app_import'),
                             ('tests', 'unsupported_app_import')):
            with self.subTest(name), self.assertRaisesRegex(RecoveryIdentityUnavailable, f'^{reason}$'):
                identity._get_loaded_app_source(name)

    def test_a_refusal_is_remembered_and_never_becomes_a_digest(self):
        self.addCleanup(identity._get_loaded_take_code.cache_clear)
        for error, reason in ((RecoveryIdentityUnavailable('unproven_loaded_app_code'), 'unproven_loaded_app_code'),
                              (ImportError('No module'), 'No module')):
            identity._get_loaded_take_code.cache_clear()
            with self.subTest(reason), patch.object(identity, '_get_loaded_app_source', side_effect=error) as read:
                for _ in range(2):
                    with self.assertRaisesRegex(RecoveryIdentityUnavailable, reason):
                        identity.get_take_code_sha256()
                read.assert_called_once()

    def test_the_digest_separates_code_that_runs_without_asserts(self):
        self.addCleanup(identity._get_loaded_take_code.cache_clear)
        digests = set()
        for optimize in (0, 1):
            identity._get_loaded_take_code.cache_clear()
            with patch.object(identity, '_read_take_code', return_value=get_app_code()), \
                    patch.object(identity, 'sys') as system:
                system.flags.optimize = optimize
                digests.add(identity.get_take_code_sha256())
        self.assertEqual(2, len(digests))


class ReviewTests(unittest.TestCase):
    """What reading the names cannot settle. A new entry needs a person to check it."""

    # Covered code that computes a name, and why each name it can get is covered.
    COMPUTED_NAMES = {
        'adapter_checkpoint_transaction.main': 'prints its own docstring as command help',
        'audio_export.get_encoder_exception': 'picks an exception class from a library',
        'clone_reference_cache.copy_clone_prompt': 'reads the fields of a prompt from the library',
        'synthesis_recovery_cache.RecoveryCacheStorage.close': 'reads the names in the loop above it',
        'synthesis_storage_capability.is_synthesis_storage_capable': 'reads names of the os module',
        'synthesis_workspace.get_synthesis_workspace_parent': 'reads the names in the _RAW_ tables of tts',
        'tts.TTSEngine._patch_rdna_device_properties': 'passes names on to the torch device properties',
        'tts.TTSEngine._release_inactive_local_models': 'reads a model attribute, which is not code',
        'tts.TTSEngine._release_inactive_models_after_oom': 'reads a model attribute, which is not code',
        'tts.TTSEngine._release_local_model_families': 'reads a model attribute, which is not code',
        'tts.TTSEngine._release_local_model_family': 'clears a model attribute, which is not code',
        **{f'tts._RAW_{name}_METHODS': 'lists the names next to the call' for name in (
            'BATCH_WORKSPACE', 'CLONE_BATCH', 'CLONE', 'COMMON_SINGLE', 'DESIGN_BATCH', 'DESIGN',
            'ENSEMBLE_BATCH', 'ENSEMBLE', 'LORA_BATCH', 'LORA', 'RECOVERY')},
    }
    # What code outside the identity may call at import. Each one only builds a value or wraps a function.
    VALUE_CALLS = {'ContextVar', 'OrderedDict', 'contextmanager', 'dataclass', 'dict', 'frozenset', 'globals',
                   'logging.getLogger', 'lru_cache', 'max', 're.compile', 'staticmethod', 'str.maketrans',
                   'threading.Lock', 'tuple',
                   '_get_keyword_pattern', '_save_loaded_module_code', 'capture_tts_operation',
                   'ensure_local_tts_serialized', 'measure_tts_stage', 'CHAPTER_CONTEXT_PAIRS.values',
                   'SPEECH_BREAKS.replace', "SPEECH_BREAKS.replace('*', '').replace"}
    # Code outside the identity that writes something the render reads.
    STATE_WRITERS = {
        'Drops the engine or the settings, so that the next render gets new ones': (
            'lora.lora_delete_model', 'lora.lora_promote_candidate', 'lora.lora_recover_checkpoint_swap',
            'lora.lora_rollback_promotion', 'lora.lora_start_training', 'project.ProjectManager.invalidate_config_cache',
            'project.ProjectManager.reset_engine', 'voices.generate_personas'),
        'Keeps track of the external or the MLX engine, whose takes get no receipt': (
            'tts.TTSEngine._ensure_external_executor', 'tts.TTSEngine._external_endpoint',
            'tts.TTSEngine._get_mlx_client', 'tts.TTSEngine._next_external_url',
            'tts.TTSEngine._submit_external', 'tts.TTSEngine.close_external'),
        'Serves only the VRAM benchmark or the browser tests': (
            'take_history_fixture.build_fixture_engine', 'tts.TTSEngine.enable_codec_compilation',
            'tts.TTSEngine.set_sub_batch_size'),
        'Sets the pronunciations of a preview or a restore check. Neither saves a take': (
            'pronunciation.ensure_pronunciation_audition',),
        'Points its own copy of the project manager at another book': ('voices._get_book_voice_manager',),
    }

    def test_every_boundary_still_stops_something(self):
        code = get_app_code()
        self.assertEqual([], sorted(code.boundaries - code.used_boundaries))

    def test_every_render_that_can_get_a_receipt_starts_at_an_entry_point(self):
        callers = set()
        for path in APP.glob('*.py'):
            if '_capture_take_publication_admission' in path.read_text(encoding='utf-8'):
                callers |= {key for key, node in get_functions(path.stem, ast.parse(path.read_bytes()))
                            if any(isinstance(part, ast.Attribute) and part.attr == '_capture_take_publication_admission'
                                   for part in ast.walk(node))}
        self.assertTrue(callers)
        self.assertLessEqual({key for key in callers if not key.startswith('take_history_fixture.')},
                             set(get_app_code().found))

    def test_names_computed_at_run_time_are_reviewed(self):
        found = set()
        for key, nodes in get_app_code().found.items():
            for part in (part for node in nodes for part in ast.walk(node)):
                name = ast.unparse(part.func) if isinstance(part, ast.Call) else getattr(part, 'id', None)
                if (name in ('getattr', 'setattr', 'hasattr', 'delattr') and isinstance(part, ast.Call)
                        and not (len(part.args) > 1 and isinstance(part.args[1], ast.Constant))
                        or name in ('__doc__', '__import__', 'eval', 'exec', 'globals', 'inspect', 'locals', 'vars')
                        or isinstance(name, str) and name.endswith(('import_module', 'attrgetter', 'methodcaller'))):
                    found.add(key)
        self.assertEqual(sorted(self.COMPUTED_NAMES), sorted(found))

    def test_the_encoder_child_process_runs_covered_code(self):
        starters = {key for key, nodes in get_app_code().found.items() for node in nodes for part in ast.walk(node)
                    if isinstance(part, ast.Attribute) and ast.unparse(part) == 'sys.executable'}
        self.assertEqual({'audio_export.export_audio_segment'}, starters)  # Starts audio_export.py as a script.
        self.assertIn('audio_export.run_encoder', get_app_code().found)

    def test_import_time_values_outside_the_identity_are_only_values(self):
        """An import also runs decorators, default values and the bodies of unused classes."""
        calls = set()
        for name in get_covered_modules():
            tree = ast.parse(get_app_source(name))
            nodes = list(get_functions(name, tree))
            nodes += [(f'{name}.{item}', node) for node in tree.body for item in (
                [node.name] if isinstance(node, ast.ClassDef) else get_assigned_names(node))]
            for _, node in nodes:
                if isinstance(node, FUNCTIONS):
                    node.body = []  # Does not run at import.
            for key, node in nodes:
                if key not in get_app_code().found:
                    calls |= {ast.unparse(part.func) for part in ast.walk(node) if isinstance(part, ast.Call)}
                    calls |= {ast.unparse(item) for item in getattr(node, 'decorator_list', ()) if isinstance(item, ast.Name)}
        self.assertIn('re.compile', calls)
        self.assertEqual([], sorted(calls - self.VALUE_CALLS))

    def test_state_that_a_render_reads_has_no_unreviewed_writer(self):
        """Look at module variables, and at the fields of the two objects that outlive a render."""
        code = get_app_code()
        shared_classes = ('project.ProjectManager.', 'tts.TTSEngine.')
        fields = {part.attr for key, nodes in code.found.items() if key.startswith(shared_classes)
                  for node in nodes for part in ast.walk(node)
                  if isinstance(part, ast.Attribute) and ast.unparse(part.value) == 'self'}
        fields -= {key.rpartition('.')[2] for key in code.found}
        self.assertLessEqual({'engine', '_local_custom_model', '_sub_batch_max_items'}, fields)
        writers = set()
        for path in (*APP.glob('*.py'), *(APP / 'routers').glob('*.py')):
            tree = ast.parse(path.read_bytes())
            covered_modules = {bound for node in ast.walk(tree) if isinstance(node, ast.Import)
                               for bound, module, _ in identity._get_imports(node) if code.modules.get(module)}
            for key, node in get_functions(path.stem, tree):
                if key in code.found or {key, key.rpartition('.')[0]} & code.boundaries:
                    continue
                for target in get_changed_targets(node):
                    if isinstance(target, ast.Name):
                        is_shared = f'{path.stem}.{target.id}' in code.found
                    elif isinstance(target, ast.Attribute):
                        owner = ast.unparse(target.value)
                        is_shared = owner in covered_modules or target.attr in fields and (
                            owner != 'self' or key.startswith(shared_classes))
                    else:
                        continue
                    if is_shared:
                        writers.add(key)
        self.assertEqual(sorted(name for names in self.STATE_WRITERS.values() for name in names), sorted(writers))


@lru_cache(maxsize=None)
def get_definition_lines(filename):
    """Return (first line, last line, identity key) for the definitions in an app file, methods first."""
    path = Path(filename)
    if path.parent not in (APP, APP.parent, APP / 'routers'):
        return []
    tree = ast.parse(path.read_bytes())
    nodes = list(get_functions(path.stem, tree))
    for node in tree.body:
        if not isinstance(node, FUNCTIONS):
            names = [node.name] if isinstance(node, ast.ClassDef) else get_assigned_names(node) or ['<import>']
            nodes += [(f'{path.stem}.{name}', node) for name in names]
    return [(min([node.lineno, *(item.lineno for item in getattr(node, 'decorator_list', ()))]), node.end_lineno, key)
            for key, node in nodes]


class RenderTrace:
    """Record which app code runs while a render is active."""

    AUDIO_TYPES = ('AudioSegment', 'Tensor', 'array', 'memoryview', 'ndarray')

    def __init__(self):
        self.covered = set(get_app_code().found)
        self.outside = get_app_code().boundaries | identity._LOG_TEXT_HELPERS | {'an import'}
        self.keys = {}
        self.ran = set()
        self.escaped = {}      # code outside the identity -> the covered code that ran it
        self.samples = set()   # (boundary, type) of audio that crosses a boundary

    def get_key(self, code):
        if code.co_name == '<module>':
            return 'an import'
        place = code.co_filename, code.co_firstlineno
        if place not in self.keys:
            self.keys[place] = next((key for start, end, key in get_definition_lines(place[0])
                                     if start <= place[1] <= end), None)
        return self.keys[place]

    def is_outside(self, key):
        return key is not None and bool({key, key.rpartition('.')[0]} & self.outside)

    def __call__(self, frame, event, value):
        key = self.get_key(frame.f_code) if event in ('call', 'return') else None
        if key is None:
            return
        self.ran.add(key)
        if self.is_outside(key):
            self.add_samples(key, frame, event, value)
        elif event == 'call' and key not in self.covered:
            caller = frame.f_back
            while caller is not None:
                owner = self.get_key(caller.f_code)
                if owner in self.covered:
                    self.escaped[key] = owner
                if owner in self.covered or self.is_outside(owner):
                    return
                caller = caller.f_back

    def add_samples(self, key, frame, event, value):
        code = frame.f_code
        if code.co_name == key.rpartition('.')[2]:
            names = code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
            for item in [value] if event == 'return' else [frame.f_locals.get(name) for name in names]:
                if type(item).__name__ in self.AUDIO_TYPES or isinstance(item, (bytes, bytearray)) and len(item) > 64:
                    self.samples.add((key, type(item).__name__))

    def __enter__(self):
        self.previous = sys.getprofile()
        threading.setprofile(self)
        sys.setprofile(self)
        return self

    def __exit__(self, *_):
        sys.setprofile(self.previous)
        threading.setprofile(self.previous)


class RenderTraceTests(unittest.TestCase):
    """Render through the Editor routes and compare the code that ran with the identity."""

    # Functions that a route hands to the render, to check the owner, to cancel and to show progress.
    CALLBACKS = {'core._audio_task_owner_validation', 'core.update_claimed_task_state', 'editor._set_audio_task_state',
                 'editor.generate_batch_endpoint', 'editor.generate_batch_fast_endpoint'}
    VOICES = {'custom': {'type': 'custom', 'voice': 'Aiden'},
              'clone': {'type': 'clone', 'ref_audio': 'x.wav', 'ref_text': 'Reference.'},
              'lora': {'type': 'lora', 'adapter_path': 'adapter'}}

    def trace_renders(self, kind, modes=('single', 'parallel', 'native'), hidden=()):
        from fastapi import BackgroundTasks
        from tests.test_audio_generation_cancellation import AudioGenerationCancellationTests
        from tests.test_occurrence_pronunciation_generation import rule
        from tests.test_synthesis_window_dispatch import SynthesisWindowDispatchTests
        book = AudioGenerationCancellationTests()
        trace = RenderTrace()
        trace.covered -= set(hidden)

        async def render(mode, indices):
            tasks = BackgroundTasks()
            await book.start(mode, tasks, indices)
            await tasks()

        for mode in modes:
            indices = [0] if mode == 'single' else [0, 1]
            with self.subTest(mode=mode), book.fixture(2) as (root, manager, _, _), \
                    SynthesisWindowDispatchTests().fixture(root, kind, chars=10) as (engine, _, seen, _):
                manager._update_chunk_fields_by_uid('line-0', text='One. Two 1999. Three!', instruct='warm')
                manager._update_chunk_fields_by_uid('line-1', text='Ann Ann', pronunciation_rules=[rule(uid='line-1')])
                manager.engine = engine
                (root / 'voice_config.json').write_text(json.dumps({'NARRATOR': self.VOICES[kind]}))
                with trace:
                    asyncio.run(render(mode, indices))
                rows = manager.load_chunks()
                self.assertEqual(['done'] * len(indices), [rows[index]['status'] for index in indices])
                self.assertNotIn(rows[0]['audio_revision'], (None, 'prior-revision-0'))
                self.assertTrue(seen)
        return trace, {key: owner for key, owner in trace.escaped.items() if key not in self.CALLBACKS}

    def test_renders_run_only_covered_code(self):
        for kind in self.VOICES:
            with self.subTest(kind=kind):
                trace, escaped = self.trace_renders(kind)
                self.assertLessEqual(set(identity._ENTRY_POINTS), trace.ran)
                self.assertEqual({}, escaped)
                self.assertEqual(set(), trace.samples)

    def test_the_trace_reports_code_that_the_identity_misses(self):
        missed = 'speech_text.verbalize_symbols'
        _, escaped = self.trace_renders('custom', ['single'], [missed])
        self.assertEqual({missed: 'speech_text.get_prelexicon_speech_normalization'}, escaped)
