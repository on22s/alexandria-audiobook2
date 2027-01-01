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
import os
from pathlib import Path
import re
import subprocess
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
SHARED_CLASSES = ('project.ProjectManager.', 'tts.TTSEngine.')
WEB_LIBRARIES = {'fastapi', 'pydantic', 'starlette'}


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


def get_import_time_code(name, tree):
    """Yield (identity key, node) for what else an import runs. Methods and functions are above."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            # The body of a class runs at import, also when nothing uses the class.
            yield f'{name}.{node.name}', ast.Module([item for item in node.body if not isinstance(item, FUNCTIONS)], [])
        elif not isinstance(node, FUNCTIONS):
            yield f'{name}.<import>', node


def walk_import_time_code(node):
    """Yield every node that runs at import, so not the body of a function."""
    yield node
    if isinstance(node, (*FUNCTIONS, ast.Lambda)):
        parts = [*getattr(node, 'decorator_list', ()), *node.args.defaults, *filter(None, node.args.kw_defaults)]
    else:
        parts = ast.iter_child_nodes(node)
    for part in parts:
        yield from walk_import_time_code(part)


def get_loaded_modules(tree):
    """Yield (bound name, module, attribute or None) for each import, also through import_module()."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.asname or alias.name.partition('.')[0], alias.name, None
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                yield alias.asname or alias.name, node.module or '', alias.name
        elif (isinstance(node, ast.Call) and ast.unparse(node.func).endswith(('import_module', '__import__'))
                and node.args and isinstance(node.args[0], ast.Constant)):
            yield None, node.args[0].value, None


@lru_cache(maxsize=1)
def get_running_app():
    """Map each file that the running app can import to (name in the identity, tree). Scripts are not in it."""
    files = {path.stem: path for folder in (APP.parent, APP) for path in folder.glob('*.py')}
    files.update(('routers.' + path.stem, path) for path in (APP / 'routers').glob('*.py'))
    found, queue = {}, ['app']
    while queue:
        module = queue.pop()
        if module not in found:
            found[module] = files[module].stem, ast.parse(files[module].read_bytes())
            for _, target, attribute in get_loaded_modules(found[module][1]):
                # `from . import x` and `from routers import x` both name a file in routers.
                queue += {target, 'routers.' + target, f'routers.{attribute}'} & files.keys()
    return found


def get_assigned_names(node):
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else ()
    return [part.id for target in targets for part in ast.walk(target) if isinstance(part, ast.Name)]


def get_changed_targets(node):
    """Yield what code assigns, deletes or changes in place, without any [index]."""
    changing = {'add', 'append', 'appendleft', 'clear', 'discard', 'extend', 'insert', 'move_to_end', 'pop',
                'popitem', 'remove', 'reset', 'set', 'setdefault', 'update'}
    module_names = {name for part in ast.walk(node) if isinstance(part, ast.Global) for name in part.names}
    for part in ast.walk(node):
        if isinstance(part, ast.Call) and ast.unparse(part.func) in ('setattr', 'delattr'):
            name = part.args[1].value if isinstance(part.args[1], ast.Constant) else 'computed'
            target, is_in_place = ast.Attribute(part.args[0], name, ast.Store()), False
        elif isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute) and part.func.attr in changing:
            target, is_in_place = part.func.value, True
        elif isinstance(part, (ast.Name, ast.Attribute, ast.Subscript)) and not isinstance(part.ctx, ast.Load):
            target, is_in_place = part, isinstance(part, ast.Subscript)
        else:
            continue
        while isinstance(target, ast.Subscript):
            target = target.value
        if is_in_place or not isinstance(target, ast.Name) or target.id in module_names:
            yield target


@lru_cache(maxsize=1)
def get_shared_fields():
    """The fields of the two objects that outlive a render."""
    code = get_app_code()
    fields = {part.attr for key, nodes in code.found.items() if key.startswith(SHARED_CLASSES)
              for node in nodes for part in ast.walk(node)
              if isinstance(part, ast.Attribute) and ast.unparse(part.value) == 'self'}
    return fields - {key.rpartition('.')[2] for key in code.found}


def get_state_writers(name, tree):
    """Return "code: target" where code outside the identity writes a variable or a shared field that a render reads.

    A boundary function is outside the identity too, but it runs around every render.
    """
    code, fields, writers = get_app_code(), get_shared_fields(), set()
    imports = list(get_loaded_modules(tree))
    modules = {bound for bound, module, attribute in imports if attribute is None and code.modules.get(module)}
    names = {bound for bound, module, attribute in imports if f'{module}.{attribute}' in code.found}
    names |= {key.partition('.')[2] for key in code.found if key.startswith(name + '.')}
    for key, node in (*get_functions(name, tree), *get_import_time_code(name, tree)):
        if key in code.found:
            continue
        for target in get_changed_targets(node):
            if isinstance(target, ast.Name):
                is_shared = target.id in names
            elif isinstance(target, ast.Attribute):
                owner = ast.unparse(target.value)
                is_shared = owner in modules | names or target.attr in fields and (
                    owner != 'self' or key.startswith(SHARED_CLASSES))
            else:
                continue
            if is_shared:
                writers.add(f'{key}: {ast.unparse(target)}')
    return writers


def get_library(module):
    """Return the name of the library that `module` is in, or None for app code."""
    name = module.partition('.')[0]
    is_app = not name or any((folder / name).is_dir() or (folder / (name + '.py')).is_file() for folder in (APP, APP.parent))
    return None if is_app else name


def get_library_changes(name, tree):
    """Return "code: target" where code outside the identity writes to a library, or calls one at import."""
    code, changes, imports = get_app_code(), set(), {}
    for bound, module, attribute in get_loaded_modules(tree):
        if get_library(module):
            imports[bound] = get_library(module), attribute is None

    def get_root(node):
        while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
            node = node.func if isinstance(node, ast.Call) else node.value
        return imports.get(getattr(node, 'id', None), (None, False))

    def get_label(node):
        return re.sub(r'\(.*\)', '()', ast.unparse(node), flags=re.DOTALL)

    for key, node in (*get_functions(name, tree), *get_import_time_code(name, tree)):
        if key not in code.found:
            for target in get_changed_targets(node):
                library, is_module = get_root(target)
                # os.remove() is a function of a module, not a change in place.
                if library and not (is_module and isinstance(target, ast.Name)):
                    changes.add(f'{key}: {get_label(target)}')
    if code.modules.get(name):
        return changes  # VALUE_CALLS reviews what a covered file calls.
    for part in walk_import_time_code(tree):
        called = [part.func] if isinstance(part, ast.Call) else [
            item for item in getattr(part, 'decorator_list', ()) if not isinstance(item, ast.Call)]
        # The web libraries describe routes and settings at import.
        changes |= {f'{name}.<import>: {get_label(item)}()' for item in called
                    if (library := get_root(item)[0]) and library not in sys.stdlib_module_names | WEB_LIBRARIES}
    return changes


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

    def test_every_import_line_of_a_covered_file_counts(self):
        """The old identity saw these lines too. Importing a module can change what a render uses."""
        for name, line in (('tts', 'import soundfile as unused_library'), ('project', 'from project import unused_name'),
                           ('orsted_chunk_builder', 'import soundfile as unused_library'),
                           ('utils', 'def never_called():\n    import tuning')):
            def edit(module, tree, name=name, line=line):
                if module == name:
                    tree.body += ast.parse(line).body
            with self.subTest(line):
                self.assertNotEqual(get_app_code().get_definitions(), self.read_edited(edit))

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
                     if not key.endswith('.<import lines>') and edited[key] == digest]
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


EFFECT = 'import library\nlibrary.LEVEL = 1\n'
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
        'a constant that is bound inside an expression': {'app': get_app('return LEVEL', 'STEPS = (LEVEL := 1),')},
        'a module that is imported for its effect': {'app': get_app('pass', 'import other'), 'other': EFFECT},
        'a name that is imported for its effect': {
            'app': get_app('pass', 'from other import DONE'), 'other': EFFECT + 'DONE = True\n'},
        'an effect behind another import': {
            'app': get_app('pass', 'import middle'), 'middle': 'import other', 'other': EFFECT},
        'an effect import inside another statement': {
            'app': get_app('pass', 'try:\n    import other\nexcept ImportError:\n    pass'), 'other': EFFECT},
        'an effect import in a function that no render uses': {
            'app': get_app('pass', 'def start():\n    import other'), 'other': EFFECT},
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

    def test_every_import_line_counts_wherever_it_stands(self):
        """What an import runs cannot always be read, so the line itself counts."""
        places = {'at the top': '%s', 'in a try': 'try:\n    %s\nexcept ImportError:\n    pass', 'in an if': 'if value:\n    %s',
                  'in a with': 'with value:\n    %s', 'in an unused class': 'class Unused:\n    %s',
                  'in an unused function': 'def start():\n    %s'}
        for place, code in places.items():
            for line in ('import library', 'import library.part', 'from library import run', 'import tuning',
                         'from tuning import LEVEL', 'import other; print(other)'):
                files = {'tuning': 'LEVEL = 0', 'other': 'LEVEL = 0'}
                with self.subTest(place, line=line):
                    self.assertNotEqual(read_app({**files, 'app': get_app('pass', code % 'pass')}).get_definitions(),
                                        read_app({**files, 'app': get_app('pass', code % line)}).get_definitions())
        # Reading more names from a module, in another order or under another name, is a new line too.
        lines = 'from library import run', 'from library import run, stop', 'from library import run as start'
        self.assertEqual(3, len({str(read_app({'app': get_app('pass', line)}).get_definitions()) for line in lines}))

    def test_a_module_that_is_used_is_not_followed_for_its_effect(self):
        """Its line counts. Whoever adds an effect to it has to pass ReviewTests."""
        files = {'app': get_app('pass', 'import other\ndef unused():\n    return other.LEVEL'), 'other': EFFECT + 'LEVEL = 0'}
        self.assertFalse(self.is_counted(files))
        self.assertNotIn('other', read_app(files).modules)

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
                     'print(*value)', 'print([row for row in value])', 'print({row for row in value})',
                     'print({row: 1 for row in value})', 'print(str(row for row in value))', "print('Rendered', **value)",
                     'print(2 in value)', 'print(2 not in value)', "logger.info('Rendered %s', *value)",
                     "print('Rendered', end=change(value))", 'print((yield value))', 'print((yield from value))', 'print(await value)',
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
        self.path.write_text(source, encoding='utf-8', newline='')
        importlib.invalidate_caches()
        return importlib.import_module(self.NAME)

    def test_the_source_of_the_running_code_survives_a_new_file(self):
        source = 'LEVEL = 1' + self.STAMP
        module = self.load(source)
        self.assertEqual(source.encode(), loaded_module_code.get_loaded_module_source(self.NAME))
        self.path.write_text('LEVEL = 2' + self.STAMP, encoding='utf-8', newline='')
        self.assertEqual(source.encode(), loaded_module_code.get_loaded_module_source(self.NAME))
        module._LOADED_RECOVERY_CODE_SHA256 = 'f' * 64
        self.assertIsNone(loaded_module_code.get_loaded_module_source(self.NAME))

    def test_the_stamp_reads_code_and_leaves_open_alone(self):
        source = 'LEVEL = 1' + self.STAMP
        # Importing a script must not open a data file, and some tests replace open to prove it.
        with patch.object(builtins, 'open', side_effect=AssertionError('file read or write')):
            self.load(source)
        self.assertEqual(source.encode(), loaded_module_code.get_loaded_module_source(self.NAME))

    def test_loaded_source_writes_preserve_lf_bytes_when_default_newline_is_crlf(self):
        # Simulate Windows default newline translation (`\n` -> `\r\n` when newline is omitted).
        real_write_text = Path.write_text

        def windows_write_text(path_self, data, encoding=None, errors=None, newline=None):
            if newline is None:
                data = data.replace('\n', '\r\n')
            return real_write_text(path_self, data, encoding=encoding, errors=errors, newline='')

        with patch.object(Path, 'write_text', windows_write_text):
            self.test_the_source_of_the_running_code_survives_a_new_file()
            self.assertEqual(('LEVEL = 2' + self.STAMP).encode(), self.path.read_bytes())
            for table in (sys.modules, loaded_module_code._LOADED_SOURCES):
                table.pop(self.NAME, None)
            self.test_the_stamp_reads_code_and_leaves_open_alone()

        # Genuine CRLF bytes on disk remain exact bytes and are not silently normalized to LF.
        for table in (sys.modules, loaded_module_code._LOADED_SOURCES):
            table.pop(self.NAME, None)
        source = 'LEVEL = 1' + self.STAMP
        crlf_bytes = source.replace('\n', '\r\n').encode()
        self.path.write_bytes(crlf_bytes)
        importlib.invalidate_caches()
        importlib.import_module(self.NAME)
        self.assertEqual(crlf_bytes, loaded_module_code.get_loaded_module_source(self.NAME))
        self.assertNotEqual(source.encode(), loaded_module_code.get_loaded_module_source(self.NAME))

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
    # Code outside the identity that writes something the render reads, as "code: what it writes".
    STATE_WRITERS = {
        'Drops the engine or the settings, so that the next render gets new ones': (
            'lora.lora_delete_model: project_manager.engine', 'lora.lora_promote_candidate: project_manager.engine',
            'lora.lora_recover_checkpoint_swap: project_manager.engine',
            'lora.lora_rollback_promotion: project_manager.engine',
            'lora.lora_start_training: project_manager.engine',
            'project.ProjectManager.invalidate_config_cache: self._config_cache',
            'project.ProjectManager.invalidate_config_cache: self._config_mtime',
            'project.ProjectManager.reset_engine: self.engine', 'voices.generate_personas: project_manager.engine'),
        'Keeps track of the external or the MLX engine, whose takes get no receipt': (
            'tts.TTSEngine._ensure_external_executor: self._external_calls',
            'tts.TTSEngine._ensure_external_executor: self._external_closed',
            'tts.TTSEngine._ensure_external_executor: self._external_executor',
            'tts.TTSEngine._ensure_external_executor: self._external_pool_lock',
            'tts.TTSEngine._ensure_external_executor: self._gradio_clients',
            'tts.TTSEngine._external_endpoint: self._external_client_next',
            'tts.TTSEngine._external_endpoint: self._external_locks',
            'tts.TTSEngine._external_endpoint: self._gradio_clients',
            'tts.TTSEngine._get_mlx_client: self._mlx_client',
            'tts.TTSEngine._next_external_url: self._external_next',
            'tts.TTSEngine._submit_external: engine._external_calls',
            'tts.TTSEngine._submit_external: self._external_calls',
            'tts.TTSEngine.close_external: self._external_closed'),
        'Serves only the VRAM benchmark or the browser tests': (
            'take_history_fixture.build_fixture_engine: engine._compile_codec_enabled',
            'take_history_fixture.build_fixture_engine: engine._device',
            'take_history_fixture.build_fixture_engine: engine._language',
            'take_history_fixture.build_fixture_engine: engine._max_new_tokens',
            'take_history_fixture.build_fixture_engine: engine._mode',
            'take_history_fixture.build_fixture_engine: engine._speech_verification',
            'take_history_fixture.build_fixture_engine: engine._synthesis_recovery',
            'take_history_fixture.build_fixture_engine: engine._synthesis_windows',
            'tts.TTSEngine.enable_codec_compilation: self._compile_codec_enabled',
            'tts.TTSEngine.set_sub_batch_size: self._sub_batch_max_items'),
        'Sets the pronunciations of a preview or a restore check. Neither saves a take': (
            'pronunciation.ensure_pronunciation_audition: _audition_matcher',),
        'Points its own copy of the project manager at another book': (
            'rudeus_voice_common._get_book_voice_manager: manager.chunks_path',
            'rudeus_voice_common._get_book_voice_manager: manager.voice_config_path'),
        'Remembers which book, script or staged file belongs to the render': (
            'project.ProjectManager._get_status_journal_locked: self._status_journal',
            'project.ProjectManager._read_chunks: self._uids_backfilled',
            'project.ProjectManager._read_chunks: self._uids_content_sha256',
            'project.ProjectManager._read_chunks: self._uids_file_version',
            'project.ProjectManager._save_chunks_locked: self._status_journal',
            'project.ProjectManager._save_chunks_locked: self._uids_backfilled',
            'project.ProjectManager._save_chunks_locked: self._uids_content_sha256',
            'project.ProjectManager._save_chunks_locked: self._uids_file_version',
            'project.ProjectManager.ensure_literal_render_inputs: self._literal_script_policy',
            'project.ProjectManager.ensure_literal_render_inputs: self._literal_script_version',
            'synthesis_workspace.ensure_synthesis_parent_output: _encoding_outputs'),
    }

    def test_every_boundary_still_stops_something(self):
        code = get_app_code()
        self.assertEqual([], sorted(code.boundaries - code.used_boundaries))

    def test_every_boundary_names_the_place_of_its_code(self):
        """#4506: a render trace knows code by the module that holds it, not by the one that passes it on."""
        modules, moved = {}, {}
        for key in sorted(get_app_code().boundaries):
            home = key
            while home.count('.') == 1:  # A method is always in the module of its class.
                module, name = home.split('.')
                code = modules.setdefault(module, None) or identity._AppModule(get_app_source(module))
                modules[module] = code
                if name in code.definitions:
                    break
                (target,) = code.imports[name]
                home = '.'.join(target)
            if home != key:
                moved[key] = home
        self.assertEqual(moved, identity._MOVED_BOUNDARIES)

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

    # The same for libraries, as "code: what it changes".
    LIBRARY_CHANGES = {
        'Shares one local helper between its standalone and package imports': (
            '_local_flat_module.ensure_flat_module_alias: sys.meta_path',
            '_local_flat_module.ensure_flat_module_alias: sys.modules'),
        'Adds a folder of this repository to the places that Python imports from': (
            'alexandria_alignment.load_text_source: sys.path',
            'nanahoshi_epub_markup_cleanup._ensure_head_body_decision: sys.path',
            'alexandria_run_manifest._ensure_app_modules_importable: sys.path',
            'epub_html5._Helper.__init__: sys.path', 'epub_package.<import>: sys.path', 'profiling_benchmark.execute_payload: sys.path',
            'repair_voice_config.<import>: sys.path', 'repair_voice_config.main: sys.path',
            'training_preflight.<import>: sys.path', 'voice_reference.<import>: sys.path'),
        'Changes how a crash is printed': (
            'review_script.<import>: _startup_sys.excepthook', 'review_startup.install_path_free_excepthook: sys.excepthook'),
        'Tells a child process who holds the GPU lock': ('subprocess_ownership.<import>: os.environ',),
        'Turns off the usage reports of ONNX Runtime, which no sound depends on': ('app.<import>: os.environ',),
        'Edits a new XML element': (
            'epub_readaloud._build_epub_readaloud: ET.SubElement().text',
            'norn_readaloud_navigation._prepare_fallback_toc_list: ET.SubElement().text',
            'norn_readaloud_navigation._repair_recovered_nav_links: ET.SubElement().text'),
        'Starts the web server, after every import': ('app.<import>: uvicorn.run()',),
        'Gives os.stat, os.lstat and os.fstat on Windows the volume number and creation time of Python 3.10': (
            'windows_file_identity.ensure_windows_file_identity: os.computed',),
    }
    # Importing these changes no other library.
    LIBRARIES = WEB_LIBRARIES | {
        'PIL', 'ahocorasick', 'aiofiles', 'argostranslate', 'av', 'bs4', 'charset_normalizer', 'ebooklib', 'ftfy',
        'gliner', 'gradio_client', 'h11', 'httpcore2', 'httpx2',
        'huggingface_hub', 'keyring', 'librosa', 'llama_cpp', 'lxml', 'msgspec', 'numpy', 'onnxruntime', 'openai', 'peft', 'psutil', 'pydub',
        'pyloudnorm', 'qwen_tts', 'rapidfuzz', 'regex', 'requests', 'safetensors', 'scipy', 'selectolax', 'soundfile', 'spacy', 'tokenizers', 'torch',
        'transformers', 'triton', 'uvicorn', 'voice_profiler'}

    def test_state_that_a_render_reads_has_no_unreviewed_writer(self):
        fields = get_shared_fields()
        self.assertLessEqual({'engine', '_local_custom_model', '_sub_batch_max_items'}, fields)
        paths = (*APP.glob('*.py'), *(APP / 'routers').glob('*.py'))
        writers = set().union(*(get_state_writers(path.stem, ast.parse(path.read_bytes())) for path in paths),
                              *(get_state_writers(*module) for module in get_running_app().values()))
        self.assertEqual(sorted(name for names in self.STATE_WRITERS.values() for name in names), sorted(writers))

    def test_every_way_to_write_state_is_seen(self):
        write = 'audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT = 9.0'
        lines = (write, "setattr(audio_validation, 'MAXIMUM_SECONDS_PER_SPEECH_UNIT', 9.0)", 'setattr(audio_validation, name, 9.0)',
                 "delattr(audio_validation, 'MAXIMUM_SECONDS_PER_SPEECH_UNIT')", 'del audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT',
                 'speech_policy.SPOKEN_SYMBOLS.clear()', "TABLE['&'] = 'x'", 'TABLE.update(value)', 'TTSEngine.level = 9.0',
                 "setattr(value, 'engine', None)")
        places = {'%s': 'tuning.<import>', 'if value:\n    %s': 'tuning.<import>', 'class Tuning:\n    %s': 'tuning.Tuning',
                  'def start():\n    %s': 'tuning.start', 'class Tuning:\n    def start(self):\n        %s': 'tuning.Tuning.start'}
        imports = 'import audio_validation, speech_policy\nfrom speech_policy import SPOKEN_SYMBOLS as TABLE\nfrom tts import TTSEngine\n'
        for place, key in places.items():
            for line in lines:
                with self.subTest(line, key=key):
                    writers = get_state_writers('tuning', ast.parse(imports + place % line))
                    self.assertEqual([key], [writer.partition(': ')[0] for writer in writers])
        self.assertEqual({'tuning.start: audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT'}, get_state_writers(
            'tuning', ast.parse('def start():\n    import audio_validation\n    ' + write)))
        for name, code, writer in (
                ('speech_policy', "class New:\n    SPOKEN_SYMBOLS['&'] = 'x'", 'speech_policy.New: SPOKEN_SYMBOLS'),
                ('audio_validation', 'class New:\n    global MAXIMUM_SECONDS_PER_SPEECH_UNIT\n    MAXIMUM_SECONDS_PER_SPEECH_UNIT = 9.0',
                 'audio_validation.New: MAXIMUM_SECONDS_PER_SPEECH_UNIT'),
                ('project', 'class ProjectManager:\n    def _read_chunks(self):\n        self.engine._language = value',
                 'project.ProjectManager._read_chunks: self.engine._language')):
            with self.subTest('in a covered file', code=code):
                self.assertEqual({writer}, get_state_writers(name, ast.parse(code)))
        for line in ('level = audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT', 'level = 9.0', 'table = dict(TABLE)',
                     "setattr(value, 'level', 9.0)"):
            with self.subTest(line):
                self.assertEqual(set(), get_state_writers('tuning', ast.parse(imports + line)))

    def test_the_running_app_changes_no_library_without_a_review(self):
        """A changed library function, such as soundfile.write, would change every take without a trace."""
        changes = set().union(*(get_library_changes(*module) for module in get_running_app().values()))
        self.assertEqual(sorted(name for names in self.LIBRARY_CHANGES.values() for name in names), sorted(changes))

    def test_every_library_that_the_running_app_can_import_is_reviewed(self):
        """Some libraries change another one when they are imported, for example to make it faster."""
        found = {library for _, tree in get_running_app().values() for _, module, _ in get_loaded_modules(tree)
                 if (library := get_library(module)) and library not in sys.stdlib_module_names}
        self.assertEqual(sorted(self.LIBRARIES), sorted(found))

    # Covered values allowed to differ between importing render modules alone and importing the whole app (#3802).
    IMPORT_VALUE_CHANGES = {}

    _VALUE_SNAPSHOT_SCRIPT = r"""
import ast
import functools
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import re
import sys
import types
from unittest.mock import patch

mode, out_path, app_dir_str, extra_path, extra_module = sys.argv[1:6]
app_dir = Path(app_dir_str).resolve()
for entry in (str(app_dir.parent), str(app_dir)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
if extra_path and extra_path not in sys.path:
    sys.path.insert(0, extra_path)

import take_code_identity as identity


def get_source(name):
    for folder in (app_dir, app_dir.parent):
        path = folder / (name + '.py')
        if path.is_file():
            return path.read_bytes()
    return None


code = identity._read_take_code(get_source)
covered = sorted(name for name, mod in code.modules.items() if mod is not None)


def digest_text(prefix, text):
    if len(text) <= 240:
        return f'{prefix}:{text}'
    digest = hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()
    return f'{prefix}:len={len(text)}:sha256={digest}:{text[:80]}'


def fingerprint(value, depth=0, seen=frozenset()):
    if isinstance(value, types.ModuleType):
        return f'module:{value.__name__}'
    if isinstance(value, (staticmethod, classmethod)):
        return f'{type(value).__name__}:{fingerprint(value.__func__, depth, seen)}'
    if isinstance(value, property):
        next_seen = seen | {id(value)}
        cls_part = None if type(value) is property else fingerprint(type(value), 0, next_seen)
        payload = repr((
            cls_part,
            fingerprint(value.fget, depth + 1, next_seen),
            fingerprint(value.fset, depth + 1, next_seen),
            fingerprint(value.fdel, depth + 1, next_seen),
        ))
        return digest_text('property', payload)
    if isinstance(value, functools.cached_property):
        next_seen = seen | {id(value)}
        cls_part = None if type(value) is functools.cached_property else fingerprint(type(value), 0, next_seen)
        payload = repr((cls_part, value.attrname, fingerprint(value.func, depth + 1, next_seen)))
        return digest_text('cached_property', payload)
    if isinstance(value, types.CodeType):
        consts = [fingerprint(item, depth + 1, seen) for item in value.co_consts]
        payload = repr((value.co_code, value.co_names, value.co_varnames, value.co_freevars, consts))
        return digest_text('code', payload)
    if isinstance(value, types.FunctionType):
        if id(value) in seen:
            return f'function-cycle:{value.__module__}.{value.__qualname__}'
        next_seen = seen | {id(value)}
        closure = []
        for cell in value.__closure__ or ():
            try:
                closure.append(fingerprint(cell.cell_contents, depth + 1, next_seen))
            except ValueError:
                closure.append('<empty-cell>')
        payload = repr((
            value.__module__,
            value.__qualname__,
            fingerprint(value.__code__, depth + 1, next_seen),
            fingerprint(value.__defaults__, depth + 1, next_seen),
            fingerprint(value.__kwdefaults__, depth + 1, next_seen),
            closure,
        ))
        return digest_text('function', payload)
    if isinstance(value, types.MethodType):
        if id(value) in seen:
            return f'method-cycle:{value.__qualname__}'
        next_seen = seen | {id(value)}
        payload = repr((
            fingerprint(value.__func__, depth + 1, next_seen),
            fingerprint(value.__self__, depth + 1, next_seen),
        ))
        return digest_text('method', payload)
    if isinstance(value, type):
        if depth >= 1 or id(value) in seen:
            return f'class:{value.__module__}.{value.__qualname__}'
        next_seen = seen | {id(value)}
        members = {
            name: fingerprint(member, depth + 1, next_seen)
            for name, member in sorted(vars(value).items())
            if name not in _SKIP_CLASS_DUNDERS
        }
        return digest_text(f'class:{value.__module__}.{value.__qualname__}', json.dumps(members, sort_keys=True))
    if isinstance(value, dict):
        if depth >= 5 or id(value) in seen:
            return 'dict-depth'
        next_seen = seen | {id(value)}
        items = [(fingerprint(k, depth + 1, next_seen), fingerprint(v, depth + 1, next_seen)) for k, v in value.items()]
        return digest_text('dict', repr(items))
    if isinstance(value, (list, tuple)):
        if depth >= 5 or id(value) in seen:
            return f'{type(value).__name__}-depth'
        next_seen = seen | {id(value)}
        items = [fingerprint(item, depth + 1, next_seen) for item in value]
        return digest_text(type(value).__name__, repr(items))
    if isinstance(value, (set, frozenset)):
        if depth >= 5 or id(value) in seen:
            return f'{type(value).__name__}-depth'
        next_seen = seen | {id(value)}
        items = sorted(fingerprint(item, depth + 1, next_seen) for item in value)
        return digest_text(type(value).__name__, repr(items))
    wrapped = getattr(value, '__wrapped__', None)
    if wrapped is not None and wrapped is not value and depth < 2 and id(value) not in seen:
        next_seen = seen | {id(value)}
        return digest_text(
            f'wrapped:{type(value).__module__}.{type(value).__qualname__}',
            fingerprint(wrapped, depth + 1, next_seen),
        )
    text = re.sub(r' at 0x[0-9a-fA-F]+', '', repr(value))
    return digest_text(f'{type(value).__module__}.{type(value).__qualname__}', text)


_MISSING = object()
_SKIP_CLASS_DUNDERS = frozenset((
    '__annotations__',
    '__annotate_func__',
    '__dict__',
    '__doc__',
    '__firstlineno__',
    '__module__',
    '__orig_bases__',
    '__parameters__',
    '__qualname__',
    '__slots__',
    '__static_attributes__',
    '__weakref__',
))
_SKIP_VOLATILE_ATTR_RE = re.compile(r'(?:sys\.(?:modules|argv|path|std\w+)|os\.environ)(?:$|\.)')


def capture_snapshot():
    values = {}
    for key in sorted(code.found):
        mod_name, _, rest = key.partition('.')
        if mod_name not in sys.modules or rest == '<import>':
            continue
        if '.' not in rest:
            raw_mod = vars(sys.modules[mod_name]).get(rest, _MISSING)
            values[key] = '<missing>' if raw_mod is _MISSING else fingerprint(raw_mod)
        else:
            cls_name, _, attr_name = rest.partition('.')
            cls = vars(sys.modules[mod_name]).get(cls_name)
            if cls is not None:
                raw = inspect.getattr_static(cls, attr_name, '<missing>')
                values[key] = fingerprint(raw)
    for mod_name, mod_info in code.modules.items():
        if mod_info is None or mod_name not in sys.modules:
            continue
        mod_dict = vars(sys.modules[mod_name])
        used_names = set()
        attr_nodes = []
        for key, defs in code.found.items():
            if not key.startswith(mod_name + '.'):
                continue
            for node in defs:
                for part in ast.walk(node):
                    if isinstance(part, ast.Name):
                        used_names.add(part.id)
                    elif isinstance(part, ast.Attribute):
                        attr_nodes.append(part)
        for bound, targets in sorted(mod_info.imports.items()):
            if bound not in used_names:
                continue
            if targets and all(attr is not None and _SKIP_VOLATILE_ATTR_RE.match(f'{mod}.{attr}')
                               for mod, attr in targets):
                continue
            raw_import = mod_dict.get(bound, _MISSING)
            values[f'import:{mod_name}:{bound}'] = (
                '<missing>' if raw_import is _MISSING else fingerprint(raw_import, 0)
            )
        for node in attr_nodes:
            attr_path = ast.unparse(node)
            if not re.fullmatch(r'\w+(\.\w+)+', attr_path):
                continue
            if _SKIP_VOLATILE_ATTR_RE.match(attr_path):
                continue
            parts = attr_path.split('.')
            root = mod_dict.get(parts[0])
            if not isinstance(root, types.ModuleType):
                continue
            current = root
            found_attr = True
            for part in parts[1:]:
                if isinstance(current, type):
                    nxt = inspect.getattr_static(current, part, _MISSING)
                    if nxt is _MISSING:
                        found_attr = False
                        break
                    current = nxt
                elif hasattr(current, part):
                    current = getattr(current, part)
                else:
                    found_attr = False
                    break
            if found_attr:
                values[f'lib:{mod_name}:{attr_path}'] = fingerprint(current, 0 if isinstance(current, type) else 1)
    return {
        'meta': {'loaded_app': 'app' in sys.modules, 'loaded_core': 'core' in sys.modules},
        'values': values,
    }


if mode == 'app':
    importlib.import_module('app')
    if extra_module:
        importlib.import_module(extra_module)
    for name in covered:
        importlib.import_module(name)
    result = capture_snapshot()
elif mode == 'render':
    for name in covered:
        importlib.import_module(name)
    if extra_module:
        importlib.import_module(extra_module)
    result = capture_snapshot()
elif mode == 'self_test':
    for name in covered:
        importlib.import_module(name)
    baseline = capture_snapshot()['values']
    audio_validation = sys.modules['audio_validation']
    speech_policy = sys.modules['speech_policy']
    tts = sys.modules['tts']
    orig_max = audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT
    orig_symbols = dict(speech_policy.SPOKEN_SYMBOLS)
    orig_save_wav = tts.TTSEngine.__dict__['_save_wav']
    orig_mode = tts.TTSEngine.__dict__['mode']
    orig_sf_read = tts.sf.read

    def run_case(mutate, restore):
        try:
            mutate()
            after = capture_snapshot()['values']
            return sorted(k for k in baseline if baseline[k] != after.get(k))
        finally:
            restore()

    def restore_max():
        audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT = orig_max

    def restore_symbols():
        speech_policy.SPOKEN_SYMBOLS.clear()
        speech_policy.SPOKEN_SYMBOLS.update(orig_symbols)

    def restore_save_wav():
        tts.TTSEngine._save_wav = orig_save_wav

    def restore_mode():
        tts.TTSEngine.mode = orig_mode

    def restore_sf_read():
        tts.sf.read = orig_sf_read

    def mutate_vars():
        vars(audio_validation)['MAXIMUM_SECONDS_PER_SPEECH_UNIT'] = 9.0

    def mutate_dunder_dict():
        audio_validation.__dict__['MAXIMUM_SECONDS_PER_SPEECH_UNIT'] = 9.0

    def mutate_computed_import():
        mod = importlib.import_module('audio_' + 'validation')
        mod.MAXIMUM_SECONDS_PER_SPEECH_UNIT = 9.0

    def mutate_dict_update():
        dict.update(speech_policy.SPOKEN_SYMBOLS, {'&': 'plus'})

    def mutate_alias_loop():
        for table in (speech_policy.SPOKEN_SYMBOLS,):
            table['&'] = 'plus'

    def mutate_mock_patch():
        patcher = patch.object(audio_validation, 'MAXIMUM_SECONDS_PER_SPEECH_UNIT', 9.0)
        patcher.start()
        return patcher

    def mutate_engine_method():
        tts.TTSEngine._save_wav = staticmethod(str.upper)

    def mutate_property():
        tts.TTSEngine.mode = property(lambda self: 'hijacked')

    def mutate_library_attr():
        tts.sf.read = print

    cases = {
        'vars()': run_case(mutate_vars, restore_max),
        '__dict__': run_case(mutate_dunder_dict, restore_max),
        'computed_import': run_case(mutate_computed_import, restore_max),
        'dict.update()': run_case(mutate_dict_update, restore_symbols),
        'alias_loop': run_case(mutate_alias_loop, restore_symbols),
        'engine_method': run_case(mutate_engine_method, restore_save_wav),
        'property': run_case(mutate_property, restore_mode),
        'library_attr': run_case(mutate_library_attr, restore_sf_read),
    }
    patcher = mutate_mock_patch()
    try:
        after_patch = capture_snapshot()['values']
        cases['mock.patch.object'] = sorted(k for k in baseline if baseline[k] != after_patch.get(k))
    finally:
        patcher.stop()
    result = {'cases': cases}
elif mode == 'descriptor_test':
    for name in covered:
        importlib.import_module(name)
    baseline = capture_snapshot()['values']
    tts = sys.modules['tts']
    audio_pcm_producer = sys.modules['audio_pcm_producer']
    speech_policy = sys.modules['speech_policy']
    speech_text = sys.modules['speech_text']
    argparse = importlib.import_module('argparse')
    os_mod = importlib.import_module('os')
    pathlib_mod = importlib.import_module('pathlib')
    orig_mode = tts.TTSEngine.__dict__['mode']
    orig_seed_step = tts.__dict__['SEED_STEP']
    orig_scene_break = speech_text.__dict__['get_scene_break_text']
    orig_frame_width = audio_pcm_producer.PCMSourceRange.__dict__['frame_width']
    orig_symbols = dict(speech_policy.SPOKEN_SYMBOLS)
    orig_parse_args = argparse.ArgumentParser.__dict__['parse_args']
    orig_ap_init = argparse.ArgumentParser.__dict__['__init__']
    orig_os_path_join = os_mod.path.join
    orig_path_read_bytes = pathlib_mod.Path.__dict__['read_bytes']

    def run_diff(mutate, restore):
        try:
            mutate()
            after = capture_snapshot()['values']
            return sorted(k for k in baseline if baseline[k] != after.get(k))
        finally:
            restore()

    def mutate_tts_mode_fget():
        tts.TTSEngine.mode = property(lambda self: 'hijacked')

    def mutate_tts_mode_fset():
        tts.TTSEngine.mode = property(orig_mode.fget, lambda self, value: None, orig_mode.fdel)

    def mutate_tts_mode_fdel():
        tts.TTSEngine.mode = property(orig_mode.fget, orig_mode.fset, lambda self: None)

    def restore_tts_mode():
        tts.TTSEngine.mode = orig_mode

    def mutate_pcm_frame_width():
        audio_pcm_producer.PCMSourceRange.frame_width = property(lambda self: 999)

    def restore_pcm_frame_width():
        audio_pcm_producer.PCMSourceRange.frame_width = orig_frame_width

    def mutate_argparse_method():
        argparse.ArgumentParser.parse_args = lambda self, *a, **k: None

    def restore_argparse_method():
        argparse.ArgumentParser.parse_args = orig_parse_args

    def mutate_argparse_dunder_init():
        argparse.ArgumentParser.__init__ = lambda self, *a, **k: None

    def restore_argparse_dunder_init():
        argparse.ArgumentParser.__init__ = orig_ap_init

    def mutate_imported_binding():
        vars(tts)['SEED_STEP'] = 999

    def restore_imported_binding():
        vars(tts)['SEED_STEP'] = orig_seed_step

    def mutate_imported_function():
        vars(speech_text)['get_scene_break_text'] = lambda *a, **k: 'hijacked'

    def restore_imported_function():
        vars(speech_text)['get_scene_break_text'] = orig_scene_break

    def mutate_imported_class_method():
        pathlib_mod.Path.read_bytes = lambda self: b'hijacked'

    def restore_imported_class_method():
        pathlib_mod.Path.read_bytes = orig_path_read_bytes

    def mutate_os_path_join():
        os_mod.path.join = lambda *a: 'hijacked'

    def restore_os_path_join():
        os_mod.path.join = orig_os_path_join

    class _NoGetProperty(property):
        def __get__(self, obj, objtype=None):
            raise RuntimeError('__get__ must not be invoked during snapshot')

    class _InheritedBase:
        guarded = _NoGetProperty(lambda self: 1)

    class _InheritedSub(_InheritedBase):
        pass

    class _BoundTarget:
        def first(self):
            return 1

        def second(self):
            return 2

    bound_target = _BoundTarget()

    def mutate_tts_mode_subclass():
        tts.TTSEngine.mode = _NoGetProperty(orig_mode.fget, orig_mode.fset, orig_mode.fdel)

    try:
        speech_policy.SPOKEN_SYMBOLS[('a', 'b')] = 'x'
        tuple_snap_a = capture_snapshot()['values']['speech_policy.SPOKEN_SYMBOLS']
        del speech_policy.SPOKEN_SYMBOLS[('a', 'b')]
        speech_policy.SPOKEN_SYMBOLS[('c', 'd')] = 'x'
        tuple_snap_b = capture_snapshot()['values']['speech_policy.SPOKEN_SYMBOLS']
    finally:
        speech_policy.SPOKEN_SYMBOLS.clear()
        speech_policy.SPOKEN_SYMBOLS.update(orig_symbols)

    inherited_desc = inspect.getattr_static(_InheritedSub, 'guarded')
    result = {
        'cases': {
            'tts_property_fget': run_diff(mutate_tts_mode_fget, restore_tts_mode),
            'tts_property_fset': run_diff(mutate_tts_mode_fset, restore_tts_mode),
            'tts_property_fdel': run_diff(mutate_tts_mode_fdel, restore_tts_mode),
            'pcm_property_fget': run_diff(mutate_pcm_frame_width, restore_pcm_frame_width),
            'descriptor_no_get': run_diff(mutate_tts_mode_subclass, restore_tts_mode),
            'imported_binding': run_diff(mutate_imported_binding, restore_imported_binding),
            'imported_function': run_diff(mutate_imported_function, restore_imported_function),
            'imported_class_method': run_diff(mutate_imported_class_method, restore_imported_class_method),
            'library_class_method': run_diff(mutate_argparse_method, restore_argparse_method),
            'library_class_dunder': run_diff(mutate_argparse_dunder_init, restore_argparse_dunder_init),
            'os_path_attr': run_diff(mutate_os_path_join, restore_os_path_join),
        },
        'tuple_dict_keys': {
            'distinct': tuple_snap_a != tuple_snap_b,
            'has_tuple_depth': 'tuple-depth' in tuple_snap_a or 'tuple-depth' in tuple_snap_b,
            'direct_distinct': fingerprint({('a', 'b'): 1}) != fingerprint({('c', 'd'): 1}),
        },
        'cached_property_distinct': (
            fingerprint(functools.cached_property(lambda self: 1))
            != fingerprint(functools.cached_property(lambda self: 2))
        ),
        'inherited_descriptor_distinct': (
            isinstance(inherited_desc, _NoGetProperty)
            and fingerprint(inherited_desc) != fingerprint(property(lambda self: 1))
        ),
        'bound_method_distinct': (
            fingerprint(bound_target.first) != fingerprint(bound_target.second)
        ),
        'skip_regex': {
            path: bool(_SKIP_VOLATILE_ATTR_RE.match(path))
            for path in (
                'os.path', 'os.path.join', 'os.environ', 'os.environ.get',
                'sys.path', 'sys.path.append', 'sys.modules', 'sys.stdout',
                'os.pathlike', 'sys.path_hooks',
            )
        },
    }
else:
    raise ValueError(f'unknown mode: {mode}')

Path(out_path).write_text(json.dumps(result, sort_keys=True), encoding='utf-8', newline='')
"""

    @classmethod
    def _run_value_snapshot(cls, mode, data_dir, *, extra_path='', extra_module=''):
        out_path = Path(data_dir) / f'snapshot_{mode}_{extra_module or "clean"}.json'
        env = dict(os.environ)
        env.pop('ARGV0', None)
        env['ALEXANDRIA_DATA_DIR'] = str(data_dir)
        env['PYTHONHASHSEED'] = '0'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        completed = subprocess.run(
            [sys.executable, '-c', cls._VALUE_SNAPSHOT_SCRIPT, mode, str(out_path),
             str(APP), extra_path, extra_module],
            cwd=str(APP),
            env=env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=120,
        )
        if completed.returncode != 0:
            raise AssertionError(
                f'value snapshot subprocess ({mode}) failed with rc={completed.returncode}:\n'
                f'{completed.stderr[-2000:]}'
            )
        return json.loads(out_path.read_text(encoding='utf-8'))

    def test_importing_the_app_changes_no_covered_value(self):
        """Compare imported values between render-only and full-app processes (#3802)."""
        with tempfile.TemporaryDirectory() as tmp:
            render = self._run_value_snapshot('render', tmp)
            full_app = self._run_value_snapshot('app', tmp)
        self.assertEqual({'loaded_app': False, 'loaded_core': False}, render['meta'])
        self.assertEqual({'loaded_app': True, 'loaded_core': True}, full_app['meta'])
        render_values = render['values']
        app_values = full_app['values']
        self.assertEqual(set(render_values), set(app_values))
        self.assertLessEqual(
            {'audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT',
             'speech_policy.SPOKEN_SYMBOLS',
             'tts.TTSEngine._save_wav',
             'tts.TTSEngine.mode',
             'audio_pcm_producer.PCMSourceRange.frame_width',
             'import:tts:SEED_STEP',
             'import:speech_text:get_scene_break_text',
             'import:audio_export:Path',
             'lib:tts:sf.read',
             'lib:audio_validation:os.path.join',
             'lib:adapter_checkpoint_transaction:argparse.ArgumentParser'},
            set(render_values),
        )
        opaque_properties = [key for key, val in render_values.items() if '<property object>' in val]
        self.assertEqual([], opaque_properties)
        diffs = {key: (render_values[key], app_values[key])
                 for key in sorted(render_values) if render_values[key] != app_values[key]}
        self.assertEqual(sorted(self.IMPORT_VALUE_CHANGES), sorted(diffs), diffs)

    def test_value_comparison_catches_dynamic_mutations(self):
        """Value snapshots detect dynamic mutations that AST spelling checks miss (#3802)."""
        with tempfile.TemporaryDirectory() as tmp:
            mod_dir = Path(tmp) / 'extra'
            mod_dir.mkdir()
            (mod_dir / 'dynamic_mutation_probe.py').write_text(
                "import audio_validation, speech_policy\n"
                "vars(audio_validation)['MAXIMUM_SECONDS_PER_SPEECH_UNIT'] = 9.0\n"
                "dict.update(speech_policy.SPOKEN_SYMBOLS, {'&': 'plus'})\n",
                encoding='utf-8',
                newline='',
            )
            clean = self._run_value_snapshot('render', tmp)['values']
            mutated = self._run_value_snapshot(
                'render', tmp, extra_path=str(mod_dir), extra_module='dynamic_mutation_probe',
            )['values']
            self._assert_dynamic_self_test(tmp)
        diffs = {key for key in clean if clean[key] != mutated.get(key)}
        self.assertLessEqual(
            {'audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT', 'speech_policy.SPOKEN_SYMBOLS'},
            diffs,
        )

    def _assert_dynamic_self_test(self, data_dir):
        cases = self._run_value_snapshot('self_test', data_dir)['cases']
        expected = {
            'vars()': 'audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT',
            '__dict__': 'audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT',
            'computed_import': 'audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT',
            'mock.patch.object': 'audio_validation.MAXIMUM_SECONDS_PER_SPEECH_UNIT',
            'dict.update()': 'speech_policy.SPOKEN_SYMBOLS',
            'alias_loop': 'speech_policy.SPOKEN_SYMBOLS',
            'engine_method': 'tts.TTSEngine._save_wav',
            'property': 'tts.TTSEngine.mode',
            'library_attr': 'lib:tts:sf.read',
        }
        for label, key in expected.items():
            with self.subTest(label):
                self.assertIn(key, cases[label])

    def test_value_snapshot_tracks_descriptors_tuple_keys_and_library_classes(self):
        """Regression checks for property descriptors, tuple dict keys, library class methods, and skip regex."""
        with tempfile.TemporaryDirectory() as tmp:
            data = self._run_value_snapshot('descriptor_test', tmp)
        cases = data['cases']
        for label, key in (
            ('tts_property_fget', 'tts.TTSEngine.mode'),
            ('tts_property_fset', 'tts.TTSEngine.mode'),
            ('tts_property_fdel', 'tts.TTSEngine.mode'),
            ('pcm_property_fget', 'audio_pcm_producer.PCMSourceRange.frame_width'),
            ('descriptor_no_get', 'tts.TTSEngine.mode'),
            ('imported_binding', 'import:tts:SEED_STEP'),
            ('imported_function', 'import:speech_text:get_scene_break_text'),
            ('imported_class_method', 'import:audio_export:Path'),
            ('library_class_method', 'lib:adapter_checkpoint_transaction:argparse.ArgumentParser'),
            ('library_class_dunder', 'lib:adapter_checkpoint_transaction:argparse.ArgumentParser'),
            ('os_path_attr', 'lib:audio_validation:os.path.join'),
        ):
            with self.subTest(label):
                self.assertIn(key, cases[label])
        self.assertEqual(
            {'distinct': True, 'has_tuple_depth': False, 'direct_distinct': True},
            data['tuple_dict_keys'],
        )
        self.assertTrue(data['cached_property_distinct'])
        self.assertTrue(data['inherited_descriptor_distinct'])
        self.assertTrue(data['bound_method_distinct'])
        self.assertEqual(
            {
                'os.path': False,
                'os.path.join': False,
                'os.environ': True,
                'os.environ.get': True,
                'sys.path': True,
                'sys.path.append': True,
                'sys.modules': True,
                'sys.stdout': True,
                'os.pathlike': False,
                'sys.path_hooks': False,
            },
            data['skip_regex'],
        )

    def test_every_way_to_change_a_library_is_seen(self):
        for line, change in (
                ('import soundfile\nsoundfile.write = quiet', 'soundfile.write'),
                ('import soundfile as sf\nsf.write = quiet', 'sf.write'),
                ("import soundfile\nsetattr(soundfile, 'write', quiet)", 'soundfile.write'),
                ('import soundfile\nsetattr(soundfile, name, quiet)', 'soundfile.computed'),
                ('from soundfile import SoundFile\nSoundFile.write = quiet', 'SoundFile.write'),
                ('import torch\ntorch.backends.cudnn.benchmark = True', 'torch.backends.cudnn.benchmark'),
                ("import os\nos.environ['LEVEL'] = '1'", 'os.environ'),
                ("from os import environ\nenviron.update(LEVEL='1')", 'environ'),
                ('import torch\ntorch.set_num_threads(1)', 'torch.set_num_threads()'),
                ('import torch\nDONE = torch.manual_seed(1)', 'torch.manual_seed()'),
                ('from peft import register\n@register\ndef run():\n    pass', 'register()'),
                ("from peft import register\n@register('x')\ndef run():\n    pass", 'register()'),
                ('from peft import get_level\ndef run(level=get_level()):\n    pass', 'get_level()')):
            with self.subTest(line):
                self.assertEqual({'tuning.<import>: ' + change}, get_library_changes('tuning', ast.parse(line)))
        body = 'def start():\n    import soundfile\n    soundfile.write = quiet'
        self.assertEqual({'tuning.start: soundfile.write'}, get_library_changes('tuning', ast.parse(body)))
        for line in ('import soundfile\nWRITE = soundfile.write', 'import os\nos.remove(value)', 'import re\nWORD = re.compile(value)',
                     'from pydantic import Field\nLEVEL = Field(1)', 'import torch\ndef run():\n    torch.zeros(1)',
                     'import tts\ntts.level = 1'):
            with self.subTest(line):
                self.assertEqual(set(), get_library_changes('tuning', ast.parse(line)))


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
    RELOAD_LOOKUP = '_local_flat_module._ReloadFinder.find_spec'
    # They run in place of os.stat, os.lstat and os.fstat on Windows, and change only a volume number and a time.
    FILE_CALLS = {'windows_file_identity._KeptCall', 'windows_file_identity.get_kept_stat_result',
                  'windows_file_identity.get_kept_volume_number'}

    def __init__(self):
        self.covered = set(get_app_code().found)
        self.outside = (get_app_code().boundaries | set(identity._MOVED_BOUNDARIES.values())
                        | identity._LOG_TEXT_HELPERS | self.FILE_CALLS | {'an import'})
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
        if key == self.RELOAD_LOOKUP:
            # A normal import passes no target and the reload finder must decline it.
            if frame.f_locals['target'] is not None or (event == 'return' and value is not None):
                self.escaped[key] = 'import lookup during render'
            return
        if self.is_outside(key):
            self.add_samples(key, frame, event, value)
        elif event == 'call' and key not in self.covered:
            caller = frame.f_back
            while caller is not None:
                owner = self.get_key(caller.f_code)
                if owner in self.covered:
                    # json_depth.loads_bounded is shared with uncovered route callers that pass
                    # their own json.loads hooks (e.g. object_pairs_hook). Keep walking so an
                    # uncovered hook is blamed on the actual caller, never on loads_bounded itself.
                    if (owner == 'json_depth.loads_bounded'
                            and any(getattr(cb, '__code__', None) is frame.f_code
                                    for cb in caller.f_locals.get('kwargs', {}).values())):
                        caller = caller.f_back
                        continue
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
        self.previous_threads = threading.getprofile()
        # AnyIO 4.17 reuses workers across event loops.
        # AFTER-PY310: use threading.setprofile_all_threads directly (3.12)
        self.set_thread_profiles = getattr(threading, 'setprofile_all_threads', threading.setprofile)
        self.set_thread_profiles(self)
        sys.setprofile(self)
        return self

    def __exit__(self, *_):
        # The all-thread setter also replaces the current thread's hook.
        self.set_thread_profiles(self.previous_threads)
        sys.setprofile(self.previous)


class RenderTraceTests(unittest.TestCase):
    """Render through the Editor routes and compare the code that ran with the identity."""

    # Functions that a route hands to the render, to check the owner, to cancel and to show progress.
    CALLBACKS = {'core._audio_task_owner_validation', 'core.update_claimed_task_state',
                 'ariel_render_errors._set_audio_task_state',
                 'ariel_batch_audio.generate_batch_endpoint',
                 'ariel_batch_audio.generate_batch_fast_endpoint'}
    VOICES = {'custom': {'type': 'custom', 'voice': 'Aiden'},
              'clone': {'type': 'clone', 'ref_audio': 'x.wav', 'ref_text': 'Reference.'},
              'lora': {'type': 'lora', 'adapter_path': 'adapter'}}

    def trace_renders(self, kind, modes=('single', 'parallel', 'native'), hidden=(), voices=None):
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
                (root / 'voice_config.json').write_text(
                    json.dumps(voices or {'NARRATOR': self.VOICES[kind]}), encoding='utf-8', newline='')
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

    def test_a_render_through_a_link_or_another_spelling_runs_only_covered_code(self):
        """#4506: the helpers that read these names moved, and the trace took them for unknown code."""
        voice = self.VOICES['custom']
        for voices, helper in (
                ({'NARRATOR': {'alias_of': 'Storyteller'}, 'Storyteller': voice}, 'get_normalized_speaker_label'),
                ({'Narrator': voice}, 'get_main_speaker_identity_key'),
                ({'Nàrrator': voice}, 'get_speaker_identity_key')):
            with self.subTest(helper):
                trace, escaped = self.trace_renders('custom', ('single',), voices=voices)
                self.assertIn('luke_identity_keys.' + helper, trace.ran)
                self.assertEqual({}, escaped)
                self.assertEqual(set(), trace.samples)

    def test_a_render_with_the_replaced_file_calls_of_windows_runs_only_covered_code(self):
        from tests.test_windows_file_identity import SimulatedWindows
        with SimulatedWindows(with_own_numbers=True):
            trace, escaped = self.trace_renders('custom')
        self.assertLessEqual(RenderTrace.FILE_CALLS, {key.removesuffix('.__call__') for key in trace.ran})
        self.assertEqual({}, escaped)
        self.assertEqual(set(), trace.samples)

    def test_a_render_after_package_reload_traces_file_calls_and_imports(self):
        probe = r'''
import importlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

app_path = str(Path('app').resolve())
sys.path[:] = [entry for entry in sys.path if entry != app_path]
from app import loaded_module_code, silent_word_characters, windows_file_identity

sys.path.insert(0, app_path)
from tests.test_take_code_identity import RenderTrace, RenderTraceTests
import orsted_chunk_builder
from tests.test_windows_file_identity import PYTHON_312, SimulatedWindows

with SimulatedWindows(with_own_numbers=True):
    calls = (os.stat, os.lstat, os.fstat)
    for module in (windows_file_identity, loaded_module_code, silent_word_characters, orsted_chunk_builder):
        assert importlib.reload(module) is module
    with patch.object(windows_file_identity, 'sys', PYTHON_312):
        windows_file_identity.ensure_windows_file_identity()
    assert (os.stat, os.lstat, os.fstat) == calls
    trace, escaped = RenderTraceTests().trace_renders('custom', modes=('single',))
assert RenderTrace.FILE_CALLS <= {key.removesuffix('.__call__') for key in trace.ran}
assert '_local_flat_module._ReloadFinder.find_spec' in trace.ran
assert not escaped, escaped
assert not trace.samples, trace.samples

with RenderTrace() as reload_trace:
    importlib.reload(silent_word_characters)
assert '_local_flat_module._ReloadFinder.find_spec' in reload_trace.escaped
'''
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        env.pop('PYTHONOPTIMIZE', None)
        result = subprocess.run([sys.executable, '-c', probe], cwd=APP.parent, env=env,
                                capture_output=True, encoding='utf-8', timeout=120)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_the_trace_rejects_a_reload_target_or_a_returned_spec(self):
        from types import SimpleNamespace
        from _local_flat_module import _ReloadFinder

        # A successful reload supplies both. Either one alone must trigger review.
        for event, target, value in (('call', identity, None), ('return', None, identity.__spec__)):
            with self.subTest(event=event):
                trace = RenderTrace()
                frame = SimpleNamespace(f_code=_ReloadFinder.find_spec.__code__,
                                        f_locals={'target': target}, f_back=None)
                trace(frame, event, value)
                self.assertIn('_local_flat_module._ReloadFinder.find_spec', trace.escaped)

    def test_the_trace_reports_code_that_the_identity_misses(self):
        missed = 'speech_text.verbalize_symbols'
        _, escaped = self.trace_renders('custom', ['single'], [missed])
        self.assertEqual({missed: 'speech_text.get_prelexicon_speech_normalization'}, escaped)
