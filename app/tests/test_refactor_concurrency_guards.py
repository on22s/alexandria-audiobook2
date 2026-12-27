"""Keep shared state in one owner even when an entry script runs as __main__."""

import ast
import builtins
from collections import Counter
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from tests.lock_watch import HANG_SECONDS, LockOrder
from tests.refactor_bindings import (
    FUNCTIONS, NamespaceWrites, get_binding, get_local_bindings, walk_module_scope,
)

APP = Path(__file__).resolve().parent.parent
OWNERS = {
    'book_state_transaction.py': {'_held_books', '_book_reader', '_warn_missing_saved_binding'},
    'core.py': {'_gpu_lock', '_gpu_leases', '_task_claims', '_saved_book_publications',
                '_request_task_claims', '_script_launch_guard', '_llm_client_cache'},
    'routers/script.py': {'_upload_hash_cache', '_upload_hash_lock', '_upload_dedupe_lock',
                          '_calibre_services', '_calibre_services_lock', '_batch_destination_lock'},
    'routers/editor.py': {'_deleted_chunk_receipts', '_deleted_chunk_receipts_lock'},
    'project.py': {'_chunks_lock', '_config_lock', '_engine_lock', '_literal_policy_lock'},
}
STATE = set().union(*OWNERS.values())
OWNER_MODULES = {path.removesuffix('.py').replace('/', '.') for path in OWNERS}
GPU_IMPORTS = ('routers/editor.py', 'routers/pronunciation_panel.py',
               'routers/scripts_library.py', 'routers/system.py')
SWITCH = 'ensure_book_switch_allowed'
# These scripts already define exceptions and constant tables. Reject new
# shared data, including writes to those tables after initialization.
EXCEPTIONS = {
    'three_pass_generate.py': {'PassExhausted', 'UnreadableCutPlanError', 'SourceCutError'},
    'review_script.py': {'ReviewResumeMisaligned', 'ReviewSourceContradiction'},
}
TABLES = {
    'three_pass_generate.py': {'GENERATION_SETUP_FIELDS', 'MODEL_PROFILE_SETTINGS', 'GAP_PAUSE_MS',
                               'ATTRIBUTION_RESPONSE_SCHEMA', 'STEP_NAMES', '_RANK_BOUNDARY_POLICIES'},
    'review_script.py': {'REVIEW_ANNOTATION_SCHEMA', 'REVIEW_LABEL_SCHEMA'},
}


def get_production_trees():
    # Include new packages and untracked splits. Avoid parsing unrelated files.
    needles = tuple(name.encode() for name in STATE | {SWITCH})
    paths = list(APP.parent.glob('*.py'))
    for folder, dirs, files in os.walk(APP):
        dirs[:] = [d for d in dirs if d not in {
            'tests', 'env', 'venv', 'site-packages', 'node_modules', '__pycache__', 'static'}]
        paths.extend(Path(folder, name) for name in files if name.endswith('.py'))
    for path in paths:
        source = path.read_bytes()
        if any(needle in source for needle in needles) or b'import *' in source:
            name = path.relative_to(APP).as_posix() if path.parent != APP.parent else '../' + path.name
            yield name, ast.parse(source, filename=name)


def get_owner_sites(path, tree):
    """Only unconditional initializers in the owner scope can satisfy the pin."""
    statements = tree.body
    if path == 'project.py':
        statements = [item for cls in tree.body
                      if isinstance(cls, ast.ClassDef) and cls.name == 'ProjectManager'
                      for method in cls.body
                      if isinstance(method, ast.FunctionDef) and method.name == '__init__'
                      if (positional := method.args.posonlyargs + method.args.args)
                      and positional[0].arg == 'self'
                      for item in method.body]
    for stmt in statements:
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets = [stmt.target]
        elif isinstance(stmt, ast.FunctionDef) and stmt.name == '_warn_missing_saved_binding':
            yield stmt
            continue
        else:
            continue
        for target in targets:
            if path == 'project.py':
                if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                        and target.value.id == 'self'):
                    yield target
            elif isinstance(target, ast.Name):
                yield target


def check_owners(trees):
    assignments = Counter()
    imports = Counter()
    for path, tree in trees:
        NamespaceWrites(STATE, f'State owners: {path}', module_only=False).visit(tree)
        sites = set(get_owner_sites(path, tree))
        for node in walk_module_scope(tree, enter_classes=True):
            name = get_binding(node)
            if name in STATE:
                # An import cannot stand in for the actual owner. Check the
                # original names separately, including inside functions.
                if isinstance(node, ast.alias):
                    if node.name not in STATE:
                        raise AssertionError(f'State owners: {path}:{node.lineno} binds imported {name}')
                    continue
                if node not in sites:
                    raise AssertionError(f'State owners: {path}:{node.lineno} binds {name} in the wrong scope')
                assignments[path, name] += 1
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)) and node.attr in STATE:
                if node not in sites:
                    raise AssertionError(f'State owners: {path}:{node.lineno} binds {node.attr} in the wrong scope')
                assignments[path, node.attr] += 1
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del) and node.id in STATE:
                raise AssertionError(f'State owners: deletion in {path}:{node.lineno}')
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if (alias.name == '*' and isinstance(node, ast.ImportFrom)
                            and (node.module or '').removeprefix('app.') in OWNER_MODULES):
                        raise AssertionError(f'State imports: wildcard in {path}:{node.lineno}')
                    if alias.name in STATE:
                        if isinstance(node, ast.Import):
                            raise AssertionError(f'State imports: {path}:{node.lineno} imports {alias.name}')
                        imports[path, node.level, node.module, alias.name, alias.asname] += 1
    expected = Counter((owner, name) for owner, names in OWNERS.items() for name in names)
    allowed = Counter((path, 0, 'core', '_gpu_lock', None) for path in GPU_IMPORTS)
    if imports != allowed:
        raise AssertionError(f'State imports: extra {imports - allowed}, missing {allowed - imports}')
    if assignments != expected:
        raise AssertionError(f'State owners: extra {assignments - expected}, missing {expected - assignments}')


def get_name(node):
    return getattr(node, 'id', getattr(node, 'attr', ''))


def check_table_writes(path, statements, visible, args=None):
    nodes = [node for stmt in statements for node in walk_module_scope(stmt)]
    shared = visible - get_local_bindings(nodes, args) if args is not None else visible.copy()
    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and (
                isinstance(node.value, ast.Name) and node.value.id in shared
                or isinstance(node.value, ast.Attribute) and node.value.attr == 'UNITS'):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            shared.update(target.id for target in targets if isinstance(target, ast.Name))
    for node in nodes:
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            target = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {
                'add', 'append', 'appendleft', 'clear', 'discard', 'extend', 'extendleft', 'insert',
                'pop', 'popleft', 'popitem', 'remove', 'reverse', 'setdefault', 'sort', 'update',
                '__setitem__', '__delitem__'}:
            target = node.func.value
        elif isinstance(node, ast.AugAssign):
            target = node.target
        else:
            continue
        while isinstance(target, ast.Subscript):
            target = target.value
        if (isinstance(target, ast.Name) and target.id in shared
                or isinstance(target, ast.Attribute) and target.attr == 'UNITS'):
            raise AssertionError(f'{path}:{node.lineno} mutation of {get_name(target)}')
    for node in nodes:
        if isinstance(node, FUNCTIONS):
            check_table_writes(path, node.body, shared, node.args)
        elif isinstance(node, ast.ClassDef):
            check_table_writes(path, node.body, shared)


def check_entry_script(path, tree):
    nodes = list(walk_module_scope(tree, enter_classes=True))
    imported = {}

    def qualified(node):
        if isinstance(node, ast.Name):
            return imported.get(node.id, node.id).removeprefix('builtins.')
        if isinstance(node, ast.Attribute):
            return f'{qualified(node.value)}.{node.attr}'
        return ''

    def resolve(node):
        return qualified(node).rpartition('.')[2]

    def is_exception(base):
        name = resolve(base)
        value = getattr(builtins, name, None)
        return (name.endswith(('Error', 'Exception')) or name in EXCEPTIONS[path]
                or isinstance(value, type) and issubclass(value, BaseException))

    def makes_container(value):
        if isinstance(value, ast.Name):
            return value.id in TABLES[path]
        if isinstance(value, ast.Attribute):
            return value.attr == 'UNITS'
        if isinstance(value, ast.Subscript):
            return makes_container(value.value)
        if isinstance(value, (ast.Tuple, ast.BoolOp)):
            items = value.elts if isinstance(value, ast.Tuple) else value.values
            return any(makes_container(item) for item in items)
        if isinstance(value, ast.BinOp):
            return makes_container(value.left) or makes_container(value.right)
        if isinstance(value, ast.IfExp):
            return makes_container(value.body) or makes_container(value.orelse)
        if isinstance(value, ast.Call):
            # A new factory can return shared state under any name. Review
            # it rather than guessing its return type from a blacklist.
            if (isinstance(value.func, ast.Attribute) and value.func.attr == 'join'
                    and isinstance(value.func.value, ast.Constant)):
                return False
            return qualified(value.func) not in {
                'frozenset', 'object', 'os.path.join', 're.compile', 'str',
                'os.environ.get', 'review_startup.ReviewStartupTrace'}
        return isinstance(value, (ast.Dict, ast.Set, ast.List, ast.DictComp, ast.SetComp, ast.ListComp))

    globals_ = set()
    module_nodes = set(walk_module_scope(tree))
    # The only existing mutable class constant is RunProgress.UNITS.
    units = {item for cls in tree.body if path == 'three_pass_generate.py'
             and isinstance(cls, ast.ClassDef) and cls.name == 'RunProgress' for item in cls.body}
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                imported[item.asname or item.name] = f'{node.module}.{item.name}'
        elif isinstance(node, ast.Import):
            for item in node.names:
                root = item.name.partition('.')[0]
                imported[item.asname or root] = item.name if item.asname else root
        if isinstance(node, ast.ClassDef) and node.name not in EXCEPTIONS[path]:
            if any(is_exception(base) for base in node.bases):
                raise AssertionError(f'{path}:{node.lineno} exception {node.name}')
        if isinstance(node, ast.Call) and resolve(node.func) in {
                'Lock', 'RLock', 'Event', 'Condition', 'Semaphore', 'BoundedSemaphore',
                'ContextVar', 'local', 'lru_cache', 'cache', 'allocate_lock', 'Barrier'}:
            raise AssertionError(f'{path}:{node.lineno} shared {resolve(node.func)}')
        if isinstance(node, FUNCTIONS) and any(resolve(d) in {'cache', 'lru_cache'} for d in node.decorator_list):
            raise AssertionError(f'{path}:{node.lineno} cached function {node.name}')
        if isinstance(node, ast.arguments) and any(
                makes_container(value) for value in [*node.defaults, *node.kw_defaults]):
            raise AssertionError(f'{path} function uses a shared container as a default')
        if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = {part.id for target in targets for part in ast.walk(target)
                 if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}
        if node in module_nodes:
            globals_.update(names)
        if isinstance(node.value, (ast.Name, ast.Attribute)):
            for name in names:
                imported[name] = qualified(node.value)
        allowed = TABLES[path] if node in tree.body else {'UNITS'} if node in units else set()
        if makes_container(node.value) and (not names or names - allowed):
            raise AssertionError(f'{path}:{node.lineno} shared container {names}')

    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            raise AssertionError(f'{path}:{node.lineno} shared global {node.names}')
    check_table_writes(path, tree.body, globals_ | TABLES[path])


def get_literal_exports(tree):
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
        elif isinstance(stmt, ast.AnnAssign) or (isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add)):
            target = stmt.target
        else:
            continue
        if (isinstance(target, ast.Name) and target.id == '__all__'
                and isinstance(stmt.value, (ast.List, ast.Tuple))
                and all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in stmt.value.elts)):
            yield from stmt.value.elts


def check_switch_calls(trees):
    count = 0
    for path, tree in trees:
        names = {SWITCH} | {alias.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                            for alias in node.names if alias.name == SWITCH and alias.asname}
        direct_uses = set()
        exported = set(get_literal_exports(tree))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if all(isinstance(target, ast.Name) for target in targets) and get_name(node.value) in names:
                names.update(target.id for target in targets)
                direct_uses.add(node.value)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and get_name(node.func) in names:
                direct_uses.add(node.func)
                count += 1
                if not any(kw.arg == 'hold_task_mutex' and isinstance(kw.value, ast.Constant)
                           and kw.value.value is False for kw in node.keywords):
                    raise AssertionError(f'{path}:{node.lineno} requires hold_task_mutex=False')
        for node in ast.walk(tree):
            # A string lookup (getattr, vars, __dict__) loses the call site.
            if isinstance(node, ast.Constant) and node.value == SWITCH and node not in exported:
                raise AssertionError(f'{path}:{node.lineno} use a direct call with hold_task_mutex=False')
            if (isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load)
                    and get_name(node) in names and node not in direct_uses):
                raise AssertionError(f'{path}:{node.lineno} call {SWITCH} with hold_task_mutex=False')
    return count


# Blocking order on the book-switch and editor paths. Worker commits with
# separate admission fences must opt in with their own order.
ORDER = ('quota', 'dedupe', 'upload hash', 'batch destination', 'admission', 'destination',
         'manifest', 'book', 'library', 'saved book', 'checkpoint', 'state', 'script', 'binding',
         'voices', 'aliases', 'retired history', 'gpu', 'chunks mutex', 'chunks file', 'config file',
         'engine', 'config', 'literal policy', 'deleted receipts')


class RefactorConcurrencyTests(unittest.TestCase):
    def test_state_owners_and_switch_calls(self):
        trees = list(get_production_trees())
        check_owners(trees)
        self.assertGreaterEqual(check_switch_calls(trees), 6)

    def test_reject_extra_state_bindings_and_imports(self):
        # Use a small complete baseline so each example adds just one fault.
        trees = [(path, ast.parse('\n'.join(f'{name} = None' for name in names)))
                 for path, names in OWNERS.items() if path != 'project.py']
        project = 'class ProjectManager:\n    def __init__(self):\n'
        project += '\n'.join(f'        self.{name} = None' for name in OWNERS['project.py'])
        trees.append(('project.py', ast.parse(project)))
        trees.extend((path, ast.parse('from core import _gpu_lock')) for path in GPU_IMPORTS)
        check_owners(trees)
        for source, reason in (
            ('_held_books = ContextVar("second")', 'owners'),
            ('class Copy:\n    def __init__(self): self._chunks_lock = Lock()', 'owners'),
            ('def reset():\n    global _held_books\n    _held_books = None', 'owners'),
            ('if enabled:\n    _upload_hash_lock: Lock = Lock()', 'owners'),
            ('def load():\n    from core import _gpu_lock as gpu', 'imports'),
            ('from book_state_transaction import _book_reader', 'imports'),
            ('from core import *', 'imports'),
            ('del _gpu_lock', 'owners'),
            ('setattr(core, "_gpu_lock", Lock())', 'owners'),
            ('from logging import _lock as _gpu_lock', 'owners'),
            ('import threading as _held_books', 'owners'),
            ('import _gpu_lock', 'imports'),
            ('match x:\n    case {"cache": _upload_hash_cache}: pass', 'owners'),
            ('match x:\n    case {**_calibre_services}: pass', 'owners'),
            ('globals()["_book_reader"] = active', 'owners'),
            ('def change():\n    globals()["_book_reader"] = active', 'owners'),
            ('import core as owner\nvars(owner).update(_gpu_lock=Lock())', 'owners'),
            ('import core\ncore.__dict__["_gpu_lock"] = Lock()', 'owners'),
            ('import core as owner\nname = "_gpu_lock"\nowner.__dict__[name] = other', 'owners'),
            ('name = "_gpu_lock"\nvars(core).update({name: other})', 'owners'),
            ('name = "_gpu_lock"\nsetattr(core, name, other)', 'owners'),
            ('name = "_book_reader"\nglobals().pop(name)', 'owners'),
            ('globals().update({"_book_reader": active})', 'owners'),
            ('import sys\nsys.modules["core"].__dict__["_gpu_lock"] = other', 'owners'),
            ('from app import core as owner\nsetattr(owner, "_gpu_lock", other)', 'owners'),
            ('import core\nns = vars(core)\nns.update(**{"_gpu_lock": other})', 'owners'),
            ('import core\ncore.__dict__.update([("_gpu_lock", other)])', 'owners'),
            ('globals().pop("_book_reader", None)', 'owners'),
            ('vars(core).setdefault("_gpu_lock", other)', 'owners'),
            ('vars(core).__setitem__("_gpu_lock", other)', 'owners'),
            ('import core as owner\nowner.__dict__.__delitem__("_gpu_lock")', 'owners'),
            ('class Copy:\n    _gpu_lock = Lock()', 'owners'),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, reason):
                check_owners([*trees, ('split.py', ast.parse(source))])
        for misplaced in ('class Split:\n    _held_books = None', '_held_books: ContextVar',
                          'if False:\n    _held_books = None', '_held_books += other',
                          'def make():\n    _held_books: ContextVar = other',
                          'try:\n    _held_books = None\nexcept Exception: pass'):
            changed = [(path, ast.parse(ast.unparse(tree).replace('_held_books = None', misplaced))
                        if path == 'book_state_transaction.py' else tree) for path, tree in trees]
            with self.subTest(misplaced=misplaced), self.assertRaisesRegex(AssertionError, 'owners'):
                check_owners(changed)
        for misplaced in ('other._chunks_lock = None', 'self._chunks_lock: Lock',
                          'if False: self._chunks_lock = None', 'self._chunks_lock += other',
                          'def nested(): self._chunks_lock = Lock()'):
            other = ast.parse(project.replace('self._chunks_lock = None', misplaced))
            with self.subTest(misplaced=misplaced), self.assertRaisesRegex(AssertionError, 'owners'):
                check_owners([(path, other if path == 'project.py' else tree) for path, tree in trees])
        check_owners([*trees, ('reader.py', ast.parse('import core\ncurrent = vars(core).get("_gpu_lock")'))])
        check_owners([*trees, ('reader.py', ast.parse('name = "_gpu_lock"\nname = "other"\nvars(core)[name] = value'))])
        positional = ast.parse(project.replace('__init__(self)', '__init__(self, /)'))
        check_owners([(path, positional if path == 'project.py' else tree) for path, tree in trees])

    def test_entry_scripts_keep_only_constant_tables_and_known_exceptions(self):
        for path in EXCEPTIONS:
            check_entry_script(path, ast.parse((APP / path).read_bytes()))
            for source in ('lock = threading.Lock()', 'from contextvars import ContextVar as V\nctx = V("x")',
                           'if enabled:\n    CACHE = {}', 'class Busy(RuntimeError): pass',
                           'rows = make_rows()\ndef write():\n    rows.append(1)',
                           '@functools.cache\ndef memo(): pass', '@lru_cache(8)\ndef memo(): pass',
                           'def run(lock=Lock()): pass', 'def run(*, cache=dict()): pass',
                           'class Shared:\n    lock = threading.RLock()',
                           'class Shared:\n    cache = {}', 'class Shared:\n    rules = dict.fromkeys(keys)',
                           'class Shared:\n    from threading import Lock as make\n    guard = make()',
                           'make = threading.RLock\nguard = make()', 'class End(StopIteration): pass',
                           'class Shared:\n    def run(self, *, cache=[]): pass',
                           'run = lambda rows=({},): rows', 'rows = {} if enabled else None',
                           'pool = tuple(k for k in range(3) if Lock())',
                           'from threading import local as Local\nrequest_cache = Local()',
                           'def run(cache=bytearray()):\n    cache.extend(b"x")',
                           'class Shared:\n    cache = types.SimpleNamespace()',
                           'class Shared:\n    class Inner:\n        cache: object = custom_factory()',
                           'def build():\n    global cache\n    cache = {}',
                           'if ready:\n    import threading as t\n    ctx: object = t.local()',
                           'try:\n    from threading import RLock as make\n    shared = make()\nexcept: pass',
                           'from collections import deque as Q\ndef run(*, rows=Q()): pass',
                           'from collections import deque as object\nCACHE = object()',
                           'values = [] * 2', 'options = defaults or {}',
                           'def run(cache={}): return cache.setdefault(1, 2)'):
                with self.subTest(path=path, source=source), self.assertRaises(AssertionError):
                    check_entry_script(path, ast.parse(source))
            check_entry_script(path, ast.parse('class Run:\n    def run(self):\n        rows = {}\n        lock = Lock()'))
            table = min(TABLES[path])
            with self.assertRaisesRegex(AssertionError, 'mutation'):
                check_entry_script(path, ast.parse(f'{table} = {{}}\ndef f():\n    {table}[0] = 1'))
            with self.assertRaisesRegex(AssertionError, 'mutation'):
                check_entry_script(path, ast.parse(f'def f():\n    data: dict = {table}\n    data.clear()'))
            for source in (
                f'{table} = {{}}\ndef run(options={table}): options.clear()',
                f'{table} = {{}}\nalias = {table}\ndef run(options=alias): options.clear()',
                f'{table} = {{}}\nclass Run:\n    options = {table}',
            ):
                with self.subTest(path=path, source=source), self.assertRaises(AssertionError):
                    check_entry_script(path, ast.parse(source))
            check_entry_script(path, ast.parse(f'{table} = {{}}\ndef run():\n    {table} = {{}}\n    {table}.clear()'))

    def test_shared_table_borrows_and_local_shadows(self):
        for path in EXCEPTIONS:
            table = min(TABLES[path])
            for code in ('alias = TABLE', 'alias: dict = TABLE', 'class C:\n    options = TABLE',
                         'def run(*, options=TABLE): pass', 'def run(options=(TABLE,)): pass',
                         'def run(options=TABLE["rows"]): pass',
                         'from collections import deque as object\ndef run(options=object()): pass',
                         'import collections as c\nobject = c.deque\nshared = object()',
                         'def run():\n    alias = TABLE\n    alias.clear()'):
                with self.subTest(path=path, code=code), self.assertRaises(AssertionError):
                    check_entry_script(path, ast.parse(code.replace('TABLE', table)))
            for code in ('def run(*, options=()): pass', 'def run(options=()): pass',
                         'from builtins import object as sentinel\nEMPTY = sentinel()',
                         'def run(TABLE, /): TABLE.clear()', 'def run(*, TABLE): TABLE.clear()',
                         'def run():\n    TABLE = {}\n    def inner(): TABLE.clear()'):
                with self.subTest(path=path, code=code):
                    check_entry_script(path, ast.parse(code.replace('TABLE', table)))

    def test_switch_requires_explicit_false(self):
        for source in ('core.ensure_book_switch_allowed()', 'ensure_book_switch_allowed(hold_task_mutex=True)',
                       'switch = core.ensure_book_switch_allowed\nswitch()',
                       'getattr(core, "ensure_book_switch_allowed")()',
                       'vars(core)["ensure_book_switch_allowed"]()',
                       'def outer():\n    def inner():\n        import core as c\n        c.ensure_book_switch_allowed()',
                       'if flag:\n    switch: Callable = core.ensure_book_switch_allowed\n    switch()',
                       'from core import ensure_book_switch_allowed as f\nregister(f)',
                       's = core.ensure_book_switch_allowed\nsafe = s\nregister(safe)',
                       'from core import ensure_book_switch_allowed as switch\nswitch(hold_task_mutex=0)',
                       'from functools import partial\nswitch = partial(core.ensure_book_switch_allowed)\nswitch()'):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, 'hold_task_mutex'):
                check_switch_calls([('split.py', ast.parse(source))])
        safe = ast.parse('switch = core.ensure_book_switch_allowed\nswitch(hold_task_mutex=False)')
        self.assertEqual(1, check_switch_calls([('split.py', safe)]))
        safe = ast.parse('switch: Callable = core.ensure_book_switch_allowed\nswitch(hold_task_mutex=False)')
        self.assertEqual(1, check_switch_calls([('split.py', safe)]))
        facade = ast.parse('from core import ensure_book_switch_allowed\n__all__ = ["ensure_book_switch_allowed"]')
        self.assertEqual(0, check_switch_calls([('split.py', facade)]))
        for export in ('__all__ = ("ensure_book_switch_allowed",)',
                       '__all__: list = ["ensure_book_switch_allowed"]',
                       '__all__ = []\n__all__ += ["ensure_book_switch_allowed"]',
                       '__all__ = ()\n__all__ += ("ensure_book_switch_allowed",)'):
            with self.subTest(export=export):
                self.assertEqual(0, check_switch_calls([('facade.py', ast.parse(export))]))
            for use in ('core.ensure_book_switch_allowed()', 'register(core.ensure_book_switch_allowed)',
                        'getattr(core, "ensure_book_switch_allowed")()', 'names = ["ensure_book_switch_allowed"]'):
                with self.subTest(use=use), self.assertRaisesRegex(AssertionError, 'hold_task_mutex'):
                    check_switch_calls([('facade.py', ast.parse(export + '\n' + use))])

    def test_blocking_book_wait_under_gpu_fails_before_entering_the_file_lock(self):
        import book_state_transaction as book

        order = LockOrder(*ORDER)
        real = book.file_lock
        gpu = threading.Lock()

        def watch_book(path, timeout=10):
            return order.watch('book', real(path, timeout=timeout), timeout=timeout)

        @contextmanager
        def try_gpu():
            acquired = gpu.acquire(blocking=False)
            try:
                yield acquired
            finally:
                if acquired:
                    gpu.release()

        with tempfile.TemporaryDirectory() as root, patch.object(book, 'file_lock', watch_book):
            with book.book_operator_locked(root), order.watch('gpu', gpu):
                self.assertTrue(gpu.locked())
            with order.watch('gpu', gpu):
                with book.book_operator_locked(root, timeout=0):
                    pass
                with self.assertRaisesRegex(AssertionError, 'gpu -> book'), book.book_operator_locked(root):
                    self.fail('entered a blocking wait')
            with order.watch('gpu', try_gpu(), timeout=0) as acquired, order.watch('quota', nullcontext(), timeout=0):
                self.assertTrue(acquired)
                with self.assertRaisesRegex(AssertionError, 'gpu -> quota -> book'), book.book_operator_locked(root):
                    self.fail('entered a blocking wait while holding a successful try-lock')
            with order.watch('gpu', nullcontext(False), timeout=0) as acquired, book.book_operator_locked(root):
                self.assertFalse(acquired)
        self.assertEqual([('book',), ('book', 'gpu'), ('gpu',), ('book',)], order.acquisitions)

    def test_tries_remain_held_through_cleanup_and_unwind_on_failure(self):
        order = LockOrder(*ORDER)

        @contextmanager
        def release_with_book_wait():
            try:
                yield
            finally:
                with order.watch('book', nullcontext()):
                    self.fail('entered during cleanup')

        with self.assertRaisesRegex(AssertionError, 'gpu -> book'):
            with order.watch('gpu', release_with_book_wait(), timeout=0):
                pass
        with self.assertRaisesRegex(ValueError, 'bad body'):
            with order.watch('book', nullcontext(), timeout=0), order.watch('gpu', nullcontext()):
                raise ValueError('bad body')
        refused = MagicMock()
        refused.__enter__.side_effect = TimeoutError('busy')
        with self.assertRaisesRegex(TimeoutError, 'busy'), order.watch('gpu', refused, timeout=0):
            self.fail('entered a failed try')
        with order.watch('book', nullcontext()):
            pass
        self.assertEqual([('book', 'gpu'), ('book',)], order.acquisitions)

    def test_same_lock_cannot_wait_again_even_under_an_alias(self):
        order = LockOrder(*ORDER)
        lock = threading.RLock()
        with order.watch('book', lock):
            with self.assertRaisesRegex(AssertionError, 'book -> book'), order.watch('book', threading.Lock()):
                self.fail('equal ranks can still deadlock')
            for name in ('book', 'gpu'):
                with self.subTest(name=name), self.assertRaisesRegex(AssertionError, 'book -> ' + name):
                    with order.watch(name, lock):
                        self.fail('reentered the same lock')
            with order.watch('book', lock, timeout=0):
                pass
        with order.watch('gpu', nullcontext(False), timeout=1), order.watch('book', lock):
            pass
        self.assertEqual([('book',), ('book',)], order.acquisitions)
        self.assertEqual([], LockOrder(*ORDER).acquisitions)

    def test_inverse_wait_does_not_touch_the_lock_or_leak_to_another_thread(self):
        from concurrent.futures import ThreadPoolExecutor

        order = LockOrder(*ORDER)
        lock = MagicMock()

        def acquire_book():
            with order.watch('book', threading.Lock()):
                return order.acquisitions

        with ThreadPoolExecutor(max_workers=1) as pool, order.watch('gpu', threading.Lock()):
            self.assertEqual([('book',)], pool.submit(acquire_book).result(timeout=HANG_SECONDS))
            with self.assertRaisesRegex(AssertionError, 'gpu -> book'), order.watch('book', lock, timeout=1):
                self.fail('entered a blocking wait')
            lock.__enter__.assert_not_called()
        self.assertEqual([('gpu',)], order.acquisitions)

    def test_audio_admission_never_blocks_on_the_book_under_gpu(self):
        import book_state_transaction as book
        import core

        order = LockOrder(*ORDER)

        def watch_admission(root, timeout=10):
            return order.watch('admission', nullcontext(True), timeout=timeout)

        def watch_book(root, timeout=10):
            return order.watch('book', nullcontext(), timeout=timeout)

        with (patch.object(core, '_gpu_lock', order.watch('gpu', threading.Lock())),
              patch.object(core, '_gpu_leases', {}), patch.object(core, 'ensure_active_book_usable'),
              patch.object(core, 'check_global_gpu_lock'),
              patch.object(core, 'ensure_startup_recovery', side_effect=watch_admission) as admission,
              patch.object(book, 'ensure_book_state', side_effect=watch_book) as acquire,
              patch.object(core, 'acquire_task_lease', side_effect=AssertionError('unexpected lease')),
              patch('synthesis_workspace.apply_abandoned_synthesis_workspace_cleanup',
                    side_effect=RuntimeError('stop before lease')),
              self.assertRaisesRegex(RuntimeError, 'stop before lease')):
            core.claim_gpu_task('audio', cpu_only=True)
        admission.assert_called_once()
        acquire.assert_called_once()
        self.assertEqual([('gpu',)], order.acquisitions)
