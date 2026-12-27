"""Keep shared state in one owner even when an entry script runs as __main__."""

import ast
from collections import Counter
from contextlib import nullcontext
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from tests.lock_watch import HANG_SECONDS, LockOrder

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
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def walk_module_scope(tree):
    """Include conditional definitions, but stop before entering local scopes."""
    yield tree
    if isinstance(tree, FUNCTIONS):
        for expression in [*tree.decorator_list, *tree.args.defaults, *tree.args.kw_defaults]:
            if expression is not None:
                yield from walk_module_scope(expression)
    elif not isinstance(tree, (ast.ClassDef, ast.Lambda, ast.comprehension)):
        for child in ast.iter_child_nodes(tree):
            yield from walk_module_scope(child)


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
        if any(needle in source for needle in needles):
            name = path.relative_to(APP).as_posix() if path.parent != APP.parent else '../' + path.name
            yield name, ast.parse(source, filename=name)


def check_owners(trees):
    assignments = Counter()
    imports = Counter()
    for path, tree in trees:
        for node in walk_module_scope(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in STATE:
                assignments[path, node.id] += 1
            if isinstance(node, (*FUNCTIONS, ast.ClassDef)) and node.name in STATE:
                assignments[path, node.name] += 1
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and node.attr in STATE:
                assignments[path, node.attr] += 1
            if isinstance(node, ast.Global) and STATE.intersection(node.names):
                raise AssertionError(f'State owners: global rebinding in {path}:{node.lineno}')
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in STATE:
                        imports[path, node.level, node.module, alias.name, alias.asname] += 1
    expected = Counter((owner, name) for owner, names in OWNERS.items() for name in names)
    if assignments != expected:
        raise AssertionError(f'State owners: extra {assignments - expected}, missing {expected - assignments}')
    allowed = Counter((path, 0, 'core', '_gpu_lock', None) for path in GPU_IMPORTS)
    if imports != allowed:
        raise AssertionError(f'State imports: extra {imports - allowed}, missing {allowed - imports}')


def get_name(node):
    return getattr(node, 'id', getattr(node, 'attr', ''))


def check_entry_script(path, tree):
    aliases = {alias.asname: alias.name for node in walk_module_scope(tree)
               if isinstance(node, ast.ImportFrom) for alias in node.names if alias.asname}

    def resolve(node):
        name = get_name(node)
        return aliases.get(name, name)

    globals_ = set()
    for node in walk_module_scope(tree):
        if isinstance(node, ast.ClassDef) and node.name not in EXCEPTIONS[path]:
            if any(resolve(base).endswith(('Error', 'Exception')) or resolve(base) in EXCEPTIONS[path]
                   for base in node.bases):
                raise AssertionError(f'{path}:{node.lineno} exception {node.name}')
        if isinstance(node, ast.Call) and resolve(node.func) in {
                'Lock', 'RLock', 'Event', 'Condition', 'Semaphore', 'BoundedSemaphore',
                'ContextVar', 'lru_cache', 'cache'}:
            raise AssertionError(f'{path}:{node.lineno} shared {resolve(node.func)}')
        if isinstance(node, FUNCTIONS) and any(resolve(d) in {'cache', 'lru_cache'} for d in node.decorator_list):
            raise AssertionError(f'{path}:{node.lineno} cached function {node.name}')
        if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = {part.id for target in targets for part in ast.walk(target)
                 if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}
        globals_.update(names)
        value = node.value
        if (isinstance(value, (ast.Dict, ast.Set, ast.List, ast.DictComp, ast.SetComp, ast.ListComp))
                or isinstance(value, ast.Call) and resolve(value.func) in {
                    'dict', 'list', 'set', 'defaultdict', 'OrderedDict', 'deque', 'Counter'}):
            if names - TABLES[path]:
                raise AssertionError(f'{path}:{node.lineno} shared container {names}')

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            target = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {
                'add', 'append', 'appendleft', 'clear', 'discard', 'extend', 'extendleft', 'insert',
                'pop', 'popleft', 'popitem', 'remove', 'reverse', 'setdefault', 'sort', 'update'}:
            target = node.func.value
        elif isinstance(node, ast.AugAssign):
            target = node.target
        else:
            continue
        while isinstance(target, ast.Subscript):
            target = target.value
        if isinstance(target, ast.Name) and target.id in globals_:
            raise AssertionError(f'{path}:{node.lineno} mutation of {target.id}')


def check_switch_calls(trees):
    count = 0
    for path, tree in trees:
        names = {SWITCH} | {alias.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                            for alias in node.names if alias.name == SWITCH and alias.asname}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and get_name(node.value) in names:
                names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and get_name(node.func) in names:
                count += 1
                if not any(kw.arg == 'hold_task_mutex' and isinstance(kw.value, ast.Constant)
                           and kw.value.value is False for kw in node.keywords):
                    raise AssertionError(f'{path}:{node.lineno} requires hold_task_mutex=False')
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
        for source, reason in (
            ('_held_books = ContextVar("second")', 'owners'),
            ('class Copy:\n    def __init__(self): self._chunks_lock = Lock()', 'owners'),
            ('def reset():\n    global _held_books\n    _held_books = None', 'owners'),
            ('if enabled:\n    _upload_hash_lock: Lock = Lock()', 'owners'),
            ('def load():\n    from core import _gpu_lock as gpu', 'imports'),
            ('from book_state_transaction import _book_reader', 'imports'),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, reason):
                check_owners([*trees, ('split.py', ast.parse(source))])

    def test_entry_scripts_keep_only_constant_tables_and_known_exceptions(self):
        for path in EXCEPTIONS:
            check_entry_script(path, ast.parse((APP / path).read_bytes()))
            for source in ('lock = threading.Lock()', 'from contextvars import ContextVar as V\nctx = V("x")',
                           'if enabled:\n    CACHE = {}', 'class Busy(RuntimeError): pass',
                           'rows = make_rows()\ndef write():\n    rows.append(1)',
                           '@functools.cache\ndef memo(): pass', '@lru_cache(8)\ndef memo(): pass',
                           'def run(lock=Lock()): pass'):
                with self.subTest(path=path, source=source), self.assertRaises(AssertionError):
                    check_entry_script(path, ast.parse(source))
            table = next(iter(TABLES[path]))
            with self.assertRaisesRegex(AssertionError, 'mutation'):
                check_entry_script(path, ast.parse(f'{table} = {{}}\ndef f():\n    {table}[0] = 1'))

    def test_switch_requires_explicit_false(self):
        for source in ('core.ensure_book_switch_allowed()', 'ensure_book_switch_allowed(hold_task_mutex=True)',
                       'switch = core.ensure_book_switch_allowed\nswitch()',
                       'from core import ensure_book_switch_allowed as switch\nswitch(hold_task_mutex=0)'):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, 'hold_task_mutex'):
                check_switch_calls([('split.py', ast.parse(source))])

    def test_blocking_book_wait_under_gpu_fails_before_entering_the_file_lock(self):
        import book_state_transaction as book

        order = LockOrder(*ORDER)
        real = book.file_lock
        gpu = threading.Lock()

        def watch_book(path, timeout=10):
            return order.watch('book', real(path, timeout=timeout), timeout=timeout)

        with tempfile.TemporaryDirectory() as root, patch.object(book, 'file_lock', watch_book):
            with book.book_operator_locked(root), order.watch('gpu', gpu):
                self.assertTrue(gpu.locked())
            with order.watch('gpu', gpu):
                with book.book_operator_locked(root, timeout=0):
                    pass
                with self.assertRaisesRegex(AssertionError, 'gpu -> book'), book.book_operator_locked(root):
                    self.fail('entered a blocking wait')
        self.assertEqual([('book',), ('book', 'gpu'), ('gpu',)], order.acquisitions)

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
