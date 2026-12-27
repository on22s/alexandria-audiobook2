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
    FUNCTIONS, NamespaceWrites, WriteVisitor, get_assigned_values, get_binding, get_copy_source, get_literal_truth,
    get_operands, walk_module_scope,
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


class TableWrites(WriteVisitor):
    """Follow shared tables and their bound mutators in the caller's scope."""

    methods = {'add', 'append', 'appendleft', 'clear', 'discard', 'extend', 'extendleft', 'insert',
               'pop', 'popleft', 'popitem', 'remove', 'reverse', 'setdefault', 'sort', 'update',
               '__setitem__', '__delitem__', '__ior__', '__iadd__', '__imul__'}
    bound_mutators = {f'{owner}.{method}' for method in methods for owner in ('<table>', '<global>')}
    shallow_sources = {'<table>', '<table>.copy()'}

    def __init__(self, path, module_assignments):
        super().__init__({name: '<table>' for name in TABLES[path]})
        self.path = path
        self.module_assignments = module_assignments

    def _shadow_parameters(self, args):
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
            if arg:
                self.aliases[arg.arg] = f'<local mapping>{id(arg)}'

    def visit_Module(self, node):
        # Track each literal slot that this script can read separately, even
        # after a whole-table copy. None also covers unknown slot names.
        self.possible_keys = {item.value for item in ast.walk(node) if isinstance(item, ast.Constant)} | {None}
        self.possible_keys.update(item.arg for item in ast.walk(node) if isinstance(item, ast.keyword))
        super().visit_Module(node)

    def _set_sequence(self, owner, items):
        # Keep references, not recursively expanded contents. Even a list
        # containing itself can be followed one subscript at a time.
        self.mappings['<sequence>' + owner] = set(enumerate(items))
        return owner

    def _copy_sequence(self, local, source, span=None):
        # A conditional can supply lists of different lengths. Keep each
        # alternative separate so even a negative index picks its own tail.
        token = f'{local}:{source}'
        items = self._get_parts(source)
        if span is None:
            self.mappings[token] = self.mappings.get(source, set())
        elif span.step != 0:
            items = items[span]
        return self._set_sequence(token, items)

    def _get_parts(self, owner):
        entries = self.mappings.get('<sequence>' + owner)
        if entries is not None:
            slots = {}
            for index, value in entries:
                slots.setdefault(index, set()).add(value)
            return tuple(self._get_choice(slots[index]) for index in sorted(slots))
        return None

    def _get_item(self, owner, key):
        return self._get_choice(self._get_value_origins(owner, key) or {''})

    def _get_rest(self, owner, excluded):
        token = f'<local mapping>rest{len(self.mappings)}'
        self.mappings[token] = {(key, value) for key, value in self._get_source_keys(owner) if key not in excluded}
        return token

    def _get_star(self, items):
        return self._set_sequence(f'<local mapping>star{len(self.mappings)}', items)

    def _record_borrow(self, owner, keys):
        if owner.startswith('<local mapping>') and keys:
            self.mappings[owner] = self.mappings.get(owner, set()) | keys

    def _get_origins(self, node, key=None):
        return {self._get_origin(source, key) for source in self._get_sources(self.get_dotted(node))}

    def _get_origin(self, source, key):
        owner, dot, attribute = source.partition('.')
        if owner in self.mappings and self._get_value_origins(owner, key):
            return '<table>.copy()' + dot + attribute
        return source

    def _get_value_origins(self, owner, key):
        if owner in self.shallow_sources:
            return {'<table>'}
        entries = self.mappings.get('<sequence>' + owner)
        if entries is None:
            entries = self.mappings.get(owner, ())
        elif isinstance(key, int) and key < 0:
            key += len(self._get_parts(owner))
        return {source for slot, origin in entries if key is None or slot == key
                for source in self._get_sources(origin)}

    def _get_source_keys(self, source):
        source = source.removeprefix('<items>').removeprefix('<pair>')
        if source in self.shallow_sources:
            return {(key, '<table>') for key in self.possible_keys}
        return self.mappings.get(source, ())

    def _is_container_origin(self, source):
        return source in self.shallow_sources or (source.startswith('<local mapping>') and '.' not in source)

    def _get_slot_keys(self, current, key, value, *, definite=True):
        # A borrowed object and a private container that holds borrowed
        # objects have different mutation rules.
        # Keep local containers even before they borrow from the schema.
        # Shallow copies still see writes through an alias to that container.
        origins = {source for source in self._get_sources(self.get_dotted(value))
                   if self._is_container_origin(source)}
        fresh = isinstance(value, (ast.List, ast.Dict, ast.Set))
        if isinstance(value, ast.Call):
            func = self.get_dotted(value.func)
            fresh = func in {'list', 'dict', 'set', 'copy.copy', 'copy.deepcopy'} or func.endswith('.copy')
        if definite and key is not None and (origins or fresh):
            current = {entry for entry in current if entry[0] != key}
        keys = self.possible_keys if key is None else {key}
        return current | {(slot, origin) for slot in keys for origin in origins}

    def _get_pair_keys(self, current, pair, *, definite=True):
        if isinstance(pair, (ast.Tuple, ast.List)) and len(pair.elts) == 2:
            key, value = pair.elts
            return self._get_slot_keys(current, self._get_key(key), value, definite=definite)
        for source in self._get_sources(self.get_dotted(pair)):
            if source.startswith('<pair>'):
                current = current.union(self._get_source_keys(source))
        return current

    def _get_comprehension_keys(self, current, node):
        # Forwarding unchanged (key, value) pairs preserves any private
        # slots on a local copy. A transformed key may address any slot.
        first = node.generators[0]
        if len(node.generators) == 1 and isinstance(first.target, (ast.Tuple, ast.List)):
            pair = (node.key, node.value) if isinstance(node, ast.DictComp) else getattr(node.elt, 'elts', ())
            if (len(pair) == len(first.target.elts) == 2
                    and all(isinstance(a, ast.Name) and isinstance(b, ast.Name) and a.id == b.id
                            for a, b in zip(pair, first.target.elts, strict=True))
                    and not first.ifs):
                return self._get_borrowed_keys(first.iter, current)
        outer = self.aliases
        self.aliases = outer.copy()
        try:
            definite = True
            for generator in node.generators:
                truth = get_literal_truth(generator.iter)
                if truth is False or any(get_literal_truth(test) is False for test in generator.ifs):
                    return current
                if truth is None or generator.ifs:
                    definite = False
                self._bind_iteration(generator.target, generator.iter)
            if isinstance(node, ast.DictComp):
                return self._get_slot_keys(current, self._get_key(node.key), node.value, definite=definite)
            return self._get_pair_keys(current, node.elt, definite=definite)
        finally:
            self.aliases = outer

    def _get_borrowed_keys(self, value, current=frozenset()):
        # Follow writes in order. A later literal pair can supersede an
        # earlier borrow, including a borrow through ** or a dictionary union.
        if isinstance(value, ast.Dict):
            for key, item in zip(value.keys, value.values, strict=True):
                if key is None:
                    current = self._get_borrowed_keys(item, current)
                else:
                    current = self._get_slot_keys(current, self._get_key(key), item)
        elif isinstance(value, (ast.Tuple, ast.List)):
            for pair in value.elts:
                if isinstance(pair, ast.Starred):
                    current = self._get_borrowed_keys(pair.value, current)
                else:
                    current = self._get_pair_keys(current, pair)
        elif isinstance(value, (ast.DictComp, ast.GeneratorExp, ast.ListComp)):
            return self._get_comprehension_keys(current, value)
        elif isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr):
            return self._get_borrowed_keys(value.right, self._get_borrowed_keys(value.left, current))
        elif isinstance(value, ast.Call) and self.get_dotted(value.func) == 'dict':
            return self._get_update_keys(value, current)
        else:
            for source in self._get_sources(self.get_dotted(value)):
                current = current.union(self._get_source_keys(source))
        return current

    def _get_update_keys(self, call, current=frozenset()):
        # Keyword arguments overwrite the positional mapping or iterable.
        if call.args:
            current = self._get_borrowed_keys(call.args[0], current)
        for kw in call.keywords:
            if kw.arg is None:
                current = self._get_borrowed_keys(kw.value, current)
            else:
                current = self._get_slot_keys(current, kw.arg, kw.value)
        return current

    def get_dotted(self, node):
        local = f'<local mapping>{id(node)}'
        if isinstance(node, ast.Attribute):
            if node.attr == 'UNITS':
                return '<table>'
            return self._get_choice({f'{owner}.{node.attr}'
                                     for owner in self._get_sources(self.get_dotted(node.value))})
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            # Keep positional references separate from the key/value view
            # used by dict(pairs). Resolve each nested literal only once.
            if '<sequence>' + local in self.mappings:
                return local
            if isinstance(node, (ast.List, ast.Tuple)):
                self.mappings[local] = self._get_borrowed_keys(node)
            return self._set_sequence(local, (self.get_dotted(item) for item in node.elts))
        if (isinstance(node, (ast.Dict, ast.DictComp, ast.GeneratorExp, ast.ListComp))
                or isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr)):
            self.mappings[local] = self._get_borrowed_keys(node)
            return local
        if isinstance(node, (ast.IfExp, ast.BoolOp)):
            return self._get_choice({origin for value in get_operands(node, results_only=True)
                                     for origin in self._get_sources(self.get_dotted(value))})
        if isinstance(node, ast.Subscript):
            key = self._get_key(node.slice)
            origins = set()
            for owner in self._get_sources(self.get_dotted(node.value)):
                if '<sequence>' + owner in self.mappings and isinstance(node.slice, ast.Slice):
                    bounds = node.slice.lower, node.slice.upper, node.slice.step
                    span = slice(*(n if isinstance(n := self._get_key(bound), int) else None for bound in bounds))
                    origins.add(self._copy_sequence(local, owner, span))
                elif owner.startswith(('<items>', '<values>')) and isinstance(node.slice, ast.Slice):
                    origins.add(owner)
                elif owner.startswith('<items>'):
                    origins.add('<pair>' + owner.removeprefix('<items>'))
                elif owner.startswith('<values>'):
                    origins.update(self._get_value_origins(owner.removeprefix('<values>'), None))
                elif owner.startswith('<pair>') and key in (1, -1):
                    origins.update(self._get_value_origins(owner.removeprefix('<pair>'), None))
                else:
                    borrowed = self._get_value_origins(owner, key)
                    if borrowed and isinstance(node.slice, ast.Slice) and isinstance(node.ctx, ast.Load):
                        borrowed = {'<table>.copy()'}
                    origins.update(borrowed)
            if origins:
                return self._get_choice(origins)
        if isinstance(node, ast.Call):
            key = self._get_key(node.args[0]) if node.args else None
            return self._get_choice({self._get_call_origin(source, key, node, local)
                                     for source in self._get_sources(self.get_dotted(node.func))})
        return super().get_dotted(node)

    def _get_call_origin(self, source, key, node, local):
        source_owner, _, source_method = source.rpartition('.')
        if source_method in {'items', 'values'} and not (node.args or node.keywords):
            return f'<{source_method}>' + source_owner
        if source_method == 'popitem' and self._get_value_origins(source_owner, None):
            self._record_borrow(local, self._get_source_keys(source_owner))
            return '<pair>' + local
        if source_method in {'get', 'setdefault', 'pop', '__getitem__'}:
            origins = self._get_value_origins(source_owner, key)
            if source_method != '__getitem__' and len(node.args) == 2:
                origins |= {origin for origin in self._get_sources(self.get_dotted(node.args[1]))
                            if self._is_container_origin(origin)}
            if origins:
                return self._get_choice(origins)
        func = self._get_origin(source, key).removeprefix('builtins.')
        owner, _, method = func.rpartition('.')
        if func in {'list', 'tuple', 'set'} and not node.args:
            return self._set_sequence(local, ())
        if source_method == 'copy' and not (node.args or node.keywords):
            sources = {source_owner}
        elif func in {'copy.copy', 'list.copy', 'set.copy', 'list', 'tuple', 'set'}:
            sources = self._get_sources(self.get_dotted(get_copy_source(node)))
        else:
            sources = set()
        copies = {self._copy_sequence(local, src) for src in sources if '<sequence>' + src in self.mappings}
        if copies:
            return self._get_choice(copies)
        if owner in self.shallow_sources and method == 'copy' and not (node.args or node.keywords):
            self._record_borrow(local, self._get_source_keys(source_owner))
            return local
        if func == 'dict':
            self._record_borrow(local, self._get_update_keys(node))
            return local
        if func in {'copy.copy', 'dict.copy'}:
            self._record_borrow(local, self._get_borrowed_keys(get_copy_source(node)))
            return local
        if func in {'list', 'tuple'} and len(node.args) == 1:
            # Materializing a view keeps its current values even if the
            # original dictionary later replaces the entire slot.
            views = set()
            for source in self._get_sources(self.get_dotted(node.args[0])):
                if source.startswith(('<items>', '<values>')):
                    kind, _, origin = source.partition('>')
                    self._record_borrow(local, self._get_source_keys(origin))
                    views.add(kind + '>' + local)
            if views:
                return self._get_choice(views)
            self._record_borrow(local, self._get_borrowed_keys(node.args[0]))
        # A factory or argument can supply a private mapping to update later.
        return local

    def _may_interrupt(self, stmt):
        # Replacing a literal slot on a known local dictionary needs no
        # user call. A preceding call in a with block may still have failed.
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.value, (ast.List, ast.Dict)):
            target = stmt.targets[0]
            if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                    and self._get_key(target.slice) is not None and get_literal_truth(stmt.value) is False
                    and self.get_dotted(target.value) in self.mappings):
                return False
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            method = call.func
            if (isinstance(method, ast.Attribute) and method.attr == 'update'
                    and isinstance(method.value, ast.Name) and self.get_dotted(method.value) in self.mappings):
                # Only treat a valid update from literal values as infallible.
                try:
                    dict(*(ast.literal_eval(arg) for arg in call.args),
                         **{kw.arg: ast.literal_eval(kw.value) for kw in call.keywords})
                except (ValueError, TypeError):
                    return True
                return False
        return super()._may_interrupt(stmt)

    def visit_Assign(self, node):
        super().visit_Assign(node)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Subscript):
                key = self._get_key(target.slice)
                owners = self._get_sources(self.get_dotted(target.value))
                for owner in owners:
                    if owner.startswith('<local mapping>'):
                        if '<sequence>' + owner in self.mappings and isinstance(key, int):
                            current = self.mappings['<sequence>' + owner]
                            index = key if key >= 0 else key + len(self._get_parts(owner))
                            if len(owners) == 1:
                                current = {item for item in current if item[0] != index}
                            self.mappings['<sequence>' + owner] = current | {(index, self.get_dotted(node.value))}
                        else:
                            current = self.mappings.get(owner, set())
                            self.mappings[owner] = self._get_slot_keys(current, key, node.value, definite=len(owners) == 1)
        # A module initializer owns its result. Preserve method aliases so
        # that calls from a later function still point at the original table.
        for name in self.module_assignments.get(node, ()):
            if not self._get_sources(self.aliases.get(name, '')) & self.bound_mutators:
                self.aliases[name] = '<table>' if name in TABLES[self.path] else '<global>'

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def _bind_iteration(self, target, iterable):
        bindings = {}
        for source in self._get_sources(self.get_dotted(iterable)):
            if source.startswith('<items>'):
                owner = source.removeprefix('<items>')
                if isinstance(target, ast.Name):
                    bindings.setdefault(target.id, set()).add('<pair>' + owner)
                elif isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == 2:
                    value = target.elts[1]
                    if isinstance(value, ast.Name):
                        bindings.setdefault(value.id, set()).update(self._get_value_origins(owner, None))
            elif source.startswith('<values>') and isinstance(target, ast.Name):
                owner = source.removeprefix('<values>')
                bindings.setdefault(target.id, set()).update(self._get_value_origins(owner, None))
        super()._bind_iteration(target, iterable)
        for name, origins in bindings.items():
            if origins:
                self.aliases[name] = self._get_choice(origins)

    def visit_arguments(self, node):
        for value in (*node.defaults, *node.kw_defaults):
            if self._get_origins(value) & ({'<table>'} | self.bound_mutators):
                raise AssertionError(f'{self.path}:{value.lineno} shared table as a default')
        self.generic_visit(node)

    def visit_Call(self, node):
        callees = self._get_sources(self.get_dotted(node.func))
        if callees & self.bound_mutators:
            raise AssertionError(f'{self.path}:{node.lineno} mutation through {get_name(node.func)}')
        self.generic_visit(node)
        for func in callees:
            owner, _, method = func.rpartition('.')
            if not owner.startswith('<local mapping>'):
                continue
            current = self.mappings.get(owner, set())
            if method in {'append', 'add'} and len(node.args) == 1:
                items = self._get_parts(owner)
                if items is not None:
                    self._set_sequence(owner, (*items, self.get_dotted(node.args[0])))
            elif method in {'update', '__ior__'}:
                updated = self._get_update_keys(node, current)
                self.mappings[owner] = updated if len(callees) == 1 else current | updated
            elif method in {'setdefault', '__setitem__'} and len(node.args) == 2:
                self.mappings[owner] = self._get_slot_keys(
                    current, self._get_key(node.args[0]), node.args[1],
                    definite=method == '__setitem__' and len(callees) == 1)

    def visit_Subscript(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)) and self._get_origins(node.value) & {'<table>', '<global>'}:
            raise AssertionError(f'{self.path}:{node.lineno} mutation of {get_name(node.value)}')
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        if '<table>' in self._get_origins(node.target):
            raise AssertionError(f'{self.path}:{node.lineno} mutation of {get_name(node.target)}')
        self.generic_visit(node)
        if isinstance(node.op, ast.BitOr) and isinstance(node.target, ast.Name):
            owners = self._get_sources(self.get_dotted(node.target))
            for owner in owners:
                if owner.startswith('<local mapping>'):
                    current = self.mappings.get(owner, set())
                    updated = self._get_borrowed_keys(node.value, current)
                    self.mappings[owner] = updated if len(owners) == 1 else current | updated


def check_entry_script(path, tree):
    def qualified(node, imported):
        if isinstance(node, ast.Name):
            return imported.get(node.id, node.id).removeprefix('builtins.')
        if isinstance(node, ast.Attribute):
            return f'{qualified(node.value, imported)}.{node.attr}'
        return ''

    def resolve(node, imported):
        return qualified(node, imported).rpartition('.')[2]

    def is_exception(base, imported):
        name = resolve(base, imported)
        value = getattr(builtins, name, None)
        return (name.endswith(('Error', 'Exception')) or name in EXCEPTIONS[path]
                or isinstance(value, type) and issubclass(value, BaseException))

    def makes_container(value, imported):
        if isinstance(value, ast.Name):
            return value.id in TABLES[path]
        if isinstance(value, ast.Attribute):
            return value.attr == 'UNITS'
        if isinstance(value, ast.Subscript):
            return makes_container(value.value, imported)
        if isinstance(value, (ast.Tuple, ast.BoolOp)):
            items = value.elts if isinstance(value, ast.Tuple) else value.values
            return any(makes_container(item, imported) for item in items)
        if isinstance(value, ast.BinOp):
            return makes_container(value.left, imported) or makes_container(value.right, imported)
        if isinstance(value, ast.IfExp):
            return makes_container(value.body, imported) or makes_container(value.orelse, imported)
        if isinstance(value, ast.Call):
            # A new factory can return shared state under any name. Review
            # it rather than guessing its return type from a blacklist.
            if (isinstance(value.func, ast.Attribute) and value.func.attr == 'join'
                    and isinstance(value.func.value, ast.Constant)):
                return False
            return qualified(value.func, imported) not in {
                'frozenset', 'object', 'os.path.join', 're.compile', 'str',
                'os.environ.get', 'review_startup.ReviewStartupTrace'}
        return isinstance(value, (ast.Dict, ast.Set, ast.List, ast.DictComp, ast.SetComp, ast.ListComp))

    module_assignments = {}
    # The only existing mutable class constant is RunProgress.UNITS.
    units = {item for cls in tree.body if path == 'three_pass_generate.py'
             and isinstance(cls, ast.ClassDef) and cls.name == 'RunProgress' for item in cls.body}
    module_imports = {}

    def check_scope(body, imported):
        for node in (item for stmt in body for item in walk_module_scope(stmt)):
            if isinstance(node, ast.ImportFrom):
                for item in node.names:
                    imported[item.asname or item.name] = f'{node.module}.{item.name}'
            elif isinstance(node, ast.Import):
                for item in node.names:
                    root = item.name.partition('.')[0]
                    imported[item.asname or root] = item.name if item.asname else root
            if isinstance(node, ast.ClassDef):
                if node.name not in EXCEPTIONS[path] and any(is_exception(base, imported) for base in node.bases):
                    raise AssertionError(f'{path}:{node.lineno} exception {node.name}')
                check_scope(node.body, module_imports.copy())
            if isinstance(node, ast.Call) and resolve(node.func, imported) in {
                    'Lock', 'RLock', 'Event', 'Condition', 'Semaphore', 'BoundedSemaphore',
                    'ContextVar', 'local', 'lru_cache', 'cache', 'allocate_lock', 'Barrier'}:
                raise AssertionError(f'{path}:{node.lineno} shared {resolve(node.func, imported)}')
            if isinstance(node, FUNCTIONS) and any(
                    resolve(decorator, imported) in {'cache', 'lru_cache'} for decorator in node.decorator_list):
                raise AssertionError(f'{path}:{node.lineno} cached function {node.name}')
            if isinstance(node, ast.arguments) and any(
                    makes_container(value, imported) for value in [*node.defaults, *node.kw_defaults]):
                raise AssertionError(f'{path} function uses a shared container as a default')
            if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {part.id for target in targets for part in ast.walk(target)
                     if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}
            if imported is module_imports:
                module_assignments[node] = names
            allowed = TABLES[path] if node in tree.body else {'UNITS'} if node in units else set()
            if makes_container(node.value, imported) and (not names or names - allowed):
                raise AssertionError(f'{path}:{node.lineno} shared container {names}')
            bindings = {name: qualified(value, imported) for target in targets
                        for name, value in get_assigned_values(target, node.value)
                        if isinstance(value, (ast.Name, ast.Attribute))}
            imported.update(bindings)

    check_scope(tree.body, module_imports)

    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            raise AssertionError(f'{path}:{node.lineno} shared global {node.names}')
    TableWrites(path, module_assignments).visit(tree)


def get_literal_sequence(node):
    if isinstance(node, (ast.List, ast.Tuple)) and all(
            isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts):
        return type(node), node.elts
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left_type, left = get_literal_sequence(node.left)
        right_type, right = get_literal_sequence(node.right)
        if left_type is not None and left_type is right_type:
            return left_type, [*left, *right]
    return None, ()


def get_literal_exports(tree):
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
        elif isinstance(stmt, ast.AnnAssign) or (isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add)):
            target = stmt.target
        else:
            continue
        if isinstance(target, ast.Name) and target.id == '__all__':
            yield from get_literal_sequence(stmt.value)[1]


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
            ('import core\nchanges = {"_gpu_lock": other}\nvars(core).update(changes)', 'owners'),
            ('import core\nchanges = {"_gpu_lock": other}\nvars(core).update(changes.items())', 'owners'),
            ('changes = {"_gpu_lock": other}\nvars(core).update(changes if enabled else {})', 'owners'),
            ('changes = {"_gpu_lock": other}\nvars(core).update(changes or {})', 'owners'),
            ('changes = {"_gpu_lock": other}\nvars(core).update({} or changes)', 'owners'),
            ('changes = {"_gpu_lock": other}\nvars(core).update([*changes.items()])', 'owners'),
            ('changes = {}\nview = changes.items()\nselected = changes if enabled else {}\n'
             'selected.update(_gpu_lock=other)\nvars(core).update(view)', 'owners'),
            ('ns = vars(core) if enabled else {}\nns["_gpu_lock"] = other', 'owners'),
            ('ns = vars(core) if enabled else {}\nchanges = {"_gpu_lock": other}\nns |= changes', 'owners'),
            ('edits = {}\nselected = edits if enabled else {}\nselected |= {"_gpu_lock": other}\n'
             'vars(core).update(edits)', 'owners'),
            ('mod = core if enabled else proxy\nmod._gpu_lock = other', 'owners'),
            ('mod = core if enabled else proxy\nvars(mod).update(_gpu_lock=other)', 'owners'),
            ('mod = core if enabled else proxy\nmod.__dict__["_gpu_lock"] = other', 'owners'),
            ('mod = core if enabled else proxy\ndelattr(mod, "_gpu_lock")', 'owners'),
            ('name = "_gpu_lock" if enabled else "safe"\nsetattr(core, name, other)', 'owners'),
            ('changes = {}\nselected = changes and {}\nchanges["_gpu_lock"] = other\n'
             'vars(core).update(selected)', 'owners'),
            ('changes = {"_gpu_lock": other}\nchanges.pop("_gpu_lock" if enabled else "safe", None)\n'
             'vars(core).update(changes)', 'owners'),
            ('changes = {"_gpu_lock": other}\nview = changes.items()\nchanges = {}\nvars(core).update(view)',
             'owners'),
            ('changes = dict(_gpu_lock=other)\nvars(core).update(**changes)', 'owners'),
            ('ns = vars(core)\nchanges = {"_gpu_lock": other}\nns |= changes', 'owners'),
            ('changes = {}\nchanges["_gpu_lock"] = other\nvars(core).update(changes)', 'owners'),
            ('changes = dict(_gpu_lock=other)\nvars(core).update({} | changes)', 'owners'),
            ('def f():\n    changes = [("_gpu_lock", new)]\n    vars(core).update(changes)', 'owners'),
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
        check_owners([*trees, ('reader.py', ast.parse('import core\nchanges = {"_gpu_lock": other}\n'
                                                    'vars(core).get("_gpu_lock", changes)'))])
        for source in ('changes.clear()', 'del changes["_gpu_lock"]', 'changes = {"other": value}'):
            reader = ast.parse('changes = {"_gpu_lock": other}\n' + source + '\nvars(core).update(changes)')
            check_owners([*trees, ('reader.py', reader)])
        check_owners([*trees, ('reader.py', ast.parse('name = "_gpu_lock"\nname = "other"\nvars(core)[name] = value'))])
        for expr in ('changes if False else {}', 'changes and {}', '{} and changes', '{"safe": 1} or changes'):
            reader = ast.parse('changes = {"_gpu_lock": other}\nvars(core).update(' + expr + ')')
            with self.subTest(expr=expr):
                check_owners([*trees, ('reader.py', reader)])
        for source in (
            'ns = vars(core) if False else {}\nns["_gpu_lock"] = other',
            'changes = {"_gpu_lock": other}\nvars(core).update((changes and {}).items())',
            'changes = {"_gpu_lock": other}\nselected = changes if True else {}\n'
            'selected.clear()\nvars(core).update(changes.items())',
        ):
            with self.subTest(source=source):
                check_owners([*trees, ('reader.py', ast.parse(source))])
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
                check_entry_script(path, ast.parse(f'{table}: dict = {{}}\ndef f():\n    {table}.clear()'))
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
                         'import collections\nobject, tag = collections.deque, 1\nEMPTY = object()',
                         'from factory import object\nEMPTY = object()',
                         'class C:\n    from collections import deque as object\n    EMPTY = object()',
                         'from collections import deque as object\nclass C:\n    shared = object()',
                         'def run():\n    reset = TABLE.clear\n    reset()',
                         'def run():\n    alias, value = TABLE, 1\n    alias.update(value=value)',
                         'def run():\n    alias = TABLE\n    alias.clear()'):
                with self.subTest(path=path, code=code), self.assertRaises(AssertionError):
                    check_entry_script(path, ast.parse(code.replace('TABLE', table)))
            for code in ('def run(*, options=()): pass', 'def run(options=()): pass',
                         'from builtins import object as sentinel\nEMPTY = sentinel()',
                         'class C:\n    from collections import deque as object\nEMPTY = object()',
                         'class C:\n    from collections import deque as object\n    class D:\n        EMPTY = object()',
                         'def run():\n    TABLE = {}\n    reset = TABLE.clear\n    reset()',
                         'def run():\n    reset = TABLE.clear\n    reset = {}.clear\n    reset()',
                         'LABEL = "a"\ndef run():\n    label, value = LABEL, 1\n    label += str(value)',
                         'def run(TABLE, /): TABLE.clear()', 'def run(*, TABLE): TABLE.clear()',
                         'def run():\n    TABLE = {}\n    def inner(): TABLE.clear()'):
                with self.subTest(path=path, code=code):
                    check_entry_script(path, ast.parse(code.replace('TABLE', table)))

    def test_bound_methods_follow_table_aliases_and_rebinding(self):
        def check(path, body):
            source = 'def run():\n    ' + body.replace('\n', '\n    ')
            check_entry_script(path, ast.parse(source.replace('TABLE', min(TABLES[path]))))

        for path in TABLES:
            for body in (
                'reset = TABLE.clear\nreset = reset()',
                'reset = TABLE.clear\nother = reset\nreset = None\nother()',
                'reset = TABLE.clear\ndef inner(): reset()',
                'def inner(reset=TABLE.clear): reset()',
                'alias, (reset, tag) = 1, (TABLE.clear, 2)\nreset()',
                'rows = TABLE["rows"]\nrows.append(1)',
                'rows = TABLE.get("rows")\nrows.append(1)',
                'TABLE.get("rows", []).append(1)',
                '(alias := TABLE).clear()',
                'for item in [TABLE]: item.clear()',
                'for reset in [TABLE.clear]: reset()',
                '[TABLE.clear() for TABLE in (TABLE,)]',
                '[item.clear() for item in (TABLE,)]',
                'def inner(rows=TABLE): rows.clear()',
            ):
                with self.subTest(path=path, body=body), self.assertRaises(AssertionError):
                    check(path, body)
            for body in (
                'alias = TABLE\nalias = {}\nalias.clear()',
                'reset = TABLE.clear\ndef inner(reset): reset()',
                '[TABLE.clear() for TABLE in (other,)]',
                'rows = TABLE.copy()\nrows.clear()',
                'rows = TABLE.get("rows")\nreturn bool(rows)',
                'TABLE = {"rows": []}\nTABLE.get("rows").append(1)',
            ):
                with self.subTest(path=path, body=body):
                    check(path, body)

    def test_shared_values_from_get_and_iteration(self):
        for path, tables in TABLES.items():
            for body in (
                'get = TABLE.get\nget("required").append(1)',
                'rows = TABLE.get("required") or []\nrows.append(1)',
                'rows = TABLE.get("required") if enabled else []\nrows.append(1)',
                'for rows in TABLE.values(): rows.append(1)',
                'for key, rows in TABLE.items(): rows.clear()',
                'for pair in TABLE.items(): pair[1].append(1)',
                'schema = TABLE.copy()\nschema.get("required").append(1)',
                'schema = TABLE.copy()\nfor rows in schema.values(): rows.append(1)',
                'schema = dict(TABLE)\nfor key, rows in schema.items(): rows.append(1)',
                'schema = TABLE.copy() if enabled else TABLE\nschema.clear()',
                'schema = {}\nschema.update(TABLE)\nschema["required"].append(1)',
                'schema = {}\nschema |= TABLE\nschema["required"].append(1)',
                'schema = TABLE.copy()\nschema.popitem()[1].append(1)',
                'schema = TABLE.copy()\nschema.__getitem__("required").append(1)',
                'for schema in [TABLE.copy()]: schema["required"].clear()',
                'values = list(TABLE.values())\nfor rows in values: rows.append(1)',
                'pairs = tuple(TABLE.items())\npairs[0][1].append(1)',
                '[rows.append(1) for rows in TABLE.values()]',
                '[rows.append(1) for key, rows in TABLE.items()]',
            ):
                source = 'def run():\n    ' + body.replace('\n', '\n    ')
                with self.subTest(path=path, body=body), self.assertRaisesRegex(AssertionError, 'mutation'):
                    check_entry_script(path, ast.parse(source.replace('TABLE', min(tables))))
                local = 'def run():\n    TABLE = {"required": []}\n    ' + body.replace('\n', '\n    ')
                with self.subTest(path=path, local=body):
                    check_entry_script(path, ast.parse(local.replace('TABLE', min(tables))))
            for body in (
                'for rows in TABLE.values(): print(len(rows))',
                'for key, rows in TABLE.items(): print(rows)',
                'rows = TABLE.get("required").copy()\nrows.clear()',
                'schema = TABLE.copy()\nschema.clear()',
                'schema = TABLE.copy()\nrows = schema["required"].copy()\nrows.clear()',
                'schema = TABLE.copy() if True else TABLE\nschema.clear()',
                'schema = {k: v.copy() for k, v in TABLE.items()}\nschema["required"].append(1)',
                'schema = {}\nschema.update(extra=TABLE)\nschema.setdefault("required", []).append(1)',
                'rows = [] if True else TABLE.get("required")\nrows.append(1)',
                'values = list(TABLE.values())\nvalues.clear()',
            ):
                source = 'def run():\n    ' + body.replace('\n', '\n    ')
                with self.subTest(path=path, body=body):
                    check_entry_script(path, ast.parse(source.replace('TABLE', min(tables))))

    def test_shallow_copies_share_values_but_own_the_outer_mapping(self):
        copies = (
            'TABLE.copy()', 'dict(TABLE)', 'dict(TABLE, extra=1)', 'dict(**TABLE)',
            '{**TABLE}', '{**TABLE, "extra": []}', 'TABLE | {}', '{} | TABLE',
            'copy.copy(TABLE)', 'copy.copy(x=TABLE)', 'dict.copy(TABLE)', 'dict(TABLE.items())',
            '{k: v for k, v in TABLE.items()}',
            'dict(TABLE.copy())', 'TABLE.copy() if enabled else {}',
        )
        for path, tables in TABLES.items():
            for expr in copies:
                setup = f'import copy\ndef run():\n    schema = {expr}\n    '.replace('TABLE', min(tables))
                with self.subTest(path=path, expr=expr):
                    check_entry_script(path, ast.parse(setup + 'schema.clear()'))
                    check_entry_script(path, ast.parse(setup + 'schema["required"].copy().clear()'))
                    check_entry_script(path, ast.parse(setup + 'schema["required"][:].clear()'))
                for access in ('schema["required"]', 'schema.get("required")',
                               'schema.setdefault("required", [])', 'schema.pop("required")'):
                    with self.subTest(path=path, expr=expr, access=access), self.assertRaisesRegex(
                            AssertionError, 'mutation'):
                        check_entry_script(path, ast.parse(setup + access + '.append(1)'))
            for expr in ('copy.deepcopy(TABLE)', 'TABLE.copy() if False else {"required": []}',
                         'dict(extra=TABLE)', 'copy.copy({"required": []})'):
                source = f'import copy\ndef run():\n    schema = {expr}\n    schema.setdefault("required", []).append(1)'
                with self.subTest(path=path, local=expr):
                    check_entry_script(path, ast.parse(source.replace('TABLE', min(tables))))
            source = 'import copy\ndef run():\n    schema = copy.deepcopy(TABLE)\n    schema["required"].append(1)'
            check_entry_script(path, ast.parse(source.replace('TABLE', min(tables))))

    def test_schema_origins_follow_in_place_updates_and_branch_exits(self):
        unsafe = (
            "local = {}; alias = local; alias.update(TABLE); local['field'].append('extra')",
            "local = {}; alias = local; alias |= TABLE; local['field'].append('extra')",
            "local = {}; merge = local.update; merge(TABLE); local['field'].append('extra')",
            "local = {}; merge = local.__ior__; merge(TABLE); local['field'].append('extra')",
            "local = dict(); merge = local.update; merge(**TABLE); local['field'].append('extra')",
            "local = {}; get = local.get; local.update(TABLE); get('field').append('extra')",
            "local = {}; alias = local if active else {}; alias |= TABLE; local['field'].append('extra')",
            "local = {}\nfor alias in [local]:\n    alias.update(TABLE)\nlocal['field'].append(1)",
            "local = {}; alias = local; alias.setdefault('field', TABLE['field']).append(1)",
            "local = {'field': TABLE['field']}; local['other'] = []; local['field'].clear()",
            "local = {}; local['field'] = TABLE['field']\nif active: local['field'] = []\nlocal['field'].append(1)",
            "local = TABLE\nfor item in [1]:\n    if active: continue\n    local = {}\nlocal.clear()",
            "local = TABLE\nif active:\n    local = {}\nlocal.clear()",
            "local = TABLE\nfor item in items:\n    local = {}\nlocal.clear()",
            "local = TABLE\nasync for item in items:\n    local = {}\nlocal.clear()",
            "local = TABLE\nwhile active:\n    local = {}\n    break\nlocal.clear()",
            "local = TABLE\nfor item in items:\n    break\nelse:\n    local = {}\nlocal.clear()",
            "local = TABLE\ntry:\n    run()\n    local = {}\nexcept Error:\n    pass\nlocal.clear()",
            "local = TABLE\ntry:\n    run()\nexcept Error:\n    local = {}\nlocal.clear()",
            "local = TABLE\ntry:\n    run()\nexcept Error:\n    pass\nelse:\n    local = {}\nlocal.clear()",
            "local = {}\ntry:\n    local |= TABLE\n    run()\n    local = {}\nexcept Error:\n    local['field'].clear()",
        )
        safe = (
            "local = {}; alias = local; alias |= copy.deepcopy(TABLE); local['field'].append('extra')",
            "local = TABLE\nlocal = {}\nlocal.clear()",
            "local = TABLE\nwhile True:\n    local = {}\n    break\nlocal.clear()",
            "local = {}; alias = local; alias['field'] = TABLE['field']; local['field'] = []; local['field'].append(1)",
            "local = {}; local.setdefault('field', TABLE['field']); local['private'] = []; local['private'].append(1)",
            "local = TABLE\ntry:\n    run()\nexcept Error:\n    pass\nfinally:\n    local = {}\nlocal.clear()",
            "local = TABLE\nfor item in items:\n    pass\nelse:\n    local = {}\nlocal.clear()",
            "local = {}\ntry:\n    run()\nexcept Error:\n    local |= TABLE\nelse:\n    local['field'] = []; local['field'].clear()",
            "local = {}\nif active:\n    local |= TABLE\nelse:\n    local['field'] = []\n    local['field'].append('extra')",
        )
        for path in EXCEPTIONS:
            table = min(TABLES[path])
            for source in (*unsafe, *safe):
                with self.subTest(path=path, source=source):
                    body = source.replace('TABLE', table).replace('\n', '\n    ')
                    tree = ast.parse(f'import copy\n{table} = {{"field": [1]}}\nasync def setup():\n    {body}')
                    if source in unsafe:
                        with self.assertRaisesRegex(AssertionError, 'mutation'):
                            check_entry_script(path, tree)
                    else:
                        check_entry_script(path, tree)

    def test_local_mappings_keep_borrowed_values_across_aliases(self):
        for path, tables in TABLES.items():
            for store in (
                "alias['field'] = rows", "alias.setdefault('field', rows)",
                "alias.__setitem__('field', rows)", "put = alias.setdefault; put('field', rows)",
                "alias.update(field=rows)", "alias |= {'field': rows}",
                "alias.update({'field': rows})",
            ):
                for value in ("TABLE['field']", "TABLE['field'].copy()"):
                    source = ("def run():\n    local = {}\n    alias = local\n"
                              f"    rows = {value}\n    {store}\n    local['field'].append(1)")
                    tree = ast.parse(source.replace('TABLE', min(tables)))
                    with self.subTest(path=path, store=store, value=value):
                        if value.endswith('.copy()'):
                            check_entry_script(path, tree)
                        else:
                            with self.assertRaisesRegex(AssertionError, 'mutation'):
                                check_entry_script(path, tree)

    def test_switch_requires_explicit_false(self):
        for source in ('core.ensure_book_switch_allowed()', 'ensure_book_switch_allowed(hold_task_mutex=True)',
                       '__all__ = names() + ["ensure_book_switch_allowed"]',
                       '__all__ = ("other",) + ["ensure_book_switch_allowed"]',
                       '__all__ = ["other"] + [getattr(core, "ensure_book_switch_allowed")]',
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
                       '__all__ = ["other"] + ["ensure_book_switch_allowed"]',
                       '__all__ = []\n__all__ += ["other"] + ([] + ["ensure_book_switch_allowed"])',
                       '__all__ = ("other",) + ("more",) + ("ensure_book_switch_allowed",)',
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

    def test_pair_updates_and_copy_slot_replacement(self):
        # Each fragment ends with a mutation of the same literal slot.
        # Changing a different slot must leave the original borrow intact.
        borrowed = (
            "local = {}; alias = local; alias.update([('field', TABLE['field'])])",
            "local = dict((('field', TABLE['field']),))",
            "pairs = [('field', TABLE['field'])]; local = dict(pairs)",
            "local = {}; local.update(field=TABLE['field'])",
            "local = dict(field=TABLE['field'])",
            "local = {}; local.update([(k, TABLE['field']) for k in keys])",
            "local = dict((k, TABLE['field']) for k in keys)",
            "pairs = ((k, v) for k, v in TABLE.items()); local = {}; local.update(pairs)",
            "local = dict(pair for pair in TABLE.items())",
            "local = {}; local.update({k: TABLE['field'] for k in keys})",
            "local = {'field': []}; local |= {k: v for k, v in TABLE.items()}",
            "local = TABLE.copy(); local['own'] = []",
            "local = dict(TABLE, own=[])",
            "local = TABLE.copy(); local.update([('field', []) for k in keys])",
            "local = TABLE.copy(); local.setdefault('field', [])",
            "local = TABLE.copy(); active and local.update(field=[])",
            "local = TABLE.copy(); local.update(field=[]) if active else None",
            "local = TABLE.copy(); other = {}; alias = local if active else other; alias.update(field=[])",
            "local = {}\nmatch TABLE:\n    case other: local.update(other)",
            "local = TABLE.copy()\nmatch active:\n    case 1:\n        local['field'] = []",
            "local = {}\nmatch active:\n    case 1:\n        local.update(TABLE)\n    case _:\n        local['field'] = []",
            "local = TABLE.copy()\nwith suppress(Error):\n    load()\n    local['field'] = []",
            "local = TABLE.copy()\nwith suppress(Error):\n    load()\n    local.update(field=[])",
            "local = {}\nwith manager:\n    local.update(field=TABLE['field'])",
        )
        private = (
            "local = {}; local.update([('own', TABLE['field']), ('field', [])])",
            "local = dict(TABLE); local['field'] = []",
            "local = TABLE.copy(); local['field'] = []",
            "local = dict(TABLE, field=[])",
            "local = {}; local.update(TABLE, field=[])",
            "local = TABLE.copy(); local.update(field=[])",
            "local = TABLE.copy(); local.update(dict(field=[]))",
            "local = TABLE.copy(); local['field'] = list()",
            "local = TABLE.copy(); local['field'] = TABLE['field'].copy()",
            "local = TABLE.copy(); local['field'] = []; local = dict(local.items())",
            "local = TABLE.copy(); local['field'] = []; local = dict((k, v) for k, v in local.items())",
            "local = TABLE.copy(); local.update([('field', [])])",
            "local = TABLE.copy(); local.__setitem__('field', [])",
            "local = {**TABLE, 'field': []}",
            "local = TABLE | {'field': []}",
            "local = TABLE.copy(); local |= {'field': []}",
            "local = dict([('field', TABLE['field']), ('field', [])])",
            "local = dict((k, v.copy()) for k, v in TABLE.items())",
            "local = {k: v for k, v in TABLE.items()}; local['field'] = []",
            "local = {'field': []}; local.update([('own', TABLE['field']) for k in keys])",
            "local = {'field': []}; local.update((k, TABLE['field']) for k in [])",
            "local = {'field': []}; local.update({'own': TABLE['field'] for k in keys})",
            "local = TABLE.copy()\nwith manager:\n    local['field'] = []\n    load()",
            "local = TABLE.copy()\nwith manager:\n    local.update(field=[])",
            "local = TABLE.copy()\nwith manager:\n    local.update([('field', [])])",
            "local = TABLE.copy()\nwith manager:\n    if active: local['field'] = []\n    else: local['field'] = []",
            "local = TABLE.copy()\nwith manager:\n    match active:\n        case 1 | _: local['field'] = []",
            "local = TABLE.copy()\nmatch active:\n    case 1 | _:\n        local['field'] = []",
            "local = {}\nmatch active:\n    case True:\n        local.update(TABLE)\n"
            "    case _:\n        local['field'] = []; local['field'].append('changed')\nlocal = {'field': []}",
        )
        for path, tables in TABLES.items():
            for table in sorted(tables):
                for body in (*borrowed, *private):
                    source = (f"{table} = {{'field': []}}\ndef run(active, keys):\n    "
                              + body.replace('TABLE', table).replace('\n', '\n    ')
                              + "\n    local['field'].append('changed')")
                    with self.subTest(path=path, table=table, body=body):
                        if body in borrowed:
                            with self.assertRaisesRegex(AssertionError, 'mutation'):
                                check_entry_script(path, ast.parse(source))
                        else:
                            check_entry_script(path, ast.parse(source))

    def test_match_fallthrough_and_nested_slot_borrows(self):
        copies = (
            "TABLE['field'].copy()", "copy.copy(TABLE['field'])", "dict(TABLE['field'])",
            "{**TABLE['field']}", "TABLE['field'] | {}",
        )
        operations = (
            ("local['field']['items'].append('changed')", True),
            ("local['field']['other'] = []; local['field']['items'].append('changed')", True),
            ("local['field']['items'] = ['private']", False),
            ("alias = local['field']; alias['items'] = []; local['field']['items'].append(1)", False),
            ("local['field'].update(items=[]); local['field']['items'].append(1)", False),
            ("local.popitem()[1]['items'].append(1)", True),
            ("list(local.items())[0][-1]['items'].append(1)", True),
            ("items = list(local.items()); local['field'] = {}; items[0][1]['items'].append(1)", True),
            ("values = tuple(local.values()); local['field'] = {}; values[0]['items'].append(1)", True),
            ("for value in local.values(): value['items'].append(1)", True),
            ("for _, value in local.items(): value['items'].append(1)", True),
        )
        nested = [(f"local = TABLE.copy(); local['field'] = {make}\n{use}", refuse)
                  for make in copies for use, refuse in operations]
        for path, table in (('review_script.py', 'REVIEW_ANNOTATION_SCHEMA'),
                            ('three_pass_generate.py', 'ATTRIBUTION_RESPONSE_SCHEMA')):
            for body, should_refuse in (
                *nested,
                ("value = None\nmatch subject:\n"
                 "    case _ if (value := TABLE['field']) and False: pass\n"
                 "    case _: value['items'].append('changed')", True),
                ("value = None\nmatch subject:\n"
                 "    case _ if (value := TABLE['field']) or True: pass\n"
                 "    case _: value['items'].append('changed')", False),
                ("match TABLE['field']:\n    case alias if False: pass\n"
                 "    case _: alias['items'].append('changed')", True),
                ("match TABLE['field']:\n    case alias if not (True if subject else True): pass\n"
                 "    case _: alias['items'].append('changed')", True),
                ("match TABLE['field']:\n    case alias if (alias := copy.deepcopy(alias)) and False: pass\n"
                 "    case _: alias['items'].append('private')", False),
                ("local = {}\nmatch subject:\n    case _ if local.update(field=TABLE['field']) and False: pass\n"
                 "    case _: local['field']['items'].append('changed')", True),
                ("local = {}; local.update([('field', TABLE['field'].copy())]); "
                 "local.get('field')['items'].append('changed')", True),
                ("local = dict(field=copy.copy(TABLE['field'])); local = dict(local); "
                 "local['field']['items'].append('changed')", True),
                ("local = TABLE.copy(); local['field'] = copy.deepcopy(TABLE['field']); "
                 "local['field']['items'].append('changed')", False),
                ("local = dict(field=TABLE['field'].copy()); local['field'] = {'items': []}; "
                 "local['field']['items'].append('changed')", False),
                ("local = dict(field=TABLE['field'].copy()); "
                 "list(local.values())[0]['items'].append('changed')", True),
                ("local = dict(field=TABLE['field'].copy()); "
                 "list(local.values())[0]['items'] = ['private']", False),
                ("local = dict(field=TABLE['field'].copy()); snapshot = list(local.values()); "
                 "local['field'] = {}; snapshot[0]['items'].append(1)", True),
                ("local = dict(field=TABLE['field'].copy()); view = local.values(); "
                 "local['field'] = {'items': []}; list(view)[0]['items'].append(1)", False),
                ("local = dict(field=TABLE['field'].copy()); snapshot = tuple(local.items()); "
                 "local['field'] = {}; snapshot[0][1]['items'].append(1)", True),
                ("local = dict(field=TABLE['field'].copy()); view = local.items(); "
                 "local['field'] = {'items': []}; list(view)[0][1]['items'].append(1)", False),
                ("local = dict(field=TABLE['field'].copy())\n"
                 "for pair in local.items(): pair[1]['items'].append('changed')", True),
                ("local = dict(field=TABLE['field'].copy())\n"
                 "for _, value in local.items(): value['items'] = ['private']", False),
            ):
                text = (f"import copy\n{table} = {{'field': {{'items': []}}}}\ndef run(subject):\n    "
                        + body.replace('TABLE', table).replace('\n', '\n    '))
                with self.subTest(path=path, body=body):
                    if should_refuse:
                        with self.assertRaisesRegex(AssertionError, 'mutation'):
                            check_entry_script(path, ast.parse(text))
                    else:
                        check_entry_script(path, ast.parse(text))

    def test_nested_pattern_captures_keep_schema_origins(self):
        for subject, pattern, target in (
            ('VALUE', "{'field': {'items': rows}}", 'rows'),
            ("{'a': VALUE}", "{'a': data} | {'b': data}", "data['field']['items']"),
            ("{'b': VALUE}", "{'a': data} | {'b': data}", "data['field']['items']"),
            ("{'a': [], 'b': VALUE}", "{'a': _, **rest}", "rest['b']['field']['items']"),
            ("[0, VALUE, 1]", "[first, *middle, last]", "middle[0]['field']['items']"),
            ("(0, VALUE)", "[*prefix, {'field': {'items': rows}}]", "rows"),
            ("[VALUE, 0]", "[{'field': field} as data, *tail]", "field['items']"),
        ):
            self.check_nested_borrow(f"original = {subject}\nalias = original\n"
                                     "match alias:\n    case _ if (alias := None): pass\n"
                                     f"    case {pattern}: {target}.append('new')", 'TABLE')

    def test_shallow_copy_retains_a_local_container_that_later_borrows(self):
        for copy in ('local.copy()', 'copy.copy(local)', 'dict(local)', '{**local}', 'local | {}',
                     '{}; clone.update(local)', "{}; clone.setdefault('field', inner)",
                     "{'field': local.get('field')}", "{'field': {}.get('missing', inner)}"):
            self.check_nested_borrow("inner = {}; local = {'field': inner}\n"
                                     f"clone = {copy}\ninner['items'] = VALUE\n"
                                     "clone['field']['items'].append(1)")
        for copy in ('rows.copy()', 'rows[:]', 'list(rows)', 'tuple(rows)', 'copy.copy(rows)', 'rows[::-1]'):
            index = 0 if copy == 'rows[::-1]' else -1
            self.check_nested_borrow(f"inner = {{}}; rows = [{{}}, inner]; clone = {copy}\n"
                                     f"rows[-1] = {{}}; inner['items'] = VALUE\nclone[{index}]['items'].append(1)")
        for copy in ('rows.copy()', 'rows[:]', 'list(rows)', 'copy.copy(rows)'):
            self.check_nested_borrow("inner = {}; rows = [inner] if active else [{}, {'items': []}]\n"
                                     f"clone = {copy}; inner['items'] = VALUE\nclone[-1]['items'].append(1)")
        for body in (
            "local = {}; local['self'] = local; clone = local.copy()\n"
            "local['items'] = VALUE; clone['self']['items'].append(1)",
            "a = {}; b = {'next': a}; a['next'] = b; clone = dict(a)\n"
            "a['items'] = VALUE; clone['next']['next']['items'].append(1)",
            "rows = []; rows.append(rows); clone = rows[:]; rows.append(VALUE); clone[0][1].append(1)",
            "inner = []; clone = [inner].copy(); inner.append(VALUE); clone[0][0].append(1)",
            "inner = {}; rows = [{'items': []}, TABLE['field']]; rows[-1] = inner; clone = rows.copy()\n"
            "inner['items'] = VALUE; clone[1]['items'].append(1)",
            "inner = {}; rows = list(); rows.append(inner); clone = list.copy(rows)\n"
            "inner['items'] = VALUE; clone[0]['items'].append(1)",
            "inner = {}; rows = (inner,); clone = list(rows); inner['items'] = VALUE\n"
            "for item in clone: item['items'].append(1)",
            "class Bucket(dict): __hash__ = object.__hash__\n"
            "inner = Bucket(); rows = {inner}; clone = set(rows.copy()); inner['items'] = VALUE\n"
            "for item in clone: item['items'].append(1)",
            "class Bucket(dict): __hash__ = object.__hash__\n"
            "inner = Bucket(); rows = set(); rows.add(inner); clone = set.copy(rows); inner['items'] = VALUE\n"
            "for item in clone: item['items'].append(1)",
        ):
            self.check_nested_borrow(body)

    def check_nested_borrow(self, body, shared="TABLE['field']['items']"):
        for path, table in (
            ('review_script.py', 'REVIEW_ANNOTATION_SCHEMA'),
            ('three_pass_generate.py', 'ATTRIBUTION_RESPONSE_SCHEMA'),
        ):
            for value in (shared, f'copy.deepcopy({shared})'):
                code = body.replace('VALUE', value).replace('TABLE', table)
                source = (f"import copy\n{table} = {{'field': {{'items': []}}}}\ndef run(active):\n    "
                          + code.replace('\n', '\n    '))
                with self.subTest(path=path, code=code):
                    if value == shared:
                        with self.assertRaisesRegex(AssertionError, 'mutation'):
                            check_entry_script(path, ast.parse(source))
                    else:
                        check_entry_script(path, ast.parse(source))
