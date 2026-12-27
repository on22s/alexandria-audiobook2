"""Keep mocks effective when callers move out of a module."""

import ast
from contextlib import ExitStack, contextmanager
from importlib import import_module
import symtable
import sys
from types import ModuleType
from unittest.mock import DEFAULT, patch


@contextmanager
def patch_family(family, name, new=DEFAULT, **options):
    """Patch one name everywhere it is bound, sharing one replacement.

    A string selects a module and its already loaded foo_* and foo.* parts.
    Pass an explicit sequence of modules for splits with other names. Import
    the callers before entering. Never invent an attribute to make a mock fit.
    """
    if isinstance(family, str):
        root = import_module(family)
        prefixes = (family + '_', family + '.')
        parts = [module for key, module in sys.modules.copy().items()
                 if key.startswith(prefixes) and isinstance(module, ModuleType)]
        family = [root, *parts]
    owners = [module for module in dict.fromkeys(family) if name in vars(module)]
    if not owners:
        raise AttributeError(f'No module in the family binds {name!r}')
    with ExitStack() as stack:
        replacement = stack.enter_context(patch.object(owners[0], name, new, **options))
        for module in owners[1:]:
            stack.enter_context(patch.object(module, name, replacement))
        yield replacement


def _get_global_reads(table):
    # A local parameter named like a re-export is not a lookup on the facade.
    for child in table.get_children():
        for symbol in child.get_symbols():
            if symbol.is_global() and symbol.is_referenced():
                yield symbol.get_name()
        yield from _get_global_reads(child)


def _get_literal(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _get_keywords(call):
    for kw in call.keywords:
        if kw.arg:
            yield kw.arg, kw.value
        elif isinstance(kw.value, ast.Dict):
            for key, value in zip(kw.value.keys, kw.value.values, strict=True):
                if _get_literal(key):
                    yield key.value, value


def _get_argument(call, position, name):
    if len(call.args) > position:
        return call.args[position]
    return next((value for key, value in _get_keywords(call) if key == name), None)


class _PatchFinder(ast.NodeVisitor):
    """Resolve literal patches in each test's own import scope."""

    def __init__(self, module):
        self.module = module.removeprefix('app.')
        self.aliases = {}
        self.sites = []
        self.deferred = []

    def visit_Module(self, node):
        self._visit_scope(node.body)

    def _visit_scope(self, body, args=None):
        outer, pending = self.aliases, self.deferred
        self.aliases, self.deferred = outer.copy(), []
        if args:
            for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
                if arg:
                    self.aliases.pop(arg.arg, None)
        for item in body:
            self.visit(item)
        for function in self.deferred:
            self._visit_scope(function.body, function.args)
        self.aliases, self.deferred = outer, pending

    def visit_FunctionDef(self, node):
        # Decorators and defaults use the current bindings. Later test calls
        # resolve global names after the module has finished importing.
        for item in node.decorator_list:
            self.visit(item)
        self.visit(node.args)
        if node.returns:
            self.visit(node.returns)
        self.deferred.append(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        for item in [*node.decorator_list, *node.bases, *node.keywords]:
            self.visit(item)
        # Methods close over the enclosing function or module, not the class.
        outer = self.aliases
        self.aliases = outer.copy()
        for item in node.body:
            self.visit(item)
        self.aliases = outer

    def visit_Import(self, node):
        for item in node.names:
            root = item.name.partition('.')[0]
            self.aliases[item.asname or root] = item.name if item.asname else root

    def visit_ImportFrom(self, node):
        for item in node.names:
            self.aliases[item.asname or item.name] = f'{node.module}.{item.name}'

    def visit_Assign(self, node):
        self.generic_visit(node)
        if node.value is None:
            return
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                self.aliases[target.id] = self.get_dotted(node.value)

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def get_dotted(self, node):
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f'{self.get_dotted(node.value)}.{node.attr}'
        return ''

    def visit_Call(self, node):
        self.generic_visit(node)
        method = self.get_dotted(node.func).split('.')
        if method[-1] != 'patch' and method[-2:] not in (['patch', 'object'], ['patch', 'multiple']):
            return
        argument = _get_argument(node, 0, 'target')
        target = (_get_literal(argument) or self.get_dotted(argument)).removeprefix('app.')
        if method[-1] == 'patch' and target.rpartition('.')[0] == self.module:
            names = [target.rpartition('.')[2]]
        elif target == self.module and method[-2:] == ['patch', 'object']:
            names = [_get_literal(_get_argument(node, 1, 'attribute'))]
        elif target == self.module and method[-2:] == ['patch', 'multiple']:
            options = {'target', 'spec', 'create', 'spec_set', 'autospec', 'new_callable'}
            names = [key for key, _ in _get_keywords(node) if key not in options]
        else:
            return
        self.sites.extend((node.lineno, name) for name in names if name)


def find_dead_patches(module, source, test_source):
    """Return (line, name) for literal patches with no runtime reader here.

    This is a review aid for a split. It cannot infer dynamic targets, or
    calls that import an attribute from the facade inside another module.
    """
    reads = set(_get_global_reads(symtable.symtable(source, module, 'exec')))
    finder = _PatchFinder(module)
    finder.visit(ast.parse(test_source))
    return sorted((line, name) for line, name in finder.sites if name not in reads)
