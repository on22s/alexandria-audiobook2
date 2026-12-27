"""Keep mocks effective when callers move out of a module."""

import ast
from contextlib import ExitStack, contextmanager
from importlib import import_module
import symtable
import sys
from types import ModuleType
from unittest.mock import DEFAULT, patch

from tests.refactor_bindings import BindingVisitor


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


class _PatchFinder(BindingVisitor):
    """Resolve literal patches in each test's own import scope."""

    def __init__(self, module):
        self.module = module.removeprefix('app.')
        # Snippets can omit the conventional imports. Explicit bindings still
        # take precedence over these two spellings.
        super().__init__({'patch': 'unittest.mock.patch', 'mock': 'unittest.mock'})
        self.sites = []

    def visit_If(self, node):
        test = node.test
        negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        condition = test.operand if negated else test
        if isinstance(condition, ast.Constant) or self.get_dotted(condition) in {
                'typing.TYPE_CHECKING', 'typing_extensions.TYPE_CHECKING'}:
            value = bool(condition.value) if isinstance(condition, ast.Constant) else False
            for item in node.body if value != negated else node.orelse:
                self.visit(item)
        else:
            self.generic_visit(node)

    def visit_Call(self, node):
        self.generic_visit(node)
        method = self.get_dotted(node.func)
        argument = _get_argument(node, 0, 'target')
        target = (_get_literal(argument) or self.get_dotted(argument)).removeprefix('app.')
        if method == 'unittest.mock.patch' and target.rpartition('.')[0] == self.module:
            names = [target.rpartition('.')[2]]
        elif target == self.module and method == 'unittest.mock.patch.object':
            names = [_get_literal(_get_argument(node, 1, 'attribute'))]
        elif target == self.module and method == 'unittest.mock.patch.multiple':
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
