"""Keep mocks effective when callers move out of a module."""

import ast
from contextlib import ExitStack, contextmanager
from importlib import import_module
import symtable
import sys
from types import ModuleType
from unittest.mock import DEFAULT, patch

from tests.refactor_bindings import WriteVisitor, get_operands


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


def get_project_family():
    """Return the project facade and its chapter and chunk helpers."""
    return tuple(import_module(name) for name in (
        'project',
        'orsted_chapter_headings',
        'orsted_chunk_builder',
        'orsted_chapter_export_plan',
    ))


def get_editor_family():
    """Return the editor facade and all extracted Ariel modules."""
    return tuple(import_module(name) for name in (
        'routers.editor',
        'ariel_render_errors',
        'ariel_editor_views',
        'ariel_export_helpers',
        'routers.ariel_abs',
        'routers.ariel_exports',
        'routers.ariel_readalong',
        'routers.ariel_batch_audio',
        'routers.ariel_reports',
    ))


def patch_target(target, name, new=DEFAULT, **options):
    """Patch a module attribute, and the Ariel modules when target is the editor facade.

    One process can load the facade as both routers.editor and
    app.routers.editor. Patch the object the caller passed, not its twin.
    """
    if isinstance(target, ModuleType) and target.__name__ in ('routers.editor', 'app.routers.editor'):
        _, *ariel_modules = get_editor_family()
        return patch_family((target, *ariel_modules), name, new, **options)
    return patch.object(target, name, new, **options)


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


class _PatchFinder(WriteVisitor):
    """Resolve literal patches in each test's own import scope."""

    def __init__(self, module):
        self.module = module.removeprefix('app.')
        # Snippets can omit the conventional imports. Explicit bindings still
        # take precedence over these two spellings.
        super().__init__({'patch': 'unittest.mock.patch', 'mock': 'unittest.mock'})
        self.sites = set()

    @staticmethod
    def _get_choice(sources):
        return frozenset().union(*(frozenset((source,)) if isinstance(source, str) else source
                                   for source in sources))

    @staticmethod
    def _get_sources(source):
        return {source} if isinstance(source, str) else source

    @staticmethod
    def _get_paths(bindings, name):
        value = bindings.get(name, name)
        return frozenset((value,)) if isinstance(value, str) else value

    def get_dotted(self, node):
        if isinstance(node, (ast.Tuple, ast.List, ast.Dict)):
            token = f'<literal>{id(node)}'
            self._remember_parts(token, node)
            return frozenset((token,))
        if isinstance(node, ast.Subscript):
            return self._get_subscript(self.get_dotted(node.value), node.slice)
        if isinstance(node, ast.Name):
            return self._get_paths(self.aliases, node.id)
        if isinstance(node, ast.Attribute):
            return frozenset(f'{owner}.{node.attr}' for owner in self.get_dotted(node.value))
        if isinstance(node, ast.NamedExpr):
            return self.get_dotted(node.value)
        if isinstance(node, (ast.IfExp, ast.BoolOp)):
            return frozenset(path for value in get_operands(node) for path in self.get_dotted(value))
        return frozenset(('',))

    def visit_If(self, node):
        test = node.test
        negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        condition = test.operand if negated else test
        paths = self.get_dotted(condition)
        if isinstance(condition, ast.Constant) or paths <= {
                'typing.TYPE_CHECKING', 'typing_extensions.TYPE_CHECKING'}:
            value = bool(condition.value) if isinstance(condition, ast.Constant) else False
            for item in node.body if value != negated else node.orelse:
                self.visit(item)
            return

        super().visit_If(node)

    def visit_Call(self, node):
        self.generic_visit(node)
        methods = self.get_dotted(node.func)
        argument = _get_argument(node, 0, 'target')
        literal = _get_literal(argument)
        targets = {literal} if literal else self.get_dotted(argument)
        targets = {target.removeprefix('app.') for target in targets}
        # Without a fixed callee or target, the apparent pair may only exist
        # across mutually exclusive branches.
        if len(methods) > 1 and len(targets) > 1:
            return
        names = set()
        if 'unittest.mock.patch' in methods:
            names.update(target.rpartition('.')[2] for target in targets
                         if target.rpartition('.')[0] == self.module)
        if self.module in targets:
            if 'unittest.mock.patch.object' in methods:
                names.add(_get_literal(_get_argument(node, 1, 'attribute')))
            if 'unittest.mock.patch.multiple' in methods:
                options = {'target', 'spec', 'create', 'spec_set', 'autospec', 'new_callable'}
                names.update(key for key, _ in _get_keywords(node) if key not in options)
        self.sites.update((node.lineno, name) for name in names if name)


def find_dead_patches(module, source, test_source):
    """Return (line, name) for literal patches with no runtime reader here.

    This is a review aid for a split. Check a call manually if both its
    patch method and its target vary across branches. Dynamic targets and
    imports inside other modules also need review.
    """
    reads = set(_get_global_reads(symtable.symtable(source, module, 'exec')))
    finder = _PatchFinder(module)
    finder.visit(ast.parse(test_source))
    return sorted((line, name) for line, name in finder.sites if name not in reads)
