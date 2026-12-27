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


def find_dead_patches(module, source, test_source):
    """Return (line, name) for literal patches with no runtime reader here.

    This is a review aid for a split. It cannot infer dynamic targets, or
    calls that import an attribute from the facade inside another module.
    """
    reads = set(_get_global_reads(symtable.symtable(source, module, 'exec')))
    tree = ast.parse(test_source)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.asname:
                    aliases[item.asname] = item.name
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                aliases[item.asname or item.name] = f'{node.module}.{item.name}'

    def dotted(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f'{dotted(node.value)}.{node.attr}'
        return ''

    dead = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not call.args:
            continue
        method = dotted(call.func).split('.')
        target = _get_literal(call.args[0]) or dotted(call.args[0])
        target = target.removeprefix('app.')
        if method[-1] == 'patch' and target.rpartition('.')[0] == module:
            names = [target.rpartition('.')[2]]
        elif target == module and method[-2:] == ['patch', 'object'] and len(call.args) >= 2:
            names = [_get_literal(call.args[1])]
        elif target == module and method[-2:] == ['patch', 'multiple']:
            names = [kw.arg for kw in call.keywords
                     if kw.arg not in {'spec', 'create', 'spec_set', 'autospec', 'new_callable'}]
        else:
            continue
        dead.extend((call.lineno, name) for name in names if name and name not in reads)
    return sorted(dead)
