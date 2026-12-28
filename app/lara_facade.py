"""Let a split roxy_* file keep acting as the one namespace that its code reads (#4403)."""

from __future__ import annotations

import sys
from types import ModuleType
from weakref import WeakKeyDictionary

# Keep part metadata outside each facade's __dict__ so dir(facade) stays exact,
# attribute writes cannot corrupt the registry, and walkers such as
# lazy_regex.compile_all() never descend into nested ModuleType tuples. The key is the module
# object, not its name: a second loaded copy of a facade has its own parts.
_FACADE_PARTS: WeakKeyDictionary[ModuleType, tuple[ModuleType, ...]] = WeakKeyDictionary()
_FACADE_BINDINGS: WeakKeyDictionary[ModuleType, dict[str, tuple[ModuleType, ...]]] = WeakKeyDictionary()


def get_facade_parts(module: ModuleType) -> tuple[ModuleType, ...]:
    """Return the ordered lara_* part modules registered for a split roxy_* facade."""
    return _FACADE_PARTS.get(module, ())


class _SplitModule(ModuleType):
    """A facade that forwards attribute writes and deletions to the parts that bind them.

    The moved code looks a name up in its own part. Without this, a mock, assignment, or
    deletion on the old module would no longer reach that code.
    """

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not name.startswith("__"):
            for part in _FACADE_BINDINGS.get(self, {}).get(name, ()):
                setattr(part, name, value)

    def __delattr__(self, name):
        super().__delattr__(name)
        if not name.startswith("__"):
            for part in _FACADE_BINDINGS.get(self, {}).get(name, ()):
                if name in vars(part):
                    delattr(part, name)


def forward_facade_writes(module_name, part_names):
    """Make a facade forward each replaced or deleted name to its imported parts."""
    module = sys.modules[module_name]
    parts = tuple(sys.modules[name] for name in part_names)
    bindings: dict[str, list[ModuleType]] = {}
    for part in parts:
        for attr_name in vars(part):
            if not attr_name.startswith("__"):
                bindings.setdefault(attr_name, []).append(part)
    _FACADE_PARTS[module] = parts
    _FACADE_BINDINGS[module] = {k: tuple(v) for k, v in bindings.items()}
    module.__class__ = _SplitModule
