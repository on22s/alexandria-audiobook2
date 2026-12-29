"""Module-level regexes that compile on first use."""

from collections import deque
from collections.abc import ItemsView, KeysView, Mapping, ValuesView
import enum
import re
import threading
import types
from typing import cast

# Leaf lock: only stdlib re.compile runs while holding it, never app code or another lock.
_COMPILE_LOCK = threading.RLock()
_METHODS = (
    "search",
    "match",
    "fullmatch",
    "finditer",
    "findall",
    "split",
    "sub",
    "subn",
    "scanner",
    "flags",
    "groups",
    "groupindex",
)
# Real containers only, never any Iterable. Since Python 3.11 an enum flag such as re.DEBUG
# yields itself, and dict[str, int] yields a new alias that is iterable again (#4437).
_CONTAINERS = (list, tuple, set, frozenset, deque, KeysView, ValuesView, ItemsView)
_SKIPPED_MODULE_NAMES = frozenset({"__annotations__", "__builtins__"})


class LazyPattern:
    """Stand in for re.compile(pattern, flags) until a matching or metadata attribute is read."""

    def __init__(self, pattern: str, flags: int = 0) -> None:
        self.pattern = pattern
        self._flags = flags

    def __getattr__(self, name: str):
        # Python only calls __getattr__ when name is absent from self.__dict__.
        if name not in _METHODS:
            raise AttributeError(name)
        with _COMPILE_LOCK:
            if name not in self.__dict__:
                compiled = re.compile(self.pattern, self._flags)
                self.__dict__.update({item: getattr(compiled, item) for item in _METHODS})
        return self.__dict__[name]

    def __repr__(self) -> str:
        return f"LazyPattern({self.pattern[:60]!r})"

    def __reduce__(self):
        return LazyPattern, (self.pattern, self._flags)


def lazy_compile(pattern: str, flags: int = 0) -> re.Pattern[str]:
    """Return a LazyPattern typed as re.Pattern[str] so call sites stay unchanged."""
    return cast(re.Pattern[str], LazyPattern(pattern, flags))


def compile_all(target: object) -> int:
    """Force-compile every LazyPattern reachable inside a module or container.

    Reads a module's dict with vars() so module-level __getattr__ hooks are never triggered.
    Only the target itself is opened as a module: a module stored in it, directly or inside
    a container, is skipped to keep the sweep scoped to the requested object graph.
    Returns the number of distinct LazyPattern instances ensured compiled.
    """
    # Holds each visited object, not only its id: a freed temporary's id can be used again.
    seen: dict[int, object] = {}
    compiled = 0
    stack: list[object] = [target]
    if isinstance(target, types.ModuleType):
        stack = [value for name, value in vars(target).items() if name not in _SKIPPED_MODULE_NAMES]

    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen[obj_id] = current
        if isinstance(current, LazyPattern):
            _ = current.flags
            compiled += 1
        elif isinstance(current, enum.Enum):
            continue  # A member can also be a tuple, but it is a value, not a container.
        elif isinstance(current, Mapping):
            stack.extend(current.values())
        elif isinstance(current, _CONTAINERS):
            stack.extend(current)

    return compiled
