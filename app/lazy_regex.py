"""Module-level regexes that compile on first use."""

from collections.abc import Iterable, Mapping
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

    Reads module dicts with vars() so module-level __getattr__ hooks are never triggered,
    and skips nested modules to keep the sweep scoped to the requested object graph.
    Returns the number of distinct LazyPattern instances ensured compiled.
    """
    seen: set[int] = set()
    compiled_ids: set[int] = set()
    stack: list[object] = [target]

    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        if isinstance(current, LazyPattern):
            seen.add(obj_id)
            _ = current.flags
            compiled_ids.add(obj_id)
        elif isinstance(current, types.ModuleType):
            seen.add(obj_id)
            for value in vars(current).values():
                if not isinstance(value, types.ModuleType):
                    stack.append(value)
        elif isinstance(current, Mapping):
            seen.add(obj_id)
            stack.extend(current.values())
        elif isinstance(current, (list, tuple, set, frozenset)):
            seen.add(obj_id)
            stack.extend(current)
        elif isinstance(current, Iterable) and not isinstance(current, (str, bytes, bytearray)):
            stack.extend(current)

    return len(compiled_ids)
