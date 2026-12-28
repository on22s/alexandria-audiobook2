"""Forward legacy LLM facade reads and writes to the modules that own the state."""

from importlib import import_module
import sys
from types import ModuleType


class _LLMRuntimeFacade(ModuleType):
    _llm_state_owners: dict[str, ModuleType]
    _llm_deferred_names: dict[str, tuple[str, str]]

    def __dir__(self):
        return sorted(set(super().__dir__()) | self._llm_state_owners.keys()
                      | self._llm_deferred_names.keys())

    def __getattr__(self, name):
        owner = self._llm_state_owners.get(name)
        if owner is not None:
            return getattr(owner, name)
        deferred = self._llm_deferred_names.get(name)
        if deferred is not None:
            module_name, attribute = deferred
            value = getattr(import_module(module_name), attribute)
            # setdefault keeps a value that a caller or a test set during the import.
            return self.__dict__.setdefault(name, value)
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name, value):
        owner = self._llm_state_owners.get(name)
        if owner is not None:
            setattr(owner, name, value)
        else:
            super().__setattr__(name, value)

    def __delattr__(self, name):
        owner = self._llm_state_owners.get(name)
        if owner is not None:
            delattr(owner, name)
        else:
            super().__delattr__(name)


def forward_llm_runtime_state(module_name, owners, deferred_names=None):
    """Keep each shared binding in its owner, even when a caller resets it.

    `deferred_names` maps a facade name to its (module, attribute). The module is
    imported when the name is first read. Module `__getattr__` does not serve plain
    global lookups, so code inside the facade reads such a name from the returned module.
    """
    module = sys.modules[module_name]
    module.__dict__["_llm_state_owners"] = owners
    module.__dict__["_llm_deferred_names"] = deferred_names or {}
    module.__class__ = _LLMRuntimeFacade
    return module
