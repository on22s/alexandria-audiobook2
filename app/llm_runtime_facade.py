"""Forward legacy LLM facade reads and writes to the modules that own the state."""

import sys
from types import ModuleType


class _LLMRuntimeFacade(ModuleType):
    _llm_state_owners: dict[str, ModuleType]

    def __dir__(self):
        return sorted(set(super().__dir__()) | self._llm_state_owners.keys())

    def __getattr__(self, name):
        owner = self._llm_state_owners.get(name)
        if owner is not None:
            return getattr(owner, name)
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


def forward_llm_runtime_state(module_name, owners):
    """Keep each shared binding in its owner, even when a caller resets it."""
    module = sys.modules[module_name]
    module.__dict__["_llm_state_owners"] = owners
    module.__class__ = _LLMRuntimeFacade
