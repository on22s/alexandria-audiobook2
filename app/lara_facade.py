"""Let a split roxy_* file keep acting as the one namespace that its code reads (#4403)."""

import sys
from types import ModuleType


class _SplitModule(ModuleType):
    """A facade that passes a replaced name on to the parts that read it.

    The moved code looks a name up in its own part. Without this, a mock or an assignment on the
    old module would no longer reach that code.
    """

    _lara_parts: tuple[ModuleType, ...]

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not name.startswith("__"):
            for part in self._lara_parts:
                if name in vars(part):
                    setattr(part, name, value)


def forward_facade_writes(module_name, part_names):
    """Make a facade forward each replaced name to its parts, which it has already imported."""
    module = sys.modules[module_name]
    module.__dict__["_lara_parts"] = tuple(sys.modules[name] for name in part_names)
    module.__class__ = _SplitModule
