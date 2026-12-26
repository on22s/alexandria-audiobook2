"""Expose a stand-alone app helper under its package name."""
from importlib import import_module
from importlib.machinery import PathFinder
from pathlib import Path
import sys
from weakref import ref


class _SiblingFinder:
    def __init__(self, name, source):
        self.name = name
        self.source = source

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.name:
            return None
        spec = PathFinder.find_spec(fullname, [str(self.source.parent)])
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != self.source:
            raise ModuleNotFoundError(f"Cannot import local helper {fullname}", name=fullname)
        return spec


class _ReloadFinder:
    """Only pin reloads of the exact module objects shared with the package."""

    def __init__(self):
        self.targets = {}

    def find_spec(self, fullname, path=None, target=None):
        if target is not None and fullname in self.targets:
            module, finder = self.targets[fullname]
            if module() is target:
                return finder.find_spec(fullname, path, target)
        return None


if '_RELOAD_FINDER' not in globals():
    _RELOAD_FINDER = _ReloadFinder()


def ensure_flat_module_alias(package_name, filename):
    """Use the same source and import lock as a flat import."""
    name = package_name.rpartition(".")[2]
    source = Path(filename).resolve()
    finder = _SiblingFinder(name, source)
    sys.meta_path.insert(0, finder)
    try:
        module = import_module(name)
    finally:
        sys.meta_path.remove(finder)
    if Path(getattr(module, "__file__", None) or "").resolve() != source:
        raise ImportError(f"Conflicting module for {package_name}", name=package_name)
    # reload() searches by flat name even when app/ is absent from sys.path.
    _RELOAD_FINDER.targets[name] = (ref(module), finder)
    if _RELOAD_FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _RELOAD_FINDER)
    sys.modules[package_name] = module
