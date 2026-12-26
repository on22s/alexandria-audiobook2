"""Expose a stand-alone app helper under its package name."""
from importlib import import_module
from importlib.machinery import PathFinder
from pathlib import Path
import sys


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
    sys.modules[package_name] = module
